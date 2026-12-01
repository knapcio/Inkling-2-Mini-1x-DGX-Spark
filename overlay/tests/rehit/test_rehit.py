"""CPU qualification against the actual pinned scheduler method (no torch)."""
import dataclasses
from pathlib import Path
import sys
import textwrap
from typing import Optional
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import inkling_rehit as rh
from inkling_rehit import _sources

SOURCE = Path(__file__).resolve().parent / "fixtures"


@dataclasses.dataclass
class Entry:
    track_mask: bool
    track_position: int
    track_seqlen: int


class UnifiedRadixCache:
    page_size = 128
    disable = False
    is_mamba_enabled = True
    is_swa_enabled = True
    enable_mamba_extra_buffer = True

    def supports_prefix_sharing(self):
        return True


def fixture(n=32768, prefix=24576):
    req = NS(origin_input_ids=range(n), full_untruncated_fill_ids=range(n),
             prefix_len=prefix, extend_end=n, extend_len=n-prefix,
             session=None, session_id=None, return_logprob=False,
             input_embeds=None, positional_embed_overrides=None, skip_radix_cache_insert=False,
             is_dllm=lambda: False, multimodal_inputs=None, mamba_branching_seqlen=None,
             kv=NS(mamba_next_track_idx=1))
    batch = NS(tree_cache=UnifiedRadixCache(),
               model_config=NS(hf_config=NS(model_type="inkling2_loop"), hf_text_config=NS(mamba_chunk_size=64)),
               req_to_token_pool=None, token_to_kv_pool_allocator=None)
    parallel = NS(dcp_enabled=False, tp_size=1, pp_size=1)
    spec = NS(speculative_algorithm=NS(name="DFLASH"))
    env = dict(Optional=Optional, get_parallel=lambda: parallel, get_spec=lambda: spec,
               get_disagg=lambda: NS(disaggregation_mode="null"),
               mamba_cache_chunk_size=lambda: 128, mamba_checkpoint_grid=lambda page: 128,
               get_exec=lambda: NS(mamba=NS(enable_mamba_extra_buffer_lazy=True)),
               TrackingAdvance=lambda **kw: NS(**kw),
               _MambaRadixCacheV2TrackEntry=Entry, Req=object)
    def advance(req, tracking):
        req.kv.mamba_last_track_seqlen = tracking.boundary
    env["kv_storage_of"] = lambda *a: NS(advance=advance)
    source = (SOURCE / "srt/managers/schedule_batch.py").read_text()
    for name in ("prefill_checkpoint_boundary", "branch_checkpoint",
                 "ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend"):
        exec(textwrap.dedent(_sources.segment(source, name)), env)
    mod = NS(**env)
    orig = env[rh.METHOD]
    return batch, req, mod, orig


class TestRehit(unittest.TestCase):
    def test_pinned_scheduler_selects_real_interior_window(self):
        for n in (8192, 32000, 32768, 262144):
            batch, req, mod, orig = fixture(n, (n-1)//8192*8192)
            stock = orig(batch, req)
            self.assertEqual(req.kv.mamba_last_track_seqlen, n)
            result = rh.make_prepare(orig, mod)(batch, req)
            self.assertTrue(result.track_mask)
            self.assertEqual(result.track_position, stock.track_position)
            self.assertEqual(result.track_seqlen, n-128+1)
            self.assertEqual(req.kv.mamba_last_track_seqlen, n-128)
            self.assertIsNone(req.mamba_branching_seqlen)
            # The pinned gather floors the +1 selector to the cache grid.
            relative = (result.track_seqlen-req.prefix_len)//128*128
            self.assertEqual(relative+req.prefix_len, n-128)
            self.assertGreaterEqual(relative-3, 0)
            self.assertLess(relative, req.extend_len)

    def test_unaligned_and_short_prompts_keep_stock_metadata(self):
        for n in (4096, 32767, 32769, 32895, 30000, 262143, 262145, 262271):
            batch, req, mod, orig = fixture(n, 0 if n<8192 else n//8192*8192-8192)
            stock = orig(batch, req)
            self.assertEqual(rh.make_prepare(orig, mod)(batch, req), stock)

    def test_no_interior_page_or_offgrid_prefix(self):
        for prefix in (32640, 32700):
            batch, req, mod, orig = fixture(prefix=prefix)
            self.assertIsNone(rh.boundary(batch, req, mod))

    def test_scope_and_existing_branch_priority(self):
        changes = [("session", object()), ("session_id", "x"), ("return_logprob", True),
                   ("multimodal_inputs", object()), ("mamba_branching_seqlen", 30080),
                   ("input_embeds", object()), ("positional_embed_overrides", object()),
                   ("skip_radix_cache_insert", True),
                   ("is_dllm", lambda: True)]
        for key, value in changes:
            batch, req, mod, orig = fixture()
            setattr(req, key, value)
            self.assertIsNone(rh.boundary(batch, req, mod), key)
        for key in ("disable", "cache_controller", "linker"):
            batch, req, mod, orig = fixture()
            setattr(batch.tree_cache, key, True)
            self.assertIsNone(rh.boundary(batch, req, mod), key)
        for name, value in (("tp_size", 2), ("pp_size", 2), ("dcp_enabled", True)):
            batch, req, mod, orig = fixture()
            setattr(mod.get_parallel(), name, value)
            self.assertIsNone(rh.boundary(batch, req, mod))
        batch, req, mod, orig = fixture()
        batch.model_config.hf_config.model_type = "other"
        self.assertIsNone(rh.boundary(batch, req, mod))
        batch, req, mod, orig = fixture()
        mod.get_disagg = lambda: NS(disaggregation_mode="prefill")
        self.assertIsNone(rh.boundary(batch, req, mod))

    def test_effective_prefix_tail_cutoff(self):
        from unittest import mock
        batch, req, mod, orig = fixture()
        old = rh.STATE["min_prompt"]
        rh.STATE["min_prompt"] = 32768
        try:
            self.assertIsNone(rh.boundary(batch, req, mod))
        finally:
            rh.STATE["min_prompt"] = old
        saved = dict(rh.STATE)
        try:
            for raw, expected in (("", 4096), ("   ", 4096), ("\t\n", 4096),
                                  (" 32768 ", 32768), ("0", 4096)):
                with self.subTest(raw=raw), mock.patch.object(rh._hook, "when_imported"):
                    rh.STATE["installed"] = False
                    self.assertTrue(rh.install({"INKLING_REHIT": "1",
                        "INKLING_DFLASH_PREFIX_TAIL_MAX_INPUT": raw}, root=SOURCE))
                    self.assertEqual(rh.STATE["min_prompt"], expected)
        finally:
            rh.STATE.clear()
            rh.STATE.update(saved)

    def test_runtime_config_string_algorithm(self):
        # get_spec() returns the resolved _ConfigBag, whose algorithm is the
        # CLI string, rather than the worker's SpeculativeAlgorithm enum.
        batch, req, mod, orig = fixture()
        mod.get_spec().speculative_algorithm = "DFLASH"
        result = rh.make_prepare(orig, mod)(batch, req)
        self.assertEqual(result.track_seqlen, 32641)
        self.assertEqual(req.kv.mamba_last_track_seqlen, 32640)
        for value in ("EAGLE", "", None):
            mod.get_spec().speculative_algorithm = value
            self.assertIsNone(rh.boundary(batch, req, mod))
        batch, req, mod, orig = fixture()
        mod.get_spec().speculative_algorithm.name = "EAGLE"
        self.assertIsNone(rh.boundary(batch, req, mod))

    def test_restores_branch_on_failure(self):
        batch, req, mod, _ = fixture()
        def fail(batch, req):
            self.assertEqual(req.mamba_branching_seqlen, 32640)
            raise RuntimeError("original failure")
        with self.assertRaisesRegex(RuntimeError, "original failure"):
            rh.make_prepare(fail, mod)(batch, req)
        self.assertIsNone(req.mamba_branching_seqlen)

    def test_switch_and_signature_fail_closed(self):
        self.assertFalse(rh.install({"INKLING_REHIT": "0"}))
        self.assertFalse(rh.install({}))
        with self.assertRaises(rh.RehitFatal):
            rh.install({"INKLING_REHIT": "yes"})
        with self.assertRaises(rh.RehitFatal):
            rh.patch(NS(ScheduleBatch=type("Bad", (), {rh.METHOD: lambda self: None})))
        with self.assertRaises(rh.RehitFatal):
            rh.patch(NS(ScheduleBatch=type("Bad", (), {rh.METHOD: lambda self, *, req: None})))
        with self.assertRaises(rh.RehitFatal):
            rh.patch(NS())
        with self.assertRaises(rh.RehitFatal):
            rh.patch(NS(ScheduleBatch=type("Bad", (), {rh.METHOD: 1})))
        with self.assertRaises(rh.RehitFatal):
            _sources.check(SOURCE / "absent")

    def test_failed_import_callback_remains_armed(self):
        from inkling_rehit import _hook
        import importlib
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "rehit_bad_import.py").write_text("value = 1\n")
            sys.path.insert(0, tmp)
            def fail(mod):
                raise rh.RehitFatal("retry must fail")
            _hook.when_imported("rehit_bad_import", fail)
            try:
                for _ in range(2):
                    with self.assertRaises(rh.RehitFatal):
                        importlib.import_module("rehit_bad_import")
                    self.assertIn("rehit_bad_import", _hook.pending())
            finally:
                sys.path.remove(tmp)
                _hook._callbacks.pop("rehit_bad_import", None)

    def test_both_depth_and_gather_are_pinned(self):
        import json
        pins = json.loads(Path(_sources.__file__).with_name("sources.json").read_text())
        for rel, names in pins.items():
            local = SOURCE / rel
            for name, want in names.items():
                self.assertEqual(_sources.digest(local.read_text(), name), want)


if __name__ == "__main__":
    unittest.main()

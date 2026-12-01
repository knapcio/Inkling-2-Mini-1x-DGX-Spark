# Copyright 2023-2024 SGLang Team
# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Read-only excerpts from the pinned SGLang image, used for compatibility tests.

def prefill_checkpoint_boundary(
    prefix_len: int, extend_len: int, checkpoint_grid: int
) -> Optional[int]:
    """Depth a prefill extend checkpoints at without DCP: the last whole
    ``checkpoint_grid`` multiple past the prefix; None (no checkpoint, so no
    window row retires behind one) for an extend shorter than the grid."""
    if extend_len < checkpoint_grid:
        return None
    return prefix_len + extend_len // checkpoint_grid * checkpoint_grid


def branch_checkpoint(
    prefix_len: int,
    branching_seqlen: Optional[int],
    track_seqlen: int,
    cache_chunk_size: int,
) -> Optional[int]:
    """The branch depth (`branching_checkpoint_depth`) an extend tracks instead
    of its own checkpoint, when it lies inside the extend before ``track_seqlen``
    on the state-chunk grid past the prefix; else None."""
    if branching_seqlen is None:
        return None
    if (
        prefix_len < branching_seqlen < track_seqlen
        and (branching_seqlen - prefix_len) % cache_chunk_size == 0
    ):
        return branching_seqlen
    return None


class ScheduleBatch:
    def _mamba_radix_cache_v2_req_prepare_for_extend(
        self,
        req: Req,
    ) -> _MambaRadixCacheV2TrackEntry:
        cache_chunk_size = mamba_cache_chunk_size()
        state_chunk_size = getattr(
            self.model_config.hf_text_config, "mamba_chunk_size", 64
        )
        # Donated depth must land on the actual DCP-widened radix page, while
        # kernel snapshots stay on the cache chunk grid.
        checkpoint_grid = mamba_checkpoint_grid(self.tree_cache.page_size)

        def _force_track_h(i: int) -> int:
            # h is indexed relative to the extend start, so check that offset.
            assert (i - req.prefix_len) % cache_chunk_size == 0, (
                f"The force track calculation only handles last-position or "
                f"unaligned seqlens, so it needs a chunk-aligned offset to "
                f"start from. But i={i} prefix_len={req.prefix_len} "
                f"chunk_size={cache_chunk_size} checkpoint_grid={checkpoint_grid}"
            )
            # There are 3 cases for mamba_track_seqlen passed to mamba_track_seqlens_cpu:
            # 1) aligned with cache_chunk_size-> retrieve from last_recurrent_state
            #    a) is the last position -> retrieve from last_recurrent_state
            #    b) is NOT the last position -> retrieve from h
            # 2) unaligned with cache_chunk_size -> retrieve from h
            # Currently, the math calculation only supports case 1a and 2. So for 1b, we need to add 1
            # to force the math calculation to retrieve the correct mamba state from h.
            return i + 1

        prefix_len = req.prefix_len
        seq_end = req.extend_end
        if get_parallel().dcp_enabled:
            # DCP widens radix pages beyond scheduler chunk boundaries. Pick an
            # absolute page depth only when the kernel produced an h snapshot.
            mamba_track_seqlen_aligned = (seq_end // checkpoint_grid) * checkpoint_grid
            mask = (
                mamba_track_seqlen_aligned > prefix_len
                and (mamba_track_seqlen_aligned - prefix_len) % cache_chunk_size == 0
            )
        else:
            # Chunked prefill can leave an active request off the absolute
            # checkpoint grid. Without DCP, keep tracking snapshots relative to
            # that request prefix so later chunks can continue donating states.
            boundary = prefill_checkpoint_boundary(
                prefix_len, req.extend_len, checkpoint_grid
            )
            mask = boundary is not None
            mamba_track_seqlen_aligned = prefix_len if boundary is None else boundary
        track_position = req.kv.mamba_next_track_idx
        mamba_track_seqlen = -1
        if mask:
            # mamba_track_seqlen is used to calculate the indices to track in
            # hybrid_linear_attn_backend's _init_track_ssm_indices. Due to the
            # fact that the ssm state between aligned and non-aligned are retrieved differently,
            # if 1) last pos and 2) is aligned, then retrieved from the last_recurrent_state,
            # otherwise retrieved from h (i.e. unaligned).
            # We need to pass the non-aligned seqlen to the calculation. Even though
            # we pass in mamba_track_seqlen, the actual tracked seqlen is mamba_last_track_seqlen.
            mamba_track_seqlen = seq_end

            # A coarser checkpoint grid may not be a model-state boundary, so
            # force retrieval from the intermediate h state in that case.
            mamba_track_fla_chunk_aligned = (
                req.prefix_len + (req.extend_len // state_chunk_size) * state_chunk_size
            )
            if mamba_track_fla_chunk_aligned != mamba_track_seqlen_aligned:
                # We want to track mamba_track_seqlen_aligned, and it's not the last position,
                # so we need to add 1 to the seqlen to retrieve the correct mamba state from h.
                mamba_track_seqlen = _force_track_h(mamba_track_seqlen_aligned)

            # Track the branching point instead, if it lies within this extend.
            branch = branch_checkpoint(
                req.prefix_len,
                req.mamba_branching_seqlen,
                mamba_track_seqlen,
                cache_chunk_size,
            )
            if branch is not None:
                # We want to track mamba_track_seqlen_aligned, and it's not the last position,
                # so we need to add 1 to the seqlen to retrieve the correct mamba state from h.
                # See _force_track_h() for more details.
                mamba_track_seqlen = _force_track_h(branch)
                mamba_track_seqlen_aligned = branch
            kv_storage_of(
                self.req_to_token_pool, self.token_to_kv_pool_allocator
            ).advance(
                req,
                tracking=TrackingAdvance(
                    boundary=mamba_track_seqlen_aligned,
                    last_position=track_position,
                    next_position=track_position
                    if get_exec().mamba.enable_mamba_extra_buffer_lazy
                    else self.req_to_token_pool.get_mamba_ping_pong_other_idx(
                        track_position
                    ),
                ),
            )

        return _MambaRadixCacheV2TrackEntry(
            track_mask=mask,
            track_position=track_position,
            track_seqlen=mamba_track_seqlen,
        )


class Req:
    def _compute_max_prefix_len(self, input_len: int) -> int:
        # NOTE: the matched length is at most 1 less than the input length to enable logprob computation
        max_prefix_len = input_len - 1
        if (
            self.dllm_config is not None
            and self.dllm_config.requires_separate_context_encoding
        ):
            max_prefix_len = min(max_prefix_len, self.dllm_block_offset)
        if self.return_logprob and self.logprob_start_len >= 0:
            max_prefix_len = min(max_prefix_len, self.logprob_start_len)
        if self.is_dllm():
            # Appended masks and a partial prompt/output block are not reusable
            # KV: bidirectional attention depends on the rest of that block.
            # Bound the lookup by real tokens, even if another cached prompt
            # happens to contain the same token IDs as our synthetic masks.
            block_size = self.dllm_config.block_size
            committed_len = len(self.origin_input_ids) + len(self.output_ids)
            max_prefix_len = min(max_prefix_len, committed_len)
            max_prefix_len = max_prefix_len // block_size * block_size
        return max(max_prefix_len, 0)

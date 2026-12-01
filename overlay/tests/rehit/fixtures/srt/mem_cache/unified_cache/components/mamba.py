# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Read-only excerpts from the pinned SGLang image, used for compatibility tests.



class MambaComponent:
    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> Optional[int]:
        if self.cache.enable_mamba_extra_buffer:
            cache_len = req.kv.mamba_last_track_seqlen
        else:
            cache_len = token_ids_len
            # ReplaySSM (no_buffer): `temporal[slot]` lags the live state by the
            # slot's unflushed ring depth (`write_pos`), so on request finish cap
            # the donate to the last flush boundary (where temporal is current)
            # and reset the cursor, keeping the donated checkpoint consistent with
            # its key length. page_size is asserted == 1, so no realign.
            if is_finished:
                storage, sub_pool = self._state()
                cache_len -= storage.settle_replay(sub_pool, req.kv.mamba_pool_idx)

        if is_finished:
            if cache_len is None:
                cache_len = 0
            if self.cache.enable_mamba_extra_buffer:
                checkpoint = self._select_finished_checkpoint(req, token_ids_len)
                if checkpoint is None:
                    return 0
                cache_len, keep_idx = checkpoint
                if not self._mamba_host_only_checkpoint():
                    insert_params.mamba_keep_idx = keep_idx
                active_value = (
                    req.kv.mamba_ping_pong_track_buffer[keep_idx].unsqueeze(-1).clone()
                )
            else:
                active_value = req.kv.mamba_pool_idx.unsqueeze(-1).clone()
            if self._mamba_host_only_checkpoint():
                self._stash_host_checkpoint_source(insert_params, active_value)
                return cache_len
            if self.quantizes_checkpoints:
                insert_params.mamba_value = self._commit_int8_checkpoint(active_value)
            else:
                insert_params.mamba_value = active_value
            return cache_len
        else:
            if cache_len is None:
                return 0
            if self._defers_checkpoint(req, token_ids_len, cache_len):
                insert_params.mamba_checkpoint_deferred = True
                return 0
            if self._mamba_host_only_checkpoint():
                if self.cache.enable_mamba_extra_buffer:
                    keep_idx = (
                        self.cache.req_to_token_pool.get_mamba_ping_pong_keep_idx(req)
                    )
                    src_slot = req.kv.mamba_ping_pong_track_buffer[keep_idx]
                else:
                    src_slot = req.kv.mamba_pool_idx
                if int(src_slot.reshape(-1)[0].item()) < 0:
                    return 0
                self._stash_host_checkpoint_source(insert_params, src_slot)
                return cache_len
            # Donate the mamba index to the radix cache instead of copying.
            if self.quantizes_checkpoints:
                if self.cache.enable_mamba_extra_buffer:
                    new_slot = self._try_alloc_mamba_slot(req)
                    if new_slot is None:
                        return 0
                    storage, sub_pool = self._state()
                    src_active = storage.donate_tracking_slot(sub_pool, req, new_slot)
                    mamba_value_donated = self._commit_int8_checkpoint(src_active)
                    storage.free_state_slots(sub_pool, src_active)
                else:
                    mamba_value_donated = self._commit_int8_checkpoint(
                        req.kv.mamba_pool_idx.view(-1)
                    )
            elif self.cache.enable_mamba_extra_buffer:
                new_slot = self._try_alloc_mamba_slot(req)
                if new_slot is None:
                    return 0
                storage, sub_pool = self._state()
                mamba_value_donated = storage.donate_tracking_slot(
                    sub_pool, req, new_slot
                )
            else:
                mamba_value_donated = self._try_alloc_mamba_slot(req)
                if mamba_value_donated is None:
                    return 0
                storage, sub_pool = self._state()
                storage.copy_state(
                    sub_pool, req.kv.mamba_pool_idx.unsqueeze(0), mamba_value_donated
                )
            insert_params.mamba_value = mamba_value_donated
            return cache_len


    def _defers_checkpoint(
        self, req: Req, token_ids_len: int, checkpoint_len: int
    ) -> bool:
        """Below checkpoint level 3 a running request publishes a state only at
        its branching point or, on a PD prefill worker, once its prompt is complete.
        A sliding-window tree keeps every chunk: prefill frees window rows only
        behind a checkpoint the tree takes."""
        if self.checkpoints_level >= 3 or self.cache.is_swa_enabled:
            return False
        # TODO: Publish streaming sessions' first-prompt FULL KV when KV-only
        # checkpoints are supported. Session handoff bypasses final insertion,
        # so deferred prompts currently remain private to their session.
        branching_seqlen = req.mamba_branching_seqlen
        if branching_seqlen is not None and checkpoint_len == branching_seqlen:
            return False
        return not (
            get_disagg().disaggregation_mode == "prefill"
            and token_ids_len >= len(req.origin_input_ids)
        )

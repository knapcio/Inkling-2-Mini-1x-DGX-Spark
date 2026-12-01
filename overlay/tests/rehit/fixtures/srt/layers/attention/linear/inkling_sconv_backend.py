# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Read-only excerpts from the pinned SGLang image, used for compatibility tests.



class InklingShortConvAttnBackend:
    def _refresh_track_conv_indices(
        self, forward_batch: ForwardBatch, on_graph_path: bool
    ):
        """Input positions of the conv windows to snapshot for prefix caching: the
        last ``conv_kernel - 1`` tokens up to the last complete
        ``mamba_cache_chunk_size`` boundary.

        The padded tail is ZEROED, not left stale: the captured gather reads all
        ``batch_size`` rows while the track lengths cover only live requests, and
        every row it may read must index inside *this* replay's token buffer.
        """
        if forward_batch.forward_mode.is_draft_extend_v2():
            # Draft extend snapshots the accepted window in its own cache update.
            # Inert prefill tracking would overwrite its checkpoint destinations.
            self.sconv_metadata.track_conv_indices = None
            return
        if forward_batch.mamba_track_mask is None:
            if not on_graph_path:
                self.sconv_metadata.track_conv_indices = None
                return
            # Graph capture must still launch the track scatter (see the inert
            # buffers in __init__).
            rows = forward_batch.batch_size
            forward_batch.mamba_track_mask = self._graph_track_inert_mask[:rows]
            forward_batch.mamba_track_indices = self._graph_track_inert_indices[:rows]
            self.sconv_metadata.track_cache_indices = self._graph_track_inert_indices[
                :rows
            ]
            forward_batch.mamba_track_seqlens = self._graph_track_inert_seqlens[:rows]
        rows = forward_batch.batch_size
        query_start_loc = self.sconv_metadata.query_start_loc
        # A capture batch is built directly rather than through
        # ForwardBatch.init_new, so it carries no prefix lengths; its rows are
        # masked off, so zeros keep the indices in bounds. A replayed or eager
        # batch always has them, and must still fail rather than track against
        # an invented prefix.
        prefix_lens = forward_batch.extend_prefix_lens
        track_seqlens = forward_batch.mamba_track_seqlens
        assert query_start_loc is not None and track_seqlens is not None
        assert prefix_lens is not None or on_graph_path
        live = min(
            rows,
            track_seqlens.shape[0],
            prefix_lens.shape[0] if prefix_lens is not None else rows,
        )

        if on_graph_path:
            assert rows <= self._graph_track_conv_indices.shape[0], (
                f"track-index buffer too small for a captured shape: rows={rows} "
                f"vs bound {self._graph_track_conv_indices.shape[0]}"
            )
            out = self._graph_track_conv_indices[:rows]
        else:
            out = torch.empty(
                (rows, self.conv_state_len),
                dtype=torch.int64,
                device=query_start_loc.device,
            )

        if is_cuda() and query_start_loc.is_cuda:
            fill_track_conv_indices(
                query_start_loc=query_start_loc,
                track_seqlens=track_seqlens,
                prefix_lens=prefix_lens,
                output=out,
                live=live,
                chunk_size=self.mamba_cache_chunk_size,
            )
            self.sconv_metadata.track_conv_indices = out
            return

        if prefix_lens is None:
            prefix_lens = torch.zeros_like(track_seqlens)

        lens_to_track = forward_batch.mamba_track_seqlens[:live] - prefix_lens[:live]
        chunk_aligned = (
            lens_to_track // self.mamba_cache_chunk_size
        ) * self.mamba_cache_chunk_size
        start_indices = query_start_loc[:live] + chunk_aligned - self.conv_state_len

        torch.add(
            start_indices.unsqueeze(-1).to(torch.int64),
            self._track_window_offsets,
            out=out[:live],
        )
        # 1-element tensors, never [-1]: a 0-d -> Python conversion would sync.
        torch.clamp(
            out[:live],
            min=self._track_index_floor,
            max=query_start_loc[-1:].to(torch.int64) - 1,
            out=out[:live],
        )
        if live < rows:
            out[live:].zero_()
        self.sconv_metadata.track_conv_indices = out

# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Read-only excerpts from the pinned SGLang image, used for compatibility tests.



class ShortConvolution:
    def forward(self, hidden_states, positions, forward_batch, *, dynamic_input=None):
        mode = forward_batch.forward_mode
        if not (mode.is_decode() or mode.is_extend()):
            raise NotImplementedError(
                "Short convolution supports prefill, decode, and target verification"
            )
        meta = self._conv_state(forward_batch)
        cache = self._sconv_cache()
        if self.is_dynamic:
            assert dynamic_input is not None
            weight = self.static_w
            dynamic_weights = linear(
                dynamic_input.to(hidden_states.dtype),
                self.weight_proj.to(hidden_states.dtype),
            ).view(hidden_states.shape[0], self.n_heads, self.kernel_size[0])
        else:
            assert dynamic_input is None
            weight, dynamic_weights = self._weight_2d(), None
        decode, verify = mode.is_decode(), mode.is_target_verify()
        extend = not decode and not verify
        if extend:
            self._prepare_extend_sconv_cache(
                forward_batch, cache, hidden_states, meta.track_conv_indices
            )
        output = short_convolution(
            hidden_states,
            weight,
            cache,
            meta.precomputed,
            dynamic_weights=dynamic_weights,
            decode=decode,
            track_mask=forward_batch.mamba_track_mask if decode else None,
            track_indices=meta.track_cache_indices if decode else None,
            window=self._intermediate_window() if verify else None,
        )
        if extend:
            update_sconv_cache(
                x=hidden_states,
                sconv_cache=cache,
                cache_indices=meta.cache_indices,
                has_initial_state=meta.has_initial_state,
                query_start_loc=meta.query_start_loc,
            )
        return output

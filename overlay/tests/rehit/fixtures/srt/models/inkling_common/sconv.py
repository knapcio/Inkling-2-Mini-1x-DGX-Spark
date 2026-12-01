# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Read-only excerpts from the pinned SGLang image, used for compatibility tests.

def fused_gather_scatter_to_sconv_cache(
    hidden_states: torch.Tensor,  # [T, D]
    sconv_cache: torch.Tensor,  # [pool, W-1, D]
    track_conv_indices: torch.Tensor,  # [B, W-1] int (any int dtype/strides)
    mask: torch.Tensor,  # [B] bool
    dst_indices: torch.Tensor,  # [B] int (any int dtype/strides)
) -> None:
    """Fused replacement for: hidden_states[track_conv_indices].contiguous() + copy_if_needed.

    Writes masked rows from hidden_states directly into sconv_cache without
    allocating the intermediate [B, W-1, D] gather buffer.

    The index-tensor dtype casts (`.to(int32/int64)`) and `.contiguous()` are
    folded INTO the kernel: it reads track_conv_indices / dst_indices at their
    native dtype and strides and casts to int64 internally, eliminating the
    separate cast/contiguous kernel launches.
    """
    D = hidden_states.shape[-1]
    W_minus_1 = sconv_cache.shape[1]
    BLOCK_D = min(triton.next_power_of_2(D), 1024)
    B = mask.shape[0]

    if (
        is_cuda()
        and hidden_states.dtype == torch.bfloat16
        and D % 2 == 0
        and hidden_states.stride(-1) == 1
        and sconv_cache.stride(2) == 1
    ):
        from sglang.kernels.ops.mamba.inkling_sconv import (
            fused_gather_scatter_to_sconv_cache as _cuda_gs,
        )

        _cuda_gs(
            hidden_states,
            sconv_cache,
            track_conv_indices.to(torch.int32),
            mask,
            dst_indices.to(torch.int64),
        )
        return

    grid = (B, triton.cdiv(D, BLOCK_D))
    _fused_gather_scatter_to_sconv_cache_kernel[grid](
        hidden_states,
        sconv_cache,
        track_conv_indices,
        mask,
        dst_indices,
        hidden_states.stride(0),
        sconv_cache.stride(0),
        sconv_cache.stride(1),
        track_conv_indices.stride(0),
        track_conv_indices.stride(1),
        dst_indices.stride(0),
        D,
        W_MINUS_1=W_minus_1,
        BLOCK_D=BLOCK_D,
    )


class ShortConvolution:
    def _prepare_extend_sconv_cache(
        self,
        forward_batch: ForwardBatch,
        sconv_cache: torch.Tensor,
        hidden_states: torch.Tensor,
        track_conv_indices: torch.Tensor | None,
    ):
        if track_conv_indices is not None:
            # Fused gather->scatter straight into sconv_cache, with no intermediate
            # [B, W-1, D] buffer.
            fused_gather_scatter_to_sconv_cache(
                hidden_states=hidden_states,
                sconv_cache=sconv_cache,
                track_conv_indices=track_conv_indices,
                mask=forward_batch.mamba_track_mask,
                dst_indices=self._conv_state(forward_batch).track_cache_indices,
            )

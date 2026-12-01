# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Read-only excerpts from the pinned SGLang image, used for compatibility tests.

@cache_once
def _jit_gather_scatter_sconv_module(w1: int, dtype: torch.dtype) -> Module:
    args = make_cpp_args(w1, dtype)
    return load_jit(
        "inkling_gather_scatter_sconv",
        *args,
        cuda_files=["inkling/gather_scatter_sconv.cuh"],
        cuda_wrappers=[("gather_scatter", f"GatherScatterSconvKernel<{args}>::run")],
    )


def fused_gather_scatter_to_sconv_cache(
    hidden_states: torch.Tensor,
    sconv_cache: torch.Tensor,
    track_conv_indices: torch.Tensor,
    mask: torch.Tensor,
    dst_indices: torch.Tensor,
) -> None:
    """Gather selected hidden-state rows into the convolution cache.

    Scatters masked rows ``hidden_states[track_conv_indices[b, w]]`` into
    ``sconv_cache[dst_indices[b], w]`` in-place; masked-out lanes untouched.
    Bit-exact copy. (track int32, dst int64, per the model contract.)
    """
    W1 = sconv_cache.shape[1]
    module = _jit_gather_scatter_sconv_module(W1, hidden_states.dtype)
    module.gather_scatter(
        hidden_states, sconv_cache, track_conv_indices, mask, dst_indices
    )

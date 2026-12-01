# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Read-only excerpts from the pinned SGLang image, used for compatibility tests.

def mamba_cache_chunk_size(server_args: Any) -> int:
    # For mamba cache with extra buffer, the chunk size is the max of FLA_CHUNK_SIZE
    # (or mamba_chunk_size if it is defined in the model's config) and page_size.
    # It is used to determine the caching point in a sequence during prefill.
    # A pre-seeded `_mamba_cache_chunk_size` (fixtures supply one so a dummy
    # model never loads an HF config) is honored as-is; otherwise the memo
    # is only kept once the record is resolved, because `page_size` below
    # is resolution-written.
    from sglang.srt.arg_groups.model_override_base import model_config_of

    if not hasattr(server_args, "_mamba_cache_chunk_size"):
        try:
            from sglang.kernels.ops.attention.fla.chunk_delta_h import (
                CHUNK_SIZE as FLA_CHUNK_SIZE,
            )
        except ImportError:
            # Must match sglang.kernels.ops.attention.fla.chunk_delta_h.CHUNK_SIZE
            FLA_CHUNK_SIZE = 64

        hf_config = model_config_of(server_args).hf_config
        chunk_size = getattr(hf_config, "mamba_chunk_size", FLA_CHUNK_SIZE)
        page_size = resolved_view(server_args).page_size
        assert max(chunk_size, page_size) % min(chunk_size, page_size) == 0, (
            f"For SSM models, either chunk_size or page_size must be divisible by the other, got {chunk_size=}, {page_size=}"
        )
        if not getattr(server_args, "_resolution_finished", False):
            return max(chunk_size, page_size)
        server_args._mamba_cache_chunk_size = max(chunk_size, page_size)
    return server_args._mamba_cache_chunk_size

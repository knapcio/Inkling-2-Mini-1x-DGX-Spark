# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Read-only excerpts from the pinned SGLang image, used for compatibility tests.



class Inkling2DecoderLayer:
    def forward(self, state, positions, forward_batch, *, pass_idx=0, messages=None):
        conv_layer_id = self.config.conv_layer_id(self.layer_id, pass_idx)
        with (
            self.attn_sconv.state_layer_override(conv_layer_id),
            self.mlp_sconv.state_layer_override(conv_layer_id),
        ):
            self._forward(state, positions, forward_batch, pass_idx, messages)


class Inkling2CausalLLM:
    def _run_loop(self, state, positions, forward_batch, captures):
        """Prelude once, the core num_passes times, then the coda once.

        Every pass starts from the prelude's residual stream; later passes see the
        previous pass only through messages read from the blocks it wrote.
        """
        core = self.config.loop_core_layers
        num_passes = self.config.loop_config["num_passes"]
        for i, layer in enumerate(self.layers[: core.start]):
            self._capture(captures, i, state)
            layer(state, positions, forward_batch)
        prelude_partial, prelude_blocks = state.partial, list(state.blocks)
        messages = None
        for pass_idx in range(num_passes):
            if pass_idx:
                bank = (*state.blocks[len(prelude_blocks) + 1 :], state.partial)
                messages = LoopMessageBank(bank, self.loop_scaled_queries)
                state = Inkling2AttnResState(
                    self.attn_res, prelude_partial, list(prelude_blocks)
                )
            first_visit = core.start + pass_idx * len(core)
            for offset, layer in enumerate(self.layers[core.start : core.stop]):
                self._capture(captures, first_visit + offset, state)
                layer(
                    state,
                    positions,
                    forward_batch,
                    pass_idx=pass_idx,
                    messages=messages,
                )
        coda_first_visit = core.start + num_passes * len(core)
        for offset, layer in enumerate(self.layers[core.stop :]):
            self._capture(captures, coda_first_visit + offset, state)
            layer(state, positions, forward_batch)
        return state

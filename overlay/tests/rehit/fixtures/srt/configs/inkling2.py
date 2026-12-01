# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Read-only excerpts from the pinned SGLang image, used for compatibility tests.



class Inkling2ModelConfig:
    def conv_layer_id(self, layer_id: int, pass_idx: int = 0) -> int:
        """Conv-state layer of a layer visit; every visit keeps its own."""
        if pass_idx == 0:
            return layer_id
        core = self.loop_core_layers
        assert layer_id in core and 0 < pass_idx < self.loop_config["num_passes"]
        return (
            self.num_hidden_layers + (pass_idx - 1) * len(core) + layer_id - core.start
        )

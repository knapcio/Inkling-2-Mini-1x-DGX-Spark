# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Read-only excerpts from the pinned SGLang image, used for compatibility tests.



class Inkling2Attention:
    def forward(self, hidden_states, positions, forward_batch, *, pass_idx=0):
        index = self.pass_attn_index[pass_idx]
        attn = self.attn[index] if isinstance(self.attn, nn.ModuleList) else self.attn
        attn_padded = None if self.attn_padded is None else self.attn_padded[index]
        conv_layer_id = self.conv_layer_ids[pass_idx]
        with (
            self.k_sconv.state_layer_override(conv_layer_id),
            self.v_sconv.state_layer_override(conv_layer_id),
        ):
            return self._forward(
                hidden_states,
                positions,
                forward_batch,
                attn=attn,
                attn_padded=attn_padded,
            )

#pragma once
#include "core/tensor.hpp"
#include "loader/weights.hpp"
#include "models/qwen3/config.hpp"
#include <vector>

namespace inference::models::qwen3 {
    struct Attention {
        Tensor q_proj;
        Tensor k_proj;
        Tensor v_proj;
        Tensor o_proj;
        Tensor q_norm;
        Tensor k_norm;

        [[nodiscard]] static Attention load(Weights weights) {
            return {
                .q_proj = weights.take("q_proj.weight"),
                .k_proj = weights.take("k_proj.weight"),
                .v_proj = weights.take("v_proj.weight"),
                .o_proj = weights.take("o_proj.weight"),
                .q_norm = weights.take("q_norm.weight"),
                .k_norm = weights.take("k_norm.weight"),
            };
        }
    };

    struct Mlp {
        Tensor gate_proj;
        Tensor up_proj;
        Tensor down_proj;

        [[nodiscard]] static Mlp load(Weights weights) {
            return {
                .gate_proj = weights.take("gate_proj.weight"),
                .up_proj = weights.take("up_proj.weight"),
                .down_proj = weights.take("down_proj.weight"),
            };
        }
    };

    struct Layer {
        Tensor input_layernorm;
        Attention self_attn;
        Tensor post_attention_layernorm;
        Mlp mlp;

        [[nodiscard]] static Layer load(Weights weights) {
            return {
                .input_layernorm = weights.take("input_layernorm.weight"),
                .self_attn = Attention::load(weights.scope("self_attn")),
                .post_attention_layernorm = weights.take("post_attention_layernorm.weight"),
                .mlp = Mlp::load(weights.scope("mlp")),
            };
        }
    };

    struct Model {
        Config config;
        Tensor embed_tokens;
        Tensor norm;
        Tensor lm_head;
        std::vector<Layer> layers;

        [[nodiscard]] static Model load(const Config& config, Weights weights);
    };
} // namespace inference::models::qwen3

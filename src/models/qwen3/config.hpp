#pragma once
#include "types/dtype.hpp"
#include "types/token.hpp"
#include <cstddef>
#include <nlohmann/json_fwd.hpp>

namespace inference::models::qwen3 {
    struct Config {
        types::TokenId eos_token_id = 0;
        std::size_t head_dim = 0;
        std::size_t hidden_size = 0;
        std::size_t intermediate_size = 0;
        std::size_t max_position_embeddings = 0;
        std::size_t num_attention_heads = 0;
        std::size_t num_hidden_layers = 0;
        std::size_t num_key_value_heads = 0;
        std::size_t vocab_size = 0;
        float rms_norm_eps = 0.0f;
        float rope_theta = 0.0f;
        bool tie_word_embeddings = false;
        DType dtype = DType::BF16;

        [[nodiscard]] static Config from_json(const nlohmann::json& json);
    };
} // namespace inference::models::qwen3

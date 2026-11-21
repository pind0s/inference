#include "models/qwen3/config.hpp"
#include "types/token.hpp"
#include <nlohmann/json.hpp>
#include <string>

namespace inference::models::qwen3 {
    Config Config::from_json(const nlohmann::json& json) {
        const auto& dtype = json.contains("torch_dtype") ? json.at("torch_dtype") : json.at("dtype");

        return Config{
            .eos_token_id = json.at("eos_token_id").get<types::TokenId>(),
            .head_dim = json.at("head_dim").get<std::size_t>(),
            .hidden_size = json.at("hidden_size").get<std::size_t>(),
            .intermediate_size = json.at("intermediate_size").get<std::size_t>(),
            .max_position_embeddings = json.at("max_position_embeddings").get<std::size_t>(),
            .num_attention_heads = json.at("num_attention_heads").get<std::size_t>(),
            .num_hidden_layers = json.at("num_hidden_layers").get<std::size_t>(),
            .num_key_value_heads = json.at("num_key_value_heads").get<std::size_t>(),
            .vocab_size = json.at("vocab_size").get<std::size_t>(),
            .rms_norm_eps = json.at("rms_norm_eps").get<float>(),
            .rope_theta = json.at("rope_theta").get<float>(),
            .tie_word_embeddings = json.at("tie_word_embeddings").get<bool>(),
            .dtype = dtype_from_string(dtype.get<std::string>()),
        };
    }
} // namespace inference::models::qwen3

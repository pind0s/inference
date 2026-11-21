#include "models/qwen3/model.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include <format>
#include <ranges>
#include <utility>
#include <vector>

namespace inference::models::qwen3 {
    Model Model::load(const cuda::stream_ref stream, const Config& config, Weights weights, const std::size_t max_context) {
        auto model_weights = weights.scope("model");
        const auto layer_weights = model_weights.scope("layers");

        std::vector<Layer> layers;
        layers.reserve(config.num_hidden_layers);
        for (std::size_t index = 0; index < config.num_hidden_layers; ++index) {
            layers.push_back(Layer::load(layer_weights.scope(index)));
        }

        const auto embed_tokens = model_weights.take("embed_tokens.weight");
        const auto norm = model_weights.take("norm.weight");
        auto lm_head = weights.take("lm_head.weight");
        if (config.tie_word_embeddings) {
            lm_head = embed_tokens;
        }

        KvCache kv_cache{ .capacity = max_context };
        kv_cache.layers.reserve(config.num_hidden_layers);
        for (std::size_t index = 0; index < config.num_hidden_layers; ++index) {
            kv_cache.layers.push_back({
                .key = Tensor::empty<bf16>(stream, { max_context, config.num_key_value_heads, config.head_dim }),
                .value = Tensor::empty<bf16>(stream, { max_context, config.num_key_value_heads, config.head_dim }),
            });
        }

        return Model{
            .config = config,
            .embed_tokens = embed_tokens,
            .norm = norm,
            .lm_head = lm_head,
            .layers = std::move(layers),
            .kv_cache = std::move(kv_cache),
            .rope_cache = kernels::make_rope_cache(stream, max_context, config.head_dim, config.rope_theta),
            .scratch =
                Scratch{
                    .residual = Tensor::empty<bf16>(stream, { config.hidden_size }),
                    .hidden = Tensor::empty<bf16>(stream, { config.hidden_size }),
                    .query = Tensor::empty<bf16>(stream, { config.num_attention_heads, config.head_dim }),
                    .key = Tensor::empty<bf16>(stream, { config.num_key_value_heads, config.head_dim }),
                    .value = Tensor::empty<bf16>(stream, { config.num_key_value_heads, config.head_dim }),
                    .gate = Tensor::empty<bf16>(stream, { config.intermediate_size }),
                    .up = Tensor::empty<bf16>(stream, { config.intermediate_size }),
                    .logits = Tensor::empty<bf16>(stream, { config.vocab_size }),
                    .attention = kernels::make_flash_attention_scratch(stream, config.num_attention_heads, config.head_dim, max_context),
                },
        };
    }

    std::string Model::apply_chat_template(const std::string_view prompt) {
        return std::format("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", prompt);
    }

    void Model::forward(const cuda::stream_ref stream, const types::TokenId* token, types::TokenId* next_token, std::size_t* position) {
        kernels::embedding(stream, embed_tokens, scratch.residual, token);

        for (auto&& [layer, cache] : std::views::zip(layers, kv_cache.layers)) {
            kernels::rmsnorm(stream, scratch.residual, layer.input_layernorm, scratch.hidden, config.rms_norm_eps);

            kernels::matmul(stream, scratch.hidden, layer.self_attn.q_proj, scratch.query);
            kernels::matmul(stream, scratch.hidden, layer.self_attn.k_proj, scratch.key);
            kernels::matmul(stream, scratch.hidden, layer.self_attn.v_proj, scratch.value);

            kernels::qk_norm_rope(stream, scratch.query, scratch.key, scratch.value, layer.self_attn.q_norm, layer.self_attn.k_norm, cache.key,
                                  cache.value, rope_cache.view(), position, config.rms_norm_eps);

            kernels::flash_attention(stream, scratch.query, cache.key, cache.value, scratch.query, scratch.attention.view(), position);

            kernels::matmul(stream, scratch.query, layer.self_attn.o_proj, scratch.hidden);
            kernels::rmsnorm_add(stream, scratch.residual, scratch.hidden, layer.post_attention_layernorm, scratch.hidden, config.rms_norm_eps);

            kernels::matmul(stream, scratch.hidden, layer.mlp.gate_proj, scratch.gate);
            kernels::matmul(stream, scratch.hidden, layer.mlp.up_proj, scratch.up);
            kernels::silu(stream, scratch.gate, scratch.up, scratch.gate);

            kernels::matmul(stream, scratch.gate, layer.mlp.down_proj, scratch.hidden);
            kernels::add(stream, scratch.residual, scratch.hidden, scratch.residual);
        }

        kernels::rmsnorm(stream, scratch.residual, norm, scratch.hidden, config.rms_norm_eps);
        kernels::matmul(stream, scratch.hidden, lm_head, scratch.logits);
        kernels::argmax(stream, scratch.logits, next_token);
    }

    void Model::prefill(const cuda::stream_ref stream, const std::span<const types::TokenId> tokens, util::DeviceScalar<types::TokenId>& token,
                        util::DeviceScalar<std::size_t>& position) {
        for (std::size_t index = 0; index < tokens.size(); ++index) {
            token.to_device(tokens[index]);
            position.to_device(index);
            forward(stream, token.device_data(), token.device_data(), position.device_data());
        }
    }
} // namespace inference::models::qwen3

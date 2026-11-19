#include "models/qwen3/model.hpp"
#include <utility>
#include <vector>

namespace inference::models::qwen3 {
    Model Model::load(const Config& config, Weights weights) {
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

        return Model{
            .config = config,
            .embed_tokens = embed_tokens,
            .norm = norm,
            .lm_head = lm_head,
            .layers = std::move(layers),
        };
    }
} // namespace inference::models::qwen3

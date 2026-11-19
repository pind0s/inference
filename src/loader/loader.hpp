#pragma once
#include "loader/safetensors.hpp"
#include "loader/weights.hpp"
#include "tokenizer/tokenizer.hpp"
#include "util/files.hpp"
#include <filesystem>
#include <nlohmann/json.hpp>

namespace inference::loader {
    struct Pretrained {
        nlohmann::json config;
        Weights weights;
    };

    [[nodiscard]] inline Pretrained load_pretrained(const std::filesystem::path& directory, const cuda::stream_ref stream) {
        return Pretrained{
            .config = nlohmann::json::parse(util::read_file(directory / "config.json")),
            .weights = safetensors::load_weights(directory / "model.safetensors", stream),
        };
    }

    [[nodiscard]] inline tokenizer::Tokenizer load_tokenizer(const std::filesystem::path& directory) {
        return tokenizer::Tokenizer::from_json(nlohmann::json::parse(util::read_file(directory / "tokenizer.json")));
    }
} // namespace inference::loader

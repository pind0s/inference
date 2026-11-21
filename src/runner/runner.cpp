#include "runner/runner.hpp"
#include <format>
#include <stdexcept>
#include <utility>

namespace inference {
    Runner::Runner(const cuda::stream_ref stream, models::qwen3::Model model)
        : stream_(stream),
          model_(std::move(model)),
          token_(stream),
          position_(stream) { }

    types::TokenId Runner::prefill(const std::span<const types::TokenId> prompt) {
        if (prompt.size() >= capacity()) {
            throw std::length_error(std::format("Runner::prefill: prompt of {} tokens does not fit context of {}", prompt.size(), capacity()));
        }

        model_.prefill(stream_, prompt, token_, position_);
        length_ = prompt.size();

        return token_.to_host();
    }

    types::TokenId Runner::decode() {
        if (length_ >= capacity()) {
            throw std::length_error(std::format("Runner::decode: context of {} tokens is full", capacity()));
        }

        position_.to_device(length_);
        model_.forward(stream_, token_.device_data(), token_.device_data(), position_.device_data());
        ++length_;

        return token_.to_host();
    }
} // namespace inference

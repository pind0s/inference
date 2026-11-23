#include "runner/runner.hpp"
#include <format>
#include <stdexcept>
#include <utility>

namespace inference {
    Runner::Runner(const cuda::stream_ref stream, models::qwen3::Model model)
        : stream_(stream),
          model_(std::move(model)),
          token_(stream),
          position_(stream),
          graph_(stream) {
        graph_.start_capture();
        model_.forward(stream_, token_.device_data(), token_.device_data(), position_.device_data());
        graph_.end_capture();
    }

    types::TokenId Runner::prefill(const std::span<const types::TokenId> prompt) {
        if (prompt.size() >= capacity()) {
            throw std::length_error(std::format("Runner::prefill: prompt of {} tokens does not fit context of {}", prompt.size(), capacity()));
        }

        for (std::size_t index = 0; index < prompt.size(); ++index) {
            token_.to_device(prompt[index]);
            position_.to_device(index);
            graph_.replay();
        }
        length_ = prompt.size();

        return token_.to_host();
    }

    types::TokenId Runner::decode() {
        if (length_ >= capacity()) {
            throw std::length_error(std::format("Runner::decode: context of {} tokens is full", capacity()));
        }

        position_.to_device(length_);
        graph_.replay();
        ++length_;

        return token_.to_host();
    }
} // namespace inference

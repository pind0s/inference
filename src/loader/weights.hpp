#pragma once
#include "core/tensor.hpp"
#include <cstddef>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace inference {
    class Weights {
    public:
        Weights(): state_(std::make_shared<State>()) { }

        void insert(std::string name, Tensor tensor) {
            state_->tensors.emplace(std::move(name), std::move(tensor));
        }

        [[nodiscard]] Tensor take(const std::string_view name) {
            const auto full_name = prefix_ + std::string(name);
            auto node = state_->tensors.extract(full_name);
            if (node.empty()) {
                throw std::out_of_range(std::format("Weights: no weight named {}", full_name));
            }
            return node.mapped();
        }

        [[nodiscard]] Weights scope(const std::string_view name) const {
            return Weights(state_, std::format("{}{}.", prefix_, name));
        }

        [[nodiscard]] Weights scope(const std::size_t index) const {
            return Weights(state_, std::format("{}{}.", prefix_, index));
        }

    private:
        struct State {
            std::unordered_map<std::string, Tensor> tensors;
        };

        Weights(std::shared_ptr<State> state, std::string prefix): state_(std::move(state)), prefix_(std::move(prefix)) { }

        std::shared_ptr<State> state_;
        std::string prefix_;
    };
} // namespace inference

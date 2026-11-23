#pragma once
#include "graph/cuda_graph.hpp"
#include "models/qwen3/model.hpp"
#include "types/token.hpp"
#include "util/device_scalar.hpp"
#include "util/non_copyable.hpp"
#include <cstddef>
#include <cuda/stream>
#include <span>

namespace inference {
    class Runner : base::NonCopyable {
    public:
        Runner(cuda::stream_ref stream, models::qwen3::Model model);

        [[nodiscard]] types::TokenId prefill(std::span<const types::TokenId> prompt);
        [[nodiscard]] types::TokenId decode();

        [[nodiscard]] std::size_t length() const noexcept {
            return length_;
        }

        [[nodiscard]] std::size_t capacity() const noexcept {
            return model_.kv_cache.capacity;
        }

    private:
        cuda::stream_ref stream_;
        models::qwen3::Model model_;
        util::DeviceScalar<types::TokenId> token_;
        util::DeviceScalar<std::size_t> position_;
        std::size_t length_ = 0;
        graph::CudaGraph graph_;
    };
} // namespace inference

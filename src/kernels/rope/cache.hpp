#pragma once
#include "core/tensor.hpp"
#include "core/tensor_view.hpp"
#include <cmath>
#include <cstddef>
#include <cuda/stream>
#include <vector>

namespace inference::kernels {
    struct RopeCacheView {
        TensorView<const float> cosine;
        TensorView<const float> sine;
    };

    struct RopeCache {
        Tensor cosine;
        Tensor sine;

        [[nodiscard]] RopeCacheView view() const {
            return { .cosine = cosine.view<const float>(), .sine = sine.view<const float>() };
        }
    };

    [[nodiscard]] inline RopeCache make_rope_cache(const cuda::stream_ref stream, const std::size_t max_position, const std::size_t head_size,
                                                   const float theta) {
        const auto half_size = head_size / 2;
        std::vector<float> cos(max_position * half_size);
        std::vector<float> sin(max_position * half_size);
        std::vector<float> inverse_frequencies(half_size);

        for (std::size_t index = 0; index < half_size; ++index) {
            const float exponent = 2.0f * index / head_size;
            inverse_frequencies[index] = 1.0f / std::pow(theta, exponent);
        }

        for (std::size_t position = 0; position < max_position; ++position) {
            for (std::size_t index = 0; index < half_size; ++index) {
                const float angle = position * inverse_frequencies[index];
                cos[position * half_size + index] = std::cos(angle);
                sin[position * half_size + index] = std::sin(angle);
            }
        }

        return { .cosine = Tensor::from(stream, cos, { max_position, half_size }), .sine = Tensor::from(stream, sin, { max_position, half_size }) };
    }
} // namespace inference::kernels

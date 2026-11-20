#pragma once
#include "core/tensor.hpp"
#include "core/tensor_view.hpp"
#include <cstddef>
#include <cuda/cmath>
#include <cuda/stream>

namespace inference::kernels {
    inline constexpr std::size_t kv_tile_size = 16;

    struct FlashAttentionScratchView {
        TensorView<float> maximum;
        TensorView<float> denominator;
        TensorView<float> numerator;
    };

    struct FlashAttentionScratch {
        Tensor maximum;
        Tensor denominator;
        Tensor numerator;

        [[nodiscard]] FlashAttentionScratchView view() const {
            return {
                .maximum = maximum.view<float>(),
                .denominator = denominator.view<float>(),
                .numerator = numerator.view<float>(),
            };
        }
    };

    [[nodiscard]] inline FlashAttentionScratch make_flash_attention_scratch(const cuda::stream_ref stream, const std::size_t query_head_count,
                                                                            const std::size_t head_size, const std::size_t max_context) {
        const auto split_capacity = cuda::ceil_div(max_context, kv_tile_size);
        return {
            .maximum = Tensor::empty<float>(stream, { query_head_count, split_capacity }),
            .denominator = Tensor::empty<float>(stream, { query_head_count, split_capacity }),
            .numerator = Tensor::empty<float>(stream, { query_head_count, split_capacity, head_size }),
        };
    }
} // namespace inference::kernels

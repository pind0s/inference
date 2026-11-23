#pragma once
#include "types/bf16.hpp"
#include <cstddef>
#include <cuda/buffer>
#include <cuda/std/span>
#include <cuda/stream>

namespace inference::kernels {
    struct ArgmaxScratchView {
        cuda::std::span<std::byte> temp_storage;
        bf16* maximum;
    };

    struct ArgmaxScratch {
        cuda::device_buffer<std::byte> temp_storage;
        cuda::device_buffer<bf16> maximum;

        [[nodiscard]] ArgmaxScratchView view() {
            return {
                .temp_storage = cuda::std::span(temp_storage.data(), temp_storage.size()),
                .maximum = maximum.data(),
            };
        }
    };

    [[nodiscard]] ArgmaxScratch make_argmax_scratch(cuda::stream_ref stream, std::size_t element_count);
} // namespace inference::kernels

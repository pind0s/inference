#include "core/tensor_view.hpp"
#include "kernels/argmax/scratch.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include <cstddef>
#include <cstdint>
#include <cub/device/device_reduce.cuh>
#include <cuda/buffer>
#include <cuda/stream>
#include <tuple>
#include <utility>

namespace inference::kernels {
    ArgmaxScratch make_argmax_scratch(const cuda::stream_ref stream, const std::size_t element_count) {
        std::size_t temp_storage_bytes = 0;
        std::ignore = cub::DeviceReduce::ArgMax(nullptr, temp_storage_bytes, static_cast<const bf16*>(nullptr), static_cast<bf16*>(nullptr),
                                                static_cast<std::int64_t*>(nullptr), element_count, stream);
        auto temp_storage = cuda::make_device_buffer<std::byte>(stream, stream.device(), temp_storage_bytes, cuda::no_init);
        auto maximum = cuda::make_device_buffer<bf16>(stream, stream.device(), 1, cuda::no_init);
        return ArgmaxScratch{ std::move(temp_storage), std::move(maximum) };
    }

    void argmax(const cuda::stream_ref stream, const TensorView<const bf16> logits, const ArgmaxScratchView scratch, std::int64_t* const index) {
        auto temp_storage_bytes = scratch.temp_storage.size();
        std::ignore = cub::DeviceReduce::ArgMax(scratch.temp_storage.data(), temp_storage_bytes, logits.data(), scratch.maximum, index,
                                                logits.size(), stream);
    }
} // namespace inference::kernels

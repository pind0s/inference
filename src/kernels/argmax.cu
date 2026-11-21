#include "core/tensor_view.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include <cstddef>
#include <cstdint>
#include <cub/device/device_reduce.cuh>
#include <cuda/buffer>
#include <cuda/stream>
#include <limits>
#include <tuple>

namespace inference::kernels {
    namespace {
        struct ArgmaxScratch {
            cuda::device_buffer<std::byte> temp_storage;
            cuda::device_buffer<bf16> maximum;
        };

        [[nodiscard]] ArgmaxScratch& make_argmax_scratch(const cuda::stream_ref stream) {
            std::size_t temp_storage_bytes = 0;
            // todo allocating max storage because tests, annoying.
            std::ignore = cub::DeviceReduce::ArgMax(nullptr, temp_storage_bytes, static_cast<const bf16*>(nullptr), static_cast<bf16*>(nullptr),
                                                    static_cast<std::int64_t*>(nullptr), std::numeric_limits<std::int32_t>::max(), stream);
            return *new ArgmaxScratch{
                .temp_storage = cuda::make_device_buffer<std::byte>(stream, stream.device(), temp_storage_bytes, cuda::no_init),
                .maximum = cuda::make_device_buffer<bf16>(stream, stream.device(), 1, cuda::no_init),
            };
        }
    } // namespace

    void argmax(const cuda::stream_ref stream, const TensorView<const bf16> logits, std::int64_t* const index) {
        static auto& scratch = make_argmax_scratch(stream);
        auto temp_storage_bytes = scratch.temp_storage.size();
        std::ignore = cub::DeviceReduce::ArgMax(scratch.temp_storage.data(), temp_storage_bytes, logits.data(), scratch.maximum.data(), index,
                                                logits.size(), stream);
    }
} // namespace inference::kernels

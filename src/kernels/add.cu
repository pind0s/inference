#include "core/tensor_view.hpp"
#include "kernels/ops.hpp"
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/stream>
#include <cuda_bf16.h>
#include <stdexcept>

namespace inference::kernels {
    namespace {
        struct AddBf16 {
            template <typename Configuration>
            __device__ void operator()(const Configuration& config, const TensorView<const __nv_bfloat16> left,
                                       const TensorView<const __nv_bfloat16> right, const TensorView<__nv_bfloat16> output) {
                const auto size = output.size();
                const auto thread_index = cuda::gpu_thread.rank(cuda::grid, config);
                const auto thread_count = cuda::gpu_thread.count(cuda::grid, config);

                for (std::size_t index = thread_index; index < size; index += thread_count) {
                    output[index] = __float2bfloat16(__bfloat162float(left[index]) + __bfloat162float(right[index]));
                }
            }
        };
    } // namespace

    void add(const cuda::stream_ref stream, const TensorView<const __nv_bfloat16> left, const TensorView<const __nv_bfloat16> right,
             const TensorView<__nv_bfloat16> output) {
        if (left.shape() != output.shape() || right.shape() != output.shape()) {
            throw std::invalid_argument("kernels::add: shapes differ");
        }

        constexpr auto block_size = 256;
        const auto config = cuda::make_config(cuda::grid_dims(cuda::ceil_div(output.size(), block_size)), cuda::block_dims<block_size>());
        cuda::launch(stream, config, AddBf16{}, left, right, output);
    }
} // namespace inference::kernels

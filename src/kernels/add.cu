#include "core/tensor_view.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/stream>
#include <stdexcept>

namespace inference::kernels {
    namespace {
        struct AddBf16 {
            template <typename Configuration>
            __device__ void operator()(const Configuration& config, const TensorView<const bf16> left, const TensorView<const bf16> right,
                                       const TensorView<bf16> output) {
                const auto size = output.size();
                const auto thread_index = cuda::gpu_thread.rank(cuda::grid, config);
                const auto thread_count = cuda::gpu_thread.count(cuda::grid, config);

                for (std::size_t index = thread_index; index < size; index += thread_count) {
                    const float left_value = left[index];
                    const float right_value = right[index];
                    output[index] = left_value + right_value;
                }
            }
        };
    } // namespace

    void add(const cuda::stream_ref stream, const TensorView<const bf16> left, const TensorView<const bf16> right, const TensorView<bf16> output) {
        if (left.shape() != output.shape() || right.shape() != output.shape()) {
            throw std::invalid_argument("kernels::add: shapes differ");
        }

        constexpr auto block_size = 256;
        const auto config = cuda::make_config(cuda::grid_dims(cuda::ceil_div(output.size(), block_size)), cuda::block_dims<block_size>());
        cuda::launch(stream, config, AddBf16{}, left, right, output);
    }
} // namespace inference::kernels

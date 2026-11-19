#include "core/tensor_view.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include <cub/block/block_reduce.cuh>
#include <cuda/launch>
#include <cuda/std/cmath>
#include <cuda/stream>

namespace inference::kernels {
    namespace {
        struct RmsNormBf16 {
            using BlockReduce = cub::BlockReduce<float, 256>;

            template <typename Configuration>
            __device__ void operator()(const Configuration& config, const TensorView<const bf16> residual, const TensorView<const bf16> weight,
                                       const TensorView<bf16> output, const float epsilon) {
                auto smem = cuda::dynamic_shared_memory(config);
                const auto hidden_size = residual.size();
                const auto thread_index = cuda::gpu_thread.rank(cuda::block, config);
                const auto block_thread_count = cuda::gpu_thread.count(cuda::block, config);

                float local_sum = 0.0f;
                for (std::size_t index = thread_index; index < hidden_size; index += block_thread_count) {
                    const float value = residual[index];
                    smem[index] = value;
                    local_sum += value * value;
                }

                __shared__ BlockReduce::TempStorage reduce_storage;
                __shared__ float scale;
                const float sum_of_squares = BlockReduce(reduce_storage).Sum(local_sum);
                if (thread_index == 0) {
                    scale = 1.0f / cuda::std::sqrt(sum_of_squares / hidden_size + epsilon);
                }
                __syncthreads();

                for (std::size_t index = thread_index; index < hidden_size; index += block_thread_count) {
                    const float weight_value = weight(index);
                    output[index] = smem[index] * scale * weight_value;
                }
            }
        };

        struct RmsNormAddBf16 {
            using BlockReduce = cub::BlockReduce<float, 256>;

            template <typename Configuration>
            __device__ void operator()(const Configuration& config, const TensorView<bf16> residual, const TensorView<const bf16> residual_update,
                                       const TensorView<const bf16> weight, const TensorView<bf16> output, const float epsilon) {
                const auto hidden_size = residual.size();
                const auto thread_index = cuda::gpu_thread.rank(cuda::block, config);
                const auto block_thread_count = cuda::gpu_thread.count(cuda::block, config);

                float local_sum = 0.0f;
                for (std::size_t index = thread_index; index < hidden_size; index += block_thread_count) {
                    const float value = float(residual[index]) + float(residual_update[index]);
                    residual[index] = value;
                    local_sum += value * value;
                }

                __shared__ BlockReduce::TempStorage reduce_storage;
                __shared__ float scale;
                const float sum_of_squares = BlockReduce(reduce_storage).Sum(local_sum);
                if (thread_index == 0) {
                    scale = 1.0f / cuda::std::sqrt(sum_of_squares / hidden_size + epsilon);
                }
                __syncthreads();

                for (std::size_t index = thread_index; index < hidden_size; index += block_thread_count) {
                    const float weight_value = weight(index);
                    output[index] = float(residual[index]) * scale * weight_value;
                }
            }
        };
    } // namespace

    void rmsnorm(const cuda::stream_ref stream, const TensorView<const bf16> input, const TensorView<const bf16> weight, const TensorView<bf16> output,
                 const float epsilon) {
        const auto hidden_size = input.size();
        const auto shared_memory = cuda::dynamic_shared_memory<float[]>(hidden_size);
        const auto config = cuda::make_config(cuda::grid_dims(1), cuda::block_dims<256>(), shared_memory);
        cuda::launch(stream, config, RmsNormBf16{}, input, weight, output, epsilon);
    }

    void rmsnorm_add(const cuda::stream_ref stream, const TensorView<bf16> residual, const TensorView<const bf16> residual_update,
                     const TensorView<const bf16> weight, const TensorView<bf16> output, const float epsilon) {
        const auto config = cuda::make_config(cuda::grid_dims(1), cuda::block_dims<256>());
        cuda::launch(stream, config, RmsNormAddBf16{}, residual, residual_update, weight, output, epsilon);
    }
} // namespace inference::kernels

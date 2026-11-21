#include "core/tensor_view.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include <cstddef>
#include <cstdint>
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/stream>

namespace inference::kernels {
    namespace {
        struct EmbeddingBf16 {
            template <typename Configuration>
            __device__ void operator()(const Configuration& config, const TensorView<const bf16> weights, const TensorView<bf16> output,
                                       const std::int64_t* token_id) {
                const auto hidden_size = output.size();
                const auto thread_index = cuda::gpu_thread.rank(cuda::grid, config);
                const auto thread_count = cuda::gpu_thread.count(cuda::grid, config);
                const auto token = *token_id;

                for (std::size_t index = thread_index; index < hidden_size; index += thread_count) {
                    output[index] = weights(token, index);
                }
            }
        };
    } // namespace

    void embedding(const cuda::stream_ref stream, const TensorView<const bf16> weights, const TensorView<bf16> output, const std::int64_t* token_id) {
        constexpr auto block_size = 256;
        const auto config = cuda::make_config(cuda::grid_dims(cuda::ceil_div(output.size(), block_size)), cuda::block_dims<block_size>());
        cuda::launch(stream, config, EmbeddingBf16{}, weights, output, token_id);
    }
} // namespace inference::kernels

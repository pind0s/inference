#include "core/tensor_view.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/stream>

namespace inference::kernels {
    namespace {
        namespace cg = cooperative_groups;

        constexpr unsigned warp_size = 32;
        constexpr unsigned block_size = 256;
        constexpr unsigned rows_per_block = block_size / warp_size;

        struct GemvBf16 {
            template <typename Configuration>
            __device__ void operator()(const Configuration& config, const TensorView<const bf16> input, const TensorView<const bf16> weights,
                                       const TensorView<bf16> output) {
                const auto warp = cg::tiled_partition<warp_size>(cg::this_thread_block());
                const auto row_count = weights.shape().dim(0);
                const auto column_count = weights.shape().dim(1);
                const auto row = cuda::gpu_thread.rank(cuda::grid, config) / warp_size;
                if (row >= row_count) {
                    return;
                }

                float sum = 0.0f;
                for (std::size_t column = warp.thread_rank(); column < column_count; column += warp_size) {
                    sum += float(input[column]) * float(weights(row, column));
                }

                const float total = cg::reduce(warp, sum, cg::plus<float>());
                if (warp.thread_rank() == 0) {
                    output[row] = total;
                }
            }
        };
    } // namespace

    void matmul(const cuda::stream_ref stream, const TensorView<const bf16> input, const TensorView<const bf16> weights, const TensorView<bf16> output) {
        const auto config = cuda::make_config(cuda::grid_dims(cuda::ceil_div(weights.shape().dim(0), rows_per_block)), cuda::block_dims<block_size>());
        cuda::launch(stream, config, GemvBf16{}, input, weights, output);
    }
} // namespace inference::kernels

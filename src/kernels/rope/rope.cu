#include "core/tensor_view.hpp"
#include "kernels/ops.hpp"
#include "kernels/rope/cache.hpp"
#include "types/bf16.hpp"
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/stream>

namespace inference::kernels {
    namespace {
        struct RopeBf16 {
            struct Args {
                TensorView<bf16> values;
                RopeCacheView cache;
                std::size_t token_pos;
            };

            template <typename Configuration>
            __device__ void operator()(const Configuration& config, Args args) {
                const auto global_index = cuda::gpu_thread.rank(cuda::grid, config);
                const auto head_count = args.values.shape().dim(0);
                const auto head_size = args.values.shape().dim(1);
                const auto half_size = head_size / 2;
                const auto pair_count = head_count * half_size;

                if (global_index >= pair_count) {
                    return;
                }

                const auto head = global_index / half_size;
                const auto index = global_index % half_size;

                const float sin = args.cache.sine(args.token_pos, index);
                const float cos = args.cache.cosine(args.token_pos, index);

                const float first = args.values(head, index);
                const float second = args.values(head, half_size + index);

                args.values(head, index) = first * cos - second * sin;
                args.values(head, half_size + index) = first * sin + second * cos;
            }
        };
    } // namespace

    void rope(const cuda::stream_ref stream, const TensorView<bf16> values, const RopeCacheView cache, const std::size_t token_pos) {
        const auto head_count = values.shape().dim(0);
        const auto head_size = values.shape().dim(1);
        const auto block_count = cuda::ceil_div(head_count * head_size / 2, 256);
        const auto config = cuda::make_config(cuda::grid_dims(block_count), cuda::block_dims<256>());

        auto args = RopeBf16::Args{
            .values = values,
            .cache = cache,
            .token_pos = token_pos,
        };

        cuda::launch(stream, config, RopeBf16{}, args);
    }
} // namespace inference::kernels

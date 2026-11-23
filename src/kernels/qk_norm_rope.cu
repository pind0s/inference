#include "core/tensor_view.hpp"
#include "kernels/ops.hpp"
#include "kernels/rope/cache.hpp"
#include "types/bf16.hpp"
#include <algorithm>
#include <cub/block/block_reduce.cuh>
#include <cuda/launch>
#include <cuda/std/cmath>
#include <cuda/stream>

namespace inference::kernels {
    namespace {
        struct QkNormRopeBf16 {
            struct QkSum {
                float query = 0.0f;
                float key = 0.0f;
            };

            using BlockReduce = cub::BlockReduce<QkSum, 128>;

            template <typename Configuration>
            __device__ void operator()(const Configuration& config, const TensorView<bf16> query, const TensorView<const bf16> key,
                                       const TensorView<const bf16> value, const TensorView<const bf16> q_norm, const TensorView<const bf16> k_norm,
                                       const TensorView<bf16> key_cache, const TensorView<bf16> value_cache, const RopeCacheView& sin_cos,
                                       const std::size_t* token_pos, const float eps) {
                const auto head_size = query.shape().dim(1);
                const auto half_size = head_size / 2;
                const auto key_head_count = key.shape().dim(0);
                const auto query_head_count = query.shape().dim(0);
                const auto head = cuda::block.rank(cuda::grid, config);
                const auto index = cuda::gpu_thread.rank(cuda::block, config);

                QkSum local_sum;

                float query_value = 0.0f;
                if (head < query_head_count) {
                    query_value = query(head, index);
                    local_sum.query += query_value * query_value;
                }

                float key_value = 0.0f;
                if (head < key_head_count) {
                    key_value = key(head, index);
                    local_sum.key += key_value * key_value;
                }

                __shared__ BlockReduce::TempStorage reduce_storage;
                const auto sums = BlockReduce(reduce_storage).Reduce(local_sum, [](const QkSum& left, const QkSum& right) {
                    return QkSum{
                        .query = left.query + right.query,
                        .key = left.key + right.key,
                    };
                });

                __shared__ float scale_q;
                __shared__ float scale_k;
                if (index == 0) {
                    auto q_mean = sums.query / head_size;
                    auto k_mean = sums.key / head_size;
                    scale_q = 1.0f / cuda::std::sqrt(q_mean + eps);
                    scale_k = 1.0f / cuda::std::sqrt(k_mean + eps);
                }
                __syncthreads();

                const auto position = *token_pos;
                if (head < key_head_count) {
                    value_cache(position, head, index) = value(head, index);
                }

                if (index >= half_size) {
                    return;
                }

                const auto cos = sin_cos.cosine(position, index);
                const auto sin = sin_cos.sine(position, index);

                if (head < query_head_count) {
                    const float x = query_value * float(q_norm(index)) * scale_q;
                    const float y = float(query(head, half_size + index)) * float(q_norm(half_size + index)) * scale_q;

                    query(head, index) = x * cos - y * sin;
                    query(head, half_size + index) = y * cos + x * sin;
                }

                if (head < key_head_count) {
                    const float x = key_value * float(k_norm(index)) * scale_k;
                    const float y = float(key(head, half_size + index)) * float(k_norm(half_size + index)) * scale_k;

                    key_cache(position, head, index) = x * cos - y * sin;
                    key_cache(position, head, half_size + index) = y * cos + x * sin;
                }
            }
        };
    } // namespace

    void qk_norm_rope(const cuda::stream_ref stream, const TensorView<bf16> query, const TensorView<const bf16> key, const TensorView<const bf16> value,
                      const TensorView<const bf16> q_norm, const TensorView<const bf16> k_norm, const TensorView<bf16> key_cache,
                      const TensorView<bf16> value_cache, const RopeCacheView& sin_cos, const std::size_t* token_pos, const float eps) {
        const auto max_head_count = std::max(query.shape().dim(0), key.shape().dim(0));
        const auto config = cuda::make_config(cuda::grid_dims(max_head_count), cuda::block_dims<128>());
        cuda::launch(stream, config, QkNormRopeBf16{}, query, key, value, q_norm, k_norm, key_cache, value_cache, sin_cos, token_pos, eps);
    }
} // namespace inference::kernels

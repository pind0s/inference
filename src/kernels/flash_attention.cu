#include "core/tensor_view.hpp"
#include "kernels/flash_attention_scratch.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include <cub/block/block_reduce.cuh>
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/std/algorithm>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/stream>

namespace inference::kernels {
    namespace {
        constexpr int threads_per_block = 128;
        using BlockReduce = cub::BlockReduce<float, threads_per_block>;

        struct FlashAttentionDecodeBf16 {
            struct Args {
                TensorView<const bf16> query;
                TensorView<const bf16> key;
                TensorView<const bf16> value;
                FlashAttentionScratchView workspace;
                const std::size_t* token_pos;
            };

            template <typename Configuration>
            __device__ void operator()(const Configuration& config, Args args) {
                const auto context_len = *args.token_pos + 1;
                const auto tile_per_head = args.workspace.maximum.shape().dim(1);

                const auto block_index = cuda::block.rank(cuda::grid, config);
                const auto thread_index = cuda::gpu_thread.rank(cuda::block, config);

                const auto q_head_index = block_index / tile_per_head;
                const auto q_head_count = args.query.shape().dim(0);
                const auto kv_head_count = args.key.shape().dim(1);
                const auto kv_head_index = q_head_index / (q_head_count / kv_head_count);
                const auto tile_index = block_index % tile_per_head;
                const auto first_token = tile_index * kv_tile_size;
                if (first_token >= context_len) {
                    return;
                }

                auto tile_token_count = kv_tile_size;
                tile_token_count = cuda::std::min(tile_token_count, context_len - first_token);

                constexpr int head_dim = 128;
                const auto attention_scale = 1.0f / cuda::std::sqrtf(float(head_dim));
                const float q_value = args.query(q_head_index, thread_index);

                __shared__ BlockReduce::TempStorage reduce_storage;
                __shared__ float scores[kv_tile_size];
                __shared__ float tile_max;

                float local_max = -cuda::std::numeric_limits<float>::infinity();
                for (std::size_t tile = 0; tile < tile_token_count; ++tile) {
                    auto token_idx = first_token + tile;
                    const float dot = q_value * float(args.key(token_idx, kv_head_index, thread_index));

                    const float score = BlockReduce(reduce_storage).Sum(dot);
                    if (thread_index == 0) {
                        scores[tile] = score * attention_scale;
                        local_max = cuda::std::max(local_max, scores[tile]);
                    }
                    __syncthreads();
                }

                if (thread_index == 0) {
                    tile_max = local_max;
                }
                __syncthreads();

                float local_denominator = 0.0f;
                if (thread_index < tile_token_count) {
                    const float attention = cuda::std::expf(scores[thread_index] - tile_max);
                    scores[thread_index] = attention;
                    local_denominator = attention;
                }
                const float denominator = BlockReduce(reduce_storage).Sum(local_denominator);

                if (thread_index == 0) {
                    args.workspace.maximum(q_head_index, tile_index) = tile_max;
                    args.workspace.denominator(q_head_index, tile_index) = denominator;
                }

                float numerator = 0.0f;
                for (std::size_t tile = 0; tile < tile_token_count; ++tile) {
                    numerator += scores[tile] * float(args.value(first_token + tile, kv_head_index, thread_index));
                }
                args.workspace.numerator(q_head_index, tile_index, thread_index) = numerator;
            }
        };

        struct CombineFlashAttention {
            struct Args {
                FlashAttentionScratchView workspace;
                TensorView<bf16> output;
                const std::size_t* token_pos;
            };

            template <typename Configuration>
            __device__ void operator()(const Configuration& config, Args args) const {
                const auto head_index = cuda::block.rank(cuda::grid, config);
                const auto thread_index = cuda::gpu_thread.rank(cuda::block, config);
                const auto num_splits = cuda::ceil_div(*args.token_pos + 1, kv_tile_size);

                __shared__ float maximum;
                if (thread_index == 0) {
                    float local_maximum = -cuda::std::numeric_limits<float>::infinity();
                    for (std::size_t index = 0; index < num_splits; ++index) {
                        local_maximum = cuda::std::max(local_maximum, args.workspace.maximum(head_index, index));
                    }
                    maximum = local_maximum;
                }
                __syncthreads();

                float local_denominator = 0.0f;
                for (std::size_t split = thread_index; split < num_splits; split += threads_per_block) {
                    const float rescale = cuda::std::expf(args.workspace.maximum(head_index, split) - maximum);
                    local_denominator += args.workspace.denominator(head_index, split) * rescale;
                }

                __shared__ BlockReduce::TempStorage reduce_storage;
                __shared__ float denominator;
                const float reduce = BlockReduce(reduce_storage).Sum(local_denominator);

                if (thread_index == 0) {
                    denominator = reduce;
                }
                __syncthreads();

                float numerator = 0.0f;
                for (std::size_t split = 0; split < num_splits; ++split) {
                    const float rescale = cuda::std::expf(args.workspace.maximum(head_index, split) - maximum);
                    numerator += rescale * args.workspace.numerator(head_index, split, thread_index);
                }
                args.output(head_index, thread_index) = numerator / denominator;
            }
        };
    } // namespace

    void flash_attention(const cuda::stream_ref stream, const TensorView<const bf16> query, const TensorView<const bf16> key, const TensorView<const bf16> value,
                         const TensorView<bf16> output, const FlashAttentionScratchView workspace,
                         const std::size_t* token_pos) {
        const auto q_num_heads = query.shape().dim(0);
        const auto split_capacity = workspace.maximum.shape().dim(1);

        const auto num_blocks = q_num_heads * split_capacity;
        const auto split_config = cuda::make_config(cuda::grid_dims(num_blocks), cuda::block_dims<threads_per_block>());
        const auto split_args = FlashAttentionDecodeBf16::Args{
            .query = query,
            .key = key,
            .value = value,
            .workspace = workspace,
            .token_pos = token_pos,
        };
        cuda::launch(stream, split_config, FlashAttentionDecodeBf16{}, split_args);

        const auto combine_config = cuda::make_config(cuda::grid_dims(q_num_heads), cuda::block_dims<threads_per_block>());
        const auto combine_args = CombineFlashAttention::Args{
            .workspace = workspace,
            .output = output,
            .token_pos = token_pos,
        };
        cuda::launch(stream, combine_config, CombineFlashAttention{}, combine_args);
    }
} // namespace inference::kernels

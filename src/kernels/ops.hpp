#pragma once
#include "core/tensor_view.hpp"
#include "kernels/argmax/scratch.hpp"
#include "kernels/flash_attention/scratch.hpp"
#include "kernels/rope/cache.hpp"
#include "types/bf16.hpp"
#include <cstddef>
#include <cstdint>
#include <cuda/stream>

namespace inference::kernels {
    void add(cuda::stream_ref stream, TensorView<const bf16> left, TensorView<const bf16> right, TensorView<bf16> output);
    void argmax(cuda::stream_ref stream, TensorView<const bf16> logits, ArgmaxScratchView scratch, std::int64_t* index);
    void embedding(cuda::stream_ref stream, TensorView<const bf16> weights, TensorView<bf16> output, const std::int64_t* token_id);
    void flash_attention(cuda::stream_ref stream, TensorView<const bf16> query, TensorView<const bf16> key, TensorView<const bf16> value, TensorView<bf16> output,
                         FlashAttentionScratchView workspace, const std::size_t* token_pos);
    void matmul(cuda::stream_ref stream, TensorView<const bf16> input, TensorView<const bf16> weights, TensorView<bf16> output);
    void qk_norm_rope(cuda::stream_ref stream, TensorView<bf16> query, TensorView<const bf16> key, TensorView<const bf16> value,
                      TensorView<const bf16> q_norm, TensorView<const bf16> k_norm, TensorView<bf16> key_cache, TensorView<bf16> value_cache,
                      const RopeCacheView& sin_cos, const std::size_t* token_pos, float eps);
    void rmsnorm(cuda::stream_ref stream, TensorView<const bf16> input, TensorView<const bf16> weight, TensorView<bf16> output, float epsilon);
    void rmsnorm_add(cuda::stream_ref stream, TensorView<bf16> residual, TensorView<const bf16> residual_update, TensorView<const bf16> weight, TensorView<bf16> output,
                     float epsilon);
    void rope(cuda::stream_ref stream, TensorView<bf16> values, RopeCacheView cache, std::size_t token_pos);
    void silu(cuda::stream_ref stream, TensorView<const bf16> gate, TensorView<const bf16> up, TensorView<bf16> output);
} // namespace inference::kernels

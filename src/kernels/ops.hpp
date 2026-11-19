#pragma once
#include "core/tensor_view.hpp"
#include "types/bf16.hpp"
#include "types/token.hpp"
#include <cuda/stream>

namespace inference::kernels {
    void add(cuda::stream_ref stream, TensorView<const bf16> left, TensorView<const bf16> right, TensorView<bf16> output);
    void embedding(cuda::stream_ref stream, TensorView<const bf16> weights, TensorView<bf16> output, types::TokenId token_id);
    void silu(cuda::stream_ref stream, TensorView<const bf16> gate, TensorView<const bf16> up, TensorView<bf16> output);
} // namespace inference::kernels

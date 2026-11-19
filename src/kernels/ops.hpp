#pragma once
#include "core/tensor_view.hpp"
#include "types/bf16.hpp"
#include <cuda/stream>

namespace inference::kernels {
    void add(cuda::stream_ref stream, TensorView<const bf16> left, TensorView<const bf16> right, TensorView<bf16> output);
    void silu(cuda::stream_ref stream, TensorView<const bf16> gate, TensorView<const bf16> up, TensorView<bf16> output);
} // namespace inference::kernels

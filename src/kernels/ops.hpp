#pragma once
#include "core/tensor_view.hpp"
#include <cuda/stream>
#include <cuda_bf16.h>

namespace inference::kernels {
    void add(cuda::stream_ref stream, TensorView<const __nv_bfloat16> left, TensorView<const __nv_bfloat16> right, TensorView<__nv_bfloat16> output);
} // namespace inference::kernels

#include "core/tensor_view.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include <cublas_v2.h>

namespace inference::kernels {
    // todo replace with my implementation. Also, because we don't do any prefill or batching, we only need GEMV(general matrix vector multiply)
    void matmul(const cublasHandle_t handle, const TensorView<const bf16> input, const TensorView<const bf16> weights, const TensorView<bf16> output) {
        const auto inner_size = weights.shape().dim(1);
        const auto columns = weights.shape().dim(0);
        const auto rows = input.size() / inner_size;
        constexpr float alpha = 1.0f;
        constexpr float beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(columns), static_cast<int>(rows), static_cast<int>(inner_size), &alpha,
                     weights.data(), CUDA_R_16BF, static_cast<int>(inner_size), input.data(), CUDA_R_16BF, static_cast<int>(inner_size), &beta,
                     output.data(), CUDA_R_16BF, static_cast<int>(columns), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
} // namespace inference::kernels

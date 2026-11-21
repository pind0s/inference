#include "core/tensor_view.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include <cublas_v2.h>
#include <cuda/stream>
#include <stdexcept>

namespace inference::kernels {
    namespace {
        [[nodiscard]] cublasHandle_t make_cublas_handle() {
            cublasHandle_t handle = nullptr;
            if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("matmul: cublasCreate failed");
            }
            return handle;
        }
    } // namespace

    // todo replace with my implementation. Also, because we don't do any prefill or batching, we only need GEMV(general matrix vector multiply)
    void matmul(const cuda::stream_ref stream, const TensorView<const bf16> input, const TensorView<const bf16> weights, const TensorView<bf16> output) {
        static const auto handle = make_cublas_handle();
        cublasSetStream(handle, stream.get());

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

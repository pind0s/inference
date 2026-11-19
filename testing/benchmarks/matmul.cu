#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include "util/random.hpp"
#include <cstddef>
#include <cublas_v2.h>
#include <cuda/devices>
#include <cuda/stream>
#include <nvbench/nvbench.cuh>

namespace {
    constexpr std::size_t inner_size = 1'024;

    void matmul(nvbench::state& state) {
        using namespace inference;

        const auto columns = static_cast<std::size_t>(state.get_int64("Columns"));
        const cuda::stream stream(cuda::devices[0]);
        const auto input = test::random_tensor<bf16>(stream, { 1, inner_size });
        const auto weights = test::random_tensor<bf16>(stream, { columns, inner_size });
        const auto output = Tensor::empty<bf16>(stream, { 1, columns });
        stream.sync();

        cublasHandle_t handle = nullptr;
        cublasCreate(&handle);

        state.add_element_count(columns * inner_size);
        state.add_global_memory_reads<bf16>(columns * inner_size + inner_size);
        state.add_global_memory_writes<bf16>(columns);

        state.exec([&](nvbench::launch& launch) {
            cublasSetStream(handle, launch.get_stream());
            kernels::matmul(handle, input, weights, output);
        });

        cublasDestroy(handle);
    }
} // namespace

NVBENCH_BENCH(matmul)
    .add_int64_axis("Columns", { 1'024, 3'072, 151'936 })
    .set_timeout(3);

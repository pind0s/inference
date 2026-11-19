#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include "util/random.hpp"
#include <cstddef>
#include <cuda/devices>
#include <cuda/stream>
#include <nvbench/nvbench.cuh>

namespace {
    constexpr float epsilon = 1e-6f;

    void rmsnorm(nvbench::state& state) {
        using namespace inference;

        const auto hidden_size = static_cast<std::size_t>(state.get_int64("Hidden"));
        const cuda::stream stream(cuda::devices[0]);
        const auto input = test::random_tensor<bf16>(stream, { hidden_size });
        const auto weight = test::random_tensor<bf16>(stream, { hidden_size });
        const auto output = Tensor::empty<bf16>(stream, { hidden_size });
        stream.sync();

        state.add_element_count(hidden_size);
        state.add_global_memory_reads<bf16>(2 * hidden_size);
        state.add_global_memory_writes<bf16>(hidden_size);

        state.exec([&](nvbench::launch& launch) { kernels::rmsnorm(cuda::stream_ref(launch.get_stream()), input, weight, output, epsilon); });
    }

    void rmsnorm_add(nvbench::state& state) {
        using namespace inference;

        const auto hidden_size = static_cast<std::size_t>(state.get_int64("Hidden"));
        const cuda::stream stream(cuda::devices[0]);
        const auto residual = test::random_tensor<bf16>(stream, { hidden_size });
        const auto residual_update = test::random_tensor<bf16>(stream, { hidden_size });
        const auto weight = test::random_tensor<bf16>(stream, { hidden_size });
        const auto output = Tensor::empty<bf16>(stream, { hidden_size });
        stream.sync();

        state.add_element_count(hidden_size);
        state.add_global_memory_reads<bf16>(3 * hidden_size);
        state.add_global_memory_writes<bf16>(2 * hidden_size);

        state.exec([&](nvbench::launch& launch) {
            kernels::rmsnorm_add(cuda::stream_ref(launch.get_stream()), residual, residual_update, weight, output, epsilon);
        });
    }
} // namespace

NVBENCH_BENCH(rmsnorm)
    .add_int64_axis("Hidden", { 1'024, 4'096, 8'192 })
    .set_timeout(3);

NVBENCH_BENCH(rmsnorm_add)
    .add_int64_axis("Hidden", { 1'024, 4'096, 8'192 })
    .set_timeout(3);

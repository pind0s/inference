#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "util/random.hpp"
#include <cstddef>
#include <cuda/devices>
#include <cuda/stream>
#include <cuda_bf16.h>
#include <nvbench/nvbench.cuh>

namespace {
    void add(nvbench::state& state) {
        using namespace inference;

        const auto size = static_cast<std::size_t>(state.get_int64("Elements"));
        const cuda::stream stream(cuda::devices[0]);
        const auto left = test::random_tensor<__nv_bfloat16>(stream, { size }, -1.0f, 1.0f);
        const auto right = test::random_tensor<__nv_bfloat16>(stream, { size }, -1.0f, 1.0f);
        const auto output = Tensor::empty<__nv_bfloat16>(stream, { size });
        stream.sync();

        state.add_element_count(size);
        state.add_global_memory_reads<__nv_bfloat16>(2 * size);
        state.add_global_memory_writes<__nv_bfloat16>(size);

        state.exec([&](nvbench::launch& launch) { kernels::add(cuda::stream_ref(launch.get_stream()), left, right, output); });
    }
} // namespace

NVBENCH_BENCH(add).add_int64_power_of_two_axis("Elements", nvbench::range(12, 28, 4));

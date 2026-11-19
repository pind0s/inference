#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include "util/random.hpp"
#include <cstddef>
#include <cuda/devices>
#include <cuda/stream>
#include <nvbench/nvbench.cuh>

namespace {
    void add(nvbench::state& state) {
        using namespace inference;

        const auto size = static_cast<std::size_t>(state.get_int64("Elements"));
        const cuda::stream stream(cuda::devices[0]);
        const auto left = test::random_tensor<bf16>(stream, { size }, -1.0f, 1.0f);
        const auto right = test::random_tensor<bf16>(stream, { size }, -1.0f, 1.0f);
        const auto output = Tensor::empty<bf16>(stream, { size });
        stream.sync();

        state.add_element_count(size);
        state.add_global_memory_reads<bf16>(2 * size);
        state.add_global_memory_writes<bf16>(size);

        state.exec([&](nvbench::launch& launch) { kernels::add(cuda::stream_ref(launch.get_stream()), left, right, output); });
    }
} // namespace

NVBENCH_BENCH(add).add_int64_power_of_two_axis("Elements", nvbench::range(12, 28, 4));

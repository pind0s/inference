#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include "util/random.hpp"
#include <cstddef>
#include <cuda/devices>
#include <cuda/stream>
#include <nvbench/nvbench.cuh>

namespace {
    void silu(nvbench::state& state) {
        using namespace inference;

        const auto size = static_cast<std::size_t>(state.get_int64("Elements"));
        const cuda::stream stream(cuda::devices[0]);
        const auto gate = test::random_tensor<bf16>(stream, { size }, -8.0f, 8.0f);
        const auto up = test::random_tensor<bf16>(stream, { size });
        const auto output = Tensor::empty<bf16>(stream, { size });
        stream.sync();

        state.add_element_count(size);
        state.add_global_memory_reads<bf16>(2 * size);
        state.add_global_memory_writes<bf16>(size);

        state.exec([&](nvbench::launch& launch) { kernels::silu(cuda::stream_ref(launch.get_stream()), gate, up, output); });
    }
} // namespace

NVBENCH_BENCH(silu)
    .add_int64_axis("Elements", { 4'096, 1'000'000, 16'000'000 })
    .set_timeout(3);

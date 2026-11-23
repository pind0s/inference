#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include "util/random.hpp"
#include <cstddef>
#include <cstdint>
#include <cuda/devices>
#include <cuda/stream>
#include <nvbench/nvbench.cuh>

namespace {
    void argmax(nvbench::state& state) {
        using namespace inference;

        const auto size = static_cast<std::size_t>(state.get_int64("Elements"));
        const cuda::stream stream(cuda::devices[0]);
        const auto logits = test::random_tensor<bf16>(stream, { size });
        const auto index = Tensor::empty<std::int64_t>(stream, { 1 });
        auto scratch = kernels::make_argmax_scratch(stream, size);
        stream.sync();

        state.add_element_count(size);
        state.add_global_memory_reads<bf16>(size);
        state.add_global_memory_writes<std::int64_t>(1);

        state.exec([&](nvbench::launch& launch) { kernels::argmax(cuda::stream_ref(launch.get_stream()), logits, scratch.view(), index.data<std::int64_t>()); });
    }
} // namespace

NVBENCH_BENCH(argmax).add_int64_axis("Elements", { 4'096, 151'936, 1'000'000 }).set_timeout(3);

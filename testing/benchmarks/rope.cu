#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "kernels/rope/cache.hpp"
#include "types/bf16.hpp"
#include "util/random.hpp"
#include <cstddef>
#include <cuda/devices>
#include <cuda/stream>
#include <nvbench/nvbench.cuh>

namespace {
    constexpr std::size_t head_size = 128;
    constexpr std::size_t max_position = 4'096;
    constexpr std::size_t token_pos = 1'000;
    constexpr float theta = 1'000'000.0f;

    void rope(nvbench::state& state) {
        using namespace inference;

        const auto head_count = static_cast<std::size_t>(state.get_int64("Heads"));
        const cuda::stream stream(cuda::devices[0]);
        const auto cache = kernels::make_rope_cache(stream, max_position, head_size, theta);
        const auto values = test::random_tensor<bf16>(stream, { head_count, head_size });
        stream.sync();

        state.add_element_count(head_count * head_size);
        state.add_global_memory_reads<bf16>(head_count * head_size);
        state.add_global_memory_reads<float>(head_size);
        state.add_global_memory_writes<bf16>(head_count * head_size);

        state.exec([&](nvbench::launch& launch) { kernels::rope(cuda::stream_ref(launch.get_stream()), values, cache.view(), token_pos); });
    }
} // namespace

NVBENCH_BENCH(rope)
    .add_int64_axis("Heads", { 8, 64, 1'024 })
    .set_timeout(3);

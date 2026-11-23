#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "kernels/rope/cache.hpp"
#include "types/bf16.hpp"
#include "util/device_scalar.hpp"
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
    constexpr float epsilon = 1e-6f;

    void qk_norm_rope(nvbench::state& state) {
        using namespace inference;

        const auto query_head_count = static_cast<std::size_t>(state.get_int64("Heads"));
        const auto key_head_count = query_head_count / 2;
        const cuda::stream stream(cuda::devices[0]);
        const auto cache = kernels::make_rope_cache(stream, max_position, head_size, theta);
        const auto query = test::random_tensor<bf16>(stream, { query_head_count, head_size });
        const auto key = test::random_tensor<bf16>(stream, { key_head_count, head_size });
        const auto value = test::random_tensor<bf16>(stream, { key_head_count, head_size });
        const auto q_norm = test::random_tensor<bf16>(stream, { head_size });
        const auto k_norm = test::random_tensor<bf16>(stream, { head_size });
        const auto key_cache = Tensor::empty<bf16>(stream, { token_pos + 1, key_head_count, head_size });
        const auto value_cache = Tensor::empty<bf16>(stream, { token_pos + 1, key_head_count, head_size });
        util::DeviceScalar<std::size_t> position(stream);
        position.to_device(token_pos);
        stream.sync();

        const auto elements = (query_head_count + 2 * key_head_count) * head_size;
        state.add_element_count(elements);
        state.add_global_memory_reads<bf16>(elements + 2 * head_size);
        state.add_global_memory_reads<float>(head_size);
        state.add_global_memory_writes<bf16>(elements);

        state.exec([&](nvbench::launch& launch) {
            kernels::qk_norm_rope(cuda::stream_ref(launch.get_stream()), query, key, value, q_norm, k_norm, key_cache, value_cache, cache.view(),
                                  position.device_data(), epsilon);
        });
    }
} // namespace

NVBENCH_BENCH(qk_norm_rope)
    .add_int64_axis("Heads", { 16, 64, 1'024 })
    .set_timeout(3);

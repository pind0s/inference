#include "core/tensor.hpp"
#include "kernels/flash_attention/scratch.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include "util/device_scalar.hpp"
#include "util/random.hpp"
#include <cstddef>
#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/stream>
#include <nvbench/nvbench.cuh>

namespace {
    constexpr std::size_t head_size = 128;
    constexpr std::size_t query_head_count = 32;
    constexpr std::size_t key_head_count = 8;

    void flash_attention(nvbench::state& state) {
        using namespace inference;

        const auto context = static_cast<std::size_t>(state.get_int64("Context"));
        const auto token_pos = context - 1;
        const cuda::stream stream(cuda::devices[0]);
        const auto query = test::random_tensor<bf16>(stream, { query_head_count, head_size });
        const auto key = test::random_tensor<bf16>(stream, { context, key_head_count, head_size });
        const auto value = test::random_tensor<bf16>(stream, { context, key_head_count, head_size });
        const auto output = Tensor::empty<bf16>(stream, { query_head_count, head_size });
        const auto scratch = kernels::make_flash_attention_scratch(stream, query_head_count, head_size, context);
        util::DeviceScalar<std::size_t> position(stream);
        position.to_device(token_pos);
        stream.sync();

        const auto splits = cuda::ceil_div(context, kernels::kv_tile_size);
        const auto scratch_elements = query_head_count * splits * (head_size + 2);
        state.add_element_count(query_head_count * context * head_size);
        state.add_global_memory_reads<bf16>((query_head_count + 2 * context * key_head_count) * head_size);
        state.add_global_memory_reads<float>(scratch_elements);
        state.add_global_memory_writes<float>(scratch_elements);
        state.add_global_memory_writes<bf16>(query_head_count * head_size);

        state.exec([&](nvbench::launch& launch) {
            kernels::flash_attention(cuda::stream_ref(launch.get_stream()), query, key, value, output, scratch.view(), position.device_data());
        });
    }
} // namespace

NVBENCH_BENCH(flash_attention)
    .add_int64_axis("Context", { 128, 1'024, 8'192 })
    .set_timeout(3);

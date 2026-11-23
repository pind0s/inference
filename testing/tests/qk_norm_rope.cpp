#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "kernels/rope/cache.hpp"
#include "types/bf16.hpp"
#include "util/device_scalar.hpp"
#include "util/random.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cuda/devices>
#include <cuda/numeric>
#include <span>
#include <vector>

namespace {
    using inference::bf16;

    constexpr std::size_t head_size = 128;
    constexpr std::size_t max_position = 1'024;
    constexpr float theta = 1'000'000.0f;
    constexpr float epsilon = 1e-6f;

    std::vector<bf16> reference_norm_rope(const std::span<const bf16> values, const std::span<const bf16> norm, const std::span<const float> cosine,
                                          const std::span<const float> sine, const std::size_t token_pos) {
        const auto half_size = head_size / 2;
        const auto head_count = values.size() / head_size;
        std::vector<bf16> output(values.size());
        for (std::size_t head = 0; head < head_count; ++head) {
            const auto row = values.subspan(head * head_size, head_size);
            float sum_of_squares = 0.0f;
            for (const float value : row) {
                sum_of_squares += value * value;
            }
            const float scale = 1.0f / std::sqrt(sum_of_squares / head_size + epsilon);
            for (std::size_t index = 0; index < half_size; ++index) {
                const float cos = cosine[token_pos * half_size + index];
                const float sin = sine[token_pos * half_size + index];
                const float x = float(row[index]) * float(norm[index]) * scale;
                const float y = float(row[half_size + index]) * float(norm[half_size + index]) * scale;
                output[head * head_size + index] = x * cos - y * sin;
                output[head * head_size + half_size + index] = y * cos + x * sin;
            }
        }
        return output;
    }
} // namespace

TEST_CASE("qk_norm_rope matches the reference", "[kernels][qk_norm_rope]") {
    using namespace inference;

    const auto [query_head_count, key_head_count] = GENERATE(table<std::size_t, std::size_t>({ { 1, 1 }, { 16, 8 }, { 2, 4 } }));
    const auto token_pos = GENERATE(0uz, 1uz, 1'023uz);
    CAPTURE(query_head_count, key_head_count, token_pos);

    const cuda::stream stream(cuda::devices[0]);
    const auto cache = kernels::make_rope_cache(stream, max_position, head_size, theta);
    const auto cosine = cache.cosine.to_host<float>(stream);
    const auto sine = cache.sine.to_host<float>(stream);

    const auto query = test::random<bf16>(query_head_count * head_size);
    const auto key = test::random<bf16>(key_head_count * head_size);
    const auto value = test::random<bf16>(key_head_count * head_size);
    const auto q_norm = test::random<bf16>(head_size);
    const auto k_norm = test::random<bf16>(head_size);
    const auto expected_query = reference_norm_rope(query, q_norm, cosine, sine, token_pos);
    const auto expected_key = reference_norm_rope(key, k_norm, cosine, sine, token_pos);

    const auto query_device = Tensor::from(stream, query, { query_head_count, head_size });
    const auto key_device = Tensor::from(stream, key, { key_head_count, head_size });
    const auto value_device = Tensor::from(stream, value, { key_head_count, head_size });
    const auto q_norm_device = Tensor::from(stream, q_norm, { head_size });
    const auto k_norm_device = Tensor::from(stream, k_norm, { head_size });
    const auto key_cache = test::random_tensor<bf16>(stream, { max_position, key_head_count, head_size });
    const auto value_cache = test::random_tensor<bf16>(stream, { max_position, key_head_count, head_size });
    util::DeviceScalar<std::size_t> position(stream);
    position.to_device(token_pos);
    kernels::qk_norm_rope(stream, query_device, key_device, value_device, q_norm_device, k_norm_device, key_cache, value_cache, cache.view(),
                          position.device_data(), epsilon);

    const auto actual_query = query_device.to_host<bf16>(stream);
    for (std::size_t index = 0; index < actual_query.size(); ++index) {
        const float actual_value = actual_query[index];
        const float expected_value = expected_query[index];
        CAPTURE(index, actual_value, expected_value);
        CHECK(cuda::isclose(actual_query[index], expected_query[index]));
    }

    const auto row_begin = token_pos * key_head_count * head_size;
    const auto actual_key_cache = key_cache.to_host<bf16>(stream);
    for (std::size_t index = 0; index < expected_key.size(); ++index) {
        const float actual_value = actual_key_cache[row_begin + index];
        const float expected_value = expected_key[index];
        CAPTURE(index, actual_value, expected_value);
        CHECK(cuda::isclose(actual_key_cache[row_begin + index], expected_key[index]));
    }

    const auto actual_value_cache = value_cache.to_host<bf16>(stream);
    for (std::size_t index = 0; index < value.size(); ++index) {
        CAPTURE(index);
        CHECK(float(actual_value_cache[row_begin + index]) == float(value[index]));
    }
}

#include "core/tensor.hpp"
#include "kernels/flash_attention/scratch.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include "util/device_scalar.hpp"
#include "util/random.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cuda/devices>
#include <cuda/numeric>
#include <limits>
#include <span>
#include <vector>

namespace {
    using inference::bf16;

    constexpr std::size_t head_size = 128;
    constexpr std::size_t max_context = 1'024;

    std::vector<bf16> reference_attention(const std::span<const bf16> query, const std::span<const bf16> key, const std::span<const bf16> value,
                                          const std::size_t key_head_count, const std::size_t token_pos) {
        const auto query_head_count = query.size() / head_size;
        const auto queries_per_key = query_head_count / key_head_count;
        const auto attention_scale = 1.0f / std::sqrt(float(head_size));
        const auto key_index = [&](const std::size_t position, const std::size_t head, const std::size_t index) {
            return (position * key_head_count + head) * head_size + index;
        };

        std::vector<bf16> output(query.size());
        std::vector<float> scores(token_pos + 1);
        for (std::size_t query_head = 0; query_head < query_head_count; ++query_head) {
            const auto key_head = query_head / queries_per_key;
            auto maximum = -std::numeric_limits<float>::infinity();
            for (std::size_t position = 0; position <= token_pos; ++position) {
                float dot = 0.0f;
                for (std::size_t index = 0; index < head_size; ++index) {
                    dot += float(query[query_head * head_size + index]) * float(key[key_index(position, key_head, index)]);
                }
                scores[position] = dot * attention_scale;
                maximum = std::fmax(maximum, scores[position]);
            }

            float denominator = 0.0f;
            for (auto& score : scores) {
                score = std::exp(score - maximum);
                denominator += score;
            }

            for (std::size_t index = 0; index < head_size; ++index) {
                float numerator = 0.0f;
                for (std::size_t position = 0; position <= token_pos; ++position) {
                    numerator += scores[position] * float(value[key_index(position, key_head, index)]);
                }
                output[query_head * head_size + index] = numerator / denominator;
            }
        }
        return output;
    }
} // namespace

TEST_CASE("flash_attention matches the reference", "[kernels][flash_attention]") {
    using namespace inference;

    const auto [query_head_count, key_head_count] = GENERATE(table<std::size_t, std::size_t>({ { 1, 1 }, { 16, 8 }, { 32, 8 } }));
    const auto token_pos = GENERATE(0uz, 15uz, 16uz, 17uz, 1'023uz);
    CAPTURE(query_head_count, key_head_count, token_pos);

    const auto query = test::random<bf16>(query_head_count * head_size);
    const auto key = test::random<bf16>(max_context * key_head_count * head_size);
    const auto value = test::random<bf16>(max_context * key_head_count * head_size);
    const auto expected = reference_attention(query, key, value, key_head_count, token_pos);

    const cuda::stream stream(cuda::devices[0]);
    const auto query_device = Tensor::from(stream, query, { query_head_count, head_size });
    const auto key_device = Tensor::from(stream, key, { max_context, key_head_count, head_size });
    const auto value_device = Tensor::from(stream, value, { max_context, key_head_count, head_size });
    const auto output = Tensor::empty<bf16>(stream, { query_head_count, head_size });
    const auto scratch = kernels::make_flash_attention_scratch(stream, query_head_count, head_size, max_context);
    util::DeviceScalar<std::size_t> position(stream);
    position.to_device(token_pos);
    kernels::flash_attention(stream, query_device, key_device, value_device, output, scratch.view(), position.device_data());

    const auto actual = output.to_host<bf16>(stream);
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const float actual_value = actual[index];
        const float expected_value = expected[index];
        CAPTURE(index, actual_value, expected_value);
        CHECK(cuda::isclose(actual_value, expected_value, 0.01f, 0.01f));
    }
}

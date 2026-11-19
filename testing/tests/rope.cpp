#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "kernels/rope_cache.hpp"
#include "types/bf16.hpp"
#include "util/random.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cuda/devices>
#include <cuda/numeric>
#include <span>
#include <vector>

namespace {
    using inference::bf16;

    constexpr std::size_t max_position = 1'024;
    constexpr float theta = 1'000'000.0f;

    std::vector<bf16> reference_rope(const std::span<const bf16> values, const std::span<const float> cosine, const std::span<const float> sine,
                                     const std::size_t head_size, const std::size_t token_pos) {
        const auto half_size = head_size / 2;
        const auto head_count = values.size() / head_size;
        std::vector<bf16> output(values.size());
        for (std::size_t head = 0; head < head_count; ++head) {
            for (std::size_t index = 0; index < half_size; ++index) {
                const float sin = sine[token_pos * half_size + index];
                const float cos = cosine[token_pos * half_size + index];
                const float first = values[head * head_size + index];
                const float second = values[head * head_size + half_size + index];
                output[head * head_size + index] = first * cos - second * sin;
                output[head * head_size + half_size + index] = first * sin + second * cos;
            }
        }
        return output;
    }
} // namespace

TEST_CASE("rope matches the reference", "[kernels][rope]") {
    using namespace inference;

    const auto head_count = GENERATE(1uz, 8uz, 16uz);
    const auto head_size = GENERATE(2uz, 64uz, 128uz);
    const auto token_pos = GENERATE(0uz, 1uz, 1'023uz);
    CAPTURE(head_count, head_size, token_pos);

    const cuda::stream stream(cuda::devices[0]);
    const auto cache = kernels::make_rope_cache(stream, max_position, head_size, theta);
    const auto cosine = cache.cosine.to_host<float>(stream);
    const auto sine = cache.sine.to_host<float>(stream);

    const auto values = test::random<bf16>(head_count * head_size);
    const auto expected = reference_rope(values, cosine, sine, head_size, token_pos);

    const auto values_device = Tensor::from(stream, values, { head_count, head_size });
    kernels::rope(stream, values_device, cache.view(), token_pos);

    const auto actual = values_device.to_host<bf16>(stream);
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const float actual_value = actual[index];
        const float expected_value = expected[index];
        CAPTURE(index, actual_value, expected_value);
        CHECK(cuda::isclose(actual[index], expected[index]));
    }
}

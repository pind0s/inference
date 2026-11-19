#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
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

    constexpr float epsilon = 1e-6f;

    std::vector<bf16> reference_rmsnorm(const std::span<const bf16> input, const std::span<const bf16> weight) {
        const auto hidden_size = input.size();
        float sum_of_squares = 0.0f;
        for (std::size_t index = 0; index < hidden_size; ++index) {
            const float value = input[index];
            sum_of_squares += value * value;
        }
        const float scale = 1.0f / std::sqrt(sum_of_squares / hidden_size + epsilon);
        std::vector<bf16> output(hidden_size);
        for (std::size_t index = 0; index < hidden_size; ++index) {
            const float value = input[index];
            const float weight_value = weight[index];
            output[index] = value * scale * weight_value;
        }
        return output;
    }

    std::vector<bf16> reference_rmsnorm_add(const std::span<bf16> residual, const std::span<const bf16> residual_update, const std::span<const bf16> weight) {
        const auto hidden_size = residual.size();
        float sum_of_squares = 0.0f;
        for (std::size_t index = 0; index < hidden_size; ++index) {
            const float value = float(residual[index]) + float(residual_update[index]);
            residual[index] = value;
            sum_of_squares += value * value;
        }
        const float scale = 1.0f / std::sqrt(sum_of_squares / hidden_size + epsilon);
        std::vector<bf16> output(hidden_size);
        for (std::size_t index = 0; index < hidden_size; ++index) {
            const float weight_value = weight[index];
            output[index] = float(residual[index]) * scale * weight_value;
        }
        return output;
    }
} // namespace

TEST_CASE("rmsnorm matches the reference", "[kernels][rmsnorm]") {
    using namespace inference;

    const auto hidden_size = GENERATE(1uz, 255uz, 256uz, 257uz, 4096uz);
    CAPTURE(hidden_size);

    const auto input = test::random<bf16>(hidden_size);
    const auto weight = test::random<bf16>(hidden_size);
    const auto expected = reference_rmsnorm(input, weight);

    const cuda::stream stream(cuda::devices[0]);
    const auto input_device = Tensor::from(stream, input, { hidden_size });
    const auto weight_device = Tensor::from(stream, weight, { hidden_size });
    const auto output = Tensor::empty<bf16>(stream, { hidden_size });
    kernels::rmsnorm(stream, input_device, weight_device, output, epsilon);

    const auto actual = output.to_host<bf16>(stream);
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const float actual_value = actual[index];
        const float expected_value = expected[index];
        CAPTURE(index, actual_value, expected_value);
        CHECK(cuda::isclose(actual[index], expected[index]));
    }
}

TEST_CASE("rmsnorm_add matches the reference", "[kernels][rmsnorm]") {
    using namespace inference;

    const auto hidden_size = GENERATE(1uz, 255uz, 256uz, 257uz, 4096uz);
    CAPTURE(hidden_size);

    const auto residual = test::random<bf16>(hidden_size);
    const auto residual_update = test::random<bf16>(hidden_size);
    const auto weight = test::random<bf16>(hidden_size);
    auto expected_residual = residual;
    const auto expected = reference_rmsnorm_add(expected_residual, residual_update, weight);

    const cuda::stream stream(cuda::devices[0]);
    const auto residual_device = Tensor::from(stream, residual, { hidden_size });
    const auto update_device = Tensor::from(stream, residual_update, { hidden_size });
    const auto weight_device = Tensor::from(stream, weight, { hidden_size });
    const auto output = Tensor::empty<bf16>(stream, { hidden_size });
    kernels::rmsnorm_add(stream, residual_device, update_device, weight_device, output, epsilon);

    const auto actual_residual = residual_device.to_host<bf16>(stream);
    const auto actual = output.to_host<bf16>(stream);
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const float actual_residual_value = actual_residual[index];
        const float expected_residual_value = expected_residual[index];
        const float actual_value = actual[index];
        const float expected_value = expected[index];
        CAPTURE(index, actual_residual_value, expected_residual_value, actual_value, expected_value);
        CHECK(actual_residual_value == expected_residual_value);
        CHECK(cuda::isclose(actual[index], expected[index]));
    }
}

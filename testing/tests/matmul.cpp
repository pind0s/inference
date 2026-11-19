#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include "util/random.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cublas_v2.h>
#include <cuda/devices>
#include <cuda/numeric>
#include <span>
#include <vector>

namespace {
    using inference::bf16;

    std::vector<bf16> reference_matmul(const std::span<const bf16> input, const std::span<const bf16> weights, const std::size_t inner_size) {
        const auto rows = input.size() / inner_size;
        const auto columns = weights.size() / inner_size;
        std::vector<bf16> output(rows * columns);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t column = 0; column < columns; ++column) {
                float sum = 0.0f;
                for (std::size_t index = 0; index < inner_size; ++index) {
                    sum += float(input[row * inner_size + index]) * float(weights[column * inner_size + index]);
                }
                output[row * columns + column] = sum;
            }
        }
        return output;
    }
} // namespace

TEST_CASE("matmul matches the reference", "[kernels][matmul]") {
    using namespace inference;

    const auto rows = GENERATE(1uz, 4uz);
    const auto inner_size = GENERATE(1uz, 255uz, 1'024uz);
    const auto columns = GENERATE(1uz, 257uz, 3'072uz);
    CAPTURE(rows, inner_size, columns);

    const auto input = test::random<bf16>(rows * inner_size);
    const auto weights = test::random<bf16>(columns * inner_size);
    const auto expected = reference_matmul(input, weights, inner_size);

    const cuda::stream stream(cuda::devices[0]);
    cublasHandle_t handle = nullptr;
    REQUIRE(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    REQUIRE(cublasSetStream(handle, stream.get()) == CUBLAS_STATUS_SUCCESS);

    const auto input_device = Tensor::from(stream, input, { rows, inner_size });
    const auto weights_device = Tensor::from(stream, weights, { columns, inner_size });
    const auto output = Tensor::empty<bf16>(stream, { rows, columns });
    kernels::matmul(handle, input_device, weights_device, output);

    const auto actual = output.to_host<bf16>(stream);
    cublasDestroy(handle);
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const float actual_value = actual[index];
        const float expected_value = expected[index];
        CAPTURE(index, actual_value, expected_value);
        CHECK(cuda::isclose(actual_value, expected_value, 0.01f, 0.01f));
    }
}

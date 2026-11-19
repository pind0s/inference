#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include "util/random.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cuda/devices>
#include <vector>

TEST_CASE("add matches the reference", "[kernels][add]") {
    using namespace inference;

    const auto size = GENERATE(1uz, 255uz, 256uz, 257uz, 100'000uz);
    CAPTURE(size);

    const auto left = test::random<bf16>(size, -10.0f, 10.0f);
    const auto right = test::random<bf16>(size, -10.0f, 10.0f);
    std::vector<float> expected(size);
    for (std::size_t index = 0; index < size; ++index) {
        const float left_value = left[index];
        const float right_value = right[index];
        const bf16 sum = left_value + right_value;
        expected[index] = sum;
    }

    const cuda::stream stream(cuda::devices[0]);
    const auto left_device = Tensor::from(stream, left, { size });
    const auto right_device = Tensor::from(stream, right, { size });
    const auto output = Tensor::empty<bf16>(stream, { size });
    kernels::add(stream, left_device, right_device, output);

    const auto output_host = output.to_host<bf16>(stream);
    std::vector<float> actual(size);
    for (std::size_t index = 0; index < size; ++index) {
        actual[index] = output_host[index];
    }
    CHECK(actual == expected);
}

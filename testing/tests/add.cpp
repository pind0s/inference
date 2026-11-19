#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "util/random.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cuda/devices>
#include <cuda_bf16.h>
#include <vector>

TEST_CASE("add matches the reference", "[kernels][add]") {
    using namespace inference;

    const auto size = GENERATE(1uz, 255uz, 256uz, 257uz, 100'000uz);
    CAPTURE(size);

    const auto left = test::random<__nv_bfloat16>(size, -10.0f, 10.0f);
    const auto right = test::random<__nv_bfloat16>(size, -10.0f, 10.0f);
    std::vector<float> expected(size);
    for (std::size_t index = 0; index < size; ++index) {
        expected[index] = __bfloat162float(__float2bfloat16(__bfloat162float(left[index]) + __bfloat162float(right[index])));
    }

    const cuda::stream stream(cuda::devices[0]);
    const auto left_device = Tensor::from(stream, left, { size });
    const auto right_device = Tensor::from(stream, right, { size });
    const auto output = Tensor::empty<__nv_bfloat16>(stream, { size });
    kernels::add(stream, left_device, right_device, output);

    const auto output_host = output.to_host<__nv_bfloat16>(stream);
    std::vector<float> actual(size);
    for (std::size_t index = 0; index < size; ++index) {
        actual[index] = __bfloat162float(output_host[index]);
    }
    CHECK(actual == expected);
}

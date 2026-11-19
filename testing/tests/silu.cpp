#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include "util/random.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cuda/devices>
#include <cuda/numeric>
#include <vector>

TEST_CASE("silu matches the reference", "[kernels][silu]") {
    using namespace inference;

    const auto size = GENERATE(1uz, 255uz, 256uz, 257uz, 100'000uz);
    CAPTURE(size);

    const auto gate = test::random<bf16>(size, -10.0f, 10.0f);
    const auto up = test::random<bf16>(size, -10.0f, 10.0f);
    std::vector<bf16> expected(size);
    for (std::size_t index = 0; index < size; ++index) {
        const float gate_value = gate[index];
        const float up_value = up[index];
        expected[index] = gate_value / (1.0f + std::exp(-gate_value)) * up_value;
    }

    const cuda::stream stream(cuda::devices[0]);
    const auto gate_device = Tensor::from(stream, gate, { size });
    const auto up_device = Tensor::from(stream, up, { size });
    const auto output = Tensor::empty<bf16>(stream, { size });
    kernels::silu(stream, gate_device, up_device, output);

    const auto actual = output.to_host<bf16>(stream);
    for (std::size_t index = 0; index < size; ++index) {
        const float actual_value = actual[index];
        const float expected_value = expected[index];
        CAPTURE(index, actual_value, expected_value);
        CHECK(cuda::isclose(actual[index], expected[index]));
    }
}

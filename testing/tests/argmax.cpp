#include "core/tensor.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include "util/random.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstddef>
#include <cstdint>
#include <cuda/devices>
#include <vector>

TEST_CASE("argmax matches the reference", "[kernels][argmax]") {
    using namespace inference;

    const auto size = GENERATE(1uz, 255uz, 256uz, 257uz, 151'936uz);
    CAPTURE(size);

    const auto logits = test::random<bf16>(size, -10.0f, 10.0f);
    std::int64_t expected = 0;
    for (std::size_t index = 1; index < size; ++index) {
        if (static_cast<float>(logits[index]) > static_cast<float>(logits[expected])) {
            expected = static_cast<std::int64_t>(index);
        }
    }

    const cuda::stream stream(cuda::devices[0]);
    const auto logits_device = Tensor::from(stream, logits, { size });
    const auto index = Tensor::empty<std::int64_t>(stream, { 1 });
    auto scratch = kernels::make_argmax_scratch(stream, logits_device.size());
    kernels::argmax(stream, logits_device, scratch.view(), index.data<std::int64_t>());

    CHECK(index.to_host<std::int64_t>(stream)[0] == expected);
}

TEST_CASE("argmax returns the first of equal maximums", "[kernels][argmax]") {
    using namespace inference;

    constexpr std::size_t size = 1'000;
    std::vector<bf16> logits(size, bf16(0.0f));
    logits[700] = bf16(5.0f);
    logits[300] = bf16(5.0f);

    const cuda::stream stream(cuda::devices[0]);
    const auto logits_device = Tensor::from(stream, logits, { size });
    const auto index = Tensor::empty<std::int64_t>(stream, { 1 });
    auto scratch = kernels::make_argmax_scratch(stream, logits_device.size());
    kernels::argmax(stream, logits_device, scratch.view(), index.data<std::int64_t>());

    CHECK(index.to_host<std::int64_t>(stream)[0] == 300);
}

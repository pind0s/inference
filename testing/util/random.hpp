#pragma once
#include "core/tensor.hpp"
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace inference::test {
    struct Seed {
        Seed(): value(counter++) { }

        explicit Seed(const std::uint32_t value): value(value) { }

        std::uint32_t value;

    private:
        inline static std::uint32_t counter = 0;
    };

    template <typename T>
    [[nodiscard]] std::vector<T> random(const std::size_t count, const float min = -1.0f, const float max = 1.0f, const Seed seed = {}) {
        std::mt19937 generator(seed.value);
        std::uniform_real_distribution distribution(min, max);
        std::vector<T> values(count);
        for (auto& value : values) {
            value = static_cast<T>(distribution(generator));
        }
        return values;
    }

    template <typename T>
    [[nodiscard]] Tensor random_tensor(const cuda::stream_ref stream, const Shape& shape, const float min = -1.0f, const float max = 1.0f, const Seed seed = {}) {
        return Tensor::from(stream, random<T>(shape.size(), min, max, seed), shape);
    }
} // namespace inference::test

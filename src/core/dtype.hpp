#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace inference {
    enum class DType : std::uint8_t {
        BF16,
        F16,
        F32,
        I32,
        I64,
    };

    [[nodiscard]] constexpr std::size_t byte_size(const DType dtype) {
        switch (dtype) {
        case DType::BF16:
        case DType::F16:
            return 2;
        case DType::F32:
        case DType::I32:
            return 4;
        case DType::I64:
            return 8;
        }
        throw std::invalid_argument("byte_size: unknown dtype");
    }

    [[nodiscard]] inline DType dtype_from_string(const std::string_view name) {
        if (name == "BF16" || name == "bfloat16") {
            return DType::BF16;
        }
        if (name == "F16") {
            return DType::F16;
        }
        if (name == "F32") {
            return DType::F32;
        }
        if (name == "I32") {
            return DType::I32;
        }
        if (name == "I64") {
            return DType::I64;
        }
        throw std::invalid_argument("dtype_from_string: unknown dtype " + std::string(name));
    }

    template <typename T>
    struct DTypeOf;

    template <>
    struct DTypeOf<__nv_bfloat16> {
        static constexpr auto value = DType::BF16;
    };

    template <>
    struct DTypeOf<__half> {
        static constexpr auto value = DType::F16;
    };

    template <>
    struct DTypeOf<float> {
        static constexpr auto value = DType::F32;
    };

    template <>
    struct DTypeOf<std::int32_t> {
        static constexpr auto value = DType::I32;
    };

    template <>
    struct DTypeOf<std::int64_t> {
        static constexpr auto value = DType::I64;
    };

    template <typename T>
    inline constexpr DType dtype_of = DTypeOf<std::remove_cv_t<T>>::value;
} // namespace inference

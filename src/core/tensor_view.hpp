#pragma once
#include "core/shape.hpp"
#include <cstddef>
#include <cuda/std/span>
#include <type_traits>

namespace inference {
    template <typename T>
    class TensorView {
    public:
        constexpr TensorView(T* data, const Shape& shape) noexcept: data_(data), shape_(shape) { }

        [[nodiscard]] constexpr T* data() const noexcept {
            return data_;
        }

        [[nodiscard]] constexpr const Shape& shape() const noexcept {
            return shape_;
        }

        [[nodiscard]] constexpr std::size_t size() const noexcept {
            return shape_.size();
        }

        [[nodiscard]] constexpr T& operator[](const std::size_t index) const noexcept {
            return data_[index];
        }

        [[nodiscard]] constexpr cuda::std::span<T> span() const noexcept {
            return { data_, size() };
        }

    private:
        T* data_ = nullptr;
        Shape shape_;
    };

    static_assert(std::is_trivially_copyable_v<TensorView<float>>);
    static_assert(std::is_trivially_destructible_v<TensorView<float>>);
} // namespace inference

#pragma once
#include "core/shape.hpp"
#include <concepts>
#include <cstddef>
#include <cuda/std/array>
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

        [[nodiscard]] constexpr std::size_t dim(const std::size_t dimension) const noexcept {
            return shape_.dim(dimension);
        }

        [[nodiscard]] constexpr std::size_t size() const noexcept {
            return shape_.size();
        }

        [[nodiscard]] constexpr T& operator[](const std::size_t index) const noexcept {
            return data_[index];
        }

        template <std::integral... Indices>
        [[nodiscard]] constexpr T& operator()(const Indices... indices) const noexcept {
            // one day we'll get c++26 and live happily
            const cuda::std::array<std::size_t, sizeof...(Indices)> index{ static_cast<std::size_t>(indices)... };
            std::size_t offset = 0;
            for (std::size_t dimension = 0; dimension < index.size(); ++dimension) {
                offset += index[dimension] * shape_.stride(dimension);
            }
            return data_[offset];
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

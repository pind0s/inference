#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>

namespace inference {
    class Shape {
    public:
        static constexpr std::size_t max_rank = 4;

        constexpr Shape() = default;

        constexpr Shape(const std::initializer_list<std::size_t> dims): Shape(std::span(dims)) { }

        constexpr explicit Shape(const std::span<const std::size_t> dims): rank_(dims.size()) {
            if (dims.size() > max_rank) {
                throw std::length_error(std::format("Shape: rank {} exceeds {}", dims.size(), max_rank));
            }
            std::ranges::copy(dims, dims_.begin());
            std::size_t stride = 1;
            for (auto index = rank_; index-- > 0;) {
                strides_[index] = stride;
                stride *= dims_[index];
            }
            size_ = stride;
        }

        constexpr Shape(const std::span<const std::size_t> dims, const std::span<const std::size_t> strides): Shape(dims) {
            if (strides.size() != dims.size()) {
                throw std::invalid_argument(std::format("Shape: {} strides for rank {}", strides.size(), dims.size()));
            }
            std::ranges::copy(strides, strides_.begin());
        }

        [[nodiscard]] constexpr std::size_t rank() const noexcept {
            return rank_;
        }

        [[nodiscard]] constexpr std::size_t dim(const std::size_t index) const {
            if (index >= rank_) {
                throw std::out_of_range(std::format("Shape: dim {} out of range for rank {}", index, rank_));
            }
            return dims_[index];
        }

        [[nodiscard]] constexpr std::span<const std::size_t> dims() const noexcept {
            return std::span(dims_).first(rank_);
        }

        [[nodiscard]] constexpr std::size_t stride(const std::size_t index) const {
            if (index >= rank_) {
                throw std::out_of_range(std::format("Shape: stride {} out of range for rank {}", index, rank_));
            }
            return strides_[index];
        }

        [[nodiscard]] constexpr std::span<const std::size_t> strides() const noexcept {
            return std::span(strides_).first(rank_);
        }

        [[nodiscard]] constexpr bool is_contiguous() const {
            return std::ranges::equal(strides(), Shape(dims()).strides());
        }

        [[nodiscard]] constexpr std::size_t size() const noexcept {
            return size_;
        }

        [[nodiscard]] constexpr bool operator==(const Shape& other) const noexcept {
            return std::ranges::equal(dims(), other.dims());
        }

        [[nodiscard]] std::string to_string() const {
            std::string result = "[";
            for (std::size_t index = 0; index < rank_; ++index) {
                result += std::format("{}{}", index == 0 ? "" : ", ", dims_[index]);
            }
            return result + "]";
        }

    private:
        std::array<std::size_t, max_rank> dims_{};
        std::array<std::size_t, max_rank> strides_{};
        std::size_t rank_ = 0;
        std::size_t size_ = 0;
    };
} // namespace inference

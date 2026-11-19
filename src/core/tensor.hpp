#pragma once
#include "types/dtype.hpp"
#include "core/shape.hpp"
#include "core/tensor_view.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/std/span>
#include <cuda/stream>
#include <format>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace inference {
    class Tensor {
    public:
        using Storage = cuda::device_buffer<std::byte>;

        constexpr Tensor() = default;

        Tensor(Storage storage, const Shape& shape, const DType dtype): Tensor(std::make_shared<Storage>(std::move(storage)), 0, shape, dtype) { }

        template <std::ranges::contiguous_range Range>
        [[nodiscard]] static Tensor from(const cuda::stream_ref stream, const Range& values, const Shape& shape) {
            using T = std::ranges::range_value_t<Range>;
            const auto elements = std::span(std::ranges::data(values), std::ranges::size(values));
            if (elements.size() != shape.size()) {
                throw std::invalid_argument(std::format("Tensor::from: {} values do not fit shape {}", elements.size(), shape.to_string()));
            }
            return Tensor(cuda::make_device_buffer<std::byte>(stream, stream.device(), std::as_bytes(elements)), shape, dtype_of<T>);
        }

        template <typename T>
        [[nodiscard]] static Tensor empty(const cuda::stream_ref stream, const Shape& shape) {
            return Tensor(cuda::make_device_buffer<std::byte>(stream, stream.device(), shape.size() * byte_size(dtype_of<T>), cuda::no_init), shape,
                          dtype_of<T>);
        }

        [[nodiscard]] constexpr const Shape& shape() const noexcept {
            return shape_;
        }

        [[nodiscard]] constexpr DType dtype() const noexcept {
            return dtype_;
        }

        [[nodiscard]] constexpr std::size_t rank() const noexcept {
            return shape_.rank();
        }

        [[nodiscard]] constexpr std::size_t dim(const std::size_t index) const {
            return shape_.dim(index);
        }

        [[nodiscard]] constexpr std::size_t size() const noexcept {
            return shape_.size();
        }

        [[nodiscard]] constexpr std::size_t size_bytes() const noexcept {
            return size() * byte_size(dtype_);
        }

        template <typename T>
        [[nodiscard]] T* data() const {
            check_dtype<T>();
            return reinterpret_cast<T*>(bytes());
        }

        template <typename T>
        [[nodiscard]] TensorView<T> view() const {
            return { data<T>(), shape_ };
        }

        template <typename T>
        // NOLINTNEXTLINE(*-explicit-conversions)
        /* implicit */ operator TensorView<T>() const {
            return view<T>();
        }

        template <typename T>
        [[nodiscard]] std::vector<T> to_host(const cuda::stream_ref stream) const {
            std::vector<T> host(size());
            if (host.empty()) {
                return host;
            }
            cuda::copy_bytes(stream, cuda::std::span<const T>(data<T>(), size()), host);
            stream.sync();
            return host;
        }

        [[nodiscard]] Tensor select(const std::size_t index) const {
            if (index >= dim(0)) {
                throw std::out_of_range(std::format("Tensor::select: index {} out of range for shape {}", index, shape_.to_string()));
            }
            return Tensor(storage_, offset_ + index * row_bytes(), Shape(shape_.dims().subspan(1)), dtype_);
        }

        [[nodiscard]] Tensor slice(const std::size_t begin, const std::size_t end) const {
            if (begin > end || end > dim(0)) {
                throw std::out_of_range(std::format("Tensor::slice: range [{}, {}) out of range for shape {}", begin, end, shape_.to_string()));
            }
            std::array<std::size_t, Shape::max_rank> dims{};
            std::ranges::copy(shape_.dims(), dims.begin());
            dims[0] = end - begin;
            const Shape shape(std::span<const std::size_t>(dims).first(shape_.rank()), shape_.strides());
            return Tensor(storage_, offset_ + begin * row_bytes(), shape, dtype_);
        }

        [[nodiscard]] Tensor reshape(const Shape& shape) const {
            if (shape.size() != size()) {
                throw std::invalid_argument(std::format("Tensor::reshape: {} and {} differ in size", shape_.to_string(), shape.to_string()));
            }
            return Tensor(storage_, offset_, shape, dtype_);
        }

    private:
        Tensor(std::shared_ptr<Storage> storage, const std::size_t offset, const Shape& shape, const DType dtype) noexcept
            : storage_(std::move(storage)),
              offset_(offset),
              shape_(shape),
              dtype_(dtype) { }

        template <typename T>
        void check_dtype() const {
            if (dtype_of<T> != dtype_) {
                throw std::invalid_argument("Tensor: element type does not match dtype");
            }
        }

        [[nodiscard]] std::byte* bytes() const noexcept {
            return storage_ ? storage_->data() + offset_ : nullptr;
        }

        [[nodiscard]] constexpr std::size_t row_bytes() const {
            return Shape(shape_.dims().subspan(1)).size() * byte_size(dtype_);
        }

        std::shared_ptr<Storage> storage_;
        std::size_t offset_ = 0;
        Shape shape_;
        DType dtype_ = DType::BF16;
    };
} // namespace inference

#pragma once
#include "util/non_copyable.hpp"
#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/std/span>
#include <cuda/stream>

namespace inference::util {
    template <typename T>
    class DeviceScalar : base::NonCopyable {
    public:
        explicit DeviceScalar(const cuda::stream_ref stream): buf(cuda::make_device_buffer<T>(stream, stream.device(), 1, cuda::no_init)) { }

        [[nodiscard]] T* device_data() noexcept {
            return buf.data();
        }

        void to_device(const T value) {
            host_ = value;
            cuda::copy_bytes(buf.stream(), cuda::std::span(&host_, 1), buf);
        }

        [[nodiscard]] T to_host() {
            cuda::copy_bytes(buf.stream(), buf, cuda::std::span(&host_, 1));
            buf.stream().sync();
            return host_;
        }

    private:
        cuda::device_buffer<T> buf;
        T host_{};
    };
} // namespace inference::util

#pragma once
#include "types/dtype.hpp"
#include "core/shape.hpp"
#include "core/tensor.hpp"
#include "loader/weights.hpp"
#include "util/files.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda/buffer>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace inference::safetensors {
    struct TensorDescriptor {
        std::size_t data_begin{};
        std::size_t data_end{};
        DType dtype{};
        Shape shape;

        [[nodiscard]] static TensorDescriptor from_json(const nlohmann::json& json) {
            std::array<std::size_t, 2> data_offsets{};
            json.at("data_offsets").get_to(data_offsets);
            const auto dims = json.at("shape").get<std::vector<std::size_t>>();
            return TensorDescriptor{
                .data_begin = data_offsets[0],
                .data_end = data_offsets[1],
                .dtype = dtype_from_string(json.at("dtype").get<std::string>()),
                .shape = Shape(dims),
            };
        }
    };

    // todo add support for models that are sharded into multiple files
    // todo move file reading out of here, should probably just accept json here and move everyting out
    [[nodiscard]] inline Weights load_weights(const std::filesystem::path& path, const cuda::stream_ref stream) {
        const auto file = util::read_file(path);
        const auto file_span = std::span(file);

        std::uint64_t header_size{};
        std::memcpy(&header_size, file_span.data(), sizeof(header_size));

        const auto header_bytes = file_span.subspan(sizeof(header_size)).first(header_size);
        const auto weight_bytes = file_span.subspan(sizeof(header_size) + header_size);

        Weights weights;
        for (const auto& [key, value] : nlohmann::json::parse(header_bytes).items()) {
            if (key == "__metadata__") {
                continue;
            }

            const auto [data_begin, data_end, dtype, shape] = TensorDescriptor::from_json(value);
            const auto bytes = weight_bytes.subspan(data_begin, data_end - data_begin);

            auto tensor = Tensor(cuda::make_device_buffer<std::byte>(stream, stream.device(), bytes), shape, dtype);
            weights.insert(key, std::move(tensor));
        }
        stream.sync();

        return weights;
    }
} // namespace inference::safetensors

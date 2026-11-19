#include "args.hpp"
#include "loader/loader.hpp"
#include "models/qwen3/config.hpp"
#include "models/qwen3/model.hpp"
#include "tokenizer/tokenizer.hpp"
#include <cstdio>
#include <cuda/algorithm>
#include <cuda/devices>
#include <cuda/memory_pool>
#include <exception>
#include <print>
#include <vector>

int main(const int argc, const char* const argv[]) try {
    using namespace inference;

    const auto args = Args::parse(argc, argv);
    const auto& directory = args.model_path;

    const auto device = cuda::devices[0];
    const cuda::stream stream(device);

    const auto tokenizer = loader::load_tokenizer(directory);
    const auto pretrained = loader::load_pretrained(directory, stream);
    const auto config = models::qwen3::Config::from_json(pretrained.config);
    const auto model = models::qwen3::Model::load(config, pretrained.weights);

    const auto used_bytes = cuda::device_default_memory_pool(cuda::devices[0]).attribute(cuda::memory_pool_attributes::used_mem_current);
    std::println("layers: {}", model.layers.size());
    std::println("gpu memory: {:.1f} MiB", static_cast<double>(used_bytes) / (1024.0 * 1024.0));

    stream.sync();
} catch (const std::exception& error) {
    std::println(stderr, "error: {}", error.what());
    return 1;
}
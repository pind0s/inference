#include "args.hpp"
#include "loader/loader.hpp"
#include "models/qwen3/config.hpp"
#include "models/qwen3/model.hpp"
#include "runner/runner.hpp"
#include "tokenizer/tokenizer.hpp"
#include "util/timer.hpp"
#include <cstdio>
#include <cuda/devices>
#include <cuda/memory_pool>
#include <exception>
#include <print>
#include <string>
#include <utility>

int main(const int argc, const char* const argv[]) try {
    using namespace inference;

    const auto args = Args::parse(argc, argv);

    const auto device = cuda::devices[0];
    const cuda::stream stream(device);

    const auto tokenizer = loader::load_tokenizer(args.model_path);
    const auto pretrained = loader::load_pretrained(args.model_path, stream);
    const auto config = models::qwen3::Config::from_json(pretrained.config);
    const auto max_context = args.context_size.value_or(config.max_position_embeddings);
    auto model = models::qwen3::Model::load(stream, config, pretrained.weights, max_context);

    const auto used_bytes = cuda::device_default_memory_pool(device).attribute(cuda::memory_pool_attributes::used_mem_current);
    std::println("gpu memory: {:.1f} MiB", static_cast<double>(used_bytes) / (1024.0 * 1024.0));

    const std::string prompt = "Count from 1 to 100,000 writing one number per line";
    Runner runner(stream, std::move(model));
    auto token = runner.prefill(tokenizer.tokenize(models::qwen3::Model::apply_chat_template(prompt)));

    tokenizer::TokenList response;
    response.reserve(max_context);
    const util::Timer timer;
    while (token != config.eos_token_id && runner.length() < runner.capacity()) {
        response.push_back(token);
        token = runner.decode();
    }
    const auto seconds = timer.seconds();

    std::println("prompt: {}", prompt);
    std::println("response: {}", tokenizer.decode(response));
    std::println("generated {} tokens at {:.2f} tokens/s", response.size(), static_cast<double>(response.size()) / seconds);
} catch (const std::exception& error) {
    std::println(stderr, "error: {}", error.what());
    return 1;
}

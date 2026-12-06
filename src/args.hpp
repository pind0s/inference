#pragma once
#include <argparse/argparse.hpp>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace inference {
    struct Args {
        std::filesystem::path model_path;
        std::string prompt;
        std::optional<std::size_t> context_size;

        [[nodiscard]] static Args parse(const int argc, const char* const argv[]) {
            argparse::ArgumentParser parser("inference", "1.0", argparse::default_arguments::help);
            parser.add_description("LLM inference engine");
            parser.add_epilog("Example: inference --model ./model --prompt \"Hello\" --context-size 1024");

            parser.add_argument("--model").help("directory containing the model").required();
            parser.add_argument("--prompt").help("prompt to generate a response for").required();
            parser.add_argument("--context-size").help("maximum context size").scan<'u', std::size_t>();

            parser.parse_args(argc, argv);

            auto model_path = std::filesystem::path(parser.get<std::string>("--model"));
            if (!std::filesystem::exists(model_path)) {
                throw std::invalid_argument("model path does not exist: " + model_path.string());
            }

            return Args{
                .model_path = std::move(model_path),
                .prompt = parser.get<std::string>("--prompt"),
                .context_size = parser.present<std::size_t>("--context-size"),
            };
        }
    };
} // namespace inference

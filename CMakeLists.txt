cmake_minimum_required(VERSION 3.28)
set(CMAKE_CUDA_ARCHITECTURES native)
project(inference LANGUAGES CXX CUDA)

set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH OFF)
set(CMAKE_FIND_USE_CMAKE_SYSTEM_PATH OFF)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(CCCL CONFIG REQUIRED HINTS "${CUDAToolkit_LIBRARY_ROOT}/lib/cmake")
find_package(nlohmann_json CONFIG REQUIRED)
find_package(Boost CONFIG REQUIRED COMPONENTS regex)
find_package(ICU REQUIRED COMPONENTS uc i18n)
find_package(argparse CONFIG REQUIRED)

add_library(inference_lib STATIC
        src/kernels/add.cu
        src/kernels/argmax/argmax.cu
        src/kernels/embedding.cu
        src/kernels/flash_attention/flash_attention.cu
        src/kernels/matmul.cu
        src/kernels/qk_norm_rope.cu
        src/kernels/rmsnorm.cu
        src/kernels/rope/rope.cu
        src/kernels/silu.cu
        src/models/qwen3/config.cpp
        src/models/qwen3/model.cpp
        src/runner/runner.cpp
        src/tokenizer/tokenizer.cpp
)

target_include_directories(inference_lib PUBLIC src)

target_link_libraries(inference_lib
        PUBLIC
        CUDA::cudart
        CUDA::cublas
        CCCL::CCCL
        nlohmann_json::nlohmann_json
        Boost::regex
        ICU::uc
        ICU::i18n
)

target_compile_options(inference_lib PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

add_executable(inference src/main.cpp)
target_link_libraries(inference PRIVATE inference_lib argparse::argparse)

include(CTest)
if (BUILD_TESTING)
    add_subdirectory(testing/tests)
endif ()

option(INFERENCE_BUILD_BENCHMARKS "Build the NVBench benchmarks" ON)
if (INFERENCE_BUILD_BENCHMARKS)
    add_subdirectory(testing/benchmarks)
endif ()

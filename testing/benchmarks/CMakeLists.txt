include(FetchContent)

set(NVBench_ENABLE_EXAMPLES OFF)
set(NVBench_ENABLE_TESTING OFF)
set(NVBench_ENABLE_EXECUTABLES OFF)
set(NVBench_ENABLE_CUPTI OFF)
set(BUILD_SHARED_LIBS OFF)
FetchContent_Declare(nvbench
        GIT_REPOSITORY https://github.com/NVIDIA/nvbench.git
        GIT_TAG a9e05b1c8aafbe911efc91bb6761fb9207f98bfb
)
FetchContent_MakeAvailable(nvbench)

add_executable(inference_benchmarks add.cu argmax.cu flash_attention.cu matmul.cu qk_norm_rope.cu rmsnorm.cu rope.cu silu.cu)
target_include_directories(inference_benchmarks PRIVATE ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(inference_benchmarks PRIVATE inference_lib nvbench::main)

#include "core/tensor_view.hpp"
#include "kernels/ops.hpp"
#include "types/bf16.hpp"
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/std/cmath>
#include <cuda/stream>
#include <stdexcept>

namespace inference::kernels {
    namespace {
        struct SiluMultiplyBf16 {
            template <typename Configuration>
            __device__ void operator()(const Configuration& config, const TensorView<const bf16> gate, const TensorView<const bf16> up,
                                       const TensorView<bf16> output) {
                const auto size = output.size();
                const auto thread_index = cuda::gpu_thread.rank(cuda::grid, config);
                const auto thread_count = cuda::gpu_thread.count(cuda::grid, config);

                for (std::size_t index = thread_index; index < size; index += thread_count) {
                    const float gate_value = gate[index];
                    const float up_value = up[index];
                    output[index] = gate_value / (1.0f + cuda::std::exp(-gate_value)) * up_value;
                }
            }
        };
    } // namespace

    void silu(const cuda::stream_ref stream, const TensorView<const bf16> gate, const TensorView<const bf16> up, const TensorView<bf16> output) {
        if (gate.shape() != output.shape() || up.shape() != output.shape()) {
            throw std::invalid_argument("kernels::silu: shapes differ");
        }

        constexpr auto block_size = 256;
        const auto config = cuda::make_config(cuda::grid_dims(cuda::ceil_div(output.size(), block_size)), cuda::block_dims<block_size>());
        cuda::launch(stream, config, SiluMultiplyBf16{}, gate, up, output);
    }
} // namespace inference::kernels

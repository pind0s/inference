#pragma once
#include <cuda_bf16.h>

namespace inference {
    using bf16 = __nv_bfloat16;
    using bf16x2 = __nv_bfloat162;
} // namespace inference

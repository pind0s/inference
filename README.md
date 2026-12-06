[Work in progress]
LLM inference engine for Qwen3 models written in modern C++ with CUDA backend. Requires C++23 and CUDA Toolkit 13.4
Implemented
    Custom tensor class
    Fused kernels for Q/K RMSNorm RoPE and RMSNorm Add
    Flash decode attention kernel
    CUDA graphs

Limitations

    Currently only supports Qwen 3 models with BF16 weights. (tested only on Qwen3-0.6B BF16)
    No quantization
    No batching or optimized prefill

Performance

Getting ~320 tokens/s with context size of 1024 on my RTX 3080, which just about matches/beats vLLM.

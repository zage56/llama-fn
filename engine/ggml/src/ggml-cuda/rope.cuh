#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * set_rows);

// i258: Bidirectional FWHT <-> ROPE(_BACK) fusion (ROPE_NORM in-register via shfl_xor, preserves Q8_1 / WHT32 cache)
void ggml_cuda_op_fwht_rope(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        const ggml_tensor * rope_node,
        ggml_tensor * dst,
        bool rope_first);

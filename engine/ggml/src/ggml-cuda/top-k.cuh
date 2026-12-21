#include "common.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_top_k_mask_concat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * score,
        const ggml_tensor * raw_mask,
        const ggml_tensor * csa_mask,
        ggml_tensor * dst,
        int k);

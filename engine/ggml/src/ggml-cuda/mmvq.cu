#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10 || __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2) || defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_MXFP4:   return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q2_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q3_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q6_K:    return MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_Q8_0:    return MMVQ_MAX_BATCH_SIZE;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID
    // (opt-in LLAMA_CUDA_MMQ_FEW_ADA=1 lowers Ada threshold to 1 for mmq-few-supported types so n_tok=2..8 uses mmq-few).
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            static const bool mmq_few_ada = [] {
                const char * v = getenv("LLAMA_CUDA_MMQ_FEW_ADA");
                return v && atoi(v) != 0;
            }();
            if (mmq_few_ada && (type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
                                type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 ||
                                type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ3_S)) {
                return 1;
            }
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            static const int rdna4_mmid_cap = []() {
                const char * e = getenv("GGML_CUDA_RDNA4_MMID_MAX");
                if (e && e[0] != '\0') {
                    int v = atoi(e);
                    if (v >= 1 && v <= MMVQ_MAX_BATCH_SIZE) return v;
                }
                return MMVQ_MAX_BATCH_SIZE; // i387 (D19): opt-in via GGML_CUDA_RDNA4_MMID_MAX=4 (A/B: regressed -8.6% on warm decode)
            }();
            const int base = get_mmvq_mmid_max_batch_rdna4(type);
            return base < rdna4_mmid_cap ? base : rdna4_mmid_cap;
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        // i387 (D19): On RDNA4 (gfx1201, Wave32), MMQ/WMMA beats MMVQ for B=5..8 on dense
        // QKV/O, shexp, and DSpark verify batches. Env-togglable via GGML_CUDA_RDNA4_MMVQ_MAX (default 4).
        static const int rdna4_mmvq_max = []() {
            const char * e = getenv("GGML_CUDA_RDNA4_MMVQ_MAX");
            if (e && e[0] != '\0') {
                int v = atoi(e);
                if (v >= 1 && v <= MMVQ_MAX_BATCH_SIZE) return v;
            }
            return MMVQ_MAX_BATCH_SIZE; // i387 (D19): opt-in via GGML_CUDA_RDNA4_MMVQ_MAX=4 (A/B: regressed -8.6% on warm decode)
        }();
        switch (type) {
            case GGML_TYPE_MXFP4:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_IQ4_XS:
                return ne11 <= rdna4_mmvq_max;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, int small_k = 0, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        if (ncols_dst == 1 && (small_k == 4 || small_k == 5)) {
            return 4;
        }
        if (ncols_dst == 1 && small_k == 2) {
            return 1;
        }
        if (ncols_dst == 1 && small_k == 3) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        if (ncols_dst == 1 && (small_k == 4 || small_k == 5)) {
            return 4;
        }
        if (ncols_dst == 1 && small_k == 2) {
            return 1;
        }
        if (ncols_dst == 1 && small_k == 3) {
            return 2;
        }
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_MXFP4:
                    return 4;
                default:
                    return 1;
            }
        }
        return ncols_dst <= 4 ? 4 : (ncols_dst <= 8 ? 2 : 1);
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return ncols_dst <= 4 ? 4 : (ncols_dst <= 8 ? 2 : 1);
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && small_k == 0 && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, int small_k = 0, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k == 4 || small_k == 5) {
                    return 2 * nwarps;
                }
                if (small_k == 2 || small_k == 3) {
                    return 2;
                }
                if (small_k == 1) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        if (ncols_dst == 1) {
            if (small_k == 4 || small_k == 5) {
                return 2 * nwarps;
            }
            if (small_k == 2 || small_k == 3) {
                return 2;
            }
            if (small_k == 1) {
                return nwarps;
            }
            if (type == GGML_TYPE_Q8_0) {
                return 2;
            }
            return 1;
        }
        if (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) {
            return 1; // multitok reloads y per row; rpb=1 keeps VGPRs <=96 (16 w/SIMD), halves LDS, doubles CTAs on small-M
        }
        return ncols_dst <= 8 ? 2 : 1;
    }
    return 1;
}

static __device__ __forceinline__ float vec_dot_q6_K_q8_1_preloaded_m6(
        const void * __restrict__ vbq, const int & kbx, const int & iqs,
        const int (&u)[VDR_Q6_K_Q8_1_MMVQ * QR6_K], const float (&d8)[QR6_K], const int (&m6)[QR6_K]) {
    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    int vl[VDR_Q6_K_Q8_1_MMVQ];
    int vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        vl[j] = get_int_b2(bq6_K->ql, iqs + j);
        vh[j] = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4) + j) >> vh_shift;
    }
    const int8_t * scales = bq6_K->scales + scale_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        int sumi = m6[i];
#pragma unroll
        for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
            const int vil = (vl[j] >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh[j] >> (4 * i)) << 4) & 0x30303030;
            sumi = ggml_cuda_dp4a(vil | vih, u[VDR_Q6_K_Q8_1_MMVQ * i + j], sumi);
        }
        sumf += d8[i] * (sumi * scales[4 * i]);
    }
    return __half2float(bq6_K->d) * sumf;
}

static __device__ __forceinline__ float vec_dot_q8_0_q8_1_preloaded(
        const void * __restrict__ vbq, const int & kbx, const int & iqs,
        const int (&u)[VDR_Q8_0_Q8_1_MMVQ], const half d8) {
    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;
    const int2 v2 = get_int2_b2_nt(bq8_0->qs, iqs);
    const int v[VDR_Q8_0_Q8_1_MMVQ] = { v2.x, v2.y };
    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, bq8_0->d, d8);
}

template <ggml_type type, int ncols_dst, bool has_fusion, int small_k = 0, bool halve_iters = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    int           row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const float *   row_bias_table  = fusion.row_bias_table;
    const int32_t * row_bias_idxs   = fusion.row_bias_idxs;
    uint32_t        row_bias_stride = fusion.row_bias_stride;

    if constexpr (!has_fusion && ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        if (fusion.multi_n > 1) {
            int m = 0;
#pragma unroll
            for (int k = 1; k < ggml_cuda_mm_fusion_args_device::GGML_CUDA_MM_MULTI_MAX; ++k) {
                if (k < fusion.multi_n && blockIdx.x >= fusion.multi_block_off[k]) {
                    m = k;
                }
            }
            vx              = fusion.multi_vx[m];
            dst             = fusion.multi_dst[m];
            stride_col_dst  = fusion.multi_nrows[m];
            row0            = rows_per_cuda_block * (blockIdx.x - fusion.multi_block_off[m]);
            row_bias_table  = fusion.multi_row_bias_table[m];
            row_bias_idxs   = fusion.multi_row_bias_idxs[m];
            row_bias_stride = fusion.multi_row_bias_stride[m];
        }
    }

    const bool shared_expert = fusion.shared_up != nullptr && blockIdx.y == 0;
    const uint32_t channel_dst = fusion.shared_up != nullptr ? (shared_expert ? 0 : blockIdx.y - 1) : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
        if (fusion.shared_vy) {
            vy = fusion.shared_vy;
        }
    }

    const uint32_t max_row = (!shared_expert && ids) ? stride_channel_dst : stride_col_dst;

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    if (!shared_expert && ncols_dst == 1 && ids) {
        const int32_t id_signed = ids[channel_dst];
        if (id_signed < 0) {
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < max_row)) {
                dst[blockIdx.z * stride_sample_dst + channel_dst * stride_channel_dst + row0 + threadIdx.x] = 0.0f;
            }
            return;
        }
        channel_x = (uint32_t) id_signed;
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
    }
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < max_row)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    if constexpr (has_fusion && ncols_dst == 1) {
        if (fusion.moe_weights != nullptr) {
            for (uint32_t e = 0; e < fusion.moe_n_experts; ++e) {
                const int32_t id_signed = ids[e];
                if (id_signed < 0) {
                    continue; // pruned slot from Dynamic Top-K: warp-uniform skip, 0 loads, no NaN
                }
                const float w = (fusion.moe_expert_scale ? fusion.moe_expert_scale[e] : 1.0f) * fusion.moe_weights[e];
                const uint32_t cx = (uint32_t) id_signed;
                const uint32_t cy = fastmodulo(e, nchannels_y);
                const block_q8_1 * y = ((const block_q8_1 *) vy) + cy * stride_channel_y;
                const int kbx_offset = cx * stride_channel_x + row0 * stride_row_x;
                float tmp_e[rows_per_cuda_block] = { 0.0f };
                for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                    const int kby = kbx * (qk / QK8_1);
                    const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_e[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
                    }
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[0][i] += tmp_e[i] * w;
                }
            }
            goto mmvq_epilogue;
        }
    }

    {
    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    if constexpr ((type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_MXFP4) && small_k != 4 && small_k != 5) {
        if (shared_expert && fusion.shared_q8_0) {
            constexpr int qi8 = QI8_0;
            constexpr int vdr8 = VDR_Q8_0_Q8_1_MMVQ;
            constexpr int blocks_per_iter8 = vdr8 * nwarps * warp_size / qi8;
            const int blocks_per_row8 = ncols_x / QK8_0;
            const int kbx_off8 = row0 * blocks_per_row8;
            for (int kbx = tid / (qi8 / vdr8); kbx < blocks_per_row8; kbx += blocks_per_iter8) {
                const int kqs = vdr8 * (tid % (qi8 / vdr8));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp[j][i] += vec_dot_q8_0_q8_1(vx, &y[j*stride_col_y + kbx], kbx_off8 + i*blocks_per_row8 + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q8_0_q8_1(vgate, &y[j*stride_col_y + kbx], kbx_off8 + i*blocks_per_row8 + kbx, kqs);
                            }
                        }
                    }
                }
            }
            goto mmvq_epilogue;
        }
    }

    if constexpr ((type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) && small_k != 4 && small_k != 5) {
        if (shared_expert && fusion.shared_q5_k) {
            constexpr int qi5 = QI5_K;
            constexpr int vdr5 = VDR_Q5_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter5 = vdr5 * nwarps * warp_size / qi5;
            for (int kbx = tid / (qi5 / vdr5); kbx < blocks_per_row_x; kbx += blocks_per_iter5) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr5 * (tid % (qi5 / vdr5));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp[j][i] += vec_dot_q5_K_q8_1(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q5_K_q8_1(vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
            goto mmvq_epilogue;
        }
        if (shared_expert && fusion.shared_q6_k) {
            constexpr int qi6 = QI6_K;
            constexpr int vdr6 = VDR_Q6_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter6 = vdr6 * nwarps * warp_size / qi6;
            for (int kbx = tid / (qi6 / vdr6); kbx < blocks_per_row_x; kbx += blocks_per_iter6) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr6 * (tid % (qi6 / vdr6));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp[j][i] += vec_dot_q6_K_q8_1(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q6_K_q8_1(vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
            goto mmvq_epilogue;
        }
    }

    if constexpr ((type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) && small_k != 4 && small_k != 5) {
        if (shared_expert && (fusion.shared_q2_k || fusion.shared_q3_k)) {
            const int blocks_per_row_k = ncols_x / QK_K;
            const int kbx_off_k = row0 * blocks_per_row_k;
            if (fusion.shared_q2_k) {
                constexpr int qi2 = QI2_K;
                constexpr int vdr2 = VDR_Q2_K_Q8_1_MMVQ;
                constexpr int blocks_per_iter2 = vdr2 * nwarps * warp_size / qi2;
                for (int kbx = tid / (qi2 / vdr2); kbx < blocks_per_row_k; kbx += blocks_per_iter2) {
                    const int kby = kbx * (QK_K / QK8_1);
                    const int kqs = vdr2 * (tid % (qi2 / vdr2));
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                        for (int i = 0; i < rows_per_cuda_block; ++i) {
                            tmp[j][i] += vec_dot_q2_K_q8_1(vx, &y[j*stride_col_y + kby], kbx_off_k + i*blocks_per_row_k + kbx, kqs);
                            if constexpr (has_fusion) {
                                if (use_gate) {
                                    tmp_gate[j][i] += vec_dot_q2_K_q8_1(vgate, &y[j*stride_col_y + kby], kbx_off_k + i*blocks_per_row_k + kbx, kqs);
                                }
                            }
                        }
                    }
                }
                goto mmvq_epilogue;
            } else {
                constexpr int qi3 = QI3_K;
                constexpr int vdr3 = VDR_Q3_K_Q8_1_MMVQ;
                constexpr int blocks_per_iter3 = vdr3 * nwarps * warp_size / qi3;
                for (int kbx = tid / (qi3 / vdr3); kbx < blocks_per_row_k; kbx += blocks_per_iter3) {
                    const int kby = kbx * (QK_K / QK8_1);
                    const int kqs = vdr3 * (tid % (qi3 / vdr3));
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                        for (int i = 0; i < rows_per_cuda_block; ++i) {
                            tmp[j][i] += vec_dot_q3_K_q8_1(vx, &y[j*stride_col_y + kby], kbx_off_k + i*blocks_per_row_k + kbx, kqs);
                            if constexpr (has_fusion) {
                                if (use_gate) {
                                    tmp_gate[j][i] += vec_dot_q3_K_q8_1(vgate, &y[j*stride_col_y + kby], kbx_off_k + i*blocks_per_row_k + kbx, kqs);
                                }
                            }
                        }
                    }
                }
                goto mmvq_epilogue;
            }
        }
    }

    if constexpr ((type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) && small_k != 4 && small_k != 5) {
        if (shared_expert && fusion.shared_q4_k) {
            constexpr int qi4 = QI4_K;
            constexpr int vdr4 = VDR_Q4_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter4 = vdr4 * nwarps * warp_size / qi4;
            for (int kbx = tid / (qi4 / vdr4); kbx < blocks_per_row_x; kbx += blocks_per_iter4) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr4 * (tid % (qi4 / vdr4));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp[j][i] += vec_dot_q4_K_q8_1(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q4_K_q8_1(vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
            goto mmvq_epilogue;
        }
    }

    // 4-warp half-warp parallelization for tiny K (e.g. K=512 down_exps/down_shexp for Q2_K..Q6_K):
    // 4 independent warps x 2 rows/warp = 8 rows/CTA, zero shared memory / syncthreads, 100% SM89 occupancy.
    if constexpr (small_k == 4 && !has_fusion && (qi/vdr) <= (warp_size/2)) {
        constexpr int half_w = warp_size / 2;
        const int row_w  = 2 * threadIdx.y + (threadIdx.x / half_w);
        const int lane_h = threadIdx.x % half_w;
        const int kbx    = lane_h / (qi/vdr);
        const int kqs    = vdr * (lane_h % (qi/vdr));
        const int kby    = kbx * (qk/QK8_1);
        const bool active = (kbx < blocks_per_row_x) && (uint32_t(row0 + row_w) < max_row);
        dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + row_w;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float val = active ? vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], kbx_offset + row_w*stride_row_x + kbx, kqs) : 0.0f;
            val = warp_reduce_sum<half_w>(val);
            if (lane_h == 0 && uint32_t(row0 + row_w) < max_row) {
                float out_v = val * fusion.out_scale;
                if (row_bias_table) {
                    out_v += row_bias_table[(size_t) row_bias_idxs[j] * row_bias_stride + (uint32_t)(row0 + row_w)];
                }
                dst[j*stride_col_dst] = out_v;
            }
        }
        return;
    }

    // 4-warp single-iteration full-warp tiny-K (e.g. K=512 down_exps/down_shexp for Q3_K/Q4_K where blocks_per_row_x == 2):
    // 4 independent warps x 2 rows/warp = 8 rows/CTA, preloaded Q8_1 across 2 rows, zero shared memory / syncthreads, 100% SM89 occupancy.
    // i259: also supports fusion.x_bias (e.g. biased dense Q3_K projections on RDNA4) without falling back to small_k=0.
    if constexpr (small_k == 5 && ncols_dst == 1 && (qi/vdr) <= warp_size) {
        const int row_w0 = 2 * threadIdx.y;
        const int row_w1 = row_w0 + 1;
        const int kbx    = threadIdx.x / (qi/vdr);
        const int kqs    = vdr * (threadIdx.x % (qi/vdr));
        const int kby    = kbx * (qk/QK8_1);
        const bool k_ok    = kbx < blocks_per_row_x;
        const bool active0 = k_ok && uint32_t(row0 + row_w0) < max_row;
        const bool active1 = k_ok && uint32_t(row0 + row_w1) < max_row;
        float val0 = 0.0f;
        float val1 = 0.0f;
        if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_MXFP4) {
            if (shared_expert && fusion.shared_q8_0) {
                constexpr int lpb8 = QI8_0 / VDR_Q8_0_Q8_1_MMVQ;
                constexpr int bpi8 = warp_size / lpb8;
                const int blocks_per_row8 = ncols_x / QK8_0;
                const int kbx_off8 = (row0 + row_w0) * blocks_per_row8;
                for (int kbx8 = threadIdx.x / lpb8; kbx8 < blocks_per_row8; kbx8 += bpi8) {
                    const int kqs8 = VDR_Q8_0_Q8_1_MMVQ * (threadIdx.x % lpb8);
                    if (uint32_t(row0 + row_w0) < max_row) { val0 += vec_dot_q8_0_q8_1(vx, &y[kbx8], kbx_off8 + kbx8, kqs8); }
                    if (uint32_t(row0 + row_w1) < max_row) { val1 += vec_dot_q8_0_q8_1(vx, &y[kbx8], kbx_off8 + blocks_per_row8 + kbx8, kqs8); }
                }
                goto small_k5_reduce;
            }
        }
        if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) {
            if (shared_expert && fusion.shared_q5_k) {
                constexpr int lpb5 = QI5_K / VDR_Q5_K_Q8_1_MMVQ;
                constexpr int bpi5 = warp_size / lpb5;
                const int kqs5 = VDR_Q5_K_Q8_1_MMVQ * (threadIdx.x % lpb5);
                for (int kbx5 = threadIdx.x / lpb5; kbx5 < blocks_per_row_x; kbx5 += bpi5) {
                    const int kby5 = kbx5 * (QK_K / QK8_1);
                    if (uint32_t(row0 + row_w0) < max_row) { val0 += vec_dot_q5_K_q8_1(vx, &y[kby5], kbx_offset + row_w0*stride_row_x + kbx5, kqs5); }
                    if (uint32_t(row0 + row_w1) < max_row) { val1 += vec_dot_q5_K_q8_1(vx, &y[kby5], kbx_offset + row_w1*stride_row_x + kbx5, kqs5); }
                }
                goto small_k5_reduce;
            }
            if (shared_expert && fusion.shared_q6_k) {
                constexpr int lpb6 = QI6_K / VDR_Q6_K_Q8_1_MMVQ;
                constexpr int bpi6 = warp_size / lpb6;
                const int kqs6 = VDR_Q6_K_Q8_1_MMVQ * (threadIdx.x % lpb6);
                for (int kbx6 = threadIdx.x / lpb6; kbx6 < blocks_per_row_x; kbx6 += bpi6) {
                    const int kby6 = kbx6 * (QK_K / QK8_1);
                    const block_q8_1 * bq8_1 = &y[kby6];
                    const int bq8_offset = 2 * QR6_K * (kqs6 / (QI6_K / 2)) + (kqs6 % (QI6_K / 2)) / (QI6_K / 4);
                    const int iqs8 = kqs6 % QI8_1;
                    int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
                    float d8[QR6_K];
                    int m6[QR6_K];
#pragma unroll
                    for (int ii = 0; ii < QR6_K; ++ii) {
                        int mi = 0;
#pragma unroll
                        for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                            const int uv = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                            u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = uv;
                            mi = ggml_cuda_dp4a(0xE0E0E0E0, uv, mi);
                        }
                        d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                        m6[ii] = mi;
                    }
                    if (uint32_t(row0 + row_w0) < max_row) { val0 += vec_dot_q6_K_q8_1_preloaded_m6(vx, kbx_offset + row_w0*stride_row_x + kbx6, kqs6, u, d8, m6); }
                    if (uint32_t(row0 + row_w1) < max_row) { val1 += vec_dot_q6_K_q8_1_preloaded_m6(vx, kbx_offset + row_w1*stride_row_x + kbx6, kqs6, u, d8, m6); }
                }
                goto small_k5_reduce;
            }
        }
        if constexpr (type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) {
            if (shared_expert && fusion.shared_q2_k) {
                constexpr int lpb2 = QI2_K / VDR_Q2_K_Q8_1_MMVQ;
                constexpr int bpi2 = warp_size / lpb2;
                const int kqs2 = VDR_Q2_K_Q8_1_MMVQ * (threadIdx.x % lpb2);
                const int blocks_per_row_k = ncols_x / QK_K;
                const int kbx_off_k = row0 * blocks_per_row_k;
                for (int kbx2 = threadIdx.x / lpb2; kbx2 < blocks_per_row_k; kbx2 += bpi2) {
                    const int kby2 = kbx2 * (QK_K / QK8_1);
                    const block_q8_1 * bq8_1 = &y[kby2];
                    if (uint32_t(row0 + row_w0) < max_row) { val0 += vec_dot_q2_K_q8_1(vx, bq8_1, kbx_off_k + row_w0*blocks_per_row_k + kbx2, kqs2); }
                    if (uint32_t(row0 + row_w1) < max_row) { val1 += vec_dot_q2_K_q8_1(vx, bq8_1, kbx_off_k + row_w1*blocks_per_row_k + kbx2, kqs2); }
                }
                goto small_k5_reduce;
            }
            if (shared_expert && fusion.shared_q3_k) {
                constexpr int lpb3 = QI3_K / VDR_Q3_K_Q8_1_MMVQ;
                constexpr int bpi3 = warp_size / lpb3;
                const int kqs3 = VDR_Q3_K_Q8_1_MMVQ * (threadIdx.x % lpb3);
                const int blocks_per_row_k = ncols_x / QK_K;
                const int kbx_off_k = row0 * blocks_per_row_k;
                for (int kbx3 = threadIdx.x / lpb3; kbx3 < blocks_per_row_k; kbx3 += bpi3) {
                    const int kby3 = kbx3 * (QK_K / QK8_1);
                    const block_q8_1 * bq8_1 = &y[kby3];
                    if (uint32_t(row0 + row_w0) < max_row) { val0 += vec_dot_q3_K_q8_1(vx, bq8_1, kbx_off_k + row_w0*blocks_per_row_k + kbx3, kqs3); }
                    if (uint32_t(row0 + row_w1) < max_row) { val1 += vec_dot_q3_K_q8_1(vx, bq8_1, kbx_off_k + row_w1*blocks_per_row_k + kbx3, kqs3); }
                }
                goto small_k5_reduce;
            }
        }
        if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) {
            if (shared_expert && fusion.shared_q4_k) {
                constexpr int lpb4 = QI4_K / VDR_Q4_K_Q8_1_MMVQ;
                constexpr int bpi4 = warp_size / lpb4;
                const int kqs4 = VDR_Q4_K_Q8_1_MMVQ * (threadIdx.x % lpb4);
                for (int kbx4 = threadIdx.x / lpb4; kbx4 < blocks_per_row_x; kbx4 += bpi4) {
                    const int kby4 = kbx4 * (QK_K / QK8_1);
                    const block_q8_1 * bq8_1 = &y[kby4];
                    const int bq8_offset = QR4_K * ((kqs4/2) / (QI8_1/2));
                    const int q8_off = (kqs4/2) % 4;
                    int u[2*QR4_K];
                    float d8[QR4_K];
                    float m8[QR4_K];
#pragma unroll
                    for (int ii = 0; ii < QR4_K; ++ii) {
                        const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                        d8[ii] = __low2float(bq8i->ds);
                        const int * q8 = (const int *)bq8i->qs + q8_off;
                        const int u0 = q8[0];
                        const int u1 = q8[4];
                        u[2*ii+0] = u0;
                        u[2*ii+1] = u1;
                        const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                        m8[ii] = d8[ii] * (float) dot2;
                    }
                    if (uint32_t(row0 + row_w0) < max_row) { val0 += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx4, kqs4, u, d8, m8); }
                    if (uint32_t(row0 + row_w1) < max_row) { val1 += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx4, kqs4, u, d8, m8); }
                }
                goto small_k5_reduce;
            }
        }
        if constexpr (type == GGML_TYPE_Q3_K) {
            if (!shared_expert && blocks_per_row_x <= (warp_size / 2) / (QI3_K / VDR_Q3_K_Q8_1_MMVQ)) {
                constexpr int half_w = warp_size / 2;
                const int row_w  = row_w0 + (threadIdx.x / half_w);
                const int lane_h = threadIdx.x % half_w;
                const int kbxh   = lane_h / (QI3_K / VDR_Q3_K_Q8_1_MMVQ);
                const int kqsh   = VDR_Q3_K_Q8_1_MMVQ * (lane_h % (QI3_K / VDR_Q3_K_Q8_1_MMVQ));
                const int kbyh   = kbxh * (QK_K / QK8_1);
                float val = (kbxh < blocks_per_row_x && uint32_t(row0 + row_w) < max_row)
                    ? vec_dot_q3_K_q8_1(vx, &y[kbyh], kbx_offset + row_w*stride_row_x + kbxh, kqsh) : 0.0f;
                val = warp_reduce_sum<half_w>(val);
                if (lane_h == 0 && uint32_t(row0 + row_w) < max_row) {
                    if constexpr (has_fusion) {
                        if (fusion.x_bias) {
                            const uint32_t ch_b = ids ? channel_x : channel_dst;
                            val += ((const float *) fusion.x_bias)[sample_dst * stride_sample_dst + ch_b * stride_channel_dst + row0 + row_w];
                        }
                    }
                    float out_v = val * fusion.out_scale;
                    if (row_bias_table) {
                        out_v += row_bias_table[(size_t) row_bias_idxs[0] * row_bias_stride + (uint32_t)(row0 + row_w)];
                    }
                    dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + row_w] = out_v;
                }
                return;
            }
        }
        {
            constexpr int bpi_1w = warp_size / (qi / vdr);
            const bool act0 = uint32_t(row0 + row_w0) < max_row;
            const bool act1 = uint32_t(row0 + row_w1) < max_row;
            for (int kbx_i = kbx; kbx_i < blocks_per_row_x; kbx_i += bpi_1w) {
                const int kby_i = kbx_i * (qk / QK8_1);
                if constexpr (type == GGML_TYPE_Q3_K) {
                    const block_q8_1 * bq8_1 = &y[kby_i];
                    const int bq8_offset = QR3_K * (kqs / (QI3_K/2));
                    const int iqs8 = kqs % QI8_1;
                    int u[VDR_Q3_K_Q8_1_MMVQ*QR3_K];
                    float d8[QR3_K];
                    int m3[QR3_K];
#pragma unroll
                    for (int ii = 0; ii < QR3_K; ++ii) {
                        int sum_m3 = 0;
#pragma unroll
                        for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                            const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                            u[VDR_Q3_K_Q8_1_MMVQ*ii + jj] = uval;
                            sum_m3 = ggml_cuda_dp4a(0xFCFCFCFC, uval, sum_m3);
                        }
                        d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                        m3[ii] = sum_m3;
                    }
                    if (act0) { val0 += vec_dot_q3_K_q8_1_preloaded_m3(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8, m3); }
                    if (act1) { val1 += vec_dot_q3_K_q8_1_preloaded_m3(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8, m3); }
                } else if constexpr (type == GGML_TYPE_Q2_K) {
                    const block_q8_1 * bq8_1 = &y[kby_i];
                    const int bq8_offset = QR2_K * (kqs / QI8_1);
                    const int iqs8 = kqs % QI8_1;
                    int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
                    float d8[QR2_K], m8[QR2_K];
#pragma unroll
                    for (int ii = 0; ii < QR2_K; ++ii) {
                        int sumi_m = 0;
#pragma unroll
                        for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                            const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                            u[VDR_Q2_K_Q8_1_MMVQ * ii + jj] = uval;
                            sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                        }
                        d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                        m8[ii] = d8[ii] * (float) sumi_m;
                    }
                    if (act0) { val0 += vec_dot_q2_K_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8, m8); }
                    if (act1) { val1 += vec_dot_q2_K_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8, m8); }
                } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                    const block_q8_1 * bq8_1 = &y[kby_i];
                    constexpr int qr = (type == GGML_TYPE_Q4_K) ? QR4_K : QR5_K;
                    const int bq8_offset = qr * ((kqs/2) / (QI8_1/2));
                    const int q8_off = (kqs/2) % 4;
                    int u[2*qr];
                    float d8[qr];
                    float m8[qr];
#pragma unroll
                    for (int ii = 0; ii < qr; ++ii) {
                        const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                        d8[ii] = __low2float(bq8i->ds);
                        const int * q8 = (const int *)bq8i->qs + q8_off;
                        const int u0 = q8[0];
                        const int u1 = q8[4];
                        u[2*ii+0] = u0;
                        u[2*ii+1] = u1;
                        const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                        m8[ii] = d8[ii] * (float) dot2;
                    }
                    if constexpr (type == GGML_TYPE_Q4_K) {
                        if (act0) { val0 += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8, m8); }
                        if (act1) { val1 += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8, m8); }
                    } else {
                        if (act0) { val0 += vec_dot_q5_K_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8, m8); }
                        if (act1) { val1 += vec_dot_q5_K_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8, m8); }
                    }
                } else if constexpr (type == GGML_TYPE_Q6_K) {
                    const block_q8_1 * bq8_1 = &y[kby_i];
                    const int bq8_offset = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
                    const int iqs8 = kqs % QI8_1;
                    int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
                    float d8[QR6_K];
#pragma unroll
                    for (int ii = 0; ii < QR6_K; ++ii) {
#pragma unroll
                        for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                            u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                        }
                        d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                    }
                    if (act0) { val0 += vec_dot_q6_K_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8); }
                    if (act1) { val1 += vec_dot_q6_K_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8); }
                } else if constexpr (type == GGML_TYPE_MXFP4) {
                    const block_q8_1 * bq8_1 = &y[kby_i];
                    const int * q8 = (const int *) bq8_1->qs + kqs;
                    const int u0 = q8[0], u1 = q8[4], u2 = q8[1], u3 = q8[5];
                    const float d8 = 0.5f * __low2float(bq8_1->ds);
                    if (act0) { val0 += vec_dot_mxfp4_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u0, u1, u2, u3, d8); }
                    if (act1) { val1 += vec_dot_mxfp4_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u0, u1, u2, u3, d8); }
                } else if constexpr (type == GGML_TYPE_Q8_0) {
                    const block_q8_1 * bq8_1 = &y[kby_i];
                    int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                    for (int ii = 0; ii < VDR_Q8_0_Q8_1_MMVQ; ++ii) {
                        u[ii] = get_int_b4(bq8_1->qs, kqs + ii);
                    }
                    const half d8 = __low2half(bq8_1->ds);
                    if (act0) { val0 += vec_dot_q8_0_q8_1_preloaded(vx, kbx_offset + row_w0*stride_row_x + kbx_i, kqs, u, d8); }
                    if (act1) { val1 += vec_dot_q8_0_q8_1_preloaded(vx, kbx_offset + row_w1*stride_row_x + kbx_i, kqs, u, d8); }
                } else {
                    if (act0) { val0 += vec_dot_q_cuda(vx, &y[kby_i], kbx_offset + row_w0*stride_row_x + kbx_i, kqs); }
                    if (act1) { val1 += vec_dot_q_cuda(vx, &y[kby_i], kbx_offset + row_w1*stride_row_x + kbx_i, kqs); }
                }
            }
        }
small_k5_reduce:
        val0 = warp_reduce_sum<warp_size>(val0);
        val1 = warp_reduce_sum<warp_size>(val1);
        dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;
        if (threadIdx.x == 0) {
            const float * xb_base = nullptr;
            if constexpr (has_fusion) {
                if (fusion.x_bias) {
                    const uint32_t ch_b = ids ? channel_x : channel_dst;
                    xb_base = (const float *) fusion.x_bias + sample_dst * stride_sample_dst + ch_b * stride_channel_dst + row0;
                }
            }
            if (uint32_t(row0 + row_w0) < max_row) {
                if constexpr (has_fusion) {
                    if (xb_base) { val0 += xb_base[row_w0]; }
                }
                float out_v0 = val0 * fusion.out_scale;
                if (row_bias_table) {
                    out_v0 += row_bias_table[(size_t) row_bias_idxs[0] * row_bias_stride + (uint32_t)(row0 + row_w0)];
                }
                dst[row_w0] = out_v0;
            }
            if (uint32_t(row0 + row_w1) < max_row) {
                if constexpr (has_fusion) {
                    if (xb_base) { val1 += xb_base[row_w1]; }
                }
                float out_v1 = val1 * fusion.out_scale;
                if (row_bias_table) {
                    out_v1 += row_bias_table[(size_t) row_bias_idxs[0] * row_bias_stride + (uint32_t)(row0 + row_w1)];
                }
                dst[row_w1] = out_v1;
            }
        }
        return;
    }

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10 || __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

        if constexpr (ncols_dst > 1 && (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K)) {
            // Load each weight block ONCE into registers and reuse across all ncols_dst tokens
            // (eliminates ncols_dst x redundant VRAM non-temporal fetches during batched speculative verify).
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                float acc_row[ncols_dst];
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    acc_row[j] = tmp[j][i];
                }
                if constexpr (type == GGML_TYPE_Q2_K) {
                    vec_dot_q2_K_q8_1_multitok<ncols_dst>(vx, y, stride_col_y, kbx_offset + i*stride_row_x + kbx, kby, kqs, acc_row);
                } else if constexpr (type == GGML_TYPE_Q3_K) {
                    vec_dot_q3_K_q8_1_multitok<ncols_dst>(vx, y, stride_col_y, kbx_offset + i*stride_row_x + kbx, kby, kqs, acc_row);
                } else {
                    vec_dot_q4_K_q8_1_multitok<ncols_dst>(vx, y, stride_col_y, kbx_offset + i*stride_row_x + kbx, kby, kqs, acc_row);
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmp[j][i] = acc_row[j];
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        float acc_gate[ncols_dst];
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            acc_gate[j] = tmp_gate[j][i];
                        }
                        if constexpr (type == GGML_TYPE_Q2_K) {
                            vec_dot_q2_K_q8_1_multitok<ncols_dst>(vgate, y, stride_col_y, kbx_offset + i*stride_row_x + kbx, kby, kqs, acc_gate);
                        } else if constexpr (type == GGML_TYPE_Q3_K) {
                            vec_dot_q3_K_q8_1_multitok<ncols_dst>(vgate, y, stride_col_y, kbx_offset + i*stride_row_x + kbx, kby, kqs, acc_gate);
                        } else {
                            vec_dot_q4_K_q8_1_multitok<ncols_dst>(vgate, y, stride_col_y, kbx_offset + i*stride_row_x + kbx, kby, kqs, acc_gate);
                        }
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            tmp_gate[j][i] = acc_gate[j];
                        }
                    }
                }
            }
        } else {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            if constexpr (type == GGML_TYPE_Q2_K && (rows_per_cuda_block > 1 || has_fusion)) {
                const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                const int bq8_offset = QR2_K * (kqs / QI8_1);
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q2_K_Q8_1_MMVQ*QR2_K];
                float d8[QR2_K];
                float m8[QR2_K];
#pragma unroll
                for (int ii = 0; ii < QR2_K; ++ii) {
                    int sumi_m = 0;
#pragma unroll
                    for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                        const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                        u[VDR_Q2_K_Q8_1_MMVQ*ii + jj] = uval;
                        sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                    m8[ii] = d8[ii] * (float) sumi_m;
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q2_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q2_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                        }
                    }
                }
            } else if constexpr (type == GGML_TYPE_Q3_K && (rows_per_cuda_block > 1 || has_fusion)) {
                const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                const int bq8_offset = QR3_K * (kqs / (QI3_K/2));
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q3_K_Q8_1_MMVQ*QR3_K];
                float d8[QR3_K];
#pragma unroll
                for (int ii = 0; ii < QR3_K; ++ii) {
#pragma unroll
                    for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                        u[VDR_Q3_K_Q8_1_MMVQ*ii + jj] = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q3_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q3_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                        }
                    }
                }
            } else if constexpr ((type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) && (rows_per_cuda_block > 1 || has_fusion)) {
                const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                constexpr int qr = (type == GGML_TYPE_Q4_K) ? QR4_K : QR5_K;
                const int bq8_offset = qr * ((kqs/2) / (QI8_1/2));
                const int q8_off = (kqs/2) % 4;
                int u[2*qr];
                float d8[qr];
                float m8[qr];
#pragma unroll
                for (int ii = 0; ii < qr; ++ii) {
                    const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                    d8[ii] = __low2float(bq8i->ds);
                    const int * q8 = (const int *)bq8i->qs + q8_off;
                    const int u0 = q8[0];
                    const int u1 = q8[4];
                    u[2*ii+0] = u0;
                    u[2*ii+1] = u1;
                    const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                    m8[ii] = d8[ii] * (float) dot2;
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if constexpr (type == GGML_TYPE_Q4_K) {
                        tmp[j][i] += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q4_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                            }
                        }
                    } else {
                        tmp[j][i] += vec_dot_q5_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q5_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                            }
                        }
                    }
                }
            } else if constexpr (type == GGML_TYPE_Q6_K) {
                const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                const int bq8_offset = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
                float d8[QR6_K];
#pragma unroll
                for (int ii = 0; ii < QR6_K; ++ii) {
#pragma unroll
                    for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                        u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                }
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q6_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q6_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                        }
                    }
                }
            } else if constexpr (type == GGML_TYPE_MXFP4) {
                const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                const int * q8 = (const int *) bq8_1->qs + kqs;
                const int u0 = q8[0], u1 = q8[4], u2 = q8[1], u3 = q8[5];
                const float d8 = 0.5f * __low2float(bq8_1->ds);
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_mxfp4_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u0, u1, u2, u3, d8);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_mxfp4_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u0, u1, u2, u3, d8);
                        }
                    }
                }
            } else if constexpr (type == GGML_TYPE_Q8_0) {
                const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
                int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                for (int ii = 0; ii < VDR_Q8_0_Q8_1_MMVQ; ++ii) {
                    u[ii] = get_int_b4(bq8_1->qs, kqs + ii);
                }
                const half d8 = __low2half(bq8_1->ds);
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q8_0_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q8_0_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q_cuda(
                        vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += vec_dot_q_cuda(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
        }
    }
    }

mmvq_epilogue:
    constexpr bool needs_shmem = (nwarps > 1) && (small_k != 4) && (small_k != 5);
    __shared__ float tmp_shared[needs_shmem ? nwarps-1 : 1][ncols_dst][needs_shmem ? rows_per_cuda_block : 1][needs_shmem ? warp_size : 1];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && needs_shmem) ? nwarps-1 : 1][ncols_dst][(has_fusion && needs_shmem) ? rows_per_cuda_block : 1][(has_fusion && needs_shmem) ? warp_size : 1];

    if constexpr (needs_shmem) {
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            if constexpr (needs_shmem) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }
            }

            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < max_row)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                result *= fusion.out_scale;
                if constexpr (!has_fusion) {
                    if (row_bias_table) {
                        result += row_bias_table[(size_t) row_bias_idxs[j] * row_bias_stride + (uint32_t)(row0 + i)];
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Specialized single-type 4-row inner accumulator for mul_mat_vec_q_id6_q8_1_fast.
// Keeping each quant type isolated eliminates multi-type VGPR & L0 I-cache bloat on RDNA4.
template <ggml_type T>
static __device__ __forceinline__ void id6_accum_4rows(
        const void * GGML_CUDA_RESTRICT vx, const void * GGML_CUDA_RESTRICT vgate,
        const block_q8_1 * GGML_CUDA_RESTRICT y,
        const int kbx_offset, const int stride_row_x, const uint32_t ncols_x,
        const int lane, float tmp_up[4], float tmp_gate[4]) {
    constexpr int qk  = ggml_cuda_type_traits<T>::qk;
    constexpr int qi  = ggml_cuda_type_traits<T>::qi;
    constexpr int vdr = get_vdr_mmvq(T);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    const int blocks_per_row_x = ncols_x / qk;

    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (lane % (qi / vdr));
        const block_q8_1 * bq8_1 = &y[kby];

        if constexpr (T == GGML_TYPE_Q2_K) {
            const int bq8_offset = QR2_K * (kqs / QI8_1);
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
            float d8[QR2_K], m8[QR2_K];
#pragma unroll
            for (int ii = 0; ii < QR2_K; ++ii) {
                int sumi_m = 0;
#pragma unroll
                for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                    const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                    u[VDR_Q2_K_Q8_1_MMVQ * ii + jj] = uval;
                    sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                m8[ii] = d8[ii] * (float) sumi_m;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q2_K_q8_1_preloaded(vx,    kbxi, kqs, u, d8, m8);
                tmp_gate[i] += vec_dot_q2_K_q8_1_preloaded(vgate, kbxi, kqs, u, d8, m8);
            }
        } else if constexpr (T == GGML_TYPE_Q3_K) {
            const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q3_K_Q8_1_MMVQ * QR3_K];
            float d8[QR3_K];
            int m3[QR3_K];
#pragma unroll
            for (int ii = 0; ii < QR3_K; ++ii) {
                int sum_m3 = 0;
#pragma unroll
                for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                    const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                    u[VDR_Q3_K_Q8_1_MMVQ * ii + jj] = uval;
                    sum_m3 = ggml_cuda_dp4a(0xFCFCFCFC, uval, sum_m3);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                m3[ii] = sum_m3;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q3_K_q8_1_preloaded_m3(vx,    kbxi, kqs, u, d8, m3);
                tmp_gate[i] += vec_dot_q3_K_q8_1_preloaded_m3(vgate, kbxi, kqs, u, d8, m3);
            }
        } else {
            constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(T);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q_cuda(vx,    bq8_1, kbxi, kqs);
                tmp_gate[i] += vec_dot_q_cuda(vgate, bq8_1, kbxi, kqs);
            }
        }
    }
}

// Multi-token weight-reuse NROWS-row inner accumulator for id6_q8_1_fast (loads vx & vgate ONCE across K tokens).
static __device__ __forceinline__ void ggml_cuda_sched_barrier_rdna4() {
#if defined(GGML_USE_HIP) && defined(RDNA4) && defined(__HIP_DEVICE_COMPILE__) && defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_sched_barrier)
    __builtin_amdgcn_sched_barrier(0);
#endif
#endif
}

template <ggml_type T, int K, int NROWS = 4>
static __device__ __forceinline__ void id6_accum_rows_ptrs(
        const void * GGML_CUDA_RESTRICT vx, const void * GGML_CUDA_RESTRICT vgate,
        const block_q8_1 * GGML_CUDA_RESTRICT vy_base, const uint32_t (&y_off)[K],
        const int kbx_offset, const int stride_row_x, const uint32_t ncols_x,
        const int lane, float tmp_up[NROWS][K], float tmp_gate[NROWS][K]) {
    constexpr int qk  = ggml_cuda_type_traits<T>::qk;
    constexpr int qi  = ggml_cuda_type_traits<T>::qi;
    constexpr int vdr = get_vdr_mmvq(T);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    const int blocks_per_row_x = ncols_x / qk;

    if constexpr (T == GGML_TYPE_Q3_K) {
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
            const int iqs8 = kqs % QI8_1;
            int   u[QR3_K * VDR_Q3_K_Q8_1_MMVQ][K];
            half2 d8_01[K], d8_23[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const block_q8_1 * bq8_1 = vy_base + y_off[k] + kby + bq8_offset;
#if defined(GGML_USE_HIP)
                typedef unsigned long long u64_a4 __attribute__((aligned(4)));
#pragma unroll
                for (int ii = 0; ii < QR3_K; ++ii) {
                    const uint64_t q64 = *(const u64_a4 *) ((const int *) bq8_1[ii].qs + iqs8);
                    u[2 * ii + 0][k] = (int) (q64 & 0xFFFFFFFFu);
                    u[2 * ii + 1][k] = (int) (q64 >> 32);
                }
#else
#pragma unroll
                for (int ii = 0; ii < QR3_K; ++ii) {
                    u[2 * ii + 0][k] = get_int_b4(bq8_1[ii].qs, iqs8 + 0);
                    u[2 * ii + 1][k] = get_int_b4(bq8_1[ii].qs, iqs8 + 1);
                }
#endif
                d8_01[k] = make_half2(__low2half(bq8_1[0].ds), __low2half(bq8_1[1].ds));
                d8_23[k] = make_half2(__low2half(bq8_1[2].ds), __low2half(bq8_1[3].ds));
            }
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                vec_dot_q3_K_q8_1_ptrs_preloaded<K>(vx, kbxi, kqs, u, d8_01, d8_23, tmp_up[i]);
                if constexpr (K >= 5) {
                    ggml_cuda_sched_barrier_rdna4();
                }
                vec_dot_q3_K_q8_1_ptrs_preloaded<K>(vgate, kbxi, kqs, u, d8_01, d8_23, tmp_gate[i]);
                if constexpr (NROWS > 1 && K >= 2) {
                    if (i + 1 < NROWS) {
                        ggml_cuda_sched_barrier_rdna4();
                    }
                }
            }
        }
        return;
    }

    if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K) {
        constexpr int qr = (T == GGML_TYPE_Q4_K) ? QR4_K : QR5_K;
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            const int bq8_offset = qr * ((kqs / 2) / (QI8_1 / 2));
            const int q8_off     = (kqs / 2) % 4;
            int   u0[qr][K], u1[qr][K];
            half2 d8_pk[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const block_q8_1 * bq8_1 = vy_base + y_off[k] + kby + bq8_offset;
#pragma unroll
                for (int ii = 0; ii < qr; ++ii) {
                    const int * q8 = (const int *) bq8_1[ii].qs + q8_off;
                    u0[ii][k] = q8[0];
                    u1[ii][k] = q8[4];
                }
                d8_pk[k] = make_half2(__low2half(bq8_1[0].ds), __low2half(bq8_1[1].ds));
            }
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                if constexpr (T == GGML_TYPE_Q4_K) {
                    vec_dot_q4_K_q8_1_ptrs_preloaded<K>(vx,    kbxi, kqs, u0, u1, d8_pk, tmp_up[i]);
                    vec_dot_q4_K_q8_1_ptrs_preloaded<K>(vgate, kbxi, kqs, u0, u1, d8_pk, tmp_gate[i]);
                } else {
                    vec_dot_q5_K_q8_1_ptrs_preloaded<K>(vx,    kbxi, kqs, u0, u1, d8_pk, tmp_up[i]);
                    vec_dot_q5_K_q8_1_ptrs_preloaded<K>(vgate, kbxi, kqs, u0, u1, d8_pk, tmp_gate[i]);
                }
            }
        }
        return;
    }

    if constexpr (T == GGML_TYPE_MXFP4) {
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            int u0[K], u1[K], u2[K], u3[K];
            float d8[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const block_q8_1 * bq8 = vy_base + y_off[k] + kby;
                const int * q8 = (const int *) bq8->qs + kqs;
                u0[k] = q8[0]; u1[k] = q8[4]; u2[k] = q8[1]; u3[k] = q8[5];
                d8[k] = __low2float(bq8->ds);
            }
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                vec_dot_mxfp4_q8_1_ptrs_preloaded<K>(vx,    kbxi, kqs, u0, u1, u2, u3, d8, tmp_up[i]);
                vec_dot_mxfp4_q8_1_ptrs_preloaded<K>(vgate, kbxi, kqs, u0, u1, u2, u3, d8, tmp_gate[i]);
            }
        }
        return;
    }
    if constexpr (T == GGML_TYPE_Q8_0) {
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            int u0[K], u1[K];
            float d8[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const block_q8_1 * bq8 = vy_base + y_off[k] + kby;
                const int * q8 = (const int *) bq8->qs + kqs;
                u0[k] = q8[0]; u1[k] = q8[1];
                d8[k] = __low2float(bq8->ds);
            }
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                vec_dot_q8_0_q8_1_ptrs_preloaded<K>(vx,    kbxi, kqs, u0, u1, d8, tmp_up[i]);
                vec_dot_q8_0_q8_1_ptrs_preloaded<K>(vgate, kbxi, kqs, u0, u1, d8, tmp_gate[i]);
            }
        }
        return;
    }

    const block_q8_1 * y_ptrs[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        y_ptrs[k] = vy_base + y_off[k];
    }

    if constexpr (T == GGML_TYPE_Q2_0 && K > 4) {
        // i259: separate vx then vgate passes for Q2_0 K>4 to prevent 196B/thread VGPR scratch spill
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                vec_dot_q2_0_q8_1_ptrs<K>(vx, y_ptrs, kbx_offset + i * stride_row_x + kbx, kby, kqs, tmp_up[i]);
            }
        }
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                vec_dot_q2_0_q8_1_ptrs<K>(vgate, y_ptrs, kbx_offset + i * stride_row_x + kbx, kby, kqs, tmp_gate[i]);
            }
        }
        return;
    }

    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (lane % (qi / vdr));
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            const int kbxi = kbx_offset + i * stride_row_x + kbx;
            if constexpr (T == GGML_TYPE_Q2_K) {
                vec_dot_q2_K_q8_1_ptrs<K>(vx,    y_ptrs, kbxi, kby, kqs, tmp_up[i]);
                vec_dot_q2_K_q8_1_ptrs<K>(vgate, y_ptrs, kbxi, kby, kqs, tmp_gate[i]);
            } else if constexpr (T == GGML_TYPE_Q2_0) {
                vec_dot_q2_0_q8_1_ptrs<K>(vx,    y_ptrs, kbxi, kby, kqs, tmp_up[i]);
                vec_dot_q2_0_q8_1_ptrs<K>(vgate, y_ptrs, kbxi, kby, kqs, tmp_gate[i]);
            } else {
                constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(T);
#pragma unroll
                for (int j = 0; j < K; ++j) {
                    tmp_up[i][j]   += vec_dot_q_cuda(vx,    y_ptrs[j] + kby, kbxi, kqs);
                    tmp_gate[i][j] += vec_dot_q_cuda(vgate, y_ptrs[j] + kby, kbxi, kqs);
                }
            }
        }
    }
}

template <ggml_type type, ggml_type shared_type, bool multi_tok>
__launch_bounds__(8 * WARP_SIZE, multi_tok ? 2 : 4)
static __global__ void mul_mat_vec_q_id6_q8_1_fast(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_col_y, const uint32_t stride_col_dst, const uint32_t ids_stride) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const uint32_t tok      = multi_tok ? blockIdx.x : 0u;
    const uint32_t row_blk  = multi_tok ? blockIdx.y : blockIdx.x;
    const uint32_t exp_idx  = multi_tok ? blockIdx.z : blockIdx.y;
    const uint32_t n_exp_g  = multi_tok ? (gridDim.z - 1) : (gridDim.y - 1);
    const int row0 = (int) row_blk * QK8_1;
    const bool shared_expert = (exp_idx == 0);
    const uint32_t r_idx     = shared_expert ? 0u : (exp_idx - 1u);

    const void * GGML_CUDA_RESTRICT vx    = shared_expert ? fusion.shared_up   : vx_ptr;
    const void * GGML_CUDA_RESTRICT vgate = shared_expert ? fusion.shared_gate : fusion.gate;

    if constexpr (multi_tok) {
        const uint32_t ncols_dst = gridDim.x;
        uint32_t tr_list[8];
        uint32_t n_hits = 0;
        int channel_x = 0;

        if (shared_expert) {
            if ((tok & 7u) != 0u) {
                return;
            }
            n_hits = (ncols_dst - tok < 8u) ? (ncols_dst - tok) : 8u;
            for (uint32_t k = 0; k < n_hits; ++k) {
                tr_list[k] = tok + k;
            }
        } else {
            const int32_t my_id = ids_ptr[tok * ids_stride + r_idx];
            if (my_id < 0) {
                float * dst_z = dst_ptr + tok * stride_col_dst + r_idx * stride_channel_dst;
                block_q8_1 * qdst_z = fusion.q8_1_dst + ((size_t) tok * n_exp_g + r_idx) * (nrows_x / QK8_1);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (lane == 0) {
                        dst_z[row0 + 4 * warp + i] = 0.0f;
                    }
                }
                if (warp == 0) {
                    block_q8_1 * bq = qdst_z + row_blk;
                    bq->qs[lane] = 0;
                    if (lane == 0) {
                        bq->ds = make_half2(__float2half(0.0f), __float2half(0.0f));
                    }
                }
                return;
            }
            uint32_t ord = 0;
            for (uint32_t t = 0; t < ncols_dst; ++t) {
                for (uint32_t r = 0; r < n_exp_g; ++r) {
                    if (ids_ptr[t * ids_stride + r] == my_id) {
                        if (t < tok || (t == tok && r < r_idx)) {
                            ++ord;
                        } else if (n_hits < 8u) {
                            tr_list[n_hits] = t | (r << 16);
                            ++n_hits;
                        }
                    }
                }
            }
            if ((ord & 7u) != 0u) {
                return; // non-leader exits; chunk leader (ord % 8 == 0) computes up to 8 hits with 1x weight load
            }
            channel_x = my_id;
        }

        const block_q8_1 * GGML_CUDA_RESTRICT vy_base = (const block_q8_1 *) vy_ptr;
        uint32_t y_off_all[8];
        uint32_t y_off0 = 0;
        if (n_hits > 0u) {
            const uint32_t tr0 = tr_list[0];
            const uint32_t cy0 = shared_expert ? 0u : fastmodulo(tr0 >> 16, nchannels_y);
            y_off0 = (tr0 & 0xFFFFu) * stride_col_y + cy0 * stride_channel_y;
        }
#pragma unroll
        for (uint32_t k = 0; k < 8u; ++k) {
            if (k < n_hits) {
                const uint32_t trk = tr_list[k];
                const uint32_t cy  = shared_expert ? 0u : fastmodulo(trk >> 16, nchannels_y);
                y_off_all[k] = (trk & 0xFFFFu) * stride_col_y + cy * stride_channel_y;
            } else {
                y_off_all[k] = y_off0;
            }
        }

        const int kbx_offset = channel_x * stride_channel_x + (row0 + 4 * warp) * stride_row_x;
        __shared__ float s_out[8][QK8_1];

        auto apply_glu = [&](float u_val, float g_val) -> float {
            float res = u_val;
            switch (fusion.glu_op) {
                case GGML_GLU_OP_SWIGLU:       res *= ggml_cuda_op_silu_single(g_val); break;
                case GGML_GLU_OP_GEGLU:        res *= ggml_cuda_op_gelu_single(g_val); break;
                case GGML_GLU_OP_SWIGLU_OAI:   res  = ggml_cuda_op_swiglu_oai_single(g_val, res); break;
                case GGML_GLU_OP_SWIGLU_CLAMP: res  = ggml_cuda_op_swiglu_clamp_single(g_val, res, fusion.glu_limit); break;
                default:                       res *= g_val; break;
            }
            return res;
        };

        auto quantize_parallel = [&]() {
            __syncthreads();
            if ((uint32_t) warp < n_hits) {
                const uint32_t trk = tr_list[warp];
                const uint32_t tk  = trk & 0xFFFFu;
                const uint32_t rk  = trk >> 16;
                block_q8_1 * qdst_k = shared_expert
                    ? (fusion.shared_q8_1_dst + (size_t) tk * (nrows_x / QK8_1))
                    : (fusion.q8_1_dst + ((size_t) tk * n_exp_g + rk) * (nrows_x / QK8_1));
                float v = s_out[warp][lane];
                if (shared_expert ? fusion.shared_q8_1_wht32 : fusion.q8_1_wht32) {
                    v = wht32_warp(v);
                }
                const float amax = warp_reduce_max<QK8_1>(fabsf(v));
                const float d = amax / 127.0f;
                const int8_t q = (d == 0.0f) ? 0 : (int8_t) roundf(v / d);
                const int sumi = warp_reduce_sum<QK8_1>((int) q);
                block_q8_1 * bq = qdst_k + row_blk;
                bq->qs[lane] = q;
                if (lane == 0) {
                    bq->ds = make_half2(__float2half(d), __float2half(d * (float) sumi));
                }
            }
        };

        auto run_k = [&](auto k_tag) {
            constexpr int K = decltype(k_tag)::value;
            uint32_t y_off[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                y_off[k] = y_off_all[k];
            }
            float tmp_up[4][K]   = {};
            float tmp_gate[4][K] = {};
            if constexpr (shared_type == type) {
                id6_accum_rows_ptrs<type, K, 4>(vx, vgate, vy_base, y_off, kbx_offset, stride_row_x, ncols_x, lane, tmp_up, tmp_gate);
            } else {
                if (shared_expert) {
                    const int sh_stride = ncols_x / ggml_cuda_type_traits<shared_type>::qk;
                    id6_accum_rows_ptrs<shared_type, K, 4>(vx, vgate, vy_base, y_off, (row0 + 4 * warp) * sh_stride, sh_stride, ncols_x, lane, tmp_up, tmp_gate);
                } else {
                    id6_accum_rows_ptrs<type, K, 4>(vx, vgate, vy_base, y_off, kbx_offset, stride_row_x, ncols_x, lane, tmp_up, tmp_gate);
                }
            }
#pragma unroll
            for (int k = 0; k < K; ++k) {
                if ((uint32_t) k >= n_hits) {
                    break;
                }
                const uint32_t trk = tr_list[k];
                const uint32_t tk  = trk & 0xFFFFu;
                const uint32_t rk  = trk >> 16;
                float * dst_k = shared_expert
                    ? (fusion.shared_dst + tk * fusion.shared_stride_col_dst)
                    : (dst_ptr + tk * stride_col_dst + rk * stride_channel_dst);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float u_val = warp_reduce_sum<WARP_SIZE>(tmp_up[i][k]);
                    const float g_val = warp_reduce_sum<WARP_SIZE>(tmp_gate[i][k]);
                    if (lane == 0) {
                        const float res = apply_glu(u_val, g_val);
                        dst_k[row0 + 4 * warp + i] = res;
                        s_out[k][4 * warp + i] = res;
                    }
                }
            }
            quantize_parallel();
        };

        // i281: Exact K=5,6,8 2-row half-pass (eliminates K=8 padding waste at B=6).
        auto run_k_2row = [&](auto k_tag) {
            constexpr int K = decltype(k_tag)::value;
            uint32_t y_off[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                y_off[k] = y_off_all[k];
            }
            for (int rh = 0; rh < 2; ++rh) {
                float tmp_up[2][K]   = {};
                float tmp_gate[2][K] = {};
                if constexpr (shared_type == type) {
                    id6_accum_rows_ptrs<type, K, 2>(vx, vgate, vy_base, y_off, kbx_offset + 2 * rh * stride_row_x, stride_row_x, ncols_x, lane, tmp_up, tmp_gate);
                } else {
                    if (shared_expert) {
                        const int sh_stride = ncols_x / ggml_cuda_type_traits<shared_type>::qk;
                        id6_accum_rows_ptrs<shared_type, K, 2>(vx, vgate, vy_base, y_off, (row0 + 4 * warp + 2 * rh) * sh_stride, sh_stride, ncols_x, lane, tmp_up, tmp_gate);
                    } else {
                        id6_accum_rows_ptrs<type, K, 2>(vx, vgate, vy_base, y_off, kbx_offset + 2 * rh * stride_row_x, stride_row_x, ncols_x, lane, tmp_up, tmp_gate);
                    }
                }
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    if ((uint32_t) k >= n_hits) {
                        break;
                    }
                    const uint32_t trk = tr_list[k];
                    const uint32_t tk  = trk & 0xFFFFu;
                    const uint32_t rk  = trk >> 16;
                    float * dst_k = shared_expert
                        ? (fusion.shared_dst + tk * fusion.shared_stride_col_dst)
                        : (dst_ptr + tk * stride_col_dst + rk * stride_channel_dst);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float u_val = warp_reduce_sum<WARP_SIZE>(tmp_up[i][k]);
                        const float g_val = warp_reduce_sum<WARP_SIZE>(tmp_gate[i][k]);
                        if (lane == 0) {
                            const float res = apply_glu(u_val, g_val);
                            dst_k[row0 + 4 * warp + 2 * rh + i] = res;
                            s_out[k][4 * warp + 2 * rh + i] = res;
                        }
                    }
                }
            }
            quantize_parallel();
        };

        if (n_hits == 1u) {
            run_k(std::integral_constant<int, 1>{});
        } else if (n_hits == 2u) {
            run_k(std::integral_constant<int, 2>{});
        } else if (n_hits == 3u) {
            run_k(std::integral_constant<int, 3>{});
        } else if (n_hits == 4u) {
            run_k(std::integral_constant<int, 4>{});
        } else if (n_hits == 5u) {
            run_k_2row(std::integral_constant<int, 5>{});
        } else if (n_hits == 6u) {
            run_k_2row(std::integral_constant<int, 6>{});
        } else {
            run_k_2row(std::integral_constant<int, 8>{});
        }
        return;
    }

    float      * GGML_CUDA_RESTRICT dst   = shared_expert ? fusion.shared_dst : (dst_ptr + r_idx * stride_channel_dst);
    block_q8_1 * GGML_CUDA_RESTRICT qdst  = shared_expert ? fusion.shared_q8_1_dst : (fusion.q8_1_dst + r_idx * (nrows_x / QK8_1));

    int channel_x = 0;
    int channel_y = 0;
    if (!shared_expert) {
        const int32_t id_signed = ids_ptr[r_idx];
        if (id_signed < 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (lane == 0) {
                    dst[row0 + 4 * warp + i] = 0.0f;
                }
            }
            if (warp == 0) {
                block_q8_1 * bq = qdst + row_blk;
                bq->qs[lane] = 0;
                if (lane == 0) {
                    bq->ds = make_half2(__float2half(0.0f), __float2half(0.0f));
                }
            }
            return;
        }
        channel_x = id_signed;
        channel_y = fastmodulo(r_idx, nchannels_y);
    }

    const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) + channel_y * stride_channel_y;
    const int kbx_offset = channel_x * stride_channel_x + (row0 + 4 * warp) * stride_row_x;

    float tmp_up[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    float tmp_gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (shared_type == type) {
        id6_accum_4rows<type>(vx, vgate, y, kbx_offset, stride_row_x, ncols_x, lane, tmp_up, tmp_gate);
    } else {
        if (shared_expert) {
            const int sh_stride = ncols_x / ggml_cuda_type_traits<shared_type>::qk;
            id6_accum_4rows<shared_type>(vx, vgate, y, (row0 + 4 * warp) * sh_stride, sh_stride, ncols_x, lane, tmp_up, tmp_gate);
        } else {
            id6_accum_4rows<type>(vx, vgate, y, kbx_offset, stride_row_x, ncols_x, lane, tmp_up, tmp_gate);
        }
    }

    __shared__ float s_out[QK8_1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u_val = warp_reduce_sum<WARP_SIZE>(tmp_up[i]);
        const float g_val = warp_reduce_sum<WARP_SIZE>(tmp_gate[i]);
        if (lane == 0) {
            float res = u_val;
            switch (fusion.glu_op) {
                case GGML_GLU_OP_SWIGLU:       res *= ggml_cuda_op_silu_single(g_val); break;
                case GGML_GLU_OP_GEGLU:        res *= ggml_cuda_op_gelu_single(g_val); break;
                case GGML_GLU_OP_SWIGLU_OAI:   res  = ggml_cuda_op_swiglu_oai_single(g_val, res); break;
                case GGML_GLU_OP_SWIGLU_CLAMP: res  = ggml_cuda_op_swiglu_clamp_single(g_val, res, fusion.glu_limit); break;
                default:                       res *= g_val; break;
            }
            dst[row0 + 4 * warp + i] = res;
            s_out[4 * warp + i] = res;
        }
    }

    __syncthreads();

    if (warp == 0) {
        float v = s_out[lane];
        if (shared_expert ? fusion.shared_q8_1_wht32 : fusion.q8_1_wht32) {
            v = wht32_warp(v);
        }
        const float amax = warp_reduce_max<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const int8_t q = (d == 0.0f) ? 0 : (int8_t) roundf(v / d);
        const int sumi = warp_reduce_sum<QK8_1>((int) q);
        block_q8_1 * bq = qdst + row_blk;
        bq->qs[lane] = q;
        if (lane == 0) {
            bq->ds = make_half2(__float2half(d), __float2half(d * (float) sumi));
        }
    }
}

// 32-row/CTA specialization for FUSED_MUL_MAT_ID_6 (routed + shared up/gate/GLU, ncols_dst = 1..8):
// computes 32 consecutive rows per CTA (8 warps x 4 rows/warp) and quantizes directly into block_q8_1 cache
// so the following down_exps + down_shexp skip both quantize_row_q8_1_cuda launches (-96 launches/tok).
template <ggml_type type, bool multi_tok>
__launch_bounds__(8 * WARP_SIZE, 2)
static __global__ void mul_mat_vec_q_id6_q8_1(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t stride_col_y, const uint32_t stride_col_dst, const uint32_t ids_stride) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const uint32_t tok      = multi_tok ? blockIdx.x : 0u;
    const uint32_t row_blk  = multi_tok ? blockIdx.y : blockIdx.x;
    const uint32_t exp_idx  = multi_tok ? blockIdx.z : blockIdx.y;
    const uint32_t n_exp_g  = multi_tok ? (gridDim.z - 1) : (gridDim.y - 1);
    const int row0 = (int) row_blk * QK8_1;
    // Schedule shared expert on exp_idx == 0 so it launches first instead of tail-straggling behind routed experts.
    const bool shared_expert = (exp_idx == 0);
    const uint32_t r_idx     = shared_expert ? 0u : (exp_idx - 1u);

    const void * GGML_CUDA_RESTRICT vx    = shared_expert ? fusion.shared_up   : vx_ptr;
    const void * GGML_CUDA_RESTRICT vgate = shared_expert ? fusion.shared_gate : fusion.gate;
    float      * GGML_CUDA_RESTRICT dst   = shared_expert
        ? (multi_tok ? (fusion.shared_dst + tok * fusion.shared_stride_col_dst) : fusion.shared_dst)
        : (multi_tok ? (dst_ptr + tok * stride_col_dst + r_idx * stride_channel_dst) : (dst_ptr + r_idx * stride_channel_dst));
    block_q8_1 * GGML_CUDA_RESTRICT qdst  = shared_expert
        ? (multi_tok ? (fusion.shared_q8_1_dst + (size_t) tok * (nrows_x / QK8_1)) : fusion.shared_q8_1_dst)
        : (multi_tok ? (fusion.q8_1_dst + ((size_t) tok * n_exp_g + r_idx) * (nrows_x / QK8_1)) : (fusion.q8_1_dst + r_idx * (nrows_x / QK8_1)));

    int channel_x = 0;
    int channel_y = 0;
    if (!shared_expert) {
        const int32_t id_signed = multi_tok ? ids_ptr[tok * ids_stride + r_idx] : ids_ptr[r_idx];
        if (id_signed < 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (lane == 0) {
                    dst[row0 + 4 * warp + i] = 0.0f;
                }
            }
            if (warp == 0) {
                block_q8_1 * bq = qdst + row_blk;
                bq->qs[lane] = 0;
                if (lane == 0) {
                    bq->ds = make_half2(__float2half(0.0f), __float2half(0.0f));
                }
            }
            return;
        }
        channel_x = id_signed;
        channel_y = fastmodulo(r_idx, nchannels_y);
    }

    const block_q8_1 * y = ((const block_q8_1 *) vy_ptr) + (multi_tok ? (tok * stride_col_y) : 0u) + channel_y * stride_channel_y;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    const int blocks_per_row_x = ncols_x / qk;
    const int kbx_offset = channel_x * stride_channel_x + (row0 + 4 * warp) * stride_row_x;

    float tmp_up[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    float tmp_gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_MXFP4) {
        if (shared_expert && fusion.shared_q8_0) {
            constexpr int qi8  = QI8_0;
            constexpr int vdr8 = VDR_Q8_0_Q8_1_MMVQ;
            constexpr int blocks_per_iter8 = vdr8 * WARP_SIZE / qi8;
            const int blocks_per_row8 = ncols_x / QK8_0;
            const int kbx_off8 = (row0 + 4 * warp) * blocks_per_row8;
            for (int kbx = lane / (qi8 / vdr8); kbx < blocks_per_row8; kbx += blocks_per_iter8) {
                const int kqs = vdr8 * (lane % (qi8 / vdr8));
                const block_q8_1 * bq8_1 = &y[kbx];
                int u8[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                for (int jj = 0; jj < VDR_Q8_0_Q8_1_MMVQ; ++jj) {
                    u8[jj] = get_int_b4(bq8_1->qs, kqs + jj);
                }
                const half d8 = __low2half(bq8_1->ds);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kbxi = kbx_off8 + i * blocks_per_row8 + kbx;
                    tmp_up[i]   += vec_dot_q8_0_q8_1_preloaded(vx,    kbxi, kqs, u8, d8);
                    tmp_gate[i] += vec_dot_q8_0_q8_1_preloaded(vgate, kbxi, kqs, u8, d8);
                }
            }
            goto id6_q8_1_epilogue;
        }
    }

    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) {
        if (shared_expert && fusion.shared_q5_k) {
            constexpr int qi5  = QI5_K;
            constexpr int vdr5 = VDR_Q5_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter5 = vdr5 * WARP_SIZE / qi5;
            const int blocks_per_row5 = ncols_x / QK_K;
            const int kbx_off5 = (row0 + 4 * warp) * blocks_per_row5;
            for (int kbx = lane / (qi5 / vdr5); kbx < blocks_per_row5; kbx += blocks_per_iter5) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr5 * (lane % (qi5 / vdr5));
                const block_q8_1 * bq8_1 = &y[kby];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kbxi = kbx_off5 + i * blocks_per_row5 + kbx;
                    tmp_up[i]   += vec_dot_q5_K_q8_1(vx,    bq8_1, kbxi, kqs);
                    tmp_gate[i] += vec_dot_q5_K_q8_1(vgate, bq8_1, kbxi, kqs);
                }
            }
            goto id6_q8_1_epilogue;
        }
        if (shared_expert && fusion.shared_q6_k) {
            constexpr int qi6  = QI6_K;
            constexpr int vdr6 = VDR_Q6_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter6 = vdr6 * WARP_SIZE / qi6;
            const int blocks_per_row6 = ncols_x / QK_K;
            const int kbx_off6 = (row0 + 4 * warp) * blocks_per_row6;
            for (int kbx = lane / (qi6 / vdr6); kbx < blocks_per_row6; kbx += blocks_per_iter6) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr6 * (lane % (qi6 / vdr6));
                const block_q8_1 * bq8_1 = &y[kby];
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10 || __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
                const int kbx_pf = kbx + 2 * blocks_per_iter6;
                if (kbx_pf < blocks_per_row6) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const size_t off = (size_t) (kbx_off6 + i * blocks_per_row6 + kbx_pf) * sizeof(block_q6_K);
                        ggml_cuda_prefetch_l2((const char *) vx    + off);
                        ggml_cuda_prefetch_l2((const char *) vgate + off);
                    }
                }
#endif
                const int bq8_offset = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
                float d8[QR6_K];
                int m6[QR6_K];
#pragma unroll
                for (int ii = 0; ii < QR6_K; ++ii) {
                    int mi = 0;
#pragma unroll
                    for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                        const int uv = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                        u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = uv;
                        mi = ggml_cuda_dp4a(0xE0E0E0E0, uv, mi);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                    m6[ii] = mi;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kbxi = kbx_off6 + i * blocks_per_row6 + kbx;
                    tmp_up[i]   += vec_dot_q6_K_q8_1_preloaded_m6(vx,    kbxi, kqs, u, d8, m6);
                    tmp_gate[i] += vec_dot_q6_K_q8_1_preloaded_m6(vgate, kbxi, kqs, u, d8, m6);
                }
            }
            goto id6_q8_1_epilogue;
        }
    }

    if constexpr (type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) {
        if (shared_expert && fusion.shared_q2_k) {
            constexpr int qi2  = QI2_K;
            constexpr int vdr2 = VDR_Q2_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter2 = vdr2 * WARP_SIZE / qi2;
            const int blocks_per_row2 = ncols_x / QK_K;
            const int kbx_off2 = (row0 + 4 * warp) * blocks_per_row2;
            for (int kbx = lane / (qi2 / vdr2); kbx < blocks_per_row2; kbx += blocks_per_iter2) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr2 * (lane % (qi2 / vdr2));
                const block_q8_1 * bq8_1 = &y[kby];
                const int bq8_offset = QR2_K * (kqs / QI8_1);
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
                float d8[QR2_K], m8[QR2_K];
#pragma unroll
                for (int ii = 0; ii < QR2_K; ++ii) {
                    int sumi_m = 0;
#pragma unroll
                    for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                        const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                        u[VDR_Q2_K_Q8_1_MMVQ * ii + jj] = uval;
                        sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                    m8[ii] = d8[ii] * (float) sumi_m;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kbxi = kbx_off2 + i * blocks_per_row2 + kbx;
                    tmp_up[i]   += vec_dot_q2_K_q8_1_preloaded(vx,    kbxi, kqs, u, d8, m8);
                    tmp_gate[i] += vec_dot_q2_K_q8_1_preloaded(vgate, kbxi, kqs, u, d8, m8);
                }
            }
            goto id6_q8_1_epilogue;
        }
        if (shared_expert && fusion.shared_q3_k) {
            constexpr int qi3  = QI3_K;
            constexpr int vdr3 = VDR_Q3_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter3 = vdr3 * WARP_SIZE / qi3;
            const int blocks_per_row3 = ncols_x / QK_K;
            const int kbx_off3 = (row0 + 4 * warp) * blocks_per_row3;
            for (int kbx = lane / (qi3 / vdr3); kbx < blocks_per_row3; kbx += blocks_per_iter3) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr3 * (lane % (qi3 / vdr3));
                const block_q8_1 * bq8_1 = &y[kby];
                const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q3_K_Q8_1_MMVQ * QR3_K];
                float d8[QR3_K];
#pragma unroll
                for (int ii = 0; ii < QR3_K; ++ii) {
#pragma unroll
                    for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                        u[VDR_Q3_K_Q8_1_MMVQ * ii + jj] = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kbxi = kbx_off3 + i * blocks_per_row3 + kbx;
                    tmp_up[i]   += vec_dot_q3_K_q8_1_preloaded(vx,    kbxi, kqs, u, d8);
                    tmp_gate[i] += vec_dot_q3_K_q8_1_preloaded(vgate, kbxi, kqs, u, d8);
                }
            }
            goto id6_q8_1_epilogue;
        }
    }

    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) {
        if (shared_expert && fusion.shared_q4_k) {
            constexpr int qi4  = QI4_K;
            constexpr int vdr4 = VDR_Q4_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter4 = vdr4 * WARP_SIZE / qi4;
            const int blocks_per_row4 = ncols_x / QK_K;
            const int kbx_off4 = (row0 + 4 * warp) * blocks_per_row4;
            for (int kbx = lane / (qi4 / vdr4); kbx < blocks_per_row4; kbx += blocks_per_iter4) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr4 * (lane % (qi4 / vdr4));
                const block_q8_1 * bq8_1 = &y[kby];
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10 || __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
                const int kbx_pf = kbx + 2 * blocks_per_iter4;
                if (kbx_pf < blocks_per_row4) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const size_t off = (size_t) (kbx_off4 + i * blocks_per_row4 + kbx_pf) * sizeof(block_q4_K);
                        ggml_cuda_prefetch_l2((const char *) vx    + off);
                        ggml_cuda_prefetch_l2((const char *) vgate + off);
                    }
                }
#endif
                const int bq8_offset = QR4_K * ((kqs / 2) / (QI8_1 / 2));
                const int q8_off = (kqs / 2) % 4;
                int u[2 * QR4_K];
                float d8[QR4_K];
                float m8[QR4_K];
#pragma unroll
                for (int ii = 0; ii < QR4_K; ++ii) {
                    const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                    d8[ii] = __low2float(bq8i->ds);
                    const int * q8 = (const int *) bq8i->qs + q8_off;
                    const int u0 = q8[0];
                    const int u1 = q8[4];
                    u[2 * ii + 0] = u0;
                    u[2 * ii + 1] = u1;
                    const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                    m8[ii] = d8[ii] * (float) dot2;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kbxi = kbx_off4 + i * blocks_per_row4 + kbx;
                    tmp_up[i]   += vec_dot_q4_K_q8_1_preloaded(vx,    kbxi, kqs, u, d8, m8);
                    tmp_gate[i] += vec_dot_q4_K_q8_1_preloaded(vgate, kbxi, kqs, u, d8, m8);
                }
            }
            goto id6_q8_1_epilogue;
        }
    }

    __shared__ float s_out[QK8_1];
    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) {
        if (!shared_expert && fusion.swiglu_gate_tau > 0.0f && fusion.glu_op == GGML_GLU_OP_SWIGLU) {
            // Phase 1: Gate-only pass
            for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk / QK8_1);
                const int kqs = vdr * (lane % (qi / vdr));
                const block_q8_1 * bq8_1 = &y[kby];
                if constexpr (type == GGML_TYPE_Q2_K) {
                    const int bq8_offset = QR2_K * (kqs / QI8_1);
                    const int iqs8 = kqs % QI8_1;
                    int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
                    float d8[QR2_K], m8[QR2_K];
#pragma unroll
                    for (int ii = 0; ii < QR2_K; ++ii) {
                        int sumi_m = 0;
#pragma unroll
                        for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                            const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                            u[VDR_Q2_K_Q8_1_MMVQ * ii + jj] = uval;
                            sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                        }
                        d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                        m8[ii] = d8[ii] * (float) sumi_m;
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        tmp_gate[i] += vec_dot_q2_K_q8_1_preloaded(vgate, kbx_offset + i * stride_row_x + kbx, kqs, u, d8, m8);
                    }
                } else {
                    const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
                    const int iqs8 = kqs % QI8_1;
                    int u[VDR_Q3_K_Q8_1_MMVQ * QR3_K];
                    float d8[QR3_K];
#pragma unroll
                    for (int ii = 0; ii < QR3_K; ++ii) {
#pragma unroll
                        for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                            u[VDR_Q3_K_Q8_1_MMVQ * ii + jj] = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                        }
                        d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        tmp_gate[i] += vec_dot_q3_K_q8_1_preloaded(vgate, kbx_offset + i * stride_row_x + kbx, kqs, u, d8);
                    }
                }
            }
            float silu_g[4];
            bool active[4];
            bool any_active = false;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float g_val = warp_reduce_sum<WARP_SIZE>(tmp_gate[i]);
                silu_g[i] = ggml_cuda_op_silu_single(g_val);
                const int act = ggml_cuda_shfl((int) (fabsf(silu_g[i]) >= fusion.swiglu_gate_tau), 0, WARP_SIZE);
                active[i] = (act != 0);
                any_active |= active[i];
            }
            if (any_active) {
                // Phase 2: Up-only pass for active rows
                for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                    const int kby = kbx * (qk / QK8_1);
                    const int kqs = vdr * (lane % (qi / vdr));
                    const block_q8_1 * bq8_1 = &y[kby];
                    if constexpr (type == GGML_TYPE_Q2_K) {
                        const int bq8_offset = QR2_K * (kqs / QI8_1);
                        const int iqs8 = kqs % QI8_1;
                        int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
                        float d8[QR2_K], m8[QR2_K];
#pragma unroll
                        for (int ii = 0; ii < QR2_K; ++ii) {
                            int sumi_m = 0;
#pragma unroll
                            for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                                const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                                u[VDR_Q2_K_Q8_1_MMVQ * ii + jj] = uval;
                                sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                            }
                            d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                            m8[ii] = d8[ii] * (float) sumi_m;
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (active[i]) {
                                tmp_up[i] += vec_dot_q2_K_q8_1_preloaded(vx, kbx_offset + i * stride_row_x + kbx, kqs, u, d8, m8);
                            }
                        }
                    } else {
                        const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
                        const int iqs8 = kqs % QI8_1;
                        int u[VDR_Q3_K_Q8_1_MMVQ * QR3_K];
                        float d8[QR3_K];
#pragma unroll
                        for (int ii = 0; ii < QR3_K; ++ii) {
#pragma unroll
                            for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                                u[VDR_Q3_K_Q8_1_MMVQ * ii + jj] = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                            }
                            d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (active[i]) {
                                tmp_up[i] += vec_dot_q3_K_q8_1_preloaded(vx, kbx_offset + i * stride_row_x + kbx, kqs, u, d8);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float u_val = active[i] ? warp_reduce_sum<WARP_SIZE>(tmp_up[i]) : 0.0f;
                if (lane == 0) {
                    const float res = active[i] ? (u_val * silu_g[i]) : 0.0f;
                    dst[row0 + 4 * warp + i] = res;
                    s_out[4 * warp + i] = res;
                }
            }
            goto id6_q8_1_quantize;
        }
    }

    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (lane % (qi / vdr));
        const block_q8_1 * bq8_1 = &y[kby];

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10 || __CUDA_ARCH__ == GGML_CUDA_CC_ADA_LOVELACE
        if constexpr (mmvq_should_prefetch(type)) {
            constexpr int pf_dist = (type == GGML_TYPE_Q3_K) ? 1 : 2;
            const int kbx_pf = kbx + pf_dist * blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const size_t off = (size_t) (kbx_offset + i * stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx    + off);
                    ggml_cuda_prefetch_l2((const char *) vgate + off);
                }
            }
        }
#endif

        if constexpr (type == GGML_TYPE_Q2_K) {
            const int bq8_offset = QR2_K * (kqs / QI8_1);
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
            float d8[QR2_K], m8[QR2_K];
#pragma unroll
            for (int ii = 0; ii < QR2_K; ++ii) {
                int sumi_m = 0;
#pragma unroll
                for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                    const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                    u[VDR_Q2_K_Q8_1_MMVQ * ii + jj] = uval;
                    sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                m8[ii] = d8[ii] * (float) sumi_m;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q2_K_q8_1_preloaded(vx,    kbxi, kqs, u, d8, m8);
                tmp_gate[i] += vec_dot_q2_K_q8_1_preloaded(vgate, kbxi, kqs, u, d8, m8);
            }
        } else if constexpr (type == GGML_TYPE_Q3_K) {
            const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q3_K_Q8_1_MMVQ * QR3_K];
            float d8[QR3_K];
#pragma unroll
            for (int ii = 0; ii < QR3_K; ++ii) {
#pragma unroll
                for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                    u[VDR_Q3_K_Q8_1_MMVQ * ii + jj] = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q3_K_q8_1_preloaded(vx,    kbxi, kqs, u, d8);
                tmp_gate[i] += vec_dot_q3_K_q8_1_preloaded(vgate, kbxi, kqs, u, d8);
            }
        } else if constexpr (type == GGML_TYPE_Q4_K) {
            const int bq8_offset = QR4_K * ((kqs / 2) / (QI8_1 / 2));
            const int q8_off = (kqs / 2) % 4;
            int u[2 * QR4_K];
            float d8[QR4_K];
            float m8[QR4_K];
#pragma unroll
            for (int ii = 0; ii < QR4_K; ++ii) {
                const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                d8[ii] = __low2float(bq8i->ds);
                const int * q8 = (const int *) bq8i->qs + q8_off;
                const int u0 = q8[0];
                const int u1 = q8[4];
                u[2 * ii + 0] = u0;
                u[2 * ii + 1] = u1;
                const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                m8[ii] = d8[ii] * (float) dot2;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q4_K_q8_1_preloaded(vx,    kbxi, kqs, u, d8, m8);
                tmp_gate[i] += vec_dot_q4_K_q8_1_preloaded(vgate, kbxi, kqs, u, d8, m8);
            }
        } else if constexpr (type == GGML_TYPE_Q6_K) {
            const int bq8_offset = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
            float d8[QR6_K];
            int m6[QR6_K];
#pragma unroll
            for (int ii = 0; ii < QR6_K; ++ii) {
                int mi = 0;
#pragma unroll
                for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                    const int uv = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                    u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = uv;
                    mi = ggml_cuda_dp4a(0xE0E0E0E0, uv, mi);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                m6[ii] = mi;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q6_K_q8_1_preloaded_m6(vx,    kbxi, kqs, u, d8, m6);
                tmp_gate[i] += vec_dot_q6_K_q8_1_preloaded_m6(vgate, kbxi, kqs, u, d8, m6);
            }
        } else if constexpr (type == GGML_TYPE_MXFP4) {
            const int * q8 = (const int *) bq8_1->qs + kqs;
            const int u0 = q8[0], u1 = q8[4], u2 = q8[1], u3 = q8[5];
            const float d8 = 0.5f * __low2float(bq8_1->ds);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_mxfp4_q8_1_preloaded(vx,    kbxi, kqs, u0, u1, u2, u3, d8);
                tmp_gate[i] += vec_dot_mxfp4_q8_1_preloaded(vgate, kbxi, kqs, u0, u1, u2, u3, d8);
            }
        } else {
            constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                tmp_up[i]   += vec_dot_q_cuda(vx,    bq8_1, kbxi, kqs);
                tmp_gate[i] += vec_dot_q_cuda(vgate, bq8_1, kbxi, kqs);
            }
        }
    }

id6_q8_1_epilogue:
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u_val = warp_reduce_sum<WARP_SIZE>(tmp_up[i]);
        const float g_val = warp_reduce_sum<WARP_SIZE>(tmp_gate[i]);
        if (lane == 0) {
            float res = u_val;
            switch (fusion.glu_op) {
                case GGML_GLU_OP_SWIGLU:       res *= ggml_cuda_op_silu_single(g_val); break;
                case GGML_GLU_OP_GEGLU:        res *= ggml_cuda_op_gelu_single(g_val); break;
                case GGML_GLU_OP_SWIGLU_OAI:   res  = ggml_cuda_op_swiglu_oai_single(g_val, res); break;
                case GGML_GLU_OP_SWIGLU_CLAMP: res  = ggml_cuda_op_swiglu_clamp_single(g_val, res, fusion.glu_limit); break;
                default:                       res *= g_val; break;
            }
            dst[row0 + 4 * warp + i] = res;
            s_out[4 * warp + i] = res;
        }
    }

id6_q8_1_quantize:
    __syncthreads();

    if (warp == 0) {
        float v = s_out[lane];
        if (shared_expert ? fusion.shared_q8_1_wht32 : fusion.q8_1_wht32) {
            v = wht32_warp(v);
        }
        const float amax = warp_reduce_max<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const int8_t q = (d == 0.0f) ? 0 : (int8_t) roundf(v / d);
        const int sumi = warp_reduce_sum<QK8_1>((int) q);
        block_q8_1 * bq = qdst + row_blk;
        bq->qs[lane] = q;
        if (lane == 0) {
            bq->ds = make_half2(__float2half(d), __float2half(d * (float) sumi));
        }
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = fusion.shared_up != nullptr && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
        if (fusion.shared_vy) {
            vy = fusion.shared_vy;
            stride_col_y = stride_channel_y;
        }
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    uint32_t channel_x = 0;
    if (!shared_expert) {
        const int32_t id_signed = ids[channel_dst + token_idx * ids_stride];
        if (id_signed < 0) {
            ggml_cuda_pdl_lc();
            if (threadIdx.x < c_rows_per_block && (uint32_t)(row0 + threadIdx.x) < stride_col_dst) {
                dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 + threadIdx.x] = 0.0f;
            }
            return;
        }
        channel_x = (uint32_t) id_signed;
    }
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    bool mixed_shared_done = false;
    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_MXFP4) {
        if (shared_expert && fusion.shared_q8_0) {
            constexpr int qi8 = QI8_0;
            constexpr int vdr8 = VDR_Q8_0_Q8_1_MMVQ;
            constexpr int blocks_per_iter8 = vdr8 * warp_size / qi8;
            const int blocks_per_row8 = ncols_x / QK8_0;
            const int kbx_off8 = row0 * blocks_per_row8;
            for (int kbx = threadIdx.x / (qi8 / vdr8); kbx < blocks_per_row8; kbx += blocks_per_iter8) {
                const int kqs = vdr8 * (threadIdx.x % (qi8 / vdr8));
                const block_q8_1 * bq8_1 = &y[kbx];
                int u8[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
                for (int jj = 0; jj < VDR_Q8_0_Q8_1_MMVQ; ++jj) {
                    u8[jj] = get_int_b4(bq8_1->qs, kqs + jj);
                }
                const half d8 = __low2half(bq8_1->ds);
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i] += vec_dot_q8_0_q8_1_preloaded(vx, kbx_off8 + i*blocks_per_row8 + kbx, kqs, u8, d8);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q8_0_q8_1_preloaded(vgate, kbx_off8 + i*blocks_per_row8 + kbx, kqs, u8, d8);
                        }
                    }
                }
            }
            mixed_shared_done = true;
        }
    }
    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) {
        if (!mixed_shared_done && shared_expert && fusion.shared_q5_k) {
            constexpr int qi5 = QI5_K;
            constexpr int vdr5 = VDR_Q5_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter5 = vdr5 * warp_size / qi5;
            for (int kbx = threadIdx.x / (qi5 / vdr5); kbx < blocks_per_row_x; kbx += blocks_per_iter5) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr5 * (threadIdx.x % (qi5 / vdr5));
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i] += vec_dot_q5_K_q8_1(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q5_K_q8_1(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
            mixed_shared_done = true;
        }
        if (!mixed_shared_done && shared_expert && fusion.shared_q6_k) {
            constexpr int qi6 = QI6_K;
            constexpr int vdr6 = VDR_Q6_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter6 = vdr6 * warp_size / qi6;
            for (int kbx = threadIdx.x / (qi6 / vdr6); kbx < blocks_per_row_x; kbx += blocks_per_iter6) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr6 * (threadIdx.x % (qi6 / vdr6));
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i] += vec_dot_q6_K_q8_1(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q6_K_q8_1(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
            mixed_shared_done = true;
        }
    }
    if constexpr (type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K) {
        if (!mixed_shared_done && shared_expert && (fusion.shared_q2_k || fusion.shared_q3_k)) {
            const int blocks_per_row_k = ncols_x / QK_K;
            const int kbx_off_k = row0 * blocks_per_row_k;
            if (fusion.shared_q2_k) {
                constexpr int qi2 = QI2_K;
                constexpr int vdr2 = VDR_Q2_K_Q8_1_MMVQ;
                constexpr int blocks_per_iter2 = vdr2 * warp_size / qi2;
                for (int kbx = threadIdx.x / (qi2 / vdr2); kbx < blocks_per_row_k; kbx += blocks_per_iter2) {
                    const int kby = kbx * (QK_K / QK8_1);
                    const int kqs = vdr2 * (threadIdx.x % (qi2 / vdr2));
#pragma unroll
                    for (int i = 0; i < c_rows_per_block; ++i) {
                        tmp[i] += vec_dot_q2_K_q8_1(vx, &y[kby], kbx_off_k + i*blocks_per_row_k + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[i] += vec_dot_q2_K_q8_1(vgate, &y[kby], kbx_off_k + i*blocks_per_row_k + kbx, kqs);
                            }
                        }
                    }
                }
            } else {
                constexpr int qi3 = QI3_K;
                constexpr int vdr3 = VDR_Q3_K_Q8_1_MMVQ;
                constexpr int blocks_per_iter3 = vdr3 * warp_size / qi3;
                for (int kbx = threadIdx.x / (qi3 / vdr3); kbx < blocks_per_row_k; kbx += blocks_per_iter3) {
                    const int kby = kbx * (QK_K / QK8_1);
                    const int kqs = vdr3 * (threadIdx.x % (qi3 / vdr3));
#pragma unroll
                    for (int i = 0; i < c_rows_per_block; ++i) {
                        tmp[i] += vec_dot_q3_K_q8_1(vx, &y[kby], kbx_off_k + i*blocks_per_row_k + kbx, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[i] += vec_dot_q3_K_q8_1(vgate, &y[kby], kbx_off_k + i*blocks_per_row_k + kbx, kqs);
                            }
                        }
                    }
                }
            }
            mixed_shared_done = true;
        }
    }
    if constexpr (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K) {
        if (!mixed_shared_done && shared_expert && fusion.shared_q4_k) {
            constexpr int qi4 = QI4_K;
            constexpr int vdr4 = VDR_Q4_K_Q8_1_MMVQ;
            constexpr int blocks_per_iter4 = vdr4 * warp_size / qi4;
            for (int kbx = threadIdx.x / (qi4 / vdr4); kbx < blocks_per_row_x; kbx += blocks_per_iter4) {
                const int kby = kbx * (QK_K / QK8_1);
                const int kqs = vdr4 * (threadIdx.x % (qi4 / vdr4));
#pragma unroll
                for (int i = 0; i < c_rows_per_block; ++i) {
                    tmp[i] += vec_dot_q4_K_q8_1(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i] += vec_dot_q4_K_q8_1(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
            mixed_shared_done = true;
        }
    }

    for (int kbx = threadIdx.x / (qi/vdr); !mixed_shared_done && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

        if constexpr (type == GGML_TYPE_Q6_K) {
            const block_q8_1 * bq8_1 = &y[kby];
            const int bq8_offset = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
            float d8[QR6_K];
            int m6[QR6_K];
#pragma unroll
            for (int ii = 0; ii < QR6_K; ++ii) {
                int mi = 0;
#pragma unroll
                for (int jj = 0; jj < VDR_Q6_K_Q8_1_MMVQ; ++jj) {
                    const int uv = get_int_b4(bq8_1[bq8_offset + 2 * ii].qs, iqs8 + jj);
                    u[VDR_Q6_K_Q8_1_MMVQ * ii + jj] = uv;
                    mi = ggml_cuda_dp4a(0xE0E0E0E0, uv, mi);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + 2 * ii].ds);
                m6[ii] = mi;
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q6_K_q8_1_preloaded_m6(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m6);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q6_K_q8_1_preloaded_m6(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m6);
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q4_K) {
            const block_q8_1 * bq8_1 = &y[kby];
            const int bq8_offset = QR4_K * ((kqs / 2) / (QI8_1 / 2));
            const int q8_off = (kqs / 2) % 4;
            int u[2 * QR4_K];
            float d8[QR4_K];
            float m8[QR4_K];
#pragma unroll
            for (int ii = 0; ii < QR4_K; ++ii) {
                const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                d8[ii] = __low2float(bq8i->ds);
                const int * q8 = (const int *) bq8i->qs + q8_off;
                const int u0 = q8[0];
                const int u1 = q8[4];
                u[2 * ii + 0] = u0;
                u[2 * ii + 1] = u1;
                const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                m8[ii] = d8[ii] * (float) dot2;
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q4_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q2_K) {
            const block_q8_1 * bq8_1 = &y[kby];
            const int bq8_offset = QR2_K * (kqs / QI8_1);
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
            float d8[QR2_K], m8[QR2_K];
#pragma unroll
            for (int ii = 0; ii < QR2_K; ++ii) {
                int sumi_m = 0;
#pragma unroll
                for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                    const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                    u[VDR_Q2_K_Q8_1_MMVQ * ii + jj] = uval;
                    sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                m8[ii] = d8[ii] * (float) sumi_m;
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q2_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q2_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8, m8);
                    }
                }
            }
        } else if constexpr (type == GGML_TYPE_Q3_K) {
            const block_q8_1 * bq8_1 = &y[kby];
            const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
            const int iqs8 = kqs % QI8_1;
            int u[VDR_Q3_K_Q8_1_MMVQ * QR3_K];
            float d8[QR3_K];
#pragma unroll
            for (int ii = 0; ii < QR3_K; ++ii) {
#pragma unroll
                for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                    u[VDR_Q3_K_Q8_1_MMVQ * ii + jj] = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                }
                d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q3_K_q8_1_preloaded(vx, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q3_K_q8_1_preloaded(vgate, kbx_offset + i*stride_row_x + kbx, kqs, u, d8);
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result * fusion.out_scale;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const int small_k = 0, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, int small_k = 0, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
                            fusion.moe_weights != nullptr;
    if constexpr (c_ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst<=MMVQ_MAX_BATCH_SIZE");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

// 32-row/CTA weight-reusing MoE multi-token kernel for down_exps (+ optional down_shexp), ncols_dst = 2..8.
// Uses zero-sync in-CTA SGPR leader election so shared expert and duplicate routed experts read weights ONCE.
template <ggml_type T, int K, int NROWS = 4>
static __device__ __forceinline__ void moe_accum_4rows_ptrs(
        const void * GGML_CUDA_RESTRICT vx, const block_q8_1 * GGML_CUDA_RESTRICT vy_base, const uint32_t (&y_off)[K],
        const int kbx_offset, const int stride_row_x, const uint32_t ncols_x,
        const int row_base, const uint32_t nrows_x, const int lane, float tmp[NROWS][K]) {
    constexpr int qk  = ggml_cuda_type_traits<T>::qk;
    constexpr int qi  = ggml_cuda_type_traits<T>::qi;
    constexpr int vdr = get_vdr_mmvq(T);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    const int blocks_per_row_x = ncols_x / qk;

    if constexpr (T == GGML_TYPE_Q3_K) {
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
            const int iqs8 = kqs % QI8_1;
            int   u[QR3_K * VDR_Q3_K_Q8_1_MMVQ][K];
            half2 d8_01[K], d8_23[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const block_q8_1 * bq8_1 = vy_base + y_off[k] + kby + bq8_offset;
#if defined(GGML_USE_HIP)
                typedef unsigned long long u64_a4 __attribute__((aligned(4)));
#pragma unroll
                for (int ii = 0; ii < QR3_K; ++ii) {
                    const uint64_t q64 = *(const u64_a4 *) ((const int *) bq8_1[ii].qs + iqs8);
                    u[2 * ii + 0][k] = (int) (q64 & 0xFFFFFFFFu);
                    u[2 * ii + 1][k] = (int) (q64 >> 32);
                }
#else
#pragma unroll
                for (int ii = 0; ii < QR3_K; ++ii) {
                    u[2 * ii + 0][k] = get_int_b4(bq8_1[ii].qs, iqs8 + 0);
                    u[2 * ii + 1][k] = get_int_b4(bq8_1[ii].qs, iqs8 + 1);
                }
#endif
                d8_01[k] = make_half2(__low2half(bq8_1[0].ds), __low2half(bq8_1[1].ds));
                d8_23[k] = make_half2(__low2half(bq8_1[2].ds), __low2half(bq8_1[3].ds));
            }
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                if ((uint32_t)(row_base + i) >= nrows_x) {
                    continue;
                }
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                vec_dot_q3_K_q8_1_ptrs_preloaded<K>(vx, kbxi, kqs, u, d8_01, d8_23, tmp[i]);
                if constexpr (NROWS > 1 && K >= 2) {
                    if (i + 1 < NROWS) {
                        ggml_cuda_sched_barrier_rdna4();
                    }
                }
            }
        }
        return;
    }

    if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K) {
        constexpr int qr = (T == GGML_TYPE_Q4_K) ? QR4_K : QR5_K;
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            const int bq8_offset = qr * ((kqs / 2) / (QI8_1 / 2));
            const int q8_off     = (kqs / 2) % 4;
            int   u0[qr][K], u1[qr][K];
            half2 d8_pk[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const block_q8_1 * bq8_1 = vy_base + y_off[k] + kby + bq8_offset;
#pragma unroll
                for (int ii = 0; ii < qr; ++ii) {
                    const int * q8 = (const int *) bq8_1[ii].qs + q8_off;
                    u0[ii][k] = q8[0];
                    u1[ii][k] = q8[4];
                }
                d8_pk[k] = make_half2(__low2half(bq8_1[0].ds), __low2half(bq8_1[1].ds));
            }
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                if ((uint32_t)(row_base + i) >= nrows_x) {
                    continue;
                }
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                if constexpr (T == GGML_TYPE_Q4_K) {
                    vec_dot_q4_K_q8_1_ptrs_preloaded<K>(vx, kbxi, kqs, u0, u1, d8_pk, tmp[i]);
                } else {
                    vec_dot_q5_K_q8_1_ptrs_preloaded<K>(vx, kbxi, kqs, u0, u1, d8_pk, tmp[i]);
                }
            }
        }
        return;
    }

    if constexpr (T == GGML_TYPE_MXFP4) {
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            int u0[K], u1[K], u2[K], u3[K];
            float d8[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const block_q8_1 * bq8 = vy_base + y_off[k] + kby;
                const int * q8 = (const int *) bq8->qs + kqs;
                u0[k] = q8[0]; u1[k] = q8[4]; u2[k] = q8[1]; u3[k] = q8[5];
                d8[k] = __low2float(bq8->ds);
            }
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                if ((uint32_t)(row_base + i) >= nrows_x) {
                    continue;
                }
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                vec_dot_mxfp4_q8_1_ptrs_preloaded<K>(vx, kbxi, kqs, u0, u1, u2, u3, d8, tmp[i]);
            }
        }
        return;
    }
    if constexpr (T == GGML_TYPE_Q8_0) {
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            int u0[K], u1[K];
            float d8[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const block_q8_1 * bq8 = vy_base + y_off[k] + kby;
                const int * q8 = (const int *) bq8->qs + kqs;
                u0[k] = q8[0]; u1[k] = q8[1];
                d8[k] = __low2float(bq8->ds);
            }
#pragma unroll
            for (int i = 0; i < NROWS; ++i) {
                if ((uint32_t)(row_base + i) >= nrows_x) {
                    continue;
                }
                const int kbxi = kbx_offset + i * stride_row_x + kbx;
                vec_dot_q8_0_q8_1_ptrs_preloaded<K>(vx, kbxi, kqs, u0, u1, d8, tmp[i]);
            }
        }
        return;
    }

    const block_q8_1 * y_ptrs[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        y_ptrs[k] = vy_base + y_off[k];
    }

    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (lane % (qi / vdr));
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            if ((uint32_t)(row_base + i) >= nrows_x) {
                continue;
            }
            const int kbxi = kbx_offset + i * stride_row_x + kbx;
            if constexpr (T == GGML_TYPE_Q2_K) {
                vec_dot_q2_K_q8_1_ptrs<K>(vx, y_ptrs, kbxi, kby, kqs, tmp[i]);
            } else if constexpr (T == GGML_TYPE_Q2_0) {
                vec_dot_q2_0_q8_1_ptrs<K>(vx, y_ptrs, kbxi, kby, kqs, tmp[i]);
            }
        }
    }
}


// i396a (100% lossless): Fused dual up+gate MXFP4 accumulation loading Q8_1 activations ONCE per K-block.
template <int K, int NROWS = 4>
static __device__ __forceinline__ void moe_accum_4rows_ptrs_dual_mxfp4(
        const void * GGML_CUDA_RESTRICT vx, const void * GGML_CUDA_RESTRICT vgate,
        const block_q8_1 * GGML_CUDA_RESTRICT vy_base,
        const uint32_t (&y_off)[K], const int kbx_offset, const uint32_t stride_row_x,
        const uint32_t ncols_x, const int row_base, const uint32_t nrows_x, const int lane,
        float (&tmp)[NROWS][K], float (&tmp_gate)[NROWS][K]) {
    constexpr int qk  = ggml_cuda_type_traits<GGML_TYPE_MXFP4>::qk;
    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_MXFP4>::qi;
    constexpr int vdr = VDR_MXFP4_Q8_1_MMVQ;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (lane % (qi / vdr));
        int u0[K], u1[K], u2[K], u3[K];
        float d8[K];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const block_q8_1 * bq8 = vy_base + y_off[k] + kby;
            const int * q8 = (const int *) bq8->qs + kqs;
            u0[k] = q8[0]; u1[k] = q8[4]; u2[k] = q8[1]; u3[k] = q8[5];
            d8[k] = __low2float(bq8->ds);
        }
#pragma unroll
        for (int i = 0; i < NROWS; ++i) {
            if ((uint32_t)(row_base + i) >= nrows_x) {
                continue;
            }
            const int kbxi = kbx_offset + i * stride_row_x + kbx;
            vec_dot_mxfp4_q8_1_ptrs_preloaded<K>(vx,    kbxi, kqs, u0, u1, u2, u3, d8, tmp[i]);
            vec_dot_mxfp4_q8_1_ptrs_preloaded<K>(vgate, kbxi, kqs, u0, u1, u2, u3, d8, tmp_gate[i]);
        }
    }
}

template <ggml_type type, ggml_type shared_type, bool has_gate = false>
__launch_bounds__(8 * WARP_SIZE, 2)
static __global__ void mul_mat_vec_q_moe_reuse(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride, const bool has_shared) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const uint32_t tok      = blockIdx.x;
    const uint32_t row_blk  = blockIdx.y;
    const uint32_t exp_idx  = blockIdx.z;
    const uint32_t n_exp_g  = has_shared ? (gridDim.z - 1u) : gridDim.z;
    const int row0          = (int) row_blk * QK8_1;
    const int row_base      = row0 + 4 * warp;
    const bool shared_expert = has_shared && (exp_idx == 0u);
    const uint32_t r_idx    = has_shared ? (exp_idx - 1u) : exp_idx;

    const void * GGML_CUDA_RESTRICT vx    = shared_expert ? fusion.shared_up   : vx_ptr;
    const void * GGML_CUDA_RESTRICT vgate = shared_expert ? fusion.shared_gate : fusion.gate;
    if constexpr (!has_gate) { GGML_UNUSED(vgate); }
    uint32_t tr_list[8];
    uint32_t n_hits = 0;
    int channel_x = 0;

    if (shared_expert) {
        if ((tok & 7u) != 0u) {
            return;
        }
        n_hits = (ncols_dst - tok < 8u) ? (ncols_dst - tok) : 8u;
        for (uint32_t k = 0; k < n_hits; ++k) {
            tr_list[k] = tok + k;
        }
    } else {
        const int32_t my_id = ids_ptr[tok * ids_stride + r_idx];
        if (my_id < 0) {
            float * dst_z = dst_ptr + tok * stride_col_dst + r_idx * stride_channel_dst;
            if (lane == 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if ((uint32_t)(row_base + i) < nrows_x) {
                        dst_z[row_base + i] = 0.0f;
                    }
                }
            }
            return;
        }
        uint32_t ord = 0;
        for (uint32_t t = 0; t < ncols_dst; ++t) {
            for (uint32_t r = 0; r < n_exp_g; ++r) {
                if (ids_ptr[t * ids_stride + r] == my_id) {
                    if (t < tok || (t == tok && r < r_idx)) {
                        ++ord;
                    } else if (n_hits < 8u) {
                        tr_list[n_hits] = t | (r << 16);
                        ++n_hits;
                    }
                }
            }
        }
        if ((ord & 7u) != 0u) {
            return;
        }
        channel_x = my_id;
    }

    const block_q8_1 * GGML_CUDA_RESTRICT vy_base = (const block_q8_1 *) (shared_expert && fusion.shared_vy ? fusion.shared_vy : vy_ptr);
    const uint32_t sh_stride_col_y = (shared_expert && fusion.shared_vy) ? stride_channel_y : stride_col_y;
    uint32_t y_off_all[8];
    uint32_t y_off0 = 0;
    if (n_hits > 0u) {
        const uint32_t tr0 = tr_list[0];
        if (shared_expert) {
            y_off0 = (tr0 & 0xFFFFu) * sh_stride_col_y;
        } else {
            const uint32_t cy0 = fastmodulo(tr0 >> 16, nchannels_y);
            y_off0 = (tr0 & 0xFFFFu) * stride_col_y + cy0 * stride_channel_y;
        }
    }
#pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        if (k < n_hits) {
            const uint32_t trk = tr_list[k];
            if (shared_expert) {
                y_off_all[k] = (trk & 0xFFFFu) * sh_stride_col_y;
            } else {
                const uint32_t cy = fastmodulo(trk >> 16, nchannels_y);
                y_off_all[k] = (trk & 0xFFFFu) * stride_col_y + cy * stride_channel_y;
            }
        } else {
            y_off_all[k] = y_off0;
        }
    }

    const int kbx_offset = channel_x * stride_channel_x + row_base * stride_row_x;
    auto run_k = [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        uint32_t y_off[K];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            y_off[k] = y_off_all[k];
        }
        float tmp[4][K] = {};
        float tmp_gate[has_gate ? 4 : 1][has_gate ? K : 1] = {};
        if constexpr (shared_type == type) {
            if constexpr (has_gate && type == GGML_TYPE_MXFP4) {
                moe_accum_4rows_ptrs_dual_mxfp4<K, 4>(vx, vgate, vy_base, y_off, kbx_offset, stride_row_x, ncols_x, row_base, nrows_x, lane, tmp, tmp_gate);
            } else {
                moe_accum_4rows_ptrs<type, K>(vx, vy_base, y_off, kbx_offset, stride_row_x, ncols_x, row_base, nrows_x, lane, tmp);
                if constexpr (has_gate) {
                    moe_accum_4rows_ptrs<type, K>(vgate, vy_base, y_off, kbx_offset, stride_row_x, ncols_x, row_base, nrows_x, lane, tmp_gate);
                }
            }
        } else {
            if (shared_expert) {
                const int sh_stride = ncols_x / ggml_cuda_type_traits<shared_type>::qk;
                if constexpr (has_gate && shared_type == GGML_TYPE_MXFP4) {
                    moe_accum_4rows_ptrs_dual_mxfp4<K, 4>(vx, vgate, vy_base, y_off, row_base * sh_stride, sh_stride, ncols_x, row_base, nrows_x, lane, tmp, tmp_gate);
                } else {
                    moe_accum_4rows_ptrs<shared_type, K>(vx, vy_base, y_off, row_base * sh_stride, sh_stride, ncols_x, row_base, nrows_x, lane, tmp);
                    if constexpr (has_gate) {
                        moe_accum_4rows_ptrs<shared_type, K>(vgate, vy_base, y_off, row_base * sh_stride, sh_stride, ncols_x, row_base, nrows_x, lane, tmp_gate);
                    }
                }
            } else {
                if constexpr (has_gate && type == GGML_TYPE_MXFP4) {
                    moe_accum_4rows_ptrs_dual_mxfp4<K, 4>(vx, vgate, vy_base, y_off, kbx_offset, stride_row_x, ncols_x, row_base, nrows_x, lane, tmp, tmp_gate);
                } else {
                    moe_accum_4rows_ptrs<type, K>(vx, vy_base, y_off, kbx_offset, stride_row_x, ncols_x, row_base, nrows_x, lane, tmp);
                    if constexpr (has_gate) {
                        moe_accum_4rows_ptrs<type, K>(vgate, vy_base, y_off, kbx_offset, stride_row_x, ncols_x, row_base, nrows_x, lane, tmp_gate);
                    }
                }
            }
        }
#pragma unroll
        for (int k = 0; k < K; ++k) {
            if ((uint32_t) k >= n_hits) {
                break;
            }
            const uint32_t trk = tr_list[k];
            const uint32_t tk  = trk & 0xFFFFu;
            const uint32_t rk  = trk >> 16;
            float * dst_k = shared_expert
                ? (fusion.shared_dst + tk * fusion.shared_stride_col_dst)
                : (dst_ptr + tk * stride_col_dst + rk * stride_channel_dst);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = warp_reduce_sum<WARP_SIZE>(tmp[i][k]);
                if constexpr (has_gate) {
                    const float g = warp_reduce_sum<WARP_SIZE>(tmp_gate[i][k]);
                    switch (fusion.glu_op) {
                        case GGML_GLU_OP_SWIGLU:       v *= ggml_cuda_op_silu_single(g); break;
                        case GGML_GLU_OP_GEGLU:        v *= ggml_cuda_op_gelu_single(g); break;
                        case GGML_GLU_OP_SWIGLU_OAI:   v = ggml_cuda_op_swiglu_oai_single(g, v); break;
                        case GGML_GLU_OP_SWIGLU_CLAMP: v = ggml_cuda_op_swiglu_clamp_single(g, v, fusion.glu_limit); break;
                        default:                       v = v * g; break;
                    }
                }
                if (lane == 0 && (uint32_t)(row_base + i) < nrows_x) {
                    dst_k[row_base + i] = v * fusion.out_scale;
                }
            }
        }
    };

    auto run_k_2row = [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        uint32_t y_off[K];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            y_off[k] = y_off_all[k];
        }
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int rb = row_base + rh * 2;
            const int kbx_off_h = channel_x * stride_channel_x + rb * stride_row_x;
            float tmp[2][K] = {};
            float tmp_gate[has_gate ? 2 : 1][has_gate ? K : 1] = {};
            if constexpr (shared_type == type) {
                if constexpr (has_gate && type == GGML_TYPE_MXFP4) {
                    moe_accum_4rows_ptrs_dual_mxfp4<K, 2>(vx, vgate, vy_base, y_off, kbx_off_h, stride_row_x, ncols_x, rb, nrows_x, lane, tmp, tmp_gate);
                } else {
                    moe_accum_4rows_ptrs<type, K, 2>(vx, vy_base, y_off, kbx_off_h, stride_row_x, ncols_x, rb, nrows_x, lane, tmp);
                    if constexpr (has_gate) {
                        moe_accum_4rows_ptrs<type, K, 2>(vgate, vy_base, y_off, kbx_off_h, stride_row_x, ncols_x, rb, nrows_x, lane, tmp_gate);
                    }
                }
            } else {
                if (shared_expert) {
                    const int sh_stride = ncols_x / ggml_cuda_type_traits<shared_type>::qk;
                    if constexpr (has_gate && shared_type == GGML_TYPE_MXFP4) {
                        moe_accum_4rows_ptrs_dual_mxfp4<K, 2>(vx, vgate, vy_base, y_off, rb * sh_stride, sh_stride, ncols_x, rb, nrows_x, lane, tmp, tmp_gate);
                    } else {
                        moe_accum_4rows_ptrs<shared_type, K, 2>(vx, vy_base, y_off, rb * sh_stride, sh_stride, ncols_x, rb, nrows_x, lane, tmp);
                        if constexpr (has_gate) {
                            moe_accum_4rows_ptrs<shared_type, K, 2>(vgate, vy_base, y_off, rb * sh_stride, sh_stride, ncols_x, rb, nrows_x, lane, tmp_gate);
                        }
                    }
                } else {
                    if constexpr (has_gate && type == GGML_TYPE_MXFP4) {
                        moe_accum_4rows_ptrs_dual_mxfp4<K, 2>(vx, vgate, vy_base, y_off, kbx_off_h, stride_row_x, ncols_x, rb, nrows_x, lane, tmp, tmp_gate);
                    } else {
                        moe_accum_4rows_ptrs<type, K, 2>(vx, vy_base, y_off, kbx_off_h, stride_row_x, ncols_x, rb, nrows_x, lane, tmp);
                        if constexpr (has_gate) {
                            moe_accum_4rows_ptrs<type, K, 2>(vgate, vy_base, y_off, kbx_off_h, stride_row_x, ncols_x, rb, nrows_x, lane, tmp_gate);
                        }
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < K; ++k) {
                if ((uint32_t) k >= n_hits) {
                    break;
                }
                const uint32_t trk = tr_list[k];
                const uint32_t tk  = trk & 0xFFFFu;
                const uint32_t rk  = trk >> 16;
                float * dst_k = shared_expert
                    ? (fusion.shared_dst + tk * fusion.shared_stride_col_dst)
                    : (dst_ptr + tk * stride_col_dst + rk * stride_channel_dst);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float v = warp_reduce_sum<WARP_SIZE>(tmp[i][k]);
                    if constexpr (has_gate) {
                        const float g = warp_reduce_sum<WARP_SIZE>(tmp_gate[i][k]);
                        switch (fusion.glu_op) {
                            case GGML_GLU_OP_SWIGLU:       v *= ggml_cuda_op_silu_single(g); break;
                            case GGML_GLU_OP_GEGLU:        v *= ggml_cuda_op_gelu_single(g); break;
                            case GGML_GLU_OP_SWIGLU_OAI:   v = ggml_cuda_op_swiglu_oai_single(g, v); break;
                            case GGML_GLU_OP_SWIGLU_CLAMP: v = ggml_cuda_op_swiglu_clamp_single(g, v, fusion.glu_limit); break;
                            default:                       v = v * g; break;
                        }
                    }
                    if (lane == 0 && (uint32_t)(rb + i) < nrows_x) {
                        dst_k[rb + i] = v * fusion.out_scale;
                    }
                }
            }
        }
    };

    if (n_hits == 1u) {
        run_k(std::integral_constant<int, 1>{});
    } else if (n_hits == 2u) {
        run_k(std::integral_constant<int, 2>{});
    } else if (n_hits == 3u) {
        if constexpr (has_gate) { run_k_2row(std::integral_constant<int, 3>{}); } else { run_k(std::integral_constant<int, 3>{}); }
    } else if (n_hits == 4u) {
        if constexpr (has_gate) { run_k_2row(std::integral_constant<int, 4>{}); } else { run_k(std::integral_constant<int, 4>{}); }
    } else if (n_hits == 5u) {
        run_k_2row(std::integral_constant<int, 5>{});
    } else if (n_hits == 6u) {
        run_k_2row(std::integral_constant<int, 6>{});
    } else {
        run_k_2row(std::integral_constant<int, 8>{});
    }
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, const mmvq_parameter_table_id table_id, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
                            fusion.moe_weights != nullptr;
    const bool simple_gate_only = (fusion.gate != nullptr) &&
                                  fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                                  fusion.x_scale == nullptr && fusion.gate_scale == nullptr &&
                                  fusion.moe_weights == nullptr &&
                                  (fusion.shared_up == nullptr || fusion.shared_gate != nullptr);

    // i379 (100% lossless): Extend token-reusing mul_mat_vec_q_moe_reuse to fused up+gate+glu (simple_gate_only)
    // so multi-token batches (n_tok=2..8) read each hot VRAM expert's up+gate MXFP4 weights ONCE instead of K times!
    if constexpr (type == GGML_TYPE_Q2_0 || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_MXFP4) {
        if ((!has_fusion || simple_gate_only) && ncols_dst >= 2 && ncols_dst <= 16 && warp_size == QK8_1 && nchannels_dst >= 1) {
            const bool has_shared = (fusion.shared_up != nullptr);
            const bool sh_same = !has_shared ||
                (!fusion.shared_q2_k && !fusion.shared_q3_k && !fusion.shared_q4_k &&
                 !fusion.shared_q5_k && !fusion.shared_q6_k && !fusion.shared_q8_0);
            const bool sh_ok = sh_same || fusion.shared_q2_k || fusion.shared_q3_k || fusion.shared_q4_k || fusion.shared_q5_k || fusion.shared_q8_0;
            if (sh_ok) {
                const dim3 grid(ncols_dst, (nrows_x + QK8_1 - 1) / QK8_1, nchannels_dst + (has_shared ? 1 : 0));
                const dim3 block(WARP_SIZE, 8, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                auto launch_reuse = [&](auto gate_tag) {
                    constexpr bool HG = decltype(gate_tag)::value;
                    if (sh_same) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_reuse<type, type, HG>, lp,
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            ncols_dst, ids_stride, has_shared);
                    } else if (fusion.shared_q2_k) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_reuse<type, GGML_TYPE_Q2_K, HG>, lp,
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            ncols_dst, ids_stride, has_shared);
                    } else if (fusion.shared_q3_k) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_reuse<type, GGML_TYPE_Q3_K, HG>, lp,
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            ncols_dst, ids_stride, has_shared);
                    } else if (fusion.shared_q4_k) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_reuse<type, GGML_TYPE_Q4_K, HG>, lp,
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            ncols_dst, ids_stride, has_shared);
                    } else if (fusion.shared_q5_k) {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_reuse<type, GGML_TYPE_Q5_K, HG>, lp,
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            ncols_dst, ids_stride, has_shared);
                    } else {
                        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_reuse<type, GGML_TYPE_Q8_0, HG>, lp,
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                            stride_row_x, stride_col_y, stride_col_dst,
                            stride_channel_x, stride_channel_y, stride_channel_dst,
                            ncols_dst, ids_stride, has_shared);
                    }
                };
                if (simple_gate_only) {
                    launch_reuse(std::true_type{});
                } else {
                    launch_reuse(std::false_type{});
                }
                return;
            }
        }
    }

    const auto launch_rpb = [&](auto rpb_tag) {
        constexpr int rows_per_block = decltype(rpb_tag)::value;
        const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
        const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
        const dim3 block_dims(warp_size, ncols_dst);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride);
        } else {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride);
        }
    };

    launch_rpb(std::integral_constant<int, 2>{});
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                (GGML_CUDA_CC_IS_RDNA(cc) && !GGML_CUDA_CC_IS_RDNA4(cc))) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, table_id, stream);
        return;
    }

    const auto prepare_multi = [&](int ncols_c, int small_k_c, bool halve_iters_c,
                                   ggml_cuda_mm_fusion_args_device & fusion_launch, dim3 & block_nums) {
        if (fusion_launch.multi_n > 1) {
            const int nwarps = calc_nwarps(type, ncols_c, table_id, small_k_c, halve_iters_c);
            const int rpb    = calc_rows_per_block(type, ncols_c, table_id, small_k_c, nwarps);
            uint32_t total_blocks = 0;
            for (int k = 0; k < fusion_launch.multi_n; ++k) {
                fusion_launch.multi_block_off[k] = total_blocks;
                total_blocks += (fusion_launch.multi_nrows[k] + rpb - 1) / rpb;
            }
            fusion_launch.multi_block_off[fusion_launch.multi_n] = total_blocks;
            block_nums.x = total_blocks;
        }
    };

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr int  c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, 0, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, 0, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                      nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                prepare_multi(c_ncols_dst, c_small_k, c_halve_iters, fusion_launch, dims.first);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            const bool has_fusion_non_bias = fusion.gate != nullptr || fusion.gate_bias != nullptr ||
                                             fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
                                             fusion.moe_weights != nullptr;
            const bool has_fusion_any = has_fusion_non_bias || fusion.x_bias != nullptr;
            const bool allow_small_k_fast = (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_RDNA4);
            const bool use_halfwarp_4w = allow_small_k_fast &&
                                         !has_fusion_any && !fusion.shared_q2_k && !fusion.shared_q3_k && !fusion.shared_q4_k && !fusion.shared_q5_k && !fusion.shared_q6_k && !fusion.shared_q8_0 &&
                                         (qi/vdr) <= (warp_size/2) &&
                                         blocks_per_row_x <= (warp_size/2) / (qi/vdr) &&
                                         should_use_small_k(c_ncols_dst);
            const bool rdna4_large_k_fullwarp = (table_id == MMVQ_PARAMETERS_RDNA4 &&
                                                 (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q2_0 || type == GGML_TYPE_MXFP4) &&
                                                 (nrows_x * nchannels_dst >= 1024 || (type == GGML_TYPE_Q3_K && nrows_x * nchannels_dst >= 512)));
            const bool use_fullwarp_4w = allow_small_k_fast &&
                                         !has_fusion_non_bias &&
                                         (qi/vdr) <= warp_size &&
                                         (blocks_per_row_x <= 2 * blocks_per_iter_1warp || rdna4_large_k_fullwarp) &&
                                         (!fusion.shared_q2_k || (int)(ncols_x / QK_K) <= 4 * (int)(warp_size / (QI2_K / VDR_Q2_K_Q8_1_MMVQ))) &&
                                         (!fusion.shared_q3_k || (int)(ncols_x / QK_K) <= 4 * (int)(warp_size / (QI3_K / VDR_Q3_K_Q8_1_MMVQ))) &&
                                         (!fusion.shared_q4_k || blocks_per_row_x <= 4 * (int)(warp_size / (QI4_K / VDR_Q4_K_Q8_1_MMVQ))) &&
                                         (!fusion.shared_q5_k || blocks_per_row_x <= 4 * (int)(warp_size / (QI5_K / VDR_Q5_K_Q8_1_MMVQ))) &&
                                         (!fusion.shared_q6_k || blocks_per_row_x <= 4 * (int)(warp_size / (QI6_K / VDR_Q6_K_Q8_1_MMVQ))) &&
                                         (should_use_small_k(c_ncols_dst) || rdna4_large_k_fullwarp);
            const bool use_tiny_k = allow_small_k_fast &&
                                    blocks_per_row_x <= blocks_per_iter_1warp &&
                                    should_use_small_k(c_ncols_dst);
            const bool use_2warp_k = allow_small_k_fast &&
                                     blocks_per_row_x <= 2 * blocks_per_iter_1warp &&
                                     should_use_small_k(c_ncols_dst);
            if (use_halfwarp_4w) {
                launch(std::integral_constant<int, 4>{}, std::false_type{});
            } else if (use_fullwarp_4w) {
                launch(std::integral_constant<int, 5>{}, std::false_type{});
            } else if (use_tiny_k) {
                launch(std::integral_constant<int, 2>{}, std::false_type{});
            } else if (use_2warp_k) {
                launch(std::integral_constant<int, 3>{}, std::false_type{});
            } else if (should_use_small_k(c_ncols_dst)) {
                launch(std::integral_constant<int, 1>{}, std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::integral_constant<int, 0>{}, std::true_type{});
            } else {
                launch(std::integral_constant<int, 0>{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            ggml_cuda_mm_fusion_args_device fusion_launch = fusion;
            prepare_multi(c_ncols_dst, 0, false, fusion_launch, dims.first);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion_launch, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
// Single-launch deterministic Split-K Q8_0 GEMV for small-nrows, large-ncols matrices (e.g. [16384, 24], nt=1..8).
// Loads each block_q8_0 weight ONCE across all c_ncols_dst tokens while saturating all SMs/CUs.
template <int c_ncols_dst>
static __global__ void mul_mat_vec_q8_0_splitk(
        const block_q8_0 * __restrict__ x,
        const block_q8_1 * __restrict__ y,
        float * __restrict__            dst,
        float * __restrict__            partials,
        uint32_t * __restrict__         counters,
        const int64_t                   n_blocks,
        const int64_t                   stride_row_x,
        const int64_t                   stride_col_y,
        const int64_t                   stride_col_dst,
        const int                       split_k) {
    constexpr int BLOCK = 128;
    const int row = blockIdx.x;
    const int sk  = blockIdx.y;
    const int tid = threadIdx.x;

    const int64_t c0 = ((int64_t) sk * n_blocks) / split_k;
    const int64_t c1 = ((int64_t) (sk + 1) * n_blocks) / split_k;
    const block_q8_0 * x_row = x + (size_t) row * stride_row_x;

    const int sub = tid & 3;
    const int j0  = sub * 2;
    const int j1  = j0 + 1;

    float acc[c_ncols_dst];
#pragma unroll
    for (int t = 0; t < c_ncols_dst; ++t) {
        acc[t] = 0.0f;
    }

    for (int64_t b = c0 + (tid >> 2); b < c1; b += (BLOCK >> 2)) {
        const block_q8_0 * bx = x_row + b;
        const float dx = __half2float(bx->d);
        const int v0 = get_int_b2(bx->qs, j0);
        const int v1 = get_int_b2(bx->qs, j1);
#pragma unroll
        for (int t = 0; t < c_ncols_dst; ++t) {
            const block_q8_1 * by = y + (size_t) t * stride_col_y + b;
            const int u0 = get_int_b4(by->qs, j0);
            const int u1 = get_int_b4(by->qs, j1);
            const int sumi = ggml_cuda_dp4a(v0, u0, ggml_cuda_dp4a(v1, u1, 0));
            acc[t] += (float) sumi * (dx * __low2float(by->ds));
        }
    }

    __shared__ float s_sum[BLOCK / WARP_SIZE][c_ncols_dst];
    __shared__ int   s_is_last;
    const int warp = tid / WARP_SIZE;
    const int lane = tid & (WARP_SIZE - 1);
#pragma unroll
    for (int t = 0; t < c_ncols_dst; ++t) {
        const float ws = warp_reduce_sum<WARP_SIZE>(acc[t]);
        if (lane == 0) {
            s_sum[warp][t] = ws;
        }
    }
    __syncthreads();

    if (tid < c_ncols_dst) {
        float bsum = 0.0f;
#pragma unroll
        for (int w = 0; w < BLOCK / WARP_SIZE; ++w) {
            bsum += s_sum[w][tid];
        }
        atomicExch((uint32_t *) &partials[(row * split_k + sk) * c_ncols_dst + tid], __float_as_uint(bsum));
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t done = atomicAdd(&counters[row], 1u) + 1u;
        s_is_last = (done == (uint32_t) split_k) ? 1 : 0;
        if (s_is_last) {
            atomicExch(&counters[row], 0u);
            __threadfence();
        }
    }
    __syncthreads();

    if (s_is_last && tid < c_ncols_dst) {
        float total = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            total += __uint_as_float(atomicAdd((uint32_t *) &partials[(row * split_k + s) * c_ncols_dst + tid], 0u));
        }
        dst[(size_t) tid * stride_col_dst + row] = total;
    }
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

extern const void * ggml_cuda_lookup_q1_0_shortlist(const void * exact_data, int device, int64_t ne0, int64_t ne1);

template <int K_PER_BLK>
static __global__ void lm_head_q1_0_stage1_topk(
        const void * __restrict__ vx_q1,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst_d,
        int32_t * __restrict__ shortlist_ids,
        const int ncols_x,
        const int nrows_x) {
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..7
    const int blocks_per_row = ncols_x / QK1_0;
    constexpr int qi = QI1_0;
    constexpr int vdr = VDR_Q1_0_Q8_1_MMVQ;
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;

    float   top_v[K_PER_BLK];
    int32_t top_i[K_PER_BLK];
#pragma unroll
    for (int k = 0; k < K_PER_BLK; ++k) {
        top_v[k] = -1e30f;
        top_i[k] = -1;
    }

    const int stride = gridDim.x * 8;
    for (int row = (int) blockIdx.x * 8 + warp; row < nrows_x; row += stride) {
        float acc = 0.0f;
        const int row_kbx = row * blocks_per_row;
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
            const int kby = kbx * (QK1_0 / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            acc += vec_dot_q1_0_q8_1(vx_q1, &vy[kby], row_kbx + kbx, kqs);
        }
        acc = warp_reduce_sum<WARP_SIZE>(acc);
        if (lane == 0) {
            dst_d[row] = -1e30f;
            if (acc > top_v[K_PER_BLK - 1]) {
                top_v[K_PER_BLK - 1] = acc;
                top_i[K_PER_BLK - 1] = row;
#pragma unroll
                for (int k = K_PER_BLK - 1; k > 0; --k) {
                    if (top_v[k] > top_v[k - 1]) {
                        const float tv = top_v[k - 1]; top_v[k - 1] = top_v[k]; top_v[k] = tv;
                        const int32_t ti = top_i[k - 1]; top_i[k - 1] = top_i[k]; top_i[k] = ti;
                    }
                }
            }
        }
    }

    __shared__ float   s_v[8 * K_PER_BLK];
    __shared__ int32_t s_i[8 * K_PER_BLK];
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < K_PER_BLK; ++k) {
            s_v[warp * K_PER_BLK + k] = top_v[k];
            s_i[warp * K_PER_BLK + k] = top_i[k];
        }
    }
    __syncthreads();

    if (warp == 0) {
        constexpr int NCAND = 8 * K_PER_BLK;
        float my_v = (lane < NCAND) ? s_v[lane] : -1e30f;
        int32_t my_i = (lane < NCAND) ? s_i[lane] : -1;
#pragma unroll
        for (int k = 0; k < K_PER_BLK; ++k) {
            const float max_v = warp_reduce_max<WARP_SIZE>(my_v);
            const bool is_max = (my_v == max_v && my_i >= 0);
            const unsigned int mask = (unsigned int) ggml_cuda_ballot(is_max);
            const int win_lane = mask ? (__ffs(mask) - 1) : 0;
            const int32_t win_id = ggml_cuda_shfl(my_i, win_lane, WARP_SIZE);
            if (lane == 0) {
                shortlist_ids[blockIdx.x * K_PER_BLK + k] = win_id;
            }
            if (lane == win_lane) {
                my_v = -1e30f;
                my_i = -1;
            }
        }
    }
}

template <ggml_type type>
static __global__ void lm_head_exact_stage2(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ shortlist_ids,
        float * __restrict__ dst_d,
        const int ncols_x,
        const int nrows_x,
        const int stride_row_x) {
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..3
    const int row  = shortlist_ids[blockIdx.x * 4 + warp];
    if (row < 0 || row >= nrows_x) {
        return;
    }
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    const int blocks_per_row = ncols_x / qk;
    const int row_kbx = row * stride_row_x;
    float acc = 0.0f;
    for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (lane % (qi / vdr));
        acc += vec_dot_q_cuda(vx, &vy[kby], row_kbx + kbx, kqs);
    }
    acc = warp_reduce_sum<WARP_SIZE>(acc);
    if (lane == 0) {
        dst_d[row] = acc;
    }
}

// 32-row/CTA grouped MUL_MAT (ncols_dst = 1..8, nchannels_dst > 1) with inline Q8_1 cache output
template <ggml_type type, bool wht32 = false, bool multi_tok = false>
__launch_bounds__(8 * WARP_SIZE, 2)
static __global__ void mul_mat_vec_q_grp_q8_1(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst_ptr,
        block_q8_1 * __restrict__ q8_dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint32_t nchannels_dst) {
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const uint32_t row_blk = blockIdx.x;
    const uint32_t ch      = blockIdx.y;
    const int row0         = (int) row_blk * QK8_1;

    const block_q8_1 * y_ch = vy + (size_t) ch * stride_channel_y;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    const int blocks_per_row_x = ncols_x / qk;
    const int kbx_offset = (int) (ch * stride_channel_x + (row0 + 4 * warp) * stride_row_x);

    if constexpr (!multi_tok) {
        const block_q8_1 * y = y_ch;
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (lane % (qi / vdr));
            const block_q8_1 * bq8_1 = &y[kby];
            if constexpr (type == GGML_TYPE_Q4_K) {
                const int bq8_offset = QR4_K * ((kqs / 2) / (QI8_1 / 2));
                const int q8_off = (kqs / 2) % 4;
                int u[2 * QR4_K];
                float d8[QR4_K], m8[QR4_K];
#pragma unroll
                for (int ii = 0; ii < QR4_K; ++ii) {
                    const block_q8_1 * bq8i = bq8_1 + bq8_offset + ii;
                    d8[ii] = __low2float(bq8i->ds);
                    const int * q8 = (const int *) bq8i->qs + q8_off;
                    const int u0 = q8[0], u1 = q8[4];
                    u[2 * ii + 0] = u0; u[2 * ii + 1] = u1;
                    m8[ii] = d8[ii] * (float) ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    tmp[i] += vec_dot_q4_K_q8_1_preloaded(vx, kbx_offset + i * stride_row_x + kbx, kqs, u, d8, m8);
                }
            } else if constexpr (type == GGML_TYPE_Q3_K) {
                const int bq8_offset = QR3_K * (kqs / (QI3_K/2));
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q3_K_Q8_1_MMVQ * QR3_K];
                float d8[QR3_K];
                int m3[QR3_K];
#pragma unroll
                for (int ii = 0; ii < QR3_K; ++ii) {
                    int sum_m3 = 0;
#pragma unroll
                    for (int jj = 0; jj < VDR_Q3_K_Q8_1_MMVQ; ++jj) {
                        const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                        u[VDR_Q3_K_Q8_1_MMVQ * ii + jj] = uval;
                        sum_m3 = ggml_cuda_dp4a(0xFCFCFCFC, uval, sum_m3);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                    m3[ii] = sum_m3;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    tmp[i] += vec_dot_q3_K_q8_1_preloaded_m3(vx, kbx_offset + i * stride_row_x + kbx, kqs, u, d8, m3);
                }
            } else if constexpr (type == GGML_TYPE_Q2_K) {
                const int bq8_offset = QR2_K * (kqs / QI8_1);
                const int iqs8 = kqs % QI8_1;
                int u[VDR_Q2_K_Q8_1_MMVQ * QR2_K];
                float d8[QR2_K], m8[QR2_K];
#pragma unroll
                for (int ii = 0; ii < QR2_K; ++ii) {
                    int sumi_m = 0;
#pragma unroll
                    for (int jj = 0; jj < VDR_Q2_K_Q8_1_MMVQ; ++jj) {
                        const int uval = get_int_b4(bq8_1[bq8_offset + ii].qs, iqs8 + jj);
                        u[VDR_Q2_K_Q8_1_MMVQ * ii + jj] = uval;
                        sumi_m = ggml_cuda_dp4a(0x01010101, uval, sumi_m);
                    }
                    d8[ii] = __low2float(bq8_1[bq8_offset + ii].ds);
                    m8[ii] = d8[ii] * (float) sumi_m;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    tmp[i] += vec_dot_q2_K_q8_1_preloaded(vx, kbx_offset + i * stride_row_x + kbx, kqs, u, d8, m8);
                }
            } else {
                constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    tmp[i] += vec_dot_q_cuda(vx, bq8_1, kbx_offset + i * stride_row_x + kbx, kqs);
                }
            }
        }

        __shared__ float s_out[QK8_1];
        float * dst = dst_ptr + (size_t) ch * stride_channel_dst;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = warp_reduce_sum<WARP_SIZE>(tmp[i]);
            if (lane == 0) {
                dst[row0 + 4 * warp + i] = v;
                s_out[4 * warp + i] = v;
            }
        }
        __syncthreads();
        if (warp == 0) {
            float v = s_out[lane];
            if constexpr (wht32) {
                v = wht32_warp(v);
            }
            const float amax = warp_reduce_max<QK8_1>(fabsf(v));
            const float d = amax / 127.0f;
            const int q = (d > 0.0f) ? (int) lrintf(v / d) : 0;
            const float qsum = warp_reduce_sum<QK8_1>((float) q) * d;
            block_q8_1 * bq = q8_dst + (size_t) ch * (nrows_x / QK8_1) + row_blk;
            bq->qs[lane] = (int8_t) q;
            if (lane == 0) {
                bq->ds = make_half2(__float2half(d), __float2half(qsum));
            }
        }
    } else {
        // i266: Single-pass ncols_dst <= 8 grouped wo_a projection (K=2,4 or 2-row half-pass K=8) + Q5_K/Q6_K/Q8_0 _ptrs
        __shared__ float s_out[8][QK8_1];
        float * dst_ch = dst_ptr + (size_t) ch * stride_channel_dst;
        const block_q8_1 * y_ptrs_all[8];
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t tj = (j < ncols_dst) ? j : 0u;
            y_ptrs_all[j] = y_ch + (size_t) tj * stride_col_y;
        }

        auto accum_rows = [&](auto k_tag, auto nrows_tag, int kbx_off, float (&tmp)[decltype(nrows_tag)::value][decltype(k_tag)::value]) {
            constexpr int K = decltype(k_tag)::value;
            constexpr int R = decltype(nrows_tag)::value;
            const block_q8_1 * y_ptrs[K];
#pragma unroll
            for (int j = 0; j < K; ++j) {
                y_ptrs[j] = y_ptrs_all[j];
            }
            for (int kbx = lane / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk / QK8_1);
                const int kqs = vdr * (lane % (qi / vdr));
                if constexpr (type == GGML_TYPE_Q2_0) {
#pragma unroll
                    for (int i = 0; i < R; ++i) { vec_dot_q2_0_q8_1_ptrs<K>(vx, y_ptrs, kbx_off + i * stride_row_x + kbx, kby, kqs, tmp[i]); }
                } else if constexpr (type == GGML_TYPE_Q2_K) {
#pragma unroll
                    for (int i = 0; i < R; ++i) { vec_dot_q2_K_q8_1_ptrs<K>(vx, y_ptrs, kbx_off + i * stride_row_x + kbx, kby, kqs, tmp[i]); }
                } else if constexpr (type == GGML_TYPE_Q3_K) {
                    const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
                    const int iqs8 = kqs % QI8_1;
                    int u[QR3_K * VDR_Q3_K_Q8_1_MMVQ][K];
                    half2 d8_01[K], d8_23[K];
#pragma unroll
                    for (int j = 0; j < K; ++j) {
                        const block_q8_1 * bq8_1 = y_ptrs[j] + kby + bq8_offset;
#pragma unroll
                        for (int ii = 0; ii < QR3_K; ++ii) {
                            u[2 * ii + 0][j] = get_int_b4(bq8_1[ii].qs, iqs8 + 0);
                            u[2 * ii + 1][j] = get_int_b4(bq8_1[ii].qs, iqs8 + 1);
                        }
                        d8_01[j] = make_half2(__low2half(bq8_1[0].ds), __low2half(bq8_1[1].ds));
                        d8_23[j] = make_half2(__low2half(bq8_1[2].ds), __low2half(bq8_1[3].ds));
                    }
#pragma unroll
                    for (int i = 0; i < R; ++i) { vec_dot_q3_K_q8_1_ptrs_preloaded<K>(vx, kbx_off + i * stride_row_x + kbx, kqs, u, d8_01, d8_23, tmp[i]); }
                } else if constexpr (type == GGML_TYPE_Q4_K) {
                    const int bq8_offset = QR4_K * ((kqs / 2) / (QI8_1 / 2));
                    const int q8_off     = (kqs / 2) % 4;
                    int u0[QR4_K][K], u1[QR4_K][K];
                    half2 d8_pk[K];
#pragma unroll
                    for (int j = 0; j < K; ++j) {
                        const block_q8_1 * bq8_1 = y_ptrs[j] + kby + bq8_offset;
#pragma unroll
                        for (int ii = 0; ii < QR4_K; ++ii) {
                            const int * q8 = (const int *) bq8_1[ii].qs + q8_off;
                            u0[ii][j] = q8[0];
                            u1[ii][j] = q8[4];
                        }
                        d8_pk[j] = make_half2(__low2half(bq8_1[0].ds), __low2half(bq8_1[1].ds));
                    }
#pragma unroll
                    for (int i = 0; i < R; ++i) { vec_dot_q4_K_q8_1_ptrs_preloaded<K>(vx, kbx_off + i * stride_row_x + kbx, kqs, u0, u1, d8_pk, tmp[i]); }
                } else if constexpr (type == GGML_TYPE_Q5_K) {
#pragma unroll
                    for (int i = 0; i < R; ++i) { vec_dot_q5_K_q8_1_ptrs<K>(vx, y_ptrs, kbx_off + i * stride_row_x + kbx, kby, kqs, tmp[i]); }
                } else if constexpr (type == GGML_TYPE_Q6_K) {
#pragma unroll
                    for (int i = 0; i < R; ++i) { vec_dot_q6_K_q8_1_ptrs<K>(vx, y_ptrs, kbx_off + i * stride_row_x + kbx, kby, kqs, tmp[i]); }
                } else if constexpr (type == GGML_TYPE_Q8_0) {
                    int u0[K], u1[K];
                    float d8[K];
#pragma unroll
                    for (int j = 0; j < K; ++j) {
                        const block_q8_1 * bq8 = y_ptrs[j] + kby;
                        const int * q8 = (const int *) bq8->qs + kqs;
                        u0[j] = q8[0]; u1[j] = q8[1];
                        d8[j] = __low2float(bq8->ds);
                    }
#pragma unroll
                    for (int i = 0; i < R; ++i) { vec_dot_q8_0_q8_1_ptrs_preloaded<K>(vx, kbx_off + i * stride_row_x + kbx, kqs, u0, u1, d8, tmp[i]); }
                } else {
                    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
#pragma unroll
                    for (int i = 0; i < R; ++i) {
#pragma unroll
                        for (int j = 0; j < K; ++j) {
                            if ((uint32_t) j < ncols_dst) {
                                tmp[i][j] += vec_dot_q_cuda(vx, y_ptrs[j] + kby, kbx_off + i * stride_row_x + kbx, kqs);
                            }
                        }
                    }
                }
            }
        };

        auto run_k = [&](auto k_tag) {
            constexpr int K = decltype(k_tag)::value;
            float tmp[4][K] = {};
            accum_rows(k_tag, std::integral_constant<int, 4>{}, kbx_offset, tmp);
#pragma unroll
            for (int j = 0; j < K; ++j) {
                if ((uint32_t) j >= ncols_dst) { break; }
                float * dst_t = dst_ch + (size_t) j * stride_col_dst;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = warp_reduce_sum<WARP_SIZE>(tmp[i][j]);
                    if (lane == 0) {
                        dst_t[row0 + 4 * warp + i] = v;
                        s_out[j][4 * warp + i] = v;
                    }
                }
            }
        };

        auto run_k_2row = [&](auto k_tag) {
            constexpr int K = decltype(k_tag)::value;
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const int row_local = 4 * warp + rh * 2;
                const int kbx_off_h = (int) (ch * stride_channel_x + (row0 + row_local) * stride_row_x);
                float tmp[2][K] = {};
                accum_rows(std::integral_constant<int, K>{}, std::integral_constant<int, 2>{}, kbx_off_h, tmp);
#pragma unroll
                for (int j = 0; j < K; ++j) {
                    if ((uint32_t) j >= ncols_dst) { break; }
                    float * dst_t = dst_ch + (size_t) j * stride_col_dst;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float v = warp_reduce_sum<WARP_SIZE>(tmp[i][j]);
                        if (lane == 0) {
                            dst_t[row0 + row_local + i] = v;
                            s_out[j][row_local + i] = v;
                        }
                    }
                }
            }
        };

        if (ncols_dst <= 2u) {
            run_k(std::integral_constant<int, 2>{});
        } else if (ncols_dst == 3u) {
            run_k(std::integral_constant<int, 3>{});
        } else if (ncols_dst == 4u) {
            run_k(std::integral_constant<int, 4>{});
        } else if (ncols_dst == 5u) {
            run_k_2row(std::integral_constant<int, 5>{});
        } else if (ncols_dst == 6u) {
            run_k_2row(std::integral_constant<int, 6>{});
        } else {
            run_k_2row(std::integral_constant<int, 8>{});
        }

        __syncthreads();
        if ((uint32_t) warp < ncols_dst) {
            float v = s_out[warp][lane];
            if constexpr (wht32) {
                v = wht32_warp(v);
            }
            const float amax = warp_reduce_max<QK8_1>(fabsf(v));
            const float d = amax / 127.0f;
            const int q = (d > 0.0f) ? (int) lrintf(v / d) : 0;
            const float qsum = warp_reduce_sum<QK8_1>((float) q) * d;
            // Transposed (t, ch, row_blk) layout matches downstream PERMUTE(0,2,1,3)->CONT->MUL_MAT
            block_q8_1 * bq = q8_dst + ((size_t) warp * nchannels_dst + ch) * (nrows_x / QK8_1) + row_blk;
            bq->qs[lane] = (int8_t) q;
            if (lane == 0) {
                bq->ds = make_half2(__float2half(d), __float2half(qsum));
            }
        }
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || (dst->ne[1] >= 1 && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE));
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            const bool mixed_q2_k  = ((src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K) && fusion->shared_up->type == GGML_TYPE_Q2_K);
            const bool mixed_q3_k  = ((src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q4_K) && fusion->shared_up->type == GGML_TYPE_Q3_K);
            const bool mixed_q3_q4 = ((src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K) && fusion->shared_up->type == GGML_TYPE_Q4_K);
            const bool mixed_q5_k  = ((src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K) &&
                                      fusion->shared_up->type == GGML_TYPE_Q5_K);
            const bool mixed_q6_k  = ((src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K) &&
                                      fusion->shared_up->type == GGML_TYPE_Q6_K);
            const bool mixed_q8_0  = ((src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_MXFP4) &&
                                      fusion->shared_up->type == GGML_TYPE_Q8_0);
            GGML_ASSERT(ids && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne03 == 1 && ne13 == 1);
            GGML_ASSERT((fusion->shared_up->type == src0->type || mixed_q2_k || mixed_q3_k || mixed_q3_q4 || mixed_q5_k || mixed_q6_k || mixed_q8_0) && ggml_is_contiguous(fusion->shared_up));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT((mixed_q2_k || mixed_q3_k || mixed_q3_q4 || mixed_q5_k || mixed_q6_k || mixed_q8_0 || fusion->shared_up->nb[1] == nb01) && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            if (fusion->gate) {
                GGML_ASSERT(fusion->shared_gate && ne11 == 1);
                GGML_ASSERT(fusion->shared_gate->type == fusion->shared_up->type && ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
                GGML_ASSERT(ggml_is_contiguous(fusion->shared_gate));
                fusion_local.shared_gate = fusion->shared_gate->data;
            } else {
                GGML_ASSERT(fusion->shared_src1 && ne2 >= 1 && ne2 <= MMVQ_MAX_BATCH_SIZE && fusion->shared_src1->type == src1->type);
                GGML_ASSERT(fusion->shared_src1->ne[0] == ne10 && fusion->shared_src1->ne[1] == ne2 && fusion->shared_src1->ne[2] == 1 && fusion->shared_src1->ne[3] == 1);
            }
            fusion_local.shared_up  = fusion->shared_up->data;
            fusion_local.shared_dst = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
            fusion_local.shared_q2_k = mixed_q2_k;
            fusion_local.shared_q3_k = mixed_q3_k;
            fusion_local.shared_q4_k = mixed_q3_q4;
            fusion_local.shared_q5_k = mixed_q5_k;
            fusion_local.shared_q6_k = mixed_q6_k;
            fusion_local.shared_q8_0 = mixed_q8_0;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            GGML_ASSERT( ids || (dst->ne[1] == 1 || ggml_are_same_stride(fusion->x_bias, dst)));
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            GGML_ASSERT( ids || (dst->ne[1] == 1 || ggml_are_same_stride(fusion->gate_bias, dst)));
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        fusion_local.out_scale = fusion->out_scale;
        if (fusion->row_bias_table) {
            GGML_ASSERT(!ids && fusion->row_bias_idxs != nullptr);
            GGML_ASSERT(fusion->row_bias_table->type == GGML_TYPE_F32 && fusion->row_bias_table->nb[0] == sizeof(float));
            GGML_ASSERT(fusion->row_bias_table->ne[0] == ne01 && fusion->row_bias_table->ne[2] == 1 && fusion->row_bias_table->ne[3] == 1);
            GGML_ASSERT(fusion->row_bias_idxs->type == GGML_TYPE_I32 && ggml_is_contiguous(fusion->row_bias_idxs));
            GGML_ASSERT(fusion->row_bias_idxs->ne[0] == dst->ne[1] && fusion->row_bias_idxs->ne[1] == 1 && fusion->row_bias_idxs->ne[2] == 1 && fusion->row_bias_idxs->ne[3] == 1);
            fusion_local.row_bias_table  = (const float *)   fusion->row_bias_table->data;
            fusion_local.row_bias_idxs   = (const int32_t *) fusion->row_bias_idxs->data;
            fusion_local.row_bias_stride = (uint32_t) (fusion->row_bias_table->nb[1] / sizeof(float));
        }
        if (fusion->multi_n > 1) {
            GGML_ASSERT(!ids && dst->ne[1] >= 1 && dst->ne[1] <= MMVQ_MAX_BATCH_SIZE && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1);
            GGML_ASSERT(!fusion->gate && !fusion->x_bias && !fusion->gate_bias &&
                        !fusion->x_scale && !fusion->gate_scale && !fusion->shared_up);
            GGML_ASSERT(fusion->multi_n <= ggml_cuda_mm_fusion_args_device::GGML_CUDA_MM_MULTI_MAX);
            fusion_local.multi_n = fusion->multi_n;
            for (int k = 0; k < fusion->multi_n; ++k) {
                const ggml_tensor * mk_src0 = fusion->multi_src0[k];
                ggml_tensor *       mk_dst  = fusion->multi_dst[k];
                GGML_ASSERT(mk_src0 && mk_dst);
                GGML_ASSERT(mk_src0->type == src0->type && mk_src0->ne[0] == ne00 && mk_src0->nb[1] == nb01);
                GGML_ASSERT(mk_src0->ne[2] == 1 && mk_src0->ne[3] == 1 && mk_dst->type == GGML_TYPE_F32);
                GGML_ASSERT(mk_dst->ne[0] == mk_src0->ne[1] && mk_dst->ne[1] == dst->ne[1] && mk_dst->ne[2] == 1 && mk_dst->ne[3] == 1 && ggml_is_contiguous(mk_dst));
                fusion_local.multi_vx[k]    = mk_src0->data;
                fusion_local.multi_dst[k]   = (float *) mk_dst->data;
                fusion_local.multi_nrows[k] = (uint32_t) mk_src0->ne[1];
                if (fusion->multi_row_bias_table[k]) {
                    const ggml_tensor * bt = fusion->multi_row_bias_table[k];
                    const ggml_tensor * bi = fusion->multi_row_bias_idxs[k];
                    GGML_ASSERT(bi != nullptr && bt->type == GGML_TYPE_F32 && bt->nb[0] == sizeof(float));
                    GGML_ASSERT(bt->ne[0] == mk_src0->ne[1] && bt->ne[2] == 1 && bt->ne[3] == 1);
                    GGML_ASSERT(bi->type == GGML_TYPE_I32 && ggml_is_contiguous(bi));
                    GGML_ASSERT(bi->ne[0] == dst->ne[1] && bi->ne[1] == 1 && bi->ne[2] == 1 && bi->ne[3] == 1);
                    fusion_local.multi_row_bias_table[k]  = (const float *)   bt->data;
                    fusion_local.multi_row_bias_idxs[k]   = (const int32_t *) bi->data;
                    fusion_local.multi_row_bias_stride[k] = (uint32_t) (bt->nb[1] / sizeof(float));
                }
            }
        }
        if (fusion->moe_weights) {
            GGML_ASSERT(ids && !fusion->gate && !fusion->x_bias && !fusion->gate_bias &&
                        !fusion->x_scale && !fusion->gate_scale && !fusion->shared_up);
            GGML_ASSERT(ne1 == 1 && ne2 == 1 && ne3 == 1 && ne03 == 1 && ne13 == 1 && ne12 == 1);
            GGML_ASSERT(fusion->moe_weights->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->moe_weights));
            GGML_ASSERT(fusion->moe_weights->ne[0] == 1 && fusion->moe_weights->ne[1] == ids->ne[0] && fusion->moe_weights->ne[2] == 1);
            fusion_local.moe_weights   = (const float *) fusion->moe_weights->data;
            fusion_local.moe_n_experts = (uint32_t) fusion->moe_weights->ne[1];
            if (fusion->moe_expert_scale) {
                GGML_ASSERT(fusion->moe_expert_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->moe_expert_scale));
                GGML_ASSERT(ggml_are_same_shape(fusion->moe_expert_scale, fusion->moe_weights));
                fusion_local.moe_expert_scale = (const float *) fusion->moe_expert_scale->data;
            }
        }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = (ne10 % QK_K == 0) ? ne10 : GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_1_nbytes = (size_t) ne13 * ne12 * ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1;
    const int64_t s11_src     = src1->nb[1] / ts_src1;
    const int64_t s12_src     = src1->nb[2] / ts_src1;
    const int64_t s13_src     = src1->nb[3] / ts_src1;

    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char * src1_q8_1_ptr = nullptr;
    int src1_cache_slot = -1;
    const bool want_wht32 = ggml_tensor_is_wht32(src0);
    {
        int hit_slot = -1;
        for (int k = 0; k < ggml_backend_cuda_context::Q8_1_CACHE_SLOTS; ++k) {
            const auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][k];
            const bool exact_hit = cache.valid &&
                                   cache.buf != nullptr &&
                                   cache.buf_size >= q8_1_nbytes &&
                                   cache.src_data == src1->data &&
                                   cache.src_type == src1->type &&
                                   cache.wht32 == want_wht32 &&
                                   cache.ne10 == ne10 && cache.ne11 == ne11 &&
                                   cache.ne12 == ne12 && cache.ne13 == ne13 &&
                                   cache.s11 == s11_src && cache.s12 == s12_src && cache.s13 == s13_src &&
                                   cache.ne10_padded == ne10_padded;
            const bool flat_hit  = !exact_hit && cache.valid &&
                                   cache.buf != nullptr &&
                                   cache.buf_size >= q8_1_nbytes &&
                                   cache.src_data == src1->data &&
                                   cache.src_type == src1->type &&
                                   cache.wht32 == want_wht32 &&
                                   cache.flat_ne > 0 &&
                                   cache.flat_ne == ne10 * ne11 * ne12 * ne13 &&
                                   ne10 == ne10_padded && ggml_is_contiguous(src1);
            if (exact_hit || flat_hit) {
                hit_slot = k;
                break;
            }
        }
        if (hit_slot >= 0) {
            ctx.q8_1_cache_mru[ctx.curr_stream_no] = hit_slot;
            src1_cache_slot = hit_slot;
            src1_q8_1_ptr = (char *) ctx.q8_1_cache[ctx.curr_stream_no][hit_slot].buf;
        } else {
            const int slot = ctx.pick_q8_1_cache_slot(src1->data, -1, -1, want_wht32);
            void * cbuf = ggml_is_contiguous(src1) ? ctx.ensure_q8_1_cache_buf(q8_1_nbytes, stream, slot) : nullptr;
            if (cbuf != nullptr) {
                auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][slot];
                src1_q8_1_ptr = (char *) cbuf;
                quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1_ptr, ne10, s11_src, s12_src, s13_src, ne10_padded, ne11, ne12, ne13, stream, want_wht32);
                cache.src_data        = src1->data;
                cache.src_nbytes      = ggml_nbytes(src1);
                cache.src_type        = src1->type;
                cache.ne10            = ne10;
                cache.ne11            = ne11;
                cache.ne12            = ne12;
                cache.ne13            = ne13;
                cache.s11             = s11_src;
                cache.s12             = s12_src;
                cache.s13             = s13_src;
                cache.ne10_padded     = ne10_padded;
                cache.flat_ne         = (ne10 == ne10_padded) ? (ne10 * ne11 * ne12 * ne13) : 0;
                cache.valid           = true;
                cache.populated_in_op = false;
                cache.wht32           = want_wht32;
                ctx.q8_1_cache_mru[ctx.curr_stream_no] = slot;
                src1_cache_slot = slot;
            } else {
                src1_q8_1_pool.alloc(ctx.pool(), q8_1_nbytes);
                src1_q8_1_ptr = src1_q8_1_pool.get();
                quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1_ptr, ne10, s11_src, s12_src, s13_src, ne10_padded, ne11, ne12, ne13, stream, want_wht32);
            }
        }
    }

    ggml_cuda_pool_alloc<char> shared_q8_1_pool;
    if (fusion && fusion->shared_src1) {
        const ggml_tensor * s1 = fusion->shared_src1;
        const bool sh_want_wht32 = ggml_tensor_is_wht32(fusion->shared_up);
        const int64_t sh_ne11 = s1->ne[1];
        const size_t sh_q8_nbytes = (size_t) sh_ne11 * (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1;
        const int64_t sh_s11 = s1->nb[1] / ts_src1;
        const int64_t sh_s12 = s1->nb[2] / ts_src1;
        const int64_t sh_s13 = s1->nb[3] / ts_src1;
        int sh_hit = -1;
        for (int k = 0; k < ggml_backend_cuda_context::Q8_1_CACHE_SLOTS; ++k) {
            const auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][k];
            if (cache.valid && cache.buf != nullptr && cache.buf_size >= sh_q8_nbytes &&
                cache.src_data == s1->data && cache.src_type == s1->type &&
                cache.wht32 == sh_want_wht32 &&
                cache.ne10 == ne10 && cache.ne11 == sh_ne11 && cache.ne12 == 1 && cache.ne13 == 1 &&
                cache.s11 == sh_s11 && cache.s12 == sh_s12 && cache.s13 == sh_s13 &&
                cache.ne10_padded == ne10_padded) {
                sh_hit = k;
                break;
            }
        }
        if (sh_hit >= 0) {
            fusion_local.shared_vy = ctx.q8_1_cache[ctx.curr_stream_no][sh_hit].buf;
        } else {
            const int sh_slot = ctx.pick_q8_1_cache_slot(s1->data, src1_cache_slot, -1, sh_want_wht32);
            void * sh_buf = ggml_is_contiguous(s1) ? ctx.ensure_q8_1_cache_buf(sh_q8_nbytes, stream, sh_slot) : nullptr;
            if (sh_buf != nullptr) {
                quantize_row_q8_1_cuda(s1->data, s1->type, sh_buf, ne10, sh_s11, sh_s12, sh_s13, ne10_padded, sh_ne11, 1, 1, stream, sh_want_wht32);
                auto & cache = ctx.q8_1_cache[ctx.curr_stream_no][sh_slot];
                cache.src_data = s1->data; cache.src_nbytes = ggml_nbytes(s1); cache.src_type = s1->type;
                cache.ne10 = ne10; cache.ne11 = sh_ne11; cache.ne12 = 1; cache.ne13 = 1;
                cache.s11 = sh_s11; cache.s12 = sh_s12; cache.s13 = sh_s13;
                cache.ne10_padded = ne10_padded; cache.flat_ne = (ne10 == ne10_padded) ? (ne10 * sh_ne11) : 0;
                cache.valid = true; cache.populated_in_op = false; cache.wht32 = sh_want_wht32;
                ctx.q8_1_cache_mru[ctx.curr_stream_no] = sh_slot;
                fusion_local.shared_vy = sh_buf;
            } else {
                shared_q8_1_pool.alloc(ctx.pool(), sh_q8_nbytes);
                quantize_row_q8_1_cuda(s1->data, s1->type, shared_q8_1_pool.get(), ne10, sh_s11, sh_s12, sh_s13, ne10_padded, sh_ne11, 1, 1, stream, sh_want_wht32);
                fusion_local.shared_vy = shared_q8_1_pool.get();
            }
        }
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    // Fast path: FUSED_MUL_MAT_ID_6 (routed + shared up/gate/GLU, ncols_dst = 1..8) with inline Q8_1 cache output
    if (ggml_cuda_info().devices[ctx.device].warp_size == QK8_1 && ids != nullptr && ncols_dst >= 1 && ncols_dst <= 8 && nchannels_dst >= 6 && ne3 == 1 && ne13 == 1 && ne12 == ncols_dst &&
        fusion != nullptr && fusion->gate != nullptr && fusion->shared_up != nullptr &&
        fusion->shared_gate != nullptr && fusion->shared_dst != nullptr &&
        (fusion->shared_src1 == nullptr || fusion->shared_src1 == src1) &&
        (fusion->shared_up->type == src0->type || fusion_local.shared_q2_k || fusion_local.shared_q3_k || fusion_local.shared_q4_k || fusion_local.shared_q5_k || fusion_local.shared_q6_k || fusion_local.shared_q8_0) &&
        !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
        !fusion->moe_weights && fusion->multi_n <= 1 &&
        (src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_MXFP4) &&
        ne01 % QK_K == 0 &&
        ggml_is_contiguous(dst) && ggml_is_contiguous(fusion->shared_dst)) {
        const size_t r_nbytes = (size_t) ncols_dst * (size_t) nchannels_dst * (size_t) ne01 * sizeof(block_q8_1) / QK8_1;
        const size_t s_nbytes = (size_t) ncols_dst * (size_t) ne01 * sizeof(block_q8_1) / QK8_1;
        const int r_slot = ctx.pick_q8_1_cache_slot(dst->data, src1_cache_slot);
        const int s_slot = ctx.pick_q8_1_cache_slot(fusion->shared_dst->data, src1_cache_slot, r_slot);
        void * r_buf = ctx.ensure_q8_1_cache_buf(r_nbytes, stream, r_slot);
        void * s_buf = ctx.ensure_q8_1_cache_buf(s_nbytes, stream, s_slot);
        if (r_buf != nullptr && s_buf != nullptr) {
            static const float s_swiglu_gate_tau = [] {
                const char * v = getenv("LLAMA_SWIGLU_GATE_TAU");
                return v && *v ? (float) atof(v) : 0.0f;
            }();
            fusion_local.q8_1_dst          = (block_q8_1 *) r_buf;
            fusion_local.shared_q8_1_dst   = (block_q8_1 *) s_buf;
            fusion_local.q8_1_wht32        = fusion->q8_1_wht32;
            fusion_local.shared_q8_1_wht32 = fusion->shared_q8_1_wht32;
            fusion_local.swiglu_gate_tau   = (ncols_dst == 1 && fusion->glu_op == GGML_GLU_OP_SWIGLU) ? s_swiglu_gate_tau : 0.0f;
            const dim3 grid = (ncols_dst == 1)
                ? dim3(ne01 / QK8_1, nchannels_dst + 1, 1)
                : dim3((unsigned int) ncols_dst, ne01 / QK8_1, nchannels_dst + 1);
            const dim3 block(WARP_SIZE, 8, 1);
            const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
            const uint3 nchannels_y_fd = init_fastdiv_values(nchannels_y);
            const auto launch_id6_fast = [&](auto type_tag, auto shared_tag) {
                constexpr ggml_type T  = decltype(type_tag)::value;
                constexpr ggml_type ST = decltype(shared_tag)::value;
                if (ncols_dst == 1) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_id6_q8_1_fast<T, ST, false>, lp,
                        src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        0u, 0u, 0u);
                } else {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_id6_q8_1_fast<T, ST, true>, lp,
                        src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        (uint32_t) stride_col_y, (uint32_t) stride_col_dst, (uint32_t) ids_stride);
                }
            };
            const auto launch_id6 = [&](auto type_tag) {
                constexpr ggml_type T = decltype(type_tag)::value;
                if (ncols_dst == 1) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_id6_q8_1<T, false>, lp,
                        src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        0u, 0u, 0u);
                } else {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_id6_q8_1<T, true>, lp,
                        src0->data, src1_q8_1_ptr, ids_d, fusion_local, dst_d,
                        (uint32_t) ne00, nchannels_y_fd, (uint32_t) ne01,
                        (uint32_t) s01, (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                        (uint32_t) stride_col_y, (uint32_t) stride_col_dst, (uint32_t) ids_stride);
                }
            };
            const ggml_type sh_t = fusion->shared_up->type;
            if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q2_K && sh_t == GGML_TYPE_Q2_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q2_K && sh_t == GGML_TYPE_Q3_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q2_K && sh_t == GGML_TYPE_Q4_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q2_K && sh_t == GGML_TYPE_Q8_0) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q2_0 && sh_t == GGML_TYPE_Q2_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{}, std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q2_0 && sh_t == GGML_TYPE_Q3_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{}, std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q3_K && sh_t == GGML_TYPE_Q3_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q3_K && sh_t == GGML_TYPE_Q2_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q3_K && sh_t == GGML_TYPE_Q4_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q3_K && sh_t == GGML_TYPE_Q5_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q3_K && sh_t == GGML_TYPE_Q8_0) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_MXFP4 && sh_t == GGML_TYPE_Q4_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_MXFP4 && sh_t == GGML_TYPE_Q8_0) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_MXFP4 && sh_t == GGML_TYPE_MXFP4) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_MXFP4 && sh_t == GGML_TYPE_Q6_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q4_K && sh_t == GGML_TYPE_Q4_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q4_K && sh_t == GGML_TYPE_Q8_0) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q6_K && sh_t == GGML_TYPE_Q6_K) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
            } else if (fusion_local.swiglu_gate_tau == 0.0f && src0->type == GGML_TYPE_Q6_K && sh_t == GGML_TYPE_Q8_0) {
                launch_id6_fast(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
            } else if (src0->type == GGML_TYPE_Q2_0) {
                launch_id6(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{});
            } else if (src0->type == GGML_TYPE_Q2_K) {
                launch_id6(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
            } else if (src0->type == GGML_TYPE_Q3_K) {
                launch_id6(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
            } else if (src0->type == GGML_TYPE_Q4_K) {
                launch_id6(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
            } else if (src0->type == GGML_TYPE_MXFP4) {
                launch_id6(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});
            } else {
                launch_id6(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
            }
            auto & rc = ctx.q8_1_cache[ctx.curr_stream_no][r_slot];
            rc.src_data = dst->data; rc.src_nbytes = ggml_nbytes(dst); rc.src_type = dst->type;
            rc.ne10 = ne01; rc.ne11 = nchannels_dst; rc.ne12 = ncols_dst; rc.ne13 = 1;
            rc.s11 = ne01; rc.s12 = ne01 * nchannels_dst; rc.s13 = ne01 * nchannels_dst * ncols_dst;
            rc.ne10_padded = ne01; rc.flat_ne = ne01 * nchannels_dst * ncols_dst;
            rc.valid = true; rc.populated_in_op = true; rc.wht32 = fusion_local.q8_1_wht32;

            auto & sc = ctx.q8_1_cache[ctx.curr_stream_no][s_slot];
            sc.src_data = fusion->shared_dst->data; sc.src_nbytes = ggml_nbytes(fusion->shared_dst); sc.src_type = fusion->shared_dst->type;
            sc.ne10 = ne01; sc.ne11 = ncols_dst; sc.ne12 = 1; sc.ne13 = 1;
            sc.s11 = ne01; sc.s12 = ne01 * ncols_dst; sc.s13 = ne01 * ncols_dst;
            sc.ne10_padded = ne01; sc.flat_ne = ne01 * ncols_dst;
            sc.valid = true; sc.populated_in_op = true; sc.wht32 = fusion_local.shared_q8_1_wht32;
            ctx.q8_1_cache_mru[ctx.curr_stream_no] = s_slot;
            return;
        }
    }

    // Fast path: Grouped MUL_MAT (e.g. wo_a: ne02 == nchannels_dst > 1, ncols_dst = 1..8) with inline Q8_1 cache
    {
        const bool has_any_fusion = fusion_local.gate != nullptr || fusion_local.x_bias != nullptr ||
                                    fusion_local.gate_bias != nullptr || fusion_local.x_scale != nullptr ||
                                    fusion_local.gate_scale != nullptr || fusion_local.moe_weights != nullptr ||
                                    fusion_local.shared_up != nullptr || fusion_local.multi_n > 1 ||
                                    fusion_local.out_scale != 1.0f || fusion_local.row_bias_table != nullptr;
        if (ggml_cuda_info().devices[ctx.device].warp_size == QK8_1 && !ids && !has_any_fusion &&
            ggml_get_src_scale(dst, 0) == nullptr && ncols_dst >= 1 && ncols_dst <= 8 &&
            nchannels_dst > 1 && ne02 == nchannels_dst && nchannels_y == nchannels_dst && ne3 == 1 && ne13 == 1 &&
            (src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q8_0) &&
            ne01 >= QK8_1 && (ne01 % QK8_1) == 0 && ((ne01 * nchannels_dst) % MATRIX_ROW_PADDING) == 0 &&
            ggml_is_contiguous(dst)) {
            const size_t o_nbytes = (size_t) ncols_dst * (size_t) nchannels_dst * (size_t) (ne01 / QK8_1) * sizeof(block_q8_1);
            const bool out_wht32 = (ctx.peek_q8_1_wht32_mask(dst) & 2u) != 0;
            const int o_slot = ctx.pick_q8_1_cache_slot(dst->data, src1_cache_slot, -1, out_wht32);
            block_q8_1 * o_buf = (block_q8_1 *) ctx.ensure_q8_1_cache_buf(o_nbytes, stream, o_slot);
            if (o_buf != nullptr) {
                const dim3 grid((unsigned int) (ne01 / QK8_1), (unsigned int) nchannels_dst, 1);
                const dim3 block(WARP_SIZE, 8, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                const auto launch_grp = [&](auto tag) {
                    constexpr ggml_type T = decltype(tag)::value;
                    if (ncols_dst == 1) {
                        if (out_wht32) {
                            ggml_cuda_kernel_launch(mul_mat_vec_q_grp_q8_1<T, true, false>, lp,
                                src0->data, (const block_q8_1 *) src1_q8_1_ptr, dst_d, o_buf,
                                (uint32_t) ne00, (uint32_t) ne01,
                                (uint32_t) s01, (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, (uint32_t) nchannels_dst);
                        } else {
                            ggml_cuda_kernel_launch(mul_mat_vec_q_grp_q8_1<T, false, false>, lp,
                                src0->data, (const block_q8_1 *) src1_q8_1_ptr, dst_d, o_buf,
                                (uint32_t) ne00, (uint32_t) ne01,
                                (uint32_t) s01, (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, (uint32_t) nchannels_dst);
                        }
                    } else {
                        if (out_wht32) {
                            ggml_cuda_kernel_launch(mul_mat_vec_q_grp_q8_1<T, true, true>, lp,
                                src0->data, (const block_q8_1 *) src1_q8_1_ptr, dst_d, o_buf,
                                (uint32_t) ne00, (uint32_t) ne01,
                                (uint32_t) s01, (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, (uint32_t) nchannels_dst);
                        } else {
                            ggml_cuda_kernel_launch(mul_mat_vec_q_grp_q8_1<T, false, true>, lp,
                                src0->data, (const block_q8_1 *) src1_q8_1_ptr, dst_d, o_buf,
                                (uint32_t) ne00, (uint32_t) ne01,
                                (uint32_t) s01, (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                                (uint32_t) ncols_dst, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, (uint32_t) nchannels_dst);
                        }
                    }
                };
                if      (src0->type == GGML_TYPE_Q2_0) launch_grp(std::integral_constant<ggml_type, GGML_TYPE_Q2_0>{});
                else if (src0->type == GGML_TYPE_Q2_K) launch_grp(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
                else if (src0->type == GGML_TYPE_Q3_K) launch_grp(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
                else if (src0->type == GGML_TYPE_Q4_K) launch_grp(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
                else if (src0->type == GGML_TYPE_Q5_K) launch_grp(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
                else if (src0->type == GGML_TYPE_Q6_K) launch_grp(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
                else                                   launch_grp(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});

                auto & oc = ctx.q8_1_cache[ctx.curr_stream_no][o_slot];
                oc.src_data = dst->data; oc.src_nbytes = ggml_nbytes(dst); oc.src_type = dst->type;
                // Transposed (t, ch, row_blk) metadata matches downstream PERMUTE(0,2,1,3)->CONT->MUL_MAT
                oc.ne10 = ne01; oc.ne11 = nchannels_dst; oc.ne12 = ncols_dst; oc.ne13 = 1;
                oc.s11 = ne01 * ncols_dst; oc.s12 = ne01; oc.s13 = ne01 * ncols_dst * nchannels_dst;
                oc.ne10_padded = ne01; oc.flat_ne = (ncols_dst == 1) ? (ne01 * nchannels_dst) : 0;
                oc.valid = true; oc.populated_in_op = true; oc.wht32 = out_wht32;
                ctx.q8_1_cache_mru[ctx.curr_stream_no] = o_slot;
                return;
            }
        }
    }

    // Fast path: Split-K Q8_0 GEMV for small-nrows, large-ncols projections (e.g. [16384, 24], nt=1..8)
    {
        const bool has_any_fusion = fusion_local.gate != nullptr || fusion_local.x_bias != nullptr ||
                                    fusion_local.gate_bias != nullptr || fusion_local.x_scale != nullptr ||
                                    fusion_local.gate_scale != nullptr || fusion_local.moe_weights != nullptr ||
                                    fusion_local.shared_up != nullptr || fusion_local.multi_n > 1 ||
                                    fusion_local.out_scale != 1.0f || fusion_local.row_bias_table != nullptr;
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        if (src0->type == GGML_TYPE_Q8_0 && !ids && !has_any_fusion &&
            ncols_dst >= 1 && ncols_dst <= 8 && nchannels_dst == 1 && ne3 == 1 &&
            ne01 > 0 && ne01 <= 64 && ne01 < nsm && ne00 >= 4096 && (ne00 % QK8_0) == 0) {
            float * sk_buf = nullptr;
            uint32_t * sk_cnt = nullptr;
            if (ctx.ensure_mmvf_splitk(stream, sk_buf, sk_cnt)) {
                const int split_k = std::min(16, std::max(2, (2 * nsm + (int) ne01 - 1) / (int) ne01));
                const dim3 grid((unsigned int) ne01, (unsigned int) split_k, 1);
                const dim3 block(128, 1, 1);
                const ggml_cuda_kernel_launch_params lp(grid, block, 0, stream);
                const int64_t n_blocks = ne00 / QK8_0;
                const auto launch_sk = [&](auto nt_tag) {
                    constexpr int NT = decltype(nt_tag)::value;
                    ggml_cuda_kernel_launch(mul_mat_vec_q8_0_splitk<NT>, lp,
                        (const block_q8_0 *) src0->data, (const block_q8_1 *) src1_q8_1_ptr, dst_d,
                        sk_buf, sk_cnt, n_blocks, s01, stride_col_y, stride_col_dst, split_k);
                };
                switch (ncols_dst) {
                    case 1: launch_sk(std::integral_constant<int, 1>{}); break;
                    case 2: launch_sk(std::integral_constant<int, 2>{}); break;
                    case 3: launch_sk(std::integral_constant<int, 3>{}); break;
                    case 4: launch_sk(std::integral_constant<int, 4>{}); break;
                    case 5: launch_sk(std::integral_constant<int, 5>{}); break;
                    case 6: launch_sk(std::integral_constant<int, 6>{}); break;
                    case 7: launch_sk(std::integral_constant<int, 7>{}); break;
                    case 8: launch_sk(std::integral_constant<int, 8>{}); break;
                }
                return;
            }
        }
    }

    // Fast path: Two-Stage Q1_0 -> Exact Shortlist LM Head (ncols_dst = 1..8, 99.94% exact recall, i248)
    {
        const bool has_any_fusion = fusion_local.gate != nullptr || fusion_local.x_bias != nullptr ||
                                    fusion_local.gate_bias != nullptr || fusion_local.x_scale != nullptr ||
                                    fusion_local.gate_scale != nullptr || fusion_local.moe_weights != nullptr ||
                                    fusion_local.shared_up != nullptr || fusion_local.multi_n > 1 ||
                                    fusion_local.out_scale != 1.0f || fusion_local.row_bias_table != nullptr;
        const bool s2_type_ok = (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
                                 src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q3_K ||
                                 src0->type == GGML_TYPE_Q2_K || src0->type == GGML_TYPE_Q8_0);
        if (s2_type_ok && !ids && !has_any_fusion && ncols_dst >= 1 && ncols_dst <= 8 && nchannels_dst == 1 && ne3 == 1 &&
            ggml_cuda_info().devices[ctx.device].warp_size == QK8_1 &&
            ne01 >= 1024 && (ne00 % QK1_0) == 0 && ggml_get_src_scale(dst, 0) == nullptr) {
            if (const void * q1_0_d = ggml_cuda_lookup_q1_0_shortlist(src0->data, ctx.device, ne00, ne01)) {
                if (int32_t * ids_buf = ctx.ensure_lm_shortlist_ids(stream)) {
                    constexpr int N_BLKS = 128;
                    constexpr int K_PER_BLK = 4; // 512 shortlisted rows
                    const dim3 g2((N_BLKS * K_PER_BLK) / 4, 1, 1);
                    const dim3 b2(WARP_SIZE, 4, 1);
                    for (int64_t t = 0; t < ncols_dst; ++t) {
                        const block_q8_1 * vy_t = (const block_q8_1 *) src1_q8_1_ptr + t * stride_col_y;
                        float * dst_t = dst_d + t * stride_col_dst;
                        lm_head_q1_0_stage1_topk<K_PER_BLK><<<N_BLKS, dim3(WARP_SIZE, 8, 1), 0, stream>>>(
                            q1_0_d, vy_t, dst_t, ids_buf, (int) ne00, (int) ne01);
                        auto launch_s2 = [&](auto tag) {
                            lm_head_exact_stage2<decltype(tag)::value><<<g2, b2, 0, stream>>>(
                                src0->data, vy_t, ids_buf, dst_t, (int) ne00, (int) ne01, (int) s01);
                        };
                        switch (src0->type) {
                            case GGML_TYPE_Q4_K: launch_s2(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}); break;
                            case GGML_TYPE_Q5_K: launch_s2(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}); break;
                            case GGML_TYPE_Q6_K: launch_s2(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}); break;
                            case GGML_TYPE_Q3_K: launch_s2(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{}); break;
                            case GGML_TYPE_Q2_K: launch_s2(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{}); break;
                            case GGML_TYPE_Q8_0: launch_s2(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}); break;
                            default: break;
                        }
                    }
                    return;
                }
            }
        }
    }

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_ptr, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

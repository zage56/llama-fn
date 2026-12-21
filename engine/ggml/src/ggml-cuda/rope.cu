#include "convert.cuh"
#include "cpy-utils.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "rope.cuh"

struct rope_corr_dims {
    float v[2];
};


struct mrope_sections {
    int v[4];
};

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template<bool forward>
static __device__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_norm(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int            n_offs,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const bool           inplace) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 + i1 * s01 + i2 * s02 + i3 * s03;
    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0;
        idst += row_indices[i2] * set_rows_stride;
    }

    const auto & store_coaelsced = [&](float x0, float x1) {
        if constexpr (std::is_same_v<float, D>) {
            float2 v = make_float2(x0, x1);
            ggml_cuda_memcpy_1<8>(dst + idst, &v);
        } else if constexpr (std::is_same_v<half, D>) {
            half2 v = make_half2(x0, x1);
            ggml_cuda_memcpy_1<4>(dst + idst, &v);
        } else if constexpr (std::is_same_v<nv_bfloat16, D>) {
            const __align__(4) nv_bfloat16 v[2] = { ggml_cuda_cast<nv_bfloat16>(x0), ggml_cuda_cast<nv_bfloat16>(x1) };
            ggml_cuda_memcpy_1<sizeof(v)>(dst + idst, v);
        }
    };
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        store_coaelsced(ggml_cuda_cast<float>(x[ix + 0]), ggml_cuda_cast<float>(x[ix + 1]));
        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2]*powf(theta_scale, iw/2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = ggml_cuda_cast<float>(x[ix + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + 1]);

    store_coaelsced(x0 * cos_theta - x1 * sin_theta, x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_neox(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int            n_offs,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const bool           inplace) {
    ggml_cuda_pdl_lc();
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;
    ggml_cuda_pdl_sync();

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        dst[idst + i0 / 2 + 0] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2]*powf(theta_scale, iw/2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = ggml_cuda_cast<float>(x[ix + n_offs/2 + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_offs/2 + n_dims/2]);

    dst[idst + n_offs/2 + 0]          = ggml_cuda_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_offs/2 + n_dims / 2] = ggml_cuda_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

static __device__ __forceinline__ int rope_mrope_pos_idx(
        const int iw, const int channel, const int nchannels,
        const mrope_sections sections, const bool is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (iw / 2) % sect_dims;

    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections.v[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections.v[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_multi(const T *            x,
                                  D *                  dst,
                                  const int            ne00,
                                  const int            ne01,
                                  const int            ne02,
                                  const int            s01,
                                  const int            s02,
                                  const int            s03,
                                  const int            s1,
                                  const int            s2,
                                  const int            s3,
                                  const int            n_dims,
                                  const int            n_offs,
                                  const int32_t *      pos,
                                  const float          freq_scale,
                                  const float          ext_factor,
                                  const float          attn_factor,
                                  const rope_corr_dims corr_dims,
                                  const float          theta_scale,
                                  const float *        freq_factors,
                                  const mrope_sections sections,
                                  const bool           is_imrope,
                                  const int64_t *      row_indices,
                                  const int            set_rows_stride,
                                  const bool           inplace) {
    const int i0 = 2 * (blockDim.y * blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    ggml_cuda_pdl_sync();

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        dst[idst + i0/2 + 0] = ggml_cuda_cast<D>(x[ix + i0/2 + 0]);
        dst[idst + i0/2 + 1] = ggml_cuda_cast<D>(x[ix + i0/2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[rope_mrope_pos_idx(iw, i2, ne02, sections, is_imrope)] * powf(theta_scale, iw / 2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = ggml_cuda_cast<float>(x[ix + n_offs/2 + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_offs/2 + n_dims/2]);

    dst[idst + n_offs/2 + 0]        = ggml_cuda_cast<D>(x0*cos_theta - x1*sin_theta);
    dst[idst + n_offs/2 + n_dims/2] = ggml_cuda_cast<D>(x0*sin_theta + x1*cos_theta);
}

template <bool forward, bool has_ff, typename T>
static __global__ void rope_vision(const T *            x,
                                   T *                  dst,
                                   const int            ne00,
                                   const int            ne01,
                                   const int            ne02,
                                   const int            s01,
                                   const int            s02,
                                   const int            s03,
                                   const int            s1,
                                   const int            s2,
                                   const int            s3,
                                   const int            n_dims,
                                   const int32_t *      pos,
                                   const float          freq_scale,
                                   const float          ext_factor,
                                   const float          attn_factor,
                                   const rope_corr_dims corr_dims,
                                   const float          theta_scale,
                                   const float *        freq_factors,
                                   const mrope_sections sections) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    ggml_cuda_pdl_sync();
    const int sect_dims = sections.v[0] + sections.v[1];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (i0 / 2) % sect_dims;

    float theta_base = 0.0;
    if (sector < sections.v[0]) {
        const int p = sector;
        theta_base  = pos[i2] * powf(theta_scale, p);
    } else if (sector >= sections.v[0] && sector < sec_w) {
        const int p = sector - sections.v[0];
        theta_base  = pos[i2 + ne02] * powf(theta_scale, p);
    }

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = ggml_cuda_cast<float>(x[ix + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_dims]);

    dst[idst + 0]      = ggml_cuda_cast<T>(x0*cos_theta - x1*sin_theta);
    dst[idst + n_dims] = ggml_cuda_cast<T>(x0*sin_theta + x1*cos_theta);
}

template <bool forward, typename T, typename D>
static void rope_norm_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            n_offs,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           const bool           inplace,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        rope_norm<forward, false><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    } else {
        rope_norm<forward, true><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T, typename D>
static void rope_neox_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            n_offs,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           const bool           inplace,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};

    if (freq_factors == nullptr) {
        ggml_cuda_kernel_launch(rope_neox<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    } else {
        ggml_cuda_kernel_launch(rope_neox<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T, typename D>
static void rope_multi_cuda(const T *            x,
                            D *                  dst,
                            const int            ne00,
                            const int            ne01,
                            const int            ne02,
                            const int            s01,
                            const int            s02,
                            const int            s03,
                            const int            s1,
                            const int            s2,
                            const int            s3,
                            const int            n_dims,
                            const int            n_offs,
                            const int            nr,
                            const int32_t *      pos,
                            const float          freq_scale,
                            const float          freq_base,
                            const float          ext_factor,
                            const float          attn_factor,
                            const rope_corr_dims corr_dims,
                            const float *        freq_factors,
                            const mrope_sections sections,
                            const bool           is_imrope,
                            const int64_t *      row_indices,
                            const int            set_rows_stride,
                            const bool           inplace,
                            cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace);
    } else {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T>
static void rope_vision_cuda(const T *            x,
                             T *                  dst,
                             const int            ne00,
                             const int            ne01,
                             const int            ne02,
                             const int            s01,
                             const int            s02,
                             const int            s03,
                             const int            s1,
                             const int            s2,
                             const int            s3,
                             const int            n_dims,
                             const int            nr,
                             const int32_t *      pos,
                             const float          freq_scale,
                             const float          freq_base,
                             const float          ext_factor,
                             const float          attn_factor,
                             const rope_corr_dims corr_dims,
                             const float *        freq_factors,
                             const mrope_sections sections,
                             cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);
    // break down (head_dim, heads, seq) into (CUDA_ROPE_BLOCK_SIZE, x, heads * seq)
    // where x ~= ceil(head_dim / CUDA_ROPE_BLOCK_SIZE);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    if (freq_factors == nullptr) {
        rope_vision<forward, false, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    } else {
        rope_vision<forward, true, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    }
}

template <bool is_neox, bool has_ff, bool wht32 = false>
static __global__ void rope_back_q8_1_f32(
        const float * __restrict__ x,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_dst,
        const int ne00, const int ne01, const int ne02,
        const int s01, const int s02, const int s03,
        const int s1,  const int s2,  const int s3,
        const int n_dims, const int n_offs,
        const int32_t * __restrict__ pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale,
        const float * __restrict__ freq_factors,
        const bool inplace) {
    const int col     = threadIdx.x;
    const int row_dst = blockIdx.x;
    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;
    const int ix   = i1 * s01 + i2 * s02 + i3 * s03;
    const int idst = i1 * s1  + i2 * s2  + i3 * s3;

    float val;
    const bool in_rot = (col >= n_offs && col < n_offs + n_dims);
    if (!in_rot) {
        val = x[ix + col];
    } else {
        const int rel = col - n_offs;
        int pair, iw;
        bool second;
        if constexpr (is_neox) {
            const int half_d = n_dims >> 1;
            second = (rel >= half_d);
            pair   = second ? (rel - half_d) : rel;
            iw     = pair << 1;
        } else {
            second = (rel & 1) != 0;
            pair   = rel >> 1;
            iw     = pair << 1;
        }
        const float theta_base  = pos[i2] * powf(theta_scale, (float) pair);
        const float freq_factor = has_ff ? freq_factors[pair] : 1.0f;
        float cos_theta, sin_theta;
        rope_yarn<false>(theta_base / freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);
        const float x0 = is_neox ? x[ix + n_offs + pair] : x[ix + n_offs + iw + 0];
        const float x1 = is_neox ? x[ix + n_offs + pair + (n_dims >> 1)] : x[ix + n_offs + iw + 1];
        val = second ? (x0 * sin_theta + x1 * cos_theta) : (x0 * cos_theta - x1 * sin_theta);
    }

    if (inplace) {
        __syncthreads();
    }
    if (!inplace || in_rot) {
        dst[idst + col] = val;
    }

    if constexpr (wht32) {
        val = wht32_warp(val);
    }
    const int lane = col & (QK8_1 - 1);
    const float amax = warp_reduce_max<QK8_1>(fabsf(val));
    const float d    = amax / 127.0f;
    const int q      = (d > 0.0f) ? (int) lrintf(val / d) : 0;
    const float qsum = warp_reduce_sum<QK8_1>((float) q) * d;
    block_q8_1 * bq  = q8_dst + (size_t) row_dst * (size_t) (ne00 / QK8_1) + (size_t) (col / QK8_1);
    bq->qs[lane] = (int8_t) q;
    if (lane == 0) {
        bq->ds = make_half2(__float2half(d), __float2half(qsum));
    }
}

template <bool forward>
void ggml_cuda_op_rope_impl(ggml_backend_cuda_context & ctx,
                            ggml_tensor *               dst,
                            const ggml_tensor *         set_rows = nullptr) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;

    void *          dst_d           = dst->data;
    const int64_t * row_indices     = nullptr;
    ggml_type       dst_type        = dst->type;
    int             set_rows_stride = 0;

    if (set_rows != nullptr) {
        GGML_ASSERT(forward);
        dst_d           = set_rows->data;
        row_indices     = (const int64_t *) set_rows->src[1]->data;
        dst_type        = set_rows->type;
        set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    }
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16 ||  dst->type == GGML_TYPE_BF16);
    // When not fused, src0 and dst types must match
    // When fused (ROPE+VIEW+SET_ROWS), src0 may be F32 and dst may be F16
    GGML_ASSERT(src0->type == dst->type || (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16));

    const int64_t ne00 = src0->ne[0]; // head dims
    const int64_t ne01 = src0->ne[1]; // num heads
    const int64_t ne02 = src0->ne[2]; // num heads
    const int64_t nr = ggml_nrows(src0);

    const size_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const size_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const size_t s03 = src0->nb[3] / ggml_type_size(src0->type);

    const size_t s1 = dst->nb[1] / ggml_type_size(dst->type);
    const size_t s2 = dst->nb[2] / ggml_type_size(dst->type);
    const size_t s3 = dst->nb[3] / ggml_type_size(dst->type);

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const int n_offs     = ((int32_t *) dst->op_params)[15];
    mrope_sections sections;

    // when dst aliases src0, the channels outside the rotated window already hold the correct data
    const bool inplace = dst_d == src0->data;

    // RoPE alteration for extended context
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const bool is_neox = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_mrope) {
        GGML_ASSERT(sections.v[0] > 0 || sections.v[1] > 0 || sections.v[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne00/2);
        GGML_ASSERT(n_offs == 0); // offset not supported for vision, as the rotated pairs span the whole row
    }

    const int32_t * pos = (const int32_t *) src1_d;

    const float * freq_factors = nullptr;
    if (src2 != nullptr) {
        freq_factors = (const float *) src2->data;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(dst), corr_dims.v);

    // compute
    if constexpr (!forward) {
        if (ggml_cuda_info().devices[ctx.device].warp_size == QK8_1 && set_rows == nullptr && !is_mrope && !is_vision &&
            src0->type == GGML_TYPE_F32 && src0->nb[0] == sizeof(float) && dst_type == GGML_TYPE_F32 &&
            ggml_is_contiguous(dst) && ne02 <= 8 && dst->ne[3] == 1 &&
            ne00 >= QK8_1 && ne00 <= 1024 && (ne00 % QK8_1) == 0 && (n_dims % 2) == 0) {
            const size_t q8_nbytes = (size_t) nr * (size_t) (ne00 / QK8_1) * sizeof(block_q8_1);
            const bool want_wht32 = (ctx.peek_q8_1_wht32_mask(dst) & 2u) != 0;
            const int q8_slot = ctx.pick_q8_1_cache_slot(dst->data, -1, -1, want_wht32);
            block_q8_1 * q8_1_d = (block_q8_1 *) ctx.ensure_q8_1_cache_buf(q8_nbytes, stream, q8_slot);
            if (q8_1_d != nullptr) {
                const float theta_scale = powf(freq_base, -2.0f / n_dims);
                const dim3 grid((unsigned int) nr, 1, 1);
                const dim3 block((unsigned int) ne00, 1, 1);
                auto launch_rb = [&](auto neox_t, auto ff_t) {
                    if (want_wht32) {
                        rope_back_q8_1_f32<decltype(neox_t)::value, decltype(ff_t)::value, true><<<grid, block, 0, stream>>>(
                            (const float *) src0_d, (float *) dst_d, q8_1_d,
                            ne00, ne01, ne02, s01, s02, s03, s1, s2, s3,
                            n_dims, n_offs, pos, freq_scale, ext_factor, attn_factor,
                            corr_dims, theta_scale, freq_factors, inplace);
                    } else {
                        rope_back_q8_1_f32<decltype(neox_t)::value, decltype(ff_t)::value, false><<<grid, block, 0, stream>>>(
                            (const float *) src0_d, (float *) dst_d, q8_1_d,
                            ne00, ne01, ne02, s01, s02, s03, s1, s2, s3,
                            n_dims, n_offs, pos, freq_scale, ext_factor, attn_factor,
                            corr_dims, theta_scale, freq_factors, inplace);
                    }
                };
                if (is_neox) {
                    if (freq_factors == nullptr) launch_rb(std::true_type{}, std::false_type{});
                    else                         launch_rb(std::true_type{}, std::true_type{});
                } else {
                    if (freq_factors == nullptr) launch_rb(std::false_type{}, std::false_type{});
                    else                         launch_rb(std::false_type{}, std::true_type{});
                }
                auto & c = ctx.q8_1_cache[ctx.curr_stream_no][q8_slot];
                c.src_data = dst->data; c.src_nbytes = ggml_nbytes(dst); c.src_type = dst->type;
                c.ne10 = dst->ne[0]; c.ne11 = dst->ne[1]; c.ne12 = dst->ne[2]; c.ne13 = dst->ne[3];
                c.s11 = s1; c.s12 = s2; c.s13 = s3;
                c.ne10_padded = ne00; c.flat_ne = ne00 * nr;
                c.valid = true; c.populated_in_op = true; c.wht32 = want_wht32;
                ctx.q8_1_cache_mru[ctx.curr_stream_no] = q8_slot;
                return;
            }
        }
    }
    if (is_neox) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_neox_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_neox_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                              s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                              ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                              set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                       s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                       ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                       set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_mrope && !is_vision) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_multi_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                   s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                   ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                   row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                  row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                 row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_multi_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                               s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                               ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                               row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                        s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                        ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                        row_indices, set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_vision) {
        if (src0->type == GGML_TYPE_F32) {
            rope_vision_cuda<forward>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_vision_cuda<forward>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            rope_vision_cuda<forward>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_norm_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_norm_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                              s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                              ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                              set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                       s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                       ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                       set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    }
}

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<true>(ctx, dst);
}

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<false>(ctx, dst);
}

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * set_rows) {
    ggml_cuda_op_rope_impl<true>(ctx, rope, set_rows);
}

// fused RMS_NORM + MUL + ROPE (+ VIEW + SET_ROWS)
// one block per row: block_reduce gives the norm scale, then each thread applies mul and rope to the elements it owns
template <int block_size, bool has_ff, typename D, bool supports_mrope>
static __global__ void rms_norm_mul_rope_f32(
        const float * x, D * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint3 mul_ncols_packed, const uint3 mul_nrows_packed,
        const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const int n_dims, const int n_offs, const int32_t * pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale,
        const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc = x + sample*s03 + channel*s02 + row*s01;

            const float * mulc = nullptr;
            if (mul != nullptr) {
                const uint32_t mul_row     = fastmodulo(row,     mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample,  mul_nsamples_packed);
                mulc = mul + mul_sample*mul_s03 + mul_channel*mul_s02 + mul_row*mul_s01;
            }

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float scale = rsqrtf(tmp/ncols + eps);

            int64_t idst = sample*s3 + channel*s2 + row*s1;
            if (set_rows_stride != 0) {
                idst = row*s1 + row_indices[channel]*set_rows_stride;
            }
            D * dstc = dst + idst;

            for (int i0 = 2*tid; i0 < ncols; i0 += 2*block_size) {
                const bool in_rot = (i0 >= n_offs && i0 < n_offs + n_dims);
                const int  k      = i0 - n_offs;
                int ix0;
                int ix1;
                if ((is_neox || (supports_mrope && is_mrope)) && in_rot) {
                    ix0 = n_offs + k/2;
                    ix1 = n_offs + k/2 + n_dims/2;
                } else {
                    ix0 = i0 + 0;
                    ix1 = i0 + 1;
                }

                const float w0 = mulc ? mulc[fastmodulo(ix0, mul_ncols_packed)] : 1.0f;
                const float w1 = mulc ? mulc[fastmodulo(ix1, mul_ncols_packed)] : 1.0f;
                const float x0 = scale * xc[ix0] * w0;
                const float x1 = scale * xc[ix1] * w1;

                if (!in_rot) {
                    dstc[ix0] = ggml_cuda_cast<D>(x0);
                    dstc[ix1] = ggml_cuda_cast<D>(x1);
                    continue;
                }

                const int pos_idx = supports_mrope && is_mrope ? rope_mrope_pos_idx(k, channel, nchannels, sections, is_imrope) : channel;

                const float theta_base  = pos[pos_idx]*powf(theta_scale, k/2.0f);
                const float freq_factor = has_ff ? freq_factors[k/2] : 1.0f;

                float cos_theta;
                float sin_theta;
                rope_yarn<true>(theta_base/freq_factor, freq_scale, corr_dims, k, ext_factor, attn_factor, cos_theta, sin_theta);

                dstc[ix0] = ggml_cuda_cast<D>(x0*cos_theta - x1*sin_theta);
                dstc[ix1] = ggml_cuda_cast<D>(x0*sin_theta + x1*cos_theta);
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <typename dst_block_t, int block_size, bool has_ff, bool supports_mrope>
static __global__ void rms_norm_mul_rope_quant_f32(
        const float * x, dst_block_t * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint3 mul_ncols_packed, const uint3 mul_nrows_packed,
        const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale,
        const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_mem[];
    float * s_sum = s_mem;
    float * s_rot = s_mem + 32; // >= max warps per block

    ggml_cuda_pdl_sync();

    const int n_blocks = ncols / QK8_0;
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc = x + sample*s03 + channel*s02 + row*s01;

            const uint32_t mul_row     = fastmodulo(row,     mul_nrows_packed);
            const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
            const uint32_t mul_sample  = fastmodulo(sample,  mul_nsamples_packed);
            const float * mulc = mul + mul_sample*mul_s03 + mul_channel*mul_s02 + mul_row*mul_s01;

            float tmp = 0.0f;
            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
            const float scale = rsqrtf(tmp/ncols + eps);

            for (int i0 = 2*tid; i0 < ncols; i0 += 2*block_size) {
                int ix0, ix1;
                if ((is_neox || (supports_mrope && is_mrope)) && i0 < n_dims) {
                    ix0 = i0/2;
                    ix1 = i0/2 + n_dims/2;
                } else {
                    ix0 = i0 + 0;
                    ix1 = i0 + 1;
                }
                const float x0 = scale * xc[ix0] * mulc[fastmodulo(ix0, mul_ncols_packed)];
                const float x1 = scale * xc[ix1] * mulc[fastmodulo(ix1, mul_ncols_packed)];

                if (i0 >= n_dims) {
                    s_rot[ix0] = x0;
                    s_rot[ix1] = x1;
                    continue;
                }

                const int pos_idx = supports_mrope && is_mrope ? rope_mrope_pos_idx(i0, channel, nchannels, sections, is_imrope) : channel;
                const float theta_base  = pos[pos_idx]*powf(theta_scale, i0/2.0f);
                const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

                float cos_theta, sin_theta;
                rope_yarn<true>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

                s_rot[ix0] = x0*cos_theta - x1*sin_theta;
                s_rot[ix1] = x0*sin_theta + x1*cos_theta;
            }

            __syncthreads();

            dst_block_t * dstc = dst + row * n_blocks + row_indices[channel] * (int64_t) set_rows_stride;
            if constexpr (std::is_same_v<dst_block_t, block_q4_0>) {
                for (int b = tid; b < n_blocks; b += block_size) {
                    quantize_f32_q4_0_block(s_rot + b * QK4_0, dstc + b);
                }
            } else {
                const int warp_id = tid / WARP_SIZE;
                const int lane_id = tid % WARP_SIZE;
                const int n_warps = block_size / WARP_SIZE;
                for (int b = warp_id; b < n_blocks; b += n_warps) {
                    const float v = s_rot[b * QK8_0 + lane_id];
                    const float amax = warp_reduce_max<QK8_0>(fabsf(v));
                    const float d = amax / 127.0f;
                    const int8_t q = (d == 0.0f) ? 0 : (int8_t) roundf(v / d);
                    dstc[b].qs[lane_id] = q;
                    if (lane_id == 0) {
                        dstc[b].d = __float2half(d);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

template <typename dst_block_t>
static void rms_norm_mul_rope_quant_cuda(
        const float * x, dst_block_t * dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint32_t mul_ncols, const uint32_t mul_nrows, const uint32_t mul_nchannels, const uint32_t mul_nsamples,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float freq_base, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope, cudaStream_t stream) {
    const float theta_scale = powf(freq_base, -2.0f/n_dims);
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const dim3 block_nums(nrows, std::min(nchannels, 65535), std::min(nsamples, 65535));
    const size_t smem = (32 + (size_t) ncols) * sizeof(float);

    auto launch = [&](auto bs_tag, auto mrope_tag) {
        constexpr int block_size = decltype(bs_tag)::value;
        constexpr bool supports_mrope = decltype(mrope_tag)::value;
        const ggml_cuda_kernel_launch_params lp(block_nums, dim3(block_size, 1, 1), smem, stream);
        if (freq_factors == nullptr) {
            ggml_cuda_kernel_launch(rms_norm_mul_rope_quant_f32<dst_block_t, block_size, false, supports_mrope>, lp,
                x, dst, ncols, nchannels, nsamples, s01, s02, s03, eps,
                mul, mul_s01, mul_s02, mul_s03, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope);
        } else {
            ggml_cuda_kernel_launch(rms_norm_mul_rope_quant_f32<dst_block_t, block_size, true, supports_mrope>, lp,
                x, dst, ncols, nchannels, nsamples, s01, s02, s03, eps,
                mul, mul_s01, mul_s02, mul_s03, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope);
        }
    };
    if (is_neox && !is_mrope && nchannels == 1 && nsamples == 1 && ncols <= 256) {
        launch(std::integral_constant<int, 256>{}, std::false_type{});
    } else if (ncols <= 256) {
        launch(std::integral_constant<int, 256>{}, std::true_type{});
    } else {
        launch(std::integral_constant<int, 512>{}, std::true_type{});
    }
}

template <typename D>
static void rms_norm_mul_rope_cuda(
        const float * x, D * dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint32_t mul_ncols, const uint32_t mul_nrows,
        const uint32_t mul_nchannels, const uint32_t mul_nsamples,
        const int n_dims, const int n_offs, const int32_t * pos,
        const float freq_scale, const float freq_base, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims,
        const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope, cudaStream_t stream) {
    GGML_ASSERT(ncols % 2 == 0);

    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

    auto launch_block = [&](auto bs_tag, auto mrope_tag) {
        constexpr int block_size = decltype(bs_tag)::value;
        constexpr bool supports_mrope = decltype(mrope_tag)::value;
        const dim3 block_dims(block_size, 1, 1);
        const size_t shmem = block_size > WARP_SIZE ? 32 * sizeof(float) : 0;
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, shmem, stream};
        if (freq_factors == nullptr) {
            ggml_cuda_kernel_launch(rms_norm_mul_rope_f32<block_size, false, D, supports_mrope>, launch_params,
                x, dst, ncols, nchannels, nsamples, s01, s02, s03, s1, s2, s3, eps, mul, mul_s01, mul_s02, mul_s03,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                n_dims, n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope);
        } else {
            ggml_cuda_kernel_launch(rms_norm_mul_rope_f32<block_size, true, D, supports_mrope>, launch_params,
                x, dst, ncols, nchannels, nsamples, s01, s02, s03, s1, s2, s3, eps, mul, mul_s01, mul_s02, mul_s03,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                n_dims, n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope);
        }
    };

    // Keep the wider launch and compile out multi-axis indexing for single-token NEOX.
    if (is_neox && !is_mrope && nchannels == 1 && nsamples == 1 && ncols <= 8 * WARP_SIZE) {
        launch_block(std::integral_constant<int, 256>{}, std::false_type{});
    } else if (ncols <= 2 * WARP_SIZE) {
        launch_block(std::integral_constant<int, WARP_SIZE>{}, std::true_type{});
    } else if (ncols <= 4 * WARP_SIZE) {
        launch_block(std::integral_constant<int, 2 * WARP_SIZE>{}, std::true_type{});
    } else if (ncols <= 8 * WARP_SIZE) {
        if (nchannels == 1 && nsamples == 1) {
            launch_block(std::integral_constant<int, 256>{}, std::true_type{});
        } else {
            launch_block(std::integral_constant<int, 2 * WARP_SIZE>{}, std::true_type{});
        }
    } else if (ncols < 1024) {
        launch_block(std::integral_constant<int, 256>{}, std::true_type{});
    } else {
        launch_block(std::integral_constant<int, 1024>{}, std::true_type{});
    }
}

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx,
        ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * set_rows) {
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * mul_src = mul ? (mul->src[0] == rms_norm ? mul->src[1] : mul->src[0]) : nullptr;

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_src == nullptr || mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(rope->type == GGML_TYPE_F32);

    void *          dst_d           = rope->data;
    ggml_type       dst_type        = rope->type;
    const int64_t * row_indices     = nullptr;
    int             set_rows_stride = 0;

    if (set_rows != nullptr) {
        dst_d           = set_rows->data;
        dst_type        = set_rows->type;
        row_indices     = (const int64_t *) set_rows->src[1]->data;
        set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    }

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    const int n_offs     = ((const int32_t *) rope->op_params)[15];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    mrope_sections sections;

    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    const bool is_neox   = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;

    const int32_t * pos = (const int32_t *) rope->src[1]->data;

    const float * freq_factors = rope->src[2] != nullptr ? (const float *) rope->src[2]->data : nullptr;

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), corr_dims.v);

    const size_t ts0 = ggml_type_size(x->type);
    GGML_ASSERT(x->nb[0] == ts0);
    // When an intervening RESHAPE sits between RMS_NORM[->MUL] and ROPE (same ne[0]), use rope's [ne0,ne1,ne2,ne3] shape.
    const bool reshaped = (rope->ne[0] == x->ne[0] &&
                           (rope->ne[1] != x->ne[1] || rope->ne[2] != x->ne[2] || rope->ne[3] != x->ne[3]));
    const int64_t ne0 = rope->ne[0];
    const int64_t ne1 = rope->ne[1];
    const int64_t ne2 = rope->ne[2];
    const int64_t ne3 = rope->ne[3];
    const int64_t s01 = reshaped ? ne0 : (x->nb[1] / ts0);
    const int64_t s02 = reshaped ? (ne0 * ne1) : (x->nb[2] / ts0);
    const int64_t s03 = reshaped ? (ne0 * ne1 * ne2) : (x->nb[3] / ts0);

    const float * mul_d = mul_src ? (const float *) mul_src->data : nullptr;
    const int64_t mul_s01 = mul_src ? (mul_src->nb[1] / ggml_type_size(mul_src->type)) : 0;
    const int64_t mul_s02 = mul_src ? (mul_src->nb[2] / ggml_type_size(mul_src->type)) : 0;
    const int64_t mul_s03 = mul_src ? (mul_src->nb[3] / ggml_type_size(mul_src->type)) : 0;
    const uint32_t mul_ne0 = mul_src ? (uint32_t) mul_src->ne[0] : 1u;
    const uint32_t mul_ne1 = mul_src ? (uint32_t) mul_src->ne[1] : 1u;
    const uint32_t mul_ne2 = mul_src ? (uint32_t) mul_src->ne[2] : 1u;
    const uint32_t mul_ne3 = mul_src ? (uint32_t) mul_src->ne[3] : 1u;

    const size_t ts_dst = ggml_type_size(rope->type);
    const int64_t s1 = rope->nb[1] / ts_dst;
    const int64_t s2 = rope->nb[2] / ts_dst;
    const int64_t s3 = rope->nb[3] / ts_dst;

    cudaStream_t stream = ctx.stream();

    if (dst_type == GGML_TYPE_F32) {
        rms_norm_mul_rope_cuda((const float *) x->data, (float *) dst_d,
            ne0, ne1, ne2, ne3, s01, s02, s03, s1, s2, s3, eps,
            mul_d, mul_s01, mul_s02, mul_s03,
            mul_ne0, mul_ne1, mul_ne2, mul_ne3,
            n_dims, n_offs, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
            freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream);
    } else if (dst_type == GGML_TYPE_F16) {
        rms_norm_mul_rope_cuda((const float *) x->data, (half *) dst_d,
            ne0, ne1, ne2, ne3, s01, s02, s03, s1, s2, s3, eps,
            mul_d, mul_s01, mul_s02, mul_s03,
            mul_ne0, mul_ne1, mul_ne2, mul_ne3,
            n_dims, n_offs, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
            freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream);
    } else if (dst_type == GGML_TYPE_Q8_0) {
        GGML_ASSERT(n_offs == 0 && mul_src != nullptr && !reshaped);
        rms_norm_mul_rope_quant_cuda((const float *) x->data, (block_q8_0 *) dst_d,
            x->ne[0], x->ne[1], x->ne[2], x->ne[3], s01, s02, s03, eps,
            (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
            mul_src->ne[0], mul_src->ne[1], mul_src->ne[2], mul_src->ne[3],
            n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
            freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream);
    } else if (dst_type == GGML_TYPE_Q4_0) {
        GGML_ASSERT(n_offs == 0 && mul_src != nullptr && !reshaped);
        rms_norm_mul_rope_quant_cuda((const float *) x->data, (block_q4_0 *) dst_d,
            x->ne[0], x->ne[1], x->ne[2], x->ne[3], s01, s02, s03, eps,
            (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
            mul_src->ne[0], mul_src->ne[1], mul_src->ne[2], mul_src->ne[3],
            n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
            freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream);
    } else {
        GGML_ABORT("fatal error");
    }
}

// i258: Bidirectional FWHT <-> ROPE(_BACK) fusion for LLAMA_ROPE_TYPE_NORM (zero shared memory, preserves Q8_1 / WHT32 cache)
template <int N, bool rope_first, bool forward, bool wht32_q8, typename T>
__launch_bounds__(4 * ggml_cuda_get_physical_warp_size(), 1)
static __global__ void fwht_rope_norm_cuda(
        const T * __restrict__     src,
        float * __restrict__       dst,
        block_q8_1 * __restrict__  q8_1_dst,
        const int64_t              n_rows,
        const int64_t              ne01,
        const int64_t              ne02,
        const int                  n_dims,
        const int                  n_offs,
        const int32_t * __restrict__ pos,
        const float                freq_scale,
        const float                ext_factor,
        const float                attn_factor,
        const rope_corr_dims       corr_dims,
        const float                theta_scale,
        const float * __restrict__ freq_factors,
        const float                fwht_scale) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) {
        return;
    }

    static constexpr int el_w = N / warp_size;
    float reg[el_w];
    const int lane = threadIdx.x;

    const int64_t i2 = (r / ne01) % ne02;
    const float pos_val = (float) pos[i2];

    const T * src_row = src + r * N;
    float *   dst_row = dst + r * N;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = ggml_cuda_cast<float>(src_row[i * warp_size + lane]);
    }

    auto apply_rope = [&]() {
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            const int col = i * warp_size + lane;
            const float v = reg[i];
            const float partner = ggml_cuda_shfl_xor(v, 1, warp_size);
            if (col >= n_offs && col < n_offs + n_dims) {
                const int iw = (col - n_offs) & ~1;
                const float ff = freq_factors ? freq_factors[iw / 2] : 1.0f;
                const float theta_extrap = (pos_val * powf(theta_scale, iw / 2.0f)) / ff;
                float cos_t, sin_t;
                rope_yarn<forward>(theta_extrap, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_t, sin_t);
                reg[i] = ((col & 1) == 0) ? (v * cos_t - partner * sin_t) : (partner * sin_t + v * cos_t);
            }
        }
    };

    auto apply_fwht = [&]() {
#pragma unroll
        for (int i = 0; i < el_w; ++i) {
            reg[i] *= fwht_scale;
        }
#pragma unroll
        for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
            for (int j = 0; j < el_w; ++j) {
                const float val  = reg[j];
                const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
                reg[j] = (lane & h) == 0 ? (val + val2) : (val2 - val);
            }
        }
#pragma unroll
        for (int h = warp_size; h < N; h *= 2) {
            const int step = h / warp_size;
#pragma unroll
            for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
                for (int k = 0; k < step; ++k) {
                    const float x = reg[j + k];
                    const float y = reg[j + k + step];
                    reg[j + k]        = x + y;
                    reg[j + k + step] = x - y;
                }
            }
        }
    };

    if constexpr (rope_first) {
        apply_rope();
        apply_fwht();
    } else {
        apply_fwht();
        apply_rope();
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst_row[i * warp_size + lane] = reg[i];
    }

    if constexpr (warp_size == QK8_1) {
        if (q8_1_dst != nullptr) {
            block_q8_1 * q8_row = q8_1_dst + r * el_w;
#pragma unroll
            for (int i = 0; i < el_w; ++i) {
                float v = reg[i];
                if constexpr (wht32_q8) {
                    v = wht32_warp(v);
                }
                const float amax = warp_reduce_max<warp_size>(fabsf(v));
                const float d    = amax / 127.0f;
                const int   q    = d > 1e-38f ? __float2int_rn(v / d) : 0;
                const int   qsum = warp_reduce_sum<warp_size>(q);
                q8_row[i].qs[lane] = (int8_t) q;
                if (lane == 0) {
                    q8_row[i].ds = make_half2(__float2half(d), __float2half(d * (float) qsum));
                }
            }
        }
    }
}

void ggml_cuda_op_fwht_rope(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        const ggml_tensor * rope_node,
        ggml_tensor * dst,
        bool rope_first) {
    const ggml_tensor * rope_src0 = rope_node->src[0];
    const ggml_tensor * src1      = rope_node->src[1];
    const ggml_tensor * src2      = rope_node->src[2];

    const int64_t N      = dst->ne[0];
    const int64_t n_rows = ggml_nrows(dst);
    const int64_t ne01   = rope_src0->ne[1];
    const int64_t ne02   = rope_src0->ne[2];
    const bool forward   = (rope_node->op == GGML_OP_ROPE);

    const int n_dims     = ((const int32_t *) rope_node->op_params)[1];
    const int n_ctx_orig = ((const int32_t *) rope_node->op_params)[4];
    const int n_offs     = ((const int32_t *) rope_node->op_params)[15];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (const int32_t *) rope_node->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope_node->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope_node->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope_node->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope_node->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope_node->op_params + 10, sizeof(float));

    const int32_t * pos          = (const int32_t *) src1->data;
    const float *   freq_factors = src2 ? (const float *) src2->data : nullptr;

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope_node), corr_dims.v);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    const float fwht_scale  = 1.0f / sqrtf((float) N);

    cudaStream_t stream    = ctx.stream();
    const int warp_size    = ggml_cuda_info().devices[ctx.device].warp_size;
    constexpr int rpb      = 4;
    const dim3 grid((unsigned int) ((n_rows + rpb - 1) / rpb), 1, 1);
    const dim3 block((unsigned int) warp_size, rpb, 1);

    // Optional Q8_1 / WHT32 cache population (matches rope_back_q8_1_f32 and fwht_cuda)
    block_q8_1 * q8_1_d = nullptr;
    int q8_slot = -1;
    bool want_wht32 = false;
    const int64_t total_ne = N * n_rows;
    const bool allow_q8 = (warp_size == QK8_1) && (N % QK8_1 == 0) &&
        ((!rope_first && !forward && ne02 <= 8 && dst->ne[3] == 1) ||
         (total_ne <= 16384 && (total_ne % MATRIX_ROW_PADDING == 0)));
    if (allow_q8) {
        want_wht32 = (!rope_first && !forward) && ((ctx.peek_q8_1_wht32_mask(dst) & 2u) != 0);
        const size_t q8_nbytes = (size_t) (total_ne / QK8_1) * sizeof(block_q8_1);
        q8_slot = ctx.pick_q8_1_cache_slot(dst->data, -1, -1, want_wht32);
        q8_1_d  = (block_q8_1 *) ctx.ensure_q8_1_cache_buf(q8_nbytes, stream, q8_slot);
    }

    auto dispatch_n = [&](auto rf_t, auto fwd_t, auto wht_t, auto * type_ptr) {
        using T = std::remove_pointer_t<decltype(type_ptr)>;
        constexpr bool RF  = decltype(rf_t)::value;
        constexpr bool FWD = decltype(fwd_t)::value;
        constexpr bool WHT = decltype(wht_t)::value;
        const T * src_d = (const T *) src->data;
        float *   dst_d = (float *) dst->data;
        switch (N) {
            case 64:  fwht_rope_norm_cuda<64,  RF, FWD, WHT, T><<<grid, block, 0, stream>>>(src_d, dst_d, q8_1_d, n_rows, ne01, ne02, n_dims, n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors, fwht_scale); break;
            case 128: fwht_rope_norm_cuda<128, RF, FWD, WHT, T><<<grid, block, 0, stream>>>(src_d, dst_d, q8_1_d, n_rows, ne01, ne02, n_dims, n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors, fwht_scale); break;
            case 256: fwht_rope_norm_cuda<256, RF, FWD, WHT, T><<<grid, block, 0, stream>>>(src_d, dst_d, q8_1_d, n_rows, ne01, ne02, n_dims, n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors, fwht_scale); break;
            case 512: fwht_rope_norm_cuda<512, RF, FWD, WHT, T><<<grid, block, 0, stream>>>(src_d, dst_d, q8_1_d, n_rows, ne01, ne02, n_dims, n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors, fwht_scale); break;
            default:  GGML_ABORT("fwht_rope_norm_cuda: unsupported N");
        }
    };
    auto dispatch_type = [&](auto rf_t, auto fwd_t, auto wht_t) {
        if (src->type == GGML_TYPE_F32) {
            dispatch_n(rf_t, fwd_t, wht_t, (float *) nullptr);
        } else {
            dispatch_n(rf_t, fwd_t, wht_t, (half *) nullptr);
        }
    };
    if (rope_first) {
        if (forward) dispatch_type(std::true_type{}, std::true_type{}, std::false_type{});
        else         dispatch_type(std::true_type{}, std::false_type{}, std::false_type{});
    } else {
        if (forward) {
            dispatch_type(std::false_type{}, std::true_type{}, std::false_type{});
        } else if (want_wht32) {
            dispatch_type(std::false_type{}, std::false_type{}, std::true_type{});
        } else {
            dispatch_type(std::false_type{}, std::false_type{}, std::false_type{});
        }
    }

    if (q8_1_d != nullptr) {
        auto & c = ctx.q8_1_cache[ctx.curr_stream_no][q8_slot];
        c.src_data        = dst->data;
        c.src_nbytes      = ggml_nbytes(dst);
        c.src_type        = dst->type;
        c.ne10            = dst->ne[0];
        c.ne11            = dst->ne[1];
        c.ne12            = dst->ne[2];
        c.ne13            = dst->ne[3];
        c.s11             = dst->nb[1] / sizeof(float);
        c.s12             = dst->nb[2] / sizeof(float);
        c.s13             = dst->nb[3] / sizeof(float);
        c.ne10_padded     = N;
        c.flat_ne         = total_ne;
        c.valid           = true;
        c.populated_in_op = true;
        c.wht32           = want_wht32;
        ctx.q8_1_cache_mru[ctx.curr_stream_no] = q8_slot;
    }
}

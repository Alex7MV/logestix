// ZAYA1.5 text-backbone kernels: compressed convolutional attention (CCA),
// L2 qk normalization + partial RoPE, causal GQA with a persistent BF16 cache,
// per-layer residual affines, the top-1 router with its 17th (skip) class, and
// NVFP4 routed experts.
//
// Numeric contract: BF16 activations over an FP32 residual stream, exactly the
// shape transformers' ZayaModel/ZayaDecoderLayer uses (modeling_zaya.py). Each
// stage keeps the source's rounding points — BF16 after every linear, after
// each of the two CCA convolutions, after every residual combine, and after
// every normalization — while reductions inside a stage are k-order free.
// End-to-end source parity is pinned by the task-8 probe, not by per-kernel
// bits.
//
// This TU is the only ZAYA device code that allocates: sessions and workspaces
// own their buffers and every kernel below is stream-ordered with no host
// round trips (the NVFP4 expert GEMV resolves routed ids on the device).

#include "lsxcommon/zaya_moe_inference.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <utility>

#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_inference_nvfp4.h"

namespace lsxcommon {
namespace zaya {
namespace {

constexpr int kNormThreads = 256;
constexpr int kMaxDimsPerLane = 8;  // attention: head_dim <= 32 * 8
constexpr int kMaxSharedHeadDim = 256;
constexpr int kExpertBatchMax = 8;  // RunLsxNvfp4GemmSeq1GemmVExpertBatchIds

__device__ __forceinline__ float Bf2F(__nv_bfloat16 v)
{
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 F2Bf(float v)
{
    return __float2bfloat16_rn(v);
}

// ── input affine, RMSNorm ──────────────────────────────────────────────────

// out = float(bf16((bf16(embed[id]) + bf16(bias)) * bf16(scale))).
// The two roundings are the source's: the addition and the multiplication run
// in BF16 before ZayaModel casts the result to the FP32 residual stream.
__global__ void input_affine_kernel(const __nv_bfloat16 *__restrict__ embed,
                                    const __nv_bfloat16 *__restrict__ scale,
                                    const __nv_bfloat16 *__restrict__ bias,
                                    const int32_t *__restrict__ ids,
                                    float *__restrict__ out, int seq, int hidden)
{
    const int64_t total = static_cast<int64_t>(seq) * hidden;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int t = static_cast<int>(i / hidden);
        const int h = static_cast<int>(i % hidden);
        const float e = Bf2F(embed[static_cast<int64_t>(ids[t]) * hidden + h]);
        const float b = Bf2F(bias[h]);
        const float s = Bf2F(scale[h]);
        const float add = Bf2F(F2Bf(e + b));
        out[i] = Bf2F(F2Bf(add * s));
    }
}

// int8-w8a16 token gather. The dequantized embedding value is the intended
// weight value (one f32 scale per row), so it is not rounded to BF16 first;
// the affine's own addition and multiplication keep their BF16 roundings.
__global__ void input_affine_int8_kernel(
    const int8_t *__restrict__ embed, const float *__restrict__ row_scale,
    const __nv_bfloat16 *__restrict__ scale,
    const __nv_bfloat16 *__restrict__ bias, const int32_t *__restrict__ ids,
    float *__restrict__ out, int seq, int hidden)
{
    const int64_t total = static_cast<int64_t>(seq) * hidden;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int t = static_cast<int>(i / hidden);
        const int h = static_cast<int>(i % hidden);
        const int32_t id = ids[t];
        const float e = static_cast<float>(
                            embed[static_cast<int64_t>(id) * hidden + h]) *
                        row_scale[id];
        const float b = Bf2F(bias[h]);
        const float s = Bf2F(scale[h]);
        const float add = Bf2F(F2Bf(e + b));
        out[i] = Bf2F(F2Bf(add * s));
    }
}

// out = bf16(bf16(x * rsqrt(mean(x^2) + eps)) * bf16(w)) for a BF16 source row.
__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                    const __nv_bfloat16 *__restrict__ w,
                                    __nv_bfloat16 *__restrict__ out, int rows,
                                    int hidden, float eps)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *xr = x + static_cast<int64_t>(row) * hidden;
    __shared__ float ssum[kNormThreads];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += kNormThreads)
    {
        const float v = Bf2F(xr[i]);
        acc += v * v;
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = kNormThreads / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            ssum[threadIdx.x] += ssum[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(ssum[0] / static_cast<float>(hidden) + eps);
    __nv_bfloat16 *orow = out + static_cast<int64_t>(row) * hidden;
    for (int i = threadIdx.x; i < hidden; i += kNormThreads)
        orow[i] = F2Bf(Bf2F(F2Bf(Bf2F(xr[i]) * inv)) * Bf2F(w[i]));
}

// Same formula with an FP32 source row: the source casts the residual stream to
// the norm weight's dtype before normalizing, so every element is rounded to
// BF16 first.
__global__ void rmsnorm_f32_kernel(const float *__restrict__ x,
                                   const __nv_bfloat16 *__restrict__ w,
                                   __nv_bfloat16 *__restrict__ out, int rows,
                                   int hidden, float eps)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float *xr = x + static_cast<int64_t>(row) * hidden;
    __shared__ float ssum[kNormThreads];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += kNormThreads)
    {
        const float v = Bf2F(F2Bf(xr[i]));
        acc += v * v;
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = kNormThreads / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            ssum[threadIdx.x] += ssum[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(ssum[0] / static_cast<float>(hidden) + eps);
    __nv_bfloat16 *orow = out + static_cast<int64_t>(row) * hidden;
    for (int i = threadIdx.x; i < hidden; i += kNormThreads)
    {
        const float v = Bf2F(F2Bf(xr[i]));
        orow[i] = F2Bf(Bf2F(F2Bf(v * inv)) * Bf2F(w[i]));
    }
}

// ── CCA ────────────────────────────────────────────────────────────────────

// raw[t + conv_kernel][0..q_size) = q_proj(t), [q_size..conv_channels) = k_proj(t)
__global__ void assemble_raw_qk_kernel(const __nv_bfloat16 *__restrict__ q,
                                       const __nv_bfloat16 *__restrict__ k,
                                       __nv_bfloat16 *__restrict__ raw,
                                       int seq, int q_size, int kv_size,
                                       int conv_pad)
{
    const int conv_channels = q_size + kv_size;
    const int64_t total = static_cast<int64_t>(seq) * conv_channels;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int t = static_cast<int>(i / conv_channels);
        const int c = static_cast<int>(i % conv_channels);
        const int64_t dst =
            static_cast<int64_t>(t + conv_pad) * conv_channels + c;
        raw[dst] = (c < q_size)
                       ? q[static_cast<int64_t>(t) * q_size + c]
                       : k[static_cast<int64_t>(t) * kv_size + (c - q_size)];
    }
}

// Depthwise causal conv over the channel axis: out[t][c] =
// bias[c] + sum_j w[c][0][j] * in[t + j][c]. Rounded to BF16 like the module's
// output dtype.
__global__ void conv_depthwise_kernel(const __nv_bfloat16 *__restrict__ in,
                                      const __nv_bfloat16 *__restrict__ w,
                                      const __nv_bfloat16 *__restrict__ b,
                                      __nv_bfloat16 *__restrict__ out,
                                      int out_rows, int channels, int kernel)
{
    const int64_t total = static_cast<int64_t>(out_rows) * channels;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int t = static_cast<int>(i / channels);
        const int c = static_cast<int>(i % channels);
        float acc = Bf2F(b[c]);
        const __nv_bfloat16 *wr = w + static_cast<int64_t>(c) * kernel;
        for (int j = 0; j < kernel; ++j)
            acc += Bf2F(wr[j]) *
                   Bf2F(in[static_cast<int64_t>(t + j) * channels + c]);
        out[i] = F2Bf(acc);
    }
}

// Grouped causal conv: groups = channels / cpg, contiguous channel groups, so
// output channel oc reads input channels [gbase, gbase + cpg) where
// gbase = (oc / cpg) * cpg.
__global__ void conv_grouped_kernel(const __nv_bfloat16 *__restrict__ in,
                                    const __nv_bfloat16 *__restrict__ w,
                                    const __nv_bfloat16 *__restrict__ b,
                                    __nv_bfloat16 *__restrict__ out,
                                    int out_rows, int channels, int cpg,
                                    int kernel)
{
    const int64_t total = static_cast<int64_t>(out_rows) * channels;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int t = static_cast<int>(i / channels);
        const int oc = static_cast<int>(i % channels);
        const int gbase = (oc / cpg) * cpg;
        float acc = Bf2F(b[oc]);
        const __nv_bfloat16 *wr = w + static_cast<int64_t>(oc) * cpg * kernel;
        for (int j = 0; j < kernel; ++j)
            for (int g = 0; g < cpg; ++g)
                acc += Bf2F(wr[static_cast<int64_t>(g) * kernel + j]) *
                       Bf2F(in[static_cast<int64_t>(t + j) * channels + gbase +
                             g]);
        out[i] = F2Bf(acc);
    }
}

// q residual path: query_residual = (q + repeat_kv(k)) * 0.5, then
// q_out = conv_q + query_residual.
__global__ void qk_residual_q_kernel(const __nv_bfloat16 *__restrict__ q,
                                     const __nv_bfloat16 *__restrict__ k,
                                     const __nv_bfloat16 *__restrict__ conv,
                                     __nv_bfloat16 *__restrict__ qres,
                                     __nv_bfloat16 *q_out, int seq,
                                     int q_size, int kv_size,
                                     int conv_channels, int head_dim, int group)
{
    const int64_t total = static_cast<int64_t>(seq) * q_size;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int t = static_cast<int>(i / q_size);
        const int c = static_cast<int>(i % q_size);
        const int kvh = (c / head_dim) / group;
        const int d = c % head_dim;
        const float mixed =
            0.5f * Bf2F(F2Bf(Bf2F(q[i]) +
                             Bf2F(k[static_cast<int64_t>(t) * kv_size +
                                   kvh * head_dim + d])));
        qres[i] = F2Bf(mixed);
        q_out[i] = F2Bf(Bf2F(conv[static_cast<int64_t>(t) * conv_channels + c]) +
                        Bf2F(qres[i]));
    }
}

// k residual path: key_residual = mean over the q-head group of
// query_residual, then k_out = conv_k + key_residual.
__global__ void qk_residual_k_kernel(const __nv_bfloat16 *__restrict__ qres,
                                     const __nv_bfloat16 *__restrict__ conv,
                                     __nv_bfloat16 *__restrict__ k_out,
                                     int seq, int q_size, int kv_size,
                                     int conv_channels, int head_dim,
                                     int group)
{
    const int64_t total = static_cast<int64_t>(seq) * kv_size;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int t = static_cast<int>(i / kv_size);
        const int c = static_cast<int>(i % kv_size);
        const int kvh = c / head_dim;
        const int d = c % head_dim;
        float acc = 0.0f;
        for (int g = 0; g < group; ++g)
            acc += Bf2F(qres[static_cast<int64_t>(t) * q_size +
                             (kvh * group + g) * head_dim + d]);
        const __nv_bfloat16 mean = F2Bf(acc / static_cast<float>(group));
        k_out[i] = F2Bf(Bf2F(conv[static_cast<int64_t>(t) * conv_channels +
                                 q_size + c]) +
                        Bf2F(mean));
    }
}

// value = [v_current(t), v_delayed(t-1)] per position; the previous token's
// delayed projection comes from the persistent state at t == 0.
__global__ void assemble_value_kernel(const __nv_bfloat16 *__restrict__ v_cur,
                                      const __nv_bfloat16 *__restrict__ v_del,
                                      const __nv_bfloat16 *__restrict__ v_prev,
                                      __nv_bfloat16 *__restrict__ v_out,
                                      int seq, int v_width)
{
    const int kv_size = v_width * 2;
    const int64_t total = static_cast<int64_t>(seq) * kv_size;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int t = static_cast<int>(i / kv_size);
        const int c = static_cast<int>(i % kv_size);
        if (c < v_width)
            v_out[i] = v_cur[static_cast<int64_t>(t) * v_width + c];
        else if (t == 0)
            v_out[i] = v_prev[c - v_width];
        else
            v_out[i] = v_del[static_cast<int64_t>(t - 1) * v_width +
                             (c - v_width)];
    }
}

// ── qk norm + partial RoPE ─────────────────────────────────────────────────

// Per-head L2 normalization to sqrt(head_dim) in BF16, keys scaled by the
// learned per-KV-head temperature, then rotate-half RoPE on the first
// `rotary_dim` dims. One block per (row, head); threads stride the head dim.
// The normalized row is staged in shared memory so the rotate-half pair read
// cannot race the write of the same position.
__global__ void qk_norm_rope_kernel(__nv_bfloat16 *__restrict__ q,
                                    __nv_bfloat16 *__restrict__ k,
                                    const __nv_bfloat16 *__restrict__ qk_temp,
                                    const int32_t *__restrict__ positions,
                                    int seq, int heads, int kv_heads,
                                    int head_dim, int rotary_dim, float theta,
                                    bool is_key)
{
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    if (row >= seq) return;
    const int count = is_key ? kv_heads : heads;
    if (head >= count || head_dim > kMaxSharedHeadDim) return;
    const int64_t base =
        (static_cast<int64_t>(row) * count + head) * head_dim;
    __nv_bfloat16 *row_ptr = (is_key ? k : q) + base;

    __shared__ float ssum[kNormThreads];
    __shared__ float srow[kMaxSharedHeadDim];
    float acc = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
    {
        const float v = Bf2F(row_ptr[d]);
        acc += v * v;
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            ssum[threadIdx.x] += ssum[threadIdx.x + stride];
        __syncthreads();
    }
    // The source normalizes in the activation dtype and then divides by it.
    const __nv_bfloat16 norm = F2Bf(sqrtf(ssum[0]));
    const float factor =
        Bf2F(F2Bf(sqrtf(static_cast<float>(head_dim)) /
                  fmaxf(Bf2F(norm), 0.0078125f)));
    const float key_scale = is_key ? Bf2F(qk_temp[head]) : 1.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        srow[d] = Bf2F(row_ptr[d]) * factor * key_scale;
    __syncthreads();

    const int half = rotary_dim / 2;
    const float pos = static_cast<float>(positions[row]);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
    {
        float v = srow[d];
        if (d < rotary_dim)
        {
            const int pair = (d < half) ? d : d - half;
            const int other = (d < half) ? d + half : d - half;
            const float freq =
                powf(theta, -2.0f * static_cast<float>(pair) / rotary_dim);
            const float angle = pos * freq;
            const float c = Bf2F(F2Bf(cosf(angle)));
            const float s = Bf2F(F2Bf(sinf(angle)));
            v = (d < half) ? (v * c - srow[other] * s)
                           : (v * c + srow[other] * s);
        }
        row_ptr[d] = F2Bf(v);
    }
}

// ── attention ──────────────────────────────────────────────────────────────

__global__ void kv_store_kernel(const __nv_bfloat16 *__restrict__ k,
                                const __nv_bfloat16 *__restrict__ v,
                                __nv_bfloat16 *__restrict__ cache_k,
                                __nv_bfloat16 *__restrict__ cache_v,
                                KvCacheGeometry geo, int layer, int seq,
                                int pos_base, int kv_size)
{
    const int64_t total = static_cast<int64_t>(seq) * kv_size;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int t = static_cast<int>(i / kv_size);
        const int c = static_cast<int>(i % kv_size);
        const int64_t dst = geo.Offset(layer, c / geo.head_dim,
                                       pos_base + t, c % geo.head_dim);
        cache_k[dst] = k[i];
        cache_v[dst] = v[i];
    }
}

// Causal GQA over the persistent cache (pos-major, [pos][kv_head][head_dim]).
// One warp per (row, query head): the warp's lanes stride the head dim, the
// score is a warp-shuffle sum, and the online softmax stays in FP32 with one
// BF16 round on the store.
__global__ void attention_kernel(const __nv_bfloat16 *__restrict__ q,
                                 const __nv_bfloat16 *__restrict__ cache_k,
                                 const __nv_bfloat16 *__restrict__ cache_v,
                                 __nv_bfloat16 *__restrict__ out, int layer,
                                 KvCacheGeometry geo, int seq, int pos_base,
                                 int heads, int kv_heads, int head_dim,
                                 float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int h = blockIdx.x * warps + warp;
    const int t = blockIdx.y;
    if (h >= heads || t >= seq) return;
    if (head_dim > 32 * kMaxDimsPerLane) return;

    const int group = heads / kv_heads;
    const int kvh = h / group;
    const int64_t row_base = static_cast<int64_t>(t) * heads;
    const int64_t qbase = (row_base + h) * head_dim;
    const int n_keys = pos_base + t + 1;

    float acc[kMaxDimsPerLane];
    int n = 0;
    for (int d = lane; d < head_dim; d += 32, ++n)
        acc[n] = 0.0f;

    float m = -INFINITY;
    float l = 0.0f;
    for (int s = 0; s < n_keys; ++s)
    {
        const int64_t kbase = geo.Offset(layer, kvh, s);
        float part = 0.0f;
        int i = 0;
        for (int d = lane; d < head_dim; d += 32, ++i)
            part += Bf2F(q[qbase + d]) * Bf2F(cache_k[kbase + d]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            part += __shfl_xor_sync(0xFFFFFFFFu, part, off);
        const float score = part * scale;
        const float m_new = fmaxf(m, score);
        const float a = expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * a + p;
        m = m_new;
        i = 0;
        for (int d = lane; d < head_dim; d += 32, ++i)
            acc[i] = acc[i] * a + p * Bf2F(cache_v[kbase + d]);
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    int i = 0;
    for (int d = lane; d < head_dim; d += 32, ++i)
        out[qbase + d] = F2Bf(acc[i] * inv);
}

// ── residual affine ────────────────────────────────────────────────────────

// hidden = (branch + hidden_bias) * hidden_scale  [BF16 arithmetic]
// residual = (residual + residual_bias) * residual_scale  [FP32 stream]
// out = hidden + residual
__global__ void residual_affine_kernel(
    const __nv_bfloat16 *__restrict__ branch, const float *residual,
    const __nv_bfloat16 *__restrict__ branch_scale,
    const __nv_bfloat16 *__restrict__ branch_bias,
    const __nv_bfloat16 *__restrict__ residual_scale,
    const __nv_bfloat16 *__restrict__ residual_bias, float *out,
    int rows, int hidden)
{
    const int64_t total = static_cast<int64_t>(rows) * hidden;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int h = static_cast<int>(i % hidden);
        const float bsum =
            Bf2F(F2Bf(Bf2F(branch[i]) + Bf2F(branch_bias[h])));
        const float b = Bf2F(F2Bf(bsum * Bf2F(branch_scale[h])));
        const float r = (residual[i] + Bf2F(residual_bias[h])) *
                        Bf2F(residual_scale[h]);
        out[i] = b + r;
    }
}

// ── router ─────────────────────────────────────────────────────────────────

__global__ void fill_bias_kernel(__nv_bfloat16 *__restrict__ y,
                                 const __nv_bfloat16 *__restrict__ bias,
                                 int rows, int cols)
{
    const int64_t total = static_cast<int64_t>(rows) * cols;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        y[i] = bias[i % cols];
}

// next = bf16(next + bf16(prev * scale)) — the cross-layer router state add.
__global__ void router_state_add_kernel(__nv_bfloat16 *__restrict__ next,
                                        const __nv_bfloat16 *__restrict__ prev,
                                        const __nv_bfloat16 *__restrict__ scale,
                                        int rows, int cols)
{
    const int64_t total = static_cast<int64_t>(rows) * cols;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int c = static_cast<int>(i % cols);
        const float add = Bf2F(F2Bf(Bf2F(prev[i]) * Bf2F(scale[c])));
        next[i] = F2Bf(Bf2F(next[i]) + add);
    }
}

// nn.GELU() (exact erf form) on a BF16 tensor, rounded like the source.
__global__ void gelu_kernel(__nv_bfloat16 *__restrict__ y, int64_t total)
{
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const float v = Bf2F(y[i]);
        y[i] = F2Bf(0.5f * v *
                    (1.0f + erff(v * 0.70710678118654752440f)));
    }
}

// softmax over the router classes in FP32, RN-rounded to BF16 like
// torch.softmax on a BF16 logits tensor; the top-1 decision uses the BF16
// probability plus the FP32 balancing bias, and the skip class (the last one)
// is rewritten to expert 0 with weight 0.
__global__ void router_top1_kernel(const __nv_bfloat16 *__restrict__ logits,
                                   const float *__restrict__ balancing,
                                   int32_t *__restrict__ selected,
                                   float *__restrict__ selected_weight,
                                   int rows, int classes)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *lr = logits + static_cast<int64_t>(row) * classes;
    __shared__ float ssum[kNormThreads];
    __shared__ float smax[kNormThreads];
    float mx = -INFINITY;
    for (int c = threadIdx.x; c < classes; c += blockDim.x)
        mx = fmaxf(mx, Bf2F(lr[c]));
    smax[threadIdx.x] = mx;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            smax[threadIdx.x] = fmaxf(smax[threadIdx.x],
                                      smax[threadIdx.x + stride]);
        __syncthreads();
    }
    mx = smax[0];
    __syncthreads();
    float acc = 0.0f;
    for (int c = threadIdx.x; c < classes; c += blockDim.x)
        acc += expf(Bf2F(lr[c]) - mx);
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            ssum[threadIdx.x] += ssum[threadIdx.x + stride];
        __syncthreads();
    }
    const float den = ssum[0];
    if (threadIdx.x == 0)
    {
        int best = 0;
        float best_biased = -INFINITY;
        float best_prob = 0.0f;
        for (int c = 0; c < classes; ++c)
        {
            const float prob =
                Bf2F(F2Bf(expf(Bf2F(lr[c]) - mx) / den));
            const float biased = prob + balancing[c];
            if (biased > best_biased)
            {
                best_biased = biased;
                best = c;
                best_prob = prob;
            }
        }
        if (best == classes - 1)
        {
            selected[row] = 0;
            selected_weight[row] = 0.0f;
        }
        else
        {
            selected[row] = best;
            selected_weight[row] = best_prob;
        }
    }
}

// ── experts ────────────────────────────────────────────────────────────────

__global__ void bf16_to_f16_kernel(const __nv_bfloat16 *__restrict__ in,
                                   __half *__restrict__ out, int64_t total)
{
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        out[i] = __float2half_rn(Bf2F(in[i]));
}

// inter = silu(gate) * up in FP32, stored FP16 for the down projection.
__global__ void swiglu_kernel(const __half *gate, const __half *__restrict__ up,
                              __half *out, int64_t total)
{
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const float g = __half2float(gate[i]);
        const float u = __half2float(up[i]);
        out[i] = __float2half_rn(g / (1.0f + expf(-g)) * u);
    }
}

// out = bf16(down * route_weight)
__global__ void expert_weight_kernel(const __half *__restrict__ down,
                                     const float *__restrict__ weight,
                                     __nv_bfloat16 *__restrict__ out, int rows,
                                     int hidden)
{
    const int64_t total = static_cast<int64_t>(rows) * hidden;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        out[i] = F2Bf(__half2float(down[i]) * weight[i / hidden]);
}

// ── allocation helpers ─────────────────────────────────────────────────────

template <typename T>
cudaError_t Alloc(T **dst, std::uint64_t count)
{
    if (count == 0)
    {
        *dst = nullptr;
        return cudaSuccess;
    }
    return cudaMalloc(reinterpret_cast<void **>(dst),
                      static_cast<size_t>(count) * sizeof(T));
}

template <typename T>
void Release(T **p)
{
    if (*p) cudaFree(*p);
    *p = nullptr;
}

int GridFor(std::int64_t total, int threads = 256)
{
    const std::int64_t blocks = (total + threads - 1) / threads;
    return static_cast<int>(blocks > 65535 ? 65535 : (blocks < 1 ? 1 : blocks));
}

// One linear projection, either storage encoding. The int8 handle is invalid
// in an nvfp4/bf16 tree and the BF16 pointer is null in an int8 tree, so both
// present or both absent is a loader bug rather than a runtime choice.
cudaError_t RunZayaLinear(cudaStream_t stream, const __nv_bfloat16 *bf16_w,
                          const gemv::DenseWeight &i8_w,
                          const __nv_bfloat16 *x, int seq, int N, int K,
                          __nv_bfloat16 *y, float beta = 0.0f)
{
    if (i8_w.valid()) {
        if (!i8_w.is_int8() || bf16_w != nullptr)
            return cudaErrorInvalidValue;
        return gemv::RunLxGemmVecInt8(
            stream, static_cast<const int8_t *>(i8_w.d_data), i8_w.d_scale,
            x, seq, N, K, gemv::LxDtype::kBF16, 1.0f, y,
            gemv::LxDtype::kBF16, beta);
    }
    if (bf16_w == nullptr) return cudaErrorInvalidValue;
    return gemv::RunLxGemmVec(stream, bf16_w, x, seq, N, K,
                              gemv::LxDtype::kBF16, gemv::LxDtype::kBF16,
                              1.0f, y, gemv::LxDtype::kBF16, beta);
}

} // namespace

// ── session state ──────────────────────────────────────────────────────────

cudaError_t ZayaCcaState::Allocate(const ZayaDims &dims, int layer_count,
                                   cudaStream_t stream)
{
    Free();
    if (layer_count <= 0 || dims.conv_channels <= 0 || dims.conv_kernel <= 0)
        return cudaErrorInvalidValue;
    layers = layer_count;
    conv_kernel = dims.conv_kernel;
    conv_channels = dims.conv_channels;
    v_width = dims.kv_size / 2;
    const std::uint64_t hist =
        static_cast<std::uint64_t>(layers) * conv_kernel * conv_channels;
    const std::uint64_t vend =
        static_cast<std::uint64_t>(layers) * v_width;
    cudaError_t e = Alloc(&d_qk_history, hist);
    if (e != cudaSuccess) return e;
    e = Alloc(&d_v_delayed, vend);
    if (e != cudaSuccess)
    {
        Free();
        return e;
    }
    state_bytes = (hist + vend) * sizeof(__nv_bfloat16);
    Reset(stream);
    return cudaGetLastError();
}

void ZayaCcaState::Reset(cudaStream_t stream)
{
    if (d_qk_history)
        cudaMemsetAsync(d_qk_history, 0,
                        static_cast<size_t>(layers) * conv_kernel *
                            conv_channels * sizeof(__nv_bfloat16),
                        stream);
    if (d_v_delayed)
        cudaMemsetAsync(d_v_delayed, 0,
                        static_cast<size_t>(layers) * v_width *
                            sizeof(__nv_bfloat16),
                        stream);
}

void ZayaCcaState::Free()
{
    Release(&d_qk_history);
    Release(&d_v_delayed);
    layers = 0;
    conv_kernel = 0;
    conv_channels = 0;
    v_width = 0;
    state_bytes = 0;
}

cudaError_t ZayaKvCache::Allocate(const ZayaDims &dims, int layer_count,
                                  int max_total_tokens, cudaStream_t stream)
{
    (void)stream;
    Free();
    if (layer_count <= 0 || max_total_tokens <= 0 ||
        dims.kv_size <= 0 || dims.kv_heads <= 0 || dims.head_dim <= 0)
        return cudaErrorInvalidValue;
    geo = KvCacheGeometry::Make(KvCacheLayout::kPosMajor, max_total_tokens,
                                dims.kv_heads, dims.head_dim, layer_count);
    rows = 0;
    const std::uint64_t count = static_cast<std::uint64_t>(geo.Elements());
    cudaError_t e = Alloc(&d_k, count);
    if (e != cudaSuccess) return e;
    e = Alloc(&d_v, count);
    if (e != cudaSuccess)
    {
        Free();
        return e;
    }
    cache_bytes = count * sizeof(__nv_bfloat16) * 2;
    return cudaSuccess;
}

cudaError_t ZayaKvCache::EnsureCapacity(const ZayaDims &dims, int layer_count,
                                        int needed, cudaStream_t stream)
{
    if (needed <= 0 || layer_count <= 0) return cudaErrorInvalidValue;
    if (allocated() && layers() == layer_count && needed <= max_total())
        return cudaSuccess;
    if (!allocated() || layers() != layer_count)
    {
        int capacity = max_total() > 0 ? max_total() : 64;
        while (capacity < needed) capacity *= 2;
        return Allocate(dims, layer_count, capacity, stream);
    }

    // Grow without throwing away the prefix: callers use pos_base == kv.rows,
    // so a freshly zeroed/reused allocation here silently corrupts every later
    // attention step. Pos-major means [layer][pos][kv_heads*head_dim], so each
    // layer's live prefix is contiguous even though the layer stride grows.
    int capacity = max_total() > 0 ? max_total() : 64;
    while (capacity < needed) capacity *= 2;
    ZayaKvCache next;
    next.geo = KvCacheGeometry::Make(KvCacheLayout::kPosMajor, capacity,
                                     dims.kv_heads, dims.head_dim, layer_count);
    next.rows = rows;
    cudaError_t e = Alloc(&next.d_k, next.geo.Elements());
    if (e != cudaSuccess) return e;
    e = Alloc(&next.d_v, next.geo.Elements());
    if (e != cudaSuccess)
    {
        next.Free();
        return e;
    }
    next.cache_bytes = static_cast<std::uint64_t>(next.geo.Elements()) *
                       sizeof(__nv_bfloat16) * 2;

    const KvCacheGeometry old_geo = geo;
    const int copy_rows = rows < old_geo.capacity
                              ? rows
                              : static_cast<int>(old_geo.capacity);
    if (copy_rows > 0)
    {
        const size_t bytes = static_cast<size_t>(copy_rows) *
                             dims.kv_heads * dims.head_dim *
                             sizeof(__nv_bfloat16);
        for (int l = 0; l < layer_count; ++l)
        {
            e = cudaMemcpyAsync(
                next.d_k + next.geo.Offset(l, 0, 0), d_k + old_geo.Offset(l, 0, 0),
                bytes, cudaMemcpyDeviceToDevice, stream);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(
                    next.d_v + next.geo.Offset(l, 0, 0),
                    d_v + old_geo.Offset(l, 0, 0), bytes,
                    cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess)
            {
                next.Free();
                return e;
            }
        }
    }

    std::swap(d_k, next.d_k);
    std::swap(d_v, next.d_v);
    std::swap(geo, next.geo);
    std::swap(rows, next.rows);
    std::swap(cache_bytes, next.cache_bytes);
    next.Free();
    return cudaSuccess;
}

void ZayaKvCache::Free()
{
    Release(&d_k);
    Release(&d_v);
    geo = KvCacheGeometry{};
    rows = 0;
    cache_bytes = 0;
}

void ZayaWorkspace::Free()
{
    Release(&d_residual);
    Release(&d_normed);
    Release(&d_raw_qk);
    Release(&d_q);
    Release(&d_k);
    Release(&d_v);
    Release(&d_attn);
    Release(&d_branch);
    Release(&d_aux);
    Release(&d_conv_a);
    Release(&d_conv_b);
    Release(&d_router_state);
    Release(&d_router_prev);
    Release(&d_router_tmp);
    Release(&d_router_h1);
    Release(&d_router_h2);
    Release(&d_router_logits);
    Release(&d_route_ids);
    Release(&d_route_w);
    Release(&d_logits);
    Release(&d_ids);
    Release(&d_pos);
    Release(&d_x_h);
    Release(&d_gate);
    Release(&d_up);
    Release(&d_down);
    capacity = 0;
    conv_pad = 0;
    bytes = 0;
}

cudaError_t EnsureZayaWorkspace(ZayaWorkspace &ws, const ZayaDims &dims,
                                int seq)
{
    if (seq <= 0 || dims.hidden <= 0 || dims.conv_channels <= 0 ||
        dims.router_hidden <= 0 || dims.router_classes <= 0 ||
        dims.vocab <= 0)
        return cudaErrorInvalidValue;
    if (ws.capacity >= seq && ws.d_residual != nullptr) return cudaSuccess;
    ws.Free();
    const int pad = dims.conv_kernel > 0 ? dims.conv_kernel : 2;
    const std::uint64_t rows = static_cast<std::uint64_t>(seq);
    const std::uint64_t conv_rows = rows + pad;
    const std::uint64_t H = dims.hidden, Q = dims.q_size, KV = dims.kv_size,
                        C = dims.conv_channels, R = dims.router_hidden,
                        E = dims.router_classes, I = dims.intermediate;

    auto fail = [&](cudaError_t e) {
        ws.Free();
        return e;
    };
    cudaError_t e = Alloc(&ws.d_residual, rows * H);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_normed, rows * H);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_raw_qk, conv_rows * C);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_q, rows * Q);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_k, rows * KV);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_v, rows * KV);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_attn, rows * Q);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_branch, rows * H);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_aux, rows * H);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_conv_a, conv_rows * C);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_conv_b, conv_rows * C);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_router_state, rows * R);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_router_prev, rows * R);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_router_tmp, rows * R);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_router_h1, rows * R);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_router_h2, rows * R);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_router_logits, rows * E);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_route_ids, rows);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_route_w, rows);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_logits, static_cast<std::uint64_t>(dims.vocab));
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_ids, rows);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_pos, rows);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_x_h, rows * H);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_gate, rows * I);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_up, rows * I);
    if (e != cudaSuccess) return fail(e);
    e = Alloc(&ws.d_down, rows * H);
    if (e != cudaSuccess) return fail(e);

    ws.capacity = seq;
    ws.conv_pad = pad;
    ws.bytes = (rows * H * (4 + 2) + conv_rows * C * 2 * 3 + rows * Q * 2 * 2 +
                rows * KV * 2 * 2 + rows * R * 2 * 5 + rows * E * 2 +
                rows * (4 + 4 + 4 + 4) + rows * H * 2 * 4 + rows * I * 2 * 2 +
                static_cast<std::uint64_t>(dims.vocab) * 4);
    return cudaSuccess;
}

// ── kernels ────────────────────────────────────────────────────────────────

cudaError_t RunZayaInputAffine(cudaStream_t stream,
                               const __nv_bfloat16 *embed,
                               const __nv_bfloat16 *scale,
                               const __nv_bfloat16 *bias,
                               const int32_t *ids, float *out, int seq,
                               const ZayaDims &dims)
{
    if (!embed || !scale || !bias || !ids || !out || seq <= 0 ||
        dims.hidden <= 0)
        return cudaErrorInvalidValue;
    const std::int64_t total = static_cast<std::int64_t>(seq) * dims.hidden;
    input_affine_kernel<<<GridFor(total), 256, 0, stream>>>(
        embed, scale, bias, ids, out, seq, dims.hidden);
    return cudaGetLastError();
}

cudaError_t RunZayaInputAffineInt8(cudaStream_t stream,
                                   const gemv::DenseWeight &embed,
                                   const __nv_bfloat16 *scale,
                                   const __nv_bfloat16 *bias,
                                   const int32_t *ids, float *out, int seq,
                                   const ZayaDims &dims)
{
    if (!embed.valid() || !embed.is_int8() || !scale || !bias || !ids ||
        !out || seq <= 0 || dims.hidden <= 0)
        return cudaErrorInvalidValue;
    const std::int64_t total = static_cast<std::int64_t>(seq) * dims.hidden;
    input_affine_int8_kernel<<<GridFor(total), 256, 0, stream>>>(
        static_cast<const int8_t *>(embed.d_data), embed.d_scale, scale, bias,
        ids, out, seq, dims.hidden);
    return cudaGetLastError();
}

cudaError_t RunZayaRmsNorm(cudaStream_t stream, const float *x,
                           const __nv_bfloat16 *w, __nv_bfloat16 *out,
                           int rows, int hidden, float eps)
{
    if (!x || !w || !out || rows <= 0 || hidden <= 0) return cudaErrorInvalidValue;
    rmsnorm_f32_kernel<<<rows, kNormThreads, 0, stream>>>(x, w, out, rows,
                                                          hidden, eps);
    return cudaGetLastError();
}

cudaError_t RunZayaCca(cudaStream_t stream, const ZayaLayerWeights &lw,
                       const __nv_bfloat16 *x, int layer, int seq,
                       const ZayaDims &dims, ZayaCcaState &state,
                       ZayaWorkspace &ws)
{
    if (!x || seq <= 0 || ws.capacity < seq) return cudaErrorInvalidValue;
    if (!state.allocated() || layer < 0 || layer >= state.layers)
        return cudaErrorInvalidValue;
    const int H = dims.hidden, Q = dims.q_size, KV = dims.kv_size;
    const int C = dims.conv_channels, K = dims.conv_kernel;
    if (K != state.conv_kernel || C != state.conv_channels)
        return cudaErrorInvalidValue;
    const int hd = dims.head_dim, heads = dims.heads, kv_heads = dims.kv_heads;
    const int group = heads / kv_heads;
    const int cpg = C / (heads + kv_heads);
    const int pad = ws.conv_pad > 0 ? ws.conv_pad : K;
    const int vw = KV / 2;

    cudaError_t e = RunZayaLinear(stream, lw.q_proj, lw.q_proj_i8, x, seq, Q, H,
                                  ws.d_q);
    if (e != cudaSuccess) return e;
    e = RunZayaLinear(stream, lw.k_proj, lw.k_proj_i8, x, seq, KV, H,
                      ws.d_k);
    if (e != cudaSuccess) return e;

    // conv stream: [history (K rows) | current raw qk]
    e = cudaMemcpyAsync(ws.d_raw_qk,
                        state.d_qk_history +
                            static_cast<std::int64_t>(layer) * K * C,
                        static_cast<size_t>(K) * C * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;
    assemble_raw_qk_kernel<<<GridFor(static_cast<std::int64_t>(seq) * C), 256, 0,
                             stream>>>(ws.d_q, ws.d_k, ws.d_raw_qk, seq, Q, KV,
                                       pad);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    conv_depthwise_kernel<<<GridFor(static_cast<std::int64_t>(seq + K - 1) * C),
                            256, 0, stream>>>(
        ws.d_raw_qk, lw.conv_depthwise_w, lw.conv_depthwise_b, ws.d_conv_a,
        seq + K - 1, C, K);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    conv_grouped_kernel<<<GridFor(static_cast<std::int64_t>(seq) * C), 256, 0,
                          stream>>>(ws.d_conv_a, lw.conv_grouped_w,
                                    lw.conv_grouped_b, ws.d_conv_b, seq, C,
                                    cpg, K);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    qk_residual_q_kernel<<<GridFor(static_cast<std::int64_t>(seq) * Q), 256, 0,
                           stream>>>(ws.d_q, ws.d_k, ws.d_conv_b, ws.d_aux,
                                     ws.d_q, seq, Q, KV, C, hd, group);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    qk_residual_k_kernel<<<GridFor(static_cast<std::int64_t>(seq) * KV), 256,
                           0, stream>>>(ws.d_aux, ws.d_conv_b, ws.d_k, seq, Q,
                                        KV, C, hd, group);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // value path: current half from v_proj_current, delayed half one token back
    e = RunZayaLinear(stream, lw.v_current, lw.v_current_i8, x, seq, vw, H,
                      ws.d_aux);
    if (e != cudaSuccess) return e;
    e = RunZayaLinear(stream, lw.v_delayed, lw.v_delayed_i8, x, seq, vw, H,
                      ws.d_attn);
    if (e != cudaSuccess) return e;
    assemble_value_kernel<<<GridFor(static_cast<std::int64_t>(seq) * KV), 256,
                            0, stream>>>(
        ws.d_aux, ws.d_attn,
        state.d_v_delayed + static_cast<std::int64_t>(layer) * vw, ws.d_v, seq,
        vw);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // persist state: last K raw frames and the last delayed projection
    e = cudaMemcpyAsync(state.d_qk_history +
                            static_cast<std::int64_t>(layer) * K * C,
                        ws.d_raw_qk + static_cast<std::int64_t>(seq) * C,
                        static_cast<size_t>(K) * C * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(state.d_v_delayed +
                            static_cast<std::int64_t>(layer) * vw,
                        ws.d_attn + static_cast<std::int64_t>(seq - 1) * vw,
                        static_cast<size_t>(vw) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream);
    return e;
}

cudaError_t RunZayaQkL2NormRope(cudaStream_t stream, __nv_bfloat16 *q,
                                __nv_bfloat16 *k,
                                const __nv_bfloat16 *qk_temp,
                                const int32_t *positions, int seq,
                                const ZayaDims &dims)
{
    if (!q || !k || !qk_temp || !positions || seq <= 0) return cudaErrorInvalidValue;
    if (dims.head_dim > kMaxSharedHeadDim || dims.rotary_dim > dims.head_dim)
        return cudaErrorInvalidValue;
    const dim3 gridq(seq, dims.heads);
    qk_norm_rope_kernel<<<gridq, kNormThreads <= 128 ? kNormThreads : 128, 0,
                          stream>>>(q, k, qk_temp, positions, seq, dims.heads,
                                    dims.kv_heads, dims.head_dim,
                                    dims.rotary_dim, dims.rope_theta, false);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    const dim3 gridk(seq, dims.kv_heads);
    qk_norm_rope_kernel<<<gridk, kNormThreads <= 128 ? kNormThreads : 128, 0,
                          stream>>>(q, k, qk_temp, positions, seq, dims.heads,
                                    dims.kv_heads, dims.head_dim,
                                    dims.rotary_dim, dims.rope_theta, true);
    return cudaGetLastError();
}

cudaError_t RunZayaAttention(cudaStream_t stream, const __nv_bfloat16 *q,
                             const __nv_bfloat16 *k,
                             const __nv_bfloat16 *v, __nv_bfloat16 *out,
                             ZayaKvCache &cache, int layer, int seq,
                             int pos_base, const ZayaDims &dims)
{
    if (!q || !k || !v || !out || seq <= 0) return cudaErrorInvalidValue;
    if (!cache.allocated() || layer < 0 || layer >= cache.layers())
        return cudaErrorInvalidValue;
    if (pos_base < 0 || pos_base + seq > cache.max_total())
        return cudaErrorInvalidValue;
    const int kv_size = dims.kv_heads * dims.head_dim;
    if (kv_size != dims.kv_size) return cudaErrorInvalidValue;

    kv_store_kernel<<<GridFor(static_cast<std::int64_t>(seq) * kv_size), 256,
                      0, stream>>>(k, v, cache.d_k, cache.d_v, cache.geo,
                                   layer, seq, pos_base, kv_size);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    constexpr int kWarps = 4;
    const dim3 grid((dims.heads + kWarps - 1) / kWarps, seq);
    const float scale = 1.0f / sqrtf(static_cast<float>(dims.head_dim));
    attention_kernel<<<grid, kWarps * 32, 0, stream>>>(
        q, cache.d_k, cache.d_v, out, layer, cache.geo, seq, pos_base,
        dims.heads, dims.kv_heads, dims.head_dim, scale);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (cache.rows < pos_base + seq) cache.rows = pos_base + seq;
    return cudaSuccess;
}

cudaError_t RunZayaResidualAffine(
    cudaStream_t stream, const __nv_bfloat16 *branch, const float *residual,
    const __nv_bfloat16 *branch_scale, const __nv_bfloat16 *branch_bias,
    const __nv_bfloat16 *residual_scale, const __nv_bfloat16 *residual_bias,
    float *out, int rows, int hidden)
{
    if (!branch || !residual || !branch_scale || !branch_bias ||
        !residual_scale || !residual_bias || !out || rows <= 0 || hidden <= 0)
        return cudaErrorInvalidValue;
    residual_affine_kernel<<<GridFor(static_cast<std::int64_t>(rows) * hidden),
                             256, 0, stream>>>(
        branch, residual, branch_scale, branch_bias, residual_scale,
        residual_bias, out, rows, hidden);
    return cudaGetLastError();
}

cudaError_t RunZayaRoute(cudaStream_t stream, const ZayaLayerWeights &lw,
                         const __nv_bfloat16 *x,
                         const __nv_bfloat16 *prev_router_state,
                         __nv_bfloat16 *next_router_state,
                         int32_t *selected, float *selected_weight, int seq,
                         const ZayaDims &dims, ZayaWorkspace &ws)
{
    if (!x || !next_router_state || !selected || !selected_weight || seq <= 0 ||
        ws.capacity < seq)
        return cudaErrorInvalidValue;
    const int H = dims.hidden, R = dims.router_hidden,
              E = dims.router_classes;
    const std::int64_t rows_r = static_cast<std::int64_t>(seq) * R;

    // down projection with its bias as the gemv's beta seed
    fill_bias_kernel<<<GridFor(rows_r), 256, 0, stream>>>(
        next_router_state, lw.router_down_b, seq, R);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    e = gemv::RunLxGemmVec(stream, lw.router_down_w, x, seq, R, H,
                           gemv::LxDtype::kBF16, gemv::LxDtype::kBF16, 1.0f,
                           next_router_state, gemv::LxDtype::kBF16, 1.0f);
    if (e != cudaSuccess) return e;
    if (lw.router_state_scale && prev_router_state)
    {
        router_state_add_kernel<<<GridFor(rows_r), 256, 0, stream>>>(
            next_router_state, prev_router_state, lw.router_state_scale, seq,
            R);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }

    // router MLP: RMSNorm -> fc1 -> GELU -> fc2 -> GELU -> out_proj
    rmsnorm_bf16_kernel<<<seq, kNormThreads, 0, stream>>>(
        next_router_state, lw.router_norm_w, ws.d_router_tmp, seq, R,
        dims.rms_eps);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    fill_bias_kernel<<<GridFor(rows_r), 256, 0, stream>>>(
        ws.d_router_h1, lw.router_fc1_b, seq, R);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    e = gemv::RunLxGemmVec(stream, lw.router_fc1_w, ws.d_router_tmp, seq, R, R,
                           gemv::LxDtype::kBF16, gemv::LxDtype::kBF16, 1.0f,
                           ws.d_router_h1, gemv::LxDtype::kBF16, 1.0f);
    if (e != cudaSuccess) return e;
    gelu_kernel<<<GridFor(rows_r), 256, 0, stream>>>(ws.d_router_h1, rows_r);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    fill_bias_kernel<<<GridFor(rows_r), 256, 0, stream>>>(
        ws.d_router_h2, lw.router_fc2_b, seq, R);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    e = gemv::RunLxGemmVec(stream, lw.router_fc2_w, ws.d_router_h1, seq, R, R,
                           gemv::LxDtype::kBF16, gemv::LxDtype::kBF16, 1.0f,
                           ws.d_router_h2, gemv::LxDtype::kBF16, 1.0f);
    if (e != cudaSuccess) return e;
    gelu_kernel<<<GridFor(rows_r), 256, 0, stream>>>(ws.d_router_h2, rows_r);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    e = gemv::RunLxGemmVec(stream, lw.router_out_w, ws.d_router_h2, seq, E, R,
                           gemv::LxDtype::kBF16, gemv::LxDtype::kBF16, 1.0f,
                           ws.d_router_logits, gemv::LxDtype::kBF16, 0.0f);
    if (e != cudaSuccess) return e;

    router_top1_kernel<<<seq, kNormThreads, 0, stream>>>(
        ws.d_router_logits, lw.router_balancing, selected, selected_weight, seq,
        E);
    return cudaGetLastError();
}

cudaError_t RunZayaExpert(cudaStream_t stream, const ZayaLayerWeights &lw,
                          const __nv_bfloat16 *x, const int32_t *selected,
                          const float *selected_weight, __nv_bfloat16 *out,
                          int seq, const ZayaDims &dims, ZayaWorkspace &ws)
{
    if (!x || !selected || !selected_weight || !out || seq <= 0 ||
        ws.capacity < seq)
        return cudaErrorInvalidValue;
    const int H = dims.hidden, I = dims.intermediate, E = dims.experts;

    bf16_to_f16_kernel<<<GridFor(static_cast<std::int64_t>(seq) * H), 256, 0,
                         stream>>>(x, ws.d_x_h,
                                   static_cast<std::int64_t>(seq) * H);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    const bool has_i8 = lw.d_gate_i8_rows != nullptr ||
                        lw.d_up_i8_rows != nullptr ||
                        lw.d_down_i8_rows != nullptr;
    if (has_i8) {
        if (!lw.d_gate_i8_rows || !lw.d_up_i8_rows || !lw.d_down_i8_rows)
            return cudaErrorInvalidValue;
        e = gemv::RunLxGemmVecInt8Experts(
            stream, lw.d_gate_i8_rows, selected, ws.d_x_h, seq, I, H,
            gemv::LxDtype::kF16, 1.0f, ws.d_gate, gemv::LxDtype::kF16, 0.0f);
        if (e != cudaSuccess) return e;
        e = gemv::RunLxGemmVecInt8Experts(
            stream, lw.d_up_i8_rows, selected, ws.d_x_h, seq, I, H,
            gemv::LxDtype::kF16, 1.0f, ws.d_up, gemv::LxDtype::kF16, 0.0f);
        if (e != cudaSuccess) return e;
        const std::int64_t inter = static_cast<std::int64_t>(seq) * I;
        swiglu_kernel<<<GridFor(inter), 256, 0, stream>>>(
            ws.d_gate, ws.d_up, ws.d_gate, inter);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = gemv::RunLxGemmVecInt8Experts(
            stream, lw.d_down_i8_rows, selected, ws.d_gate, seq, H, I,
            gemv::LxDtype::kF16, 1.0f, ws.d_down, gemv::LxDtype::kF16, 0.0f);
        if (e != cudaSuccess) return e;
        expert_weight_kernel<<<GridFor(static_cast<std::int64_t>(seq) * H),
                               256, 0, stream>>>(ws.d_down, selected_weight,
                                                out, seq, H);
        return cudaGetLastError();
    }

    if (!lw.d_gate_rows || !lw.d_up_rows || !lw.d_down_rows)
        return cudaErrorInvalidValue;
    const bool has_residual = lw.d_gate_res_rows != nullptr ||
                              lw.d_up_res_rows != nullptr ||
                              lw.d_down_res_rows != nullptr;
    if (has_residual &&
        (!lw.d_gate_res_rows || !lw.d_up_res_rows || !lw.d_down_res_rows))
        return cudaErrorInvalidValue;

    for (int start = 0; start < seq; start += kExpertBatchMax)
    {
        const int count =
            (seq - start < kExpertBatchMax) ? (seq - start) : kExpertBatchMax;
        const __half *xr = ws.d_x_h + static_cast<std::int64_t>(start) * H;
        __half *gr = ws.d_gate + static_cast<std::int64_t>(start) * I;
        __half *ur = ws.d_up + static_cast<std::int64_t>(start) * I;
        __half *dr = ws.d_down + static_cast<std::int64_t>(start) * H;
        const int32_t *ids = selected + start;

        e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatchIds(
            stream, xr, ids, lw.d_gate_rows, 0, E, count, H, gr, H, I);
        if (e != cudaSuccess) return e;
        if (has_residual) {
            e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatchIds(
                stream, xr, ids, lw.d_gate_res_rows, 0, E, count, H, gr, H,
                I, true);
            if (e != cudaSuccess) return e;
        }
        e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatchIds(
            stream, xr, ids, lw.d_up_rows, 0, E, count, H, ur, H, I);
        if (e != cudaSuccess) return e;
        if (has_residual) {
            e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatchIds(
                stream, xr, ids, lw.d_up_res_rows, 0, E, count, H, ur, H,
                I, true);
            if (e != cudaSuccess) return e;
        }
        const std::int64_t inter = static_cast<std::int64_t>(count) * I;
        swiglu_kernel<<<GridFor(inter), 256, 0, stream>>>(gr, ur, gr, inter);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatchIds(
            stream, gr, ids, lw.d_down_rows, 0, E, count, I, dr, I, H);
        if (e != cudaSuccess) return e;
        if (has_residual) {
            e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatchIds(
                stream, gr, ids, lw.d_down_res_rows, 0, E, count, I, dr, I,
                H, true);
            if (e != cudaSuccess) return e;
        }
    }

    expert_weight_kernel<<<GridFor(static_cast<std::int64_t>(seq) * H), 256, 0,
                           stream>>>(ws.d_down, selected_weight, out, seq, H);
    return cudaGetLastError();
}

// ── session ────────────────────────────────────────────────────────────────

cudaError_t ZayaSession::Allocate(const ZayaDims &dims, int layer_count,
                                  int max_total_tokens, cudaStream_t stream)
{
    Free();
    layers = layer_count;
    cudaError_t e = cca.Allocate(dims, layer_count, stream);
    if (e != cudaSuccess)
    {
        Free();
        return e;
    }
    e = kv.Allocate(dims, layer_count, max_total_tokens, stream);
    if (e != cudaSuccess)
    {
        Free();
        return e;
    }
    return cudaSuccess;
}

cudaError_t ZayaSession::EnsureCapacity(const ZayaDims &dims, int layer_count,
                                       int needed, cudaStream_t stream)
{
    if (needed <= 0 || layer_count <= 0) return cudaErrorInvalidValue;
    if (allocated() && layers == layer_count && needed <= kv.max_total())
        return cudaSuccess;
    // The CCA state is prompt-independent (it is carried per request), but it
    // must survive a cache growth, so only the cache is reallocated when the
    // convolution state already exists.
    if (!cca.allocated() || layers != layer_count ||
        cca.layers != layer_count)
    {
        const cudaError_t ce = cca.Allocate(dims, layer_count, stream);
        if (ce != cudaSuccess) return ce;
    }
    const cudaError_t ke =
        kv.EnsureCapacity(dims, layer_count, needed, stream);
    if (ke != cudaSuccess) return ke;
    layers = layer_count;
    return cudaSuccess;
}

void ZayaSession::Reset(cudaStream_t stream)
{
    kv.rows = 0;
    cca.Reset(stream);
}

void ZayaSession::Free()
{
    kv.Free();
    cca.Free();
    ws.Free();
    layers = 0;
}

// ── forward / generation ───────────────────────────────────────────────────

cudaError_t RunZayaForward(cudaStream_t stream, const ZayaPinnedWeights &pw,
                           const int32_t *ids, int seq, int pos_base,
                           ZayaSession &session, ZayaWorkspace &ws,
                           const ZayaForwardOutput &out)
{
    if (!ids || seq <= 0 || pos_base < 0) return cudaErrorInvalidValue;
    if (pw.layers.empty() ||
        (pw.embed == nullptr && !pw.embed_i8.valid()) ||
        pw.final_norm == nullptr || pw.input_scale == nullptr ||
        pw.input_bias == nullptr)
        return cudaErrorInvalidValue;
    const ZayaDims dims = DimsFromTopology(pw.top);
    const int layers = static_cast<int>(pw.layers.size());
    if (dims.hidden <= 0 || dims.q_size <= 0 || dims.kv_size <= 0)
        return cudaErrorInvalidValue;

    const int need = pos_base + seq + 8;
    cudaError_t e = session.EnsureCapacity(dims, layers, need, stream);
    if (e != cudaSuccess) return e;
    if (ws.capacity < seq)
    {
        e = EnsureZayaWorkspace(ws, dims, seq);
        if (e != cudaSuccess) return e;
    }
    if (ws.capacity < seq) return cudaErrorInvalidValue;

    e = cudaMemcpyAsync(ws.d_ids, ids,
                        static_cast<size_t>(seq) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;
    // absolute positions; a decode step continues from the cached rows
    {
        std::vector<int32_t> pos(static_cast<size_t>(seq));
        for (int t = 0; t < seq; ++t) pos[static_cast<size_t>(t)] = pos_base + t;
        e = cudaMemcpyAsync(ws.d_pos, pos.data(),
                            static_cast<size_t>(seq) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
    }

    e = pw.embed_i8.valid()
             ? RunZayaInputAffineInt8(stream, pw.embed_i8, pw.input_scale,
                                      pw.input_bias, ws.d_ids, ws.d_residual,
                                      seq, dims)
             : RunZayaInputAffine(stream, pw.embed, pw.input_scale,
                                  pw.input_bias, ws.d_ids, ws.d_residual,
                                  seq, dims);
    if (e != cudaSuccess) return e;

    // The router hidden state spans adjacent layers for the current forward
    // pass only; the two workspace buffers ping-pong backwards.
    __nv_bfloat16 *prev_router = nullptr;
    __nv_bfloat16 *next_router = ws.d_router_state;
    for (int l = 0; l < layers; ++l)
    {
        const ZayaLayerWeights &lw = pw.layers[static_cast<size_t>(l)];
        e = RunZayaRmsNorm(stream, ws.d_residual, lw.input_norm, ws.d_normed,
                           seq, dims.hidden, dims.rms_eps);
        if (e != cudaSuccess) return e;
        e = RunZayaCca(stream, lw, ws.d_normed, l, seq, dims, session.cca, ws);
        if (e != cudaSuccess) return e;
        e = RunZayaQkL2NormRope(stream, ws.d_q, ws.d_k, lw.qk_temp, ws.d_pos,
                                seq, dims);
        if (e != cudaSuccess) return e;
        e = RunZayaAttention(stream, ws.d_q, ws.d_k, ws.d_v, ws.d_attn,
                             session.kv, l, seq, pos_base, dims);
        if (e != cudaSuccess) return e;
        e = RunZayaLinear(stream, lw.o_proj, lw.o_proj_i8, ws.d_attn, seq,
                      dims.hidden, dims.q_size, ws.d_branch);
        if (e != cudaSuccess) return e;
        e = RunZayaResidualAffine(
            stream, ws.d_branch, ws.d_residual, lw.post_attn_hidden_scale,
            lw.post_attn_hidden_bias, lw.post_attn_residual_scale,
            lw.post_attn_residual_bias, ws.d_residual, seq, dims.hidden);
        if (e != cudaSuccess) return e;

        e = RunZayaRmsNorm(stream, ws.d_residual, lw.post_attention_norm,
                           ws.d_normed, seq, dims.hidden, dims.rms_eps);
        if (e != cudaSuccess) return e;
        e = RunZayaRoute(stream, lw, ws.d_normed, prev_router, next_router,
                         ws.d_route_ids, ws.d_route_w, seq, dims, ws);
        if (e != cudaSuccess) return e;
        e = RunZayaExpert(stream, lw, ws.d_normed, ws.d_route_ids, ws.d_route_w,
                          ws.d_branch, seq, dims, ws);
        if (e != cudaSuccess) return e;
        e = RunZayaResidualAffine(
            stream, ws.d_branch, ws.d_residual, lw.post_mlp_hidden_scale,
            lw.post_mlp_hidden_bias, lw.post_mlp_residual_scale,
            lw.post_mlp_residual_bias, ws.d_residual, seq, dims.hidden);
        if (e != cudaSuccess) return e;
        if (out.layer_trace != nullptr && l < out.trace_layers)
        {
            e = cudaMemcpyAsync(
                out.layer_trace +
                    static_cast<std::int64_t>(l) * seq * dims.hidden,
                ws.d_residual,
                static_cast<size_t>(seq) * dims.hidden * sizeof(float),
                cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) return e;
        }

        prev_router = next_router;
        next_router = (next_router == ws.d_router_state) ? ws.d_router_prev
                                                         : ws.d_router_state;
    }

    e = RunZayaRmsNorm(stream, ws.d_residual, pw.final_norm, ws.d_normed, seq,
                       dims.hidden, dims.rms_eps);
    if (e != cudaSuccess) return e;
    if (out.logits == nullptr) return cudaSuccess;

    // Tied embedding LM head, final position only, FP32 accumulation.
    if (pw.embed_i8.valid()) {
        if (!pw.embed_i8.is_int8()) return cudaErrorInvalidValue;
        return gemv::RunLxGemmVecInt8(
            stream, static_cast<const int8_t *>(pw.embed_i8.d_data),
            pw.embed_i8.d_scale,
            ws.d_normed + static_cast<std::int64_t>(seq - 1) * dims.hidden,
            1, dims.vocab, dims.hidden, gemv::LxDtype::kBF16, 1.0f,
            out.logits, gemv::LxDtype::kF32, 0.0f);
    }
    return gemv::RunLxGemmVec(
        stream, pw.embed,
        ws.d_normed + static_cast<std::int64_t>(seq - 1) * dims.hidden, 1,
        dims.vocab, dims.hidden, gemv::LxDtype::kBF16,
        gemv::LxDtype::kBF16, 1.0f, out.logits, gemv::LxDtype::kF32, 0.0f);
}

cudaError_t RunZayaGeneration(cudaStream_t stream, const ZayaPinnedWeights &pw,
                              const std::vector<int32_t> &prompt, int max_new,
                              const std::vector<int32_t> &eos_ids,
                              ZayaSession &session, ZayaGenerationResult &out,
                              lsxcommon::sample::ISampler &sampler,
                              const lsxcommon::GenerationStream *gs)
{
    out = ZayaGenerationResult{};
    const ZayaDims dims = DimsFromTopology(pw.top);
    const int layers = static_cast<int>(pw.layers.size());
    if (dims.hidden <= 0 || dims.vocab <= 0 || layers <= 0 || prompt.empty())
    {
        out.error_msg = "invalid topology or empty prompt";
        return cudaSuccess;
    }
    if (max_new <= 0)
    {
        out.ok = true;
        out.resident_bytes = pw.resident_bytes + session.Bytes();
        return cudaSuccess;
    }
    if (pw.top.max_position_embeddings > 0 &&
        static_cast<int>(prompt.size()) + max_new >
            pw.top.max_position_embeddings)
        return cudaErrorInvalidValue;

    // One request = one session: independent prompts never inherit a stale
    // convolution/KV state.
    cudaError_t e = session.EnsureCapacity(dims, layers,
                                           static_cast<int>(prompt.size()) +
                                               max_new + 8,
                                           stream);
    if (e != cudaSuccess)
    {
        out.error_msg = "session allocation failed";
        return e;
    }
    session.Reset(stream);
    if (session.ws.capacity < static_cast<int>(prompt.size()))
    {
        e = EnsureZayaWorkspace(session.ws, dims,
                                static_cast<int>(prompt.size()));
        if (e != cudaSuccess)
        {
            out.error_msg = "workspace allocation failed";
            return e;
        }
    }
    if (session.ws.capacity < static_cast<int>(prompt.size()))
        return cudaErrorInvalidValue;

    // Per-step device scratch for the sampled id and its raw max logit.
    int32_t *d_tok = nullptr;
    float *d_maxv = nullptr;
    e = cudaMalloc(reinterpret_cast<void **>(&d_tok), sizeof(int32_t));
    if (e != cudaSuccess) return e;
    e = cudaMalloc(reinterpret_cast<void **>(&d_maxv), sizeof(float));
    if (e != cudaSuccess)
    {
        cudaFree(d_tok);
        return e;
    }

    cudaEvent_t t_start = nullptr, t_ttft = nullptr, t_stop = nullptr;
    cudaEventCreate(&t_start);
    cudaEventCreate(&t_ttft);
    cudaEventCreate(&t_stop);
    cudaEventRecord(t_start, stream);

    ZayaForwardOutput fo;
    fo.logits = session.ws.d_logits;
    auto release = [&](cudaError_t code, const char *what) -> cudaError_t {
        out.ok = false;
        if (out.error_msg.empty())
            out.error_msg = std::string(what) + ": " + cudaGetErrorString(code);
        if (t_stop) cudaEventDestroy(t_stop);
        if (t_ttft) cudaEventDestroy(t_ttft);
        if (t_start) cudaEventDestroy(t_start);
        if (d_tok) cudaFree(d_tok);
        if (d_maxv) cudaFree(d_maxv);
        return code;
    };

    int32_t tok = -1;
    float maxv = 0.0f;
    int generated = 0;
    bool eos_terminated = false;

    while (generated < max_new)
    {
        // Prefill occupies rows [0, prompt.size()); every later step appends the
        // token sampled from the previous step at pos_base == kv.rows.
        const bool prefill = (generated == 0);
        e = prefill ? RunZayaForward(stream, pw, prompt.data(),
                                     static_cast<int>(prompt.size()), 0,
                                     session, session.ws, fo)
                    : RunZayaForward(stream, pw, &tok, 1, session.kv.rows,
                                     session, session.ws, fo);
        if (e != cudaSuccess) return release(e, "forward");
        e = sampler.Sample(stream, session.ws.d_logits, dims.vocab,
                           lsxcommon::sample::LogitType::kF32, d_tok, d_maxv);
        if (e != cudaSuccess) return release(e, "sample");
        e = cudaMemcpyAsync(&tok, d_tok, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) return release(e, "token copy");
        e = cudaMemcpyAsync(&maxv, d_maxv, sizeof(float),
                            cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) return release(e, "logit copy");
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return release(e, "token fence");

        if (generated == 0)
        {
            out.first_token = tok;
            cudaEventRecord(t_ttft, stream);
        }
        out.tokens.push_back(tok);
        // An EOS token is RETAINED in `tokens` but never streamed: the stream
        // contract every family follows is "the emitted ids equal gen_tokens
        // with the trailing EOS removed". Emitting it first and stopping after
        // made the stream one token longer than the contract allowed
        // (measured by test_zaya_moe_selfcheck).
        bool stop = false;
        if (!eos_ids.empty())
            for (int32_t id : eos_ids)
                if (tok == id) stop = true;
        if (stop)
        {
            eos_terminated = true;
            ++generated;
            break;
        }
        if (gs)
        {
            gs->Emit(static_cast<std::uint32_t>(tok),
                     static_cast<std::uint32_t>(generated), maxv);
            if (gs->Aborted()) break;
        }
        ++generated;
    }

    out.final_logits.resize(static_cast<size_t>(dims.vocab));
    e = cudaMemcpyAsync(out.final_logits.data(), session.ws.d_logits,
                        static_cast<size_t>(dims.vocab) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
    if (e != cudaSuccess) return release(e, "logits copy");
    cudaEventRecord(t_stop, stream);
    e = cudaEventSynchronize(t_stop);
    if (e != cudaSuccess) return release(e, "logits fence");

    float ms_total = 0.0f, ms_ttft = 0.0f;
    cudaEventElapsedTime(&ms_total, t_start, t_stop);
    ms_ttft = ms_total;
    if (!out.tokens.empty()) cudaEventElapsedTime(&ms_ttft, t_start, t_ttft);
    cudaEventDestroy(t_stop);
    cudaEventDestroy(t_ttft);
    cudaEventDestroy(t_start);
    cudaFree(d_tok);
    cudaFree(d_maxv);

    out.ok = true;
    out.eos_terminated = eos_terminated;
    out.ttft_ms = static_cast<double>(ms_ttft);
    out.total_ms = static_cast<double>(ms_total);
    out.resident_bytes = pw.resident_bytes + session.Bytes();
    return cudaSuccess;
}

} // namespace zaya
} // namespace lsxcommon

// Ling-3.3-flash kernels: KDA, sparse absorbed MLA + CSA indexer,
// group-limited router, resident base+residual projection and epilogues.
#include "lsxcommon/ling_moe_flash_kernels.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace lsxcommon::ling_flash {
namespace {

__device__ __forceinline__ float sigmoid_f(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f(float x)
{
    return x * sigmoid_f(x);
}

__device__ __forceinline__ float bf16_bits_to_float(uint16_t b)
{
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

__global__ void rmsnorm_kernel(const __half *__restrict__ x,
                               const __half *__restrict__ w,
                               __half *__restrict__ out, int hidden,
                               float eps)
{
    const int r = blockIdx.x;
    const __half *row = x + static_cast<int64_t>(r) * hidden;
    __shared__ float red[256];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = __half2float(row[i]);
        acc += v * v;
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / static_cast<float>(hidden) + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = __half2float(row[i]) * inv * __half2float(w[i]);
        out[static_cast<int64_t>(r) * hidden + i] = __float2half(v);
    }
}

__global__ void conv_decode_kernel(__half *__restrict__ hist,
                                   const __half *__restrict__ cur,
                                   const __half *__restrict__ weight,
                                   __half *__restrict__ out, int channels,
                                   int kernel, bool apply_silu)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int taps = kernel - 1;
    float acc = 0.0f;
    for (int i = 0; i < taps; ++i)
        acc += __half2float(hist[static_cast<int64_t>(i) * channels + c]) *
               __half2float(weight[static_cast<int64_t>(c) * kernel + i]);
    acc += __half2float(cur[c]) *
           __half2float(weight[static_cast<int64_t>(c) * kernel + taps]);
    out[c] = __float2half(apply_silu ? silu_f(acc) : acc);
    for (int i = 0; i + 1 < taps; ++i)
        hist[static_cast<int64_t>(i) * channels + c] =
            hist[static_cast<int64_t>(i + 1) * channels + c];
    hist[static_cast<int64_t>(taps - 1) * channels + c] = cur[c];
}

__global__ void l2norm_qk_kernel(__half *__restrict__ q, __half *__restrict__ k,
                                 int dim, float q_scale, int heads)
{
    const int blk = blockIdx.x;
    __half *row = blk < heads
                      ? q + static_cast<int64_t>(blk) * dim
                      : k + static_cast<int64_t>(blk - heads) * dim;
    __shared__ float red[256];
    float acc = 0.0f;
    if (threadIdx.x < dim) {
        const float v = __half2float(row[threadIdx.x]);
        acc = v * v;
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x < dim) {
        const float norm = sqrtf(red[0] + 1e-6f);
        const float sc = blk < heads ? q_scale : 1.0f;
        row[threadIdx.x] =
            __float2half(__half2float(row[threadIdx.x]) / norm * sc);
    }
}

__global__ void kda_gating_kernel(const __half *__restrict__ b,
                                  const __half *__restrict__ f,
                                  const float *__restrict__ a_log,
                                  const float *__restrict__ dt_bias,
                                  float *__restrict__ beta,
                                  float *__restrict__ decay, int heads,
                                  int dim, float lower_bound)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * dim) return;
    const int h = idx / dim;
    if (idx % dim == 0) beta[h] = sigmoid_f(__half2float(b[h]));
    const float dt = __half2float(f[idx]) + dt_bias[idx];
    decay[idx] = expf(lower_bound * sigmoid_f(expf(a_log[h]) * dt));
}

__global__ void kda_step_kernel(const __half *__restrict__ q,
                                const __half *__restrict__ k,
                                const __half *__restrict__ v,
                                const float *__restrict__ beta,
                                const float *__restrict__ decay,
                                float *__restrict__ state,
                                __half *__restrict__ out, int heads, int dim)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= dim) return;
    extern __shared__ float sh[];
    float *col = sh;  // [dim][dim] for this head
    const float *src = state + static_cast<int64_t>(h) * dim * dim;
    for (int l = threadIdx.x; l < dim * dim; l += blockDim.x)
        col[l] = src[l];
    __syncthreads();
    for (int l = 0; l < dim; ++l)
        col[static_cast<int64_t>(l) * dim + d] *= decay[h * dim + l];
    __syncthreads();
    float kv = 0.0f;
    for (int l = 0; l < dim; ++l)
        kv += col[static_cast<int64_t>(l) * dim + d] *
              __half2float(k[h * dim + l]);
    const float delta = beta[h] * (__half2float(v[h * dim + d]) - kv);
    for (int l = 0; l < dim; ++l)
        col[static_cast<int64_t>(l) * dim + d] +=
            __half2float(k[h * dim + l]) * delta;
    __syncthreads();
    float acc = 0.0f;
    for (int l = 0; l < dim; ++l)
        acc += col[static_cast<int64_t>(l) * dim + d] *
               __half2float(q[h * dim + l]);
    out[h * dim + d] = __float2half(acc);
    float *dst = state + static_cast<int64_t>(h) * dim * dim;
    for (int l = threadIdx.x; l < dim * dim; l += blockDim.x)
        dst[l] = col[l];
}

__global__ void rmsnorm_gated_kernel(const __half *__restrict__ core,
                                     const __half *__restrict__ gate,
                                     const __half *__restrict__ w,
                                     __half *__restrict__ out, int dim,
                                     float eps)
{
    const int h = blockIdx.x;
    __shared__ float red[256];
    const __half *row = core + static_cast<int64_t>(h) * dim;
    float acc = 0.0f;
    if (threadIdx.x < dim) {
        const float v = __half2float(row[threadIdx.x]);
        acc = v * v;
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x < dim) {
        const int64_t at = static_cast<int64_t>(h) * dim + threadIdx.x;
        const float v = __half2float(row[threadIdx.x]) *
                        rsqrtf(red[0] / static_cast<float>(dim) + eps);
        const float g = sigmoid_f(__half2float(gate[at]));
        out[at] = __float2half(v * __half2float(w[threadIdx.x]) * g);
    }
}

__global__ void rope_q_kernel(__half *__restrict__ q, int head_dim,
                              int rope_dim, int pos, double theta)
{
    const int h = blockIdx.x;
    const int half = rope_dim / 2;
    const int i = threadIdx.x;
    if (i >= half) return;
    const double freq = pow(theta, -2.0 * static_cast<double>(i) /
                                         static_cast<double>(rope_dim));
    const double ang = static_cast<double>(pos) * freq;
    const float c = static_cast<float>(cos(ang));
    const float s = static_cast<float>(sin(ang));
    const int base = h * head_dim + head_dim - rope_dim + 2 * i;
    const float x0 = __half2float(q[base]);
    const float x1 = __half2float(q[base + 1]);
    q[base] = __float2half(x0 * c - x1 * s);
    q[base + 1] = __float2half(x1 * c + x0 * s);
}

__global__ void rope_k_kernel(__half *__restrict__ k, int rope_dim, int pos,
                              double theta)
{
    const int half = rope_dim / 2;
    const int i = threadIdx.x;
    if (i >= half) return;
    const double freq = pow(theta, -2.0 * static_cast<double>(i) /
                                         static_cast<double>(rope_dim));
    const double ang = static_cast<double>(pos) * freq;
    const float c = static_cast<float>(cos(ang));
    const float s = static_cast<float>(sin(ang));
    const int base = 2 * i;
    const float x0 = __half2float(k[base]);
    const float x1 = __half2float(k[base + 1]);
    k[base] = __float2half(x0 * c - x1 * s);
    k[base + 1] = __float2half(x1 * c + x0 * s);
}

__global__ void rope_cossin_kernel(int pos, int rope_dim, double theta,
                                   float *cos_out, float *sin_out)
{
    const int half = rope_dim / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    const double freq = pow(theta, -2.0 * static_cast<double>(i) /
                                         static_cast<double>(rope_dim));
    const double ang = static_cast<double>(pos) * freq;
    cos_out[i] = static_cast<float>(cos(ang));
    sin_out[i] = static_cast<float>(sin(ang));
}

__global__ void rotate_leading_kernel(__half *__restrict__ x, const float *cos,
                                      const float *sin, int dim, int rotary_dim)
{
    const int row = blockIdx.x;
    const int i = threadIdx.x;
    const int half = rotary_dim / 2;
    if (i >= half) return;
    __half *p = x + static_cast<int64_t>(row) * dim + 2 * i;
    const float x0 = __half2float(p[0]);
    const float x1 = __half2float(p[1]);
    const float c = cos[i];
    const float s = sin[i];
    p[0] = __float2half(x0 * c - x1 * s);
    p[1] = __float2half(x1 * c + x0 * s);
}

__global__ void router_topk_kernel(const uint8_t *__restrict__ gate_bf16,
                                   const float *__restrict__ bias,
                                   const __half *__restrict__ x, int experts,
                                   int top_k, int n_group, int topk_group,
                                   int hidden, float routed_scale,
                                   moe::MoERoutedSlot *__restrict__ slots)
{
    extern __shared__ float sh[];
    float *s_scores = sh;              // [experts] raw sigmoid
    float *s_choice = sh + experts;    // [experts] sigmoid + bias
    float *s_gscore = s_choice + experts;  // [n_group]
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        float dot = 0.0f;
        for (int h = 0; h < hidden; ++h) {
            const uint16_t gb =
                static_cast<uint16_t>(gate_bf16[static_cast<int64_t>(e) *
                                                    hidden * 2 +
                                                h * 2]) |
                (static_cast<uint16_t>(gate_bf16[static_cast<int64_t>(e) *
                                                     hidden * 2 +
                                                 h * 2 + 1])
                 << 8);
            dot += bf16_bits_to_float(gb) * __half2float(x[h]);
        }
        const float s = sigmoid_f(dot);
        s_scores[e] = s;
        s_choice[e] = s + bias[e];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int gsize = experts / n_group;
        for (int g = 0; g < n_group; ++g) {
            float b0 = -1e30f, b1 = -1e30f;
            for (int j = 0; j < gsize; ++j) {
                const float v = s_choice[g * gsize + j];
                if (v > b0) {
                    b1 = b0;
                    b0 = v;
                } else if (v > b1) {
                    b1 = v;
                }
            }
            s_gscore[g] = b0 + b1;
        }
        bool gsel[32];
        for (int g = 0; g < n_group; ++g) gsel[g] = false;
        for (int k = 0; k < topk_group; ++k) {
            int best = -1;
            float bestv = -1e30f;
            for (int g = 0; g < n_group; ++g) {
                if (gsel[g]) continue;
                if (s_gscore[g] > bestv) {
                    bestv = s_gscore[g];
                    best = g;
                }
            }
            if (best >= 0) gsel[best] = true;
        }
        float chosen_w[16];
        int chosen_e[16];
        for (int k = 0; k < top_k; ++k) {
            int best = -1;
            float bestv = -1e30f;
            for (int e = 0; e < experts; ++e) {
                if (!gsel[e / gsize]) continue;
                bool taken = false;
                for (int j = 0; j < k; ++j)
                    if (chosen_e[j] == e) taken = true;
                if (taken) continue;
                if (s_choice[e] > bestv) {
                    bestv = s_choice[e];
                    best = e;
                }
            }
            chosen_e[k] = best;
            chosen_w[k] = best >= 0 ? s_scores[best] : 0.0f;
        }
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum += chosen_w[k];
        for (int k = 0; k < top_k; ++k) {
            slots[k].eid = chosen_e[k];
            slots[k].coeff = sum > 0.0f ? chosen_w[k] / sum * routed_scale
                                       : 0.0f;
        }
    }
}

__global__ void swiglu_kernel(const __half *__restrict__ gate,
                              const __half *__restrict__ up,
                              __half *__restrict__ out, int n, float limit)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = __half2float(gate[i]);
    const float u = __half2float(up[i]);
    float v = silu_f(g);
    if (limit > 0.0f) {
        v = fminf(v, limit);
        v *= fminf(fmaxf(u, -limit), limit);
    } else {
        v *= u;
    }
    out[i] = __float2half(v);
}

__global__ void embed_kernel(const __half *__restrict__ table, int32_t id,
                             __half *__restrict__ out, int hidden)
{
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        out[i] = table[static_cast<int64_t>(id) * hidden + i];
}

__global__ void add_routed_shared_kernel(const __half *__restrict__ resid,
                                         const __half *__restrict__ shared,
                                         const float *__restrict__ routed,
                                         __half *__restrict__ out, int hidden)
{
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        out[i] = __float2half(__half2float(resid[i]) +
                              __half2float(shared[i]) + routed[i]);
}

// ── Sparse absorbed MLA ─────────────────────────────────────────────────

__global__ void mla_store_key_kernel(const __half *__restrict__ latent,
                                     const __half *__restrict__ k_rot,
                                     __half *__restrict__ kv,
                                     const KvCacheGeometry geom,
                                     int layer_slot, int64_t pos, int kv_lora,
                                     int rope)
{
    const int d = threadIdx.x;
    const int key_dim = kv_lora + rope;
    if (d >= key_dim) return;
    const float v = d < kv_lora ? __half2float(latent[d])
                                : __half2float(k_rot[d - kv_lora]);
    kv[geom.Offset(layer_slot, 0, pos, d)] = __float2half(v);
}

__global__ void mla_absorb_q_kernel(const __half *__restrict__ q,
                                    const __half *__restrict__ w_kc,
                                    __half *__restrict__ q_sparse,
                                    int qk_head_dim, int qk_nope, int kv_lora,
                                    int rope)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int key_dim = kv_lora + rope;
    if (d < kv_lora) {
        float acc = 0.0f;
        const __half *qh = q + static_cast<int64_t>(h) * qk_head_dim;
        const __half *w =
            w_kc + static_cast<int64_t>(h) * qk_nope * kv_lora;
        for (int l = 0; l < qk_nope; ++l)
            acc += __half2float(qh[l]) *
                   __half2float(w[static_cast<int64_t>(l) * kv_lora + d]);
        q_sparse[static_cast<int64_t>(h) * key_dim + d] = __float2half(acc);
    } else if (d < key_dim) {
        const int r = d - kv_lora;
        q_sparse[static_cast<int64_t>(h) * key_dim + d] =
            q[static_cast<int64_t>(h) * qk_head_dim + qk_nope + r];
    }
}

// One block per head. Shared memory holds the per-position scores for
// deterministic max/sum reductions; the head's block reads keys through the
// single shared latent head of `geom`.
__global__ void mla_attention_kernel(const __half *__restrict__ q_sparse,
                                     const __half *__restrict__ kv,
                                     float *__restrict__ scores,
                                     const KvCacheGeometry geom,
                                     int layer_slot, int64_t count,
                                     int key_dim, int v_dim, float scale,
                                     const uint8_t *__restrict__ keep,
                                     float *__restrict__ context,
                                     int64_t capacity)
{
    const int h = blockIdx.x;
    const int64_t base = geom.Offset(layer_slot, 0, 0, 0);
    const __half *qh = q_sparse + static_cast<int64_t>(h) * key_dim;
    float *sc = scores + static_cast<int64_t>(h) * capacity;
    __shared__ float red[256];
    float local_max = -1e30f;
    for (int64_t p = threadIdx.x; p < count; p += blockDim.x) {
        if (keep != nullptr && keep[p] == 0) {
            sc[p] = -1e30f;
            continue;
        }
        const __half *krow =
            kv + base + static_cast<int64_t>(p) * geom.pos_stride;
        float dot = 0.0f;
        for (int i = 0; i < key_dim; ++i)
            dot += __half2float(qh[i]) * __half2float(krow[i]);
        const float s = dot * scale;
        sc[p] = s;
        local_max = fmaxf(local_max, s);
    }
    red[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    const float m = red[0];
    float local_sum = 0.0f;
    for (int64_t p = threadIdx.x; p < count; p += blockDim.x) {
        const float e = expf(sc[p] - m);
        sc[p] = e;
        local_sum += e;
    }
    red[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = red[0] > 0.0f ? 1.0f / red[0] : 0.0f;
    for (int64_t p = threadIdx.x; p < count; p += blockDim.x) sc[p] *= inv;
    __syncthreads();
    for (int d = threadIdx.x; d < v_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int64_t p = 0; p < count; ++p) {
            const __half *krow =
                kv + base + static_cast<int64_t>(p) * geom.pos_stride;
            acc += sc[p] * __half2float(krow[d]);
        }
        context[static_cast<int64_t>(h) * v_dim + d] = acc;
    }
}

__global__ void mla_vproj_kernel(const float *__restrict__ context,
                                 const __half *__restrict__ w_vc,
                                 __half *__restrict__ out, int kv_lora,
                                 int v_head)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= v_head) return;
    const float *ctx = context + static_cast<int64_t>(h) * kv_lora;
    const __half *w = w_vc + static_cast<int64_t>(h) * kv_lora * v_head;
    float acc = 0.0f;
    for (int l = 0; l < kv_lora; ++l)
        acc += ctx[l] * __half2float(w[static_cast<int64_t>(l) * v_head + d]);
    out[static_cast<int64_t>(h) * v_head + d] = __float2half(acc);
}

__global__ void mla_out_gate_kernel(__half *__restrict__ out,
                                    const __half *__restrict__ gate, int v_head)
{
    const int h = blockIdx.x;
    const float g = sigmoid_f(__half2float(gate[h]));
    for (int d = threadIdx.x; d < v_head; d += blockDim.x)
        out[static_cast<int64_t>(h) * v_head + d] = __float2half(
            __half2float(out[static_cast<int64_t>(h) * v_head + d]) * g);
}

// ── CSA indexer ─────────────────────────────────────────────────────────

__global__ void indexer_pack_features_kernel(const float *__restrict__ cos,
                                             const float *__restrict__ sin,
                                             const __half *__restrict__ wk,
                                             const __half *__restrict__ wkg,
                                             __half *__restrict__ features,
                                             int rotary_half, int dim)
{
    const int feat = 2 * rotary_half + 2 * dim;
    for (int i = threadIdx.x; i < feat; i += blockDim.x) {
        float v;
        if (i < rotary_half)
            v = cos[i];
        else if (i < 2 * rotary_half)
            v = sin[i - rotary_half];
        else if (i < 2 * rotary_half + dim)
            v = __half2float(wk[i - 2 * rotary_half]);
        else
            v = __half2float(wkg[i - 2 * rotary_half - dim]);
        features[i] = __float2half(v);
    }
}

// Serial (thread 0) per block: ratio*2*dim work, once per `ratio` tokens per
// MLA layer. Serial keeps the softmax/LayerNorm/rotate order fixed and
// trivially deterministic.
__global__ void indexer_pool_block_kernel(const __half *__restrict__ features,
                                          const __half *__restrict__ k_norm_w,
                                          const __half *__restrict__ k_norm_b,
                                          const __half *__restrict__ ape,
                                          int ratio, int rotary_dim, int dim,
                                          float eps, __half *__restrict__ key_out)
{
    if (threadIdx.x != 0) return;
    const int feat = rotary_dim + 2 * dim;
    const __half *f = features;
    // Pooled raw value per dim (FP32) in local storage.
    extern __shared__ float sh[];
    float *pooled = sh;          // [dim]
    float *normed = sh + dim;    // [dim]
    for (int d = 0; d < dim; ++d) {
        float mx = -1e30f;
        float lg[16];
        for (int t = 0; t < ratio && t < 16; ++t) {
            const float v = __half2float(f[t * feat + rotary_dim + dim + d]) +
                            __half2float(ape[t * dim + d]);
            lg[t] = v;
            mx = fmaxf(mx, v);
        }
        float z = 0.0f;
        for (int t = 0; t < ratio && t < 16; ++t) {
            lg[t] = expf(lg[t] - mx);
            z += lg[t];
        }
        float acc = 0.0f;
        for (int t = 0; t < ratio && t < 16; ++t)
            acc += (lg[t] / z) * __half2float(f[t * feat + rotary_dim + d]);
        pooled[d] = acc;
    }
    float mean = 0.0f;
    for (int d = 0; d < dim; ++d) mean += pooled[d];
    mean /= static_cast<float>(dim);
    float var = 0.0f;
    for (int d = 0; d < dim; ++d) {
        const float dv = pooled[d] - mean;
        var += dv * dv;
    }
    var /= static_cast<float>(dim);
    const float inv = rsqrtf(var + eps);
    for (int d = 0; d < dim; ++d)
        normed[d] = (pooled[d] - mean) * inv * __half2float(k_norm_w[d]) +
                    __half2float(k_norm_b[d]);
    // Leading rotary_dim interleaved rotate with the block-first token's
    // cos/sin (features[0] rows 0/1).
    const int half = rotary_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float x0 = normed[2 * i];
        const float x1 = normed[2 * i + 1];
        const float c = __half2float(f[i]);
        const float s = __half2float(f[half + i]);
        key_out[2 * i] = __float2half(x0 * c - x1 * s);
        key_out[2 * i + 1] = __float2half(x1 * c + x0 * s);
    }
    for (int d = rotary_dim; d < dim; ++d)
        key_out[d] = __float2half(normed[d]);
}

__global__ void indexer_scores_kernel(const __half *__restrict__ q,
                                      const __half *__restrict__ keys,
                                      const float *__restrict__ w, int heads,
                                      int dim, float *__restrict__ scores)
{
    const int b = blockIdx.x;
    const int h = threadIdx.x;
    __shared__ float dots[64];
    if (h < heads) {
        const __half *qh = q + static_cast<int64_t>(h) * dim;
        const __half *kb = keys + static_cast<int64_t>(b) * dim;
        float dot = 0.0f;
        for (int i = 0; i < dim; ++i)
            dot += __half2float(qh[i]) * __half2float(kb[i]);
        dots[h] = fmaxf(dot, 0.0f);
    }
    __syncthreads();
    if (h == 0) {
        float acc = 0.0f;
        for (int hh = 0; hh < heads; ++hh) acc += dots[hh] * w[hh];
        scores[b] = acc;
    }
}

__global__ void indexer_select_kernel(const float *__restrict__ scores,
                                      int n_blocks, int budget,
                                      uint8_t *__restrict__ keep)
{
    if (threadIdx.x != 0) return;
    for (int b = 0; b < n_blocks; ++b) keep[b] = 0;
    const int take = budget < n_blocks ? budget : n_blocks;
    for (int k = 0; k < take; ++k) {
        int best = -1;
        float bestv = -1e30f;
        for (int b = 0; b < n_blocks; ++b) {
            if (keep[b]) continue;
            if (scores[b] > bestv) {  // strict: ties keep the smaller index
                bestv = scores[b];
                best = b;
            }
        }
        if (best < 0) break;
        keep[best] = 1;
    }
}

__global__ void indexer_expand_keep_kernel(const uint8_t *__restrict__ block_keep,
                                          int n_complete, int ratio,
                                          int64_t total,
                                          uint8_t *__restrict__ pos_keep)
{
    const int64_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total) return;
    const int64_t complete = static_cast<int64_t>(n_complete) * ratio;
    pos_keep[p] = p < complete ? block_keep[p / ratio] : 1;
}

} // namespace

cudaError_t RunLingFlashRmsNorm(cudaStream_t stream, const __half *x,
                                const __half *w, __half *out, int rows,
                                int hidden, float eps)
{
    rmsnorm_kernel<<<rows, 256, 0, stream>>>(x, w, out, hidden, eps);
    return cudaGetLastError();
}

cudaError_t RunLingFlashConvDecodeSilu(cudaStream_t stream, __half *hist,
                                       const __half *cur, const __half *weight,
                                       __half *out, int channels, int kernel,
                                       bool apply_silu)
{
    const int blocks = (channels + 255) / 256;
    conv_decode_kernel<<<blocks, 256, 0, stream>>>(
        hist, cur, weight, out, channels, kernel, apply_silu);
    return cudaGetLastError();
}

cudaError_t RunLingFlashL2NormQK(cudaStream_t stream, __half *q, __half *k,
                                 int heads, int dim, float q_scale)
{
    if (dim > 256) return cudaErrorInvalidValue;
    l2norm_qk_kernel<<<2 * heads, 256, 0, stream>>>(q, k, dim, q_scale, heads);
    return cudaGetLastError();
}

cudaError_t RunLingFlashKdaGating(cudaStream_t stream, const __half *b,
                                  const __half *f, const float *a_log,
                                  const float *dt_bias, float *beta,
                                  float *decay, int heads, int dim,
                                  float lower_bound)
{
    const int n = heads * dim;
    kda_gating_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        b, f, a_log, dt_bias, beta, decay, heads, dim, lower_bound);
    return cudaGetLastError();
}

cudaError_t RunLingFlashKdaStep(cudaStream_t stream, const __half *q,
                                const __half *k, const __half *v,
                                const float *beta, const float *decay,
                                float *state, __half *out, int heads, int dim)
{
    const size_t shmem = static_cast<size_t>(dim) * dim * sizeof(float);
    auto kernel = kda_step_kernel;
    if (shmem > 48 * 1024) {
        const cudaError_t e = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shmem));
        if (e != cudaSuccess) return e;
    }
    kernel<<<heads, dim, shmem, stream>>>(q, k, v, beta, decay, state, out,
                                          heads, dim);
    return cudaGetLastError();
}

cudaError_t RunLingFlashRmsNormGated(cudaStream_t stream, const __half *core,
                                     const __half *gate, const __half *w,
                                     __half *out, int heads, int dim,
                                     float eps)
{
    if (dim > 256) return cudaErrorInvalidValue;
    rmsnorm_gated_kernel<<<heads, 256, 0, stream>>>(core, gate, w, out, dim,
                                                    eps);
    return cudaGetLastError();
}

cudaError_t RunLingFlashRopeInterleaved(cudaStream_t stream, __half *q,
                                        __half *k_rot, int heads,
                                        int head_dim, int rope_dim, int pos,
                                        double theta)
{
    rope_q_kernel<<<heads, 256, 0, stream>>>(q, head_dim, rope_dim, pos, theta);
    rope_k_kernel<<<1, 256, 0, stream>>>(k_rot, rope_dim, pos, theta);
    return cudaGetLastError();
}

cudaError_t RunLingFlashRopeCosSin(cudaStream_t stream, int pos, int rope_dim,
                                   double theta, float *cos_out,
                                   float *sin_out)
{
    const int half = rope_dim / 2;
    rope_cossin_kernel<<<1, half, 0, stream>>>(pos, rope_dim, theta, cos_out,
                                               sin_out);
    return cudaGetLastError();
}

cudaError_t RunLingFlashRotateLeading(cudaStream_t stream, __half *x,
                                      const float *cos, const float *sin,
                                      int rows, int dim, int rotary_dim)
{
    rotate_leading_kernel<<<rows, rotary_dim / 2, 0, stream>>>(
        x, cos, sin, dim, rotary_dim);
    return cudaGetLastError();
}

cudaError_t RunLingFlashRouterTopK(cudaStream_t stream, const uint8_t *gate_bf16,
                                   const float *bias, const __half *x,
                                   int experts, int top_k, int n_group,
                                   int topk_group, int hidden,
                                   float routed_scale,
                                   moe::MoERoutedSlot *slots)
{
    const size_t shmem =
        static_cast<size_t>(2 * experts + n_group) * sizeof(float);
    router_topk_kernel<<<1, 256, shmem, stream>>>(
        gate_bf16, bias, x, experts, top_k, n_group, topk_group, hidden,
        routed_scale, slots);
    return cudaGetLastError();
}

cudaError_t RunLingFlashSwiGLU(cudaStream_t stream, const __half *gate,
                               const __half *up, __half *out, int n,
                               float limit)
{
    swiglu_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n,
                                                       limit);
    return cudaGetLastError();
}

cudaError_t RunLingFlashEmbedToken(cudaStream_t stream, const __half *embed,
                                   int32_t token_id, __half *out, int hidden)
{
    embed_kernel<<<1, 256, 0, stream>>>(embed, token_id, out, hidden);
    return cudaGetLastError();
}

cudaError_t RunLingFlashAddRoutedShared(cudaStream_t stream,
                                        const __half *resid,
                                        const __half *shared,
                                        const float *routed, __half *out,
                                        int hidden)
{
    add_routed_shared_kernel<<<1, 256, 0, stream>>>(resid, shared, routed, out,
                                                    hidden);
    return cudaGetLastError();
}

cudaError_t RunLingFlashDenseProjection(
    cudaStream_t stream, const __half *x,
    const lsx_nvfp4::LsxNvfp4Weight &base,
    const lsx_nvfp4::LsxNvfp4Weight &residual, __half *y, int K, int N)
{
    cudaError_t e = lsx_nvfp4::RunLsxNvfp4Gemm(
        stream, x, base.d_packed, base.d_scales, base.global_scale, y, 1, K, N,
        false);
    if (e != cudaSuccess || residual.d_packed == nullptr) return e;
    return lsx_nvfp4::RunLsxNvfp4Gemm(stream, x, residual.d_packed,
                                      residual.d_scales, residual.global_scale,
                                      y, 1, K, N, true);
}

cudaError_t RunLingFlashMlaStoreKey(cudaStream_t stream,
                                    const __half *latent, const __half *k_rot,
                                    __half *kv, const KvCacheGeometry &geom,
                                    int layer_slot, int64_t pos, int kv_lora,
                                    int rope)
{
    mla_store_key_kernel<<<1, kv_lora + rope, 0, stream>>>(
        latent, k_rot, kv, geom, layer_slot, pos, kv_lora, rope);
    return cudaGetLastError();
}

cudaError_t RunLingFlashMlaAbsorbQ(cudaStream_t stream, const __half *q,
                                   const __half *w_kc, __half *q_sparse,
                                   int heads, int qk_head_dim, int qk_nope,
                                   int kv_lora)
{
    const int rope = qk_head_dim - qk_nope;
    const int key_dim = kv_lora + rope;
    mla_absorb_q_kernel<<<heads, key_dim, 0, stream>>>(
        q, w_kc, q_sparse, qk_head_dim, qk_nope, kv_lora, rope);
    return cudaGetLastError();
}

cudaError_t RunLingFlashMlaAttention(cudaStream_t stream,
                                     const __half *q_sparse, const __half *kv,
                                     float *scores, const KvCacheGeometry &geom,
                                     int layer_slot, int64_t count, int heads,
                                     int key_dim, int v_dim, float scale,
                                     const uint8_t *keep, float *context)
{
    mla_attention_kernel<<<heads, 256, 0, stream>>>(
        q_sparse, kv, scores, geom, layer_slot, count, key_dim, v_dim, scale,
        keep, context, geom.capacity);
    return cudaGetLastError();
}

cudaError_t RunLingFlashMlaVProj(cudaStream_t stream, const float *context,
                                 const __half *w_vc, __half *out, int heads,
                                 int kv_lora, int v_head)
{
    mla_vproj_kernel<<<heads, v_head, 0, stream>>>(context, w_vc, out, kv_lora,
                                                   v_head);
    return cudaGetLastError();
}

cudaError_t RunLingFlashMlaOutGate(cudaStream_t stream, __half *out,
                                   const __half *gate, int heads, int v_head)
{
    mla_out_gate_kernel<<<heads, 256, 0, stream>>>(out, gate, v_head);
    return cudaGetLastError();
}

cudaError_t RunLingFlashIndexerPackFeatures(cudaStream_t stream,
                                            const float *cos, const float *sin,
                                            const __half *wk,
                                            const __half *wk_gate,
                                            __half *features, int rotary_dim,
                                            int dim)
{
    const int feat = 2 * rotary_dim + 2 * dim;
    indexer_pack_features_kernel<<<1, 256, 0, stream>>>(
        cos, sin, wk, wk_gate, features, rotary_dim / 2, dim);
    (void)feat;
    return cudaGetLastError();
}

cudaError_t RunLingFlashIndexerPoolBlock(cudaStream_t stream,
                                         const __half *features, int ratio,
                                         const __half *k_norm_w,
                                         const __half *k_norm_b,
                                         const __half *ape, int rotary_dim,
                                         int dim, float eps, __half *key_out)
{
    if (ratio > 16) return cudaErrorInvalidValue;
    const size_t shmem = static_cast<size_t>(2 * dim) * sizeof(float);
    indexer_pool_block_kernel<<<1, 1, shmem, stream>>>(
        features, k_norm_w, k_norm_b, ape, ratio, rotary_dim, dim, eps,
        key_out);
    return cudaGetLastError();
}

cudaError_t RunLingFlashIndexerScores(cudaStream_t stream, const __half *q,
                                      const __half *keys, const float *w,
                                      int heads, int dim, int n_blocks,
                                      float *scores)
{
    if (heads > 64) return cudaErrorInvalidValue;
    indexer_scores_kernel<<<n_blocks, heads, 0, stream>>>(q, keys, w, heads,
                                                          dim, scores);
    return cudaGetLastError();
}

cudaError_t RunLingFlashIndexerSelect(cudaStream_t stream,
                                      const float *scores, int n_blocks,
                                      int budget, uint8_t *keep)
{
    indexer_select_kernel<<<1, 1, 0, stream>>>(scores, n_blocks, budget, keep);
    return cudaGetLastError();
}

cudaError_t RunLingFlashIndexerExpandKeep(cudaStream_t stream,
                                          const uint8_t *block_keep,
                                          int n_complete_blocks, int ratio,
                                          int64_t total, uint8_t *pos_keep)
{
    const int threads = 256;
    const int blocks =
        static_cast<int>((total + threads - 1) / threads);
    indexer_expand_keep_kernel<<<blocks, threads, 0, stream>>>(
        block_keep, n_complete_blocks, ratio, total, pos_keep);
    return cudaGetLastError();
}

} // namespace lsxcommon::ling_flash

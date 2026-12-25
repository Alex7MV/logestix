#include "lsxcommon/glm_moe_loop_inference.h"

#include "glm_moe_loop_constants.h"
#include "lsxcommon/log.h"
#include "lsxcommon/exec_dispatch.h"
#include "lsxcommon/hybrid_policy.h"
#include "nvfp4_codec.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace lsxcommon::glm_moe_loop {
namespace {

using lsx_nvfp4::LsxNvfp4Weight;

constexpr int kThreads = 256;

#define GLM_LOOP_CUDA_CHECK(x)                                               \
    do {                                                                     \
        cudaError_t err_ = (x);                                              \
        if (err_ != cudaSuccess) return err_;                                \
    } while (0)

__global__ void rmsnorm_kernel(const __half *__restrict__ x,
                               const __half *__restrict__ w, __half *y, int n,
                               float eps)
{
    __shared__ float red[kThreads / 32];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = __half2float(x[i]);
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = threadIdx.x < (blockDim.x / 32) ? red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[i] = __float2half_rn(__half2float(x[i]) * inv * __half2float(w[i]));
}

__global__ void add_residual_kernel(const __half *__restrict__ x,
                                    __half *__restrict__ h, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int>(gridDim.x) * blockDim.x)
        h[i] = __float2half_rn(__half2float(h[i]) + __half2float(x[i]));
}

__global__ void swiglu_kernel(const __half *__restrict__ gate,
                              const __half *__restrict__ up, __half *out,
                              int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int>(gridDim.x) * blockDim.x) {
        const float g = __half2float(gate[i]);
        const float u = __half2float(up[i]);
        out[i] = __float2half_rn((g / (1.0f + expf(-g))) * u);
    }
}

__global__ void f32_to_half_kernel(const float *__restrict__ x,
                                   __half *__restrict__ y, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int>(gridDim.x) * blockDim.x)
        y[i] = __float2half_rn(x[i]);
}

__global__ void compact_q_kernel(const __half *__restrict__ q,
                                 __half *__restrict__ q_nope,
                                 __half *__restrict__ q_rope, int heads,
                                 int nope, int rope)
{
    const int h = blockIdx.x;
    if (h >= heads) return;
    for (int i = threadIdx.x; i < nope + rope; i += blockDim.x) {
        const __half v = q[static_cast<size_t>(h) * (nope + rope) + i];
        if (i < nope)
            q_nope[static_cast<size_t>(h) * nope + i] = v;
        else
            q_rope[static_cast<size_t>(h) * rope + (i - nope)] = v;
    }
}

__global__ void rope_q_kernel(__half *__restrict__ q_rope, int heads, int rope,
                              int pos, float theta)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairs = rope / 2;
    if (idx >= heads * pairs) return;
    const int h = idx / pairs;
    const int i = idx % pairs;
    const float angle =
        static_cast<float>(pos) *
        powf(theta, -static_cast<float>(2 * i) / static_cast<float>(rope));
    const float c = cosf(angle), s = sinf(angle);
    __half *q = q_rope + static_cast<size_t>(h) * rope + 2 * i;
    const float a = __half2float(q[0]);
    const float b = __half2float(q[1]);
    q[0] = __float2half_rn(a * c - b * s);
    q[1] = __float2half_rn(b * c + a * s);
}

__global__ void rope_k_kernel(__half *__restrict__ k_rot, int rope, int pos,
                              float theta)
{
    const int i = threadIdx.x;
    if (i >= rope / 2) return;
    const float angle =
        static_cast<float>(pos) *
        powf(theta, -static_cast<float>(2 * i) / static_cast<float>(rope));
    const float c = cosf(angle), s = sinf(angle);
    const float a = __half2float(k_rot[2 * i]);
    const float b = __half2float(k_rot[2 * i + 1]);
    k_rot[2 * i] = __float2half_rn(a * c - b * s);
    k_rot[2 * i + 1] = __float2half_rn(b * c + a * s);
}

__global__ void router_logits_kernel(const __half *__restrict__ x,
                                     const float *__restrict__ w,
                                     float *__restrict__ logits, int experts,
                                     int hidden)
{
    const int e = blockIdx.x;
    if (e >= experts) return;
    __shared__ float red[kThreads / 32];
    float sum = 0.0f;
    const float *row = w + static_cast<size_t>(e) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        sum += __half2float(x[i]) * row[i];
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = threadIdx.x < (blockDim.x / 32) ? red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) logits[e] = v;
    }
}

__global__ void head_gemv_kernel(const uint8_t *__restrict__ packed,
                                 const uint8_t *__restrict__ scales,
                                 float gs, const __half *__restrict__ x,
                                 __half *__restrict__ y, float *y_f32,
                                 int heads, int K, int N, bool accumulate)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = heads * N;
    if (idx >= total) return;
    const int h = idx / N;
    const int n = idx % N;
    const int blocks_per_row = K / 16;
    const uint8_t *w =
        packed + (static_cast<size_t>(h) * N + n) * (K / 2);
    const uint8_t *s =
        scales + (static_cast<size_t>(h) * N + n) * blocks_per_row;
    const __half *xr = x + static_cast<size_t>(h) * K;
    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const float sc = gpu::nvfp4::E4M3ScaleToFloat(s[b]) * gs;
        const int base = b * 16;
        for (int j = 0; j < 16; j += 2) {
            const uint8_t byte = w[(base + j) / 2];
            const float v0 =
                gpu::nvfp4::E2M1Value(byte & 0xF) * sc;
            const float v1 =
                gpu::nvfp4::E2M1Value(byte >> 4) * sc;
            acc += __half2float(xr[base + j]) * v0;
            acc += __half2float(xr[base + j + 1]) * v1;
        }
    }
    if (y_f32)
        y_f32[idx] = acc + (accumulate ? y_f32[idx] : 0.0f);
    else
        y[idx] = __float2half_rn(acc + (accumulate ? __half2float(y[idx])
                                                   : 0.0f));
}

// One block per head. Threads first compute one score per candidate, then
// the block normalizes and accumulates the latent value vector.
__global__ void mla_attention_kernel(
    const float *__restrict__ q_abs,      // [heads, kv_lora]
    const __half *__restrict__ q_rope,    // [heads, qk_rope]
    const __half *__restrict__ kv0,       // [cap, kv_lora]
    const __half *__restrict__ kr0,       // [cap, qk_rope]
    const __half *__restrict__ kv1,       // optional second bank
    const __half *__restrict__ kr1,
    int pos, int bank1_start, int bank1_count, float scale, int kv_lora,
    int qk_rope, float *out_latent)       // [heads, kv_lora]
{
    extern __shared__ float scores[];
    const int h = blockIdx.x;
    const int n0 = pos + 1;
    const int n1 = bank1_count;
    const int total = n0 + n1;
    for (int t = threadIdx.x; t < total; t += blockDim.x) {
        const bool second = t >= n0;
        const int p = second ? bank1_start + (t - n0) : t;
        const __half *kv = second ? kv1 : kv0;
        const __half *kr = second ? kr1 : kr0;
        float dot = 0.0f;
        for (int d = 0; d < kv_lora; ++d)
            dot += q_abs[static_cast<size_t>(h) * kv_lora + d] *
                   __half2float(kv[static_cast<size_t>(p) * kv_lora + d]);
        for (int d = 0; d < qk_rope; ++d)
            dot += __half2float(q_rope[static_cast<size_t>(h) * qk_rope + d]) *
                   __half2float(kr[static_cast<size_t>(p) * qk_rope + d]);
        scores[t] = dot * scale;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int t = 0; t < total; ++t) mx = fmaxf(mx, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t < total; ++t) {
            scores[t] = expf(scores[t] - mx);
            sum += scores[t];
        }
        scores[total] = sum;
    }
    __syncthreads();
    const float inv_sum = 1.0f / scores[total];
    for (int d = threadIdx.x; d < kv_lora; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < total; ++t) {
            const bool second = t >= n0;
            const int p = second ? bank1_start + (t - n0) : t;
            const __half *kv = second ? kv1 : kv0;
            acc += scores[t] * inv_sum *
                   __half2float(kv[static_cast<size_t>(p) * kv_lora + d]);
        }
        out_latent[static_cast<size_t>(h) * kv_lora + d] = acc;
    }
}

__global__ void moe_combine_kernel(const float *__restrict__ routed,
                                   const __half *__restrict__ shared,
                                   __half *__restrict__ h, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int>(gridDim.x) * blockDim.x) {
        const float v = routed[i] + __half2float(shared[i]) +
                        __half2float(h[i]);
        h[i] = __float2half_rn(v);
    }
}

__global__ void damp_kernel(const __half *__restrict__ cycle_in,
                            const __half *__restrict__ block_out,
                            const float *__restrict__ gate_w,
                            const float *__restrict__ gate_b, __half *out,
                            int hidden)
{
    __shared__ float red[kThreads / 32];
    __shared__ float beta;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = __half2float(cycle_in[i]);
        sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = threadIdx.x < (blockDim.x / 32) ? red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) {
            const float inv = rsqrtf(v / static_cast<float>(hidden));
            float z = gate_b[0];
            for (int i = 0; i < hidden; ++i)
                z += gate_w[i] * (__half2float(cycle_in[i]) * inv);
            beta = 1.0f / (1.0f + expf(-z));
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float a = __half2float(cycle_in[i]);
        const float b = __half2float(block_out[i]);
        out[i] = __float2half_rn(a + beta * (b - a));
    }
}

__global__ void head_logits_kernel(const __half *__restrict__ w,
                                   const __half *__restrict__ x,
                                   float *__restrict__ logits, int vocab,
                                   int hidden)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= vocab) return;
    const int lane = threadIdx.x & 31;
    const __half *row = w + static_cast<size_t>(warp) * hidden;
    float sum = 0.0f;
    for (int i = lane; i < hidden; i += 32)
        sum += __half2float(row[i]) * __half2float(x[i]);
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) logits[warp] = sum;
}

__global__ void glm_loop_embed_kernel(const __half *__restrict__ table,
                                      const int32_t *__restrict__ ids,
                                      __half *__restrict__ out, int hidden)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    out[i] = table[static_cast<size_t>(ids[0]) * hidden + i];
}

struct Scratch {
    int cap = 0;
    int hidden = 0;
    int q_lora = 0;
    int kv_lora = 0;
    int qk_nope = 0;
    int qk_rope = 0;
    int v_head = 0;
    int heads = 0;
    int qk_head = 0;
    int dense_inter = 0;
    int moe_inter = 0;
    int experts = 0;
    int top_k = 0;
    int index_dim = 0;
    int index_heads = 0;
    int index_topk = 0;
    int vocab = 0;
    int effective = 0;

    __half *hid = nullptr, *norm = nullptr;
    __half *q_resid = nullptr, *q_resid_n = nullptr, *q = nullptr;
    __half *q_nope = nullptr, *q_rope = nullptr;
    __half *kva = nullptr, *kvp = nullptr, *krot = nullptr;
    float *q_abs = nullptr;
    float *attn_latent = nullptr;
    __half *attn_latent_h = nullptr;
    __half *attn = nullptr, *off = nullptr, *mlpn = nullptr;
    __half *gate = nullptr, *up = nullptr, *shared = nullptr;
    __half *cycle_in = nullptr, *hn = nullptr;
    float *routed_acc = nullptr;
    float *router_logits = nullptr;
    __half *yg = nullptr, *yu = nullptr, *y2 = nullptr;
    float *logits = nullptr;
    int32_t *token = nullptr;
    float *maxv = nullptr;
    __half *kv = nullptr;       // [effective][cap][kv_lora]
    __half *krot_cache = nullptr;  // [effective][cap][qk_rope]
    __half *idx_k = nullptr;    // [effective][cap][index_dim]

    cudaError_t Alloc(const LoopConfig &c, int cap_)
    {
        cap = cap_;
        hidden = c.hidden;
        q_lora = c.q_lora;
        kv_lora = c.kv_lora;
        qk_nope = c.qk_nope;
        qk_rope = c.qk_rope;
        v_head = c.v_head;
        heads = c.heads;
        qk_head = c.qk_nope + c.qk_rope;
        dense_inter = c.dense_inter;
        moe_inter = c.moe_inter;
        experts = c.experts;
        top_k = c.top_k;
        index_dim = c.index_dim;
        index_heads = c.index_heads;
        index_topk = c.index_topk;
        vocab = c.vocab;
        effective = c.loop_prelude + c.loop_cycles * c.loop_layers + c.loop_coda;
        auto A = [&](auto **p, size_t n) {
            return cudaMalloc(reinterpret_cast<void **>(p),
                              n * sizeof(**p));
        };
        const size_t H = hidden, Q = q_lora, K = kv_lora, R = qk_rope;
        const size_t NH = static_cast<size_t>(heads);
        if (A(&hid, H) != cudaSuccess || A(&norm, H) != cudaSuccess ||
            A(&q_resid, Q) != cudaSuccess || A(&q_resid_n, Q) != cudaSuccess ||
            A(&q, NH * qk_head) != cudaSuccess ||
            A(&q_nope, NH * qk_nope) != cudaSuccess ||
            A(&q_rope, NH * R) != cudaSuccess ||
            A(&kva, K + R) != cudaSuccess || A(&kvp, K) != cudaSuccess ||
            A(&krot, R) != cudaSuccess || A(&q_abs, NH * K) != cudaSuccess ||
            A(&attn_latent, NH * K) != cudaSuccess ||
            A(&attn_latent_h, NH * K) != cudaSuccess ||
            A(&attn, NH * v_head) != cudaSuccess || A(&off, H) != cudaSuccess ||
            A(&mlpn, H) != cudaSuccess || A(&gate, dense_inter) != cudaSuccess ||
            A(&up, dense_inter) != cudaSuccess || A(&shared, H) != cudaSuccess ||
            A(&cycle_in, H) != cudaSuccess || A(&hn, H) != cudaSuccess ||
            A(&routed_acc, H) != cudaSuccess ||
            A(&router_logits, experts) != cudaSuccess ||
            A(&yg, 2 * moe_inter) != cudaSuccess ||
            A(&yu, moe_inter) != cudaSuccess || A(&y2, H) != cudaSuccess ||
            A(&logits, vocab) != cudaSuccess || A(&token, 1) != cudaSuccess ||
            A(&maxv, 1) != cudaSuccess ||
            A(&kv, static_cast<size_t>(effective) * cap * K) != cudaSuccess ||
            A(&krot_cache,
              static_cast<size_t>(effective) * cap * R) != cudaSuccess ||
            A(&idx_k, static_cast<size_t>(effective) * cap * index_dim) !=
                cudaSuccess)
            return cudaErrorMemoryAllocation;
        return cudaSuccess;
    }
    void Free()
    {
        auto F = [](auto *&p) {
            if (p) cudaFree(p);
            p = nullptr;
        };
        F(hid); F(norm); F(q_resid); F(q_resid_n); F(q); F(q_nope); F(q_rope);
        F(kva); F(kvp); F(krot); F(q_abs); F(attn_latent); F(attn); F(off);
        F(mlpn); F(gate); F(up); F(shared); F(cycle_in); F(hn); F(routed_acc);
        F(attn_latent_h);
        F(router_logits); F(yg); F(yu); F(y2); F(logits); F(token); F(maxv);
        F(kv); F(krot_cache); F(idx_k);
    }
};

cudaError_t RunLayer(Scratch &s, const LoopPinnedWeights &pw,
                     moe::MoEExpertStore &experts,
                     gpu::ExpertDeviceCache &cache, int layer, int bank,
                     int prefix_bank, int pos, cudaStream_t stream,
                     std::string &error, GlmLoopHybrid *hybrid);

cudaError_t RunMoeBlock(Scratch &s, const LoopPinnedWeights &pw,
                        moe::MoEExpertStore &experts,
                        gpu::ExpertDeviceCache &cache, int layer,
                        cudaStream_t stream, std::string &error,
                        GlmLoopHybrid *hybrid) {
    const auto &lw = pw.layers[static_cast<size_t>(layer)];
    const int H = s.hidden;
    const int I = s.moe_inter;
    const int E = s.experts;
    const int K = s.top_k;
    // Router logits from the post-attention normed input.
    router_logits_kernel<<<E, kThreads, 0, stream>>>(s.mlpn, lw.d_router_gate,
                                                     s.router_logits, E, H);
    GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    std::vector<float> logits(static_cast<size_t>(E));
    std::vector<float> bias_host;
    const float *bias = nullptr;
    if (hybrid != nullptr) {
        if (lw.d_router_bias) bias_host.resize(static_cast<size_t>(E));
        GLM_LOOP_CUDA_CHECK(cudaMemcpyAsync(
            logits.data(), s.router_logits,
            static_cast<size_t>(E) * sizeof(float), cudaMemcpyDeviceToHost,
            stream));
        if (lw.d_router_bias) {
            GLM_LOOP_CUDA_CHECK(cudaMemcpyAsync(
                bias_host.data(), lw.d_router_bias,
                static_cast<size_t>(E) * sizeof(float),
                cudaMemcpyDeviceToHost, stream));
        }
        GLM_LOOP_CUDA_CHECK(cudaMemcpyAsync(
            hybrid->h_x, s.mlpn, static_cast<size_t>(H) * sizeof(__half),
            cudaMemcpyDeviceToHost, stream));
        GLM_LOOP_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (lw.d_router_bias) bias = bias_host.data();
    } else {
        GLM_LOOP_CUDA_CHECK(cudaMemcpyAsync(
            logits.data(), s.router_logits,
            static_cast<size_t>(E) * sizeof(float), cudaMemcpyDeviceToHost,
            stream));
        GLM_LOOP_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (lw.d_router_bias) {
            bias_host.resize(static_cast<size_t>(E));
            GLM_LOOP_CUDA_CHECK(cudaMemcpyAsync(
                bias_host.data(), lw.d_router_bias,
                static_cast<size_t>(E) * sizeof(float),
                cudaMemcpyDeviceToHost, stream));
            GLM_LOOP_CUDA_CHECK(cudaStreamSynchronize(stream));
            bias = bias_host.data();
        }
    }
    std::vector<int> order(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) order[static_cast<size_t>(e)] = e;
    std::vector<float> score(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) {
        const float z = logits[static_cast<size_t>(e)];
        score[static_cast<size_t>(e)] = 1.0f / (1.0f + std::exp(-z));
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const float ka = score[static_cast<size_t>(a)] +
                         (bias ? bias[a] : 0.0f);
        const float kb = score[static_cast<size_t>(b)] +
                         (bias ? bias[b] : 0.0f);
        if (ka != kb) return ka > kb;
        return a < b;
    });
    std::vector<moe::MoERoutedSlot> slots(static_cast<size_t>(K));
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int e = order[static_cast<size_t>(k)];
        slots[static_cast<size_t>(k)].eid = e;
        slots[static_cast<size_t>(k)].coeff = score[static_cast<size_t>(e)];
        sum += score[static_cast<size_t>(e)];
    }
    for (int k = 0; k < K; ++k)
        slots[static_cast<size_t>(k)].coeff =
            slots[static_cast<size_t>(k)].coeff / (sum + 1e-20f) *
            pw.top.routed_scaling;

    auto pair = [&](const LsxNvfp4Weight &b, const LsxNvfp4Weight &r,
                    const __half *x, __half *y, int n, int k) {
        return RunGlmLoopGemmPair(stream, x, b, r, y, 1, k, n, false);
    };

    if (hybrid != nullptr) {
        // Queue the shared expert first: the GPU runs it while the host pool
        // computes the routed experts out of DDR5.
        cudaError_t e = pair(lw.sh_gate, lw.sh_gate_res, s.mlpn, s.gate, I, H);
        if (e != cudaSuccess) return e;
        e = pair(lw.sh_up, lw.sh_up_res, s.mlpn, s.up, I, H);
        if (e != cudaSuccess) return e;
        swiglu_kernel<<<(I + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            s.gate, s.up, s.gate, I);
        GLM_LOOP_CUDA_CHECK(cudaGetLastError());
        e = pair(lw.sh_down, lw.sh_down_res, s.gate, s.shared, H, I);
        if (e != cudaSuccess) return e;
        e = RunGlmLoopRoutedExperts(hybrid, stream, layer, slots.data(), K,
                                    hybrid->h_x, s.mlpn, s.routed_acc, error);
        if (e != cudaSuccess) return e;
        moe_combine_kernel<<<(H + kThreads - 1) / kThreads, kThreads, 0,
                             stream>>>(s.routed_acc, s.shared, s.hid, H);
        return cudaGetLastError();
    }

    GLM_LOOP_CUDA_CHECK(cudaMemsetAsync(s.routed_acc, 0,
                                        static_cast<size_t>(H) * sizeof(float),
                                        stream));
    const cudaError_t rc = moe::RunMoERoutedFFN(
        stream, experts, cache, layer, slots.data(), K, s.mlpn, H, I,
        s.routed_acc, s.yg, s.yu, s.y2, error);
    if (rc != cudaSuccess) return rc;

    // Shared expert (no gate): gate/up -> SwiGLU -> down -> add to the routed
    // accumulator and the residual stream.
    cudaError_t e = pair(lw.sh_gate, lw.sh_gate_res, s.mlpn, s.gate, I, H);
    if (e != cudaSuccess) return e;
    e = pair(lw.sh_up, lw.sh_up_res, s.mlpn, s.up, I, H);
    if (e != cudaSuccess) return e;
    swiglu_kernel<<<(I + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        s.gate, s.up, s.gate, I);
    GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    e = pair(lw.sh_down, lw.sh_down_res, s.gate, s.shared, H, I);
    if (e != cudaSuccess) return e;
    moe_combine_kernel<<<(H + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        s.routed_acc, s.shared, s.hid, H);
    return cudaGetLastError();
}

cudaError_t RunDenseBlock(Scratch &s, const LoopPinnedWeights &pw, int layer,
                          cudaStream_t stream)
{
    const auto &lw = pw.layers[static_cast<size_t>(layer)];
    const int H = s.hidden;
    const int D = s.dense_inter;
    auto pair = [&](const LsxNvfp4Weight &b, const LsxNvfp4Weight &r,
                    const __half *x, __half *y, int n, int k) {
        return RunGlmLoopGemmPair(stream, x, b, r, y, 1, k, n, false);
    };
    cudaError_t e = pair(lw.mlp_gate, lw.mlp_gate_res, s.mlpn, s.gate, D, H);
    if (e != cudaSuccess) return e;
    e = pair(lw.mlp_up, lw.mlp_up_res, s.mlpn, s.up, D, H);
    if (e != cudaSuccess) return e;
    swiglu_kernel<<<(D + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        s.gate, s.up, s.gate, D);
    GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    e = pair(lw.mlp_down, lw.mlp_down_res, s.gate, s.off, H, D);
    if (e != cudaSuccess) return e;
    add_residual_kernel<<<(H + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        s.off, s.hid, H);
    return cudaGetLastError();
}

// One physical layer: input norm -> MLA (absorbed) -> residual -> post-attn
// norm -> dense/MoE -> residual. The loop bank is the effective KV bank.
cudaError_t RunLayer(Scratch &s, const LoopPinnedWeights &pw,
                     moe::MoEExpertStore &experts,
                     gpu::ExpertDeviceCache &cache, int layer, int bank,
                     int prefix_bank, int pos, cudaStream_t stream,
                     std::string &error, GlmLoopHybrid *hybrid)
{
    const auto &lw = pw.layers[static_cast<size_t>(layer)];
    const int H = s.hidden;
    const int NH = s.heads;
    const int KR = s.kv_lora;
    const int QR = s.qk_rope;
    const int NP = s.qk_nope;
    const int VH = s.v_head;
    const int QH = s.qk_head;
    cudaError_t e = cudaSuccess;
    e = [&] {
        rmsnorm_kernel<<<1, kThreads, 0, stream>>>(s.hid, lw.d_input_norm,
                                                   s.norm, H, pw.top.rms_eps);
        return cudaGetLastError();
    }();
    if (e != cudaSuccess) return e;
    e = RunGlmLoopGemmPair(stream, s.norm, lw.q_a, lw.q_a_res, s.q_resid, 1,
                           H, s.q_lora);
    if (e != cudaSuccess) return e;
    rmsnorm_kernel<<<1, kThreads, 0, stream>>>(s.q_resid, lw.d_q_a_norm,
                                               s.q_resid_n, s.q_lora,
                                               pw.top.rms_eps);
    GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    e = RunGlmLoopGemmPair(stream, s.q_resid_n, lw.q_b, lw.q_b_res, s.q, 1,
                           s.q_lora, NH * QH);
    if (e != cudaSuccess) return e;
    e = RunGlmLoopGemmPair(stream, s.norm, lw.kv_a, lw.kv_a_res, s.kva, 1, H,
                           KR + QR);
    if (e != cudaSuccess) return e;
    rmsnorm_kernel<<<1, kThreads, 0, stream>>>(s.kva, lw.d_kv_a_norm, s.kvp,
                                               KR, pw.top.rms_eps);
    GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    GLM_LOOP_CUDA_CHECK(cudaMemcpyAsync(s.krot, s.kva + KR,
                                        static_cast<size_t>(QR) * sizeof(__half),
                                        cudaMemcpyDeviceToDevice, stream));
    compact_q_kernel<<<NH, kThreads, 0, stream>>>(s.q, s.q_nope, s.q_rope, NH,
                                                  NP, QR);
    GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    {
        const int blocks = (NH * (QR / 2) + kThreads - 1) / kThreads;
        rope_q_kernel<<<blocks, kThreads, 0, stream>>>(s.q_rope, NH, QR, pos,
                                                       frozen::kRopeTheta);
        rope_k_kernel<<<1, QR / 2, 0, stream>>>(s.krot, QR, pos,
                                                frozen::kRopeTheta);
        GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    }
    // Store this token's latent K and shared rotary key in the effective bank.
    GLM_LOOP_CUDA_CHECK(cudaMemcpyAsync(
        s.kv + (static_cast<size_t>(bank) * s.cap + pos) * KR, s.kvp,
        static_cast<size_t>(KR) * sizeof(__half), cudaMemcpyDeviceToDevice,
        stream));
    GLM_LOOP_CUDA_CHECK(cudaMemcpyAsync(
        s.krot_cache + (static_cast<size_t>(bank) * s.cap + pos) * QR, s.krot,
        static_cast<size_t>(QR) * sizeof(__half), cudaMemcpyDeviceToDevice,
        stream));

    // q_abs[h] = Wk_h^T q_nope[h] (latent query for absorbed attention).
    e = RunGlmLoopHeadGemv(stream, lw.wk_t, lw.wk_t_res, s.q_nope, nullptr,
                           s.q_abs, NH, NP, KR);
    if (e != cudaSuccess) return e;

    const int bank1_count =
        prefix_bank >= 0 ? std::min(pos + 1, pw.top.loop_swa) : 0;
    const int bank1_start = pos - bank1_count + 1;
    const size_t shmem =
        static_cast<size_t>(pos + 1 + bank1_count + 1) * sizeof(float);
    mla_attention_kernel<<<NH, 512, shmem, stream>>>(
        s.q_abs, s.q_rope,
        s.kv + static_cast<size_t>(bank) * s.cap * KR,
        s.krot_cache + static_cast<size_t>(bank) * s.cap * QR,
        prefix_bank >= 0
            ? s.kv + static_cast<size_t>(prefix_bank) * s.cap * KR
            : nullptr,
        prefix_bank >= 0
            ? s.krot_cache + static_cast<size_t>(prefix_bank) * s.cap * QR
            : nullptr,
        pos, bank1_start, bank1_count,
        1.0f / std::sqrt(static_cast<float>(QH)), KR, QR, s.attn_latent);
    GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    f32_to_half_kernel<<<(NH * KR + kThreads - 1) / kThreads, kThreads, 0,
                         stream>>>(s.attn_latent, s.attn_latent_h, NH * KR);
    GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    e = RunGlmLoopHeadGemv(stream, lw.wv, lw.wv_res, s.attn_latent_h, s.attn,
                           nullptr, NH, KR, VH);
    if (e != cudaSuccess) return e;
    e = RunGlmLoopGemmPair(stream, s.attn, lw.o, lw.o_res, s.off, 1,
                           NH * VH, H);
    if (e != cudaSuccess) return e;
    add_residual_kernel<<<(H + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        s.off, s.hid, H);
    GLM_LOOP_CUDA_CHECK(cudaGetLastError());

    // Post-attention norm + MLP.
    rmsnorm_kernel<<<1, kThreads, 0, stream>>>(s.hid, lw.d_post_attn_norm,
                                               s.mlpn, H, pw.top.rms_eps);
    GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    if (lw.d_router_gate)
        return RunMoeBlock(s, pw, experts, cache, layer, stream, error,
                           hybrid);
    return RunDenseBlock(s, pw, layer, stream);
}

cudaError_t ForwardToken(Scratch &s, const LoopPinnedWeights &pw,
                         moe::MoEExpertStore &experts,
                         gpu::ExpertDeviceCache &cache, int pos, int32_t token,
                         bool need_head, cudaStream_t stream,
                         std::string &error, GlmLoopHybrid *hybrid)
{
    const int H = s.hidden;
    GLM_LOOP_CUDA_CHECK(cudaMemcpyAsync(s.token, &token, sizeof(token),
                                        cudaMemcpyHostToDevice, stream));
    // Embed one token (FP16 table).
    glm_loop_embed_kernel<<<(H + kThreads - 1) / kThreads, kThreads, 0,
                            stream>>>(pw.d_embed, s.token, s.hid, H);
    GLM_LOOP_CUDA_CHECK(cudaGetLastError());

    const int prelude = pw.top.loop_prelude;
    const int loop_layers = pw.top.loop_layers;
    const int cycles = pw.top.loop_cycles;
    const int loop_end = prelude + loop_layers;
    for (int l = 0; l < prelude; ++l) {
        const cudaError_t e = RunLayer(s, pw, experts, cache, l, l, -1, pos,
                                       stream, error, hybrid);
        if (e != cudaSuccess) return e;
    }
    for (int cycle = 0; cycle < cycles; ++cycle) {
        GLM_LOOP_CUDA_CHECK(cudaMemcpyAsync(s.cycle_in, s.hid,
                                            static_cast<size_t>(H) * sizeof(__half),
                                            cudaMemcpyDeviceToDevice, stream));
        for (int off = 0; off < loop_layers; ++off) {
            const int l = prelude + off;
            const int bank = l + cycle * loop_layers;
            const int prefix =
                cycle == 0 ? -1 : l;  // cycle 0's bank for this physical layer
            const cudaError_t e = RunLayer(s, pw, experts, cache, l, bank,
                                           prefix, pos, stream, error, hybrid);
            if (e != cudaSuccess) return e;
        }
        const int gate_idx = std::min(cycle, 1);
        damp_kernel<<<1, kThreads, 0, stream>>>(
            s.cycle_in, s.hid, pw.d_loop_gate_w[gate_idx],
            pw.d_loop_gate_b[gate_idx], s.hid, H);
        GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    }
    for (int l = loop_end; l < pw.top.layers; ++l) {
        const int bank = l + (cycles - 1) * loop_layers;
        const cudaError_t e = RunLayer(s, pw, experts, cache, l, bank, -1, pos,
                                       stream, error, hybrid);
        if (e != cudaSuccess) return e;
    }
    if (need_head) {
        rmsnorm_kernel<<<1, kThreads, 0, stream>>>(s.hid, pw.d_final_norm,
                                                   s.hn, H, pw.top.rms_eps);
        GLM_LOOP_CUDA_CHECK(cudaGetLastError());
        const int warps = pw.top.vocab;
        const int blocks = (warps * 32 + kThreads - 1) / kThreads;
        head_logits_kernel<<<blocks, kThreads, 0, stream>>>(pw.d_head, s.hn,
                                                            s.logits, warps, H);
        GLM_LOOP_CUDA_CHECK(cudaGetLastError());
    }
    return cudaSuccess;
}

}  // namespace

namespace {

__global__ void glm_loop_silu_table_kernel(float *__restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 65536) return;
    const uint16_t bits = static_cast<uint16_t>(i);
    const float g = __half2float(__ushort_as_half(bits));
    out[i] = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
}

__global__ void glm_loop_seam_swiglu_kernel(const __half *__restrict__ gate,
                                            const __half *__restrict__ up,
                                            __half *out, int n, float limit)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __half2float(gate[i]);
    float u = __half2float(up[i]);
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(fminf(u, limit), -limit);
    }
    out[i] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void glm_loop_seam_weighted_sum_kernel(
    const __half *__restrict__ rows, const float *__restrict__ coeffs, int count,
    int n, float *__restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (int k = 0; k < count; ++k)
        acc += coeffs[k] * __half2float(rows[static_cast<size_t>(k) * n + i]);
    out[i] = acc;
}

cudaError_t GlmLoopSeamGatedAct(cudaStream_t stream, const __half *gate,
                                const __half *up, int n, float limit,
                                __half *out)
{
    if (n <= 0 || gate == nullptr || up == nullptr || out == nullptr)
        return cudaErrorInvalidValue;
    glm_loop_seam_swiglu_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0,
                                  stream>>>(gate, up, out, n, limit);
    return cudaGetLastError();
}

cudaError_t GlmLoopSeamWeightedSum(cudaStream_t stream, const __half *rows,
                                   const float *coeffs, int count, int n,
                                   float *out)
{
    if (count <= 0 || n <= 0 || rows == nullptr || coeffs == nullptr ||
        out == nullptr)
        return cudaErrorInvalidValue;
    glm_loop_seam_weighted_sum_kernel<<<(n + kThreads - 1) / kThreads,
                                         kThreads, 0, stream>>>(rows, coeffs,
                                                               count, n, out);
    return cudaGetLastError();
}

}  // namespace

const float *GlmLoopSiluTable(std::string *error)
{
    static float *table = nullptr;
    if (table != nullptr) return table;
    constexpr int kN = 65536;
    float *d_table = nullptr;
    float *h_table = nullptr;
    auto fail = [&](const char *what) {
        if (h_table != nullptr) cudaFreeHost(h_table);
        if (d_table != nullptr) cudaFree(d_table);
        if (error != nullptr)
            *error = std::string("silu table: ") + what + ": " +
                     cudaGetErrorString(cudaGetLastError());
        return static_cast<const float *>(nullptr);
    };
    if (cudaMalloc(reinterpret_cast<void **>(&d_table),
                   static_cast<std::size_t>(kN) * sizeof(float)) !=
        cudaSuccess)
        return fail("device allocation failed");
    glm_loop_silu_table_kernel<<<kN / 256, 256>>>(d_table);
    if (cudaGetLastError() != cudaSuccess) return fail("kernel failed");
    if (cudaHostAlloc(reinterpret_cast<void **>(&h_table),
                      static_cast<std::size_t>(kN) * sizeof(float),
                      cudaHostAllocDefault) != cudaSuccess)
        return fail("host allocation failed");
    if (cudaMemcpy(h_table, d_table,
                   static_cast<std::size_t>(kN) * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess)
        return fail("device-to-host copy failed");
    cudaFree(d_table);
    table = h_table;
    return table;
}

float GlmLoopHostSwiGLU(float g, float u, float limit)
{
    if (limit > 0.0f) {
        g = std::fmin(g, limit);
        u = std::fmax(std::fmin(u, limit), -limit);
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

cpu::moe::RoutedMoeSpec GlmLoopHybridSpec(const LoopConfig &top)
{
    cpu::moe::RoutedMoeSpec spec;
    spec.shape.in = top.hidden;
    spec.shape.inter = top.moe_inter;
    spec.shape.out = top.hidden;
    spec.shape.act = cpu::moe::Activation::kSiluGated;
    spec.shape.swiglu_limit = 0.0f;
    // Start with the device-order dot (RowDotShuffle) so the host path is a
    // bit-exact candidate for the scalar/kOff device route; RowDotFast is a
    // measured alternative, not the default.
    spec.shape.fast_dot = false;
    spec.shape.shuffle_dot = true;
    spec.shape.shuffle_kp_up =
        cpu::moe::BatchGemvKp(top.hidden, top.moe_inter);
    spec.shape.shuffle_kp_down =
        cpu::moe::BatchGemvKp(top.moe_inter, top.hidden);
    spec.shape.gated_act_host = &GlmLoopHostSwiGLU;
    spec.topk = top.top_k;
    spec.experts_per_layer = top.experts;
    spec.gated_act = &GlmLoopSeamGatedAct;
    spec.weighted_sum = &GlmLoopSeamWeightedSum;
    return spec;
}

bool GlmLoopResolvePlacement(void *user, int layer, int id,
                             cpu::moe::Placement *out)
{
    const auto *ctx = static_cast<const GlmLoopPlacementCtx *>(user);
    if (ctx == nullptr || ctx->store == nullptr || out == nullptr ||
        ctx->hidden <= 0 || ctx->moe_inter <= 0 || ctx->num_experts <= 0)
        return false;
    const moe::MoEExpertStore &store = *ctx->store;
    if (layer < 0 || layer >= store.num_layers || id < 0 ||
        id >= ctx->num_experts ||
        static_cast<size_t>(layer) >= store.records.size())
        return false;
    const auto &recs = store.records[static_cast<size_t>(layer)];
    if (static_cast<size_t>(id) >= recs.size()) return false;
    const size_t flat = static_cast<size_t>(layer) *
                            static_cast<size_t>(store.num_experts) +
                        static_cast<size_t>(id);
    if (flat >= store.experts.entries.size()) return false;
    const moe::MoEExpertEntry &e = store.experts.entries[flat];
    if (e.host_w1 == nullptr || e.host_w3 == nullptr ||
        e.host_w2 == nullptr || e.host_w1_scales == nullptr ||
        e.host_w3_scales == nullptr || e.host_w2_scales == nullptr)
        return false;

    const int H = ctx->hidden;
    const int I = ctx->moe_inter;
    out->view.gate = {e.host_w1, e.host_w1_scales, e.w1_global_scale, I, H};
    out->view.up = {e.host_w3, e.host_w3_scales, e.w3_global_scale, I, H};
    out->view.down = {e.host_w2, e.host_w2_scales, e.w2_global_scale, H, I};
    out->view.bytes = e.w1_bytes + e.w3_bytes + e.w2_bytes +
                      e.w1_scales_bytes + e.w3_scales_bytes +
                      e.w2_scales_bytes;
    out->on_device = false;
    out->device_slot = -1;
    out->device = cpu::moe::DeviceView{};

    if (ctx->cache != nullptr && ctx->cache->slots > 0) {
        const int slot = ctx->cache->Peek(static_cast<int>(flat));
        if (slot >= 0) {
            const auto &r = recs[static_cast<size_t>(id)];
            const uint8_t *pack =
                ctx->cache->d_pack +
                static_cast<int64_t>(slot) * ctx->cache->pack_stride;
            const uint8_t *scale =
                ctx->cache->d_scale +
                static_cast<int64_t>(slot) * ctx->cache->scale_stride;
            out->on_device = true;
            out->device_slot = slot;
            out->device.gate_packed = pack;
            out->device.gate_scales = scale;
            out->device.up_packed = pack + r.w1_bytes;
            out->device.up_scales = scale + r.s1_bytes;
            out->device.down_packed = pack + r.w1_bytes + r.w3_bytes;
            out->device.down_scales = scale + r.s1_bytes + r.s3_bytes;
            out->device.gate_global_scale = r.gs1;
            out->device.up_global_scale = r.gs3;
            out->device.down_global_scale = r.gs2;
        }
    }
    return true;
}

void FreeGlmLoopHybrid(GlmLoopHybrid *h)
{
    if (h == nullptr) return;
    if (h->ctx != nullptr) cpu::moe::FreeHybridContext(h->ctx);
    if (h->h_x != nullptr) cudaFreeHost(h->h_x);
    if (h->h_routed != nullptr) cudaFreeHost(h->h_routed);
    delete h;
}

std::int64_t GlmLoopHostExperts(const GlmLoopHybrid *h)
{
    if (h == nullptr || h->ctx == nullptr) return 0;
    return cpu::moe::HybridStats(h->ctx).experts_cpu;
}

GlmLoopHybrid *CreateGlmLoopHybrid(const LoopPinnedWeights &pw,
                                   moe::MoEExpertStore &store,
                                   gpu::ExpertDeviceCache *cache,
                                   std::string *why)
{
    auto reason = [&](const char *r) {
        if (why != nullptr) *why = r;
        return static_cast<GlmLoopHybrid *>(nullptr);
    };
    const hybrid::Mode mode = hybrid::ParseMode(std::getenv("LSX_CPU_MOE"));
    if (mode == hybrid::Mode::kOff)
        return reason("LSX_CPU_MOE=off");
    if (mode == hybrid::Mode::kAllGpu)
        return reason("LSX_CPU_MOE=all-gpu");
    const exec::ExecPlan &plan = exec::ActiveExecPlan();
    if (!hybrid::ShouldStartHybrid(mode, /*auto_host_experts=*/true,
                                   plan.cpu_avx512_expert_gemv))
        return reason("host AVX-512 expert path unavailable");
    if (pw.top.hidden <= 0 || pw.top.moe_inter <= 0 || pw.top.top_k <= 0 ||
        pw.top.top_k > 16 || pw.top.experts <= 0)
        return reason("bad GLM-5.4 hybrid geometry");

    const size_t need = static_cast<size_t>(store.num_layers) *
                        static_cast<size_t>(store.num_experts);
    if (store.experts.entries.size() < need)
        return reason("host expert store is not fully mapped");
    const int first_moe = std::max(0, store.experts.first_moe_layer);
    for (int l = first_moe; l < store.num_layers; ++l) {
        for (int e = 0; e < store.num_experts; ++e) {
            const auto &v = store.experts.entries[static_cast<size_t>(l) *
                                                      store.num_experts +
                                                  e];
            if (v.host_w1 == nullptr || v.host_w3 == nullptr ||
                v.host_w2 == nullptr || v.host_w1_scales == nullptr ||
                v.host_w3_scales == nullptr || v.host_w2_scales == nullptr)
                return reason("host expert view is not resident");
        }
    }

    auto *h = new GlmLoopHybrid();
    h->spec = GlmLoopHybridSpec(pw.top);
    h->placement = GlmLoopPlacementCtx{&store, cache, pw.top.hidden,
                                       pw.top.moe_inter, pw.top.experts};
    std::string err;
    h->silu = GlmLoopSiluTable(&err);
    if (h->silu == nullptr) {
        if (why != nullptr) *why = err;
        delete h;
        return nullptr;
    }
    if (!cpu::moe::InitHybridContext(&h->ctx, plan.cpu_threads_default,
                                     pw.top.top_k, h->spec, &err)) {
        if (why != nullptr)
            *why = err.empty() ? "hybrid context init failed" : err;
        delete h;
        return nullptr;
    }
    cpu::moe::SetHybridCpuBudget(h->ctx, -1);
    cpu::moe::SetHybridMode(h->ctx, false, mode == hybrid::Mode::kAllCpu);
    if (cudaHostAlloc(reinterpret_cast<void **>(&h->h_x),
                      static_cast<size_t>(pw.top.hidden) * sizeof(__half),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void **>(&h->h_routed),
                      static_cast<size_t>(pw.top.hidden) * sizeof(float),
                      cudaHostAllocDefault) != cudaSuccess) {
        if (why != nullptr) *why = "hybrid handoff pin failed";
        FreeGlmLoopHybrid(h);
        return nullptr;
    }
    return h;
}

cudaError_t RunGlmLoopRoutedExperts(
    GlmLoopHybrid *h, cudaStream_t stream, int layer,
    const moe::MoERoutedSlot *h_slots, int K, const __half *h_x,
    const __half *d_x, float *d_routed, std::string &error)
{
    (void)d_x;
    if (h == nullptr || h->ctx == nullptr || h_slots == nullptr ||
        h_x == nullptr || d_routed == nullptr || K != h->spec.topk || K > 16 ||
        h->silu == nullptr)
        return cudaErrorInvalidValue;

    std::array<cpu::moe::ExpertView, 16> views{};
    std::array<float, 16> coeffs{};
    std::int64_t bytes = 0;
    for (int k = 0; k < K; ++k) {
        cpu::moe::Placement pl;
        if (!GlmLoopResolvePlacement(&h->placement, layer, h_slots[k].eid,
                                     &pl) ||
            !pl.view.Valid()) {
            if (error.empty())
                error = "host expert view unavailable at layer " +
                        std::to_string(layer) + " id " +
                        std::to_string(h_slots[k].eid);
            return cudaErrorInvalidValue;
        }
        views[static_cast<std::size_t>(k)] = pl.view;
        coeffs[static_cast<std::size_t>(k)] = h_slots[k].coeff;
        bytes += pl.view.bytes;
        h->h_ids[static_cast<std::size_t>(k)] = h_slots[k].eid;
        h->h_coeff[static_cast<std::size_t>(k)] = h_slots[k].coeff;
    }

    cpu::ThreadPool *pool = cpu::moe::HybridPool(h->ctx);
    if (pool == nullptr) return cudaErrorInvalidValue;
    const auto t0 = std::chrono::steady_clock::now();
    if (!GlmLoopHostRoutedFfn(*pool, views.data(), coeffs.data(), K,
                              h->spec.shape.in, h->spec.shape.inter, h_x,
                              h->silu, h->scratch, h->h_routed, nullptr)) {
        if (error.empty()) error = "host routed FFN failed";
        return cudaErrorInvalidValue;
    }
    const cudaError_t e = cudaMemcpyAsync(
        d_routed, h->h_routed,
        static_cast<std::size_t>(h->spec.shape.out) * sizeof(float),
        cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;

    auto &stats = cpu::moe::HybridStats(h->ctx);
    stats.layers += 1;
    stats.experts_cpu += K;
    stats.cpu_bytes += bytes;
    stats.cpu_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    return cudaSuccess;
}
cudaError_t RunGlmLoopGemmPair(cudaStream_t stream, const __half *x,
                               const LsxNvfp4Weight &base,
                               const LsxNvfp4Weight &res, __half *y, int seq,
                               int K, int N, bool acc)
{
    cudaError_t e = lsx_nvfp4::RunLsxNvfp4Gemm(
        stream, x, base.d_packed, base.d_scales, base.global_scale, y, seq, K,
        N, acc);
    if (e != cudaSuccess) return e;
    if (res.d_packed) {
        e = lsx_nvfp4::RunLsxNvfp4Gemm(stream, x, res.d_packed, res.d_scales,
                                       res.global_scale, y, seq, K, N, true);
    }
    return e;
}

cudaError_t RunGlmLoopHeadGemv(cudaStream_t stream,
                               const LsxNvfp4Weight &base,
                               const LsxNvfp4Weight &res, const __half *x,
                               __half *y, float *y_f32, int heads, int K,
                               int N)
{
    if (!base.d_packed || K % 16 != 0)
        return cudaErrorInvalidValue;
    const int total = heads * N;
    const int blocks = (total + kThreads - 1) / kThreads;
    head_gemv_kernel<<<blocks, kThreads, 0, stream>>>(
        base.d_packed, base.d_scales, base.global_scale, x, y, y_f32, heads, K,
        N, false);
    if (cudaGetLastError() != cudaSuccess) return cudaGetLastError();
    if (res.d_packed) {
        // The residual has the same shape; accumulate it with a second launch
        // into the same output.
        head_gemv_kernel<<<blocks, kThreads, 0, stream>>>(
            res.d_packed, res.d_scales, res.global_scale, x, y, y_f32, heads,
            K, N, true);
    }
    return cudaGetLastError();
}

cudaError_t RunGlmLoopGeneration(
    cudaStream_t stream, const LoopPinnedWeights &pw,
    moe::MoEExpertStore &experts, gpu::ExpertDeviceCache &cache,
    const std::vector<int32_t> &prompt, int max_new,
    const std::vector<int> &eos_ids, bool ignore_eos,
    GlmLoopGenerationResult &result, sample::ISampler &sampler,
    const GenerationStream *gs, GlmLoopHybrid *hybrid)
{
    result = GlmLoopGenerationResult{};
    if (hybrid != nullptr && hybrid->ctx != nullptr)
        cpu::moe::HybridStats(hybrid->ctx).Reset();
    const int P = static_cast<int>(prompt.size());
    if (P <= 0 || max_new <= 0)
        return cudaErrorInvalidValue;
    const int cap = P + max_new;
    if (cap > kGlmLoopMaxContext) {
        result.error_msg = absl::StrCat("GLM-5.4 context cap is ",
                                        kGlmLoopMaxContext,
                                        " tokens (requested ", cap, ")");
        return cudaErrorInvalidValue;
    }
    for (int32_t id : prompt) {
        if (id < 0 || id >= pw.top.vocab)
            return cudaErrorInvalidValue;
    }
    Scratch s;
    cudaError_t e = s.Alloc(pw.top, cap);
    if (e != cudaSuccess) {
        s.Free();
        result.error_msg = "GLM-5.4 scratch allocation failed";
        return e;
    }
    auto cleanup = [&]() {
        s.Free();
        return cudaGetLastError();
    };
    cudaEvent_t t_start = nullptr, t_first = nullptr, t_stop = nullptr;
    cudaEventCreate(&t_start);
    cudaEventCreate(&t_first);
    cudaEventCreate(&t_stop);
    cudaEventRecord(t_start, stream);

    auto is_eos = [&](int32_t id) {
        if (ignore_eos) return false;
        return std::find(eos_ids.begin(), eos_ids.end(), id) != eos_ids.end();
    };
    std::string step_error;
    int last_pos = P - 1;
    for (int pos = 0; pos < P; ++pos) {
        e = ForwardToken(s, pw, experts, cache, pos, prompt[static_cast<size_t>(pos)],
                         pos == P - 1, stream, step_error, hybrid);
        if (e != cudaSuccess) {
            result.error_msg = step_error.empty() ? cudaGetErrorString(e)
                                                  : step_error;
            cleanup();
            return e;
        }
    }
    for (int step = 0; step < max_new; ++step) {
        e = sampler.Sample(stream, s.logits, pw.top.vocab,
                           sample::LogitType::kF32, s.token, s.maxv);
        if (e != cudaSuccess) {
            result.error_msg = "sampler failed";
            cleanup();
            return e;
        }
        int32_t tok = -1;
        float maxv = 0.0f;
        e = cudaMemcpyAsync(&tok, s.token, sizeof(tok), cudaMemcpyDeviceToHost,
                            stream);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(&maxv, s.maxv, sizeof(maxv),
                                cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) {
            cleanup();
            return e;
        }
        cudaEvent_t tok_ev = nullptr;
        cudaEventCreateWithFlags(&tok_ev, cudaEventDisableTiming);
        cudaEventRecord(tok_ev, stream);
        e = cudaEventSynchronize(tok_ev);
        cudaEventDestroy(tok_ev);
        if (e != cudaSuccess) {
            cleanup();
            return e;
        }
        result.tokens.push_back(tok);
        if (step == 0) {
            result.first_maxv = maxv;
            cudaEventRecord(t_first, stream);
        }
        if (gs) gs->Emit(static_cast<std::uint32_t>(tok),
                         static_cast<std::uint32_t>(result.tokens.size() - 1));
        if (is_eos(tok)) {
            result.eos_terminated = true;
            break;
        }
        if (gs && gs->Aborted()) break;
        // The next token needs one more forward, but the final budgeted step
        // must not advance the KV cache or replace final_logits with a row
        // that was never sampled.
        if (step + 1 >= max_new) break;
        last_pos = P + step;
        e = ForwardToken(s, pw, experts, cache, last_pos, tok, true, stream,
                         step_error, hybrid);
        if (e != cudaSuccess) {
            result.error_msg = step_error.empty() ? cudaGetErrorString(e)
                                                  : step_error;
            cleanup();
            return e;
        }
    }
    result.final_logits.resize(static_cast<size_t>(pw.top.vocab));
    e = cudaMemcpyAsync(result.final_logits.data(), s.logits,
                        static_cast<size_t>(pw.top.vocab) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
    if (e != cudaSuccess) {
        cleanup();
        return e;
    }
    cudaEventRecord(t_stop, stream);
    e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) {
        cleanup();
        return e;
    }
    float total = 0.0f, ttft = 0.0f;
    cudaEventElapsedTime(&total, t_start, t_stop);
    cudaEventElapsedTime(&ttft, t_start, t_first);
    result.total_ms = total;
    result.ttft_ms = ttft;
    result.kv_slots_used = last_pos + 1;
    result.expert_cache_slots = cache.slots;
    result.cache_hits = cache.hits;
    result.cache_misses = cache.misses;
    result.resident_bytes = pw.resident_bytes + cache.DeviceBytes();
    result.ok = true;
    cudaEventDestroy(t_start);
    cudaEventDestroy(t_first);
    cudaEventDestroy(t_stop);
    cleanup();
    return cudaSuccess;
}

}  // namespace lsxcommon::glm_moe_loop
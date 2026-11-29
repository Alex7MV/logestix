#include "lsxcommon/cosmos_dense_inference.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include <absl/strings/str_format.h>

#include "lsxcommon/cosmos_dense_constants.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/lsx_weight_gemm.h"
#include "lsxcommon/log.h"

namespace lsxcommon {
namespace cosmos {

namespace {

constexpr int kNormThreads = 256;

// ── RMSNorm: fp32 variance, fp32 gain, one rounding to FP16 ───────────────
__global__ void rms_norm_kernel(__half *__restrict__ out,
                                const __half *__restrict__ x,
                                const __half *__restrict__ w, int hidden,
                                float eps)
{
    const int row = blockIdx.x;
    const __half *xr = x + static_cast<size_t>(row) * hidden;
    __half *orow = out + static_cast<size_t>(row) * hidden;

    float sumsq = 0.f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = __half2float(xr[i]);
        sumsq += v * v;
    }
    extern __shared__ float sh[];
    sh[threadIdx.x] = sumsq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(sh[0] / static_cast<float>(hidden) + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        orow[i] = __float2half_rn(__half2float(xr[i]) * inv *
                                  __half2float(w[i]));
}

// ── Rotary: full head_dim, table rounded to FP16 before the multiply ──────
__global__ void rope_kernel(__half *__restrict__ q, __half *__restrict__ k,
                            int pos_base, int nh, int nkv, int hd, float theta)
{
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int half = hd / 2;
    if (threadIdx.x >= half) return;
    const int i = threadIdx.x;

    const float inv_freq =
        1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(hd));
    const float angle = static_cast<float>(pos_base + row) * inv_freq;
    // The reference computes cos/sin in fp32 and casts the TABLE to the body
    // dtype before multiplying; rounding after the multiply differs.
    const float c = __half2float(__float2half_rn(cosf(angle)));
    const float s = __half2float(__float2half_rn(sinf(angle)));

    const size_t q_base = (static_cast<size_t>(row) * nh + head) * hd;
    const int j0 = i;
    const int j1 = i + half;
    const float q0 = __half2float(q[q_base + j0]);
    const float q1 = __half2float(q[q_base + j1]);
    q[q_base + j0] = __float2half_rn(q0 * c - q1 * s);
    q[q_base + j1] = __float2half_rn(q1 * c + q0 * s);

    if (head < nkv) {
        const size_t k_base = (static_cast<size_t>(row) * nkv + head) * hd;
        const float k0 = __half2float(k[k_base + j0]);
        const float k1 = __half2float(k[k_base + j1]);
        k[k_base + j0] = __float2half_rn(k0 * c - k1 * s);
        k[k_base + j1] = __float2half_rn(k1 * c + k0 * s);
    }
}

// ── Split the fused q|k|v GEMV output into q, k, v ────────────────────────
__global__ void split_qkv_kernel(const __half *__restrict__ qkv,
                                 __half *__restrict__ q, __half *__restrict__ k,
                                 __half *__restrict__ v, int q_size, int kv_size)
{
    const int row = blockIdx.x;
    const size_t src = static_cast<size_t>(row) * (q_size + 2 * kv_size);
    const size_t dst = static_cast<size_t>(row) * q_size;
    for (int i = threadIdx.x; i < q_size; i += blockDim.x)
        q[dst + i] = qkv[src + i];
    for (int i = threadIdx.x; i < kv_size; i += blockDim.x)
        k[static_cast<size_t>(row) * kv_size + i] = qkv[src + q_size + i];
    for (int i = threadIdx.x; i < kv_size; i += blockDim.x)
        v[static_cast<size_t>(row) * kv_size + i] =
            qkv[src + q_size + kv_size + i];
}

// ── Append this call's keys/values into the pos-major cache ───────────────
__global__ void kv_append_kernel(const __half *__restrict__ k,
                                 const __half *__restrict__ v,
                                 __half *__restrict__ k_cache,
                                 __half *__restrict__ v_cache, int kv_base,
                                 int kv_dim)
{
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < kv_dim; i += blockDim.x) {
        k_cache[static_cast<size_t>(kv_base + row) * kv_dim + i] =
            k[static_cast<size_t>(row) * kv_dim + i];
        v_cache[static_cast<size_t>(kv_base + row) * kv_dim + i] =
            v[static_cast<size_t>(row) * kv_dim + i];
    }
}

// ── Causal GQA attention over a pos-major cache ───────────────────────────
// Block = (query row, head). The q·k dot is reduced by a fixed shared-memory
// tree and the softmax accumulator is carried in FP32 by one thread, so no
// atomicAdd is on the path to final_logits.
__global__ void attn_kernel(const __half *__restrict__ q,
                            const __half *__restrict__ k_cache,
                            const __half *__restrict__ v_cache,
                            __half *__restrict__ out, int kv_base, int nh,
                            int nkv, int hd, float scale, int kv_dim)
{
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int t = threadIdx.x;
    const int group = nh / nkv;
    const int kv_head = head / group;

    extern __shared__ float sh[];
    float *sh_dot = sh;                 // blockDim.x
    float *sh_state = sh + blockDim.x;  // 3: m, l, alpha
    float *sh_acc = sh_state + 3;       // hd

    const size_t q_base = (static_cast<size_t>(row) * nh + head) * hd;
    for (int d = t; d < hd; d += blockDim.x) sh_acc[d] = 0.f;
    if (t == 0) {
        sh_state[0] = -INFINITY;
        sh_state[1] = 0.f;
        sh_state[2] = 1.f;
    }
    __syncthreads();

    const int last = kv_base + row;
    for (int p = 0; p <= last; ++p) {
        const __half *kp =
            k_cache + static_cast<size_t>(p) * kv_dim + kv_head * hd;
        float dot = 0.f;
        for (int d = t; d < hd; d += blockDim.x)
            dot += __half2float(q[q_base + d]) * __half2float(kp[d]);
        sh_dot[t] = dot;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (t < s) sh_dot[t] += sh_dot[t + s];
            __syncthreads();
        }
        if (t == 0) {
            const float score = sh_dot[0] * scale;
            const float m_new = fmaxf(sh_state[0], score);
            const float alpha = expf(sh_state[0] - m_new);
            sh_state[1] = sh_state[1] * alpha + expf(score - m_new);
            sh_state[0] = m_new;
            sh_state[2] = alpha;
        }
        __syncthreads();
        const float alpha = sh_state[2];
        const float w = expf(sh_dot[0] * scale - sh_state[0]);
        const __half *vp =
            v_cache + static_cast<size_t>(p) * kv_dim + kv_head * hd;
        for (int d = t; d < hd; d += blockDim.x)
            sh_acc[d] = sh_acc[d] * alpha + w * __half2float(vp[d]);
        __syncthreads();
    }

    const float inv_l = sh_state[1] > 0.f ? 1.f / sh_state[1] : 0.f;
    for (int d = t; d < hd; d += blockDim.x)
        out[q_base + d] = __float2half_rn(sh_acc[d] * inv_l);
}

// ── relu(x)^2 in fp32, rounded once ───────────────────────────────────────
__global__ void relu2_kernel(__half *__restrict__ x, int64_t n)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __half2float(x[i]);
    const float r = v > 0.f ? v : 0.f;
    x[i] = __float2half_rn(r * r);
}

__global__ void embed_gather_kernel(const __half *__restrict__ embed,
                                    const int32_t *__restrict__ ids, int hidden,
                                    __half *__restrict__ out)
{
    const int row = blockIdx.x;
    const __half *src = embed + static_cast<size_t>(ids[row]) * hidden;
    __half *dst = out + static_cast<size_t>(row) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) dst[i] = src[i];
}

// Deterministic argmax: strided scan per thread, then a tree that compares the
// (value, index) pair so a tie always resolves to the SAME index. No atomics.
__global__ void argmax_kernel(const float *__restrict__ logits, int n,
                              int32_t *__restrict__ out)
{
    const int stride = blockDim.x;
    float best = -INFINITY;
    int best_i = 0;
    for (int i = threadIdx.x; i < n; i += stride) {
        const float v = logits[i];
        if (v > best) {
            best = v;
            best_i = i;
        }
    }
    // (value in sh[2t], index in sh[2t+1])
    extern __shared__ float sh[];
    sh[2 * threadIdx.x] = best;
    sh[2 * threadIdx.x + 1] = __int_as_float(best_i);
    __syncthreads();
    for (int s = stride / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float va = sh[2 * threadIdx.x];
            const float vb = sh[2 * (threadIdx.x + s)];
            const int ia = __float_as_int(sh[2 * threadIdx.x + 1]);
            const int ib = __float_as_int(sh[2 * (threadIdx.x + s) + 1]);
            const bool take_b = (vb > va) || (vb == va && ib < ia);
            if (take_b) {
                sh[2 * threadIdx.x] = vb;
                sh[2 * threadIdx.x + 1] = __int_as_float(ib);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = __float_as_int(sh[1]);
}

} // namespace

// ── Kernels (public, pinned by the kernel test) ───────────────────────────

cudaError_t RunCosmosRmsNorm(cudaStream_t stream, __half *out, const __half *x,
                             const __half *w, int rows, int hidden, float eps)
{
    if (out == nullptr || x == nullptr || w == nullptr || rows <= 0 ||
        hidden <= 0)
        return cudaErrorInvalidValue;
    const int t = hidden >= kNormThreads ? kNormThreads
                                         : (hidden + 31) / 32 * 32;
    rms_norm_kernel<<<rows, t, sizeof(float) * static_cast<size_t>(t), stream>>>(
        out, x, w, hidden, eps);
    return cudaGetLastError();
}

cudaError_t RunCosmosRope(cudaStream_t stream, __half *q, __half *k,
                          int pos_base, int seq, int nh, int nkv, int hd,
                          float theta)
{
    if (q == nullptr || k == nullptr || seq <= 0 || nh <= 0 || nkv <= 0 ||
        hd <= 0 || (hd % 2) != 0)
        return cudaErrorInvalidValue;
    const int t = (hd / 2 + 31) / 32 * 32;
    rope_kernel<<<dim3(seq, nh), t, 0, stream>>>(q, k, pos_base, nh, nkv, hd,
                                                 theta);
    return cudaGetLastError();
}

cudaError_t RunCosmosAttention(cudaStream_t stream, const __half *q,
                               const __half *k_cache, const __half *v_cache,
                               __half *out, int seq, int kv_base, int nh,
                               int nkv, int hd, float scale, int max_total)
{
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
        out == nullptr || seq <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 ||
        nh % nkv != 0)
        return cudaErrorInvalidValue;
    (void)max_total;
    const int t = hd >= kNormThreads ? kNormThreads : ((hd + 31) / 32 * 32);
    const size_t shm = sizeof(float) * static_cast<size_t>(t + 3 + hd);
    attn_kernel<<<dim3(seq, nh), t, shm, stream>>>(q, k_cache, v_cache, out,
                                                   kv_base, nh, nkv, hd, scale,
                                                   nkv * hd);
    return cudaGetLastError();
}

cudaError_t RunCosmosRelu2(cudaStream_t stream, __half *x, int64_t n)
{
    if (x == nullptr || n <= 0) return cudaErrorInvalidValue;
    const int64_t blocks = (n + kNormThreads - 1) / kNormThreads;
    relu2_kernel<<<static_cast<unsigned>(blocks), kNormThreads, 0, stream>>>(x, n);
    return cudaGetLastError();
}

cudaError_t RunCosmosEmbedGather(cudaStream_t stream, const __half *embed,
                                 const int32_t *ids, int seq, int hidden,
                                 __half *out)
{
    if (embed == nullptr || ids == nullptr || out == nullptr || seq <= 0 ||
        hidden <= 0)
        return cudaErrorInvalidValue;
    embed_gather_kernel<<<seq, kNormThreads, 0, stream>>>(embed, ids, hidden,
                                                          out);
    return cudaGetLastError();
}

cudaError_t RunCosmosLogitsArgmax(cudaStream_t stream,
                                  const gemv::DenseWeight &head,
                                  const __half *x, float *d_logits,
                                  int32_t *d_argmax)
{
    if (!head.valid() || x == nullptr || d_logits == nullptr ||
        d_argmax == nullptr)
        return cudaErrorInvalidValue;
    // y[1, vocab] = x[1, hidden] · W[vocab, hidden]ᵀ through the shared GEMV, so
    // the decode's bound kernel is the same code path every family uses.
    cudaError_t e = gemv::RunLxGemmVec(stream, head.d_data, x, 1, head.rows,
                                       head.cols, head.dtype, gemv::LxDtype::kF16,
                                       1.f, d_logits, gemv::LxDtype::kF32, 0.f);
    if (e != cudaSuccess) return e;
    const size_t shm = sizeof(float) * static_cast<size_t>(2 * kNormThreads);
    argmax_kernel<<<1, kNormThreads, shm, stream>>>(d_logits, head.rows, d_argmax);
    return cudaGetLastError();
}

// ── KV cache ──────────────────────────────────────────────────────────────

cudaError_t CosmosKvCache::Allocate(const CosmosPinnedWeights &pw,
                                    int max_total_rows, cudaStream_t stream)
{
    Free();
    if (max_total_rows <= 0 || pw.layers.empty()) return cudaErrorInvalidValue;
    // The row width comes from the ARTIFACT's topology, never from the frozen
    // passport: a synthetic fixture is 2 kv-heads x 8 dims, and sizing the cache
    // from the passport (1024) would allocate 64x too much while a smaller
    // passport would have written past the end.
    const size_t row_elems = static_cast<size_t>(pw.top.num_key_value_heads) *
                             static_cast<size_t>(pw.top.head_dim);
    if (row_elems == 0) return cudaErrorInvalidValue;
    const size_t elems = pw.layers.size() * static_cast<size_t>(max_total_rows) *
                         row_elems;
    const size_t bytes = elems * sizeof(__half);
    cudaError_t e = cudaMalloc(reinterpret_cast<void **>(&d_k), bytes);
    if (e != cudaSuccess) return e;
    e = cudaMalloc(reinterpret_cast<void **>(&d_v), bytes);
    if (e != cudaSuccess) {
        cudaFree(d_k);
        d_k = nullptr;
        return e;
    }
    e = cudaMemsetAsync(d_k, 0, bytes, stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(d_v, 0, bytes, stream);
    if (e != cudaSuccess) {
        Free();
        return e;
    }
    max_total = max_total_rows;
    kv_rows = 0;
    last_tok = -1;
    cache_bytes = static_cast<int64_t>(2 * bytes);
    return cudaSuccess;
}

cudaError_t CosmosKvCache::EnsureCapacity(const CosmosPinnedWeights &pw,
                                          int needed, cudaStream_t stream)
{
    if (needed <= max_total) return cudaSuccess;
    int grown = max_total > 0 ? max_total : 256;
    while (grown < needed) grown *= 2;
    return Allocate(pw, grown, stream);
}

void CosmosKvCache::Free()
{
    cudaFree(d_k);
    cudaFree(d_v);
    d_k = nullptr;
    d_v = nullptr;
    last_tok = -1;
    kv_rows = 0;
    max_total = 0;
    cache_bytes = 0;
}

// ── Generation driver ─────────────────────────────────────────────────────

namespace {

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// One forward pass over `seq` new tokens.
//
// `kv_base` is the cache row this call starts writing at. `emit_logits` runs the
// final norm + lm_head + argmax for the LAST row, leaving the logits in
// `d_logits` and (optionally) copied to `out_logits`.
cudaError_t ForwardPass(const CosmosPinnedWeights &pw, CosmosKvCache *kv,
                        const int32_t *d_ids, int seq, int kv_base,
                        __half *d_x, __half *d_norm, __half *d_qkv,
                        __half *d_q, __half *d_k, __half *d_v, __half *d_attn,
                        __half *d_proj, float *d_logits, int32_t *d_argmax,
                        bool emit_logits, std::vector<float> *out_logits)
{
    const CosmosTopology &top = pw.top;
    const int H = top.hidden_size;
    const int NH = top.num_attention_heads;
    const int NKV = top.num_key_value_heads;
    const int HD = top.head_dim;
    const int I = top.intermediate_size;
    const int Q = NH * HD;
    const int KVD = NKV * HD;
    const float scale = 1.f / sqrtf(static_cast<float>(HD));
    const float eps = static_cast<float>(top.rms_norm_eps);
    cudaStream_t s = nullptr;

    cudaError_t e = RunCosmosEmbedGather(
        s, static_cast<const __half *>(pw.embed.d_data), d_ids, seq, H, d_x);
    if (e != cudaSuccess) return e;

    const size_t kv_layer_elems =
        static_cast<size_t>(kv->max_total) * static_cast<size_t>(KVD);

    for (size_t l = 0; l < pw.layers.size(); ++l) {
        const CosmosLayerWeights &lw = pw.layers[l];

        e = RunCosmosRmsNorm(s, d_norm, d_x, lw.d_input_norm, seq, H, eps);
        if (e != cudaSuccess) return e;
        e = RunWeightGemm(s, d_norm, lw.qkv_nv, lw.qkv, d_qkv,
                          {seq, H, Q + 2 * KVD});
        if (e != cudaSuccess) return e;
        // The residual planes, when the tree carries them: the SAME projection's
        // further NVFP4 records, each added into the same buffer. Arithmetic is
        // "base dot rounds, then each residual dot adds and rounds once more",
        // which is the order phi-4, gemma-4 and dory use for one plane. Depth 1
        // is ~8 effective bits, depth 2 ~12 — the depth is the artifact's, read
        // from which handles the loader filled, and the decode has no branch on
        // a conversion option.
        if (lw.qkv_res.d_packed != nullptr) {
            e = RunWeightGemm(s, d_norm, lw.qkv_res, gemv::DenseWeight{}, d_qkv,
                              {seq, H, Q + 2 * KVD}, /*acc=*/true);
            if (e != cudaSuccess) return e;
        }
        if (lw.qkv_res2.d_packed != nullptr) {
            e = RunWeightGemm(s, d_norm, lw.qkv_res2, gemv::DenseWeight{}, d_qkv,
                              {seq, H, Q + 2 * KVD}, /*acc=*/true);
            if (e != cudaSuccess) return e;
        }

        split_qkv_kernel<<<seq, kNormThreads, 0, s>>>(d_qkv, d_q, d_k, d_v, Q,
                                                      KVD);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;

        e = RunCosmosRope(s, d_q, d_k, kv_base, seq, NH, NKV, HD,
                          static_cast<float>(top.rope_theta));
        if (e != cudaSuccess) return e;

        __half *k_layer = kv->d_k + l * kv_layer_elems;
        __half *v_layer = kv->d_v + l * kv_layer_elems;
        kv_append_kernel<<<seq, kNormThreads, 0, s>>>(d_k, d_v, k_layer, v_layer,
                                                      kv_base, KVD);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;

        e = RunCosmosAttention(s, d_q, k_layer, v_layer, d_attn, seq, kv_base,
                               NH, NKV, HD, scale, kv->max_total);
        if (e != cudaSuccess) return e;

        // o_proj accumulates straight into the residual stream, so the add is
        // the GEMM's own beta term rather than a separate pass.
        e = RunWeightGemm(s, d_attn, lw.o_nv, lw.o, d_x, {seq, Q, H},
                          /*acc=*/true);
        if (e != cudaSuccess) return e;
        if (lw.o_res.d_packed != nullptr) {
            e = RunWeightGemm(s, d_attn, lw.o_res, gemv::DenseWeight{}, d_x,
                              {seq, Q, H}, /*acc=*/true);
            if (e != cudaSuccess) return e;
        }
        if (lw.o_res2.d_packed != nullptr) {
            e = RunWeightGemm(s, d_attn, lw.o_res2, gemv::DenseWeight{}, d_x,
                              {seq, Q, H}, /*acc=*/true);
            if (e != cudaSuccess) return e;
        }

        e = RunCosmosRmsNorm(s, d_norm, d_x, lw.d_post_norm, seq, H, eps);
        if (e != cudaSuccess) return e;
        e = RunWeightGemm(s, d_norm, lw.up_nv, lw.up, d_proj, {seq, H, I});
        if (e != cudaSuccess) return e;
        if (lw.up_res.d_packed != nullptr) {
            e = RunWeightGemm(s, d_norm, lw.up_res, gemv::DenseWeight{}, d_proj,
                              {seq, H, I}, /*acc=*/true);
            if (e != cudaSuccess) return e;
        }
        if (lw.up_res2.d_packed != nullptr) {
            e = RunWeightGemm(s, d_norm, lw.up_res2, gemv::DenseWeight{}, d_proj,
                              {seq, H, I}, /*acc=*/true);
            if (e != cudaSuccess) return e;
        }
        e = RunCosmosRelu2(s, d_proj, static_cast<int64_t>(seq) * I);
        if (e != cudaSuccess) return e;
        e = RunWeightGemm(s, d_proj, lw.down_nv, lw.down, d_x, {seq, I, H},
                          /*acc=*/true);
        if (e != cudaSuccess) return e;
        if (lw.down_res.d_packed != nullptr) {
            e = RunWeightGemm(s, d_proj, lw.down_res, gemv::DenseWeight{}, d_x,
                              {seq, I, H}, /*acc=*/true);
            if (e != cudaSuccess) return e;
        }
        if (lw.down_res2.d_packed != nullptr) {
            e = RunWeightGemm(s, d_proj, lw.down_res2, gemv::DenseWeight{}, d_x,
                              {seq, I, H}, /*acc=*/true);
            if (e != cudaSuccess) return e;
        }
    }

    if (!emit_logits) return cudaSuccess;

    const __half *last_row = d_x + static_cast<size_t>(seq - 1) * H;
    e = RunCosmosRmsNorm(s, d_norm, last_row, pw.d_final_norm, 1, H, eps);
    if (e != cudaSuccess) return e;
    e = RunCosmosLogitsArgmax(s, pw.head, d_norm, d_logits, d_argmax);
    if (e != cudaSuccess) return e;
    if (out_logits != nullptr) {
        out_logits->assign(static_cast<size_t>(pw.head.rows), 0.f);
        e = cudaMemcpyAsync(out_logits->data(), d_logits,
                            static_cast<size_t>(pw.head.rows) * sizeof(float),
                            cudaMemcpyDeviceToHost, s);
        if (e != cudaSuccess) return e;
        e = cudaStreamSynchronize(s);
    }
    return e;
}

// Turns the logits row into the next token: greedy uses the fused argmax the
// logits kernel already wrote, anything else routes the same row through the
// request's sampler (one call in flight per host thread).
cudaError_t SelectNextToken(const float *d_logits, int vocab,
                            const int32_t *d_argmax,
                            sample::ISampler *sampler, int32_t *next)
{
    if (sampler == nullptr || sampler->IsGreedy())
        return cudaMemcpy(next, d_argmax, sizeof(int32_t),
                          cudaMemcpyDeviceToHost);
    float maxv = 0.f;
    return sample::SampleToHost(nullptr, *sampler, d_logits, vocab,
                                sample::LogitType::kF32, next, &maxv);
}

} // namespace

cudaError_t RunCosmosGeneration(const CosmosPinnedWeights &pw,
                                CosmosKvCache *kv,
                                const std::vector<int32_t> &prompt,
                                const CosmosGenOptions &opt,
                                CosmosGenResult &out)
{
    out = CosmosGenResult{};
    if (prompt.empty()) {
        out.error_msg = "empty prompt";
        return cudaErrorInvalidValue;
    }
    const CosmosTopology &top = pw.top;
    const int H = top.hidden_size;
    const int NH = top.num_attention_heads;
    const int NKV = top.num_key_value_heads;
    const int HD = top.head_dim;
    const int I = top.intermediate_size;
    const int Q = NH * HD;
    const int KVD = NKV * HD;
    const int max_gen = opt.max_gen_tokens > 0 ? opt.max_gen_tokens : 1;
    const int seq0 = static_cast<int>(prompt.size());
    const int total_rows = seq0 + max_gen + 8;

    // Own cache when the caller passes none: the same code path, no persistence.
    CosmosKvCache local_kv;
    CosmosKvCache *cache = kv;
    if (cache == nullptr) {
        cudaError_t e = local_kv.Allocate(pw, total_rows, nullptr);
        if (e != cudaSuccess) {
            out.error_msg = "kv allocation failed";
            return e;
        }
        cache = &local_kv;
    } else {
        cudaError_t e = cache->EnsureCapacity(pw, total_rows, nullptr);
        if (e != cudaSuccess) {
            out.error_msg = "kv growth failed";
            return e;
        }
    }

    // Workspace: every buffer is sized for the prefill, the largest pass.
    __half *buf = nullptr;
    const size_t per_seq = static_cast<size_t>(H) + H + (Q + 2 * KVD) + Q + KVD +
                           KVD + Q + I;
    const size_t buf_elems = static_cast<size_t>(seq0) * per_seq;
    cudaError_t e = cudaMalloc(reinterpret_cast<void **>(&buf),
                               buf_elems * sizeof(__half));
    if (e != cudaSuccess) {
        out.error_msg = "workspace allocation failed";
        if (kv == nullptr) local_kv.Free();
        return e;
    }
    size_t off = 0;
    __half *d_x = buf + off;     off += static_cast<size_t>(seq0) * H;
    __half *d_norm = buf + off;  off += static_cast<size_t>(seq0) * H;
    __half *d_qkv = buf + off;   off += static_cast<size_t>(seq0) * (Q + 2 * KVD);
    __half *d_q = buf + off;     off += static_cast<size_t>(seq0) * Q;
    __half *d_k = buf + off;     off += static_cast<size_t>(seq0) * KVD;
    __half *d_v = buf + off;     off += static_cast<size_t>(seq0) * KVD;
    __half *d_attn = buf + off;  off += static_cast<size_t>(seq0) * Q;
    __half *d_proj = buf + off;  off += static_cast<size_t>(seq0) * I;

    float *d_logits = nullptr;
    int32_t *d_argmax = nullptr;
    int32_t *d_ids = nullptr;
    e = cudaMalloc(reinterpret_cast<void **>(&d_logits),
                   static_cast<size_t>(pw.head.rows) * sizeof(float));
    if (e == cudaSuccess)
        e = cudaMalloc(reinterpret_cast<void **>(&d_argmax), sizeof(int32_t));
    if (e == cudaSuccess)
        e = cudaMalloc(reinterpret_cast<void **>(&d_ids),
                       static_cast<size_t>(seq0) * sizeof(int32_t));
    auto free_all = [&]() {
        cudaFree(buf);
        cudaFree(d_logits);
        cudaFree(d_argmax);
        cudaFree(d_ids);
        if (kv == nullptr) local_kv.Free();
    };
    if (e != cudaSuccess) {
        out.error_msg = "logits/ids allocation failed";
        free_all();
        return e;
    }

    e = cudaMemcpyAsync(d_ids, prompt.data(),
                        static_cast<size_t>(seq0) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, nullptr);
    if (e != cudaSuccess) {
        out.error_msg = "prompt upload failed";
        free_all();
        return e;
    }

    const auto t_start = Clock::now();
    const int kv_base0 = cache->kv_rows;
    e = ForwardPass(pw, cache, d_ids, seq0, kv_base0, d_x, d_norm, d_qkv, d_q,
                    d_k, d_v, d_attn, d_proj, d_logits, d_argmax,
                    /*emit_logits=*/true, kv == nullptr ? nullptr : &out.final_logits);
    if (e != cudaSuccess) {
        out.error_msg = absl::StrFormat("prefill failed: %s",
                                        cudaGetErrorString(e));
        free_all();
        return e;
    }
    int32_t next = 0;
    e = SelectNextToken(d_logits, pw.head.rows, d_argmax, opt.sampler, &next);
    if (e != cudaSuccess) {
        out.error_msg = "token selection failed";
        free_all();
        return e;
    }
    out.ttft_ms = MsSince(t_start);
    out.first_token = next;
    out.tokens.push_back(next);
    if (opt.gs != nullptr) opt.gs->Emit(static_cast<std::uint32_t>(next), 0);

    int kv_base = kv_base0 + seq0;
    bool stop = false;
    for (int step = 1; step < max_gen && !stop; ++step) {
        // Cancellation is polled BETWEEN steps through the shared handle:
        // never inside a kernel, never in a way that can tear a half-published
        // token.
        if (opt.gs != nullptr && opt.gs->Aborted()) {
            out.aborted = true;
            break;
        }
        if (!opt.ignore_eos && opt.eos_id >= 0 && next == opt.eos_id) {
            out.eos_terminated = true;
            break;
        }
        e = cudaMemcpyAsync(d_ids, &next, sizeof(int32_t), cudaMemcpyHostToDevice,
                            nullptr);
        if (e != cudaSuccess) {
            out.error_msg = "token upload failed";
            free_all();
            return e;
        }
        e = ForwardPass(pw, cache, d_ids, 1, kv_base, d_x, d_norm, d_qkv, d_q,
                        d_k, d_v, d_attn, d_proj, d_logits, d_argmax,
                        /*emit_logits=*/true,
                        kv == nullptr ? nullptr : &out.final_logits);
        if (e != cudaSuccess) {
            out.error_msg = absl::StrFormat("decode step %d failed: %s", step,
                                            cudaGetErrorString(e));
            free_all();
            return e;
        }
        e = SelectNextToken(d_logits, pw.head.rows, d_argmax, opt.sampler,
                            &next);
        if (e != cudaSuccess) {
            out.error_msg = "token selection failed";
            free_all();
            return e;
        }
        out.tokens.push_back(next);
        if (opt.gs != nullptr)
            opt.gs->Emit(static_cast<std::uint32_t>(next),
                         static_cast<std::uint32_t>(step));
        kv_base += 1;
        if (!opt.ignore_eos && opt.eos_id >= 0 && next == opt.eos_id)
            out.eos_terminated = true;
    }

    out.total_ms = MsSince(t_start);
    out.resident_bytes = pw.resident_bytes + cache->Bytes();
    if (kv != nullptr) {
        kv->kv_rows = kv_base;
        kv->last_tok = next;
    }
    out.ok = true;
    free_all();
    return cudaSuccess;
}

} // namespace cosmos
} // namespace lsxcommon

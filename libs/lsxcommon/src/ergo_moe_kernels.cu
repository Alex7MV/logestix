// Amazon-FMR/Ergo device kernels (see ergo_moe_kernels.h for the contracts).
// Deterministic: fixed partitioning, fixed reduction order, no atomicAdd in
// anything that feeds final_logits (nvfp4-blackwell-conventions §sandbox).
#include "lsxcommon/ergo_moe_kernels.h"

#include "lsx_kernels_common.cuh"

#include <cfloat>
#include <cmath>

namespace lsxcommon::ergo {
namespace {

constexpr int kThreads = 256;

inline int Blocks(int64_t n)
{
    return static_cast<int>(n / kThreads) + (n % kThreads != 0);
}

// sigmoid in F32, matching the reference's `logits.sigmoid()` on F32 logits.
__device__ __forceinline__ float SigmoidF32(float v)
{
    return 1.0f / (1.0f + __expf(-v));
}

// ── interleaved RoPE ────────────────────────────────────────────────────────
// One thread per (head, pair j). rot pairs (2j, 2j+1) with
// angle = pos * theta^(-2j/head_dim). The angle is formed in double so a long
// context keeps phase (the reference multiplies in float64 as well).
__global__ void InterleavedRopeKernel(__half *__restrict__ q,
                                      __half *__restrict__ k, int seq,
                                      int q_heads, int k_heads, int head_dim,
                                      double theta, int pos_base)
{
    const int half_dim = head_dim / 2;
    const int total = seq * (q_heads + k_heads) * half_dim;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += gridDim.x * blockDim.x) {
        int rest = idx;
        const int j = rest % half_dim;
        rest /= half_dim;
        const int head_total = q_heads + k_heads;
        const int h = rest % head_total;
        const int t = rest / head_total;
        const bool is_q = h < q_heads;
        const int hh = is_q ? h : h - q_heads;

        const double freq = pow(theta, -static_cast<double>(2 * j) /
                                           static_cast<double>(head_dim));
        const double angle = static_cast<double>(pos_base + t) * freq;
        const float c = static_cast<float>(cos(angle));
        const float s = static_cast<float>(sin(angle));

        __half *base = is_q ? (q + (static_cast<int64_t>(t) * q_heads + hh) *
                                       head_dim)
                            : (k + (static_cast<int64_t>(t) * k_heads + hh) *
                                       head_dim);
        const float x0 = __half2float(base[2 * j]);
        const float x1 = __half2float(base[2 * j + 1]);
        // rotate_half: (-x1, x0) paired with (x0, x1).
        const float y0 = __fmul_rn(x0, c) - __fmul_rn(x1, s);
        const float y1 = __fmul_rn(x1, c) + __fmul_rn(x0, s);
        base[2 * j] = __float2half_rn(y0);
        base[2 * j + 1] = __float2half_rn(y1);
    }
}

// ── per-head RMSNorm (plain weight form) ────────────────────────────────────
__global__ void HeadNormKernel(const __half *__restrict__ x,
                               const __half *__restrict__ w,
                               __half *__restrict__ out, int rows, int heads,
                               int head_dim, float eps)
{
    const int64_t row_heads = static_cast<int64_t>(rows) * heads;
    for (int64_t hl = blockIdx.x; hl < row_heads; hl += gridDim.x) {
        const __half *xr = x + hl * head_dim;
        __half *orow = out + hl * head_dim;
        extern __shared__ float sq[];
        float sum = 0.0f;
        for (int j = threadIdx.x; j < head_dim; j += blockDim.x) {
            const float v = __half2float(xr[j]);
            sum = __fadd_rn(sum, __fmul_rn(v, v));
        }
        sq[threadIdx.x] = sum;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s)
                sq[threadIdx.x] = __fadd_rn(sq[threadIdx.x], sq[threadIdx.x + s]);
            __syncthreads();
        }
        const float inv = rsqrtf(
            __fadd_rn(__fdiv_rn(sq[0], static_cast<float>(head_dim)), eps));
        for (int j = threadIdx.x; j < head_dim; j += blockDim.x)
            orow[j] = __float2half_rn(__fmul_rn(
                __fmul_rn(__half2float(xr[j]), inv), __half2float(w[j])));
        __syncthreads();
    }
}

// ── residual gate ───────────────────────────────────────────────────────────
__global__ void ResidualGateKernel(const __half *__restrict__ branch,
                                   const __half *__restrict__ residual,
                                   const float *__restrict__ w,
                                   __half *__restrict__ out, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        const float wv = w[i];
        const float b = SigmoidF32(wv);
        // r = sqrt(1+b) * exp(-0.5*softplus(w)); softplus(w) = log1p(exp(w)).
        const float softplus = log1pf(expf(wv));
        const float r = sqrtf(1.0f + b) * expf(-0.5f * softplus);
        out[i] = __float2half_rn(__fadd_rn(__fmul_rn(b, __half2float(branch[i])),
                                           __fmul_rn(r, __half2float(residual[i]))));
    }
}

// ── residual gate, f32 stream ────────────────────────────────────────────────
// The reference keeps the residual stream in f32 and rounds only at projection
// inputs (vllm/models/ergo/nvidia/model.py). That is load-bearing for THIS
// checkpoint: its layers drive a single coordinate from 1.1x the row mean in the
// embedding to 589x by layer 48, so an f16 stream loses 34.5% of a
// median-magnitude channel's value at that depth while the reference keeps 24
// bits. The branch (a projection output) stays f16; the stream does not.
__global__ void ResidualGateF32Kernel(const __half *__restrict__ branch,
                                      const float *__restrict__ residual,
                                      const float *__restrict__ w,
                                      float *__restrict__ out, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        const float wv = w[i];
        const float b = SigmoidF32(wv);
        const float softplus = log1pf(expf(wv));
        const float r = sqrtf(1.0f + b) * expf(-0.5f * softplus);
        out[i] = __fadd_rn(__fmul_rn(b, __half2float(branch[i])),
                           __fmul_rn(r, residual[i]));
    }
}

// ── router ──────────────────────────────────────────────────────────────────
// One block per row: E F32 logits in shared memory, sigmoid, top-K of
// (score + bias) selected on thread 0 (deterministic tie-break: lower id wins),
// then the K coefficients are renormalised by their sum.
__global__ void RouterKernel(const float *__restrict__ router_w,
                             const float *__restrict__ router_bias,
                             const __half *__restrict__ x, int E, int K, int H,
                             float routed_scale, ErgoRoutedSlot *__restrict__ out)
{
    extern __shared__ float smem[];
    float *logits = smem;               // [E]
    ErgoRoutedSlot *sel = reinterpret_cast<ErgoRoutedSlot *>(smem + E);  // [K]
    float *score = smem + E + 2 * K;    // [E]
    const int t = blockIdx.x;
    const __half *xr = x + static_cast<int64_t>(t) * H;

    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float *wr = router_w + static_cast<int64_t>(e) * H;
        float acc = 0.0f;
        for (int k = 0; k < H; ++k)
            acc = __fadd_rn(acc, __fmul_rn(wr[k], __half2float(xr[k])));
        logits[e] = acc;
        score[e] = SigmoidF32(acc);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        // Selection over the E candidates, one pass per slot. Ties resolve to
        // the LOWER expert id because the scan goes ascending and only a
        // strictly greater value replaces the current best.
        for (int k = 0; k < K; ++k) {
            int best = -1;
            float bestv = -FLT_MAX;
            for (int e = 0; e < E; ++e) {
                const float v = score[e] + router_bias[e];
                bool taken = false;
                for (int j = 0; j < k; ++j)
                    if (sel[j].eid == e) {
                        taken = true;
                        break;
                    }
                if (taken) continue;
                if (v > bestv) {
                    bestv = v;
                    best = e;
                }
            }
            sel[k].eid = best;
            sel[k].coeff = best >= 0 ? score[best] : 0.0f;
        }
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum = __fadd_rn(sum, sel[k].coeff);
        const float denom = __fadd_rn(sum, 1e-20f);
        // Emit ascending expert id, so the caller's per-slot accumulation order
        // is fixed regardless of the selection order above.
        ErgoRoutedSlot sorted[8];
        for (int k = 0; k < K; ++k) sorted[k] = sel[k];
        for (int a = 1; a < K; ++a) {
            ErgoRoutedSlot v = sorted[a];
            int b = a - 1;
            while (b >= 0 && sorted[b].eid > v.eid) {
                sorted[b + 1] = sorted[b];
                --b;
            }
            sorted[b + 1] = v;
        }
        for (int k = 0; k < K; ++k) {
            ErgoRoutedSlot r = sorted[k];
            r.coeff = __fmul_rn(__fdiv_rn(r.coeff, denom), routed_scale);
            out[static_cast<int64_t>(t) * K + k] = r;
        }
    }
}

// ── per-route expert output RMSNorm ─────────────────────────────────────────
// One block per route: rms over H, then parts[k][i] = coeff*nrms*y*scale.
__device__ __forceinline__ float ToF32(__half v) { return __half2float(v); }
__device__ __forceinline__ float ToF32(float v) { return v; }

// `y` is templated because the routed experts' down-projection can exceed
// FP16's 65504 on real inputs (measured 7.45e4), and an F16 store turns that
// into +inf, which makes rstd 0 and the whole route NaN. The caller passes F32
// then; the F16 instantiation is byte-for-byte the old behaviour.
template <typename YT>
__global__ void ExpertNormKernel(const YT *__restrict__ y,
                                 const float *__restrict__ scale,
                                 const int32_t *__restrict__ eids,
                                 const float *__restrict__ coeffs, float *parts,
                                 int H, float eps)
{
    extern __shared__ float sq[];
    const int k = blockIdx.x;
    const YT *yr = y + static_cast<int64_t>(k) * H;
    const float *sr = scale + static_cast<int64_t>(eids[k]) * H;
    float *pr = parts + static_cast<int64_t>(k) * H;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = ToF32(yr[i]);
        sum = __fadd_rn(sum, __fmul_rn(v, v));
    }
    sq[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            sq[threadIdx.x] = __fadd_rn(sq[threadIdx.x], sq[threadIdx.x + s]);
        __syncthreads();
    }
    const float inv =
        rsqrtf(__fadd_rn(__fdiv_rn(sq[0], static_cast<float>(H)), eps));
    const float c = coeffs[k];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __fmul_rn(ToF32(yr[i]), inv);
        pr[i] = __fmul_rn(__fmul_rn(c, v), sr[i]);
    }
}

__global__ void RoutedSumKernel(const float *__restrict__ parts,
                                float *__restrict__ out, int K, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k)
            acc = __fadd_rn(acc, parts[static_cast<int64_t>(k) * n + i]);
        out[i] = acc;
    }
}

__global__ void MoeCombineKernel(const float *__restrict__ routed,
                                 const __half *__restrict__ shared,
                                 __half *__restrict__ out, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        out[i] = __float2half_rn(
            __fadd_rn(routed[i], __half2float(shared[i])));
}

} // namespace

cudaError_t RunErgoRopeInterleaved(cudaStream_t stream, __half *q, __half *k,
                                   int seq, int q_heads, int k_heads,
                                   int head_dim, float theta, int pos_base)
{
    const int64_t total = static_cast<int64_t>(seq) *
                          (q_heads + k_heads) * (head_dim / 2);
    if (total == 0) return cudaSuccess;
    const int blocks = Blocks(total);
    InterleavedRopeKernel<<<blocks, kThreads, 0, stream>>>(
        q, k, seq, q_heads, k_heads, head_dim, static_cast<double>(theta),
        pos_base);
    return cudaGetLastError();
}

cudaError_t RunErgoHeadNorm(cudaStream_t stream, const __half *x,
                            const __half *w, __half *out, int rows, int heads,
                            int head_dim, float eps)
{
    if (rows <= 0 || heads <= 0 || head_dim <= 0) return cudaSuccess;
    const int64_t row_heads = static_cast<int64_t>(rows) * heads;
    const int blocks = static_cast<int>(row_heads) < 512
                           ? static_cast<int>(row_heads)
                           : 512;
    HeadNormKernel<<<blocks, 128, 128 * sizeof(float), stream>>>(
        x, w, out, rows, heads, head_dim, eps);
    return cudaGetLastError();
}

cudaError_t RunErgoResidualGate(cudaStream_t stream, const __half *branch,
                                const __half *residual, const float *w,
                                __half *out, int n)
{
    if (n <= 0) return cudaSuccess;
    ResidualGateKernel<<<Blocks(n), kThreads, 0, stream>>>(branch, residual, w,
                                                           out, n);
    return cudaGetLastError();
}

cudaError_t RunErgoResidualGateF32(cudaStream_t stream, const __half *branch,
                                   const float *residual, const float *w,
                                   float *out, int n)
{
    if (n <= 0) return cudaSuccess;
    ResidualGateF32Kernel<<<Blocks(n), kThreads, 0, stream>>>(branch, residual,
                                                              w, out, n);
    return cudaGetLastError();
}

// Plain RMSNorm over one row, reading an f32 stream and writing the f16
// projection input: `out = (x/rms(x)) * w`, the reference's
// `norm(residual).to(branch_dtype)`.
__global__ void NormRowF32ToF16Kernel(const float *__restrict__ x,
                                      const __half *__restrict__ w,
                                      __half *__restrict__ out, int n, float eps)
{
    // One block, strided over the row; the squared sum reduces through shared
    // memory, so the result does not depend on the thread count.
    __shared__ float part[256];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[i];
        acc = __fadd_rn(acc, v * v);
    }
    part[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off)
            part[threadIdx.x] =
                __fadd_rn(part[threadIdx.x], part[threadIdx.x + off]);
        __syncthreads();
    }
    const float rstd = rsqrtf(part[0] / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        out[i] = __float2half_rn(
            __fmul_rn(__fmul_rn(x[i], rstd), __half2float(w[i])));
}

constexpr int NormRowThreads = 256;

cudaError_t RunErgoNormRowF32(cudaStream_t stream, const float *x,
                              const __half *w, __half *out, int n, float eps)
{
    if (n <= 0) return cudaSuccess;
    NormRowF32ToF16Kernel<<<1, NormRowThreads, 0, stream>>>(x, w, out, n, eps);
    return cudaGetLastError();
}

cudaError_t RunErgoRouter(cudaStream_t stream, const float *router_w,
                          const float *router_bias, const __half *x, int seq,
                          int E, int K, int H, float routed_scale,
                          ErgoRoutedSlot *d_slots)
{
    if (seq <= 0 || E <= 0 || K <= 0 || K > 8) return cudaErrorInvalidValue;
    const size_t smem = static_cast<size_t>(2 * E) * sizeof(float) +
                        8 * sizeof(ErgoRoutedSlot);
    RouterKernel<<<seq, kThreads, smem, stream>>>(router_w, router_bias, x, E, K,
                                                  H, routed_scale, d_slots);
    return cudaGetLastError();
}

cudaError_t RunErgoExpertNorm(cudaStream_t stream, const __half *y,
                              const float *scale, const int32_t *eids,
                              const float *coeffs, float *parts, int K, int H,
                              float eps)
{
    if (K <= 0 || H <= 0) return cudaSuccess;
    ExpertNormKernel<__half><<<K, kThreads, kThreads * sizeof(float), stream>>>(
        y, scale, eids, coeffs, parts, H, eps);
    return cudaGetLastError();
}

cudaError_t RunErgoExpertNormF32(cudaStream_t stream, const float *y,
                                 const float *scale, const int32_t *eids,
                                 const float *coeffs, float *parts, int K, int H,
                                 float eps)
{
    if (K <= 0 || H <= 0) return cudaSuccess;
    ExpertNormKernel<float><<<K, kThreads, kThreads * sizeof(float), stream>>>(
        y, scale, eids, coeffs, parts, H, eps);
    return cudaGetLastError();
}

cudaError_t RunErgoRoutedSum(cudaStream_t stream, const float *parts,
                             float *out, int K, int n)
{
    if (K <= 0 || n <= 0) return cudaSuccess;
    RoutedSumKernel<<<Blocks(n), kThreads, 0, stream>>>(parts, out, K, n);
    return cudaGetLastError();
}

cudaError_t RunErgoMoeCombine(cudaStream_t stream, const float *routed,
                              const __half *shared, __half *out, int n)
{
    if (n <= 0) return cudaSuccess;
    MoeCombineKernel<<<Blocks(n), kThreads, 0, stream>>>(routed, shared, out, n);
    return cudaGetLastError();
}

} // namespace lsxcommon::ergo

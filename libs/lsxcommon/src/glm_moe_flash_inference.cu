// GLM-5.3-Flash CUDA kernels: KDA (conv1d + per-channel-decay gated delta),
// router top-8 (sigmoid noaux_tc), and the single-stream generation driver.
// Per-channel decay mirrors the FLA kimi-delta semantics: decay applies to
// the KEY dim (l) of the state column, unlike qwen GDN's scalar head decay.
#include "lsxcommon/glm_moe_flash_inference.h"
#include "lsx_kernels_misc.cuh"

#include "glm_moe_flash_device_math.h"
#include "lsx_kernels_quant.cuh"
#include "glm_moe_flash_constants.h"
#include "lsxcommon/exec_dispatch.h"
#include "lsxcommon/hybrid_policy.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/lsx_tc_gemm.h"
#include "lsxcommon/log.h"
#include "deepseek_moe_load.cuh"  // run_hc_pre/post/head, run_expand_hc (lsxcommon_cu)
#include "lsx_kernels_act.cuh"
#include "lsxcommon/qwen_moe_exp_inference.h"  // RunExpQsaAttention reuse

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace lsxcommon {
namespace glm_moe_flash {
namespace {
__device__ int flash_dbg_on = 0;

// Debug-only trace sink (gated by flash_dbg_on / LSX_TRACE_FLASH). Formats
// through snprintf into the shared spdlog bridge instead of stdio directly.
template <typename... Args>
void FlashDbg(const char *fmt, Args... args)
{
    char buf[512];
    std::snprintf(buf, sizeof(buf), fmt, args...);
    log::info(buf);
}

// Host-side mirror of flash_dbg_on, assigned right next to the symbol upload.
//
// The kernels branch on the device symbol, but host code must not evaluate it:
// on this toolchain a __device__ variable read from host code resolves to a
// HOST address (0x7ff6...), not a device one -- the same trap that made the
// GigaChat router fault on its first store.
//
// Deliberately not flash_router_debug (below), which is also derived from
// LSX_TRACE_FLASH but is a static initialised at load time. That would let the
// host decision and the device flag disagree whenever the env is set after
// process start. Writing both from one `dbg` value keeps them equal by
// construction.
bool flash_dbg_on_host = false;

// Device-side buffer probe (bit of first N elems + NaN count) — temporary
// debugging aid, env-gated via a device flag set by the driver.
__global__ void flash_dbg_probe_kernel(const void *buf, int kind,
                                       int n_first, int64_t total)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // kind: 0=half, 1=float
    int nan = 0, inf = 0;
    float v0 = 0.f, v1 = 0.f;
    if (kind == 0) {
        const __half *p = static_cast<const __half *>(buf);
        v0 = __half2float(p[0]);
        v1 = __half2float(p[1]);
        for (int64_t i = 0; i < total; ++i) {
            const float f = __half2float(p[i]);
            if (isnan(f)) ++nan;
            if (isinf(f)) ++inf;
        }
    } else {
        const float *p = static_cast<const float *>(buf);
        v0 = p[0];
        v1 = p[1];
        for (int64_t i = 0; i < total; ++i) {
            if (isnan(p[i])) ++nan;
            if (isinf(p[i])) ++inf;
        }
    }
    if (flash_dbg_on)
        printf("[probe] kind=%d v0=%.6f v1=%.6f nan=%lld/%lld inf=%lld\n",
               kind, v0, v1, static_cast<long long>(nan),
               static_cast<long long>(total), static_cast<long long>(inf));
}

FLASH_HD float sigmoid_dev(float x)
{
    return 1.0f / (1.0f + flash_expf_glibc(-x));
}

// BF16 (low 16 bits) -> f32: exact widening, no rounding.
FLASH_HD float bf16_bits_to_f32(uint32_t low16)
{
    const uint32_t bits = low16 << 16;
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

} // namespace

// ── Conv1d test twin ─────────────────────────────────────────────────────
__global__ void flash_conv1d_f32_kernel(const float *__restrict__ x,
                                        const float *__restrict__ w,
                                        float *__restrict__ y, int channels,
                                        int kernel)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float acc = 0.0f;
    for (int k = 0; k < kernel; ++k)
        acc += w[c * kernel + k] * x[k * channels + c];
    y[c] = acc;
}

cudaError_t RunFlashConv1dF32(cudaStream_t stream, const float *x,
                              const float *w, float *y, int channels,
                              int kernel)
{
    const int threads = 128;
    const int blocks = (channels + threads - 1) / threads;
    flash_conv1d_f32_kernel<<<blocks, threads, 0, stream>>>(x, w, y, channels,
                                                            kernel);
    return cudaGetLastError();
}

// ── Gated delta test twin (per-channel decay) ─────────────────────────────
// Block per (t, v_head, d-column plane); thread per value-dim d. Registers
// hold the column S[l, d] across the time loop (l in 0..dim).
__global__ void flash_gated_delta_f32_kernel(
    const float *__restrict__ q, const float *__restrict__ k,
    const float *__restrict__ v, const float *__restrict__ beta,
    const float *__restrict__ gdecay, float *__restrict__ state_out,
    float *__restrict__ out, int seq, int heads, int dim)
{
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;

    float col[256];
    for (int l = 0; l < dim; ++l) col[l] = 0.0f;

    for (int tt = 0; tt <= t; ++tt) {
        // Per-channel decay along the key dim l.
        for (int l = 0; l < dim; ++l)
            col[l] *= gdecay[(tt * heads + h) * dim + l];
        float kv = 0.0f;
        for (int l = 0; l < dim; ++l) kv += col[l] * k[(tt * heads + h) * dim + l];
        const float delta = beta[tt * heads + h] * (v[(tt * heads + h) * dim + d] - kv);
        for (int l = 0; l < dim; ++l)
            col[l] += k[(tt * heads + h) * dim + l] * delta;
        float acc = 0.0f;
        for (int l = 0; l < dim; ++l) acc += col[l] * q[(tt * heads + h) * dim + l];
        out[(tt * heads + h) * dim + d] = acc;
    }

    // Write the final row's state: [H, D(l), D(d)].
    if (t == seq - 1) {
        for (int l = 0; l < dim; ++l)
            state_out[(h * dim + l) * dim + d] = col[l];
    }
}

cudaError_t RunFlashGatedDeltaF32(cudaStream_t stream, const float *q,
                                  const float *k, const float *v,
                                  const float *beta, const float *gdecay,
                                  int seq, int heads, int dim,
                                  float *state_out, float *out)
{
    if (dim > 256) return cudaErrorInvalidValue;
    const dim3 grid(seq, heads);
    int threads = 1;
    while (threads < dim) threads <<= 1;
    flash_gated_delta_f32_kernel<<<grid, threads, 0, stream>>>(
        q, k, v, beta, gdecay, state_out, out, seq, heads, dim);
    return cudaGetLastError();
}

// ── Router top-8 ─────────────────────────────────────────────────────────
// One block per token. HF Glm5NextTextTopkRouter semantics: choice score =
// sigmoid(dot(gate_e, x)) + bias_e (FP32 over BF16-decoded values); top-8 by
// choice score (tie-break lower expert index); coeff from the RAW sigmoid;
// renorm + scale 2.5. RMW-free per-slot writes: each
// selection round writes its slot once.
__global__ void flash_router_top8_kernel(
    const uint8_t *__restrict__ gate_bf16, const float *__restrict__ bias,
    const uint8_t *__restrict__ x_bf16, moe::MoERoutedSlot *__restrict__ slots,
    int hidden, int experts)
{
    const int t = blockIdx.x;
    extern __shared__ float s_scores[];  // [experts]
    // Score pass: one thread per expert.
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        float dot = 0.0f;
        for (int h = 0; h < hidden; ++h) {
            const uint32_t gb =
                (static_cast<uint32_t>(gate_bf16[e * hidden * 2 + h * 2])
                 | (static_cast<uint32_t>(gate_bf16[e * hidden * 2 + h * 2 + 1])
                    << 8))
                << 16;
            const uint32_t xb =
                (static_cast<uint32_t>(x_bf16[t * hidden * 2 + h * 2])
                 | (static_cast<uint32_t>(x_bf16[t * hidden * 2 + h * 2 + 1])
                    << 8))
                << 16;
            float g, xv;
            memcpy(&g, &gb, 4);
            memcpy(&xv, &xb, 4);
            dot += g * xv;
        }
        s_scores[e] = sigmoid_dev(dot);
        s_scores[experts + e] = s_scores[e] + bias[e];
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    // Thread-0 selection over the staged choice scores; HF semantics:
    // selection on sigmoid+bias, coeff from the RAW sigmoid score.
    constexpr int kTopK = 8;
    for (int kk = 0; kk < kTopK; ++kk) {
        int best = -1;
        float best_s = -1e30f;
        for (int e = 0; e < experts; ++e) {
            bool taken = false;
            for (int j = 0; j < kk; ++j)
                if (slots[t * kTopK + j].eid == e) taken = true;
            if (taken) continue;
            if (s_scores[experts + e] > best_s) {
                best_s = s_scores[experts + e];
                best = e;
            }
        }
        slots[t * kTopK + kk].eid = best;
        slots[t * kTopK + kk].coeff = s_scores[best];
    }
    float sum = 0.0f;
    for (int kk = 0; kk < kTopK; ++kk) sum += slots[t * kTopK + kk].coeff;
    for (int kk = 0; kk < kTopK; ++kk)
        slots[t * kTopK + kk].coeff =
            slots[t * kTopK + kk].coeff / sum * 2.5f;
}

cudaError_t RunFlashRouterTop8(cudaStream_t stream, const uint8_t *d_gate,
                               const float *d_bias, const uint8_t *d_x,
                               int tok, int hidden, int experts,
                               moe::MoERoutedSlot *d_slots)
{
    const int threads = experts <= 1024 ? experts : 1024;
    const size_t scratch = static_cast<size_t>(experts) * 2 * sizeof(float);
    flash_router_top8_kernel<<<tok, threads, scratch, stream>>>(
        d_gate, d_bias, d_x, d_slots, hidden, experts);
    return cudaGetLastError();
}

// ── Production kernels (decode path, seq == 1) ───────────────────────────

namespace {

// FP16 GEMV: y[n] = W[n, k] @ x[k], W row-major FP16, FP32 accumulate,
// FP16 store. One warp per row.
__global__ void flash_gemv_f16_kernel(const __half *__restrict__ w,
                                      const __half *__restrict__ x,
                                      __half *__restrict__ y, int k_dim,
                                      int n_dim)
{
    const int n = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (n >= n_dim) return;
    const int lane = threadIdx.x & 31;
    const __half *row = w + static_cast<int64_t>(n) * k_dim;
    float part = 0.f;
    for (int k = lane; k < k_dim; k += 32)
        part += __half2float(row[k]) * __half2float(x[k]);
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_down_sync(0xffffffffu, part, off);
    if (lane == 0) y[n] = __float2half(part);
}

cudaError_t FlashGemmV16(cudaStream_t stream, const __half *w,
                         const __half *x, __half *y, int k_dim, int n_dim)
{
    static const bool dbg = std::getenv("LSX_FLASH_GEMV_DEBUG") != nullptr;
    if (dbg)
        FlashDbg("[gemv] w=%p x=%p y=%p k=%d n=%d\n", (const void *)w,
                     (const void *)x, (void *)y, k_dim, n_dim);
    const int warps = 8;
    const int blocks = (n_dim + warps - 1) / warps;
    flash_gemv_f16_kernel<<<blocks, warps * 32, 0, stream>>>(w, x, y, k_dim,
                                                             n_dim);
    return cudaGetLastError();
}

// Depthwise causal conv1d, seq=1: y[c] = sum_k w[c,k] * window[k, c] where
// window = [(K-1) history rows (oldest..newest), current row x].
// history: [(K-1), C] FP16 rows (oldest first), x: [C].
// Fused variant: when apply_silu is set, the post-conv SiLU is applied here
// instead of in a separate flash_silu_kernel launch. Bit-exact with the
// two-launch sequence: the conv result is rounded to FP16 first, then read
// back and activated (matching the store/load boundary of the old path).
__global__ void flash_conv_decode_kernel(const __half *__restrict__ hist,
                                         const __half *__restrict__ x,
                                         const __half *__restrict__ w,
                                         __half *__restrict__ y, int channels,
                                         int kernel, bool apply_silu)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float acc = 0.0f;
    for (int k = 0; k < kernel - 1; ++k)
        acc += __half2float(w[c * kernel + k])
             * __half2float(hist[k * channels + c]);
    acc += __half2float(w[c * kernel + (kernel - 1)])
         * __half2float(x[c]);
    const __half conv = __float2half(acc);
    if (apply_silu) {
        const float v = __half2float(conv);
        y[c] = __float2half(v / (1.0f + flash_expf_glibc(-v)));
    } else {
        y[c] = conv;
    }
}

// SiLU in place: x * sigmoid(x) with the glibc exp replica.
__global__ void flash_silu_kernel(__half *__restrict__ x, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __half2float(x[i]);
    x[i] = __float2half(v / (1.0f + flash_expf_glibc(-v)));
}

// L2-normalize one head row (dim elements) in place; the row gets an extra
// scale. Shared by the single-row kernel and the fused q/k launch.
__device__ __forceinline__ void l2norm_row_device(__half *row, int dim,
                                                  float extra_scale,
                                                  float *red)
{
    const int l = threadIdx.x;
    float v = 0.0f;
    if (l < dim) v = __half2float(row[l]);
    red[l] = v * v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (l < s) red[l] += red[l + s];
        __syncthreads();
    }
    if (l == 0) red[0] = sqrtf(red[0] + 1e-6f);
    __syncthreads();
    if (l < dim)
        row[l] = __float2half(__half2float(row[l]) / red[0] * extra_scale);
}

// L2-normalize one head row (dim elements) in place; q gets extra scale.
__global__ void flash_l2norm_kernel(__half *row, int dim, float extra_scale)
{
    extern __shared__ float red[];
    // One block per head: block h normalizes row[h*dim .. h*dim+dim).
    row += static_cast<int64_t>(blockIdx.x) * dim;
    l2norm_row_device(row, dim, extra_scale, red);
}

// Fused q/k l2norm: blocks [0, heads) normalize q rows with q_scale, blocks
// [heads, 2*heads) normalize k rows with scale 1. One launch instead of two;
// per-row math and reduction order are identical to flash_l2norm_kernel.
__global__ void flash_l2norm_qk_kernel(__half *q, __half *k, int dim,
                                       float q_scale, int heads)
{
    extern __shared__ float red[];
    const int blk = blockIdx.x;
    const int h = blk < heads ? blk : blk - heads;
    __half *row =
        (blk < heads ? q : k) + static_cast<int64_t>(h) * dim;
    l2norm_row_device(row, dim, blk < heads ? q_scale : 1.0f, red);
}

// Gating prep: one thread per (h, l) over S_out = 3*8192? KDA uses
// decay over key dim only: threads = heads*dim (8192).
//   beta[h]    = sigmoid(b_proj[h])                       (per head)
//   dt[h,l]    = f_b[h,l] + dt_bias[h,l]
//   gdecay[h,l]= exp(lower_bound * sigmoid(exp(A_log[h]) * dt[h,l]))
//                (linear_attn_config.gate_lower_bound = -5, the Kimi-Delta
//                style bounded forget gate; NOT a softplus decay)
__global__ void flash_kda_gating_kernel(const __half *__restrict__ b_proj_out,
                                        const __half *__restrict__ f_out,
                                        const float *__restrict__ A_log,
                                        const float *__restrict__ dt_bias,
                                        float *__restrict__ beta,
                                        float *__restrict__ gdecay, int heads,
                                        int dim)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * dim) return;
    const int h = idx / dim;
    const int l = idx % dim;
    if (l == 0) beta[h] = sigmoid_dev(__half2float(b_proj_out[h]));
    const float dt =
        __half2float(f_out[idx]) + dt_bias[idx];
    // HF Glm5NextTextForgetGate: safe lower bound path (linear_lower_bound
    // = -5.0): g_log = bound * sigmoid(exp(A_log) * g); decay = exp(g_log).
    constexpr float kGateLowerBound = -5.0f;
    gdecay[idx] = flash_expf_glibc(
        kGateLowerBound
        * sigmoid_dev(flash_expf_glibc(A_log[h]) * dt));
}

// Per-channel-decay delta step for ONE token (decode): block per head,
// thread per value-dim d; col[0..dim) in registers.
//   col[l] *= gdecay[h,l]
//   kv  = sum_l col[l]*k[l]
//   delta = beta[h]*(v[d] - kv)
//   col[l] += k[l]*delta
//   out[d] = sum_l col[l]*q[l]
// State seeded from / written back to d_state[h*dim*dim + l*dim + d].
__global__ void flash_kda_step_kernel(
    const __half *__restrict__ q, const __half *__restrict__ k,
    const __half *__restrict__ v, const float *__restrict__ beta,
    const float *__restrict__ gdecay, float *__restrict__ state,
    float *__restrict__ out, int heads, int dim)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const int64_t base = static_cast<int64_t>(h) * dim * dim;

    float col[128];
    for (int l = 0; l < dim; ++l)
        col[l] = state[base + static_cast<int64_t>(l) * dim + d]
               * gdecay[h * dim + l];
    float kv = 0.0f;
    for (int l = 0; l < dim; ++l)
        kv += col[l] * __half2float(k[h * dim + l]);
    const float delta =
        beta[h] * (__half2float(v[h * dim + d]) - kv);
    for (int l = 0; l < dim; ++l)
        col[l] += __half2float(k[h * dim + l]) * delta;
    for (int l = 0; l < dim; ++l)
        state[base + static_cast<int64_t>(l) * dim + d] = col[l];
    float acc = 0.0f;
    for (int l = 0; l < dim; ++l)
        acc += col[l] * __half2float(q[h * dim + l]);
    if (flash_dbg_on && h == 0 && d == 0 && blockIdx.x == 0)
        printf("[step-kernel] acc=%.6f col0=%.6f state0=%.6f gd0=%.6f q0=%.6f\n",
               acc, col[0], state[0], gdecay[0], __half2float(q[0]));
    out[h * dim + d] = acc;
}

// RMSNormGated per head: core[h,dim], gate[h,dim], norm weight [dim].
// out[h,l] = RMSNorm(core)[l] * sigmoid(gate[l])? — GLM KDA o_norm gate
// follows the qwen RMSNormGated: normed = core * rsqrt(mean(core^2)+eps);
// out = normed * sigmoid? — the qwen kernel uses the gate directly. We use
// out = normed[l] * gate[l] (gate post-sigmoid from the g projections).
__global__ void flash_rmsnorm_gated_kernel(const float *__restrict__ core,
                                           const __half *__restrict__ gate,
                                           const __half *__restrict__ norm_w,
                                           __half *__restrict__ out, int heads,
                                           int dim, float eps,
                                           bool fuse_gate_act,
                                           bool gate_silu)
{
    extern __shared__ float red2[];
    const int h = blockIdx.x;
    const int l = threadIdx.x;
    float v = 0.0f;
    if (l < dim) v = core[h * dim + l];
    red2[l] = v * v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (l < s) red2[l] += red2[l + s];
        __syncthreads();
    }
    if (l == 0) red2[0] = rsqrtf(red2[0] / static_cast<float>(dim) + eps);
    __syncthreads();
    if (l < dim) {
        float gv = __half2float(gate[h * dim + l]);
        if (fuse_gate_act) {
            const __half a =
                gate_silu ? __float2half(gv / (1.0f + flash_expf_glibc(-gv)))
                          : __float2half(sigmoid_dev(gv));
            gv = __half2float(a);
        }
        out[h * dim + l] = __float2half(
            v * red2[0] * gv * __half2float(norm_w[l]));
    }
    if (flash_dbg_on && h == 0 && l == 0)
        printf("[gated] v0=%.8f inv=%.4f gate0=%.6f w0=%.6f out0=%.8f\n",
               v, red2[0], __half2float(gate[0]), __half2float(norm_w[0]),
               __half2float(out[0]));
}

// conv history shift: hist[0..K-2] rows; slide up, write current row at
// the newest slot. One thread per channel.
__global__ void flash_conv_shift_kernel(__half *__restrict__ hist,
                                        const __half *__restrict__ cur,
                                        int channels, int kernel)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    for (int k = 0; k < kernel - 2; ++k)
        hist[k * channels + c] = hist[(k + 1) * channels + c];
    hist[(kernel - 2) * channels + c] = cur[c];
}

// fp16 vec add: y += x.
__global__ void flash_add_kernel(const __half *__restrict__ x,
                                 __half *__restrict__ y, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(__half2float(y[i]) + __half2float(x[i]));
}

// repeat hidden -> hc streams (FP16 x4)

// Gating activation over [heads*dim] in place: sigmoid (default) or silu.
__global__ void flash_gate_act_kernel(__half *__restrict__ g, int n,
                                      bool silu)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = __half2float(g[i]);
        g[i] = silu
                   ? __float2half(v / (1.0f + flash_expf_glibc(-v)))
                   : __float2half(sigmoid_dev(v));
    }
}

// Conv history shift variant taking separate q/k/v raw rows. History
// layout: three contiguous planes of (kernel-1)*KD halves (q|k|v), each
// plane row-major [(kernel-1), KD] rows oldest..newest — matching the
// [k*channels + c] addressing of flash_conv_decode_kernel (channels = KD
// per plane), so decode must be launched with the plane base pointer.
__global__ void flash_conv_shift_kernel2(__half *__restrict__ hist,
                                         const __half *__restrict__ q,
                                         const __half *__restrict__ k,
                                         const __half *__restrict__ v,
                                         int channels, int kernel)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int KD = channels / 3;
    const int plane = c / KD;
    const int cc = c % KD;
    __half *base = hist + plane * (kernel - 1) * KD;
    const __half *cur = plane == 0 ? q : (plane == 1 ? k : v);
    for (int kk = 0; kk < kernel - 2; ++kk)
        base[kk * KD + cc] = base[(kk + 1) * KD + cc];
    base[(kernel - 2) * KD + cc] = cur[cc];
}

// acc[i] += coeff * y[i].
__global__ void flash_coeff_add_kernel(const __half *__restrict__ y,
                                       float coeff, float *__restrict__ acc,
                                       int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] += coeff * __half2float(y[i]);
}

} // namespace

// ── Test twins for the fused decode kernels (bit-parity harness) ─────────

cudaError_t RunFlashConvDecodeTest(cudaStream_t stream, const __half *hist,
                                   const __half *x, const __half *w, __half *y,
                                   int channels, int kernel, bool apply_silu)
{
    const int threads = 256;
    flash_conv_decode_kernel<<<(channels + threads - 1) / threads, threads, 0,
                               stream>>>(hist, x, w, y, channels, kernel,
                                         apply_silu);
    return cudaGetLastError();
}

cudaError_t RunFlashSiluTest(cudaStream_t stream, __half *x, int n)
{
    flash_silu_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, n);
    return cudaGetLastError();
}

cudaError_t RunFlashGateActTest(cudaStream_t stream, __half *g, int n,
                                bool silu)
{
    flash_gate_act_kernel<<<(n + 255) / 256, 256, 0, stream>>>(g, n, silu);
    return cudaGetLastError();
}

cudaError_t RunFlashRmsnormGatedTest(cudaStream_t stream, const float *core,
                                     const __half *gate, const __half *norm_w,
                                     __half *out, int heads, int dim, float eps,
                                     bool fuse_gate_act, bool gate_silu)
{
    const int threads = dim;
    flash_rmsnorm_gated_kernel<<<heads, threads, threads * sizeof(float),
                                 stream>>>(core, gate, norm_w, out, heads, dim,
                                           eps, fuse_gate_act, gate_silu);
    return cudaGetLastError();
}

cudaError_t RunFlashL2normTest(cudaStream_t stream, __half *row, int dim,
                               float extra_scale, int heads)
{
    const int threads = dim;
    flash_l2norm_kernel<<<heads, threads, threads * sizeof(float), stream>>>(
        row, dim, extra_scale);
    return cudaGetLastError();
}

cudaError_t RunFlashL2normQKTest(cudaStream_t stream, __half *q, __half *k,
                                 int dim, float q_scale, int heads)
{
    const int threads = dim;
    flash_l2norm_qk_kernel<<<2 * heads, threads, threads * sizeof(float),
                             stream>>>(q, k, dim, q_scale, heads);
    return cudaGetLastError();
}

cudaError_t FlashKdaStateAlloc(FlashKdaState &st, int64_t max_ctx)
{
    (void) max_ctx;
    constexpr int kHeads = 64, kDim = 128, kConv = 4, kChannels = 3 * 8192;
    cudaError_t e = cudaMalloc(&st.d_state,
                               static_cast<size_t>(kHeads * kDim * kDim) * 4);
    if (e != cudaSuccess) return e;
    e = cudaMalloc(&st.d_conv_hist,
                   static_cast<size_t>(kConv - 1) * kChannels * 2);
    if (e != cudaSuccess) {
        cudaFree(st.d_state);
        return e;
    }
    st.capacity_ctx = max_ctx;
    return cudaSuccess;
}

void FlashKdaStateFree(FlashKdaState &st)
{
    cudaFree(st.d_state);
    cudaFree(st.d_conv_hist);
    st = {};
}

cudaError_t RunFlashKdaDecode(cudaStream_t stream, FlashKdaState &st,
                              const FlashLayerWeights &lw, int hidden,
                              int heads, int dim, int conv_kernel,
                              const __half *d_x, __half *d_out,
                              void *d_scratch)
{
    const int KD = heads * dim;  // 8192
    __half *d_q = static_cast<__half *>(d_scratch);
    __half *d_k = d_q + KD;
    __half *d_v = d_k + KD;
    __half *d_qc = d_v + KD;            // [KD] post-conv q
    __half *d_kc = d_qc + KD;           // post-conv k
    __half *d_vc = d_kc + KD;           // post-conv v
    __half *d_b = d_vc + KD;            // [heads]
    __half *d_f = d_b + heads;          // [heads*dim]
    __half *d_g = d_f + heads * dim;    // [heads*dim]
    float *d_beta = reinterpret_cast<float *>(d_g + heads * dim);
    float *d_gdecay = d_beta + heads;
    float *d_attn_f = d_gdecay + heads * dim;  // [KD] FP32 delta out
    __half *d_gated =
        reinterpret_cast<__half *>(d_attn_f + KD);  // [KD]

    cudaError_t e;
    // 1. q/k/v GEMVs (raw projections).
    if ((e = lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_x, lw.kda_q.d_packed,
                                    lw.kda_q.d_scales, lw.kda_q.global_scale,
                                    d_q, 1, hidden, KD, false))
        != cudaSuccess) return e;
    if ((e = lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_x, lw.kda_k.d_packed,
                                    lw.kda_k.d_scales, lw.kda_k.global_scale,
                                    d_k, 1, hidden, KD, false))
        != cudaSuccess) return e;
    if ((e = lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_x, lw.kda_v.d_packed,
                                    lw.kda_v.d_scales, lw.kda_v.global_scale,
                                    d_v, 1, hidden, KD, false))
        != cudaSuccess) return e;

    // 2. Depthwise causal conv over [hist(K-1) prev rows oldest..newest,
    //    current raw row] — the window EXCLUDES cur from hist; the shift
    //    appending cur happens AFTER the conv (below). Post-conv SiLU is
    //    fused into this launch (FLA short-conv applies silu AFTER the
    //    depthwise conv, BEFORE the qk l2norm). Toggle: default ON.
    static const bool conv_silu = [] {
        const char *e = std::getenv("LSX_FLASH_CONV_SILU");
        return !e || std::string_view(e) != "0";
    }();
    {
        const int threads = 256;
        const int plane = (conv_kernel - 1) * KD;  // (K-1) rows x KD halves
        flash_conv_decode_kernel<<<(KD + threads - 1) / threads, threads, 0,
                                   stream>>>(
            st.d_conv_hist, d_q, lw.d_kda_q_conv, d_qc, KD, conv_kernel,
            conv_silu);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        flash_conv_decode_kernel<<<(KD + threads - 1) / threads, threads, 0,
                                   stream>>>(
            st.d_conv_hist + plane, d_k, lw.d_kda_k_conv, d_kc, KD,
            conv_kernel, conv_silu);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        flash_conv_decode_kernel<<<(KD + threads - 1) / threads, threads, 0,
                                   stream>>>(
            st.d_conv_hist + 2 * plane, d_v, lw.d_kda_v_conv, d_vc, KD,
            conv_kernel, conv_silu);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }

    // 3. Shift the conv history: slide up, append the current raw rows.
    //    hist layout: [(K-1) rows, 3*KD channels] rows oldest..newest,
    //    each row = [q_raw, k_raw, v_raw].
    {
        const int threads = 256;
        const int C = 3 * KD;
        flash_conv_shift_kernel2<<<(C + threads - 1) / threads, threads, 0,
                                   stream>>>(
            st.d_conv_hist, d_q, d_k, d_v, C, conv_kernel);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }

    // 4. L2-normalize q, k per head (q scaled 1/sqrt(dim)) — one fused launch.
    {
        const int threads = 128;  // == dim
        static const float q_scale = [] {
            const char *e = std::getenv("LSX_FLASH_QSCALE");
            return e ? std::strtof(e, nullptr) : (1.0f / sqrtf(128.0f));
        }();
        flash_l2norm_qk_kernel<<<2 * heads, threads, threads * sizeof(float),
                                 stream>>>(d_qc, d_kc, dim, q_scale, heads);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }

    // 5. Gating: beta per head; per-channel decay from dt = f(x) + bias.
    if ((e = FlashGemmV16(stream, lw.d_b_proj, d_x, d_b, hidden, heads))
        != cudaSuccess) return e;
    {
        // dt = f_b(f_a(x)): two chained GEMVs through the low-rank 128.
        __half *d_fmid = d_gated;  // reuse gated scratch [128] mid buffer
        if ((e = FlashGemmV16(stream, lw.d_f_a, d_x, d_fmid, hidden, 128))
            != cudaSuccess) return e;
        if ((e = FlashGemmV16(stream, lw.d_f_b, d_fmid, d_f, 128, KD))
            != cudaSuccess) return e;
        // gate g = g_b(g_a(x)) [KD]
        if ((e = FlashGemmV16(stream, lw.d_g_a, d_x, d_fmid, hidden, 128))
            != cudaSuccess) return e;
        if ((e = FlashGemmV16(stream, lw.d_g_b, d_fmid, d_g, 128, KD))
            != cudaSuccess) return e;
    }
    {
        const int threads = 256;
        flash_kda_gating_kernel<<<(heads * dim + threads - 1) / threads,
                                  threads, 0, stream>>>(
            d_b, d_f, lw.d_A_log, lw.d_dt_bias, d_beta, d_gdecay, heads, dim);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }

    // 6. Delta step (state seeded/written back in d_state).
    {
        flash_kda_step_kernel<<<heads, dim, 0, stream>>>(
            d_qc, d_kc, d_vc, d_beta, d_gdecay, st.d_state, d_attn_f, heads,
            dim);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }

    // 7. RMSNormGated(core=attn, gate=act(g), o_norm). The gate activation
    //    (sigmoid by default, silu via LSX_FLASH_GATE=silu) is applied on
    //    the fly inside the norm kernel — bit-exact with the former
    //    separate in-place activation launch.
    static const bool gate_silu = [] {
        const char *e = std::getenv("LSX_FLASH_GATE");
        return e && std::string_view(e) == "silu";
    }();
    {
        const int threads = 128;
        flash_rmsnorm_gated_kernel<<<heads, threads, threads * sizeof(float),
                                     stream>>>(
            d_attn_f, d_g, lw.d_o_norm, d_gated, heads, dim,
                       1e-5f,  // RMSNormGated eps = config.rms_norm_eps
                       true, gate_silu);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }

    // 8. o_proj: [H, KD] @ gated -> d_out.
    if ((e = lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_gated, lw.kda_o.d_packed,
                                    lw.kda_o.d_scales, lw.kda_o.global_scale,
                                    d_out, 1, KD, hidden, false))
        != cudaSuccess) return e;
    return cudaSuccess;
}

// ── MoE clamped-swiglu routed chain ──────────────────────────────────────

// ── DSA (deepseek_sparse_attention) decode path ──────────────────────────
namespace {

// Weighted RMSNorm over one n-length row (any n via stride): out =
// x * rsqrt(mean(x^2)+eps) * w. One block; shared reduction over blockDim,
// grid-stride accumulation for n > blockDim.
// x and out may alias (in-place RMSNorm).
__global__ void flash_rmsnorm_weighted_kernel(const __half *x,
                                              const __half *__restrict__ w,
                                              __half *out, int n, float eps)
{
    extern __shared__ float red[];
    const int l = threadIdx.x;
    float ssq = 0.0f;
    for (int i = l; i < n; i += blockDim.x)
        ssq += __half2float(x[i]) * __half2float(x[i]);
    red[l] = ssq;
    __syncthreads();
    for (int s2 = blockDim.x / 2; s2 > 0; s2 >>= 1) {
        if (l < s2) red[l] += red[l + s2];
        __syncthreads();
    }
    if (l == 0)
        red[0] = rsqrtf(red[0] / static_cast<float>(n) + eps);
    __syncthreads();
    const float inv = red[0];
    for (int i = l; i < n; i += blockDim.x)
        out[i] = __float2half(__half2float(x[i]) * inv * __half2float(w[i]));
    if (flash_dbg_on && threadIdx.x == 0 && n == 4096)
        printf("[norm] inv=%.6f out0=%.6f x0=%.6f\n", inv,
               __half2float(out[0]), __half2float(x[0]));
}

// BF16-row GEMV: y[n] = W[n,k] @ x[k], W row-major BF16 bits, FP32 accum.
__global__ void flash_gemv_bf16_kernel(const uint16_t *__restrict__ w,
                                       const __half *__restrict__ x,
                                       __half *__restrict__ y, int k_dim,
                                       int n_dim)
{
    const int n = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (n >= n_dim) return;
    const int lane = threadIdx.x & 31;
    const uint16_t *row = w + static_cast<int64_t>(n) * k_dim;
    float part = 0.f;
    for (int k = lane; k < k_dim; k += 32) {
        // BF16 bits -> F32 decode: exact widening.
        const uint32_t bits = static_cast<uint32_t>(row[k]) << 16;
        float wf;
        memcpy(&wf, &bits, 4);
        part += wf * __half2float(x[k]);
    }
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_down_sync(0xffffffffu, part, off);
    if (lane == 0) y[n] = __float2half(part);
}

cudaError_t FlashGemmVBf16(cudaStream_t stream, const uint16_t *w,
                           const __half *x, __half *y, int k_dim, int n_dim)
{
    const int warps = 8;
    const int blocks = (n_dim + warps - 1) / warps;
    flash_gemv_bf16_kernel<<<blocks, warps * 32, 0, stream>>>(w, x, y, k_dim,
                                                              n_dim);
    return cudaGetLastError();
}

// MLA attention over the per-layer KV cache (no rope on the main path;
// qk/v head_dim 256). One block per head. Mirrors the GlmMlaAttnKernel
// numerics (FP32 softmax, single FP16 rounding at the end) with the
// glibc exp replica.

// KV append for one token: k_cache[t*heads + h)*D] = k[h*D + d] from the
// kv_b projection rows: kv_b output [heads*(2D)] = [k part | v part].
__global__ void flash_mla_store_kv_kernel(
    const __half *__restrict__ kvb, __half *__restrict__ k_cache,
    __half *__restrict__ v_cache, int64_t slot, int heads, int dim,
    int64_t cap)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int D2 = 2 * dim;
    if (idx >= heads * dim) return;
    const int h = idx / dim;
    const int d = idx % dim;
    k_cache[(slot * heads + h) * dim + d] = kvb[h * D2 + d];
    v_cache[(slot * heads + h) * dim + d] = kvb[h * D2 + dim + d];
}

__global__ void flash_mla_attn_kernel(const __half *__restrict__ q,
                                      const __half *__restrict__ k_cache,
                                      const __half *__restrict__ v_cache,
                                      __half *__restrict__ out, int cap,
                                      int total, int heads, float scale)
{
    const int h = blockIdx.x;
    const int D = 256;
    extern __shared__ float smem[];  // [D] q + [cap] scores + red[blockDim]
    float *s_q = smem;               // [D]
    float *s_score = smem + D;       // [cap]
    float *s_red = smem + D + cap;   // [blockDim]
    if (threadIdx.x < D)
        s_q[threadIdx.x] = __half2float(q[h * D + threadIdx.x]);
    __syncthreads();

    // Score pass. The reference schedule reduced one position at a time with a
    // block-wide shared-memory tree over the 256 key dims (9 __syncthreads and
    // a serialised K load per position — latency-bound: measured 462 us/call
    // at 512 positions, growing linearly to ~28 ms/token at 2048). The SAME
    // tree is reproduced per warp here: each lane owns 8 dims (d = lane + 32*j),
    // so the first three rounds (offsets 128, 64, 32) pair dims that share a
    // lane's residue mod 32 and happen in registers, and the remaining rounds
    // (16, 8, 4, 2, 1) are a shuffle-down tree over the lanes. Every add is
    // __fadd_rn in the reference order, so the scores stay BIT-IDENTICAL while
    // 8 warps score 8 positions concurrently and the K loads pipeline.
    if (D == 256 && (blockDim.x & 31) == 0) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int nwarps = blockDim.x >> 5;
        const float q0 = s_q[lane],       q1 = s_q[lane + 32],
                    q2 = s_q[lane + 64],  q3 = s_q[lane + 96],
                    q4 = s_q[lane + 128], q5 = s_q[lane + 160],
                    q6 = s_q[lane + 192], q7 = s_q[lane + 224];
        for (int t = warp; t < total; t += nwarps) {
            const __half *kr =
                k_cache + (static_cast<int64_t>(t) * heads + h) * D;
            const float k0 = __half2float(kr[lane]);
            const float k1 = __half2float(kr[lane + 32]);
            const float k2 = __half2float(kr[lane + 64]);
            const float k3 = __half2float(kr[lane + 96]);
            const float k4 = __half2float(kr[lane + 128]);
            const float k5 = __half2float(kr[lane + 160]);
            const float k6 = __half2float(kr[lane + 192]);
            const float k7 = __half2float(kr[lane + 224]);
            // Leaf product exactly as part = 0.0f; part += q * k: an rn
            // multiply followed by an add of +0 (keeps the sign of zero).
            const float l0 = __fadd_rn(0.0f, __fmul_rn(q0, k0));
            const float l1 = __fadd_rn(0.0f, __fmul_rn(q1, k1));
            const float l2 = __fadd_rn(0.0f, __fmul_rn(q2, k2));
            const float l3 = __fadd_rn(0.0f, __fmul_rn(q3, k3));
            const float l4 = __fadd_rn(0.0f, __fmul_rn(q4, k4));
            const float l5 = __fadd_rn(0.0f, __fmul_rn(q5, k5));
            const float l6 = __fadd_rn(0.0f, __fmul_rn(q6, k6));
            const float l7 = __fadd_rn(0.0f, __fmul_rn(q7, k7));
            // Round offset 128: a_j = l_j + l_{j+4}.
            const float a0 = __fadd_rn(l0, l4), a1 = __fadd_rn(l1, l5),
                        a2 = __fadd_rn(l2, l6), a3 = __fadd_rn(l3, l7);
            // Round offset 64: b_j = a_j + a_{j+2}.
            const float b0 = __fadd_rn(a0, a2), b1 = __fadd_rn(a1, a3);
            // Round offset 32, then the 16..1 lane tree.
            float c = __fadd_rn(b0, b1);
            c = __fadd_rn(c, __shfl_down_sync(0xffffffffu, c, 16));
            c = __fadd_rn(c, __shfl_down_sync(0xffffffffu, c, 8));
            c = __fadd_rn(c, __shfl_down_sync(0xffffffffu, c, 4));
            c = __fadd_rn(c, __shfl_down_sync(0xffffffffu, c, 2));
            c = __fadd_rn(c, __shfl_down_sync(0xffffffffu, c, 1));
            if (lane == 0) s_score[t] = __fmul_rn(c, scale);
        }
    } else {
        // Fallback for a non-256 head dim or a non-warp-multiple block: the
        // reference per-position block reduction.
        for (int t = 0; t < total; ++t) {
            const __half *kr =
                k_cache + (static_cast<int64_t>(t) * heads + h) * D;
            float part = 0.0f;
            for (int d = threadIdx.x; d < D; d += blockDim.x)
                part += s_q[d] * __half2float(kr[d]);
            s_red[threadIdx.x] = part;
            __syncthreads();
            for (int off = blockDim.x / 2; off > 0; off >>= 1) {
                if (threadIdx.x < off)
                    s_red[threadIdx.x] += s_red[threadIdx.x + off];
                __syncthreads();
            }
            if (threadIdx.x == 0) s_score[t] = s_red[0] * scale;
            __syncthreads();
        }
    }
    __syncthreads();
    // Softmax finalize. Same arithmetic as the reference (sequential mx and
    // ascending psum in thread 0 — f32 sums are not associative), but the exp
    // calls and the p/psum normalisation run on all 256 threads: flash_expf_glibc
    // is double-precision and single-threaded it cost 140 us at 512 positions
    // (4x the whole kernel), while each element is independent and bit-exactly
    // the same whichever lane evaluates it.
    if (threadIdx.x == 0) {
        float mx = -1e30f;
        for (int t = 0; t < total; ++t) mx = fmaxf(mx, s_score[t]);
        s_red[0] = mx;
    }
    __syncthreads();
    const float mx = s_red[0];
    for (int t = threadIdx.x; t < total; t += blockDim.x)
        s_score[t] = flash_expf_glibc(s_score[t] - mx);
    __syncthreads();
    if (threadIdx.x == 0) {
        float psum = 0.0f;
        for (int t = 0; t < total; ++t) psum += s_score[t];
        s_red[0] = psum;
        if (flash_dbg_on)
            printf("[mla2] h=%d mx=%.4f psum=%.4f score0=%.4f q0=%.4f k0=%.4f\n",
                   h, mx, psum, s_score[0], s_q[0],
                   __half2float(k_cache[(0 * heads + h) * D]));
    }
    __syncthreads();
    const float psum = s_red[0];
    // p / psum once per position (was recomputed for every output dim).
    for (int t = threadIdx.x; t < total; t += blockDim.x)
        s_score[t] = __fdiv_rn(s_score[t], psum);
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < total; ++t) {
            const __half *vr =
                v_cache + (static_cast<int64_t>(t) * heads + h) * D;
            acc = __fadd_rn(acc, __fmul_rn(s_score[t], __half2float(vr[d])));
        }
        out[h * D + d] = __float2half(acc);
    }
}

// ── DSA indexer kernels (sparse attention) ───────────────────────────────
// Semantics ported from transformers `Glm5NextTextIndexer`
// (models/glm5_next): LayerNorm(128, eps 1e-6) on the token key, a per-channel
// pool gate, softmax pooling over `index_kpool` positions with the learned
// `ape` offset, relu(dot)*dim^-0.5 per indexer head, weights_proj * heads^-0.5,
// top-k over pools, expanded back to token indices plus the visible tail.

__device__ __forceinline__ float bf16_bits_to_float(uint16_t bits)
{
    const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16 *>(&bits);
    return __bfloat162float(v);
}

// LayerNorm(dim, eps) with bias over one row; `raw` is the projection output.
__global__ void flash_indexer_ln_kernel(const __half *__restrict__ raw,
                                        const uint16_t *__restrict__ w,
                                        const uint16_t *__restrict__ b,
                                        __half *__restrict__ out, int dim,
                                        float eps)
{
    extern __shared__ float red[];
    const int t = threadIdx.x;
    float v = 0.0f;
    if (t < dim) v = __half2float(raw[t]);
    red[t] = v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (t < off) red[t] += red[t + off];
        __syncthreads();
    }
    const float mean = red[0] / static_cast<float>(dim);
    __syncthreads();
    red[t] = (t < dim) ? (v - mean) * (v - mean) : 0.0f;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (t < off) red[t] += red[t + off];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / static_cast<float>(dim) + eps);
    if (t < dim)
        out[t] = __float2half_rn((v - mean) * inv *
                                     bf16_bits_to_float(w[t]) +
                                 bf16_bits_to_float(b[t]));
}

// One pooled key: per channel c, p_i = softmax over the pool of
// (gate_i[c] + ape[i][c]), pool[c] = sum_i p_i * k_i[c].
__global__ void flash_indexer_pool_kernel(const __half *__restrict__ k,
                                          const __half *__restrict__ g,
                                          const uint16_t *__restrict__ ape,
                                          float *__restrict__ pool, int dim,
                                          int kpool, int64_t first)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    float lg[8];
    float mx = -INFINITY;
    for (int i = 0; i < kpool; ++i) {
        const int64_t o = (first + i) * dim + c;
        lg[i] = __half2float(g[o]) + bf16_bits_to_float(ape[i * dim + c]);
        mx = fmaxf(mx, lg[i]);
    }
    float sum = 0.0f, acc = 0.0f;
    for (int i = 0; i < kpool; ++i) {
        const float p = flash_expf_glibc(lg[i] - mx);
        sum += p;
        acc += p * __half2float(k[(first + i) * dim + c]);
    }
    pool[c] = acc / sum;
}

// f16 -> f32 widen (indexer q / weights staging).
__global__ void flash_f16_to_f32_kernel(const __half *__restrict__ in, int n,
                                        float scale, float *__restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]) * scale;
}

// Scores for every completed pool: one warp per pool, heads sequentially.
__global__ void flash_indexer_scores_kernel(const float *__restrict__ q,
                                            const float *__restrict__ w,
                                            const float *__restrict__ pools,
                                            float *__restrict__ scores,
                                            int heads, int dim, int n_pools,
                                            float scale)
{
    const int gwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (gwarp >= n_pools) return;
    const float *pk = pools + static_cast<int64_t>(gwarp) * dim;
    float acc = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const float *qh = q + static_cast<int64_t>(h) * dim;
        float part = 0.0f;
        for (int d = lane; d < dim; d += 32) part += qh[d] * pk[d];
        for (int off = 16; off > 0; off >>= 1)
            part += __shfl_down_sync(0xffffffffu, part, off);
        part = __shfl_sync(0xffffffffu, part, 0);
        acc += w[h] * fmaxf(part * scale, 0.0f);  // relu BEFORE the weighting
    }
    if (lane == 0) scores[gwarp] = acc;
}

// Top-`select_k` pools, expanded 1:kpool in score order, then the visible
// tail tokens, padded with -1 to kIndexerTopk + kIndexerKpool - 1.
//
// Selection is an exact radix select over the monotonic uint32 image of the
// FP32 scores (8 bits per pass, four passes), followed by a bitonic sort of
// just the selected prefix. A full sort of the pools is not an option: the
// model's window is 1M positions, so its shared footprint would have to scale
// with the context. This one is constant (kSelCap entries). Ties at the
// boundary bucket are taken in scan order; torch.topk is unspecified there too.
constexpr int kSelCap = 1024;   // select_k <= kIndexerTopk / kIndexerKpool (512)
constexpr int kSelHist = 256;
constexpr size_t kSelSmem = (kSelHist + 4) * sizeof(uint32_t) +
                            kSelCap * (sizeof(float) + sizeof(int));

__device__ __forceinline__ uint32_t flash_sel_key(float s)
{
    const uint32_t u = flash_as_uint(s);
    // Flip the sign bit for positives and invert negatives: uint order ==
    // descending float order.
    return u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

__global__ void flash_indexer_select_kernel(
    const float *__restrict__ scores, int n_pools, int select_k, int kpool,
    int64_t visible_count, int topk, int32_t *__restrict__ sel,
    int32_t *__restrict__ count)
{
    extern __shared__ unsigned char raw_sel[];
    uint32_t *hist = reinterpret_cast<uint32_t *>(raw_sel);       // [256]
    uint32_t *bd = hist + kSelHist;                               // [4]
    float *s_score = reinterpret_cast<float *>(bd + 4);           // [kSelCap]
    int *s_idx = reinterpret_cast<int *>(s_score + kSelCap);      // [kSelCap]
    const int tid = threadIdx.x;
    const int nsel = select_k < n_pools ? select_k : n_pools;
    if (tid < kSelHist) hist[tid] = 0;
    if (tid == 0) bd[1] = 0;
    __syncthreads();

    int ncols = 0;
    if (nsel < n_pools) {
        // Radix select: find the uint32 key of the nsel-th largest pool.
        uint32_t prefix = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            // The already-fixed high bits must match (shift + 8 >= 32 is the
            // first pass, where every pool participates).
            const int next_shift = shift + 8;
            const uint32_t hi_mask =
                (next_shift >= 32) ? 0u : ~((1u << next_shift) - 1u);
            if (tid < kSelHist) hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < n_pools; i += blockDim.x) {
                const uint32_t key = flash_sel_key(scores[i]);
                if ((key & hi_mask) == (prefix & hi_mask))
                    atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                bd[0] = 0;
                bd[2] = 0;
                uint32_t cum = 0;
                for (int b = 255; b >= 0; --b) {
                    if (cum + hist[b] >= static_cast<uint32_t>(nsel)) {
                        bd[0] = static_cast<uint32_t>(b);
                        bd[2] = cum;
                        break;
                    }
                    cum += hist[b];
                }
            }
            __syncthreads();
            prefix |= bd[0] << shift;
            __syncthreads();
        }
        // Everything above the threshold is in; the ties that fill the rest
        // are capped at kSelCap (>= select_k), so the prefix is complete.
        for (int i = tid; i < n_pools; i += blockDim.x) {
            const uint32_t key = flash_sel_key(scores[i]);
            if (key > prefix) {
                const int slot = static_cast<int>(atomicAdd(&bd[1], 1u));
                if (slot < kSelCap) {
                    s_score[slot] = scores[i];
                    s_idx[slot] = i;
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < n_pools; i += blockDim.x) {
            const uint32_t key = flash_sel_key(scores[i]);
            if (key == prefix) {
                const int slot = static_cast<int>(atomicAdd(&bd[1], 1u));
                if (slot < kSelCap) {
                    s_score[slot] = scores[i];
                    s_idx[slot] = i;
                }
            }
        }
        __syncthreads();
        ncols = static_cast<int>(bd[1]);
        // #(key > prefix) is exactly the nsel-th rank's index, so the ties
        // that were collected fill the rest; cap only the surplus ties.
        if (ncols > kSelCap) ncols = kSelCap;
    } else {
        // The whole context is selected (n_pools <= select_k <= 512).
        for (int i = tid; i < n_pools; i += blockDim.x) {
            s_score[i] = scores[i];
            s_idx[i] = i;
        }
        ncols = n_pools;
    }

    int np2s = 1;
    while (np2s < ncols) np2s <<= 1;
    if (np2s > kSelCap) np2s = kSelCap;
    for (int i = ncols + tid; i < np2s; i += blockDim.x) {
        s_score[i] = -INFINITY;
        s_idx[i] = -1;
    }
    __syncthreads();
    for (int k = 2; k <= np2s; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < np2s; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj <= i) continue;
                // Descending output: flip `up`.
                const bool up = ((i & k) == 0);
                const bool swap = up ? (s_score[i] < s_score[ixj])
                                     : (s_score[i] > s_score[ixj]);
                if (swap) {
                    const float st = s_score[i];
                    s_score[i] = s_score[ixj];
                    s_score[ixj] = st;
                    const int si = s_idx[i];
                    s_idx[i] = s_idx[ixj];
                    s_idx[ixj] = si;
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        const int width = topk + kpool - 1;
        int n = 0;
        for (int r = 0; r < nsel; ++r) {
            const int p = s_idx[r];
            if (p < 0) continue;
            for (int i = 0; i < kpool; ++i) sel[n++] = p * kpool + i;
        }
        const int64_t tail = visible_count % kpool;
        const int64_t tail_start = visible_count - tail;
        for (int64_t i = 0; i < tail; ++i) sel[n++] = static_cast<int>(tail_start + i);
        for (int i = n; i < width; ++i) sel[i] = -1;
        *count = n;
    }
}

// Sparse MLA: identical arithmetic to flash_mla_attn_kernel, iterating the
// selected positions instead of 0..total.
__global__ void flash_mla_attn_sel_kernel(const __half *__restrict__ q,
                                          const __half *__restrict__ k_cache,
                                          const __half *__restrict__ v_cache,
                                          const int32_t *__restrict__ sel,
                                          int n_sel, __half *__restrict__ out,
                                          int heads, int dim, float scale)
{
    const int h = blockIdx.x;
    extern __shared__ float smem_s[];
    float *s_q = smem_s;               // [dim]
    float *s_score = smem_s + dim;     // [n_sel]
    float *s_red = s_score + n_sel;    // [blockDim]
    if (threadIdx.x < dim)
        s_q[threadIdx.x] = __half2float(q[h * dim + threadIdx.x]);
    __syncthreads();
    for (int i = 0; i < n_sel; ++i) {
        const int t = sel[i];
        float part = 0.0f;
        if (t >= 0) {
            const __half *kr =
                k_cache + (static_cast<int64_t>(t) * heads + h) * dim;
            for (int d = threadIdx.x; d < dim; d += blockDim.x)
                part += s_q[d] * __half2float(kr[d]);
        }
        s_red[threadIdx.x] = part;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (threadIdx.x < off) s_red[threadIdx.x] += s_red[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0) s_score[i] = s_red[0] * scale;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float mx = -1e30f;
        for (int i = 0; i < n_sel; ++i)
            if (sel[i] >= 0) mx = fmaxf(mx, s_score[i]);
        float psum = 0.0f;
        for (int i = 0; i < n_sel; ++i) {
            // Padding entries (-1) must not enter the denominator: the
            // selection window is a fixed width, so they would shrink every
            // selective step by exp(-mx).
            const float p =
                (sel[i] >= 0) ? flash_expf_glibc(s_score[i] - mx) : 0.0f;
            s_score[i] = p;
            psum += p;
        }
        s_red[0] = psum;
    }
    __syncthreads();
    const float psum = s_red[0];
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < n_sel; ++i) {
            const int t = sel[i];
            if (t < 0) continue;
            const __half *vr =
                v_cache + (static_cast<int64_t>(t) * heads + h) * dim;
            acc += (s_score[i] / psum) * __half2float(vr[d]);
        }
        out[h * dim + d] = __float2half(acc);
    }
}

// Test twins: one pool from raw FP16 key/gate rows and the BF16 ape offsets
// (the ape encoding matches the checkpoint, so the twin is the production
// body on raw inputs).
__global__ void flash_indexer_pool_test_kernel(const __half *keys,
                                               const __half *gates,
                                               const uint16_t *ape, float *pool,
                                               int dim, int kpool)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    float lg[8];
    float mx = -INFINITY;
    for (int i = 0; i < kpool; ++i) {
        lg[i] = __half2float(gates[i * dim + c]) + bf16_bits_to_float(ape[i * dim + c]);
        mx = fmaxf(mx, lg[i]);
    }
    float sum = 0.0f, acc = 0.0f;
    for (int i = 0; i < kpool; ++i) {
        const float p = expf(lg[i] - mx);
        sum += p;
        acc += p * __half2float(keys[i * dim + c]);
    }
    pool[c] = acc / sum;
}

__global__ void flash_indexer_scores_test_kernel(const float *q,
                                                 const float *w,
                                                 const float *pools, int heads,
                                                 int dim, int n_pools,
                                                 float *out_scores)
{
    // One warp per pool, the production scoring body.
    const int gwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (gwarp >= n_pools) return;
    const float *pk = pools + static_cast<int64_t>(gwarp) * dim;
    float acc = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const float *qh = q + static_cast<int64_t>(h) * dim;
        float part = 0.0f;
        for (int d = lane; d < dim; d += 32) part += qh[d] * pk[d];
        for (int off = 16; off > 0; off >>= 1)
            part += __shfl_down_sync(0xffffffffu, part, off);
        part = __shfl_sync(0xffffffffu, part, 0);
        acc += w[h] * fmaxf(part * rsqrtf(static_cast<float>(dim)), 0.0f);
    }
    if (lane == 0) out_scores[gwarp] = acc;
}

} // namespace

__global__ void flash_exp0_probe_kernel(float *out)
{
    out[0] = flash_expf_glibc(0.0f);
    out[1] = flash_expf_glibc(1.0f);
    out[2] = flash_expf_glibc(-1.0f);
    out[3] = expf(0.0f);
}

__global__ void flash_exp_dbg_kernel(float *out)
{
    // Exact copy of flash_expf_glibc's body for x=0 with step prints.
    const float x = 0.0f;
    const uint32_t ux = flash_as_uint(x);
    const uint32_t abstop = (ux >> 20) & 0x7ffu;
    out[7] = static_cast<float>(abstop);
    if (abstop >= 0x42bu) {
        out[6] = 666.0f;  // fast path taken!
        return;
    }
    const double xd = static_cast<double>(x);
    const double z = 0x1.71547652b82fep+5 * xd;
    out[5] = static_cast<float>(z);
    constexpr double kShiftD = 0x1.8p+52;
    const double kd =
        static_cast<double>(static_cast<uint64_t>(z + kShiftD)) - kShiftD;
    out[4] = static_cast<float>(kd);
    const uint64_t ki = static_cast<uint64_t>(static_cast<int64_t>(kd));
    const double r = z - kd;
    uint64_t t = kFlashExpfTab[ki % kFlashExpfN];
    t += ki << (52 - kFlashExpfTableBits);
    const double sv = flash_as_double(t);
    out[3] = static_cast<float>(sv);
    const double zz = 0x1.c6af84b912394p-20 * r + 0x1.ebfce50fac4f3p-13;
    const double r2 = r * r;
    double y = 0x1.62e42ff0c52d6p-6 * r + 1.0;
    y = zz * r2 + y;
    y = y * sv;
    out[0] = static_cast<float>(y);
}

cudaError_t RunFlashExp0Probe(cudaStream_t stream, float *d_out)
{
    flash_exp0_probe_kernel<<<1, 1, 0, stream>>>(d_out);
    flash_exp_dbg_kernel<<<1, 1, 0, stream>>>(d_out + 8);
    return cudaGetLastError();
}

cudaError_t RunFlashMlaAttnTest(cudaStream_t stream, const __half *d_q,
                                const __half *d_k, const __half *d_v,
                                __half *d_out, int heads, int dim,
                                float scale, size_t smem)
{
    flash_mla_attn_kernel<<<heads, 256, smem, stream>>>(d_q, d_k, d_v, d_out,
                                                        dim, 1, heads, scale);
    return cudaGetLastError();
}

cudaError_t RunFlashMlaAttnSeqTest(cudaStream_t stream, const __half *d_q,
                                   const __half *d_k, const __half *d_v,
                                   __half *d_out, int heads, int dim,
                                   int total, int cap, float scale,
                                   size_t smem)
{
    if (total <= 0 || total > cap || dim != 256)
        return cudaErrorInvalidValue;
    flash_mla_attn_kernel<<<heads, 256, smem, stream>>>(
        d_q, d_k, d_v, d_out, cap, total, heads, scale);
    return cudaGetLastError();
}

// ── DSA indexer: state + per-step drivers ────────────────────────────────
namespace {
constexpr int kIdxHeads = frozen::kIndexerHeads;
constexpr int kIdxDim = frozen::kIndexerHeadDim;
constexpr int kIdxKpool = frozen::kIndexerKpool;
constexpr int kIdxTopk = frozen::kIndexerTopk;
// transformers GlmMoeDsaIndexer: nn.LayerNorm(index_head_dim, eps=1e-6).
constexpr float kIdxNormEps = 1e-6f;
}  // namespace

namespace {
// One aligned span per buffer, in FlashIndexerState field order. Keeping the
// list in one place is what lets FlashIndexerStateBytes() be exact (the session
// scratch plan in the generation driver depends on it).
struct IdxSpan {
    const char *name;
    int64_t elems;
    int64_t elem_size;
};
int IdxSpans(int64_t max_ctx, int64_t pool_cap, IdxSpan out[11])
{
    int n = 0;
    auto add = [&](const char *name, int64_t elems, int64_t elem_size) {
        out[n++] = {name, elems, elem_size};
    };
    add("k", max_ctx * kIdxDim, sizeof(__half));
    add("gate", max_ctx * kIdxDim, sizeof(__half));
    add("pool", pool_cap * kIdxDim, sizeof(float));
    add("scores", pool_cap, sizeof(float));
    add("q", kIdxHeads * kIdxDim, sizeof(float));
    add("w", kIdxHeads, sizeof(float));
    add("sel", kIdxTopk + kIdxKpool, sizeof(int32_t));
    add("sel_count", 1, sizeof(int32_t));
    add("kraw", kIdxDim, sizeof(__half));
    add("qraw", kIdxHeads * kIdxDim, sizeof(__half));
    add("wraw", kIdxHeads, sizeof(__half));
    return n;
}
constexpr int64_t kIdxAlign = 256;
}  // namespace

int64_t FlashIndexerStateBytes(int64_t max_ctx)
{
    if (max_ctx <= 0) return 0;
    const int64_t pool_cap = (max_ctx + kIdxKpool - 1) / kIdxKpool + 1;
    IdxSpan spans[11];
    const int n = IdxSpans(max_ctx, pool_cap, spans);
    int64_t total = 0;
    for (int i = 0; i < n; ++i)
        total += (spans[i].elems * spans[i].elem_size + kIdxAlign - 1) /
                 kIdxAlign * kIdxAlign;
    return total;
}

cudaError_t FlashIndexerStateAlloc(FlashIndexerState &st, int64_t max_ctx)
{
    FlashIndexerStateFree(st);
    if (max_ctx <= 0) return cudaErrorInvalidValue;
    st.capacity_ctx = max_ctx;
    st.pool_cap = (max_ctx + kIdxKpool - 1) / kIdxKpool + 1;
    IdxSpan spans[11];
    const int n = IdxSpans(max_ctx, st.pool_cap, spans);
    const int64_t bytes = FlashIndexerStateBytes(max_ctx);
    void *base = nullptr;
    if (cudaMalloc(&base, static_cast<size_t>(bytes)) != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        FlashIndexerStateFree(st);
        return e;
    }
    // Carve the block in the same order/alignment FlashIndexerStateBytes()
    // summed, so Free() is one cudaFree and the plan matches to the byte.
    uint8_t *p = static_cast<uint8_t *>(base);
    auto take = [&](int64_t span_bytes) {
        const int64_t aligned = (span_bytes + kIdxAlign - 1) / kIdxAlign * kIdxAlign;
        void *r = p;
        p += aligned;
        return r;
    };
    st.d_k = static_cast<__half *>(take(spans[0].elems * spans[0].elem_size));
    st.d_gate = static_cast<__half *>(take(spans[1].elems * spans[1].elem_size));
    st.d_pool = static_cast<float *>(take(spans[2].elems * spans[2].elem_size));
    st.d_scores = static_cast<float *>(take(spans[3].elems * spans[3].elem_size));
    st.d_q = static_cast<float *>(take(spans[4].elems * spans[4].elem_size));
    st.d_w = static_cast<float *>(take(spans[5].elems * spans[5].elem_size));
    st.d_sel = static_cast<int32_t *>(take(spans[6].elems * spans[6].elem_size));
    st.d_sel_count = static_cast<int32_t *>(take(spans[7].elems * spans[7].elem_size));
    st.d_kraw = static_cast<__half *>(take(spans[8].elems * spans[8].elem_size));
    st.d_qraw = static_cast<__half *>(take(spans[9].elems * spans[9].elem_size));
    st.d_wraw = static_cast<__half *>(take(spans[10].elems * spans[10].elem_size));
    (void)n;
    return cudaSuccess;
}

void FlashIndexerStateFree(FlashIndexerState &st)
{
    // Every pointer above is carved from d_k's block.
    cudaFree(st.d_k);
    st = FlashIndexerState{};
}

cudaError_t RunFlashIndexerToken(cudaStream_t stream, FlashIndexerState &st,
                                 const FlashLayerWeights &lw, int hidden,
                                 const __half *d_x, int64_t pos)
{
    if (!lw.d_idx_wk || !lw.d_idx_gate || !lw.d_idx_knorm_w || !lw.d_idx_knorm_b)
        return cudaErrorInvalidValue;
    if (pos < 0 || pos >= st.capacity_ctx) return cudaErrorInvalidValue;
    cudaError_t e = FlashGemmVBf16(stream, lw.d_idx_wk, d_x, st.d_kraw, hidden,
                                   kIdxDim);
    if (e != cudaSuccess) return e;
    // gate_i = compress_gate @ x_i (one logit per key channel).
    e = FlashGemmVBf16(stream, lw.d_idx_gate, d_x,
                       st.d_gate + pos * kIdxDim, hidden, kIdxDim);
    if (e != cudaSuccess) return e;
    flash_indexer_ln_kernel<<<1, 128, 128 * sizeof(float), stream>>>(
        st.d_kraw, lw.d_idx_knorm_w, lw.d_idx_knorm_b,
        st.d_k + pos * kIdxDim, kIdxDim, kIdxNormEps);
    return cudaGetLastError();
}

cudaError_t RunFlashIndexerPool(cudaStream_t stream, FlashIndexerState &st,
                                const FlashLayerWeights &lw, int64_t first_tok)
{
    if (!lw.d_idx_ape) return cudaErrorInvalidValue;
    if (st.n_pools < 0 || st.n_pools >= st.pool_cap) return cudaErrorInvalidValue;
    const int threads = 128;
    flash_indexer_pool_kernel<<<(kIdxDim + threads - 1) / threads, threads, 0,
                                stream>>>(
        st.d_k, st.d_gate, lw.d_idx_ape,
        st.d_pool + st.n_pools * kIdxDim, kIdxDim, kIdxKpool, first_tok);
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) ++st.n_pools;
    return e;
}

cudaError_t RunFlashIndexerSelect(cudaStream_t stream, FlashIndexerState &st,
                                  const FlashLayerWeights &lw, int hidden,
                                  const __half *d_x, const __half *d_q_resid,
                                  int64_t pos)
{
    if (!lw.d_idx_wq_b || !lw.d_idx_wproj) return cudaErrorInvalidValue;
    if (pos < 0 || pos >= st.capacity_ctx) return cudaErrorInvalidValue;
    cudaError_t e = FlashGemmVBf16(stream, lw.d_idx_wq_b, d_q_resid, st.d_qraw,
                                   frozen::kQLora, kIdxHeads * kIdxDim);
    if (e != cudaSuccess) return e;
    {
        const int n = kIdxHeads * kIdxDim;
        flash_f16_to_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            st.d_qraw, n, 1.0f, st.d_q);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }
    e = FlashGemmVBf16(stream, lw.d_idx_wproj, d_x, st.d_wraw, hidden, kIdxHeads);
    if (e != cudaSuccess) return e;
    {
        const float scale = rsqrtf(static_cast<float>(kIdxHeads));
        flash_f16_to_f32_kernel<<<1, 32, 0, stream>>>(st.d_wraw, kIdxHeads,
                                                      scale, st.d_w);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }
    const int n_pools = static_cast<int>(st.n_pools);
    if (n_pools <= 0) return cudaErrorInvalidValue;
    {
        const int warps = (n_pools + 7) / 8;
        flash_indexer_scores_kernel<<<warps, 256, 0, stream>>>(
            st.d_q, st.d_w, st.d_pool, st.d_scores, kIdxHeads, kIdxDim, n_pools,
            rsqrtf(static_cast<float>(kIdxDim)));
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }
    const int select_k = std::min(kIdxTopk / kIdxKpool, n_pools);
    flash_indexer_select_kernel<<<1, 256, kSelSmem, stream>>>(
        st.d_scores, n_pools, select_k, kIdxKpool, pos + 1, kIdxTopk, st.d_sel,
        st.d_sel_count);
    return cudaGetLastError();
}

cudaError_t RunFlashMlaAttnSelected(cudaStream_t stream, const __half *d_q,
                                    const __half *k_cache,
                                    const __half *v_cache,
                                    const int32_t *d_sel,
                                    const int32_t * /*d_count*/, __half *d_out,
                                    int n_sel, int heads, int dim, float scale,
                                    size_t smem)
{
    if (n_sel <= 0 || n_sel > kIdxTopk + kIdxKpool) return cudaErrorInvalidValue;
    flash_mla_attn_sel_kernel<<<heads, 256, smem, stream>>>(
        d_q, k_cache, v_cache, d_sel, n_sel, d_out, heads, dim, scale);
    return cudaGetLastError();
}

cudaError_t RunFlashIndexerPoolTest(cudaStream_t stream, const __half *keys,
                                    const __half *gates, const uint16_t *ape,
                                    float *pool, int dim, int kpool)
{
    if (kpool < 1 || kpool > 8) return cudaErrorInvalidValue;
    const int threads = 128;
    flash_indexer_pool_test_kernel<<<(dim + threads - 1) / threads, threads, 0,
                                     stream>>>(keys, gates, ape, pool, dim,
                                               kpool);
    return cudaGetLastError();
}

cudaError_t RunFlashIndexerScoresTest(cudaStream_t stream, const float *q,
                                      const float *w, const float *pools,
                                      int heads, int dim, int n_pools,
                                      float *out_scores)
{
    const int warps = (n_pools + 7) / 8;
    flash_indexer_scores_test_kernel<<<warps, 256, 0, stream>>>(
        q, w, pools, heads, dim, n_pools, out_scores);
    return cudaGetLastError();
}

cudaError_t RunFlashIndexerSelectKTest(cudaStream_t stream,
                                       const float *scores, int n_pools,
                                       int select_k, int kpool,
                                       int64_t visible_count, int topk,
                                       int32_t *out_sel, int32_t *out_count)
{
    if (n_pools <= 0 || select_k > kSelCap) return cudaErrorInvalidValue;
    flash_indexer_select_kernel<<<1, 256, kSelSmem, stream>>>(
        scores, n_pools, select_k, kpool, visible_count, topk, out_sel,
        out_count);
    return cudaGetLastError();
}

// DSA decode scratch contract (caller arena, FP16 unless noted):
//   d_qr [q_lora], d_q [heads*qk], d_kvc [kv_lora], d_kvp [kv_lora],
//   d_kvb [heads*2*qk], d_attn [heads*qk], d_out [H]
cudaError_t RunFlashDsaDecode(cudaStream_t stream,
                              const FlashLayerWeights &lw, int hidden,
                              int heads, int qk_dim, int q_lora, int kv_lora,
                              __half *d_x, __half *d_qr, __half *d_q,
                              __half *d_kvc, __half * /*d_kvp*/, __half *d_kvb,
                              __half *d_attn, __half *d_out,
                              __half *d_kv_cache_k, __half *d_kv_cache_v,
                              int64_t slot, int64_t cap,
                              FlashIndexerState *idx_state, bool dsa_dense)
{
    const int D = qk_dim;
    cudaError_t e;
    // 1. q_a (NVFP4) -> RMSNorm(q_a_norm) -> q_b (NVFP4).
    if (lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_x, lw.q_a.d_packed, lw.q_a.d_scales,
                               lw.q_a.global_scale, d_qr, 1, hidden, q_lora,
                               false) != cudaSuccess)
        return cudaErrorUnknown;
    flash_rmsnorm_weighted_kernel<<<1, 1024, 1024 * sizeof(float), stream>>>(
        d_qr, lw.d_q_a_norm, d_qr, q_lora, 1e-5f);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    if (lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_qr, lw.q_b.d_packed, lw.q_b.d_scales,
                               lw.q_b.global_scale, d_q, 1, q_lora, heads * D,
                               false) != cudaSuccess)
        return cudaErrorUnknown;
    // 2. kv_a (NVFP4) -> RMSNorm(kv_a_norm).
    if (lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_x, lw.kv_a.d_packed, lw.kv_a.d_scales,
                               lw.kv_a.global_scale, d_kvc, 1, hidden,
                               kv_lora, false) != cudaSuccess)
        return cudaErrorUnknown;
    flash_rmsnorm_weighted_kernel<<<1, 512, 512 * sizeof(float), stream>>>(
        d_kvc, lw.d_kv_a_norm, d_kvc, kv_lora, 1e-5f);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    // 3. kv_b (BF16 raw) GEMV -> store k/v.
    if ((e = FlashGemmVBf16(stream, lw.d_kv_b, d_kvc, d_kvb, kv_lora,
                            heads * 2 * D)) != cudaSuccess) return e;
    flash_mla_store_kv_kernel<<<(heads * D + 255) / 256, 256, 0, stream>>>(
        d_kvb, d_kv_cache_k, d_kv_cache_v, slot, heads, D, cap);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    // 3b. Indexer state for this position (and the pool it completes), then -
    //     above index_topk - the sparse selection. Below it the selection is
    //     the whole context, so the dense kernel stays in charge and the
    //     numerics are unchanged (pinned by the kernels test).
    int n_sel = 0;
    if (idx_state) {
        if ((e = RunFlashIndexerToken(stream, *idx_state, lw, hidden, d_x,
                                      slot)) != cudaSuccess) return e;
        if (((slot + 1) % kIdxKpool) == 0) {
            if ((e = RunFlashIndexerPool(stream, *idx_state, lw,
                                         slot + 1 - kIdxKpool)) != cudaSuccess)
                return e;
        }
        if (!dsa_dense && (slot + 1) > kIdxTopk) {
            if ((e = RunFlashIndexerSelect(stream, *idx_state, lw, hidden, d_x,
                                           d_qr, slot)) != cudaSuccess)
                return e;
            const int64_t full = (slot + 1) / kIdxKpool;
            const int sel_k = static_cast<int>(
                std::min<int64_t>(kIdxTopk / kIdxKpool, full));
            n_sel = sel_k * kIdxKpool +
                    static_cast<int>((slot + 1) % kIdxKpool);
        }
    }
    // 4. Attention: sparse over the selected positions, else causal 0..slot.
    {
        const float scale = 1.0f / sqrtf(static_cast<float>(D));
        if (n_sel > 0) {
            const size_t smem =
                (static_cast<size_t>(D) + n_sel + 256) * sizeof(float);
            if ((e = RunFlashMlaAttnSelected(
                     stream, d_q, d_kv_cache_k, d_kv_cache_v,
                     idx_state->d_sel, idx_state->d_sel_count, d_attn, n_sel,
                     heads, D, scale, smem)) != cudaSuccess)
                return e;
        } else {
            const size_t smem =
                (static_cast<size_t>(D) + cap + 256) * sizeof(float);
            flash_mla_attn_kernel<<<heads, 256, smem, stream>>>(
                d_q, d_kv_cache_k, d_kv_cache_v, d_attn, cap,
                static_cast<int>(slot) + 1, heads, scale);
            if ((e = cudaGetLastError()) != cudaSuccess) return e;
        }
    }
    // 5. o_proj (NVFP4).
    if (lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_attn, lw.o_big.d_packed,
                               lw.o_big.d_scales, lw.o_big.global_scale,
                               d_out, 1, heads * D, hidden, false)
        != cudaSuccess) return cudaErrorUnknown;
    return cudaSuccess;
}

// ── Driver helper kernels + constants ─────────────────────────────────────
namespace {

constexpr int KD_TOTAL = 64 * 128;  // KDA q/k/v channels

constexpr int KdaIndex(int layer)
{
    for (int i = 0; i < 34; ++i)
        if (frozen::kKdaLayerIds[i] == layer) return i;
    return -1;
}
constexpr int DsaIndex(int layer)
{
    for (int i = 0; i < 11; ++i)
        if (frozen::kDsaLayerIds[i] == layer) return i;
    return -1;
}

__global__ void bf16_to_f16_kernel(const uint8_t *__restrict__ src,
                                   __half *__restrict__ dst, int64_t n)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x
                    + threadIdx.x;
    if (i >= n) return;
    const uint32_t bits = (static_cast<uint32_t>(src[2 * i])
                           | (static_cast<uint32_t>(src[2 * i + 1]) << 8))
                          << 16;
    float f;
    memcpy(&f, &bits, 4);
    dst[i] = __float2half(f);
}

__device__ int flash_dbg_id = 0;

__global__ void flash_embed_row_kernel(const __half *__restrict__ table,
                                       const int32_t *__restrict__ id,
                                       __half *__restrict__ out, int H)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x == 0 && blockIdx.x == 0) flash_dbg_id = *id;
    if (i == 0 && flash_dbg_on && flash_dbg_id < 0)
        printf("[emb] id=%d\n", flash_dbg_id);
    if (i < H) out[i] = table[static_cast<int64_t>(max(*id, 0)) * H + i];
}

// Mean over hc streams: out[i] = mean_c state[c*H + i].
__global__ void flash_mean_streams_kernel(const float *__restrict__ state,
                                          int H, int hc,
                                          __half *__restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) acc += state[c * H + i];
    out[i] = __float2half(acc / static_cast<float>(hc));
}

// BF16 lm_head GEMV: logits[v] = head[v,:] . x (FP32 accumulate).
__global__ void flash_gemv_bf16_logits_kernel(const uint8_t *__restrict__ head,
                                              const __half *__restrict__ x,
                                              float *__restrict__ logits,
                                              int H, int V)
{
    const int v = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (v >= V) return;
    const int lane = threadIdx.x & 31;
    const uint8_t *row = head + static_cast<int64_t>(v) * H * 2;
    float part = 0.f;
    for (int k = lane; k < H; k += 32) {
        const uint32_t bits = (static_cast<uint32_t>(row[2 * k])
                               | (static_cast<uint32_t>(row[2 * k + 1]) << 8))
                              << 16;
        float wf;
        memcpy(&wf, &bits, 4);
        part += wf * __half2float(x[k]);
    }
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_down_sync(0xffffffffu, part, off);
    if (lane == 0) logits[v] = part;
}

static bool flash_router_debug = std::getenv("LSX_TRACE_FLASH") != nullptr;

// Router top-8, FP16 activation variant: gate BF16 bits [E, H], x FP16.
//
// Perf form (profiled 2026-09: 1.1 ms -> ~15 us per call), split into two
// launches so expert scoring scales across SMs:
//   Phase 1 — one warp per expert; lanes consume uint4 chunks (8 bf16) with
//   32*8 element stride, fp32 partials folded by a fixed xor-butterfly.
//   Writes raw-sigmoid score + choice (score+bias) to global scratch.
//   Phase 2 — per token, 8 rounds of block-wide (val, idx) argmax on the
//   choice score; selected experts masked to -inf. Tie-break: lower expert
//   index wins (matches FlashRouterTop8Host linear scan).
__global__ void flash_router_score_f16_kernel(
    const uint8_t *__restrict__ gate_bf16, const float *__restrict__ bias,
    const __half *__restrict__ x, float *__restrict__ scratch,
    int hidden, int experts)
{
    // scratch layout: [tok][2 * experts]: raw scores then choice scores.
    // grid = (chunks, tok): chunk = 16-warp group of experts, token = y.
    float *s_out = scratch + static_cast<size_t>(blockIdx.y) * experts * 2;
    constexpr int kWarps = 16;
    const int warp = threadIdx.x >> 5;
    const int e = blockIdx.x * kWarps + warp;
    if (e >= experts) return;
    const int lane = threadIdx.x & 31;
    const uint8_t *row = gate_bf16 + static_cast<size_t>(e) * hidden * 2;
    float part = 0.0f;
    int h = lane * 8;
    for (; h + 8 <= hidden; h += 32 * 8) {
        const uint4 pkt = *reinterpret_cast<const uint4 *>(row +
                                                           h * 2);
        const float2 x01 = __half22float2(
            *reinterpret_cast<const __half2 *>(x + h));
        const float2 x23 = __half22float2(
            *reinterpret_cast<const __half2 *>(x + h + 2));
        const float2 x45 = __half22float2(
            *reinterpret_cast<const __half2 *>(x + h + 4));
        const float2 x67 = __half22float2(
            *reinterpret_cast<const __half2 *>(x + h + 6));
        const float g[8] = {
            bf16_bits_to_f32(pkt.x & 0xffff),
            bf16_bits_to_f32(pkt.x >> 16),
            bf16_bits_to_f32(pkt.y & 0xffff),
            bf16_bits_to_f32(pkt.y >> 16),
            bf16_bits_to_f32(pkt.z & 0xffff),
            bf16_bits_to_f32(pkt.z >> 16),
            bf16_bits_to_f32(pkt.w & 0xffff),
            bf16_bits_to_f32(pkt.w >> 16),
        };
        part += g[0] * x01.x + g[1] * x01.y;
        part += g[2] * x23.x + g[3] * x23.y;
        part += g[4] * x45.x + g[5] * x45.y;
        part += g[6] * x67.x + g[7] * x67.y;
    }
    for (; h < hidden; h += 32 * 8) {  // tail (hidden % 256 != 0)
        const int lim = h + 8 < hidden ? h + 8 : hidden;
        for (int i = h; i < lim; ++i) {
            const uint32_t bits =
                (static_cast<uint32_t>(row[i * 2]) |
                 (static_cast<uint32_t>(row[i * 2 + 1]) << 8)) << 16;
            part += bf16_bits_to_f32(bits) * __half2float(x[i]);
        }
    }
    // Warp fully converged here: e is warp-uniform.
    #pragma unroll
    for (int off = 16; off; off >>= 1)
        part += __shfl_xor_sync(0xffffffffu, part, off);
    if (lane == 0) {
        const float s = sigmoid_dev(part);
        s_out[e] = s;
        s_out[experts + e] = s + bias[e];
    }
}

// Phase 2: top-8 by choice score; each round a block-wide argmax.
// grid = tok, one block per token, 512 threads (16 warps).
__global__ void flash_router_top8_f16_kernel(
    const float *__restrict__ scratch, int experts,
    moe::MoERoutedSlot *__restrict__ slots)
{
    constexpr int kTopK = 8;
    constexpr int kWarps = 16;
    __shared__ float s_choice[1024];
    __shared__ float s_val[kWarps];
    __shared__ int s_idx[kWarps];
    const float *s_in = scratch + static_cast<size_t>(blockIdx.x) * experts * 2
                      + experts;
    const int t0 = threadIdx.x;
    if (t0 < experts) s_choice[t0] = s_in[t0];
    __syncthreads();
    for (int kk = 0; kk < kTopK; ++kk) {
        float my = -3.4e38f;
        int myi = -1;
        if (t0 < experts) {
            my = s_choice[t0];
            myi = t0;
        }
        #pragma unroll
        for (int off = 16; off; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my, off);
            const int oi = __shfl_xor_sync(0xffffffffu, myi, off);
            if (ov > my || (ov == my && oi < myi)) {
                my = ov;
                myi = oi;
            }
        }
        const int w = threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) {
            s_val[w] = my;
            s_idx[w] = myi;
        }
        __syncthreads();
        if (t0 == 0) {
            float bv = -3.4e38f;
            int bi = -1;
            for (int i = 0; i < kWarps; ++i) {
                if (s_val[i] > bv || (s_val[i] == bv && s_idx[i] < bi)) {
                    bv = s_val[i];
                    bi = s_idx[i];
                }
            }
            slots[blockIdx.x * kTopK + kk].eid = bi;
            slots[blockIdx.x * kTopK + kk].coeff = s_in[bi];
            s_choice[bi] = -3.4e38f;  // mask for the next round
        }
        __syncthreads();
    }
    if (t0 == 0) {
        float sum = 0.0f;
        for (int kk = 0; kk < kTopK; ++kk)
            sum += slots[blockIdx.x * kTopK + kk].coeff;
        for (int kk = 0; kk < kTopK; ++kk)
            slots[blockIdx.x * kTopK + kk].coeff =
                slots[blockIdx.x * kTopK + kk].coeff / sum * 2.5f;
    }
}

} // namespace

cudaError_t FlashEmbedCache::Ensure(cudaStream_t stream,
                                    const __nv_bfloat16 *src, int64_t n,
                                    unsigned long long weight_epoch)
{
    if (!src || n <= 0) return cudaErrorInvalidValue;
    // Key on (epoch, source), not the epoch alone: two live GLM instances share
    // the process-global epoch but own different embedding tensors, and a
    // source-pointer-only key would survive a reload via allocator reuse.
    const bool rebuild = data == nullptr || elems < n ||
                         epoch != weight_epoch || source != src;
    if (rebuild)
    {
        if (data)
        {
            cudaFree(data);
            data = nullptr;
            elems = 0;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&data),
                       static_cast<size_t>(n) * sizeof(__half)) != cudaSuccess)
            return cudaGetLastError();
        const int64_t grid = (n + 255) / 256;
        if (grid > 0x7FFFFFFFLL) return cudaErrorInvalidValue;
        bf16_to_f16_kernel<<<static_cast<int>(grid), 256, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(src), data, n);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        // The old path synchronized here so the table is visible before the
        // first embed row is read by the decode loop.
        if (cudaStreamSynchronize(stream) != cudaSuccess)
            return cudaGetLastError();
        elems = n;
        epoch = weight_epoch;
        source = src;
    }
    return cudaSuccess;
}

void FlashEmbedCache::Free()
{
    if (data) cudaFree(data);
    data = nullptr;
    elems = 0;
    epoch = 0;
    source = nullptr;
}

cudaError_t RunFlashRouterTop8F16(cudaStream_t stream, const uint8_t *d_gate,
                                  const float *d_bias, const __half *d_x,
                                  int tok, int hidden, int experts,
                                  moe::MoERoutedSlot *d_slots)
{
    if (std::getenv("LSX_TRACE_FLASH")) {
        __half hx[4];
        cudaMemcpy(hx, d_x, sizeof(hx), cudaMemcpyDeviceToHost);
        FlashDbg("[pre-rk] x0=%.6f x1=%.6f\n",
                     __half2float(hx[0]), __half2float(hx[1]));
    }
    const size_t scratch = static_cast<size_t>(experts) * 2 * sizeof(float);
    (void) scratch;
    // Grow-on-demand score scratch: [tok][2 * experts] floats (process-wide
    // singleton, same lifetime pattern as the fp16 embed cache).
    static float *d_rscratch = nullptr;
    static size_t rscratch_floats = 0;
    const size_t need = static_cast<size_t>(tok) * experts * 2;
    if (rscratch_floats < need) {
        if (d_rscratch) cudaFree(d_rscratch);
        if (cudaMalloc(&d_rscratch, need * sizeof(float)) != cudaSuccess)
            return cudaGetLastError();
        rscratch_floats = need;
    }
    const int chunks = (experts + 15) / 16;
    flash_router_score_f16_kernel<<<dim3(chunks, tok), 512, 0, stream>>>(
        d_gate, d_bias, d_x, d_rscratch, hidden, experts);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    flash_router_top8_f16_kernel<<<tok, 512, 0, stream>>>(
        d_rscratch, experts, d_slots);
    return cudaGetLastError();
}

cudaError_t RunFlashRoutedFFN(
    cudaStream_t stream, lsxcommon::moe::MoEExpertStore &store,
    gpu::ExpertDeviceCache &cache, int /*layer*/, int moe_layer,
    const moe::MoERoutedSlot *h_slots, int k_top,
    const __half *d_x, int hidden, int moe_inter, float *d_acc,
    __half *d_yg, __half * /*d_yu*/, __half *d_y2, std::string &error,
    cudaStream_t h2d_stream, cudaEvent_t *copy_ev, cudaEvent_t *slot_free_ev,
    __half *batch_ygu, __half *batch_hbuf, __half *batch_ypart,
    moe::MoEGvSlotDev *d_gemv_tbl)
{
    error.clear();
    if (k_top > 16) {
        error = "routed slots exceed staging capacity";
        return cudaErrorInvalidValue;
    }
    const int store_layer = moe_layer - frozen::kMoeFirstLayer;
    int dev_slots[16];
    // Dual-stream staging: miss uploads queue on h2d_stream while the
    // compute stream keeps running; each expert's GEMM chain fences its own
    // upload via copy_ev. An eviction recycles a slot whose last reader is
    // the GEMM chain fenced by slot_free_ev[slot] — wait it on h2d_stream
    // before overwriting.
    for (int k = 0; k < k_top; ++k) {
        std::string ensure_err;
        bool missed = false;
        int evicted = -1;
        const int slot = moe::EnsureMoEExpertResident(
            store, store_layer, h_slots[k].eid, cache, stream, ensure_err,
            h2d_stream, &missed, &evicted);
        if (slot < 0) {
            error = "ensure resident failed: " + ensure_err;
            return cudaErrorInvalidValue;
        }
        if (evicted >= 0 && slot_free_ev && slot_free_ev[evicted])
            cudaStreamWaitEvent(h2d_stream, slot_free_ev[evicted], 0);
        if (missed && h2d_stream && copy_ev && copy_ev[k]) {
            cudaEventRecord(copy_ev[k], h2d_stream);
            cudaStreamWaitEvent(stream, copy_ev[k], 0);
        }
        dev_slots[k] = slot;
    }
    const auto &recs = store.records[static_cast<size_t>(store_layer)];
    const auto &slab = store.h_slabs[static_cast<size_t>(store_layer)];
    const auto &rec0 = recs[static_cast<size_t>(h_slots[0].eid)];
    const int64_t pack_stride = cache.pack_stride;
    const int64_t scale_stride = cache.scale_stride;
    const uint8_t *pack_base = cache.d_pack;
    const uint8_t *scale_base = cache.d_scale;
    (void) slab;
    (void) rec0;

    // Batched routed chain: all k_top experts in 4 launches (w13 GEMV batch ->
    // elementwise swiglu -> down GEMV batch -> ordered coeff reduce) through
    // the shared model-neutral core. Same slot-major weight streaming as the
    // legacy per-slot chain but without the K*4 launch/drain overhead.
    // Miss uploads were already fenced on the compute stream in the staging
    // loop above, so the batch can read every slot. Nulls (ad-hoc callers)
    // keep the legacy path.
    if (batch_ygu && batch_hbuf && batch_ypart && d_gemv_tbl &&
        (hidden & 63) == 0 && (moe_inter & 63) == 0 && k_top <= 16) {
        moe::MoEGvSlotDev tbl[16];
        for (int k = 0; k < k_top; ++k) {
            const auto &rec = recs[static_cast<size_t>(h_slots[k].eid)];
            tbl[k].dev_slot = dev_slots[k];
            tbl[k].gs1 = rec.gs1;
            tbl[k].gs3 = rec.gs3;
            tbl[k].gs2 = rec.gs2;
            tbl[k].coeff = h_slots[k].coeff;
        }
        if (cudaMemcpyAsync(d_gemv_tbl, tbl,
                            sizeof(moe::MoEGvSlotDev) * k_top,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            error = "gemv slot table upload failed";
            return cudaErrorInvalidValue;
        }
        const int64_t w13_b =
            static_cast<int64_t>(rec0.w1_bytes + rec0.w3_bytes);
        const int64_t s13_b =
            static_cast<int64_t>(rec0.s1_bytes + rec0.s3_bytes);
        const cudaError_t be = moe::RunMoERoutedGemmVBatchCore(
            stream, pack_base, scale_base, pack_stride, scale_stride,
            d_gemv_tbl, k_top, w13_b, s13_b, hidden, moe_inter, d_x, batch_ygu,
            batch_hbuf, batch_ypart, d_acc);
        if (be != cudaSuccess) {
            error = "batched routed ffn failed";
            return be;
        }
        if (slot_free_ev) {
            for (int k = 0; k < k_top; ++k)
                if (slot_free_ev[dev_slots[k]])
                    cudaEventRecord(slot_free_ev[dev_slots[k]], stream);
        }
        return cudaGetLastError();
    }

    for (int k = 0; k < k_top; ++k) {
        const auto &rec = recs[static_cast<size_t>(h_slots[k].eid)];
        const uint8_t *pack =
            pack_base + static_cast<int64_t>(dev_slots[k]) * pack_stride;
        const uint8_t *scale =
            scale_base + static_cast<int64_t>(dev_slots[k]) * scale_stride;
        const uint8_t *w1 = pack;
        const uint8_t *w3 = pack + rec.w1_bytes;
        const uint8_t *w2 = pack + rec.w1_bytes + rec.w3_bytes;
        const uint8_t *s1 = scale;
        const uint8_t *s3 = scale + rec.s1_bytes;
        const uint8_t *s2 = scale + rec.s1_bytes + rec.s3_bytes;
        // Gate/up live adjacently in the LRU pack ([w1|w3|w2], scales
        // [s1|s3|s2]): one pair GEMV emits [gate | up] into d_yg[0..2I)
        // (the arena slot is kYMax >= 2I) — halves the w13 launch count
        // and doubles the per-launch weight stream. Bit-identical halves.
        if (lsxcommon::lsx_nvfp4::RunLsxNvfp4GemmGateUpPair(
                stream, d_x, w1, s1, rec.gs1, rec.gs3, d_yg, hidden,
                moe_inter, false) != cudaSuccess)
            { error = "w13 gemm failed"; return cudaErrorInvalidValue; }
        {
            const int blocks = (moe_inter + 255) / 256;
            ::lsxcommon::kernels::SwigluKernel<__half,
                ::lsxcommon::kernels::ExpFlavor::Glibc, true>
                <<<blocks, 256, 0, stream>>>(d_yg, d_yg + moe_inter, d_yg,
                                             moe_inter, 10.0f);
        }
        if (lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_yg, w2, s2, rec.gs2, d_y2, 1,
                                   moe_inter, hidden, false) != cudaSuccess)
            { error = "w2 gemm failed"; return cudaErrorInvalidValue; }
        // acc += coeff * y2
        flash_coeff_add_kernel<<<(hidden + 255) / 256, 256, 0, stream>>>(
            d_y2, h_slots[k].coeff, d_acc, hidden);
        // Slot reads are done: fence for future evictions of this slot.
        if (slot_free_ev && slot_free_ev[dev_slots[k]])
            cudaEventRecord(slot_free_ev[dev_slots[k]], stream);
    }
    return cudaGetLastError();
}

cudaError_t RunFlashSharedFFN(cudaStream_t stream, const FlashLayerWeights &lw,
                              const __half *d_x, int hidden, int shared_inter,
                              __half *d_yg, __half *d_yu, __half *d_y2,
                              __half *d_out)
{
    if (lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_x, lw.shared_w1.d_packed,
                               lw.shared_w1.d_scales, lw.shared_w1.global_scale,
                               d_yg, 1, hidden, shared_inter, false)
        != cudaSuccess) return cudaErrorUnknown;
    if (lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_x, lw.shared_w3.d_packed,
                               lw.shared_w3.d_scales, lw.shared_w3.global_scale,
                               d_yu, 1, hidden, shared_inter, false)
        != cudaSuccess) return cudaErrorUnknown;
    {
        const int blocks = (shared_inter + 255) / 256;
        ::lsxcommon::kernels::SwigluKernel<__half,
            ::lsxcommon::kernels::ExpFlavor::Glibc, true>
            <<<blocks, 256, 0, stream>>>(d_yg, d_yu, d_yg, shared_inter,
                                         10.0f);
    }
    if (lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_yg, lw.shared_w2.d_packed,
                               lw.shared_w2.d_scales, lw.shared_w2.global_scale,
                               d_y2, 1, shared_inter, hidden, false)
        != cudaSuccess) return cudaErrorUnknown;
    flash_add_kernel<<<(hidden + 255) / 256, 256, 0, stream>>>(d_y2, d_out,
                                                               hidden);
    return cudaGetLastError();
}

// ── Host-CPU routed-expert backend (neutral hybrid seam) ─────────────────
namespace {

// The seam's gated-activation launcher (contract: out[i] = f16(act(gate, up))).
// Matches the production batched chain's moe_gemv_swiglu_batch_kernel element
// for element: (g / (1 + expf(-g))) * u with no clamp when limit <= 0 (the GLM
// batched path applies none). limit > 0 adds the clamped-SwiGLU semantics for
// completeness; the family spec passes 0.
__global__ void glm_seam_swiglu_kernel(const __half *__restrict__ g_in,
                                       const __half *__restrict__ u_in,
                                       __half *out, int64_t n, float limit)
{
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    float g = __half2float(g_in[i]);
    float u = __half2float(u_in[i]);
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    out[i] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void glm_seam_weighted_sum_kernel(const __half *__restrict__ rows,
                                             const float *__restrict__ coeffs,
                                             int count, int n,
                                             float *__restrict__ out)
{
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= n) return;
    // Same ascending-k f32 accumulation as moe_gemv_reduce_batch_kernel with a
    // zeroed accumulator and no per-slot prescale (scale == 1).
    float t = 0.0f;
    for (int s = 0; s < count; ++s)
        t += coeffs[s] * __half2float(rows[static_cast<int64_t>(s) * n + h]);
    out[h] = t;
}

cudaError_t GlmSeamGatedAct(cudaStream_t stream, const __half *gate,
                            const __half *up, int n, float limit,
                            __half *out)
{
    if (n < 0 || (n > 0 && (gate == nullptr || up == nullptr || out == nullptr)))
        return cudaErrorInvalidValue;
    if (n == 0) return cudaSuccess;
    glm_seam_swiglu_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out,
                                                                n, limit);
    return cudaGetLastError();
}

cudaError_t GlmSeamWeightedSum(cudaStream_t stream, const __half *rows,
                               const float *coeffs, int count, int n,
                               float *out)
{
    if (count <= 0 || n <= 0 || rows == nullptr || coeffs == nullptr ||
        out == nullptr)
        return cudaErrorInvalidValue;
    glm_seam_weighted_sum_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        rows, coeffs, count, n, out);
    return cudaGetLastError();
}

} // namespace

// Family-native ordered join for the hybrid seam (GpuOrderedJoinFn).
// Device-resident hits run the device-only chain's batched stages
// (RunMoERoutedGemmVBatchRows), host-computed rows are H2D'd to their router
// positions in the same [K][H] f16 row array, and one ordered reduce over all
// K router slots (RunMoeOrderedWeightedSum, the arithmetic of the device
// chain's moe_gemv_reduce_batch_kernel) publishes the routed sum. Bit-exact
// with the device-only chain: same dots, same hardware-expf swiglu, same
// reduce order.
namespace {
// Stage 1 of the ordered join (called before the CPU subset, on the compute
// stream): run the device-only chain's batched stages for the hit subset.
cudaError_t GlmFlashSubsetRows(cudaStream_t stream, void *user,
                               const cpu::moe::Placement *pl,
                               const int *gpu_k, int n_gpu, const __half *d_x)
{
    auto *h = static_cast<GlmFlashHybrid *>(user);
    if (h == nullptr || pl == nullptr || d_x == nullptr || gpu_k == nullptr ||
        n_gpu <= 0 || n_gpu > 16 || h->cache == nullptr ||
        h->hidden <= 0 || h->moe_inter <= 0 || h->d_gv_tbl == nullptr ||
        h->d_sub_ygu == nullptr || h->d_sub_hbuf == nullptr ||
        h->d_sub_ypart == nullptr || h->h_gv_tbl == nullptr)
        return cudaErrorInvalidValue;
    const int H = h->hidden;
    const int I = h->moe_inter;
    const int64_t w13_b = static_cast<int64_t>(I) * H;       // w1 + w3
    const int64_t s13_b = static_cast<int64_t>(I) * H / 8;   // s1 + s3
    for (int j = 0; j < n_gpu; ++j) {
        const cpu::moe::Placement &p = pl[gpu_k[j]];
        if (!p.on_device || p.device_slot < 0) return cudaErrorInvalidValue;
        moe::MoEGvSlotDev &t = h->h_gv_tbl[j];
        t.dev_slot = p.device_slot;
        t.gs1 = p.device.gate_global_scale;
        t.gs3 = p.device.up_global_scale;
        t.gs2 = p.device.down_global_scale;
        t.coeff = p.coeff;  // unused by the rows stage
    }
    cudaError_t e = cudaMemcpyAsync(h->d_gv_tbl, h->h_gv_tbl,
                                    sizeof(moe::MoEGvSlotDev) * n_gpu,
                                    cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;
    return moe::RunMoERoutedGemmVBatchRows(
        stream, h->cache->d_pack, h->cache->d_scale, h->cache->pack_stride,
        h->cache->scale_stride, h->d_gv_tbl, n_gpu, w13_b, s13_b, H, I, d_x,
        h->d_sub_ygu, h->d_sub_hbuf, h->d_sub_ypart);
}

// Stage 2 of the ordered join (after the CPU subset): place each slot's f16
// row at its router position and reduce all K in ascending router order.
cudaError_t GlmFlashOrderedJoin(cudaStream_t stream, void *user,
                                const cpu::moe::Placement *pl, int k,
                                const int *gpu_k, int n_gpu,
                                const int *cpu_k, int n_cpu,
                                const __half *h_cpu_rows, float *d_routed)
{
    auto *h = static_cast<GlmFlashHybrid *>(user);
    if (h == nullptr || pl == nullptr || d_routed == nullptr || k <= 0 ||
        k > 16 || n_gpu < 0 || n_cpu < 0 ||
        (n_gpu > 0 && gpu_k == nullptr) || (n_cpu > 0 && cpu_k == nullptr) ||
        h->hidden <= 0 || h->d_rows_all == nullptr ||
        h->d_coeff_all == nullptr)
        return cudaErrorInvalidValue;
    const int H = h->hidden;
    cudaError_t e = cudaSuccess;
    for (int j = 0; j < n_gpu; ++j) {
        e = cudaMemcpyAsync(
            h->d_rows_all + static_cast<int64_t>(gpu_k[j]) * H,
            h->d_sub_ypart + static_cast<int64_t>(j) * H, sizeof(__half) * H,
            cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return e;
    }
    if (n_cpu > 0) {
        if (h_cpu_rows == nullptr) return cudaErrorInvalidValue;
        for (int j = 0; j < n_cpu; ++j) {
            e = cudaMemcpyAsync(
                h->d_rows_all + static_cast<int64_t>(cpu_k[j]) * H,
                h_cpu_rows + static_cast<int64_t>(j) * H, sizeof(__half) * H,
                cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return e;
        }
    }
    for (int s = 0; s < k; ++s) h->h_coeff_all[s] = pl[s].coeff;
    e = cudaMemcpyAsync(h->d_coeff_all, h->h_coeff_all,
                        sizeof(float) * k, cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;
    return moe::kernels::RunMoeOrderedWeightedSum(stream, h->d_rows_all,
                                                  h->d_coeff_all, k, H,
                                                  d_routed);
}

} // namespace

namespace {
// silu(g) = g / (1 + expf(-g)) for every f16 bit pattern, with the DEVICE expf.
__global__ void glm_swiglu_silu_table_kernel(float *out, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint16_t bits = static_cast<uint16_t>(i);
    const float g = __half2float(__ushort_as_half(bits));
    out[i] = g / (1.0f + expf(-g));
}
// Pinned host copy; a pure function of the device's expf, so one per process.
float *g_glm_silu_table = nullptr;
} // namespace

bool GlmFlashEnsureSiluTable(std::string *error)
{
    if (g_glm_silu_table != nullptr) return true;
    constexpr int kN = 65536;
    float *d_table = nullptr;
    if (cudaMalloc(reinterpret_cast<void **>(&d_table), sizeof(float) * kN) !=
        cudaSuccess) {
        if (error != nullptr) *error = "silu table device alloc failed";
        return false;
    }
    glm_swiglu_silu_table_kernel<<<kN / 256, 256>>>(d_table, kN);
    float *h_table = nullptr;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void **>(&h_table), sizeof(float) * kN,
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaMemcpy(h_table, d_table, sizeof(float) * kN,
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        if (h_table != nullptr) cudaFreeHost(h_table);
        cudaFree(d_table);
        if (error != nullptr)
            *error = std::string("silu table build failed: ") +
                     cudaGetErrorString(cudaGetLastError());
        return false;
    }
    cudaFree(d_table);
    g_glm_silu_table = h_table;
    return true;
}

float GlmFlashHostSwiGLU(float g, float u, float limit)
{
    if (limit > 0.0f) {
        g = std::fmin(g, limit);
        u = std::fmax(std::fmin(u, limit), -limit);
    }
    if (limit <= 0.0f && g_glm_silu_table != nullptr) {
        // The caller passes an f16-rounded gate value, so the bit pattern is
        // the table index; the multiply is the device's f32 product.
        const uint16_t bits = cpu::moe::HalfBitsFromFloat(g);
        return g_glm_silu_table[bits] * u;
    }
    // Fallback (no table built, or a clamped limit): the device kernel's form.
    return (g / (1.0f + std::exp(-g))) * u;
}

cpu::moe::RoutedMoeSpec GlmFlashHybridSpec(const FlashTopology &top)
{
    cpu::moe::RoutedMoeSpec spec;
    spec.shape.in = top.hidden;
    spec.shape.inter = top.moe_intermediate;
    spec.shape.out = top.hidden;
    spec.shape.act = cpu::moe::Activation::kSiluGated;
    // The production batched chain (moe_gemv_swiglu_batch_kernel) applies no
    // clamp; keep the hybrid in the same numeric class (limit 0 = no clamp).
    spec.shape.swiglu_limit = 0.0f;
    // Its silu is the division form, not the default multiply-by-reciprocal,
    // and the table is built with the device expf: with the gate's f16 bit
    // pattern as index the host activation is bit-identical to the batched
    // device kernel (no per-layer GPU round trip).
    spec.shape.gated_act_host = &GlmFlashHostSwiGLU;
    // The host dot replicates GemvDotRow exactly (RowDotShuffle) at the KP the
    // device picks for this geometry. Together with the activation table this
    // makes the host placement bit-identical to the device chain (tested: the
    // tolerance-class vector dot moved Feynman's FSI answer, so fast_dot is
    // deliberately off).
    spec.shape.fast_dot = false;
    spec.shape.shuffle_dot = true;
    spec.shape.shuffle_kp_up =
        cpu::moe::BatchGemvKp(top.hidden, static_cast<std::int64_t>(top.top_k) *
                                               2 * top.moe_intermediate);
    spec.shape.shuffle_kp_down =
        cpu::moe::BatchGemvKp(top.moe_intermediate,
                              static_cast<std::int64_t>(top.top_k) * top.hidden);
    spec.shape.down_f32_rows = false;
    spec.shape.relu2_clamp = 0.0f;
    spec.topk = top.top_k;
    spec.experts_per_layer = top.num_experts;
    spec.gated_act = &GlmSeamGatedAct;
    spec.ungated_act = nullptr;
    spec.weighted_sum = &GlmSeamWeightedSum;
    spec.weighted_sum_f32 = nullptr;
    // The GPU-resident subset, the join and the host activation all run the
    // family's own device arithmetic (user pointer set when the hybrid context
    // is built): the hybrid placement is bit-identical to the device chain.
    spec.gpu_subset_rows = &GlmFlashSubsetRows;
    spec.gpu_ordered_join = &GlmFlashOrderedJoin;
    spec.gpu_ordered_join_user = nullptr;
    return spec;
}

bool GlmFlashResolvePlacement(void *user, int layer, int id,
                              cpu::moe::Placement *out)
{
    const auto *geo = static_cast<const GlmFlashPlacementCtx *>(user);
    if (geo == nullptr || geo->store == nullptr || out == nullptr) return false;
    const moe::MoEExpertStore &store = *geo->store;
    if (geo->hidden <= 0 || geo->moe_inter <= 0 || geo->num_experts <= 0 ||
        (geo->hidden % 16) != 0 || (geo->moe_inter % 16) != 0)
        return false;
    if (layer < 0 || layer >= store.num_layers ||
        static_cast<size_t>(layer) >= store.records.size() ||
        static_cast<size_t>(layer) >= store.h_slabs.size() ||
        store.h_slabs[static_cast<size_t>(layer)] == nullptr)
        return false;
    if (id < 0 || id >= geo->num_experts) return false;
    const auto &recs = store.records[static_cast<size_t>(layer)];
    if (static_cast<size_t>(id) >= recs.size()) return false;
    const auto &r = recs[static_cast<size_t>(id)];
    const int64_t H = geo->hidden;
    const int64_t I = geo->moe_inter;
    const int64_t hi_pack = I * H / 2;
    const int64_t hi_scale = I * H / 16;
    const int64_t dn_pack = H * I / 2;
    const int64_t dn_scale = H * I / 16;
    if (r.w1_bytes != hi_pack || r.w3_bytes != hi_pack ||
        r.w2_bytes != dn_pack || r.s1_bytes != hi_scale ||
        r.s3_bytes != hi_scale || r.s2_bytes != dn_scale)
        return false;
    const uint8_t *slab = store.h_slabs[static_cast<size_t>(layer)];
    // Converter suffix map: gate_proj -> w1, down_proj -> w2, up_proj -> w3.
    out->view.gate = {slab + r.slab_w1_off, slab + r.slab_s1_off, r.gs1,
                      static_cast<int>(I), static_cast<int>(H)};
    out->view.up = {slab + r.slab_w3_off, slab + r.slab_s3_off, r.gs3,
                    static_cast<int>(I), static_cast<int>(H)};
    out->view.down = {slab + r.slab_w2_off, slab + r.slab_s2_off, r.gs2,
                      static_cast<int>(H), static_cast<int>(I)};
    out->view.bytes = r.w1_bytes + r.w2_bytes + r.w3_bytes + r.s1_bytes +
                      r.s2_bytes + r.s3_bytes;
    out->on_device = false;
    out->device_slot = -1;
    out->device = cpu::moe::DeviceView{};
    // Device residency: an expert that already sits in a device slot runs on
    // the GPU with the slot's fused layout [w1=gate|w3=up|w2=down] packed and
    // [s1|s3|s2] scales (EnsureMoEExpertResident's staging order).
    if (geo->cache != nullptr) {
        const int flat = layer * geo->num_experts + id;
        const int slot = geo->cache->Lookup(flat);
        if (slot >= 0) {
            const uint8_t *pack = geo->cache->d_pack +
                                  static_cast<int64_t>(slot) *
                                      geo->cache->pack_stride;
            const uint8_t *scale = geo->cache->d_scale +
                                   static_cast<int64_t>(slot) *
                                       geo->cache->scale_stride;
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

int GlmFlashPickStageExpert(const int *ids, const int *resident, int K,
                            int layer, int num_experts, bool cache_full,
                            std::uint32_t *seen, std::size_t seen_size)
{
    if (ids == nullptr || resident == nullptr || K <= 0 || layer < 0 ||
        num_experts <= 0 || seen == nullptr)
        return -1;
    int best_flat = -1;
    std::uint32_t best_count = 0;
    for (int k = 0; k < K; ++k) {
        const int id = ids[k];
        if (id < 0 || id >= num_experts) continue;
        const std::size_t flat =
            static_cast<std::size_t>(layer) * static_cast<std::size_t>(num_experts) +
            static_cast<std::size_t>(id);
        if (flat >= seen_size) continue;
        const std::uint32_t count = ++seen[flat];
        if (cache_full || resident[k]) continue;
        // A repeat miss (routed at least twice) is the popularity signal; the
        // first encounter of an expert is never worth a device slot.
        if (count >= 2 && count > best_count) {
            best_count = count;
            best_flat = static_cast<int>(flat);
        }
    }
    return best_flat;
}

GlmFlashHybrid *CreateGlmFlashHybrid(const FlashPinnedWeights &pw,
                                     const moe::MoEExpertStore &store,
                                     gpu::ExpertDeviceCache *cache,
                                     std::string *why)
{
    const FlashTopology &t = pw.top;
    auto reason = [&](const char *r) {
        if (why != nullptr) *why = r;
    };
    const hybrid::Mode mode = hybrid::ParseMode(std::getenv("LSX_CPU_MOE"));
    const exec::ExecPlan &plan = exec::ActiveExecPlan();
    bool slabs = t.hidden > 0 && t.moe_intermediate > 0 && t.top_k > 0 &&
                 t.top_k <= 16 && t.num_experts > 0 &&
                 (t.hidden % 16) == 0 && (t.moe_intermediate % 16) == 0 &&
                 store.num_layers > 0 && store.num_experts == t.num_experts &&
                 store.records.size() ==
                     static_cast<size_t>(store.num_layers) &&
                 store.h_slabs.size() == static_cast<size_t>(store.num_layers);
    if (slabs) {
        for (int l = 0; l < store.num_layers; ++l)
            if (store.h_slabs[static_cast<size_t>(l)] == nullptr) {
                slabs = false;
                break;
            }
    }
    if (!slabs) {
        reason("host expert store is not slab-backed pinned memory");
        return nullptr;
    }
    if (mode == hybrid::Mode::kOff) {
        reason("LSX_CPU_MOE=off");
        return nullptr;
    }
    if (mode == hybrid::Mode::kAllGpu) {
        reason("LSX_CPU_MOE=all-gpu");
        return nullptr;
    }
    if (!hybrid::ShouldStartHybrid(mode, /*auto_host_experts=*/true,
                                   plan.cpu_avx512_expert_gemv)) {
        reason("host has no AVX-512 expert path");
        return nullptr;
    }
    auto *h = new GlmFlashHybrid();
    h->spec = GlmFlashHybridSpec(t);
    h->spec.gpu_ordered_join_user = h;
    h->hidden = t.hidden;
    h->moe_inter = t.moe_intermediate;
    h->placement.store = &store;
    h->placement.hidden = t.hidden;
    h->placement.moe_inter = t.moe_intermediate;
    h->placement.num_experts = t.num_experts;
    h->placement.cache = nullptr;
    h->cache = nullptr;
    if (cache != nullptr && cache->slots > 0 && cache->d_pack != nullptr &&
        cache->h_slot_of != nullptr &&
        cache->total_experts ==
            store.num_layers * t.num_experts) {
        h->placement.cache = cache;
        h->cache = cache;
        h->seen.assign(static_cast<size_t>(store.num_layers) *
                           static_cast<size_t>(t.num_experts),
                       0u);
    }
    std::string err;
    if (!GlmFlashEnsureSiluTable(&err)) {
        if (why != nullptr) *why = err;
        delete h;
        return nullptr;
    }
    if (!cpu::moe::InitHybridContext(&h->ctx, plan.cpu_threads_default, t.top_k,
                                     h->spec, &err)) {
        if (why != nullptr)
            *why = err.empty() ? "hybrid context init failed" : err;
        delete h;
        return nullptr;
    }
    cpu::moe::SetHybridCpuBudget(h->ctx, -1);
    cpu::moe::SetHybridMode(h->ctx, false, mode == hybrid::Mode::kAllCpu);
    h->all_cpu = mode == hybrid::Mode::kAllCpu;
    auto fail = [&](const char *r) {
        if (why != nullptr) *why = r;
        FreeGlmFlashHybrid(h);
        return static_cast<GlmFlashHybrid *>(nullptr);
    };
    if (cudaHostAlloc(reinterpret_cast<void **>(&h->h_slots),
                      static_cast<size_t>(t.top_k) *
                          sizeof(moe::MoERoutedSlot),
                      cudaHostAllocDefault) != cudaSuccess)
        return fail("hybrid router-slot pin failed");
    if (cudaHostAlloc(reinterpret_cast<void **>(&h->h_x),
                      static_cast<size_t>(t.hidden) * sizeof(__half),
                      cudaHostAllocDefault) != cudaSuccess)
        return fail("hybrid activation pin failed");
    if (cudaStreamCreateWithFlags(&h->copy_stream, cudaStreamNonBlocking) !=
        cudaSuccess)
        return fail("hybrid copy stream failed");
    if (cudaEventCreateWithFlags(&h->router_done, cudaEventDisableTiming) !=
            cudaSuccess ||
        cudaEventCreateWithFlags(&h->copy_done, cudaEventDisableTiming) !=
            cudaSuccess)
        return fail("hybrid event failed");
    if (h->cache != nullptr) {
        if (cudaStreamCreateWithFlags(&h->stage_stream,
                                      cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&h->stage_ev, cudaEventDisableTiming) !=
                cudaSuccess)
            return fail("hybrid staging stream failed");
    }
    if (cudaHostAlloc(reinterpret_cast<void **>(&h->h_gv_tbl),
                      sizeof(moe::MoEGvSlotDev) * static_cast<size_t>(t.top_k),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&h->d_gv_tbl),
                   sizeof(moe::MoEGvSlotDev) * static_cast<size_t>(t.top_k)) !=
            cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&h->d_rows_all),
                   sizeof(__half) * static_cast<size_t>(t.top_k) *
                       static_cast<size_t>(t.hidden)) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void **>(&h->h_coeff_all),
                      sizeof(float) * static_cast<size_t>(t.top_k),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&h->d_coeff_all),
                   sizeof(float) * static_cast<size_t>(t.top_k)) !=
            cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&h->d_sub_ygu),
                   sizeof(__half) * static_cast<size_t>(t.top_k) * 2 *
                       static_cast<size_t>(t.moe_intermediate)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&h->d_sub_hbuf),
                   sizeof(__half) * static_cast<size_t>(t.top_k) *
                       static_cast<size_t>(t.moe_intermediate)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&h->d_sub_ypart),
                   sizeof(__half) * static_cast<size_t>(t.top_k) *
                       static_cast<size_t>(t.hidden)) != cudaSuccess)
        return fail("hybrid subset scratch alloc failed");
    return h;
}

void FreeGlmFlashHybrid(GlmFlashHybrid *h)
{
    if (h == nullptr) return;
    if (h->ctx != nullptr) cpu::moe::FreeHybridContext(h->ctx);
    if (h->h_slots != nullptr) cudaFreeHost(h->h_slots);
    if (h->h_x != nullptr) cudaFreeHost(h->h_x);
    if (h->copy_stream != nullptr) cudaStreamDestroy(h->copy_stream);
    if (h->stage_stream != nullptr) cudaStreamDestroy(h->stage_stream);
    if (h->router_done != nullptr) cudaEventDestroy(h->router_done);
    if (h->copy_done != nullptr) cudaEventDestroy(h->copy_done);
    if (h->stage_ev != nullptr) cudaEventDestroy(h->stage_ev);
    if (h->h_gv_tbl != nullptr) cudaFreeHost(h->h_gv_tbl);
    if (h->d_gv_tbl != nullptr) cudaFree(h->d_gv_tbl);
    if (h->d_rows_all != nullptr) cudaFree(h->d_rows_all);
    if (h->h_coeff_all != nullptr) cudaFreeHost(h->h_coeff_all);
    if (h->d_coeff_all != nullptr) cudaFree(h->d_coeff_all);
    if (h->d_sub_ygu != nullptr) cudaFree(h->d_sub_ygu);
    if (h->d_sub_hbuf != nullptr) cudaFree(h->d_sub_hbuf);
    if (h->d_sub_ypart != nullptr) cudaFree(h->d_sub_ypart);
    delete h;
}

// ── Generation driver ─────────────────────────────────────────────────────
// Full GLM-5.3-Flash decode pipeline. Production order per step:
//   embed -> hc expand (FP32 state x4) -> per layer
//     hc_pre(attn) -> [KDA|DSA attention] -> hc_post -> hc_pre(ffn) ->
//     MoE|dense MLP -> hc_post -> hc_head -> final norm -> lm_head.

namespace {
// Decode arena: constant, a function of the frozen geometry only (see the
// layout carve below, which this must match). Split out so the session-scratch
// plan can report it without allocating.
size_t GlmFlashArenaBytes()
{
    const int H = frozen::kHidden;
    const int hc = frozen::kHcCount;
    const int HCH = H * hc;
    const int I = frozen::kMoeIntermediate;
    const int K = frozen::kTopK;
    const int V = frozen::kVocab;
    size_t half_elems = 0;
    half_elems += H;                       // d_act
    half_elems += (size_t)2 * HCH;         // d_state (FP32? no: kept FP32 separately)
    half_elems += H;                       // d_single (hc pre out)
    half_elems += H;                       // d_act2 (module out f16)
    half_elems += frozen::kQLora;          // d_qr
    half_elems += frozen::kHeads * frozen::kQkHeadDim;  // d_q
    half_elems += frozen::kKvLora;         // d_kvc
    half_elems += frozen::kHeads * 2 * frozen::kQkHeadDim;  // d_kvb
    half_elems += frozen::kHeads * frozen::kQkHeadDim;  // d_attn
    half_elems += 2 * KD_TOTAL;            // kda q/k raw
    half_elems += 2 * KD_TOTAL;            // kda v + qc
    half_elems += 2 * KD_TOTAL;            // kc + vc
    half_elems += frozen::kHeads;          // d_b
    half_elems += 3 * KD_TOTAL;            // d_f + d_g + d_gated
    half_elems += KD_TOTAL;                // d_attn kda
    half_elems += 128;                     // f/g mid
    half_elems += 3 * I;                   // moe yg/yu/y2
    half_elems += 3 * I;                   // shared yg/yu/y2 + dense reuse
    constexpr int kYMax = frozen::kMoeIntermediate > frozen::kDenseIntermediate
                              ? frozen::kMoeIntermediate
                              : frozen::kDenseIntermediate;
    half_elems += 3 * kYMax - 3 * I;       // dense-MLP headroom for yg/yu/y2
    half_elems += (size_t)K * 2 * I;       // d_batch_ygu
    half_elems += (size_t)K * I;           // d_batch_hbuf
    half_elems += (size_t)K * H;           // d_batch_ypart
    size_t float_elems = HCH;              // d_state FP32 [hc*H]
    float_elems += H;                      // d_module_f32 (hc_post input)
    float_elems += (2 + hc) * hc;          // hc post/comb/pre scratch
    float_elems += 64;                     // misc
    float_elems += V;                      // logits
    float_elems += H;                      // moe acc
    const size_t half_bytes = (half_elems * 2 + 255) & ~size_t(255);
    const size_t float_bytes = (float_elems * 4 + 255) & ~size_t(255);
    return half_bytes + float_bytes + 4096;
}
}  // namespace

FlashSessionScratch GlmFlashSessionScratchBytes(int64_t max_ctx)
{
    FlashSessionScratch s;
    s.embed = static_cast<int64_t>(frozen::kVocab) * frozen::kHidden *
              static_cast<int64_t>(sizeof(__half));
    s.kda = static_cast<int64_t>(frozen::kKdaLayerCount) * FlashKdaLayerBytes();
    if (max_ctx > 0) {
        s.dsa_kv = static_cast<int64_t>(frozen::kDsaLayerCount) * 2 * max_ctx *
                   frozen::kHeads * frozen::kQkHeadDim *
                   static_cast<int64_t>(sizeof(__half));
        s.indexer = static_cast<int64_t>(frozen::kDsaLayerCount) *
                    FlashIndexerStateBytes(max_ctx);
    }
    s.arena = static_cast<int64_t>(GlmFlashArenaBytes());
    return s;
}

namespace {

// Test instrument for the real-weight DSA oracle (see OPEN_TASKS §U):
// LSX_FLASH_DSA_DUMP=<file> writes the first sparse step of the first DSA
// layer - the query token's hidden state, its q_a residual, the indexer's
// per-position keys/gates, the pooled keys, the scores, and the selected
// indices - as one binary blob. A host replica over the SOURCE shards then
// reproduces the selection without the device. Off by default; the copy is
// stream-ordered and synchronised, so a session without the env var pays
// nothing.
struct FlashDsaDumpHeader {
    char magic[8];        // "GLMDSA1"
    int32_t slot;         // position of the query token
    int32_t visible;      // positions visible to it (slot + 1)
    int32_t n_pools;      // completed pools scored
    int32_t hidden;
    int32_t q_lora;
    int32_t heads;        // indexer heads
    int32_t dim;          // indexer head dim
    int32_t kpool;
    int32_t topk;
    int32_t sel_count;
};

bool DumpFlashIndexerState(cudaStream_t stream, const char *path,
                           FlashIndexerState &st, const __half *d_x,
                           const __half *d_q_resid, int64_t slot)
{
    if (st.n_pools <= 0 || slot < 0 || slot >= st.capacity_ctx) return false;
    const int visible = static_cast<int>(slot) + 1;
    const int n_pools = static_cast<int>(st.n_pools);
    FlashDsaDumpHeader h{};
    std::memcpy(h.magic, "GLMDSA1", 7);
    h.slot = static_cast<int32_t>(slot);
    h.visible = visible;
    h.n_pools = n_pools;
    h.hidden = frozen::kHidden;
    h.q_lora = frozen::kQLora;
    h.heads = kIdxHeads;
    h.dim = kIdxDim;
    h.kpool = kIdxKpool;
    h.topk = kIdxTopk;
    int32_t sel_count = -1;
    if (cudaMemcpyAsync(&sel_count, st.d_sel_count, sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess)
        return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    h.sel_count = sel_count;

    std::FILE *f = std::fopen(path, "wb");
    if (!f) return false;
    bool ok = std::fwrite(&h, sizeof(h), 1, f) == 1;
    auto write_dev = [&](const void *src, size_t bytes) {
        if (!ok) return;
        std::vector<uint8_t> buf(bytes);
        if (cudaMemcpyAsync(buf.data(), src, bytes, cudaMemcpyDeviceToHost,
                            stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            ok = false;
            return;
        }
        ok = std::fwrite(buf.data(), bytes, 1, f) == 1;
    };
    write_dev(d_x, static_cast<size_t>(h.hidden) * sizeof(__half));
    write_dev(d_q_resid, static_cast<size_t>(h.q_lora) * sizeof(__half));
    write_dev(st.d_k, static_cast<size_t>(visible) * h.dim * sizeof(__half));
    write_dev(st.d_gate, static_cast<size_t>(visible) * h.dim * sizeof(__half));
    write_dev(st.d_pool, static_cast<size_t>(n_pools) * h.dim * sizeof(float));
    write_dev(st.d_scores, static_cast<size_t>(n_pools) * sizeof(float));
    write_dev(st.d_sel, static_cast<size_t>(h.topk + h.kpool) * sizeof(int32_t));
    std::fclose(f);
    return ok;
}

}  // namespace

cudaError_t RunGlmFlashGeneration(
    cudaStream_t stream, const FlashPinnedWeights &pw,
    lsxcommon::moe::MoEExpertStore &store, gpu::ExpertDeviceCache &cache,
    const std::vector<int32_t> &prompt, int max_new,
    const std::vector<int> &eos_ids, qwen::GenerationResult &result,
    sample::ISampler &sampler,
    const lsxcommon::GenerationStream *gs,
    GlmFlashHybrid *hybrid)
{
    result = qwen::GenerationResult{};
    if (hybrid != nullptr) {
        cpu::moe::HybridStats(hybrid->ctx).Reset();
        // Per-call deterministic device-cache state: a fresh residency map and
        // route-frequency table, so two Infer calls on one instance see the
        // same placement sequence and their logits are bit-identical (R1
        // determinism across repeats).
        if (hybrid->cache != nullptr) {
            if (hybrid->stage_stream != nullptr)
                cudaStreamSynchronize(hybrid->stage_stream);
            hybrid->cache->Reset();
            std::fill(hybrid->seen.begin(), hybrid->seen.end(), 0u);
            hybrid->stage_pending = false;
        }
    }
    using namespace frozen;
    const int H = kHidden;
    const int hc = kHcCount;
    const int HCH = H * hc;
    const int V = kVocab;
    const int E = kNumExperts;
    const int K = kTopK;
    const int I = kMoeIntermediate;
    const int SI = kMoeIntermediate;
    if (prompt.empty() || max_new <= 0 || pw.layers.empty()
        || !pw.d_embed_bf16 || !pw.d_head_bf16) {
        result.error_msg = "invalid glm flash generation inputs";
        return cudaErrorInvalidValue;
    }
    const bool trace_flash = std::getenv("LSX_TRACE_FLASH") != nullptr;
    const char *dsa_dump_path = std::getenv("LSX_FLASH_DSA_DUMP");
    // Position to dump: past index_topk by default, so the radix path (not the
    // whole-context branch) is what gets verified on real weights.
    static const int dsa_dump_slot = [] {
        const char *v = std::getenv("LSX_FLASH_DSA_DUMP_SLOT");
        const int n = v ? std::atoi(v) : 0;
        return n > 0 ? n : frozen::kIndexerTopk + 256;
    }();
    bool dsa_dumped = false;
    // A/B escape hatch: force the dense path above index_topk (the pre-sparsity
    // behaviour) so a measurement can compare sparse against dense.
    static const bool dsa_dense_forced = [] {
        const char *v = std::getenv("LSX_FLASH_DSA_DENSE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const int max_seq = static_cast<int>(prompt.size()) + max_new;
    // One line per call: which DSA policy this session runs, so an operator can
    // tell a sparse run from the forced-dense A/B without a debugger.
    {
        char note[256];
        std::snprintf(
            note, sizeof(note),
            "glm-moe-flash DSA: %s (index_topk %d, kpool %d); this session "
            "reaches %d positions, so the selection %s",
            dsa_dense_forced ? "dense forced (LSX_FLASH_DSA_DENSE)" : "sparse",
            kIdxTopk, kIdxKpool, max_seq,
            (!dsa_dense_forced && max_seq > kIdxTopk) ? "engages"
                                                      : "never engages");
        log::info(note);
    }

    // Session scratch, declared up front so the budget check below can see what
    // is already allocated. Nothing here is per-request state; the KV capsules
    // only grow, and the session zeroes them at the start of every call.
    static FlashEmbedCache embed_cache;          // FP16 embed table (constant)
    static std::vector<FlashKdaState> kda_states;  // 34 KDA layers (constant)
    static std::vector<__half *> dsa_kv_k, dsa_kv_v;
    static std::vector<FlashIndexerState> idx_states;
    static int64_t dsa_cap = 0;                  // DSA k/v + indexer capacity
    static void *arena = nullptr;
    static size_t arena_cap = 0;

    // Budget (OPEN_TASKS §U): the expert cache sized itself at Load from the
    // free memory it saw then, minus a FIXED reserve, while the DSA KV scales
    // with the context (0.69 MiB per position across 11 layers) and the embed
    // table alone is 1.27 GiB. Reserve this session's scratch before allocating
    // it and shrink the cache when the reserve will not cover it; failing here
    // would report "out of memory" from a cudaMalloc the operator cannot map
    // back to the planner.
    {
        const int64_t cap_needed = static_cast<int64_t>(max_seq) + 64;
        const FlashSessionScratch plan = GlmFlashSessionScratchBytes(cap_needed);
        const size_t arena_need = GlmFlashArenaBytes();
        int64_t need = 0;
        if (!embed_cache.data) need += plan.embed;
        if (kda_states.empty()) need += plan.kda;
        if (dsa_cap < cap_needed) need += plan.dsa_kv + plan.indexer;
        if (arena_cap < arena_need) need += static_cast<int64_t>(arena_need);
        size_t free_b = 0, total_b = 0;
        if (need > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t need_b = static_cast<size_t>(need);
            const size_t slack = size_t{256} << 20;  // allocator fragmentation
            const size_t have = free_b > slack ? free_b - slack : 0;
            if (have < need_b) {
                std::string why;
                const int before = cache.slots;
                if (!moe::EnsureMoEExpertCacheHeadroom(store, cache,
                                                       need_b - have, why)) {
                    log::warn("glm-moe-flash: session scratch needs " +
                              std::to_string(need_b >> 20) + " MiB, free " +
                              std::to_string(have >> 20) +
                              " MiB, and the expert cache cannot shrink: " +
                              why);
                } else {
                    log::info("glm-moe-flash: reserved session scratch " +
                              std::to_string(need_b >> 20) + " MiB at cap " +
                              std::to_string(cap_needed) + "; expert cache " +
                              std::to_string(before) + " -> " +
                              std::to_string(cache.slots) + " slots");
                }
            }
        }
    }

    // Persistent FP16 embed table (dequant once per weight lifetime). Keyed by
    // the weight epoch, not just V*H: a second GLM instance with the same
    // geometry must not inherit the first one's embedding rows (audit X9).
    {
        const cudaError_t ee = embed_cache.Ensure(
            stream,
            reinterpret_cast<const __nv_bfloat16 *>(pw.d_embed_bf16),
            static_cast<int64_t>(V) * H, lsx_tc::LsxTcWeightEpoch());
        if (ee != cudaSuccess) return ee;
    }
    __half *d_embed_h = embed_cache.data;

    // Per-layer KDA state (allocated once, static etalon style).
    if (kda_states.empty()) {
        kda_states.resize(static_cast<size_t>(kKdaLayerCount));
        for (auto &st : kda_states)
            if (FlashKdaStateAlloc(st, max_seq + 64) != cudaSuccess)
                return cudaGetLastError();
    }
    // DSA KV caches: [dsa_layer][cap * heads * 256] x2 + the per-layer indexer
    // state (token keys, pool gates, pooled keys, selection scratch).
    if (dsa_cap < max_seq + 64) {
        for (auto *p : dsa_kv_k) cudaFree(p);
        for (auto *p : dsa_kv_v) cudaFree(p);
        dsa_kv_k.clear();
        dsa_kv_v.clear();
        for (auto &st : idx_states) FlashIndexerStateFree(st);
        idx_states.clear();
        dsa_cap = max_seq + 64;
        const size_t bytes = static_cast<size_t>(dsa_cap) * kHeads
                           * kQkHeadDim * sizeof(__half);
        for (int i = 0; i < kDsaLayerCount; ++i) {
            __half *a = nullptr, *b = nullptr;
            if (cudaMalloc(&a, bytes) != cudaSuccess
                || cudaMalloc(&b, bytes) != cudaSuccess)
                return cudaGetLastError();
            dsa_kv_k.push_back(a);
            dsa_kv_v.push_back(b);
            FlashIndexerState st;
            if (FlashIndexerStateAlloc(st, dsa_cap) != cudaSuccess)
                return cudaGetLastError();
            idx_states.push_back(st);
        }
    }

    // Arena (layout carved below; GlmFlashArenaBytes() is the same total).
    size_t half_elems = 0;
    half_elems += H;                       // d_act
    half_elems += (size_t)2 * HCH;         // d_state (FP32? no: kept FP32 separately)
    half_elems += H;                       // d_single (hc pre out)
    half_elems += H;                       // d_act2 (module out f16)
    half_elems += kQLora;                  // d_qr
    half_elems += kHeads * kQkHeadDim;     // d_q
    half_elems += kKvLora;                 // d_kvc
    half_elems += kHeads * 2 * kQkHeadDim; // d_kvb
    half_elems += kHeads * kQkHeadDim;     // d_attn
    half_elems += 2 * KD_TOTAL;            // kda q/k raw
    half_elems += 2 * KD_TOTAL;            // kda v + qc
    half_elems += 2 * KD_TOTAL;            // kc + vc
    half_elems += kHeads;                  // d_b
    half_elems += 3 * KD_TOTAL;            // d_f + d_g + d_gated
    half_elems += KD_TOTAL;                // d_attn kda
    half_elems += 128;                     // f/g mid
    half_elems += 3 * I;                   // moe yg/yu/y2
    half_elems += 3 * I;                   // shared yg/yu/y2 + dense reuse
    // Dense-MLP layers (0-2) reuse d_yg/d_yu with kDenseIntermediate (12288)
    // rows — the slots must fit the largest of the two, or the dense GEMMs
    // stomp d_sy and the FP32 state region beyond.
    constexpr int kYMax = kMoeIntermediate > kDenseIntermediate
                              ? kMoeIntermediate
                              : kDenseIntermediate;
    half_elems += 3 * kYMax - 3 * I;       // dense-MLP headroom for yg/yu/y2
    // Batched routed-FFN scratch: slot-major [K*2I] gate/up, [K*I] swiglu,
    // [K*H] down partials (see RunFlashRoutedFFN batch branch).
    half_elems += (size_t) K * 2 * I;      // d_batch_ygu
    half_elems += (size_t) K * I;          // d_batch_hbuf
    half_elems += (size_t) K * H;          // d_batch_ypart
    size_t float_elems = HCH;              // d_state FP32 [hc*H]
    float_elems += H;                      // d_module_f32 (hc_post input)
    float_elems += (2 + hc) * hc;          // hc post/comb/pre scratch
    float_elems += 64;                     // misc
    float_elems += V;                      // logits
    float_elems += H;                      // moe acc
    const size_t half_bytes = (half_elems * 2 + 255) & ~size_t(255);
    const size_t float_bytes = (float_elems * 4 + 255) & ~size_t(255);
    // The plan reports GlmFlashArenaBytes(); the carve below recomputes the
    // same total. Allocate the larger of the two, so a drift can never carve
    // past the block it allocated.
    const size_t carve_need = half_bytes + float_bytes + 4096;
    const size_t plan_need = GlmFlashArenaBytes();
    if (carve_need != plan_need)
        log::warn("glm-moe-flash: arena carve and GlmFlashArenaBytes() disagree");
    const size_t need = carve_need > plan_need ? carve_need : plan_need;
    if (arena_cap < need) {
        if (arena) cudaFree(arena);
        if (cudaMalloc(&arena, need) != cudaSuccess)
            return cudaGetLastError();
        arena_cap = need;
    }
    __half *ph = static_cast<__half *>(arena);
    auto adv = [&](size_t elems) {
        __half *r = ph;
        ph += ((elems + 7) / 8) * 8;
        return r;
    };
    __half *d_act = adv(H);
    __half *d_single = adv(H);
    __half *d_act2 = adv(H);
    __half *d_qr = adv(kQLora);
    __half *d_q = adv(kHeads * kQkHeadDim);
    __half *d_kvc = adv(kKvLora);
    __half *d_kvb = adv(kHeads * 2 * kQkHeadDim);
    __half *d_attn = adv(kHeads * kQkHeadDim);
    __half *d_kda_q = adv(KD_TOTAL);
    __half *d_kda_k = adv(KD_TOTAL);
    __half *d_kda_v = adv(KD_TOTAL);
    __half *d_kda_qc = adv(KD_TOTAL);
    __half *d_kda_kc = adv(KD_TOTAL);
    __half *d_kda_vc = adv(KD_TOTAL);
    __half *d_kda_b = adv(kHeads);
    __half *d_kda_f = adv(KD_TOTAL);
    __half *d_kda_g = adv(KD_TOTAL);
    __half *d_kda_gated = adv(KD_TOTAL);
    __half *d_kda_attn = adv(KD_TOTAL);
    __half *d_kda_mid = adv(128);
    __half *d_yg = adv(kYMax);
    __half *d_yu = adv(kYMax);
    __half *d_y2 = adv(kYMax);
    __half *d_sy = adv(kYMax);
    // Batched routed-FFN scratch (see RunFlashRoutedFFN). Slot-major layouts
    // consumed by moe::RunMoERoutedGemmVBatchCore.
    __half *d_batch_ygu = adv((size_t) K * 2 * I);
    __half *d_batch_hbuf = adv((size_t) K * I);
    __half *d_batch_ypart = adv((size_t) K * H);
    moe::MoEGvSlotDev *d_gemv_tbl = nullptr;
    float *pf = reinterpret_cast<float *>(static_cast<uint8_t *>(arena)
                                          + half_bytes);
    float *d_state = pf; pf += HCH;
    float *d_module_f = pf; pf += H;
    float *d_hc_scr = pf; pf += 1024;  // >= (kHcMix+1)*kHcTiles = 800
    float *d_logits = pf; pf += V;
    float *d_moe_acc = pf; pf += H;
    float *d_hc_post = pf; pf += hc;
    float *d_hc_comb = pf; pf += hc * hc;
    float *d_hc_pre = pf; pf += hc;
    float *d_maxv = pf; pf += 64;

    // KDA packed scratch: (8*KD + heads) halves then (heads + heads*dim)
    // floats (contract of RunFlashKdaDecode).
    static __half *d_kda_scratch = nullptr;
    if (!d_kda_scratch) {
        const size_t half_cnt = static_cast<size_t>(9) * KD_TOTAL + kHeads;
        const size_t flt_cnt = static_cast<size_t>(2) * KD_TOTAL + kHeads;
        const size_t kda_bytes =
            half_cnt * 2 + ((flt_cnt * 4 + 255) & ~size_t(255));
        if (cudaMalloc(&d_kda_scratch, kda_bytes) != cudaSuccess)
            return cudaGetLastError();
    }

    int32_t *d_argmax = nullptr, *d_tokens = nullptr, *d_ids = nullptr;
    int32_t *h_ids_pinned = nullptr;
    cudaMallocHost(&h_ids_pinned, 4);
    if (cudaMalloc(&d_argmax, 4) != cudaSuccess
        || cudaMalloc(&d_tokens, sizeof(int32_t) * max_new) != cudaSuccess
        || cudaMalloc(&d_ids, 4) != cudaSuccess)
        return cudaGetLastError();
    moe::MoERoutedSlot *d_slots = nullptr;
    if (cudaMalloc(&d_slots, sizeof(moe::MoERoutedSlot) * K)
        != cudaSuccess) return cudaGetLastError();
    if (cudaMalloc(&d_gemv_tbl, sizeof(moe::MoEGvSlotDev) * K)
        != cudaSuccess) return cudaGetLastError();

    // Dual-stream expert staging: a dedicated H2D stream overlaps miss
    // uploads with the compute stream; per-expert copy events fence each
    // GEMM chain, per-slot events fence evictions (see RunFlashRoutedFFN).
    // Perf knob: narrow-bus GPUs keep single-stream staging (the overlap
    // cannot pay for the extra sync on low-bandwidth links).
    cudaStream_t h2d_stream = nullptr;
    cudaEvent_t copy_ev[16] = {};
    std::vector<cudaEvent_t> slot_free_ev;
    const bool dual_stream =
        lsx_nvfp4::LsxDualStreamStaging() &&
        cudaStreamCreateWithFlags(&h2d_stream, cudaStreamNonBlocking) ==
            cudaSuccess;
    if (!dual_stream) h2d_stream = nullptr;
    for (int k = 0; k < 16; ++k) {
        if (cudaEventCreateWithFlags(&copy_ev[k], cudaEventDisableTiming)
            != cudaSuccess) return cudaGetLastError();
    }
    slot_free_ev.resize(static_cast<size_t>(cache.slots), nullptr);
    for (int s = 0; s < cache.slots; ++s) {
        if (cudaEventCreateWithFlags(&slot_free_ev[static_cast<size_t>(s)],
                                     cudaEventDisableTiming)
            != cudaSuccess) return cudaGetLastError();
    }

    {
        const int dbg = trace_flash ? 1 : 0;
        flash_dbg_on_host = dbg != 0;
        cudaMemcpyToSymbolAsync(flash_dbg_on, &dbg, 4, 0,
                                cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
    }

    // KDA state + conv history zeroing (fresh session). Stale conv history
    // from a previous call would poison the depthwise conv windows.
    for (auto &st : kda_states) {
        cudaMemsetAsync(st.d_state, 0,
                        static_cast<size_t>(64 * 128 * 128) * 4, stream);
        cudaMemsetAsync(st.d_conv_hist, 0,
                        static_cast<size_t>(3 * (kConvKernel - 1)
                                            * 64 * kHeadDim) * 2, stream);
    }
    // Indexer bookkeeping is per session: pool counters restart and the
    // selection scratch is invalidated (the KV zeroing below covers the keys).
    for (auto &st : idx_states) st.n_pools = 0;
    // DSA KV caches: stale rows from a previous call would leak into the
    // next session (slot 0 reused). Zero once per call.
    for (int i = 0; i < kDsaLayerCount; ++i) {
        cudaMemsetAsync(dsa_kv_k[i], 0,
                        static_cast<size_t>(dsa_cap) * kHeads * kQkHeadDim
                            * sizeof(__half),
                        stream);
        cudaMemsetAsync(dsa_kv_v[i], 0,
                        static_cast<size_t>(dsa_cap) * kHeads * kQkHeadDim
                            * sizeof(__half),
                        stream);
    }

    const int prompt_steps = static_cast<int>(prompt.size());
    const int total_steps = prompt_steps + max_new - 1;
    int32_t cur = prompt[0];
    int generated = 0;
    cudaError_t step_err = cudaSuccess;
    cudaEvent_t t_start = nullptr, t_ttft = nullptr, t_stop = nullptr;
    cudaEventCreate(&t_start);
    cudaEventCreate(&t_ttft);
    cudaEventCreate(&t_stop);
    if (t_start) cudaEventRecord(t_start, stream);

    for (int step = 0; step < total_steps; ++step) {
        const int kv_pos = step;  // 1 token/step for both KDA and DSA
        h_ids_pinned[0] = cur;
        if (trace_flash)
            FlashDbg("[step] step=%d cur=%d\n", step, cur);
        cudaMemcpyAsync(d_ids, h_ids_pinned, 4, cudaMemcpyHostToDevice,
                        stream);
        // Decode-loop contract: the token id feeds the very first kernel of
        // the step; a synchronous staging copy keeps the pinned cell stable
        // across steps (async H2D from a reused pinned slot races with the
        // host's next-step overwrite).
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            result.error_msg = "id upload sync";
            step_err = cudaGetLastError();
            break;
        }
        // Order this step's kernels after any staged expert copies still in
        // flight from the previous token (a completed event costs ~nothing).
        if (hybrid != nullptr && hybrid->stage_pending &&
            hybrid->stage_stream != nullptr) {
            if (cudaStreamWaitEvent(stream, hybrid->stage_ev, 0) !=
                cudaSuccess) {
                result.error_msg = "stage wait";
                step_err = cudaGetLastError();
                break;
            }
            hybrid->stage_pending = false;
        }
        cudaError_t e;
        // Embed + expand to hc state.
        flash_embed_row_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
            d_embed_h, d_ids, d_act, H);
        if ((e = cudaGetLastError()) != cudaSuccess)
            { result.error_msg = "embed"; break; }
        gpu::run_expand_hc(stream, d_act, d_state);

        for (int l = 0; l < kLayers; ++l) {
            const FlashLayerWeights &lw = pw.layers[l];
            const bool is_kda = IsKdaLayer(l);
            if (trace_flash) {
                static std::vector<float> hs;
                hs.resize(HCH);
                cudaMemcpyAsync(hs.data(), d_state, sizeof(float) * HCH,
                                cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                float s0 = hs[0], sm = 0;
                int nan = 0;
                for (float v : hs) {
                    if (std::isnan(v)) ++nan;
                    sm += v;
                }
                FlashDbg("[stage] pre-l=%d moe=%d kda=%d s0=%.6f "
                             "mean=%.6f nan=%d\n",
                             l, (int) lw.is_moe, (int) lw.is_kda, s0,
                             sm / HCH, nan);
            }
            const int dsa_idx = DsaIndex(l);
            const int kda_idx = KdaIndex(l);
            // ── attn hc_pre ──
            gpu::run_hc_pre(stream, d_state, lw.d_hc_attn_fn, lw.d_hc_attn_scale,
                       lw.d_hc_attn_base, d_single, d_hc_post, d_hc_comb,
                       d_hc_pre, d_hc_scr, 1e-5f);
            if ((e = cudaGetLastError()) != cudaSuccess)
                { result.error_msg = "hc_pre"; break; }
            // input norm (post_norm slot used as attn-input norm).
            flash_rmsnorm_weighted_kernel<<<1, 1024,
                                            1024 * sizeof(float), stream>>>(
                d_single, lw.d_input_norm, d_single, H, 1e-5f);
            if ((e = cudaGetLastError()) != cudaSuccess)
                { result.error_msg = "in norm"; break; }
            // ── attention branch ──
            if (is_kda) {
                // Packed scratch contract (alloc below).
                e = RunFlashKdaDecode(stream, kda_states[kda_idx], lw, H,
                                      kHeads, kHeadDim, kConvKernel,
                                      d_single, d_act2, d_kda_scratch);
                if (e != cudaSuccess) { result.error_msg = "kda"; break; }
            } else {
                __half *kk = dsa_kv_k[dsa_idx];
                __half *vv = dsa_kv_v[dsa_idx];
                e = RunFlashDsaDecode(stream, lw, H, kHeads, kQkHeadDim,
                                      kQLora, kKvLora, d_single, d_qr, d_q,
                                      d_kvc, nullptr, d_kvb, d_attn, d_act2,
                                      kk, vv, kv_pos, dsa_cap,
                                      &idx_states[static_cast<size_t>(dsa_idx)],
                                      dsa_dense_forced);
                if (e != cudaSuccess) { result.error_msg = "dsa"; break; }
                if (dsa_dump_path && !dsa_dumped && dsa_idx == 0
                    && kv_pos + 1 > kIdxTopk && kv_pos >= dsa_dump_slot) {
                    dsa_dumped = DumpFlashIndexerState(
                        stream, dsa_dump_path,
                        idx_states[static_cast<size_t>(dsa_idx)], d_single,
                        d_qr, kv_pos);
                    log::info(std::string("glm-moe-flash: DSA dump ") +
                              (dsa_dumped ? "written to " : "FAILED for ") +
                              dsa_dump_path);
                }
            }
            if (trace_flash) {
                FlashDbg("[attn] post-l=%d\n", l);
            }
            if (trace_flash) {
                std::vector<float> ha(H);
                cudaMemcpy(ha.data(), d_act2, sizeof(float) * H,
                           cudaMemcpyDeviceToHost);
                float hmean = 0;
                int nan = 0;
                for (float v : ha) {
                    if (std::isnan(v)) ++nan;
                    hmean += v;
                }
                FlashDbg("[attn-out] l=%d mean=%.6f nan=%d\n",
                             l, hmean / H, nan);
            }
            // ── attn hc_post (module out FP32) ──
            lsxcommon::kernels::F16ToF32Kernel<<<(H + 255) / 256, 256, 0, stream>>>(
                d_act2, d_module_f, H);
            gpu::run_hc_post(stream, d_module_f, d_state, d_hc_post, d_hc_comb,
                        d_state);
            if ((e = cudaGetLastError()) != cudaSuccess)
                { result.error_msg = "hc_post"; break; }
            if (flash_dbg_on_host) {
                flash_dbg_probe_kernel<<<1, 1, 0, stream>>>(d_state, 1, 2,
                                                            HCH);
                flash_dbg_probe_kernel<<<1, 1, 0, stream>>>(d_act2, 0, 2, H);
            }
            if (trace_flash) {
                std::vector<float> hst(HCH);
                cudaMemcpy(hst.data(), d_state, sizeof(float) * HCH,
                           cudaMemcpyDeviceToHost);
                int nan = 0;
                float hmean = 0;
                for (float v : hst) {
                    if (std::isnan(v)) ++nan;
                    hmean += v;
                }
                FlashDbg("[state2] l=%d mean=%.6f nan=%d\n", l,
                             hmean / HCH, nan);
            }
            // ── ffn hc_pre ──
            gpu::run_hc_pre(stream, d_state, lw.d_hc_ffn_fn, lw.d_hc_ffn_scale,
                       lw.d_hc_ffn_base, d_single, d_hc_post, d_hc_comb,
                       d_hc_pre, d_hc_scr, 1e-5f);
            if ((e = cudaGetLastError()) != cudaSuccess)
                { result.error_msg = "hc_pre2"; break; }
            flash_rmsnorm_weighted_kernel<<<1, 1024,
                                            1024 * sizeof(float), stream>>>(
                d_single, lw.d_post_norm, d_single, H, 1e-5f);
            if ((e = cudaGetLastError()) != cudaSuccess)
                { result.error_msg = "post norm"; break; }
            // ── MLP branch ──
            if (lw.is_moe) {
                if (trace_flash) {
                    std::vector<float> hx(static_cast<size_t>(H));
                    cudaMemcpy(hx.data(), d_single, sizeof(float) * H,
                               cudaMemcpyDeviceToHost);
                    float hmean = 0;
                    int nan = 0;
                    for (float v : hx) {
                        if (std::isnan(v)) ++nan;
                        hmean += v;
                    }
                    FlashDbg("[router-in] l=%d mean=%.6f nan=%d\n", l,
                                 hmean / H, nan);
                }
                // Router (FP16 activations, BF16 gate bits).
                moe::MoERoutedSlot h_slots[16];
                if (RunFlashRouterTop8F16(stream, lw.d_router,
                                          lw.d_router_bias, d_single, 1,
                                          H, E, d_slots) != cudaSuccess)
                    { result.error_msg = "router f16"; break; }
                if (hybrid != nullptr)
                {
                    // Host-CPU routed experts (neutral hybrid seam, R1 class):
                    // the experts already live in the pinned host slabs, so the
                    // seam computes the top-8 FFN on the host pool out of DDR5
                    // while the compute stream runs the shared expert queued
                    // right after the handoff.
                    if (cudaEventRecord(hybrid->router_done, stream) != cudaSuccess ||
                        cudaStreamWaitEvent(hybrid->copy_stream,
                                            hybrid->router_done, 0) != cudaSuccess ||
                        cudaMemcpyAsync(hybrid->h_slots, d_slots,
                                        sizeof(moe::MoERoutedSlot) * K,
                                        cudaMemcpyDeviceToHost,
                                        hybrid->copy_stream) != cudaSuccess ||
                        cudaMemcpyAsync(hybrid->h_x, d_single,
                                        sizeof(__half) * H,
                                        cudaMemcpyDeviceToHost,
                                        hybrid->copy_stream) != cudaSuccess ||
                        cudaEventRecord(hybrid->copy_done,
                                        hybrid->copy_stream) != cudaSuccess)
                        { result.error_msg = "hybrid handoff"; break; }
                    // Shared expert runs on the compute stream while the host
                    // folds the routed experts. d_sy is a free kYMax-scratch
                    // slab; zero it so RunFlashSharedFFN's add lands the shared
                    // result there, then add it to the routed f16 row below
                    // (the same f16 add order the device path performs).
                    cudaMemsetAsync(d_sy, 0, sizeof(__half) * H, stream);
                    if (RunFlashSharedFFN(stream, lw, d_single, H, SI, d_yg,
                                          d_yu, d_y2, d_sy) != cudaSuccess)
                        { result.error_msg = "shared ffn"; break; }
                    if (cudaEventSynchronize(hybrid->copy_done) != cudaSuccess)
                        { result.error_msg = "hybrid handoff wait"; break; }
                    for (int k = 0; k < K; ++k)
                    {
                        hybrid->h_ids[k] = hybrid->h_slots[k].eid;
                        hybrid->h_coeff[k] = hybrid->h_slots[k].coeff;
                    }
                    const int layer0 = l - kMoeFirstLayer;
                    cpu::moe::RoutedMoeHandoff handoff{
                        hybrid->h_ids, hybrid->h_coeff, hybrid->h_x};
                    const cudaError_t he = cpu::moe::RunRoutedMoeHybrid(
                        hybrid->ctx, stream, layer0, hybrid->spec,
                        nullptr, nullptr, d_single, d_moe_acc,
                        &GlmFlashResolvePlacement, &hybrid->placement, nullptr,
                        &handoff);
                    if (he != cudaSuccess)
                    {
                        result.error_msg =
                            std::string("hybrid routed moe: ") +
                            cudaGetErrorString(he);
                        e = he;
                        break;
                    }
                    // Selective staging for future tokens: one repeat-miss
                    // expert per layer is copied into a device slot on the side
                    // stream while the compute stream continues (the PCIe
                    // transfer hides under the next layer's GPU attention).
                    if (hybrid->cache != nullptr && !hybrid->all_cpu &&
                        hybrid->stage_stream != nullptr)
                    {
                        // Fill the device cache once with the most-routed
                        // experts (one per MoE layer), then freeze: once full,
                        // no slot is ever overwritten and no further copy is
                        // issued. `cache_full` is read before this layer's own
                        // staging so the decision depends only on the state the
                        // layer starts with.
                        const bool cache_full =
                            hybrid->cache->h_free != nullptr &&
                            hybrid->cache->h_free_top == 0;
                        int resident[16] = {};
                        for (int k = 0; k < K; ++k)
                        {
                            const int eid = hybrid->h_ids[k];
                            resident[k] =
                                (eid >= 0 && eid < E &&
                                 hybrid->cache->Peek(layer0 * E + eid) >= 0)
                                    ? 1
                                    : 0;
                        }
                        const int stage_flat = GlmFlashPickStageExpert(
                            hybrid->h_ids, resident, K, layer0, E, cache_full,
                            hybrid->seen.data(), hybrid->seen.size());
                        if (stage_flat >= 0)
                        {
                            const int eid = stage_flat - layer0 * E;
                            std::string serr;
                            bool missed = false;
                            int evicted = -1;
                            const int slot = moe::EnsureMoEExpertResident(
                                store, layer0, eid, *hybrid->cache, stream,
                                serr, hybrid->stage_stream, &missed, &evicted);
                            if (slot >= 0 &&
                                cudaEventRecord(hybrid->stage_ev,
                                                hybrid->stage_stream) ==
                                    cudaSuccess)
                                hybrid->stage_pending = true;
                        }
                    }
                    // routed acc -> f16 into d_act2, then add the shared row.
                    lsxcommon::kernels::F32ToF16Kernel
                        <<<(H + 255) / 256, 256, 0, stream>>>(d_moe_acc,
                                                              d_act2, H);
                    flash_add_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
                        d_sy, d_act2, H);
                    if ((e = cudaGetLastError()) != cudaSuccess)
                        { result.error_msg = "hybrid ffn add"; break; }
                }
                else
                {
                    cudaMemcpyAsync(h_slots, d_slots, sizeof(h_slots[0]) * K,
                                    cudaMemcpyDeviceToHost, stream);
                    if (cudaStreamSynchronize(stream) != cudaSuccess)
                        { result.error_msg = "router sync"; break; }
                    cudaMemsetAsync(d_moe_acc, 0, sizeof(float) * H, stream);
                    std::string ffn_err;
                    if (RunFlashRoutedFFN(stream, store, cache, 0, l, h_slots, K,
                                          d_single, H, I, d_moe_acc, d_yg, d_yu,
                                          d_y2, ffn_err, h2d_stream, copy_ev,
                                          slot_free_ev.data(), d_batch_ygu,
                                          d_batch_hbuf, d_batch_ypart,
                                          d_gemv_tbl) != cudaSuccess)
                        { result.error_msg = "routed ffn: " + ffn_err; break; }
                    // acc -> f16 into d_act2, add shared expert.
                    lsxcommon::kernels::F32ToF16Kernel<<<(H + 255) / 256, 256, 0, stream>>>(
                        d_moe_acc, d_act2, H);
                    if (RunFlashSharedFFN(stream, lw, d_single, H, SI, d_yg, d_yu,
                                          d_y2, d_act2) != cudaSuccess)
                        { result.error_msg = "shared ffn"; break; }
                }
            } else if (l < kMoeFirstLayer) {
                // Dense MLP: gate/up (NVFP4) -> clamped swiglu -> down.
                if (lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_single,
                                           lw.mlp_gate.d_packed,
                                           lw.mlp_gate.d_scales,
                                           lw.mlp_gate.global_scale, d_yg, 1,
                                           H, kDenseIntermediate, false)
                    != cudaSuccess)
                    { result.error_msg = "dense gate"; break; }
                if (lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_single,
                                           lw.mlp_up.d_packed,
                                           lw.mlp_up.d_scales,
                                           lw.mlp_up.global_scale, d_yu, 1,
                                           H, kDenseIntermediate, false)
                    != cudaSuccess)
                    { result.error_msg = "dense up"; break; }
                {
                    const int blocks = (kDenseIntermediate + 255) / 256;
                    ::lsxcommon::kernels::SwigluKernel<__half,
                        ::lsxcommon::kernels::ExpFlavor::Glibc, true>
                        <<<blocks, 256, 0, stream>>>(
                            d_yg, d_yu, d_yg, kDenseIntermediate, 10.0f);
                }
                if (lsxcommon::lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_yg, lw.mlp_down.d_packed,
                                           lw.mlp_down.d_scales,
                                           lw.mlp_down.global_scale, d_act2,
                                           1, kDenseIntermediate, H, false)
                    != cudaSuccess)
                    { result.error_msg = "dense down"; break; }
            } else {
                result.error_msg = "non-moe layer >= 3";
                e = cudaErrorInvalidValue;
                break;
            }
            if (trace_flash && l >= 3) {
                static std::vector<float> hm;
                hm.resize(H);
                cudaMemcpy(hm.data(), d_module_f, sizeof(float) * H,
                           cudaMemcpyDeviceToHost);
                float hmean = 0;
                int nan = 0;
                for (float v : hm) {
                    if (std::isnan(v)) ++nan;
                    hmean += v;
                }
                FlashDbg("[ffn] post-l=%d mean=%.6f nan=%d\n", l,
                             hmean / H, nan);
            }
            // ── ffn hc_post ──
            lsxcommon::kernels::F16ToF32Kernel<<<(H + 255) / 256, 256, 0, stream>>>(
                d_act2, d_module_f, H);
            gpu::run_hc_post(stream, d_module_f, d_state, d_hc_post, d_hc_comb,
                        d_state);
            if ((e = cudaGetLastError()) != cudaSuccess)
                { result.error_msg = "hc_post2"; break; }
        }
        if (trace_flash)
            FlashDbg("[loopend] e=%d err='%s'\n", (int) e,
                         result.error_msg.c_str());
        if (e != cudaSuccess) {
            step_err = e;
            break;
        }

        // ── head: stream collapse -> final norm -> lm_head ──
        // GLM-5.3-Flash has no separate head hc (shared_head.norm is MTP).
        // Collapse variant A: plain mean. LSX_FLASH_HEAD=stream0 selects
        // the first stream; LSX_FLASH_HEAD=mean (default) the average.
        {
            static const int head_mode = [] {
                const char *e = std::getenv("LSX_FLASH_HEAD");
                return e && std::string_view(e) == "stream0" ? 1 : 0;
            }();
            if (head_mode == 1)
                cudaMemcpyAsync(d_act, d_state, H * sizeof(__half),
                                cudaMemcpyDeviceToDevice, stream);
            else
                flash_mean_streams_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
                    d_state, H, hc, d_act);
        }
        flash_rmsnorm_weighted_kernel<<<1, 1024, 1024 * sizeof(float),
                                        stream>>>(
            d_act, pw.d_final_norm, d_act, H, 1e-5f);
        if ((e = cudaGetLastError()) != cudaSuccess)
            { result.error_msg = std::string("final norm: ")
                               + cudaGetErrorString(e); break; }
        // lm_head: BF16 bits [V, H] @ act -> FP32 logits (bf16 gemv).
        flash_gemv_bf16_logits_kernel<<<(V + 7) / 8, 256, 0, stream>>>(
            pw.d_head_bf16, d_act, d_logits, H, V);
        if ((e = cudaGetLastError()) != cudaSuccess)
            { result.error_msg = "head"; break; }

        if (trace_flash) {
            static std::vector<float> hlog;
            hlog.resize(static_cast<size_t>(V));
            cudaMemcpy(hlog.data(), d_logits, sizeof(float) * V,
                       cudaMemcpyDeviceToHost);
            int idx[4] = {0, 0, 0, 0};
            float val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            float hmean = 0, hmin = 1e30f, hmax = -1e30f;
            for (int i = 0; i < V; ++i) {
                hmean += hlog[i];
                hmin = std::fmin(hmin, hlog[i]);
                hmax = std::fmax(hmax, hlog[i]);
                for (int k = 0; k < 4; ++k)
                    if (hlog[i] > val[k]) {
                        for (int m = 3; m > k; --m) {
                            val[m] = val[m - 1];
                            idx[m] = idx[m - 1];
                        }
                        val[k] = hlog[i];
                        idx[k] = i;
                        break;
                    }
            }
            FlashDbg("[trace] step=%d mean=%.4f min=%.3f max=%.3f "
                         "top: %d:%.3f %d:%.3f %d:%.3f %d:%.3f\n",
                         step, hmean / V, hmin, hmax, idx[0], val[0],
                         idx[1], val[1], idx[2], val[2], idx[3], val[3]);
        }
        if (step >= prompt_steps - 1) {
            if (sampler.Sample(stream, d_logits, V,
                               lsxcommon::sample::LogitType::kF32, d_argmax,
                               d_maxv) != cudaSuccess)
                { result.error_msg = "sample"; break; }
            int32_t h_tok = -1;
            cudaMemcpyAsync(&h_tok, d_argmax,
                            4, cudaMemcpyDeviceToHost, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess)
                { result.error_msg = "sample sync"; break; }
            result.tokens.push_back(h_tok);
            if (gs) gs->Emit(static_cast<std::uint32_t>(h_tok),
                             static_cast<std::uint32_t>(result.tokens.size() - 1));
            // Count (and time) the token BEFORE the abort check: the token is
            // decoded and streamed either way, and a cancelled request must
            // report ok with a short result, not "unknown error" with an empty
            // message (the shared cancel gate asserts exactly that).
            // TTFT: first generated token's forward is complete (the stream
            // was just synchronized on the argmax readback).
            if (generated == 0 && t_ttft) cudaEventRecord(t_ttft, stream);
            cur = h_tok;
            ++generated;
            if (gs && gs->Aborted()) break;
            bool eos_hit = false;
            for (int id : eos_ids)
                if (h_tok == id) eos_hit = true;
            if (eos_hit) break;
        } else {
            cur = prompt[step + 1];
        }
    }

    if (step_err != cudaSuccess) return step_err;
    if (generated > 0) {
        result.ok = true;
        std::vector<float> hlast(static_cast<size_t>(V));
        if (cudaMemcpy(hlast.data(), d_logits, sizeof(float) * V,
                       cudaMemcpyDeviceToHost) == cudaSuccess)
            result.final_logits = std::move(hlast);
        if (t_stop) {
            cudaEventRecord(t_stop, stream);
            cudaEventSynchronize(t_stop);
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, t_start, t_stop) == cudaSuccess)
                result.total_ms = ms;
            float ms_ttft = 0.f;
            if (t_ttft && cudaEventElapsedTime(&ms_ttft, t_start, t_ttft) ==
                              cudaSuccess)
                result.ttft_ms = ms_ttft;
        }
    }
    if (hybrid != nullptr) {
        const auto &st = cpu::moe::HybridStats(hybrid->ctx);
        const std::int64_t placed = st.experts_cpu + st.experts_gpu;
        const double hit = placed > 0 ? 100.0 * static_cast<double>(st.experts_gpu) /
                                            static_cast<double>(placed)
                                      : 0.0;
        char note[512];
        std::snprintf(
            note, sizeof(note),
            "[glm-flash] host routed experts: tokens=%d hit=%.1f%% cpu=%lld "
            "gpu=%lld dropped=%lld cpu_gbps=%.2f cpu_ms=%.1f merge_ms=%.2f "
            "layers=%lld",
            static_cast<int>(result.tokens.size()), hit,
            static_cast<long long>(st.experts_cpu),
            static_cast<long long>(st.experts_gpu),
            static_cast<long long>(st.experts_dropped), st.CpuGbps(),
            st.cpu_ms, st.merge_ms, static_cast<long long>(st.layers));
        log::info(note);
    }
    cudaStreamSynchronize(stream);
    cudaStreamSynchronize(h2d_stream);
    if (hybrid != nullptr && hybrid->stage_stream != nullptr)
        cudaStreamSynchronize(hybrid->stage_stream);
    for (int k = 0; k < 16; ++k) cudaEventDestroy(copy_ev[k]);
    for (cudaEvent_t ev : slot_free_ev)
        if (ev) cudaEventDestroy(ev);
    cudaStreamDestroy(h2d_stream);
    cudaFreeHost(h_ids_pinned);
    cudaFree(d_argmax);
    cudaFree(d_tokens);
    cudaFree(d_ids);
    cudaFree(d_slots);
    cudaFree(d_gemv_tbl);
    if (t_start) cudaEventDestroy(t_start);
    if (t_ttft) cudaEventDestroy(t_ttft);
    if (t_stop) cudaEventDestroy(t_stop);
    return result.ok ? cudaSuccess : cudaErrorUnknown;
}

arrow::Status DequantFp8TilesToBf16Gpu(const std::vector<uint8_t> &fp8,
                                       const std::vector<int64_t> &shape,
                                       const std::vector<uint8_t> &scale_f32,
                                       const std::vector<int64_t> &scale_shape,
                                       std::vector<uint8_t> &bf16)
{
    // One implementation, model-neutral (the converter path is shared with
    // Mistral-Large-4): F8_E4M3 x per-128x128 F32 tile scale -> BF16.
    return gpu::DequantFp8Tile128ToBf16Gpu(fp8, shape, scale_f32, scale_shape,
                                           bf16);
}

} // namespace glm_moe_flash
} // namespace lsxcommon

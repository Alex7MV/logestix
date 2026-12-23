#include "zonos_moe_kernels.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace lsxcommon::zonos {
namespace {

constexpr int kBlock = 256;
constexpr int kMaxAttnResSources = 16;

__device__ __forceinline__ float BlockSum(float v, float *red)
{
    red[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            red[threadIdx.x] = __fadd_rn(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    const float total = red[0];
    __syncthreads();
    return total;
}

__global__ void EmbedNormKernel(const int32_t *text_ids, int audio_pad,
                                const __nv_bfloat16 *ea0,
                                const __nv_bfloat16 *ea1,
                                const __nv_bfloat16 *et, __half *out,
                                int hidden, float eps, float output_scale)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int a = audio_pad;
    const int t = text_ids[row];
    float ss = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = __fadd_rn(
            __fadd_rn(__bfloat162float(ea0[static_cast<int64_t>(a) * hidden + i]),
                      __bfloat162float(ea1[static_cast<int64_t>(a) * hidden + i])),
            __bfloat162float(et[static_cast<int64_t>(t) * hidden + i]));
        ss = __fadd_rn(ss, __fmul_rn(v, v));
    }
    __shared__ float red[kBlock];
    const float total = BlockSum(ss, red);
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(total, (float)hidden), eps));
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = __fadd_rn(
            __fadd_rn(__bfloat162float(ea0[static_cast<int64_t>(a) * hidden + i]),
                      __bfloat162float(ea1[static_cast<int64_t>(a) * hidden + i])),
            __bfloat162float(et[static_cast<int64_t>(t) * hidden + i]));
        out[static_cast<int64_t>(row) * hidden + i] =
            __float2half(__fmul_rn(__fmul_rn(v, r), output_scale));
    }
}

__global__ void AttnResStoreKernel(const __half *x, float *bank, int block,
                                   int n_blocks, int hidden)
{
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        bank[(static_cast<int64_t>(row) * n_blocks + block) * hidden + i] =
            __half2float(x[static_cast<int64_t>(row) * hidden + i]);
    }
}

// One block per row. Dynamic shared: mixed[hidden] + reduction[kBlock].
__global__ void AttnResMixKernel(const __half *partial, const float *bank,
                                 const float *queries, int q_index,
                                 int n_completed, const float *gain,
                                 __half *out, float *rstd, int hidden,
                                 float eps, int n_blocks, float rstd_eps)
{
    if (rstd_eps < 0.0f) rstd_eps = eps;
    extern __shared__ float smem[];
    float *mixed = smem;
    float *red = smem + hidden;
    __shared__ float logits[kMaxAttnResSources];
    __shared__ float weights[kMaxAttnResSources];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float *q = queries + static_cast<int64_t>(q_index) * hidden;

    // partial logit
    float ss = 0.0f;
    float dot = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = __half2float(partial[static_cast<int64_t>(row) * hidden + i]);
        ss = __fadd_rn(ss, __fmul_rn(v, v));
        dot = __fadd_rn(dot, __fmul_rn(v, q[i]));
    }
    const float ss_total = BlockSum(ss, red);
    const float dot_total = BlockSum(dot, red);
    const float partial_rstd =
        rsqrtf(__fadd_rn(__fdiv_rn(ss_total, (float)hidden), eps));
    if (tid == 0) logits[n_completed] = __fmul_rn(dot_total, partial_rstd);
    __syncthreads();

    for (int b = 0; b < n_completed; ++b) {
        const float *src = bank +
            (static_cast<int64_t>(row) * n_blocks + b) * hidden;
        float bss = 0.0f;
        float bdot = 0.0f;
        for (int i = tid; i < hidden; i += blockDim.x) {
            const float v = src[i];
            bss = __fadd_rn(bss, __fmul_rn(v, v));
            bdot = __fadd_rn(bdot, __fmul_rn(v, q[i]));
        }
        const float bss_total = BlockSum(bss, red);
        const float bdot_total = BlockSum(bdot, red);
        if (tid == 0) {
            const float br =
                rsqrtf(__fadd_rn(__fdiv_rn(bss_total, (float)hidden), eps));
            logits[b] = __fmul_rn(bdot_total, br);
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = logits[0];
        for (int b = 1; b <= n_completed; ++b) mx = fmaxf(mx, logits[b]);
        float denom = 0.0f;
        for (int b = 0; b <= n_completed; ++b) {
            weights[b] = expf(__fadd_rn(logits[b], -mx));
            denom = __fadd_rn(denom, weights[b]);
        }
        const float inv = __fdiv_rn(1.0f, denom);
        for (int b = 0; b <= n_completed; ++b)
            weights[b] = __fmul_rn(weights[b], inv);
    }
    __syncthreads();

    for (int i = tid; i < hidden; i += blockDim.x) {
        float acc = __fmul_rn(weights[n_completed],
                              __half2float(partial[static_cast<int64_t>(row) * hidden + i]));
        for (int b = 0; b < n_completed; ++b) {
            const float v = bank[(static_cast<int64_t>(row) * n_blocks + b) *
                                 hidden + i];
            acc = __fadd_rn(acc, __fmul_rn(weights[b], v));
        }
        mixed[i] = acc;
    }
    __syncthreads();
    float mss = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x)
        mss = __fadd_rn(mss, __fmul_rn(mixed[i], mixed[i]));
    const float mss_total = BlockSum(mss, red);
    const float mr = rsqrtf(__fadd_rn(__fdiv_rn(mss_total, (float)hidden), eps));
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = __fmul_rn(__fmul_rn(mixed[i], mr), gain[i]);
        out[static_cast<int64_t>(row) * hidden + i] = __float2half(v);
    }
    if (rstd != nullptr) {
        __syncthreads();
        float oss = 0.0f;
        for (int i = tid; i < hidden; i += blockDim.x) {
            const float v = __half2float(
                out[static_cast<int64_t>(row) * hidden + i]);
            oss = __fadd_rn(oss, __fmul_rn(v, v));
        }
        const float oss_total = BlockSum(oss, red);
        if (tid == 0)
            rstd[row] =
                rsqrtf(__fadd_rn(__fdiv_rn(oss_total, (float)hidden), rstd_eps));
    }
}

__global__ void RouterSelectKernel(const __half *logits, const float *rstd,
                                   const float *bias,
                                   moe::MoERoutedSlot *slots, int experts,
                                   int topk)
{
    const int row = blockIdx.x;
    __shared__ float vals[256];
    __shared__ float raw[256];
    __shared__ float sel_val[16];
    __shared__ float sel_raw[16];
    __shared__ int sel_id[16];
    const float scale = rstd[row];
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        const float r = __fmul_rn(__half2float(logits[static_cast<int64_t>(row) *
                                                       experts + e]),
                                  scale);
        raw[e] = r;
        vals[e] = __fadd_rn(r, -bias[e]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int n = 0;
        for (int e = 0; e < experts; ++e) {
            const float v = vals[e];
            int pos = n;
            while (pos > 0 &&
                   (sel_val[pos - 1] < v ||
                    (sel_val[pos - 1] == v && sel_id[pos - 1] > e))) {
                if (pos < topk) {
                    sel_val[pos] = sel_val[pos - 1];
                    sel_raw[pos] = sel_raw[pos - 1];
                    sel_id[pos] = sel_id[pos - 1];
                }
                --pos;
            }
            if (pos < topk) {
                sel_val[pos] = v;
                sel_raw[pos] = raw[e];
                sel_id[pos] = e;
                if (n < topk) ++n;
            }
        }
        float mx = sel_raw[0];
        for (int k = 1; k < topk; ++k) mx = fmaxf(mx, sel_raw[k]);
        float denom = 0.0f;
        for (int k = 0; k < topk; ++k) {
            sel_val[k] = expf(__fadd_rn(sel_raw[k], -mx));
            denom = __fadd_rn(denom, sel_val[k]);
        }
        for (int k = 0; k < topk; ++k) {
            slots[static_cast<int64_t>(row) * topk + k].eid = sel_id[k];
            slots[static_cast<int64_t>(row) * topk + k].coeff =
                __fdiv_rn(sel_val[k], denom);
        }
    }
}

__global__ void TextHeadKernel(const __half *hidden,
                               const __nv_bfloat16 *head, float *logits,
                               int vocab, int hidden_size, float softcap,
                               int blocks_per_row)
{
    const int row = blockIdx.x / blocks_per_row;
    const int v = (blockIdx.x % blocks_per_row) * blockDim.x + threadIdx.x;
    if (v >= vocab) return;
    const __half *h = hidden + static_cast<int64_t>(row) * hidden_size;
    const __nv_bfloat16 *w =
        head + static_cast<int64_t>(v) * hidden_size;
    float acc = 0.0f;
    for (int i = 0; i < hidden_size; ++i)
        acc = __fadd_rn(acc, __fmul_rn(__half2float(h[i]),
                                       __bfloat162float(w[i])));
    const float capped = softcap * tanhf(__fdiv_rn(acc, softcap));
    logits[static_cast<int64_t>(row) * vocab + v] = capped;
}

__global__ void ArgmaxKernel(const float *logits, int vocab, int32_t *out_id)
{
    __shared__ float best[kBlock];
    __shared__ int idx[kBlock];
    const int tid = threadIdx.x;
    float b = -INFINITY;
    int bi = 0;
    for (int v = tid; v < vocab; v += blockDim.x) {
        const float x = logits[v];
        if (x > b || (x == b && v < bi)) {
            b = x;
            bi = v;
        }
    }
    best[tid] = b;
    idx[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const float o = best[tid + s];
            const int oi = idx[tid + s];
            if (o > best[tid] || (o == best[tid] && oi < idx[tid])) {
                best[tid] = o;
                idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_id = idx[0];
}

__global__ void AddInPlaceKernel(__half *x, const __half *residual, int64_t n)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = __float2half(__fadd_rn(__half2float(x[i]),
                                  __half2float(residual[i])));
}

} // namespace

void ZonosEmbedNorm(cudaStream_t stream, const int32_t *text_ids,
                    int audio_pad, const __nv_bfloat16 *emb_audio0,
                    const __nv_bfloat16 *emb_audio1,
                    const __nv_bfloat16 *emb_text, __half *out, int rows,
                    int hidden, float eps, float output_scale)
{
    EmbedNormKernel<<<rows, kBlock, 0, stream>>>(text_ids, audio_pad, emb_audio0,
                                                 emb_audio1, emb_text, out,
                                                 hidden, eps, output_scale);
}

void ZonosAttnResStore(cudaStream_t stream, const __half *x, float *bank,
                       int block, int rows, int n_blocks, int hidden)
{
    AttnResStoreKernel<<<rows, kBlock, 0, stream>>>(x, bank, block, n_blocks,
                                                    hidden);
}

void ZonosAttnResMix(cudaStream_t stream, const __half *partial,
                     const float *bank, const float *queries, int q_index,
                     int n_completed, int n_blocks, const float *gain,
                     __half *out, float *rstd, int rows, int hidden,
                     float eps, float rstd_eps)
{
    const size_t smem = (static_cast<size_t>(hidden) + kBlock) * sizeof(float);
    AttnResMixKernel<<<rows, kBlock, smem, stream>>>(
        partial, bank, queries, q_index, n_completed, gain, out, rstd, hidden,
        eps, n_blocks, rstd_eps);
}

void ZonosRouterSelect(cudaStream_t stream, const __half *router_logits,
                       const float *rstd, const float *bias,
                       moe::MoERoutedSlot *slots, int rows, int experts,
                       int topk)
{
    RouterSelectKernel<<<rows, kBlock, 0, stream>>>(router_logits, rstd, bias,
                                                    slots, experts, topk);
}

void ZonosTextHead(cudaStream_t stream, const __half *hidden,
                   const __nv_bfloat16 *head, float *logits, int rows,
                   int vocab, int hidden_size, float softcap)
{
    const int blocks_per_row = (vocab + kBlock - 1) / kBlock;
    TextHeadKernel<<<rows * blocks_per_row, kBlock, 0, stream>>>(
        hidden, head, logits, vocab, hidden_size, softcap, blocks_per_row);
}

void ZonosArgmax(cudaStream_t stream, const float *logits, int vocab,
                 int32_t *out_id)
{
    ArgmaxKernel<<<1, kBlock, 0, stream>>>(logits, vocab, out_id);
}

void ZonosAddInPlace(cudaStream_t stream, __half *x, const __half *residual,
                     int64_t n)
{
    const int blocks = static_cast<int>((n + kBlock - 1) / kBlock);
    AddInPlaceKernel<<<blocks, kBlock, 0, stream>>>(x, residual, n);
}

} // namespace lsxcommon::zonos

// Mellum2 attention kernels.
//
// One launcher serves both layer kinds; the two differences arrive as arguments
// (`window`, and which precomputed rope table), because they are the ONLY
// differences and a branch on layer type inside the kernel is how a family ends
// up rotating half its layers with the other table.
//
// Everything here follows the neutral attention layer's numeric contract: FP16
// storage, FP32 accumulation, a block-wide reduction in a fixed order (no
// atomics anywhere that feeds the output), and a per-thread chunked score pass
// so one block serves one (query row, head).
#include "lsxcommon/mellum_moe_inference_attn.h"

#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/mellum_moe_constants.h"

#include <cuda_fp16.h>

namespace lsxcommon {
namespace mellum {
namespace {

constexpr int kAttnBlock = 256;

__device__ __forceinline__ float HalfDotRow(const __half *__restrict__ a,
                                            const __half *__restrict__ b,
                                            int n)
{
    float acc = 0.0f;
    int i = 0;
    for (; i + 1 < n; i += 2) {
        const __half2 ha = *reinterpret_cast<const __half2 *>(a + i);
        const __half2 hb = *reinterpret_cast<const __half2 *>(b + i);
        const float2 fa = __half22float2(ha);
        const float2 fb = __half22float2(hb);
        acc += fa.x * fb.x + fa.y * fb.y;
    }
    for (; i < n; ++i) acc += __half2float(a[i]) * __half2float(b[i]);
    return acc;
}

__device__ __forceinline__ float BlockMaxShfl(float v, float *sh)
{
    // warp shuffle first, then the cross-warp tree (deterministic: max is
    // associative and commutative).
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < warps) ? sh[threadIdx.x] : -1e30f;
    if (warp == 0) {
        for (int off = 16; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    __syncthreads();
    return sh[0];
}

// Per-head RMSNorm (weight form). One block per (row, head).
__global__ void head_norm_kernel(__half *__restrict__ x,
                                 const __half *__restrict__ w, int head_dim,
                                 float eps)
{
    const int row = blockIdx.x;
    __half *base = x + static_cast<int64_t>(row) * head_dim;
    __shared__ float ssum;
    if (threadIdx.x == 0) ssum = 0.0f;
    __syncthreads();
    float local = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = __half2float(base[d]);
        local += v * v;
    }
    __shared__ float sreduce[32];
    for (int off = 16; off > 0; off >>= 1)
        local += __shfl_down_sync(0xffffffffu, local, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sreduce[warp] = local;
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    float total = 0.0f;
    for (int i = 0; i < warps; ++i) total += sreduce[i];
    const float rms = sqrtf(total / static_cast<float>(head_dim) + eps);
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        base[d] = __float2half(__half2float(base[d]) / rms * __half2float(w[d]));
}

// Rotate-half RoPE from a precomputed table. One thread per (head, dim pair).
__global__ void rope_table_kernel(__half *__restrict__ q, int seq, int heads,
                                  int head_dim, const float *__restrict__ cos_t,
                                  const float *__restrict__ sin_t, int kv_base)
{
    const int half = head_dim / 2;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
    const int64_t total = static_cast<int64_t>(seq) * heads * half;
    if (idx >= total) return;
    const int d = static_cast<int>(idx % half);
    const int64_t head_row = idx / half;              // t * heads + h
    const int t = static_cast<int>(head_row / heads);
    const int pos = kv_base + t;
    __half *base = q + head_row * head_dim;
    const float c = cos_t[static_cast<int64_t>(pos) * head_dim + d];
    const float s = sin_t[static_cast<int64_t>(pos) * head_dim + d];
    const float a = __half2float(base[d]);
    const float b = __half2float(base[d + half]);
    base[d] = __float2half(a * c - b * s);
    base[d + half] = __float2half(b * c + a * s);
}

// Windowed causal GQA. One block per (query row, head). The score set is
// [WindowStart(pos, window), pos] — INCLUSIVE of the query's own row.
__global__ void window_attn_kernel(const __half *__restrict__ q,
                                   const __half *__restrict__ k,
                                   const __half *__restrict__ v,
                                   __half *__restrict__ out, int seq, int heads,
                                   int head_dim, int kv_heads, float scale,
                                   int kv_base, int window,
                                   KvCacheGeometry geom, int ring_rows)
{
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int group = heads / kv_heads;
    const int kvh = h / group;
    const int pos = kv_base + t;
    const int j0 = window > 0 ? max(0, pos + 1 - window) : 0;
    const int nscores = pos - j0 + 1;
    const int threads = blockDim.x;

    const __half *qrow = q + (static_cast<int64_t>(t) * heads + h) * head_dim;
    // Cache addressing comes from the geometry (head stride, position stride).
    const int64_t kv_head_off = geom.Offset(0, kvh, 0, 0);
    const __half *kbase = k + kv_head_off;
    const __half *vbase = v + kv_head_off;

    extern __shared__ float slogits[];   // [nscores]
    __shared__ float sreduce[32];

    // Cache row for cached position `j0 + i`. In ring mode that is
    // (j0 + i) % ring_rows, and since nscores <= ring_rows the whole window maps
    // to CONTIGUOUS ring rows that wrap at most once — so the per-element
    // integer MODULO (88 M of them per decoded token, measured, worth ~8% of the
    // step) collapses into one modulo per block plus conditional subtracts.
    const int64_t base_slot = ring_rows > 0 ? (j0 % ring_rows) : j0;

    for (int i = threadIdx.x; i < nscores; i += threads) {
        int64_t slot = base_slot + i;
        if (ring_rows > 0 && slot >= ring_rows) slot -= ring_rows;
        const __half *krow = kbase + geom.Offset(0, 0, slot, 0);
        slogits[i] = HalfDotRow(qrow, krow, head_dim) * scale;
    }
    __syncthreads();

    float m = -1e30f;
    for (int i = threadIdx.x; i < nscores; i += threads)
        m = fmaxf(m, slogits[i]);
    m = BlockMaxShfl(m, sreduce);

    // Denominator: exp(s - m) summed in ascending score order per thread, then
    // combined through the shared tree.
    float sum = 0.0f;
    for (int i = threadIdx.x; i < nscores; i += threads)
        sum += __expf(slogits[i] - m);
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) sreduce[warp] = sum;
    __syncthreads();
    const int warps = (threads + 31) >> 5;
    float total = 0.0f;
    for (int i = 0; i < warps; ++i) total += sreduce[i];
    const float inv = 1.0f / (total + 1e-10f);
    __syncthreads();

    for (int d = threadIdx.x; d < head_dim; d += threads) {
        float acc = 0.0f;
        // Walk the ring slot forward instead of taking a modulo per element.
        int64_t slot = base_slot;
        for (int i = 0; i < nscores; ++i) {
            const __half *vrow = vbase + geom.Offset(0, 0, slot, 0);
            acc += __expf(slogits[i] - m) * inv * __half2float(vrow[d]);
            if (ring_rows > 0) {
                ++slot;
                if (slot == ring_rows) slot = 0;
            } else {
                ++slot;
            }
        }
        out[(static_cast<int64_t>(t) * heads + h) * head_dim + d] =
            __float2half(acc);
    }
}

} // namespace

cudaError_t RunMellumHeadNorm(cudaStream_t stream, __half *x, const __half *w,
                              int rows, int head_dim)
{
    if (!x || !w || rows <= 0 || head_dim <= 0) return cudaErrorInvalidValue;
    const int threads = head_dim < 64 ? 64 : (head_dim > 256 ? 256 : head_dim);
    head_norm_kernel<<<rows, threads, 0, stream>>>(x, w, head_dim,
                                                   frozen::kRmsEps);
    return cudaGetLastError();
}

cudaError_t RunMellumRopeTable(cudaStream_t stream, __half *q, int seq,
                               int heads, int head_dim, const float *d_cos,
                               const float *d_sin, int kv_base)
{
    if (!q || !d_cos || !d_sin || seq <= 0 || heads <= 0 || head_dim <= 0 ||
        kv_base < 0)
        return cudaErrorInvalidValue;
    const int64_t total = static_cast<int64_t>(seq) * heads * (head_dim / 2);
    const int block = 256;
    const int grid = static_cast<int>((total + block - 1) / block);
    rope_table_kernel<<<grid, block, 0, stream>>>(q, seq, heads, head_dim, d_cos,
                                                  d_sin, kv_base);
    return cudaGetLastError();
}

cudaError_t RunMellumWindowedAttn(cudaStream_t stream, const __half *q,
                                  const __half *k, const __half *v, __half *out,
                                  int seq, int heads, int head_dim, int kv_heads,
                                  float scale, int kv_base, int window,
                                  const KvCacheGeometry &geom, int ring_rows)
{
    if (!q || !k || !v || !out || seq <= 0 || heads <= 0 || head_dim <= 0 ||
        kv_heads <= 0 || kv_base < 0)
        return cudaErrorInvalidValue;
    if ((head_dim & (head_dim - 1)) != 0 || heads % kv_heads != 0)
        return cudaErrorInvalidValue;
    // A ring smaller than the window would wrap into rows the query still needs
    // to read: refuse rather than return plausible nonsense.
    if (ring_rows < 0 || (ring_rows > 0 && ring_rows < window))
        return cudaErrorInvalidValue;
    // Worst case is the full context (window <= 0 or wider than the cache).
    const size_t smem = static_cast<size_t>(kv_base + seq) * sizeof(float);
    const int threads = head_dim < 64 ? 64 : (head_dim > kAttnBlock ? kAttnBlock
                                                                   : head_dim);
    const dim3 grid(static_cast<unsigned>(seq), static_cast<unsigned>(heads));
    window_attn_kernel<<<grid, threads, smem, stream>>>(
        q, k, v, out, seq, heads, head_dim, kv_heads, scale, kv_base, window,
        geom, ring_rows);
    return cudaGetLastError();
}

cudaError_t RunMellumAttention(cudaStream_t stream,
                               const MellumAttnWeights &w, int seq, int hidden,
                               int heads, int kv_heads, int head_dim,
                               const __half *d_normed,
                               const MellumAttnScratch &scratch,
                               const MellumRopeTableDev &rope, int kv_base,
                               int window, float scale, __half *kv_k,
                               __half *kv_v, const KvCacheGeometry &geom,
                               int ring_rows, __half *d_out)
{
    if (!d_normed || !kv_k || !kv_v || !d_out || seq <= 0)
        return cudaErrorInvalidValue;

    const int q_width = heads * head_dim;
    const int kv_width = kv_heads * head_dim;

    // 1) Projections. Weight layout is [N, K] row-major: N = output dim, K = the
    // hidden width, so y[t][n] = x[t] . dequant(W[n]).
    auto gemm = [&](const lsx_nvfp4::LsxNvfp4Weight &wt, __half *dst) {
        if (!wt.d_packed || !wt.d_scales || wt.cols != hidden)
            return cudaErrorInvalidValue;
        return lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_normed, wt.d_packed,
                                          wt.d_scales, wt.global_scale, dst, seq,
                                          wt.cols, wt.rows);
    };
    // Second plane: one more GEMM with acc=true. The arithmetic is "base dot
    // rounds, then the residual dot adds and rounds once more" — NOT two
    // independent dots summed in FP32. Skipped on a legacy single-plane tree
    // (d_packed null), so an older artifact keeps loading.
    auto gemm_res = [&](const lsx_nvfp4::LsxNvfp4Weight &res, __half *dst) {
        if (!res.d_packed || !res.d_scales) return cudaSuccess;
        if (res.cols != hidden || res.rows == 0) return cudaErrorInvalidValue;
        return lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_normed, res.d_packed,
                                          res.d_scales, res.global_scale, dst,
                                          seq, res.cols, res.rows, /*acc=*/true);
    };
    cudaError_t e = gemm(w.q, scratch.d_q);
    if (e == cudaSuccess) e = gemm_res(w.q_res, scratch.d_q);
    if (e == cudaSuccess) e = gemm(w.k, scratch.d_k);
    if (e == cudaSuccess) e = gemm_res(w.k_res, scratch.d_k);
    if (e == cudaSuccess) e = gemm(w.v, scratch.d_v);
    if (e == cudaSuccess) e = gemm_res(w.v_res, scratch.d_v);
    if (e != cudaSuccess) return e;

    // 2) Per-head RMSNorm on q and k (NOT on v), before the rotary.
    e = RunMellumHeadNorm(stream, scratch.d_q, w.d_q_norm, seq * heads, head_dim);
    if (e != cudaSuccess) return e;
    e = RunMellumHeadNorm(stream, scratch.d_k, w.d_k_norm, seq * kv_heads,
                          head_dim);
    if (e != cudaSuccess) return e;

    // 3) RoPE from the caller's table (sliding or full) at the absolute
    // position; the same table rotates q and k.
    e = RunMellumRopeTable(stream, scratch.d_q, seq, heads, head_dim, rope.d_cos,
                           rope.d_sin, kv_base);
    if (e != cudaSuccess) return e;
    e = RunMellumRopeTable(stream, scratch.d_k, seq, kv_heads, head_dim,
                           rope.d_cos, rope.d_sin, kv_base);
    if (e != cudaSuccess) return e;

    // 4) Append this step's rows to the persistent cache before attending, so
    // the query sees its own key (the window includes the current token).
    // The row range written is [kv_base, kv_base + seq); its byte span is
    // (seq - 1) position strides plus one whole row, which is exact for BOTH
    // cache layouts (pos-major packs rows tightly; head-major does not, so the
    // copy is done per position instead of as one block).
    const size_t row_bytes = static_cast<size_t>(kv_width) * sizeof(__half);
    for (int t = 0; t < seq; ++t) {
        // Same mapping as the read path (MellumKvRow): a ring writes into
        // (pos % ring_rows), so an append and a read can never disagree.
        const int64_t dst =
            geom.Offset(0, 0, MellumKvRow(kv_base + t, ring_rows), 0);
        e = cudaMemcpyAsync(kv_k + dst, scratch.d_k + static_cast<int64_t>(t) * kv_width,
                            row_bytes, cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(kv_v + dst, scratch.d_v + static_cast<int64_t>(t) * kv_width,
                            row_bytes, cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return e;
    }

    // 5) Attention over the window.
    e = RunMellumWindowedAttn(stream, scratch.d_q, kv_k, kv_v, scratch.d_attn,
                              seq, heads, head_dim, kv_heads, scale, kv_base,
                              window, geom, ring_rows);
    if (e != cudaSuccess) return e;

    // 6) o_proj back into the residual width.
    (void)q_width;
    if (!w.o.d_packed || !w.o.d_scales || w.o.cols != heads * head_dim)
        return cudaErrorInvalidValue;
    e = lsx_nvfp4::RunLsxNvfp4Gemm(stream, scratch.d_attn, w.o.d_packed,
                                   w.o.d_scales, w.o.global_scale, d_out, seq,
                                   w.o.cols, w.o.rows);
    if (e != cudaSuccess) return e;
    if (w.o_res.d_packed && w.o_res.d_scales) {
        if (w.o_res.cols != heads * head_dim || w.o_res.rows == 0)
            return cudaErrorInvalidValue;
        e = lsx_nvfp4::RunLsxNvfp4Gemm(stream, scratch.d_attn, w.o_res.d_packed,
                                       w.o_res.d_scales, w.o_res.global_scale,
                                       d_out, seq, w.o_res.cols, w.o_res.rows,
                                       /*acc=*/true);
    }
    return e;
}

} // namespace mellum
} // namespace lsxcommon

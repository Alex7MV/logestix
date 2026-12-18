// Mistral 5 Flash family kernels (see header for contracts).
// Deterministic: fixed reduction order, no atomicAdd in anything feeding
// final_logits. Compiled with -fmad=false (object library lsxcommon_mistral_cu).

#include "lsxcommon/mistral_moe_flash_kernels.h"

#include <cfloat>
#include <cmath>

namespace lsxcommon {
namespace mistral_flash {
namespace {

constexpr int kBlock = 256;

__device__ __forceinline__ float ToF32(__half v) { return __half2float(v); }
__device__ __forceinline__ float ToF32(__nv_bfloat16 v)
{
    return __bfloat162float(v);
}
__device__ __forceinline__ float ToF32(float v) { return v; }

__device__ __forceinline__ float SigmoidF32(float v)
{
    return 1.0f / (1.0f + expf(-v));
}

// Standard IEEE E4M3FN (RNE, satfinite at 448), matching the reference's
// float8e4nv casts after a [-448, 448] clamp.
__device__ __forceinline__ uint8_t E4m3Quant(float v)
{
    uint32_t sign = (v < 0.0f || (v == 0.0f && signbit(v))) ? 0x80u : 0u;
    float a = fabsf(v);
    if (isnan(v)) return 0x7Fu;
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (a == 0.0f) return static_cast<uint8_t>(sign);
    if (a < 0x1p-6f)
    {
        float scaled = a * 512.0f;  // 2^-9 grid
        int q = __float2int_rn(scaled);
        if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(q));
    }
    int e = static_cast<int>(floorf(log2f(a)));
    float frac = a / ldexpf(1.0f, e) - 1.0f;
    int m = __float2int_rn(frac * 8.0f);
    if (m >= 8)
    {
        m = 0;
        ++e;
    }
    if (e > 8) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e + 7) << 3) |
                                static_cast<uint32_t>(m));
}

__device__ __forceinline__ float E4m3Dequant(uint8_t b)
{
    float sign = (b & 0x80u) ? -1.0f : 1.0f;
    int e = (b >> 3) & 0xF;
    int m = b & 0x7;
    if (e == 0) return sign * ldexpf(static_cast<float>(m), -9);
    return sign * ldexpf(static_cast<float>(8 + m), e - 10);
}

__device__ __forceinline__ float CeilPow2(float v)
{
    if (v <= 0.0f) return 0.0f;
    uint32_t bits = __float_as_uint(v);
    bits = (bits + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float Fp8RoundTrip(float x, float scale)
{
    if (scale == 0.0f) return 0.0f;
    float q = x / scale;
    q = fminf(fmaxf(q, -448.0f), 448.0f);
    return E4m3Dequant(E4m3Quant(q)) * scale;
}

__device__ __forceinline__ float BlockSum(float *red, float v, int nthreads)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1)
    {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    return red[0];
}

__device__ __forceinline__ float BlockMax(float *red, float v, int nthreads)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1)
    {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    return red[0];
}

// ── embed / stream ops ─────────────────────────────────────────────────────

__global__ void EmbedKernel(const __nv_bfloat16 *__restrict__ embed, int token,
                            float *__restrict__ streams, int H, int nstreams)
{
    const int64_t total = static_cast<int64_t>(H) * nstreams;
    const int64_t base = static_cast<int64_t>(token) * H;
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int s = static_cast<int>(i / H);
        const int d = static_cast<int>(i % H);
        (void)s;
        streams[i] = __bfloat162float(embed[base + d]);
    }
}

// Wide residual read: mix = sum_s sigmoid(read_logit[s]) * stream[s], RMSNorm
// with `weight`, optional 16-bit cast. The 2026-12-18 vectorised path loads
// 16 bytes per lane from each stream, caches the mixed row as float4 in shared
// memory, and writes 4 outputs at a time; the scalar kernel stays as the
// fallback for unaligned inputs or H % 4 != 0. Single block: the 36 KB input
// is L2-hot right after the preceding WideWrite on the same stream.
constexpr int kFlashWideReadThreads = 512;

__global__ void WideReadNormVecKernel(const float *__restrict__ streams,
                                      const float *__restrict__ read_logit,
                                      const __nv_bfloat16 *__restrict__ weight,
                                      int H, int nstreams, float eps,
                                      void *out, int out_kind)
{
    extern __shared__ float sm[];
    float4 *mixv = reinterpret_cast<float4 *>(sm);  // [H/4]
    float *red = sm + ((H + 3) & ~3);               // [kMaxWarps]
    const int tid = static_cast<int>(threadIdx.x);
    const int nb = static_cast<int>(blockDim.x);
    float factor[8];
    for (int s = 0; s < nstreams && s < 8; ++s)
        factor[s] = SigmoidF32(read_logit[s]);
    const int nvec = H >> 2;
    float sum = 0.0f;
    for (int v = tid; v < nvec; v += nb)
    {
        float4 mix = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < nstreams; ++s)
        {
            const float4 q = reinterpret_cast<const float4 *>(
                streams + static_cast<int64_t>(s) * H)[v];
            const float f = factor[s];
            mix.x += f * q.x;
            mix.y += f * q.y;
            mix.z += f * q.z;
            mix.w += f * q.w;
        }
        mixv[v] = mix;
        sum += mix.x * mix.x;
        sum += mix.y * mix.y;
        sum += mix.z * mix.z;
        sum += mix.w * mix.w;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    const int nwarps = nb >> 5;
    float total = 0.0f;
    for (int w = 0; w < nwarps; ++w) total += red[w];
    const float rstd = rsqrtf(total / static_cast<float>(H) + eps);
    const uint2 *wv = reinterpret_cast<const uint2 *>(weight);
    for (int v = tid; v < nvec; v += nb)
    {
        const float4 mix = mixv[v];
        const uint2 wq = wv[v];
        const float2 wl =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wq.x));
        const float2 wh =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wq.y));
        const float o0 = mix.x * rstd * wl.x;
        const float o1 = mix.y * rstd * wl.y;
        const float o2 = mix.z * rstd * wh.x;
        const float o3 = mix.w * rstd * wh.y;
        if (out_kind == 0)
        {
            reinterpret_cast<float4 *>(out)[v] = make_float4(o0, o1, o2, o3);
        }
        else if (out_kind == 1)
        {
            __half2 *hp = reinterpret_cast<__half2 *>(out);
            hp[2 * v] = __floats2half2_rn(o0, o1);
            hp[2 * v + 1] = __floats2half2_rn(o2, o3);
        }
        else
        {
            uint32_t *bp = reinterpret_cast<uint32_t *>(out);
            const __nv_bfloat162 lo = __floats2bfloat162_rn(o0, o1);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(o2, o3);
            bp[2 * v] = *reinterpret_cast<const uint32_t *>(&lo);
            bp[2 * v + 1] = *reinterpret_cast<const uint32_t *>(&hi);
        }
    }
}

__global__ void WideReadNormKernel(const float *__restrict__ streams,
                                   const float *__restrict__ read_logit,
                                   const __nv_bfloat16 *__restrict__ weight,
                                   int H, int nstreams, float eps, void *out,
                                   int out_kind)
{
    extern __shared__ float sm[];
    float *mixs = sm;      // [H]
    float *red = sm + H;   // [kMaxWarps]
    const int tid = static_cast<int>(threadIdx.x);
    const int nb = static_cast<int>(blockDim.x);
    float factor[8];
    for (int s = 0; s < nstreams && s < 8; ++s)
        factor[s] = SigmoidF32(read_logit[s]);
    float sum = 0.0f;
    for (int i = tid; i < H; i += nb)
    {
        float mix = 0.0f;
        for (int s = 0; s < nstreams; ++s)
            mix += factor[s] * streams[static_cast<int64_t>(s) * H + i];
        mixs[i] = mix;
        sum += mix * mix;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    const int nwarps = nb >> 5;
    float total = 0.0f;
    for (int w = 0; w < nwarps; ++w) total += red[w];
    const float rstd = rsqrtf(total / static_cast<float>(H) + eps);
    for (int i = tid; i < H; i += nb)
    {
        const float v = mixs[i] * rstd * __bfloat162float(weight[i]);
        if (out_kind == 0)
            static_cast<float *>(out)[i] = v;
        else if (out_kind == 1)
            static_cast<__half *>(out)[i] = __float2half_rn(v);
        else
            static_cast<__nv_bfloat16 *>(out)[i] = __float2bfloat16_rn(v);
    }
}

__global__ void WideWriteKernel(float *__restrict__ streams,
                                const float *__restrict__ update,
                                const float *__restrict__ write_logit,
                                const float *__restrict__ retention_logit,
                                int H, int nstreams, float max_forget)
{
    float write[8], retention[8];
    for (int s = 0; s < nstreams && s < 8; ++s)
    {
        write[s] = 2.0f * SigmoidF32(write_logit[s]);
        retention[s] =
            1.0f - max_forget * SigmoidF32(-retention_logit[s]);
    }
    const int64_t total = static_cast<int64_t>(H) * nstreams;
    for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int s = static_cast<int>(idx / H);
        const int i = static_cast<int>(idx % H);
        streams[idx] = streams[idx] * retention[s] + update[i] * write[s];
    }
}

// One warp per output row, 8 warps per block; each lane loads 16 bytes (8 bf16)
// from W and x per step so K=3072 takes 12 loads per lane instead of 96 scalar
// ones. The per-lane accumulation order changes (tolerance class): fixed,
// deterministic, same warp reduction tree as the neutral GEMV.
__global__ void Bf16GemvKernel(const __nv_bfloat16 *__restrict__ w,
                               const __nv_bfloat16 *__restrict__ x, int N,
                               int K, void *__restrict__ y, int out_kind)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int row = warp;
    if (row >= N) return;
    const uint4 *wrow =
        reinterpret_cast<const uint4 *>(w + static_cast<int64_t>(row) * K);
    const uint4 *xv = reinterpret_cast<const uint4 *>(x);
    const int chunks = K >> 3;
    float acc = 0.0f;
    for (int c = lane; c < chunks; c += 32)
    {
        const uint4 wq = wrow[c];
        const uint4 xq = xv[c];
        const uint32_t w0[4] = {wq.x, wq.y, wq.z, wq.w};
        const uint32_t x0[4] = {xq.x, xq.y, xq.z, xq.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const float wa = __uint_as_float(w0[j] << 16);
            const float wb = __uint_as_float(w0[j] & 0xFFFF0000u);
            const float xa = __uint_as_float(x0[j] << 16);
            const float xb = __uint_as_float(x0[j] & 0xFFFF0000u);
            acc += wa * xa;
            acc += wb * xb;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0)
    {
        if (out_kind == 0)
            static_cast<float *>(y)[row] = acc;
        else
            static_cast<__nv_bfloat16 *>(y)[row] = __float2bfloat16_rn(acc);
    }
}

__global__ void CastF32ToF16Kernel(const float *__restrict__ src, int n,
                                   __half *__restrict__ dst)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        dst[i] = __float2half_rn(src[i]);
}

__global__ void CastF32ToBf16Kernel(const float *__restrict__ src, int n,
                                    __nv_bfloat16 *__restrict__ dst)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        dst[i] = __float2bfloat16_rn(src[i]);
}

// ── router ──────────────────────────────────────────────────────────────────

// Router top-k selection over the E keys, one block of 256 threads (8 warps).
// Rule is exactly the serial one of the original kernel: highest key wins,
// ties prefer the lower expert id, a key equal to the -FLT_MAX sentinel is
// never chosen (strict > in the ascending scan). Each thread scans its
// strided experts, the warp combines with the same total order via xor
// shuffles, and one shared-memory step merges the 8 warps per k. Two barriers
// per k instead of an 8-barrier block tree per k (the block tree cost 11 us
// per launch = 0.30 ms/token); a selected expert is overwritten with the
// -FLT_MAX sentinel instead of scanning the k chosen ids per candidate.
__global__ void RouterSelectKernel(const float *__restrict__ logits,
                                   const float *__restrict__ bias, int E, int K,
                                   float routed_scale, int bias_on_logits,
                                   int32_t *__restrict__ out_ids,
                                   float *__restrict__ out_coeff)
{
    extern __shared__ float sm[];
    float *sk = sm;                        // [E] keys
    float *ss = sk + E;                    // [E] sigmoid scores
    float *wred = ss + E;                  // [8] warp best keys
    int *wrid = reinterpret_cast<int *>(wred + 8);  // [8] warp best ids
    int *sel = wrid + 8;                   // [16] chosen ids
    float *chosen = reinterpret_cast<float *>(sel + 16);  // [16] chosen scores
    const int tid = static_cast<int>(threadIdx.x);
    const int nb = static_cast<int>(blockDim.x);
    for (int e = tid; e < E; e += nb)
    {
        const float sc = SigmoidF32(logits[e]);
        ss[e] = sc;
        // Flash (moe.router_bias_space = "logit") ranks by logit + bias;
        // score-space (Nano) ranks by sigmoid(logit) + bias. Either way the
        // selected weights are the raw sigmoid scores.
        sk[e] = bias_on_logits != 0 ? logits[e] + bias[e] : sc + bias[e];
    }
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int k = 0; k < K; ++k)
    {
        float bk = -FLT_MAX;
        int bi = E;
        for (int e = tid; e < E; e += nb)
        {
            const float v = sk[e];
            if (v > bk)
            {
                bk = v;
                bi = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            const float k2 = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
            const int i2 = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (k2 > bk || (k2 == bk && i2 < bi))
            {
                bk = k2;
                bi = i2;
            }
        }
        if (lane == 0)
        {
            wred[warp] = bk;
            wrid[warp] = bi;
        }
        __syncthreads();
        if (tid == 0)
        {
            float gk = wred[0];
            int gi = wrid[0];
            for (int w = 1; w < 8; ++w)
            {
                const float k2 = wred[w];
                const int i2 = wrid[w];
                if (k2 > gk || (k2 == gk && i2 < gi))
                {
                    gk = k2;
                    gi = i2;
                }
            }
            sel[k] = gi;
            const bool valid = gi >= 0 && gi < E;
            out_ids[k] = valid ? gi : -1;
            chosen[k] = valid ? ss[gi] : 0.0f;
            // Mark taken with the initial -FLT_MAX sentinel: the strict `>`
            // scan never selects it again, exactly like the original kernel.
            if (valid) sk[gi] = -FLT_MAX;
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        float chosen_sum = 0.0f;
        for (int k = 0; k < K; ++k) chosen_sum += chosen[k];
        const float inv = chosen_sum > 0.0f ? 1.0f / chosen_sum : 0.0f;
        for (int k = 0; k < K; ++k)
            out_coeff[k] = chosen[k] * inv * routed_scale;
    }
}

// ── activation / accumulation ───────────────────────────────────────────────

__global__ void ClampedRelu2HalfKernel(__half *__restrict__ x, int64_t n,
                                       float clamp_scale)
{
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const float v = __half2float(x[i]);
        const float clamped = clamp_scale * tanhf(v / clamp_scale);
        const float r = clamped > 0.0f ? clamped : 0.0f;
        x[i] = __float2half_rn(r * r);
    }
}

__global__ void ClampedRelu2HalfOutKernel(const __half *__restrict__ in,
                                          __half *__restrict__ out, int64_t n,
                                          float clamp_scale)
{
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const float v = __half2float(in[i]);
        const float clamped = clamp_scale * tanhf(v / clamp_scale);
        const float r = clamped > 0.0f ? clamped : 0.0f;
        out[i] = __float2half_rn(r * r);
    }
}

__global__ void AccumScaledF32Kernel(float *__restrict__ dst,
                                     const float *__restrict__ src,
                                     float coeff, int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        dst[i] += coeff * src[i];
}

__global__ void WeightedSumF32Kernel(float *__restrict__ out,
                                     const float *__restrict__ rows,
                                     const float *__restrict__ coeff, int count,
                                     int n)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
    {
        float acc = 0.0f;
        for (int k = 0; k < count; ++k) acc += coeff[k] * rows[k * n + i];
        out[i] = acc;
    }
}

__global__ void RmsNormF32Kernel(const float *__restrict__ x,
                                 const __nv_bfloat16 *__restrict__ w, int n,
                                 float eps, float *__restrict__ out)
{
    __shared__ float red[kBlock];
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) sum += x[i] * x[i];
    const float total = BlockSum(red, sum, blockDim.x);
    const float rstd = rsqrtf(total / static_cast<float>(n) + eps);
    for (int i = tid; i < n; i += blockDim.x)
        out[i] = x[i] * rstd * __bfloat162float(w[i]);
}

// ── GDP ─────────────────────────────────────────────────────────────────────

__global__ void GdpConvUpdateKernel(const __nv_bfloat16 *__restrict__ qraw,
                                    const __nv_bfloat16 *__restrict__ kraw,
                                    const __nv_bfloat16 *__restrict__ vraw,
                                    const __nv_bfloat16 *__restrict__ qw,
                                    const __nv_bfloat16 *__restrict__ kw,
                                    const __nv_bfloat16 *__restrict__ vw,
                                    int qdim, int kdim, int vdim,
                                    float *__restrict__ state,
                                    __nv_bfloat16 *__restrict__ out)
{
    const int dim = qdim + kdim + vdim;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < dim;
         c += gridDim.x * blockDim.x)
    {
        const __nv_bfloat16 *w = nullptr;
        float x = 0.0f;
        if (c < qdim)
        {
            w = qw + static_cast<int64_t>(c) * 4;
            x = __bfloat162float(qraw[c]);
        }
        else if (c < qdim + kdim)
        {
            const int j = c - qdim;
            w = kw + static_cast<int64_t>(j) * 4;
            x = __bfloat162float(kraw[j]);
        }
        else
        {
            const int j = c - qdim - kdim;
            w = vw + static_cast<int64_t>(j) * 4;
            x = __bfloat162float(vraw[j]);
        }
        const float w0 = __bfloat162float(w[0]);
        const float w1 = __bfloat162float(w[1]);
        const float w2 = __bfloat162float(w[2]);
        const float w3 = __bfloat162float(w[3]);
        const float s0 = state[c];
        const float s1 = state[dim + c];
        const float s2 = state[2 * dim + c];
        float acc = 0.0f;
        acc += s0 * w0;
        acc += s1 * w1;
        acc += s2 * w2;
        acc += x * w3;
        const float y = acc * SigmoidF32(acc);
        out[c] = __float2bfloat16_rn(y);
        state[c] = s1;
        state[dim + c] = s2;
        state[2 * dim + c] = x;
    }
}

// Register-tiled Gated DeltaProduct recurrence. One block of 256 threads per
// head: 64 value lanes x 4 dim chunks (32 dims each). Every thread keeps its
// 32 state floats in registers for the whole token and streams the state row
// to/from global memory once per call; the 4 chunk threads of a value lane
// combine their partial dots with two warp shuffles. The previous version
// kept the state row in GLOBAL memory and one thread per value lane walked
// all 128 dims for decay, dot, update and output on every call: 64 us per
// launch, 2.05 ms/token. Fixed reduction order (chunk partials combined with
// xor 1 then xor 2; warp sums 0..3 ascending) so the result is deterministic.
constexpr int kFlashGdpThreads = 256;
constexpr int kFlashGdpChunks = 4;        // dim chunks per value lane
constexpr int kFlashGdpChunkDims = 32;    // dims per chunk (khead <= 128)
constexpr int kFlashGdpChunkStride = 33;  // +1 pad: 4 chunks hit distinct banks
constexpr int kFlashGdpMaxU = 8;

__device__ __forceinline__ float GdpWarpSum(float v)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__global__ void GdpRecurrenceKernel(const __nv_bfloat16 *__restrict__ conv_out,
                                    const __nv_bfloat16 *__restrict__ decay_logits,
                                    const __nv_bfloat16 *__restrict__ beta_logits,
                                    const float *__restrict__ a_log,
                                    const float *__restrict__ dt_bias,
                                    int heads, int khead, int vhead, int U,
                                    float l2_eps, float scale,
                                    float decay_lower_bound,
                                    float *__restrict__ state,
                                    __nv_bfloat16 *__restrict__ out)
{
    __shared__ float qn[kFlashGdpChunks * kFlashGdpChunkStride];
    __shared__ float kn[kFlashGdpMaxU * kFlashGdpChunks * kFlashGdpChunkStride];
    __shared__ float decay_s;
    __shared__ float beta_s[kFlashGdpMaxU];
    __shared__ float wsum[8];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int qdim = heads * khead;
    const int kdim = heads * U * khead;
    const __nv_bfloat16 *q = conv_out + static_cast<int64_t>(h) * khead;
    const __nv_bfloat16 *kbase = conv_out + qdim +
                                 static_cast<int64_t>(h) * U * khead;
    const __nv_bfloat16 *vbase =
        conv_out + qdim + kdim + static_cast<int64_t>(h) * U * vhead;

    // The padded chunk slots (and every chunk past ceil(khead/32)) are read by
    // the register loop below, so clear the buffers first: uninitialised shared
    // memory is how a 0 * garbage term turned the synthetic decode into NaN.
    for (int i = tid; i < kFlashGdpChunks * kFlashGdpChunkStride;
         i += kFlashGdpThreads)
        qn[i] = 0.0f;
    {
        const int kn_floats = U * kFlashGdpChunks * kFlashGdpChunkStride;
        for (int i = tid; i < kn_floats; i += kFlashGdpThreads) kn[i] = 0.0f;
    }
    // ── shared prep: gates, q/k L2 normalisation ───────────────────────────
    if (tid == 0)
    {
        const float x = __bfloat162float(decay_logits[h]) + dt_bias[h];
        const float sp = x <= 20.0f ? log1pf(expf(x)) : x;
        float logdec = -expf(a_log[h]) * sp;
        // Flash gdp.decay.lower_bound = -20.0: clamp the log decay from below.
        if (decay_lower_bound > -1.0e30f && logdec < decay_lower_bound)
            logdec = decay_lower_bound;
        decay_s = expf(logdec);
    }
    if (tid < U) beta_s[tid] = SigmoidF32(__bfloat162float(beta_logits[h * U + tid]));
    // q L2 normalisation: threads 0..127 cover the dims (khead <= 128).
    float qv = (tid < khead) ? __bfloat162float(q[tid]) : 0.0f;
    wsum[tid >> 5] = GdpWarpSum(qv * qv);
    __syncthreads();
    {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float rstd = rsqrtf(ss + l2_eps);
        if (tid < khead)
            qn[(tid >> 5) * kFlashGdpChunkStride + (tid & 31)] =
                qv * rstd * scale;
    }
    for (int u = 0; u < U; ++u)
    {
        const __nv_bfloat16 *ku = kbase + static_cast<int64_t>(u) * khead;
        float kv = (tid < khead) ? __bfloat162float(ku[tid]) : 0.0f;
        __syncthreads();
        wsum[tid >> 5] = GdpWarpSum(kv * kv);
        __syncthreads();
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float rstd = rsqrtf(ss + l2_eps);
        if (tid < khead)
            kn[(u * kFlashGdpChunks + (tid >> 5)) * kFlashGdpChunkStride +
               (tid & 31)] = kv * rstd;
    }
    __syncthreads();

    // ── per-thread register state: v lane = tid/4, chunk = tid%4 ───────────
    const int v = tid >> 2;
    const int qc = tid & 3;
    const bool vvalid = v < vhead;
    const int vsafe = vvalid ? v : 0;
    const int dbase = qc * kFlashGdpChunkDims;
    float *stp = state + (static_cast<int64_t>(h) * vhead + vsafe) * khead;
    float st[kFlashGdpChunkDims];
#pragma unroll
    for (int r = 0; r < kFlashGdpChunkDims; ++r)
    {
        const int d = dbase + r;
        st[r] = (vvalid && d < khead) ? stp[d] : 0.0f;
    }
    for (int u = 0; u < U; ++u)
    {
        if (u == 0)
        {
            const float dec = decay_s;
#pragma unroll
            for (int r = 0; r < kFlashGdpChunkDims; ++r) st[r] *= dec;
        }
        const float *kn_u =
            kn + (u * kFlashGdpChunks + qc) * kFlashGdpChunkStride;
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < kFlashGdpChunkDims; ++r) dot += st[r] * kn_u[r];
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        const float vu =
            __bfloat162float(vbase[static_cast<int64_t>(u) * vhead + vsafe]);
        const float vnew = beta_s[u] * (vu - dot);
#pragma unroll
        for (int r = 0; r < kFlashGdpChunkDims; ++r) st[r] += vnew * kn_u[r];
    }
    const float *qn_q = qn + qc * kFlashGdpChunkStride;
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < kFlashGdpChunkDims; ++r) o += st[r] * qn_q[r];
    o += __shfl_xor_sync(0xFFFFFFFFu, o, 1);
    o += __shfl_xor_sync(0xFFFFFFFFu, o, 2);
    if (vvalid && qc == 0)
        out[static_cast<int64_t>(h) * vhead + v] = __float2bfloat16_rn(o);
#pragma unroll
    for (int r = 0; r < kFlashGdpChunkDims; ++r)
    {
        const int d = dbase + r;
        if (vvalid && d < khead) stp[d] = st[r];
    }
}

__global__ void GdpONormKernel(const __nv_bfloat16 *__restrict__ o,
                               const __nv_bfloat16 *__restrict__ gate,
                               const __nv_bfloat16 *__restrict__ weight,
                               int heads, int vhead, float eps,
                               __nv_bfloat16 *__restrict__ out)
{
    __shared__ float red[128];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = h * vhead;
    float x = 0.0f;
    if (tid < vhead)
    {
        const float ov = __bfloat162float(o[base + tid]);
        const float gv = __bfloat162float(gate[base + tid]);
        const float silu = gv * SigmoidF32(gv);
        x = ov * silu;
    }
    const float total = BlockSum(red, tid < vhead ? x * x : 0.0f, blockDim.x);
    if (tid < vhead)
    {
        const float rstd = rsqrtf(total / static_cast<float>(vhead) + eps);
        const float y = x * rstd * __bfloat162float(weight[base + tid]);
        out[base + tid] = __float2bfloat16_rn(y);
    }
}

// ── indexer / FP8 caches ────────────────────────────────────────────────────

__global__ void LayerNormF32Kernel(const float *__restrict__ x,
                                   const __nv_bfloat16 *__restrict__ w,
                                   const __nv_bfloat16 *__restrict__ b, int n,
                                   float eps, float *__restrict__ out)
{
    __shared__ float red[kBlock];
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) sum += x[i];
    const float mean = BlockSum(red, sum, blockDim.x) / static_cast<float>(n);
    float var = 0.0f;
    for (int i = tid; i < n; i += blockDim.x)
    {
        const float d = x[i] - mean;
        var += d * d;
    }
    const float v = BlockSum(red, var, blockDim.x) / static_cast<float>(n);
    const float rstd = rsqrtf(v + eps);
    for (int i = tid; i < n; i += blockDim.x)
    {
        const float normed = (x[i] - mean) * rstd;
        out[i] = normed * __bfloat162float(w[i]) + __bfloat162float(b[i]);
    }
}

__global__ void IndexerKWriteKernel(const float *__restrict__ k_raw,
                                    const __nv_bfloat16 *__restrict__ w,
                                    const __nv_bfloat16 *__restrict__ b,
                                    int dim, float eps, float amax_floor,
                                    float *__restrict__ k_cache, int pos)
{
    __shared__ float red[128];
    __shared__ float normed[256];
    const int tid = threadIdx.x;
    // Launched with blockDim = next_power_of_two(dim) (<= 128).
    const float x0 = tid < dim ? k_raw[tid] : 0.0f;
    // mean
    red[tid] = x0;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1)
    {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float mean = red[0] / static_cast<float>(dim);
    float sq = 0.0f;
    if (tid < dim)
    {
        const float d = x0 - mean;
        sq = d * d;
    }
    red[tid] = sq;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1)
    {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float rstd = rsqrtf(red[0] / static_cast<float>(dim) + eps);
    if (tid < dim)
    {
        float v = (x0 - mean) * rstd * __bfloat162float(w[tid]) +
                  __bfloat162float(b[tid]);
        // Reference casts the LayerNorm output to the input dtype (BF16)
        // before the FP8 quantisation.
        v = __bfloat162float(__float2bfloat16_rn(v));
        normed[tid] = v;
    }
    __syncthreads();
    float amax = 0.0f;
    if (tid < dim) amax = fabsf(normed[tid]);
    amax = BlockMax(red, amax, blockDim.x);
    const float scale = CeilPow2(fmaxf(amax, amax_floor) / 448.0f);
    if (tid < dim)
        k_cache[static_cast<int64_t>(pos) * dim + tid] =
            Fp8RoundTrip(normed[tid], scale);
}

__global__ void IndexerQPrepKernel(const float *__restrict__ q_raw,
                                   const float *__restrict__ weights,
                                   int n_heads, int head_dim,
                                   float weight_scale, float amax_floor,
                                   float *__restrict__ q_dequant,
                                   float *__restrict__ weights_scaled)
{
    __shared__ float red[256];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const float *qr = q_raw + static_cast<int64_t>(h) * head_dim;
    float *qd = q_dequant + static_cast<int64_t>(h) * head_dim;
    float amax = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x)
        amax = fmaxf(amax, fabsf(qr[d]));
    amax = BlockMax(red, amax, blockDim.x);
    const float scale = CeilPow2(fmaxf(amax, amax_floor) / 448.0f);
    for (int d = tid; d < head_dim; d += blockDim.x)
        qd[d] = Fp8RoundTrip(qr[d], scale);
    if (tid == 0)
        weights_scaled[h] = weights[h] * weight_scale;
}

__global__ void IndexerScoresKernel(const float *__restrict__ q_dequant,
                                    const float *__restrict__ weights_scaled,
                                    const float *__restrict__ k_cache,
                                    int n_tokens, int n_heads, int head_dim,
                                    float *__restrict__ scores)
{
    __shared__ float red[256];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float *kt = k_cache + static_cast<int64_t>(t) * head_dim;
    float acc = 0.0f;
    for (int h = 0; h < n_heads; ++h)
    {
        const float *qh = q_dequant + static_cast<int64_t>(h) * head_dim;
        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x)
            dot += qh[d] * kt[d];
        red[tid] = dot;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1)
        {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        if (tid == 0)
        {
            const float r = red[0] > 0.0f ? red[0] : 0.0f;
            acc += weights_scaled[h] * r;
        }
        __syncthreads();
    }
    if (tid == 0) scores[t] = acc;
}

__global__ void KvWriteKernel(const __half *__restrict__ k,
                              const __half *__restrict__ v, int head_dim,
                              int group_size, float *__restrict__ k_cache,
                              float *__restrict__ v_cache, int pos)
{
    const int ngroups = head_dim / group_size;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_parts = 2 * ngroups;
    if (warp >= total_parts) return;
    const bool is_v = warp >= ngroups;
    const int g = is_v ? warp - ngroups : warp;
    const __half *src = is_v ? v : k;
    float *dst = (is_v ? v_cache : k_cache) +
                 static_cast<int64_t>(pos) * head_dim + g * group_size;
    const int per_lane = group_size / 32;
    float vals[8];
    float amax = 0.0f;
    for (int j = 0; j < per_lane; ++j)
    {
        const int i = lane + j * 32;
        vals[j] = __half2float(src[g * group_size + i]);
        amax = fmaxf(amax, fabsf(vals[j]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float scale = CeilPow2(amax / 448.0f);
    for (int j = 0; j < per_lane; ++j)
    {
        const int i = lane + j * 32;
        dst[i] = Fp8RoundTrip(vals[j], scale);
    }
}

// Sparse MQA decode over the selected indices: 16 Q heads over one K/V head
// (NoPE, head_dim 256). Two kernels: (A) one warp per (head, key) computes the
// scaling dot and writes the per-head score, fully parallel across keys and
// heads; (B) one block per head computes the softmax normalisers and the
// weighted V sum, each thread owning one output dim and walking the keys in
// ascending order. Deterministic: fixed reduction trees, fixed key order.
//
// Why two kernels: the first flash-style rewrite packed everything into one
// block per head with 8 warps (16 blocks total on a 170-SM card) where each
// warp walked its keys serially; the per-key dependency chain (loads ->
// shuffle reduce -> expf -> acc) dominated and measured 245 us even after the
// register spill was fixed (STACK 64 -> 0). The former serial kernel cost
// 1.22 ms per launch at a 2048-token context (20.2 s of a 57.5 s trace) and
// grew linearly with context.
constexpr int kFlashMqaDimsPerLane = 8;   // head_dim <= 256
constexpr int kFlashMqaKeysPerBlock = 8;  // warps per block, one key each

__global__ void SparseMqaLogitsKernel(const __half *__restrict__ q,
                                      const float *__restrict__ k_cache,
                                      const int32_t *__restrict__ indices,
                                      int n_sel, int heads, int head_dim,
                                      int blocks_per_head, float scale,
                                      float *__restrict__ logits)
{
    const int head = static_cast<int>(blockIdx.x) / blocks_per_head;
    const int chunk = static_cast<int>(blockIdx.x) % blocks_per_head;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j = chunk * kFlashMqaKeysPerBlock + warp;
    if (j >= n_sel) return;
    const int idx = indices[j];
    float *dst = logits + static_cast<int64_t>(head) * n_sel + j;
    if (idx < 0)
    {
        if (lane == 0) *dst = -FLT_MAX;
        return;
    }
    const __half *qh = q + static_cast<int64_t>(head) * head_dim;
    const float *kt = k_cache + static_cast<int64_t>(idx) * head_dim;
    float dot = 0.0f;
#pragma unroll
    for (int r = 0; r < kFlashMqaDimsPerLane; ++r)
    {
        const int d = r * 32 + lane;
        if (d < head_dim) dot += __half2float(qh[d]) * kt[d];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    if (lane == 0) *dst = dot * scale;
}

// Pass B: one block per head computes the softmax normaliser and rewrites the
// scores in place as normalised weights.
__global__ void SparseMqaProbsKernel(float *__restrict__ logits, int n_sel)
{
    __shared__ float red[256];
    const int head = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    float *lg = logits + static_cast<int64_t>(head) * n_sel;
    float lmax = -FLT_MAX;
    for (int j = tid; j < n_sel; j += 256)
    {
        const float v = lg[j];
        if (v > lmax) lmax = v;
    }
    red[tid] = lmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1)
    {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    const float mx = red[0];
    float lsum = 0.0f;
    if (mx != -FLT_MAX)
    {
        for (int j = tid; j < n_sel; j += 256)
        {
            const float v = lg[j];
            const float p = (v == -FLT_MAX) ? 0.0f : __expf(v - mx);
            lsum += p;
            lg[j] = p;
        }
    }
    red[tid] = lsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1)
    {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float inv = red[0] > 0.0f ? 1.0f / red[0] : 0.0f;
    if (mx != -FLT_MAX)
        for (int j = tid; j < n_sel; j += 256) lg[j] *= inv;
}

// Pass C: weighted V sum over one key split of one head. Splitting the keys
// across 4 blocks multiplies the block count (16 -> 64) so the latency of the
// per-key value loads hides behind other warps; keys are walked in ascending
// order inside a split and the splits are summed in ascending order, so the
// result is deterministic. Unrolled by 8 so the broadcast weight/index loads
// and the per-dim value loads overlap. Invalid keys carry weight 0 and read
// row 0, so the multiply contributes zero.
constexpr int kFlashMqaKeySplits = 4;

__global__ void SparseMqaValueKernel(const float *__restrict__ probs,
                                     const float *__restrict__ v_cache,
                                     const int32_t *__restrict__ indices,
                                     int n_sel, int head_dim,
                                     float *__restrict__ partials)
{
    const int split = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= head_dim) return;
    const float *pr = probs + static_cast<int64_t>(head) * n_sel;
    const int chunk = (n_sel + kFlashMqaKeySplits - 1) / kFlashMqaKeySplits;
    const int j0 = split * chunk;
    const int j1 = (j0 + chunk) < n_sel ? (j0 + chunk) : n_sel;
    float acc = 0.0f;
    int j = j0;
    for (; j + 8 <= j1; j += 8)
    {
        float p[8];
        int ix[8];
        float vv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u)
        {
            p[u] = pr[j + u];
            const int idx = indices[j + u];
            ix[u] = idx < 0 ? 0 : idx;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u)
            vv[u] = v_cache[static_cast<int64_t>(ix[u]) * head_dim + tid];
#pragma unroll
        for (int u = 0; u < 8; ++u) acc += p[u] * vv[u];
    }
    for (; j < j1; ++j)
    {
        const int idx = indices[j];
        const int safe = idx < 0 ? 0 : idx;
        acc += pr[j] *
               v_cache[static_cast<int64_t>(safe) * head_dim + tid];
    }
    partials[(static_cast<int64_t>(split) * gridDim.y + head) * head_dim +
             tid] = acc;
}

// Pass D: sum the key-split partials in ascending split order.
__global__ void SparseMqaReduceKernel(const float *__restrict__ partials,
                                      int heads, int head_dim,
                                      float *__restrict__ out)
{
    const int head = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= head_dim) return;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kFlashMqaKeySplits; ++s)
        acc += partials[(static_cast<int64_t>(s) * heads + head) * head_dim +
                        tid];
    out[static_cast<int64_t>(head) * head_dim + tid] = acc;
}

__global__ void FillIndicesKernel(int32_t *__restrict__ indices, int n, int topk)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < topk;
         i += gridDim.x * blockDim.x)
        indices[i] = i < n ? i : -1;
}

inline int Grid(int64_t n) { return static_cast<int>((n + kBlock - 1) / kBlock); }

} // namespace

cudaError_t LaunchFlashEmbed(const __nv_bfloat16 *embed, int token,
                            float *streams, int H, int nstreams,
                            cudaStream_t stream)
{
    if (!embed || !streams || H <= 0 || nstreams <= 0)
        return cudaErrorInvalidValue;
    const int64_t total = static_cast<int64_t>(H) * nstreams;
    EmbedKernel<<<Grid(total), kBlock, 0, stream>>>(embed, token, streams, H,
                                                    nstreams);
    return cudaGetLastError();
}

cudaError_t LaunchFlashWideReadNorm(const float *streams,
                                   const float *read_logit,
                                   const __nv_bfloat16 *weight, int H,
                                   int n_streams, float eps, void *out,
                                   int out_dtype, cudaStream_t stream)
{
    if (!streams || !read_logit || !weight || !out || H <= 0 ||
        H > 16384 || n_streams <= 0 || n_streams > 8 || out_dtype < 0 ||
        out_dtype > 2)
        return cudaErrorInvalidValue;
    const bool vec = (H & 3) == 0 &&
                     (reinterpret_cast<uintptr_t>(streams) & 15u) == 0 &&
                     (reinterpret_cast<uintptr_t>(weight) & 7u) == 0 &&
                     (reinterpret_cast<uintptr_t>(out) &
                      (out_dtype == 0 ? 15u : 7u)) == 0;
    const size_t smem = (static_cast<size_t>((H + 3) & ~3) + 64) * sizeof(float);
    if (vec)
        WideReadNormVecKernel<<<1, kFlashWideReadThreads, smem, stream>>>(
            streams, read_logit, weight, H, n_streams, eps, out, out_dtype);
    else
        WideReadNormKernel<<<1, kFlashWideReadThreads, smem, stream>>>(
            streams, read_logit, weight, H, n_streams, eps, out, out_dtype);
    return cudaGetLastError();
}

cudaError_t LaunchFlashWideWrite(float *streams, const float *update,
                                const float *write_logit,
                                const float *retention_logit, int H,
                                int nstreams, float max_forget,
                                cudaStream_t stream)
{
    if (!streams || !update || !write_logit || !retention_logit || H <= 0 ||
        nstreams <= 0 || nstreams > 8)
        return cudaErrorInvalidValue;
    const int64_t total = static_cast<int64_t>(H) * nstreams;
    WideWriteKernel<<<Grid(total), kBlock, 0, stream>>>(
        streams, update, write_logit, retention_logit, H, nstreams,
        max_forget);
    return cudaGetLastError();
}

cudaError_t LaunchFlashBf16Gemv(const __nv_bfloat16 *w, const __nv_bfloat16 *x,
                               int N, int K, void *y, int out_kind,
                               cudaStream_t stream)
{
    if (!w || !x || !y || N <= 0 || K <= 0 || (K & 7) != 0 ||
        (out_kind != 0 && out_kind != 2))
        return cudaErrorInvalidValue;
    const int warps = 8;
    const int grid = (N + warps - 1) / warps;
    Bf16GemvKernel<<<grid, 256, 0, stream>>>(w, x, N, K, y, out_kind);
    return cudaGetLastError();
}

cudaError_t LaunchFlashCastF32ToF16(const float *src, int n, __half *dst,
                                   cudaStream_t stream)
{
    if (n <= 0) return cudaSuccess;
    if (!src || !dst) return cudaErrorInvalidValue;
    CastF32ToF16Kernel<<<Grid(n), kBlock, 0, stream>>>(src, n, dst);
    return cudaGetLastError();
}

cudaError_t LaunchFlashCastF32ToBf16(const float *src, int n,
                                    __nv_bfloat16 *dst, cudaStream_t stream)
{
    if (n <= 0) return cudaSuccess;
    if (!src || !dst) return cudaErrorInvalidValue;
    CastF32ToBf16Kernel<<<Grid(n), kBlock, 0, stream>>>(src, n, dst);
    return cudaGetLastError();
}

cudaError_t LaunchFlashRouterSelect(const float *logits, const float *bias,
                                   int E, int K, float routed_scale,
                                   int bias_on_logits, int32_t *out_ids,
                                   float *out_coeff, cudaStream_t stream)
{
    if (!logits || !bias || !out_ids || !out_coeff || E <= 0 || E > 4096 ||
        K <= 0 || K > 16 || (bias_on_logits != 0 && bias_on_logits != 1))
        return cudaErrorInvalidValue;
    constexpr int kSelThreads = 256;
    const size_t smem =
        (static_cast<size_t>(2) * E + 8 + 8 + 16 + 16) * sizeof(float);
    RouterSelectKernel<<<1, kSelThreads, smem, stream>>>(
        logits, bias, E, K, routed_scale, bias_on_logits, out_ids, out_coeff);
    return cudaGetLastError();
}

cudaError_t LaunchFlashClampedRelu2Half(__half *x, int64_t n, float clamp_scale,
                                       cudaStream_t stream)
{
    if (n <= 0) return cudaSuccess;
    if (!x || clamp_scale <= 0.0f) return cudaErrorInvalidValue;
    ClampedRelu2HalfKernel<<<Grid(n), kBlock, 0, stream>>>(x, n, clamp_scale);
    return cudaGetLastError();
}

cudaError_t LaunchFlashClampedRelu2HalfOut(const __half *in, __half *out,
                                           int64_t n, float clamp_scale,
                                           cudaStream_t stream)
{
    if (n <= 0) return cudaSuccess;
    if (!in || !out || clamp_scale <= 0.0f) return cudaErrorInvalidValue;
    ClampedRelu2HalfOutKernel<<<Grid(n), kBlock, 0, stream>>>(in, out, n,
                                                             clamp_scale);
    return cudaGetLastError();
}

cudaError_t LaunchFlashAccumScaledF32(float *dst, const float *src, float coeff,
                                     int n, cudaStream_t stream)
{
    if (n <= 0) return cudaSuccess;
    if (!dst || !src) return cudaErrorInvalidValue;
    AccumScaledF32Kernel<<<Grid(n), kBlock, 0, stream>>>(dst, src, coeff, n);
    return cudaGetLastError();
}

cudaError_t LaunchFlashWeightedSumF32(float *out, const float *rows,
                                     const float *coeff, int count, int n,
                                     cudaStream_t stream)
{
    if (n <= 0) return cudaSuccess;
    if (!out || !rows || !coeff || count <= 0 || count > 16)
        return cudaErrorInvalidValue;
    WeightedSumF32Kernel<<<Grid(n), kBlock, 0, stream>>>(out, rows, coeff,
                                                         count, n);
    return cudaGetLastError();
}

cudaError_t LaunchFlashRmsNormF32(const float *x, const __nv_bfloat16 *w, int n,
                                 float eps, float *out, cudaStream_t stream)
{
    if (n <= 0) return cudaSuccess;
    if (!x || !w || !out) return cudaErrorInvalidValue;
    RmsNormF32Kernel<<<1, kBlock, 0, stream>>>(x, w, n, eps, out);
    return cudaGetLastError();
}

cudaError_t LaunchFlashGdpConvUpdate(const __nv_bfloat16 *qraw,
                                    const __nv_bfloat16 *kraw,
                                    const __nv_bfloat16 *vraw,
                                    const __nv_bfloat16 *qw,
                                    const __nv_bfloat16 *kw,
                                    const __nv_bfloat16 *vw, int qdim,
                                    int kdim, int vdim, float *state,
                                    __nv_bfloat16 *out, cudaStream_t stream)
{
    if (!qraw || !kraw || !vraw || !qw || !kw || !vw || !state || !out ||
        qdim <= 0 || kdim <= 0 || vdim <= 0)
        return cudaErrorInvalidValue;
    const int dim = qdim + kdim + vdim;
    GdpConvUpdateKernel<<<Grid(dim), kBlock, 0, stream>>>(
        qraw, kraw, vraw, qw, kw, vw, qdim, kdim, vdim, state, out);
    return cudaGetLastError();
}

cudaError_t LaunchFlashGdpRecurrence(const __nv_bfloat16 *conv_out,
                                    const __nv_bfloat16 *decay_logits,
                                    const __nv_bfloat16 *beta_logits,
                                    const float *a_log, const float *dt_bias,
                                    int heads, int khead, int vhead, int U,
                                    float l2_eps, float scale,
                                    float decay_lower_bound, float *state,
                                    __nv_bfloat16 *out, cudaStream_t stream)
{
    if (!conv_out || !decay_logits || !beta_logits || !a_log || !dt_bias ||
        !state || !out || heads <= 0 || khead <= 0 || khead > 128 ||
        vhead <= 0 || vhead > 64 || U <= 0 || U > kFlashGdpMaxU)
        return cudaErrorInvalidValue;
    GdpRecurrenceKernel<<<heads, kFlashGdpThreads, 0, stream>>>(
        conv_out, decay_logits, beta_logits, a_log, dt_bias, heads, khead,
        vhead, U, l2_eps, scale, decay_lower_bound, state, out);
    return cudaGetLastError();
}

cudaError_t LaunchFlashGdpONorm(const __nv_bfloat16 *o,
                               const __nv_bfloat16 *gate,
                               const __nv_bfloat16 *weight, int heads,
                               int vhead, float eps, __nv_bfloat16 *out,
                               cudaStream_t stream)
{
    if (!o || !gate || !weight || !out || heads <= 0 || vhead <= 0 ||
        vhead > 128)
        return cudaErrorInvalidValue;
    GdpONormKernel<<<heads, 128, 0, stream>>>(o, gate, weight, heads, vhead, eps,
                                              out);
    return cudaGetLastError();
}

cudaError_t LaunchFlashLayerNormF32(const float *x, const __nv_bfloat16 *w,
                                   const __nv_bfloat16 *b, int n, float eps,
                                   float *out, cudaStream_t stream)
{
    if (n <= 0) return cudaSuccess;
    if (!x || !w || !b || !out) return cudaErrorInvalidValue;
    LayerNormF32Kernel<<<1, kBlock, 0, stream>>>(x, w, b, n, eps, out);
    return cudaGetLastError();
}

cudaError_t LaunchFlashIndexerKWrite(const float *k_raw,
                                    const __nv_bfloat16 *w,
                                    const __nv_bfloat16 *b, int dim, float eps,
                                    float amax_floor, float *k_cache, int pos,
                                    cudaStream_t stream)
{
    if (!k_raw || !w || !b || !k_cache || dim <= 0 || dim > 128)
        return cudaErrorInvalidValue;
    int threads = 1;
    while (threads < dim) threads <<= 1;
    if (threads < 32) threads = 32;
    IndexerKWriteKernel<<<1, threads, 0, stream>>>(k_raw, w, b, dim, eps,
                                                   amax_floor, k_cache, pos);
    return cudaGetLastError();
}

cudaError_t LaunchFlashIndexerQPrep(const float *q_raw, const float *weights,
                                   int n_heads, int head_dim,
                                   float weight_scale, float amax_floor,
                                   float *q_dequant, float *weights_scaled,
                                   cudaStream_t stream)
{
    if (!q_raw || !weights || !q_dequant || !weights_scaled || n_heads <= 0 ||
        head_dim <= 0 || head_dim > 128)
        return cudaErrorInvalidValue;
    IndexerQPrepKernel<<<n_heads, 128, 0, stream>>>(
        q_raw, weights, n_heads, head_dim, weight_scale, amax_floor, q_dequant,
        weights_scaled);
    return cudaGetLastError();
}

cudaError_t LaunchFlashIndexerScores(const float *q_dequant,
                                    const float *weights_scaled,
                                    const float *k_cache, int n_tokens,
                                    int n_heads, int head_dim, float *scores,
                                    cudaStream_t stream)
{
    if (n_tokens <= 0) return cudaSuccess;
    if (!q_dequant || !weights_scaled || !k_cache || !scores || n_heads <= 0 ||
        head_dim <= 0 || head_dim > 128)
        return cudaErrorInvalidValue;
    IndexerScoresKernel<<<n_tokens, 128, 0, stream>>>(
        q_dequant, weights_scaled, k_cache, n_tokens, n_heads, head_dim,
        scores);
    return cudaGetLastError();
}

cudaError_t LaunchFlashKvWrite(const __half *k, const __half *v, int head_dim,
                              int group_size, float *k_cache, float *v_cache,
                              int pos, cudaStream_t stream)
{
    if (!k || !v || !k_cache || !v_cache || head_dim <= 0 || group_size <= 0 ||
        group_size > 128 || group_size % 32 != 0 || head_dim % group_size != 0)
        return cudaErrorInvalidValue;
    const int warps = 2 * (head_dim / group_size);
    if (warps > 8) return cudaErrorInvalidValue;
    KvWriteKernel<<<1, warps * 32, 0, stream>>>(k, v, head_dim, group_size,
                                                k_cache, v_cache, pos);
    return cudaGetLastError();
}

cudaError_t LaunchFlashSparseMqa(const __half *q, const float *k_cache,
                                const float *v_cache, const int32_t *indices,
                                int n_sel, int heads, int head_dim, float scale,
                                float *logits_scratch, float *out,
                                cudaStream_t stream)
{
    if (!q || !k_cache || !v_cache || !indices || !logits_scratch || !out ||
        n_sel <= 0 || heads <= 0 || head_dim <= 0 || head_dim > 256)
        return cudaErrorInvalidValue;
    float *logits = logits_scratch;
    float *partials = logits_scratch +
                      static_cast<size_t>(heads) * static_cast<size_t>(n_sel);
    const int blocks_per_head =
        (n_sel + kFlashMqaKeysPerBlock - 1) / kFlashMqaKeysPerBlock;
    SparseMqaLogitsKernel<<<heads * blocks_per_head, 256, 0, stream>>>(
        q, k_cache, indices, n_sel, heads, head_dim, blocks_per_head, scale,
        logits);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    SparseMqaProbsKernel<<<heads, 256, 0, stream>>>(logits, n_sel);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    const dim3 value_grid(kFlashMqaKeySplits, heads);
    SparseMqaValueKernel<<<value_grid, 256, 0, stream>>>(
        logits, v_cache, indices, n_sel, head_dim, partials);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    SparseMqaReduceKernel<<<heads, 256, 0, stream>>>(partials, heads,
                                                     head_dim, out);
    return cudaGetLastError();
}

cudaError_t LaunchFlashFillIndices(int32_t *indices, int n, int topk,
                                  cudaStream_t stream)
{
    if (!indices || topk <= 0) return cudaErrorInvalidValue;
    FillIndicesKernel<<<Grid(topk), kBlock, 0, stream>>>(indices, n, topk);
    return cudaGetLastError();
}

} // namespace mistral_flash
} // namespace lsxcommon

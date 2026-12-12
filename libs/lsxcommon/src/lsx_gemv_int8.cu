// lsx_gemv_int8.cu — W8A16 decode GEMM (see include/lsxcommon/lsx_gemv.h).
//
// The `int8-w8a16` profile's decode path: int8 weight bytes dequantized with a
// per-output-row f32 scale, multiplied against 16-bit activations, accumulated
// in fp32. It is a variant of the neutral GEMV in lsx_gemv.cu and keeps its
// geometry EXACTLY — one warp per output row, K walked lane-strided, one
// fp32 warp-shuffle reduction — so:
//
//   * two runs are bit-identical (no atomics, no workspace, no heuristics);
//   * the same row computed in a seq==1 launch and in a seq==8 launch is
//     bit-identical, because nothing in the accumulation depends on grid.y;
//   * sm_86 and sm_87 produce the same bits, since neither the geometry nor the
//     arithmetic order reads a device property.
//
// There is no mixed s8 x f16 tensor-core instruction on GA10x, so this is
// deliberately NOT an MMA kernel: W8A16 is a storage win (quarter the bytes of
// bf16), not a compute win, and the prefill GEMM (RunW8A16Gemm) is where the
// tile path lives.

#include "lsxcommon/lsx_gemv.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace lsxcommon {
namespace gemv {

namespace {

__device__ __forceinline__ float ToF32(const __half v)
{
    return __half2float(v);
}
__device__ __forceinline__ float ToF32(const __nv_bfloat16 v)
{
    return __bfloat162float(v);
}
__device__ __forceinline__ float ToF32(const float v)
{
    return v;
}

template <int kOutKind>
__device__ __forceinline__ void StoreOut(void *y, int64_t i, float v)
{
    if constexpr (kOutKind == 0)
        static_cast<__half *>(y)[i] = __float2half_rn(v);
    else if constexpr (kOutKind == 1)
        static_cast<__nv_bfloat16 *>(y)[i] = __float2bfloat16_rn(v);
    else
        static_cast<float *>(y)[i] = v;
}

template <int kOutKind>
__device__ __forceinline__ float LoadOut(const void *y, int64_t i)
{
    if constexpr (kOutKind == 0)
        return __half2float(static_cast<const __half *>(y)[i]);
    else if constexpr (kOutKind == 1)
        return __bfloat162float(static_cast<const __nv_bfloat16 *>(y)[i]);
    else
        return static_cast<const float *>(y)[i];
}

template <typename XT, int kOutKind>
__global__ void GemvInt8Kernel(const int8_t *__restrict__ w,
                               const float *__restrict__ w_scale,
                               const XT *__restrict__ x, int seq, int N, int K,
                               float alpha, void *__restrict__ y, float beta)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int row = warp;
    const int s = blockIdx.y;
    if (row >= N || s >= seq) return;

    const int8_t *wr = w + static_cast<int64_t>(row) * K;
    const XT *xr = x + static_cast<int64_t>(s) * K;
    const float scale = w_scale[row];
    // Fixed order: dequantize (int8 code -> f32 via the row scale), then the
    // product, then the sum. Exactly two f32 multiplies per element.
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32)
        acc += (static_cast<float>(wr[k]) * scale) * ToF32(xr[k]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const int64_t o = static_cast<int64_t>(s) * N + row;
        float v = alpha * acc;
        if (beta != 0.0f) v += beta * LoadOut<kOutKind>(y, o);
        StoreOut<kOutKind>(y, o, v);
    }
}

template <typename XT, int kOutKind>
__global__ void GemvInt8ExpertKernel(
    const Int8WeightPtrRow *__restrict__ rows,
    const int32_t *__restrict__ expert_ids,
    const XT *__restrict__ x, int tokens, int N, int K, float alpha,
    void *__restrict__ y, float beta)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int row = warp;
    const int t = blockIdx.y;
    if (row >= N || t >= tokens) return;
    const int e = expert_ids[t];
    const int8_t *wr = rows[e].w + static_cast<int64_t>(row) * K;
    const float scale = rows[e].scale[row];
    const XT *xr = x + static_cast<int64_t>(t) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32)
        acc += (static_cast<float>(wr[k]) * scale) * ToF32(xr[k]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const int64_t o = static_cast<int64_t>(t) * N + row;
        float v = alpha * acc;
        if (beta != 0.0f) v += beta * LoadOut<kOutKind>(y, o);
        StoreOut<kOutKind>(y, o, v);
    }
}

template <typename XT, int kOutKind>
cudaError_t LaunchExperts(cudaStream_t stream,
                          const Int8WeightPtrRow *rows,
                          const int32_t *ids, const void *x, int tokens, int N,
                          int K, float alpha, void *y, float beta)
{
    constexpr int kThreads = 256;  // 8 warps/block, one row per warp
    constexpr int kRowsPerBlock = kThreads / 32;
    const int grid_x = (N + kRowsPerBlock - 1) / kRowsPerBlock;
    dim3 grid(grid_x, tokens);
    GemvInt8ExpertKernel<XT, kOutKind><<<grid, kThreads, 0, stream>>>(
        rows, ids, static_cast<const XT *>(x), tokens, N, K, alpha, y, beta);
    return cudaGetLastError();
}

template <typename XT, int kOutKind>
cudaError_t Launch(cudaStream_t stream, const int8_t *w, const float *w_scale,
                   const void *x, int seq, int N, int K, float alpha, void *y,
                   float beta)
{
    constexpr int kThreads = 256;  // 8 warps/block, one row per warp
    constexpr int kRowsPerBlock = kThreads / 32;
    const int grid_x = (N + kRowsPerBlock - 1) / kRowsPerBlock;
    dim3 grid(grid_x, seq);
    GemvInt8Kernel<XT, kOutKind><<<grid, kThreads, 0, stream>>>(
        w, w_scale, static_cast<const XT *>(x), seq, N, K, alpha, y, beta);
    return cudaGetLastError();
}

int OutKind(LxDtype dt)
{
    return dt == LxDtype::kF16 ? 0 : (dt == LxDtype::kBF16 ? 1 : 2);
}

template <typename XT>
cudaError_t DispatchOut(cudaStream_t stream, const int8_t *w,
                        const float *w_scale, const void *x, int seq, int N,
                        int K, float alpha, void *y, LxDtype ydt, float beta)
{
    switch (OutKind(ydt)) {
    case 0:
        return Launch<XT, 0>(stream, w, w_scale, x, seq, N, K, alpha, y, beta);
    case 1:
        return Launch<XT, 1>(stream, w, w_scale, x, seq, N, K, alpha, y, beta);
    default:
        return Launch<XT, 2>(stream, w, w_scale, x, seq, N, K, alpha, y, beta);
    }
}

template <typename XT>
cudaError_t DispatchOutExperts(cudaStream_t stream,
                               const Int8WeightPtrRow *rows,
                               const int32_t *ids, const void *x, int tokens,
                               int N, int K, float alpha, void *y,
                               LxDtype ydt, float beta)
{
    switch (OutKind(ydt)) {
    case 0:
        return LaunchExperts<XT, 0>(stream, rows, ids, x, tokens, N, K, alpha,
                                    y, beta);
    case 1:
        return LaunchExperts<XT, 1>(stream, rows, ids, x, tokens, N, K, alpha,
                                    y, beta);
    default:
        return LaunchExperts<XT, 2>(stream, rows, ids, x, tokens, N, K, alpha,
                                    y, beta);
    }
}

} // namespace

cudaError_t RunLxGemmVecInt8(cudaStream_t stream, const int8_t *w,
                             const float *w_scale, const void *x, int seq,
                             int N, int K, LxDtype xdt, float alpha, void *y,
                             LxDtype ydt, float beta)
{
    if (w == nullptr || w_scale == nullptr || x == nullptr || y == nullptr)
        return cudaErrorInvalidValue;
    if (seq <= 0 || N <= 0 || K <= 0) return cudaErrorInvalidValue;
    switch (xdt) {
    case LxDtype::kF16:
        return DispatchOut<__half>(stream, w, w_scale, x, seq, N, K, alpha, y,
                                   ydt, beta);
    case LxDtype::kBF16:
        return DispatchOut<__nv_bfloat16>(stream, w, w_scale, x, seq, N, K,
                                          alpha, y, ydt, beta);
    case LxDtype::kF32:
        return DispatchOut<float>(stream, w, w_scale, x, seq, N, K, alpha, y,
                                  ydt, beta);
    }
    return cudaErrorInvalidValue;
}

cudaError_t RunLxGemmVecInt8Experts(
    cudaStream_t stream, const Int8WeightPtrRow *rows,
    const int32_t *expert_ids, const void *x, int tokens, int N, int K,
    LxDtype xdt, float alpha, void *y, LxDtype ydt, float beta)
{
    if (rows == nullptr || expert_ids == nullptr || x == nullptr ||
        y == nullptr)
        return cudaErrorInvalidValue;
    if (tokens <= 0 || N <= 0 || K <= 0) return cudaErrorInvalidValue;
    switch (xdt) {
    case LxDtype::kF16:
        return DispatchOutExperts<__half>(stream, rows, expert_ids, x, tokens,
                                          N, K, alpha, y, ydt, beta);
    case LxDtype::kBF16:
        return DispatchOutExperts<__nv_bfloat16>(stream, rows, expert_ids, x,
                                                 tokens, N, K, alpha, y, ydt,
                                                 beta);
    case LxDtype::kF32:
        return DispatchOutExperts<float>(stream, rows, expert_ids, x, tokens, N,
                                         K, alpha, y, ydt, beta);
    }
    return cudaErrorInvalidValue;
}

} // namespace gemv
} // namespace lsxcommon

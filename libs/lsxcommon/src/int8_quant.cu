// int8_quant.cu — per-channel symmetric INT8 weight quantizer (see
// include/lsxcommon/int8_quant.h).
//
// One block per output row. The row's max |w| is reduced in a fixed order —
// warp shuffle tree, then an 8-warp shared-memory tree, no atomics — so the
// scale is bit-identical across runs and across devices. Quantisation then
// reuses the same block-strided element order, which makes the whole kernel a
// pure function of (src bytes, rows, cols, dtype).

#include "lsxcommon/int8_quant.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace lsxcommon {
namespace int8q {

namespace {

constexpr int kThreads = 256;           // 8 warps per block
constexpr int kWarps = kThreads / 32;
constexpr int kQMax = 127;              // symmetric: -128 is never emitted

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

__device__ __forceinline__ float WarpMax(float v)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xFFFFFFFFu, v, off);
        v = o > v ? o : v;
    }
    return v;
}

template <typename ST>
__global__ void QuantizeKernel(const ST *__restrict__ src, int rows, int cols,
                               int8_t *__restrict__ q,
                               float *__restrict__ scale)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const ST *sr = src + static_cast<int64_t>(row) * cols;

    __shared__ float warp_max[kWarps];

    float m = 0.0f;
    for (int k = threadIdx.x; k < cols; k += kThreads) {
        const float a = fabsf(ToF32(sr[k]));
        m = a > m ? a : m;
    }
    m = WarpMax(m);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp] = m;
    __syncthreads();

    if (warp == 0) {
        float v = lane < kWarps ? warp_max[lane] : 0.0f;
        v = WarpMax(v);
        if (lane == 0) warp_max[0] = v;
    }
    __syncthreads();

    const float max_abs = warp_max[0];
    // A zero row is a real case (a projection row that is masked out): scale 0
    // and all-zero codes, never a division by zero.
    const float s = max_abs > 0.0f ? max_abs / static_cast<float>(kQMax) : 0.0f;
    if (threadIdx.x == 0) scale[row] = s;

    int8_t *qr = q + static_cast<int64_t>(row) * cols;
    for (int k = threadIdx.x; k < cols; k += kThreads) {
        if (s <= 0.0f) {
            qr[k] = 0;
            continue;
        }
        // Divide rather than multiply by 1/s: the quotient is correctly rounded,
        // so `rint` decides on the true value and the error stays inside half a
        // step. A reciprocal multiply can land 0.006 of a step outside it on a
        // tie (measured: 0.0039418 vs the 1/254 = 0.0039370 bound), which is
        // exactly the kind of drift the profile's numeric note forbids.
        const float v = ToF32(sr[k]) / s;
        int qi = __float2int_rn(v);
        qi = qi > kQMax ? kQMax : (qi < -kQMax ? -kQMax : qi);
        qr[k] = static_cast<int8_t>(qi);
    }
}

template <typename ST>
cudaError_t Launch(cudaStream_t stream, const void *src, int rows, int cols,
                   Int8Plane out)
{
    QuantizeKernel<ST><<<rows, kThreads, 0, stream>>>(
        static_cast<const ST *>(src), rows, cols, out.q, out.scale);
    return cudaGetLastError();
}

} // namespace

cudaError_t RunInt8QuantizePerChannel(cudaStream_t stream, const void *src,
                                      int rows, int cols, LxDtype src_dtype,
                                      Int8Plane out)
{
    if (src == nullptr || out.q == nullptr || out.scale == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    if (out.rows != rows || out.cols != cols) return cudaErrorInvalidValue;
    if (out.q_bytes < static_cast<int64_t>(rows) * cols) {
        return cudaErrorInvalidValue;
    }
    if (out.scale_bytes < static_cast<int64_t>(rows) *
                               static_cast<int64_t>(sizeof(float))) {
        return cudaErrorInvalidValue;
    }

    switch (src_dtype) {
    case LxDtype::kF16:
        return Launch<__half>(stream, src, rows, cols, out);
    case LxDtype::kBF16:
        return Launch<__nv_bfloat16>(stream, src, rows, cols, out);
    case LxDtype::kF32:
        return Launch<float>(stream, src, rows, cols, out);
    }
    return cudaErrorInvalidValue;
}

// ── Table dequant (see int8_quant.h) ───────────────────────────────────────

namespace {

__global__ void int8_dequant_rows_kernel(const int8_t *__restrict__ q,
                                         const float *__restrict__ scale,
                                         __half *__restrict__ out, int rows,
                                         int cols, bool acc)
{
    const int64_t total = static_cast<int64_t>(rows) * cols;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(i / cols);
        const float v = static_cast<float>(q[i]) * scale[r];
        out[i] = acc ? __float2half_rn(__half2float(out[i]) + v)
                     : __float2half_rn(v);
    }
}

} // namespace

cudaError_t RunInt8DequantRows(cudaStream_t stream, const gemv::DenseWeight &w,
                               __half *out, bool acc)
{
    // A non-int8 handle is a caller bug, not a fallback: the whole point of the
    // handle is that it says which encoding it holds.
    if (!w.valid() || !w.is_int8() || out == nullptr) return cudaErrorInvalidValue;
    const int64_t total = static_cast<int64_t>(w.rows) * w.cols;
    if (total <= 0) return cudaErrorInvalidValue;
    const int block = 256;
    const int64_t want = (total + block - 1) / block;
    const int grid = static_cast<int>(want > 65535 ? 65535 : want);
    int8_dequant_rows_kernel<<<grid, block, 0, stream>>>(
        static_cast<const int8_t *>(w.d_data), w.d_scale, out, w.rows, w.cols,
        acc);
    return cudaGetLastError();
}

float Int8MaxAbsErrorBound(float max_abs_per_channel)
{
    if (!(max_abs_per_channel > 0.0f)) return 0.0f;
    // Half a step, plus one ulp of the f32 dequant multiply: the runtime
    // computes `q * scale` in f32, whose rounding can push |dequant - w| past
    // max_abs/254 on a tie (measured 1.00002x on one, see
    // tests/test_int8_quant.cu). A function that claims to BOUND the error has
    // to include that, or it is describing exact arithmetic the kernel does not
    // perform.
    return max_abs_per_channel * (0.5f / static_cast<float>(kQMax) +
                                  0x1p-23f);
}

} // namespace int8q
} // namespace lsxcommon

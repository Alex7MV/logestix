// Shared device math for the weight-streaming NVFP4 GEMV chains (qwen_moe
// batched chain + gemma routed chain, rounds 19b/21). One source of truth
// for the byte/nibble/scale-block contract so both suites exercise the same
// code: byte j of a uint4 chunk holds elements 2j (low nibble) / 2j+1 (high
// nibble); elements 0..15 of each 32-element chunk decode with scale block
// sb, elements 16..31 with sb+1.
#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "nvfp4_codec.h"

namespace lsxcommon {
namespace nvfp4gemv {

// Dot product of one packed NVFP4 row against an FP16 activation row.
// `kb` is the K-slice base element (multiple of 32), `chunks` counts
// 32-element units owned by this lane stratum; caller reduces lanes via
// shfl afterwards. Deterministic: fixed loop partitioning, FP32 accumulate.
__device__ __forceinline__ float GemvDotRow(
    const __half *__restrict__ x, const uint8_t *__restrict__ wrow,
    const uint8_t *__restrict__ srow, int kb, int chunks, int lane)
{
    float acc = 0.0f;
    const uint4 *wv = reinterpret_cast<const uint4 *>(wrow + (kb >> 1));
    const bool x_vec =
        (reinterpret_cast<uintptr_t>(x) & 3u) == 0;
    for (int c = lane; c < chunks; c += 32) {
        const uint4 pw = wv[c];
        const uint8_t *pb = reinterpret_cast<const uint8_t *>(&pw);
        const int sb = (kb >> 4) + 2 * c;
        const float sc0 = gpu::nvfp4::E4M3ScaleToFloat(srow[sb]);
        const float sc1 = gpu::nvfp4::E4M3ScaleToFloat(srow[sb + 1]);
        const int xb = kb + c * 32;
        const __half2 *xh =
            x_vec ? reinterpret_cast<const __half2 *>(x + xb) : nullptr;
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const float scl = (b < 8) ? sc0 : sc1;
            float xv0, xv1;
            if (x_vec) {
                const __half2 pair = xh[b];
                xv0 = __half2float(pair.x);
                xv1 = __half2float(pair.y);
            } else {
                xv0 = __half2float(x[xb + 2 * b]);
                xv1 = __half2float(x[xb + 2 * b + 1]);
            }
            acc += xv0 * gpu::nvfp4::E2M1Value(pb[b] & 0xF) * scl;
            acc += xv1 * gpu::nvfp4::E2M1Value(pb[b] >> 4) * scl;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;   // tree totals are meaningful on every lane
}

// Exact BF16-dequant dot product in RunLxGemmVec's lane-strided K order.
// One warp owns one output row; lane l consumes k = l, l+32, l+64, ... and
// the fixed __shfl_down_sync tree below is the same one GemvKernel uses, so
// the result is bit-identical to Nvfp4DequantKernel followed by RunLxGemmVec.
// The packed bytes and scale bytes are loaded warp-cooperatively (4 + 2
// bytes per 32-element step) instead of once per lane, then distributed with
// shuffles; this changes no arithmetic.
__device__ __forceinline__ float GemvDotRowExactBf16(
    const __nv_bfloat16 *__restrict__ x, const uint8_t *__restrict__ wrow,
    const uint8_t *__restrict__ srow, float global_scale, int K, int lane)
{
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        uint32_t word = 0;
        if (lane < 4) {
            word = reinterpret_cast<const uint32_t *>(
                wrow + (k0 >> 1))[lane];
        }
        const uint32_t packed_word =
            __shfl_sync(0xffffffffu, word, (lane >> 1) >> 2);
        const uint8_t byte =
            static_cast<uint8_t>(packed_word >> (((lane >> 1) & 3) * 8));
        const int nib = (lane & 1) ? (byte >> 4) : (byte & 0xF);
        float scale = 0.0f;
        if (lane < 2) {
            const uint8_t sb = srow[(k0 >> 4) + lane];
            scale = gpu::nvfp4::E4M3ScaleToFloat(sb) * global_scale;
        }
        scale = __shfl_sync(0xffffffffu, scale, lane >> 4);
        const float w = gpu::nvfp4::E2M1Value(nib) * scale;
        const __nv_bfloat16 wb = __float2bfloat16_rn(w);
        acc += __bfloat162float(wb) * __bfloat162float(x[k0 + lane]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

} // namespace nvfp4gemv
} // namespace lsxcommon

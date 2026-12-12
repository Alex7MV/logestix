#pragma once

// Model-neutral, DEVICE-INDEPENDENT matrix-vector product for decode shapes.
//
// Replaces cuBLAS GEMV for the C-exact (R3) paths: cuBLAS heuristics select
// their algorithm by SM count / clocks / workspace, so two GPUs of the same
// supported set can produce different bits (numeric-contract §1.1.1). This
// kernel uses a fixed geometry (one warp per output row, lane-strided K,
// deterministic fp32 warp-shuffle reduction) that does not depend on any
// device property, and never allocates a workspace.

#include <cuda_runtime.h>

#include <cstdint>

namespace lsxcommon {
namespace gemv {

// kI8 exists only for a WEIGHT handle (DenseWeight::dtype): it says "these bytes
// are symmetric int8 codes and the row scales are in d_scale". The neutral
// entries below reject it — an int8 weight goes through RunLxGemmVecInt8 or
// RunW8A16Gemm, which is what RunWeightGemm dispatches to.
enum class LxDtype { kF16, kBF16, kF32, kI8 };

// y[s][n] = alpha * sum_k W[n][k] * x[s][k] + beta * y[s][n]
//   W: [N, K] row-major, dtype wdt
//   x: [seq, K] row-major, dtype xdt
//   y: [seq, N] row-major, dtype ydt
// Stream-ordered; no workspace. K is walked with a fixed warp-strided order.
cudaError_t RunLxGemmVec(cudaStream_t stream, const void *w, const void *x,
                         int seq, int N, int K, LxDtype wdt, LxDtype xdt,
                         float alpha, void *y, LxDtype ydt, float beta);

// ── A weight kept in its high-precision storage encoding ──────────────────
//
// The bf16 codec profile stores weights as the BF16 planes the checkpoint held
// (design §2.6), so a loader must be able to hand the GEMV above a device buffer
// of `LxDtype` samples instead of NVFP4 nibbles + scales. This is that handle:
// shape and device pointer only — no dequantization, no scales, nothing to
// reconstruct, because the value is stored.
//
// POD on purpose: it lives in layer-weight structs that .cu TUs include.
struct DenseWeight {
    const void *d_data = nullptr;
    int rows = 0;   // N: output features
    int cols = 0;   // K: input features
    LxDtype dtype = LxDtype::kBF16;
    // int8-w8a16 only: one f32 scale per output row (see int8_quant.h). Null for
    // every other encoding, so `valid()` below distinguishes "an int8 plane" from
    // "an int8 plane whose scales were never loaded" — the second must fail
    // loudly rather than multiply codes by a garbage scale.
    const float *d_scale = nullptr;

    // A projection is present only when all of them are meaningful. A default
    // DenseWeight is "absent", which is how a loader says "this tree has the
    // other encoding" without a separate flag.
    bool valid() const
    {
        return d_data != nullptr && rows > 0 && cols > 0 &&
               (dtype != LxDtype::kI8 || d_scale != nullptr);
    }
    bool is_int8() const { return dtype == LxDtype::kI8; }
};

// Same result, but W is stored [K, N] (K-major): y[s][n] = sum_k x[s][k]*W[k][n].
cudaError_t RunLxGemmVecWT(cudaStream_t stream, const void *w, const void *x,
                           int seq, int N, int K, LxDtype wdt, LxDtype xdt,
                           float alpha, void *y, LxDtype ydt, float beta);

// ── W8A16: the int8-w8a16 profile's decode GEMM ───────────────────────────
//
// y[s][n] = alpha * sum_k (w[n*K + k] * w_scale[n]) * x[s][k] + beta * y[s][n]
//
//   w        [N, K] row-major int8 codes (symmetric, see int8_quant.h)
//   w_scale  [N] fp32, one scale per output row
//   x        [seq, K], f16 or bf16 — activations are NEVER quantized
//   y        [seq, N], f16 / bf16 / f32
//
// Same fixed geometry as RunLxGemmVec above: one warp per output row, lane-
// strided K, deterministic fp32 warp-shuffle reduction, no workspace, and no
// algorithm choice based on any device property. The dequantization is two f32
// multiplies per element in a fixed order, so this kernel's bits are a pure
// function of its inputs — R3 across the {sm_86, sm_87} set.
//
// The signature mirrors RunLxGemmVec with `w_scale` inserted after `w`; a
// different argument order is how a family ends up with two GEMV conventions.
cudaError_t RunLxGemmVecInt8(cudaStream_t stream, const int8_t *w,
                             const float *w_scale, const void *x, int seq,
                             int N, int K, LxDtype xdt, float alpha, void *y,
                             LxDtype ydt, float beta);

// ── MoE expert-pointer form ────────────────────────────────────────────────
//
// `rows[e]` names expert e's [N,K] row-major int8 plane and its N f32 row
// scales. Token t uses expert `expert_ids[t]` (device memory), so a top-1 or
// top-k router's ids stay on the device and no host round-trip or per-token
// synchronisation is needed. Geometry and arithmetic are exactly the same as
// RunLxGemmVecInt8: one warp per (token, output row), lane-strided K, one f32
// warp-shuffle reduction. This is the int8-w8a16 counterpart of the NVFP4
// expert-batch entry, in the same model-neutral layer.
struct Int8WeightPtrRow {
    const int8_t *w = nullptr;
    const float *scale = nullptr;
};

cudaError_t RunLxGemmVecInt8Experts(
    cudaStream_t stream, const Int8WeightPtrRow *rows,
    const int32_t *expert_ids, const void *x, int tokens, int N, int K,
    LxDtype xdt, float alpha, void *y, LxDtype ydt, float beta);

} // namespace gemv
} // namespace lsxcommon

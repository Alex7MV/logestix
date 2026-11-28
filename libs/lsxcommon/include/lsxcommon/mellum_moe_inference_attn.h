#pragma once

// Mellum2 attention: one launcher serving BOTH layer kinds.
//
// The sliding layers and the full-attention layers differ in exactly two
// arguments — `window` (1024 or 0) and which precomputed rope table is passed —
// so the kernel takes them as parameters instead of branching on a layer-type
// enum. Two rotary tables is the structural delta of this checkpoint: plain RoPE
// theta 500000 on the 21 sliding layers, YaRN + attention_factor on the 7 full
// ones. Mixing them keeps the output fluent and wrong, so the tables are built
// once per session from `mellum_moe_device_math.h` and handed in here.
//
// Header is .cu-reachable: no absl, no Arrow, no logging.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_kv_cache.h"

namespace lsxcommon {
namespace mellum {

// Per-layer attention weights (device). Projections are NVFP4; every norm is
// FP16 plain-weight form (out = rmsnorm(x) * w).
struct MellumAttnWeights {
    lsx_nvfp4::LsxNvfp4Weight q;   // [NH*HD, H]
    lsx_nvfp4::LsxNvfp4Weight k;   // [NKV*HD, H]
    lsx_nvfp4::LsxNvfp4Weight v;   // [NKV*HD, H]
    lsx_nvfp4::LsxNvfp4Weight o;   // [H, NH*HD]
    const __half *d_q_norm = nullptr;   // [HD]
    const __half *d_k_norm = nullptr;   // [HD]
};

// Scratch the launcher needs (caller-provided arena slices, FP16 unless noted).
struct MellumAttnScratch {
    __half *d_q = nullptr;        // [seq, NH, HD]
    __half *d_k = nullptr;        // [seq, NKV, HD]
    __half *d_v = nullptr;        // [seq, NKV, HD]
    __half *d_attn = nullptr;     // [seq, NH, HD]
};

// Precomputed rope table slice: cos/sin as [positions][rotary_dim].
struct MellumRopeTableDev {
    const float *d_cos = nullptr;
    const float *d_sin = nullptr;
    int rotary_dim = 128;
};

// ── Numeric primitives (exposed so the parity tests can pin each one) ──────

// Per-head RMSNorm over head_dim, weight form (out = x/rms(x) * w), eps 1e-6.
// x is [rows, head_dim] in place; w is [head_dim] FP16.
cudaError_t RunMellumHeadNorm(cudaStream_t stream, __half *x, const __half *w,
                              int rows, int head_dim);

// Rotate-half RoPE from a precomputed table, applied in place to q
// ([seq, heads, head_dim]); cos/sin are [positions][head_dim] and the position
// for row t is kv_base + t.
cudaError_t RunMellumRopeTable(cudaStream_t stream, __half *q, int seq,
                               int heads, int head_dim, const float *d_cos,
                               const float *d_sin, int kv_base);

// Causal GQA attention restricted to [WindowStart(pos, window), pos] per query
// row (window <= 0 = full). q [seq, heads, head_dim]; k/v are the KV cache of
// this layer addressed through `geom` (a single-layer slice: layers == 1, so
// the base pointer already points at the layer's rows), with the query row's
// position at kv_base + t; out [seq, heads, head_dim].
//
// The cache is NEVER indexed with a hand-rolled `pos * kv_heads * head_dim`:
// the strides come from KvCacheGeometry, so choosing head-major instead of
// pos-major is a change of two numbers (see lsx_kv_cache.h). Deterministic:
// block-wide reduction in a fixed order, no atomics.
cudaError_t RunMellumWindowedAttn(cudaStream_t stream, const __half *q,
                                  const __half *k, const __half *v, __half *out,
                                  int seq, int heads, int head_dim, int kv_heads,
                                  float scale, int kv_base, int window,
                                  const KvCacheGeometry &geom);

// Runs one attention layer into `d_out` (the residual is added by the caller):
//   1. q/k/v projections (NVFP4 GEMM, FP32 accumulate)
//   2. per-head RMSNorm over head_dim on q and k (weight form, eps 1e-6)
//   3. rotate-half RoPE from the table at the ABSOLUTE position kv_base + t
//   4. GQA causal attention limited to [WindowStart(pos, window), pos]
//   5. KV rows written into kv_k/kv_v at kv_base + t
//   6. o_proj (NVFP4 GEMM)
cudaError_t RunMellumAttention(cudaStream_t stream,
                               const MellumAttnWeights &w, int seq, int hidden,
                               int heads, int kv_heads, int head_dim,
                               const __half *d_normed,
                               const MellumAttnScratch &scratch,
                               const MellumRopeTableDev &rope, int kv_base,
                               int window, float scale, __half *kv_k,
                               __half *kv_v, const KvCacheGeometry &geom,
                               __half *d_out);

} // namespace mellum
} // namespace lsxcommon

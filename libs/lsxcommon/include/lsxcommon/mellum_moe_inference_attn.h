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
#include "lsxcommon/mellum_moe_load.h"  // MellumAttnWeights

namespace lsxcommon {
namespace mellum {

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
// `ring_rows` selects the cache's addressing mode. 0 = absolute: cached
// position j lives in row j (the full-attention layers, which see everything).
// > 0 = ring: position j lives in row j % ring_rows, which is how the SLIDING
// layers bound their storage to the window instead of the whole context. A ring
// is only correct when ring_rows >= window, and the launcher refuses otherwise:
// a ring smaller than the window would silently attend to overwritten rows.
cudaError_t RunMellumWindowedAttn(cudaStream_t stream, const __half *q,
                                  const __half *k, const __half *v, __half *out,
                                  int seq, int heads, int head_dim, int kv_heads,
                                  float scale, int kv_base, int window,
                                  const KvCacheGeometry &geom,
                                  int ring_rows = 0);

// Where a cached position lives in `kv` (the SAME mapping the attention kernel
// uses, exported so the append path cannot disagree with the read path).
// ring_rows == 0 -> the absolute row.
inline int64_t MellumKvRow(int64_t pos, int ring_rows)
{
    return ring_rows > 0 ? (pos % ring_rows) : pos;
}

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
                               int ring_rows, __half *d_out);

} // namespace mellum
} // namespace lsxcommon

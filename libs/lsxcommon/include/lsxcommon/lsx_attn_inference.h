#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_inference_load.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/token_stream.h"

namespace lsxcommon {
namespace attn {

// Persistent per-session incremental KV cache for the hybrid
// linear+full-attention decoders. Neutral: every dimension arrives as a
// scalar through KvGeometry, so the cache is not tied to a model passport.
// A non-null cache handed to a generation driver turns the loop into a
// uniform one-token-per-step stream: fresh sessions allocate (kv_rows == 0),
// later calls continue at kv_rows with prompt = {last_tok}. Full-attention
// k/v rows live in [max_total][NKV*HD] buffers (one per full-attn layer);
// linear-attention layers keep their raw qkv history [max_total][KD*2+VD]
// (for the causal conv1d) plus the persistent GatedDeltaNet col accumulator
// [nv*vd*kd] floats. Growth is handled by EnsureCapacity.
struct KvCache {
    __half *d_kv_k = nullptr;        // [num_full][max_total][NKV*HD]
    __half *d_kv_v = nullptr;        // [num_full][max_total][NKV*HD]
    __half *d_qkv = nullptr;         // [num_linear][max_total][KD*2+VD]
    float  *d_col = nullptr;         // [num_linear][nv*vd*kd]  (zero-initialized)
    int32_t last_tok = -1;
    int kv_rows = 0;                 // rows written so far (== global pos base)
    int max_total = 0;
    int num_linear_layers = 0;
    int num_full_layers = 0;
    int64_t cache_bytes = 0;

    bool allocated() const { return d_kv_k != nullptr; }
    std::uint64_t Bytes() const { return static_cast<std::uint64_t>(cache_bytes); }

    cudaError_t Allocate(const KvGeometry &geom, int max_total,
                         cudaStream_t stream);
    cudaError_t EnsureCapacity(const KvGeometry &geom, int needed,
                               cudaStream_t stream);
    void Free();
};

// Output of a neutral generation driver (token stream + last-row logits).
struct GenerationResult {
    bool ok = false;
    std::string error_msg;
    std::vector<int32_t> tokens;
    int32_t first_token = -1;
    std::vector<float> final_logits;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    std::uint64_t resident_bytes = 0;
    bool eos_terminated = false;
};

} // namespace attn
namespace qwen {

// Result of the shared incremental-session policy (model-unification 2026-08):
// a request whose input_ids exactly match the previous call's generated tail
// continues the session KV cache from {kv_last_tok}; anything else starts a
// fresh session with the full request as prefill input.
struct SessionDecision {
    bool is_continuation = false;
    std::vector<int32_t> gen_input;  // {kv_last_tok} on continuation
};

inline SessionDecision DecideSession(bool kv_allocated, int32_t kv_last_tok,
                                     const std::vector<int32_t> &session_tail,
                                     const std::vector<int32_t> &req_input_ids)
{
    SessionDecision d;
    d.is_continuation = kv_allocated && !session_tail.empty() &&
                        req_input_ids == session_tail;
    if (d.is_continuation)
        d.gen_input = std::vector<int32_t>{kv_last_tok};
    else
        d.gen_input = req_input_ids;
    return d;
}

// ── Numeric kernels (TDD-testable, FP16 in / FP16 or FP32 out) ──────────────

// RMSNorm, offset-weight form: out = rmsnorm(x) * (1 + w), eps=1e-6.
// x: [rows, hidden], w: [hidden], out: [rows, hidden].
cudaError_t RunAttnRMSNorm(
    cudaStream_t stream, const __half *x, const __half *w,
    __half *out, int rows, int hidden, double eps);

// Computes cos/sin for partial rotary on the first `rotary_dim` dims.
// positions: [seq] int32, cos/sin: [seq, rotary_dim] FP16.
cudaError_t RunAttnRopeCosSin(
    cudaStream_t stream, const int32_t *positions, int seq, int rotary_dim,
    double theta, __half *cos, __half *sin);

// Partial rotary (HF rotate_half pairing: dims j and j+rot/2 form a pair):
// rotates the first `rotary_dim` of `head_dim` dims per (seq,head) pair,
// pass-through the rest. q: [seq, q_heads, head_dim],
// k: [seq, k_heads, head_dim] (GQA: q_heads=NH, k_heads=NKV).
cudaError_t RunAttnPartialRope(
    cudaStream_t stream, const __half *q, const __half *k,
    const __half *cos, const __half *sin,
    __half *q_out, __half *k_out,
    int seq, int q_heads, int k_heads, int head_dim, int rotary_dim);

// Same-heads convenience overload (q_heads = k_heads = heads).
cudaError_t RunAttnPartialRope(
    cudaStream_t stream, const __half *q, const __half *k,
    const __half *cos, const __half *sin,
    __half *q_out, __half *k_out,
    int seq, int heads, int head_dim, int rotary_dim);

// ── Inference entry points (operate on QwenPinnedWeights) ──────────────────

// Token embedding: out[t][h] = embed[ids[t]][h].
cudaError_t RunAttnEmbed(cudaStream_t stream, const __half *d_embed,
                         const int32_t *d_ids, __half *d_out,
                         int seq, int hidden);

// The same gather when the table is stored BF16 (a `bf16` / `int8-w8a16` tree
// keeps the checkpoint's own planes). Reading it directly avoids materialising a
// `V*H` FP16 copy of the table — 2.03 GiB for Qwen3.5-9B's 248320 x 4096
// vocabulary, which does not exist to spare on a 16 GiB Jetson.
cudaError_t RunAttnEmbedBf16(cudaStream_t stream, const __nv_bfloat16 *d_embed,
                             const int32_t *d_ids, __half *d_out,
                             int seq, int hidden);

// NVFP4 dense GEMM: y[t][n] = sum_k x[t*K+k] * dequant(packed[n*K+k], scales, gs).
// x: [seq, K] FP16; packed: [N*K/2] nibble-packed E2M1 (row-major [N, K]);
// scales: [N*K/16] E8M0 per-16 block floats; gs: global scale. y: [seq, N] FP16
// (FP32 accumulate). Dispatches to a shared-memory tile kernel for N>=8 && K>=16,
// else a per-element kernel for tiny shapes. Numeric contract: FP32 accumulate,
// k-order free.
// Blackwell tensor-core fast-path toggle (audit Phase 3): when enabled,
// lsx_nvfp4::RunLsxNvfp4Gemm dispatches to the sm_120a mxf4nvf4 kernel for supported
// shapes and falls back to the scalar path otherwise. Default off.
// Qwen-named shims over the model-neutral NVFP4 routing state
// (lsxcommon/lsx_inference_nvfp4.h). New code should use lsx_nvfp4:: names
// directly; these keep the qwen-family call sites stable.
inline void SetQwenTcFastMath(bool on) { lsx_nvfp4::SetLsxTcFastMath(on); }
inline bool QwenTcFastMath() { return lsx_nvfp4::LsxTcFastMath(); }
inline void SetQwenSeq1Gemv(bool on) { lsx_nvfp4::SetLsxSeq1Gemv(on); }
inline bool QwenSeq1Gemv() { return lsx_nvfp4::LsxSeq1Gemv(); }
inline bool QwenGemmLarge() { return lsx_nvfp4::LsxGemmLarge(); }
inline bool QwenGemmLargeActive() { return lsx_nvfp4::LsxGemmLargeActive(); }

// Model-independence guard (AGENTS.md: models are independent): every model
// asserts its OWN fast_math policy for the duration of Infer/SelfCheck via
// lsx_nvfp4::LsxFastMathScope — the last-constructed model's config must not
// leak into another model's kernel selection.
using QwenFastMathScope = lsx_nvfp4::LsxFastMathScope;

// NVFP4 GEMM moved to the model-neutral layer; qwen-named aliases keep the
// dense/moe call sites unchanged.

// lsx_nvfp4::LsxNvfp4Weight is an alias of lsx_nvfp4::LsxNvfp4Weight; the launcher is
// the single model-neutral definition (a same-signature inline shim here
// would make unqualified calls ambiguous).
using lsx_nvfp4::LaunchNvfp4Gemm;

// Full attention layer: input RMSNorm -> qkv projections (NVFP4 dequant GEMM)
// -> q/k per-head norm -> partial rope -> GQA causal attention -> output gate
// -> o_proj. All buffers caller-provided (see RunQwenGeneration arena layout).
// `kv_base` offsets the k/v write rows and the causal attention bound so the
// kernel can append into a persistent KV cache (incremental decode).
cudaError_t RunAttnFullAttention(
    cudaStream_t stream,
    const attn::LayerWeights &lw, const attn::AttnGeometry &geo, int seq,
    const __half *d_normed, __half *d_out,
    __half *d_qc, __half *d_q, __half *d_gate,
    __half *d_k, __half *d_v, __half *d_attn,
    __half *d_cos, __half *d_sin, int32_t *d_pos,
    int kv_base = 0);

// Linear (GatedDeltaNet) attention layer: in_proj qkv (NVFP4 dequant GEMM) ->
// causal conv1d -> gated delta rule (recurrent) -> RMSNormGated -> out_proj.
// Buffers caller-provided (halves unless noted):
//   d_qkv: [seq, KD*2+VD], d_z: [seq,VD], d_ab: [seq*nv*2] (a then b),
//   d_g: [seq*nv] float decay, d_beta: [seq*nv] float beta,
//   d_conv: [seq, KD*2+VD], d_core: [seq,VD], d_gated: [seq,VD].
// `kv_base` offsets the conv1d history read (rows [kv_base..kv_base+seq) of
// d_qkv) for incremental decode; `d_gd_state` (per-linear-layer slice of the
// GatedDeltaNet col accumulator) seeds the recurrence and is written back by
// the last row's block when non-null.
cudaError_t RunAttnLinearAttention(
    cudaStream_t stream,
    const attn::LayerWeights &lw, const attn::AttnGeometry &geo, int seq,
    const __half *d_normed, __half *d_out,
    __half *d_qkv, __half *d_z, __half *d_ab,
    float *d_g, float *d_beta,
    __half *d_conv, __half *d_core, __half *d_gated,
    int kv_base = 0, float *d_gd_state = nullptr);

// Linear-attention layer with a fused front-end (F1 qkv+conv1d+l2norm, F2
// z+a+b+prep_gating), reducing the split path's 8 front launches to 2. The
// gated-delta recurrence, RMSNormGated, and out_proj tail are unchanged.
// Call signature and scratch layout identical to RunAttnLinearAttention.
cudaError_t RunAttnFusedLinearAttnKernel(
    cudaStream_t stream,
    const attn::LayerWeights &lw, const attn::AttnGeometry &geo, int seq,
    const __half *d_normed, __half *d_out,
    __half *d_qkv, __half *d_z, __half *d_ab,
    float *d_g, float *d_beta,
    __half *d_conv, __half *d_core, __half *d_gated,
    int kv_base = 0, float *d_gd_state = nullptr,
    bool use_sigmoid_gate = false);

// Scaled dot-product causal attention (GQA), FP16 in/out, FP32 accumulate.
// q: [seq, heads, head_dim]; k/v: [seq * kv_heads, head_dim] base rows where
// the kv row for attended index s is (s * kv_heads + kvh) * head_dim;
// kv_base offsets the attended rows (s in [0, kv_base+t]) for a persistent
// cache; out: [seq, heads, head_dim]. Dispatches to the block-wide chunked
// parallel-softmax kernel; this is the numeric entry for the kernel alone
// (the high-level RunAttnFullAttention adds projections/RoPE/gate).
cudaError_t RunAttnFullAttnKernel(
    cudaStream_t stream,
    const __half *q, const __half *k, const __half *v, __half *out,
    int seq, int heads, int head_dim, int kv_heads, float scale,
    int kv_base);

// Split-KV decode attention (seq == 1, long context): flash-decode two-kernel
// path. The legacy single-block kernel is memory-latency bound at one block
// per head — its per-step cost grows linearly with the KV length (~2.3 us per
// position per step on 35B-A3B). The split path fixes the chunk geometry
// (512-row chunks, ascending chunk combine) so the per-step cost stays flat
// as the context grows. Numerically independent from the legacy kernel
// (chunk-rescaled online softmax; FP16 tolerance-envelope parity, same
// contract class as the TC-batch amendment); run-to-run bits are identical.
cudaError_t RunAttnFullAttnKernelSplitKV(
    cudaStream_t stream,
    const __half *q, const __half *k, const __half *v, __half *out,
    int seq, int heads, int head_dim, int kv_heads, float scale,
    int kv_base);

// Dense SwiGLU MLP: gate=silu(x@Wg), up=x@Wu, inter=gate*up, out=inter@Wd.
cudaError_t RunAttnMLP(
    cudaStream_t stream,
    const attn::LayerWeights &lw, int seq,
    const __half *d_in, __half *d_out, __half *d_scratch);

// Fused MLP layer: takes the ALREADY post-RMSNormed input stream (d_in) and
// accumulates the down-projection INTO d_resid (the residual stream) via the
// acc-down GEMM, absorbing the separate residual add. d_scratch is [2*seq*I].
cudaError_t RunAttnFusedMLP(
    cudaStream_t stream, const attn::LayerWeights &lw,
    const attn::AttnGeometry &geo, int seq,
    const __half *d_in, __half *d_resid, __half *d_scratch);

// Producer-fused SwiGLU + NVFP4 activation quant: y = silu(a)*b in fp16 AND
// its quantized form (packed nibbles + pow2-E4M3 scales, one scale per 16
// consecutive elements). Byte-identical to running qwen_swiglu_kernel and
// then the standalone act-quant pass on y. n must be a multiple of 16 for a
// full-coverage guarantee (tail groups are still handled correctly).
cudaError_t RunAttnSwigluQuant(
    cudaStream_t stream, const __half *a, const __half *b, __half *y,
    uint8_t *packed, uint8_t *scales, int64_t n);

// Internal: Precise-flavor producer-fused swiglu+quant (MoE routed path).
cudaError_t RunAttnSwigluPreciseQuantInternal(cudaStream_t stream,
                                              const __half *a, const __half *b,
                                              __half *y, uint8_t *packed,
                                              uint8_t *scales, int64_t n);

// Overflow-proof twin of the above for models whose SwiGLU intermediate
// overflows FP16 (>65504), which the fused kernel stores to before quantizing
// and which then poisons the block scale and every nibble. Keeps the product
// in FP32, prescales by a power of two, and reports the alpha so the caller
// folds one reciprocal factor into its FP32 accumulator; bit-exact when the
// activation already fits (alpha == 1).
//
// @p sw_f32 is n floats of caller-owned scratch (the scalar path's SwiGLU
// arena works). @p d_alpha needs two floats: slot 0 is scratch for the
// activation absmax (reset to 0 here), slot 1 receives the chosen alpha.
cudaError_t RunAttnSwigluPreScaledQuantInternal(
    cudaStream_t stream, const __half *a, const __half *b, float *sw_f32,
    __half *y, uint8_t *packed, uint8_t *scales, int64_t n, float *d_alpha);

// Batched sibling used by the routed-MoE decode chain: quantizes all `slots`
// SwiGLU rows in three launches instead of three per slot. @p ygu is
// [slots][2*n] gate|up; on return each slot's gate half holds the prescaled
// FP16 activation, @p packed / @p scales hold slot k at k*(n/2) /
// k*ceil(n/16), and @p alpha holds absmax/alpha at 2k / 2k+1. Requires
// n % 16 == 0 (the TC routed path already enforces it).
cudaError_t RunAttnSwigluPreScaledQuantBatch(
    cudaStream_t stream, __half *ygu, int slots, int64_t n, uint8_t *packed,
    uint8_t *scales, float *sw_f32, float *alpha);

// ── Generation ──────────────────────────────────────────────────────────────

} // namespace qwen
} // namespace lsxcommon
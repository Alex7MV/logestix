#pragma once

// Ling-3.3-flash low-level kernels: KDA (short conv + gated delta), sparse
// absorbed MLA (w_kc/w_vc + CSA indexer), group-limited sigmoid router and the
// SwiGLU/combine epilogues. One stream, no host synchronization; the generation
// driver owns the shape contract.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/lsx_moe_inference.h"

namespace lsxcommon::ling_flash {

// out = x * rsqrt(mean(x^2)+eps) * w, FP16 in/out, FP32 math. rows x hidden.
cudaError_t RunLingFlashRmsNorm(cudaStream_t stream, const __half *x,
                                const __half *w, __half *out, int rows,
                                int hidden, float eps);

// Depthwise causal conv (kernel taps, window = hist rows oldest..newest + cur)
// followed by SiLU (optional) and a history shift that appends `cur`.
// hist: [(kernel-1)][channels] FP16 (persistent); weight row-major [channels,
// kernel].
cudaError_t RunLingFlashConvDecodeSilu(cudaStream_t stream, __half *hist,
                                       const __half *cur, const __half *weight,
                                       __half *out, int channels, int kernel,
                                       bool apply_silu);

// L2-normalize q/k rows with eps=1e-6; q additionally scaled by q_scale.
cudaError_t RunLingFlashL2NormQK(cudaStream_t stream, __half *q, __half *k,
                                 int heads, int dim, float q_scale);

// beta[h] = sigmoid(b[h]); decay[h*D+l] = exp(lower*sigmoid(exp(A_log[h]) *
// (f[h*D+l] + dt_bias[h*D+l]))).
cudaError_t RunLingFlashKdaGating(cudaStream_t stream, const __half *b,
                                  const __half *f, const float *a_log,
                                  const float *dt_bias, float *beta,
                                  float *decay, int heads, int dim,
                                  float lower_bound);

// One-token per-channel-decay gated delta step. state[l][d] FP32, out FP16.
cudaError_t RunLingFlashKdaStep(cudaStream_t stream, const __half *q,
                                const __half *k, const __half *v,
                                const float *beta, const float *decay,
                                float *state, __half *out, int heads, int dim);

// out[h][l] = rmsnorm(core[h])[l] * w[l] * sigmoid(gate[h][l]).
cudaError_t RunLingFlashRmsNormGated(cudaStream_t stream,
                                     const __half *core, const __half *gate,
                                     const __half *w, __half *out, int heads,
                                     int dim, float eps);

// Interleaved (pairwise) RoPE over the LAST rope_dim dims of each q head and
// over the single k row, at position `pos` (table computed from theta).
cudaError_t RunLingFlashRopeInterleaved(cudaStream_t stream, __half *q,
                                        __half *k_rot, int heads,
                                        int head_dim, int rope_dim, int pos,
                                        double theta);

// Power-of-theta cos/sin table for pair i in [0, rope_dim/2):
//   freq = theta^(-2i/rope_dim), cos[i] = cos(pos * freq), sin[i] = sin(...).
cudaError_t RunLingFlashRopeCosSin(cudaStream_t stream, int pos, int rope_dim,
                                   double theta, float *cos_out,
                                   float *sin_out);

// Rotate the LEADING `rotary_dim` dims (adjacent pairs) of each of `rows` rows
// of `dim` with the given cos/sin table (indexer query and block-key path).
cudaError_t RunLingFlashRotateLeading(cudaStream_t stream, __half *x,
                                      const float *cos, const float *sin,
                                      int rows, int dim, int rotary_dim);

// Group-limited sigmoid router (sigmoid + bias for selection, raw sigmoid
// renormalized * routed_scale for the coefficients).
cudaError_t RunLingFlashRouterTopK(cudaStream_t stream, const uint8_t *gate_bf16,
                                   const float *bias, const __half *x,
                                   int experts, int top_k, int n_group,
                                   int topk_group, int hidden,
                                   float routed_scale,
                                   moe::MoERoutedSlot *slots);

// out = silu(gate) * up (limit > 0 clamps gate and up to [-limit, limit]),
// FP16.
cudaError_t RunLingFlashSwiGLU(cudaStream_t stream, const __half *gate,
                               const __half *up, __half *out, int n,
                               float limit = 0.0f);

// out[hidden] = embed[token_id * hidden + i].
cudaError_t RunLingFlashEmbedToken(cudaStream_t stream, const __half *embed,
                                   int32_t token_id, __half *out, int hidden);

// out = resid + shared + routed (FP32 routed accumulator).
cudaError_t RunLingFlashAddRoutedShared(cudaStream_t stream,
                                        const __half *resid,
                                        const __half *shared,
                                        const float *routed, __half *out,
                                        int hidden);

// Resident dense projection: y = x @ base^T (+ x @ residual^T when present).
// The residual plane is a second NVFP4 GEMV accumulated into the same buffer
// (base rounds to FP16 first, then the residual dot adds and rounds once).
cudaError_t RunLingFlashDenseProjection(
    cudaStream_t stream, const __half *x,
    const lsx_nvfp4::LsxNvfp4Weight &base,
    const lsx_nvfp4::LsxNvfp4Weight &residual, __half *y, int K, int N);

// ── Sparse absorbed MLA ──────────────────────────────────────────────────

// Store one position's shared key: kv[layer, 0, pos, 0..kv_lora) = latent,
// kv[layer, 0, pos, kv_lora..kv_lora+rope) = k_rot.
cudaError_t RunLingFlashMlaStoreKey(cudaStream_t stream,
                                    const __half *latent, const __half *k_rot,
                                    __half *kv, const KvCacheGeometry &geom,
                                    int layer_slot, int64_t pos, int kv_lora,
                                    int rope);

// q_sparse[h][0..kv_lora)   = sum_l q[h][l] * w_kc[h][l][d]   (q_nope @ w_kc)
// q_sparse[h][kv_lora..)    = q[h][qk_nope..]                 (q_rot verbatim)
// q layout per head: [qk_nope | rope]; w_kc: [heads, qk_nope, kv_lora].
cudaError_t RunLingFlashMlaAbsorbQ(cudaStream_t stream, const __half *q,
                                   const __half *w_kc, __half *q_sparse,
                                   int heads, int qk_head_dim, int qk_nope,
                                   int kv_lora);

// Causal sparse attention for the current position over `count` cached
// positions (all cached positions are causal at decode). Keys are the 576-dim
// stored rows; values are the first `v_dim` (`kv_lora`) dims of the same row.
// `keep` (nullable) is a per-position 0/1 visibility mask; null = dense.
// `scores` scratch is [heads * geom.capacity] FP32; `context` is
// [heads, v_dim] FP32.
cudaError_t RunLingFlashMlaAttention(cudaStream_t stream,
                                     const __half *q_sparse, const __half *kv,
                                     float *scores, const KvCacheGeometry &geom,
                                     int layer_slot, int64_t count, int heads,
                                     int key_dim, int v_dim, float scale,
                                     const uint8_t *keep, float *context);

// out[h][d] = sum_l context[h][l] * w_vc[h][l][d]  (FP32 context -> FP16 out).
// w_vc: [heads, kv_lora, v_head].
cudaError_t RunLingFlashMlaVProj(cudaStream_t stream, const float *context,
                                 const __half *w_vc, __half *out, int heads,
                                 int kv_lora, int v_head);

// out[h][d] *= sigmoid(gate[h]).
cudaError_t RunLingFlashMlaOutGate(cudaStream_t stream, __half *out,
                                   const __half *gate, int heads, int v_head);

// ── CSA indexer ──────────────────────────────────────────────────────────

// features = [cos(rotary_dim/2) | sin(rotary_dim/2) | wk(dim) | wk_gate(dim)],
// all FP16; the state-token block repurposes cos(rotary_dim/2) + sin(...).
cudaError_t RunLingFlashIndexerPackFeatures(cudaStream_t stream,
                                            const float *cos, const float *sin,
                                            const __half *wk,
                                            const __half *wk_gate,
                                            __half *features, int rotary_dim,
                                            int dim);

// One block of `ratio` cached feature rows -> one block key [dim]:
//   pooled[d]  = sum_t softmax_t(wk_gate[t][d] + ape[t][d]) * wk[t][d]
//   normed     = LayerNorm(pooled; k_norm_w, k_norm_b, eps)
//   key        = interleaved_rotate(normed[:rotary_dim], block0 cos/sin) ++ rest
// `ape` is [ratio, dim] FP16, `k_norm_w/b` are [dim] FP16.
cudaError_t RunLingFlashIndexerPoolBlock(cudaStream_t stream,
                                         const __half *features, int ratio,
                                         const __half *k_norm_w,
                                         const __half *k_norm_b,
                                         const __half *ape, int rotary_dim,
                                         int dim, float eps, __half *key_out);

// scores[b] = sum_h relu(dot(q[h], key[b])) * w[h]  (FP32 q/key/w -> FP32
// scores). q is [heads, dim] FP16, key is [n_blocks, dim] FP16, w is
// [heads] FP32.
cudaError_t RunLingFlashIndexerScores(cudaStream_t stream, const __half *q,
                                      const __half *keys, const float *w,
                                      int heads, int dim, int n_blocks,
                                      float *scores);

// Deterministic top-`budget` block selection: keep[b] = 1 for the `budget`
// highest scores, ties broken by the SMALLER block index; when budget >=
// n_blocks every block is kept.
cudaError_t RunLingFlashIndexerSelect(cudaStream_t stream,
                                      const float *scores, int n_blocks,
                                      int budget, uint8_t *keep);

// Expand the per-block keep mask into a per-position visibility mask over
// `total` cached positions: positions inside the first `n_complete_blocks`
// complete `ratio`-token blocks take their block's bit; trailing incomplete
// positions are always visible (1).
cudaError_t RunLingFlashIndexerExpandKeep(cudaStream_t stream,
                                          const uint8_t *block_keep,
                                          int n_complete_blocks, int ratio,
                                          int64_t total, uint8_t *pos_keep);

} // namespace lsxcommon::ling_flash

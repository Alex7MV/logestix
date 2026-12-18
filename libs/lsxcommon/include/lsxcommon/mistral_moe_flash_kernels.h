#pragma once

// Mistral 5 Flash family kernels (Model Ingestion Protocol stage 5): wide
// residual streams, GDP convolution + Gated DeltaProduct recurrence, clamped
// squared-ReLU activation, indexer FP8 quantization/scoring, FP8 KV cache
// writer, sparse MQA attention, router, and the small elementwise helpers.
// Model-neutral NVFP4 GEMV / BF16 GEMV layers are reused from lsxcommon.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace lsxcommon {
namespace mistral_flash {

// streams[s*H + i] = float(embed[token*H + i]) for every stream s.
cudaError_t LaunchFlashEmbed(const __nv_bfloat16 *embed, int token,
                            float *streams, int H, int n_streams,
                            cudaStream_t stream);

// mix = sum_s sigmoid(read_logit[s]) * streams[s]; out = RMSNorm(mix, weight).
// out_dtype: 0 = F32 (float*), 1 = F16 (__half*), 2 = BF16 (__nv_bfloat16*);
// every consumer of the normed row wants one of the two 16-bit forms, so the
// cast is fused into the read instead of paying a second launch.
cudaError_t LaunchFlashWideReadNorm(const float *streams,
                                   const float *read_logit,
                                   const __nv_bfloat16 *weight, int H,
                                   int n_streams, float eps, void *out,
                                   int out_dtype, cudaStream_t stream);

// new_stream[s] = stream[s] * retention[s] + update * write[s].
cudaError_t LaunchFlashWideWrite(float *streams, const float *update,
                                const float *write_logit,
                                const float *retention_logit, int H,
                                int n_streams, float max_forget,
                                cudaStream_t stream);

// Vectorised BF16 GEMV for the Flash decode projections: y[row] = W.row . x
// with 16-byte (8 bf16) loads per lane, one warp per output row. out_kind:
// 0 = F32 (float*), 2 = BF16 (__nv_bfloat16*). Requires K % 8 == 0.
// Tolerance-class: the per-lane accumulation packs 8 elements per load
// instead of striding by 32; deterministic fixed warp reduction.
cudaError_t LaunchFlashBf16Gemv(const __nv_bfloat16 *w, const __nv_bfloat16 *x,
                               int N, int K, void *y, int out_kind,
                               cudaStream_t stream);

cudaError_t LaunchFlashCastF32ToF16(const float *src, int n, __half *dst,
                                   cudaStream_t stream);
cudaError_t LaunchFlashCastF32ToBf16(const float *src, int n,
                                    __nv_bfloat16 *dst, cudaStream_t stream);

// Sigmoid-score top-k router selection with a load-balancing bias, from the E
// F32 logits the neutral BF16 GEMV produced (gate . x). Ties prefer the lower
// expert id; a -FLT_MAX sentinel key is never chosen. coeffs are the raw sigmoid
// scores of the selected experts, renormalized and multiplied by routed_scale.
// bias_on_logits = 1 ranks by logit + bias (Flash); 0 ranks by sigmoid(logit)
// + bias (Nano / score space).
cudaError_t LaunchFlashRouterSelect(const float *logits, const float *bias,
                                   int E, int K, float routed_scale,
                                   int bias_on_logits, int32_t *out_ids,
                                   float *out_coeff, cudaStream_t stream);

// relu(clamp * tanh(x / clamp))^2 in FP16, in place.
cudaError_t LaunchFlashClampedRelu2Half(__half *x, int64_t n, float clamp_scale,
                                       cudaStream_t stream);

// The same arithmetic from `in` to a separate `out` buffer: the hybrid seam's
// UngatedActFn contract hands the activation kernel distinct buffers. Bit
// identical to the in-place form.
cudaError_t LaunchFlashClampedRelu2HalfOut(const __half *in, __half *out,
                                           int64_t n, float clamp_scale,
                                           cudaStream_t stream);

cudaError_t LaunchFlashAccumScaledF32(float *dst, const float *src, float coeff,
                                     int n, cudaStream_t stream);

// out[i] = sum_{k ascending} coeff[k] * rows[k*n + i].
cudaError_t LaunchFlashWeightedSumF32(float *out, const float *rows,
                                     const float *coeff, int count, int n,
                                     cudaStream_t stream);

// Plain RMSNorm over one F32 row with a BF16 weight.
cudaError_t LaunchFlashRmsNormF32(const float *x, const __nv_bfloat16 *w, int n,
                                 float eps, float *out, cudaStream_t stream);

// GDP conv: out[c] = silu(w0*s0 + w1*s1 + w2*s2 + w3*x); updates the [3][dim]
// state (oldest -> newest). q/k/v weights are separate [dim, 4] BF16 tensors
// and the raw projections are the BF16 outputs of wqkv_gate.
cudaError_t LaunchFlashGdpConvUpdate(const __nv_bfloat16 *qraw,
                                    const __nv_bfloat16 *kraw,
                                    const __nv_bfloat16 *vraw,
                                    const __nv_bfloat16 *qw,
                                    const __nv_bfloat16 *kw,
                                    const __nv_bfloat16 *vw, int qdim,
                                    int kdim, int vdim, float *state,
                                    __nv_bfloat16 *out, cudaStream_t stream);

// Gated DeltaProduct recurrence (num_householder updates per token, decay on
// the first step, query read on the last), state [heads][vhead][khead] F32.
// decay_lower_bound clamps log_decay from below (<= -1e30 disables the clamp).
cudaError_t LaunchFlashGdpRecurrence(const __nv_bfloat16 *conv_out,
                                    const __nv_bfloat16 *decay_logits,
                                    const __nv_bfloat16 *beta_logits,
                                    const float *a_log, const float *dt_bias,
                                    int heads, int khead, int vhead, int U,
                                    float l2_eps, float scale,
                                    float decay_lower_bound, float *state,
                                    __nv_bfloat16 *out, cudaStream_t stream);

// RMSNormGated(head_v_dim groups): x = o * silu(gate); out = norm(x) * weight,
// written as BF16 for the BF16 wo projection.
cudaError_t LaunchFlashGdpONorm(const __nv_bfloat16 *o,
                               const __nv_bfloat16 *gate,
                               const __nv_bfloat16 *weight, int heads,
                               int vhead, float eps, __nv_bfloat16 *out,
                               cudaStream_t stream);

// LayerNorm (weight + bias, BF16) over one F32 row -> F32.
cudaError_t LaunchFlashLayerNormF32(const float *x, const __nv_bfloat16 *w,
                                   const __nv_bfloat16 *b, int n, float eps,
                                   float *out, cudaStream_t stream);

// Indexer key path: LayerNorm (BF16 weight+bias) then FP8 E4M3 pow2-scale
// quantize/dequantize, stored into k_cache[pos*dim ..]. Cached values are F32.
cudaError_t LaunchFlashIndexerKWrite(const float *k_raw,
                                    const __nv_bfloat16 *w,
                                    const __nv_bfloat16 *b, int dim, float eps,
                                    float amax_floor, float *k_cache, int pos,
                                    cudaStream_t stream);

// Indexer query path: per-head FP8 pow2-scale round-trip of q and the scaled
// weights (w * weight_scale).
cudaError_t LaunchFlashIndexerQPrep(const float *q_raw, const float *weights,
                                   int n_heads, int head_dim,
                                   float weight_scale, float amax_floor,
                                   float *q_dequant, float *weights_scaled,
                                   cudaStream_t stream);

// score[t] = sum_h weights_scaled[h] * relu(dot(q_dequant[h], k_cache[t])).
cudaError_t LaunchFlashIndexerScores(const float *q_dequant,
                                    const float *weights_scaled,
                                    const float *k_cache, int n_tokens,
                                    int n_heads, int head_dim, float *scores,
                                    cudaStream_t stream);

// FP8 E4M3 pow2-scale KV cache writer (groups of `group_size`, 128 for real
// geometry): dequantized K/V are stored into F32 cache rows at `pos`.
cudaError_t LaunchFlashKvWrite(const __half *k, const __half *v, int head_dim,
                              int group_size, float *k_cache, float *v_cache,
                              int pos, cudaStream_t stream);

// Sparse MQA decode over the selected indices (-1 padded): 16 Q heads attend
// one K/V head of head_dim 256, output F32 [heads*head_dim]. `logits_scratch`
// is F32 device scratch of heads*n_sel + 4*heads*head_dim floats (per-head
// scores/normalised weights, then the key-split V partials).
cudaError_t LaunchFlashSparseMqa(const __half *q, const float *k_cache,
                                const float *v_cache, const int32_t *indices,
                                int n_sel, int heads, int head_dim, float scale,
                                float *logits_scratch, float *out,
                                cudaStream_t stream);

// indices[0..n-1] = 0..n-1, indices[n..topk-1] = -1.
cudaError_t LaunchFlashFillIndices(int32_t *indices, int n, int topk,
                                  cudaStream_t stream);

} // namespace mistral_flash
} // namespace lsxcommon

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace lsxcommon::ergo {

// One routed slot: selected expert id + routing coefficient (already multiplied
// by the passport's routed scaling factor). 8 bytes, same layout as the neutral
// MoERoutedSlot so one kernel can consume either.
struct alignas(8) ErgoRoutedSlot {
    int32_t eid;
    float coeff;
};

// Every kernel below is stream-ordered on the caller's stream, deterministic run
// to run, and uses no atomicAdd in anything feeding final_logits.

// Router (modeling_ergo.ErgoTopkRouter):
//   logits_e = w[e] . x                     (F32 weights, F32 accumulation)
//   score_e  = sigmoid(logits_e)
//   select   = top-K of (score_e + bias_e)   (lower expert id wins ties)
//   coeff_k  = score_e / (sum(selected) + 1e-20) * routed_scaling_factor
// Writes K slots per row, ordered by ASCENDING expert id so the caller's
// accumulation order is fixed.
// Launch: <<<seq, 256, E*sizeof(float), stream>>>.
cudaError_t RunErgoRouter(cudaStream_t stream,
                          const float *router_w,     // [E,H]
                          const float *router_bias,  // [E]
                          const __half *x,           // [seq,H]
                          int seq, int E, int K, int H, float routed_scale,
                          ErgoRoutedSlot *d_slots);

// Interleaved RoPE (modeling_ergo.rotate_half: dims (2j, 2j+1) form a pair with
// angle pos * theta^(-2j/head_dim)). NOT llama's (j, j+head_dim/2) pairing.
// FP16 in place; `q` may be null (k-only). Row t sits at position pos_base + t.
cudaError_t RunErgoRopeInterleaved(cudaStream_t stream, __half *q, __half *k,
                                   int seq, int q_heads, int k_heads,
                                   int head_dim, float theta, int pos_base);

// Plain per-head RMSNorm (weight form, NOT Gemma's 1+w) over [rows, heads,
// head_dim]; `out` may alias `x`.
cudaError_t RunErgoHeadNorm(cudaStream_t stream, const __half *x,
                            const __half *w, __half *out, int rows, int heads,
                            int head_dim, float eps);

// Residual gate (modeling_ergo.ErgoResidualGate), per hidden channel, F32 math:
//   b = sigmoid(w); r = sqrt(1 + b) * exp(-0.5 * softplus(w))
//   out = b * branch + r * residual            (b^2 + r^2 == 1 exactly)
// `out` may alias neither input.
cudaError_t RunErgoResidualGate(cudaStream_t stream, const __half *branch,
                                const __half *residual, const float *w,
                                __half *out, int n);

// The same gate with the F32 residual stream this family actually keeps: the
// branch is a projection output (F16) and the stream is F32, which is what
// vllm/models/ergo/nvidia/model.py does ("the residual stream stays in fp32 and
// is rounded to the model dtype only at projection inputs"). Keeping the stream
// in F16 costs a median-magnitude channel 34.5% by layer 48 on this checkpoint,
// because its layers drive one coordinate to 589x the row mean.
cudaError_t RunErgoResidualGateF32(cudaStream_t stream, const __half *branch,
                                   const float *residual, const float *w,
                                   float *out, int n);

// RMSNorm over one row of the F32 stream, writing the F16 projection input:
// `out = (x / rms(x)) * w`, the reference's `norm(residual).to(branch_dtype)`.
cudaError_t RunErgoNormRowF32(cudaStream_t stream, const float *x,
                              const __half *w, __half *out, int n, float eps);

// Per-route expert output RMSNorm + coefficient, F32 out:
//   nrms = rsqrt(mean(y_k^2) + eps)
//   parts[k][i] = coeff_k * nrms * y_k[i] * scale[eids[k]][i]
// `parts` is [K][H] F32 scratch; one block per route.
cudaError_t RunErgoExpertNorm(cudaStream_t stream, const __half *y,   // [K][H]
                              const float *scale,                     // [E][H]
                              const int32_t *eids,                    // [K]
                              const float *coeffs,                    // [K]
                              float *parts, int K, int H, float eps);

// F32-input form of the same norm. Needed because a routed expert's
// down-projection can exceed FP16's 65504 (measured 7.45e4 on a real prompt
// position); the F16 store makes it +inf, rstd becomes 0, and the route turns
// into NaN. Same reduction order as the F16 form.
cudaError_t RunErgoExpertNormF32(cudaStream_t stream, const float *y,  // [K][H]
                                 const float *scale,                   // [E][H]
                                 const int32_t *eids,                  // [K]
                                 const float *coeffs,                  // [K]
                                 float *parts, int K, int H, float eps);

// out[i] = sum_{k<K} parts[k][i], ascending k, F32.
cudaError_t RunErgoRoutedSum(cudaStream_t stream, const float *parts,
                             float *out, int K, int n);

// out[i] = (float)routed[i] + (float)shared[i]  (F16 out).
cudaError_t RunErgoMoeCombine(cudaStream_t stream, const float *routed,
                              const __half *shared, __half *out, int n);

} // namespace lsxcommon::ergo

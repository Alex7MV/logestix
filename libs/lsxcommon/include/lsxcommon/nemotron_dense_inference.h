#pragma once

// Nemotron-3.5-Decision-8B inference (Model Ingestion Protocol stages 5-6).
//
// One bidirectional pass per read, NO KV cache, no token generation loop:
//   embed -> 34 x [RMSNorm -> Q/K/V (NVFP4) -> YaRN RoPE + llama_4 q-scale ->
//   bidirectional GQA attention (scale 1/sqrt(head_dim)) -> O -> residual ->
//   RMSNorm -> SwiGLU (gate/up/down) -> residual] -> final RMSNorm ->
//   lm_head (FP16 untied) at the readout mark positions.
//
// The attention layout is one of:
//   0 = all-to-all single segment (state_sees_own_question / one-question read)
//   1 = state_sees_no_questions  (state attends state; questions attend
//                                  state + own block)
//   2 = state_sees_all_questions (state attends all; questions attend
//                                  state + own block)
// with `marks` the 1-based end of each question block (last mark == seq) and
// `state_length` the state prefix length for the shared layouts.

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "lsxcommon/nemotron_dense_load.h"
#include "lsxcommon/token_stream.h"

namespace lsxcommon {
namespace nemotron_decision {

// ── YaRN inverse frequencies (host, matches transformers _compute_yarn_parameters) ──
std::vector<float> ComputeNemotronDecisionInvFreq(double theta, int head_dim,
                                                   double factor,
                                                   int original_max_pos,
                                                   double beta_fast,
                                                   double beta_slow);

// ── Testable kernels ────────────────────────────────────────────────────────

// RMSNorm: variance in fp32, normalised value rounded to FP16, then multiplied
// by the FP16 gain (the reference casts to the body dtype before the gain).
cudaError_t RunNemotronDecisionRmsNorm(cudaStream_t stream, __half *out,
                                       const __half *x, const __half *w,
                                       int rows, int hidden, float eps);

// YaRN RoPE (rotate-half, cos/sin computed fp32 and rounded to FP16) followed
// by the llama_4 query scale 1 + beta * ln(1 + floor(pos / orig_max)).
// `inv_freq` is a device array of [hd/2] floats.
cudaError_t RunNemotronDecisionRopeScale(cudaStream_t stream, __half *q,
                                         __half *k, const int32_t *pos, int seq,
                                         int nh, int nkv, int hd,
                                         const float *inv_freq,
                                         double llama_beta, int orig_max);

// Bidirectional masked GQA attention over the full [seq] keys/values.
// layout_mode as above; `marks` is a device array of [num_marks] 1-based block
// ends (may be null when layout_mode == 0).
cudaError_t RunNemotronDecisionAttention(cudaStream_t stream, const __half *q,
                                         const __half *k, const __half *v,
                                         __half *out, int seq, int nh, int nkv,
                                         int hd, float scale, int state_length,
                                         const int32_t *marks, int num_marks,
                                         int layout_mode);

// out = silu(gate) * up (FP32 math, one rounding to FP16).
cudaError_t RunNemotronDecisionSwiGLU(cudaStream_t stream,
                                      const __half *gate, const __half *up,
                                      __half *out, int64_t n);

// ── Forward ─────────────────────────────────────────────────────────────────

struct NemotronDecisionReadInput {
    std::vector<int32_t> input_ids;
    std::vector<int32_t> position_ids;   // same length as input_ids
    std::vector<int32_t> marks;          // 1-based readout positions
    int layout_mode = 0;                 // 0/1/2, see header comment
    int state_length = 0;                // shared layouts only
};

struct NemotronDecisionForwardResult {
    bool ok = false;
    std::string error_msg;
    // Vocabulary logits (FP32) at each mark, in mark order:
    // mark_logits[m][v]. Row m corresponds to position marks[m]-1.
    std::vector<std::vector<float>> mark_logits;
    double total_ms = 0.0;
    std::uint64_t resident_bytes = 0;
};

// Runs one read over the frozen graph. Deterministic: no atomics, fixed
// reduction order, one stream, no per-mark device synchronize inside the loop.
cudaError_t RunNemotronDecisionForward(
    cudaStream_t stream, const NemotronDecisionPinnedWeights &pw,
    const NemotronDecisionReadInput &read,
    NemotronDecisionForwardResult &result);

} // namespace nemotron_decision
} // namespace lsxcommon

#pragma once
#include "lsxcommon/verification_kind.h"

// medgemma-2-E4B-it frozen geometry passport (Model Ingestion Protocol step 3).
//
// The "E4B" member of the gemma package: `Gemma4ForConditionalGeneration`
// (`model_type: gemma4`) over a 42-layer / 2560-wide text tower. It shares the
// decoder composition of gemma-4-31B/12B — 5:1 sliding/global attention,
// per-head QK-norm, four RMSNorms + a per-layer scalar, GeGLU with
// gelu_pytorch_tanh, tied embed/lm_head, softcapped logits — and adds TWO
// mechanisms the larger members do not have, both of which change the answer if
// they are dropped:
//
//   * **Per-Layer Embeddings (PLE).** A second, packed embedding table
//     (`embed_tokens_per_layer`, [vocab, layers*256]) plus a context projection
//     (`per_layer_model_projection`) whose per-slice RMSNorm output is combined
//     with it; each layer then injects `proj(act(gate(x)) * ple[l])` into its
//     residual stream after the FFN and before `layer_scalar`.
//   * **KV sharing.** The last 18 of the 42 layers ship NO k_proj / v_proj /
//     k_norm at all: they attend with the full-length K/V of the last
//     non-shared layer of their own type (22 for the sliding layers, 23 for the
//     full ones).
//
// It also differs from the 31B in a way that is easy to inherit wrongly:
// `attention_k_eq_v` is FALSE here, so every non-shared layer — the full ones
// included — owns its own v_proj. The 31B's "V is the raw k_proj output, then
// v_norm" branch must not fire.
//
// ONE converter, ONE loader and ONE kernel set serve this member and the
// dense siblings; this header holds ONLY this checkpoint's numbers, and
// `GemmaDenseGeometryMismatch` is what makes a converted tree acceptable to one
// member and not another. It is a LEAF (the family's shared types header and
// nothing else) and device-safe, so the .cu layer can include it.

#include <cstddef>
#include <cstdint>

#include "lsxcommon/gemma_dense_constants.h"

namespace lsxcommon {
namespace gemma_dense_e4b {

namespace frozen {

// ── Frozen compile-time geometry (config.json text_config, 2026-12-06) ─────
inline constexpr int kHiddenSize = 2560;
inline constexpr int kNumLayers = 42;
inline constexpr int kNumHeads = 8;
inline constexpr int kNumKVHeads = 2;          // sliding layers
inline constexpr int kNumGlobalKVHeads = 2;    // full layers (config says null)
inline constexpr int kHeadDim = 256;           // sliding layers
inline constexpr int kGlobalHeadDim = 512;     // full layers
inline constexpr int kIntermediateSize = 10240;
inline constexpr int kVocabSize = 262144;
inline constexpr int kSlidingWindow = 512;

// Per-Layer Embeddings.
inline constexpr int kPleDim = 256;
inline constexpr int kPleVocab = 262144;

// KV sharing: the last 18 layers reuse a producer of their own type.
inline constexpr int kNumKvSharedLayers = 18;
inline constexpr int kFirstKvSharedLayer = kNumLayers - kNumKvSharedLayers;

// gemma-4 "E4B" does NOT tie V to K (the 31B/12B do, on the global layers).
inline constexpr bool kAttentionKEqV = false;

// The 5:1 sliding/full pattern: layer l is global iff (l + 1) % 6 == 0
// (5, 11, 17, 23, 29, 35, 41 — verified against config.json `layer_types`).
inline constexpr int kFullLayerPeriod = 6;
inline constexpr int kNumFullLayers = kNumLayers / kFullLayerPeriod;  // 7
inline constexpr int kNumSlidingLayers = kNumLayers - kNumFullLayers;

inline constexpr double kRmsNormEps = 1e-6;
inline constexpr double kRopeThetaSliding = 10000.0;
inline constexpr double kRopeThetaFull = 1000000.0;

// "proportional" RoPE of the global layers (rope_type = "proportional",
// partial_rotary_factor = 0.25 over the whole 512-wide head): the first
// kFullRotaryAngles rotate_half pairs carry a frequency, the rest are identity.
inline constexpr double kPartialRotaryFactor = 0.25;
inline constexpr int kFullRotaryAngles =
    static_cast<int>(kPartialRotaryFactor * kGlobalHeadDim / 2);  // 64

// Gemma-4 attention has NO score scale: q and k are per-head RMS-normalized
// before the product (Gemma4TextAttention.scaling = 1.0).
inline constexpr float kAttentionScale = 1.0f;

// Gemma4TextScaledWordEmbedding multiplies by sqrt(dim) cast to bf16 FIRST:
// sqrt(2560) = 50.5964… -> 50.5 for the main table, sqrt(256) = 16.0 exactly
// for the PLE table. The loader derives both from the loaded topology; these
// are the values a real checkpoint must produce.
inline constexpr float kEmbedScale = 50.5f;
inline constexpr float kPleEmbedScale = 16.0f;

// logits = tanh(l / cap) * cap (cap 30).
inline constexpr float kFinalLogitSoftcap = 30.0f;

// Special tokens: bos/pad/eos live in text_config; the top-level eos array is
// [1, 106] and generation_config.json adds 50 (<end_of_turn>).
inline constexpr int32_t kBosId = 2;
inline constexpr int32_t kPadId = 0;
inline constexpr int32_t kEosIdPrimary = 1;
inline constexpr int32_t kEosIdTurn = 106;
inline constexpr int32_t kEosIdEndTurn = 50;

// Geometry invariants.
static_assert(kHiddenSize > 0 && kIntermediateSize > 0 && kVocabSize > 0,
              "positive Gemma-4 dense geometry required");
static_assert(kNumHeads % kNumKVHeads == 0 && kNumKVHeads > 0,
              "num_attention_heads must be a multiple of num_key_value_heads");
static_assert(kNumHeads % kNumGlobalKVHeads == 0 && kNumGlobalKVHeads > 0,
              "num_attention_heads must be a multiple of the global kv heads");
static_assert(kNumFullLayers * kFullLayerPeriod == kNumLayers,
              "the 5:1 pattern must divide the depth exactly");
static_assert(kFullRotaryAngles ==
                  static_cast<int>(kPartialRotaryFactor * kGlobalHeadDim / 2),
              "kFullRotaryAngles must be partial_rotary_factor*head_dim/2");
static_assert(kFullRotaryAngles * 2 <= kGlobalHeadDim / 2,
              "the rotated pairs must fit inside the first rotate_half half");
// The shared block must not swallow a layer type: both producers (the last
// sliding and the last full non-shared layer) have to exist.
static_assert(kFirstKvSharedLayer > 0 && kFirstKvSharedLayer < kNumLayers,
              "KV sharing must leave at least one non-shared layer");
static_assert((kFirstKvSharedLayer - 1) % kFullLayerPeriod == kFullLayerPeriod - 1,
              "the last non-shared layer must be a full-attention producer");
// PLE's two tables must be consistent: the packed row is layers * ple_dim.
static_assert(kPleDim > 0 && kPleVocab == kVocabSize,
              "the PLE table must cover the same vocabulary as the main one");

// ── This checkpoint's frozen expectations, as the shared runtime sees them ──
inline constexpr gemma_dense::GemmaDenseFrozen kFrozen = {
    "medgemma-2-e4b-it",
    kNumLayers,
    kHiddenSize,
    kIntermediateSize,
    kVocabSize,
    kNumHeads,
    kNumKVHeads,
    kNumGlobalKVHeads,
    kHeadDim,
    kGlobalHeadDim,
    kSlidingWindow,
    kRmsNormEps,
    kRopeThetaSliding,
    kRopeThetaFull,
    kPartialRotaryFactor,
    static_cast<double>(kFinalLogitSoftcap),
    kAttentionScale,
    kFullLayerPeriod,
    kPleDim,
    kNumKvSharedLayers,
    kAttentionKEqV,
};

} // namespace frozen
} // namespace gemma_dense_e4b
} // namespace lsxcommon

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::gemma_dense_e4b::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::gemma_dense_e4b::frozen

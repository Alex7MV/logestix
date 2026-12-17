#pragma once
#include "lsxcommon/verification_kind.h"

// medgemma-2-26B-A4B-it frozen geometry passport (Model Ingestion Protocol
// step 3).
//
// Source of truth:
// <source root>/google/medgemma-2-26B-A4B-it/config.json
// (`architectures: ["Gemma4ForConditionalGeneration"]`, `model_type: gemma4`,
// text tower `model_type: gemma4_text`) plus the 1013-tensor safetensors
// inventory.
//
// WHAT THIS MODEL IS. The medical sibling of gemma-4-26B-A4B-it: the same
// `Gemma4ForConditionalGeneration` wrapper over the same 30-layer / 2816-wide
// MoE text tower — 16 Q heads at head_dim 256, 8 sliding KV heads + 2 global KV
// heads at head_dim 512, 128 routed experts top-8, a 1024-token sliding window,
// five full-attention layers at 5/11/17/23/29, tied embed/lm_head, GeGLU with
// gelu_pytorch_tanh, four RMSNorms + a per-layer scalar, and soft-capped
// logits. A field-by-field diff of the two config.json files reports only the
// transformers version, the vision tower's soft-token budget (280 -> 1120) and
// an explicit `per_layer_config` block that the 26B leaves implicit — no
// geometry moves.
//
// It therefore reuses the family's converter, loader, expert store, kernels and
// tool codec verbatim, and this header holds ONLY this checkpoint's numbers.
// The independence invariant still requires its own namespace and header (two
// registered models may not share one), exactly as the nemotron BF16/NVFP4 pair
// does, and `tests/test_gemma_moe_med2_model.cpp` pins these numbers against
// the sibling's constants so a silent divergence fails instead of leaving two
// rows describing different towers.
//
// It is a LEAF (nothing but the standard library) and device-safe.
//
// DIFFERENCES FROM medgemma-2-E4B-it THAT MUST NOT BE INHERITED:
//   * the E4B's Per-Layer Embeddings and KV sharing do not exist here;
//   * `attention_k_eq_v` is TRUE here, so the full-attention layers ship NO
//     v_proj and V is the raw k_proj output;
//   * the sliding window is 1024, not 512;
//   * its chat template is byte-identical to the 26B sibling's, i.e. it DOES
//     append the empty `<|channel>thought\n<channel|>` to the generation
//     prompt, so the FAMILY framing (gemma::kFraming) is correct and
//     gemma::kFramingE4B is not.

#include <array>
#include <cstdint>

namespace lsxcommon {
namespace gemma_med2 {

namespace frozen {

// ── Identity ───────────────────────────────────────────────────────────────
inline constexpr char kModelType[] = "medgemma-2-26b-a4b-it";

// ── Frozen compile-time geometry (config.json text_config, 2026-12-06) ─────
inline constexpr int kHiddenSize = 2816;
inline constexpr int kNumLayers = 30;
inline constexpr int kNumHeads = 16;
inline constexpr int kNumKVHeads = 8;             // sliding-attention layers
inline constexpr int kNumGlobalKVHeads = 2;       // full-attention layers
inline constexpr int kHeadDim = 256;              // sliding-attention layers
inline constexpr int kGlobalHeadDim = 512;        // full-attention layers
inline constexpr int kIntermediateSize = 2112;    // dense MLP (GeGLU)
inline constexpr int kMoeIntermediateSize = 704;  // per routed expert
inline constexpr int kNumExperts = 128;
inline constexpr int kTopK = 8;
inline constexpr int kVocabSize = 262144;
inline constexpr int kSlidingWindow = 1024;

// The 5:1 sliding/full pattern: layer l is full iff (l + 1) % 6 == 0, i.e.
// 5, 11, 17, 23, 29 — the same five indices config.json's `per_layer_config`
// spells out explicitly.
inline constexpr int kFullLayerPeriod = 6;
inline constexpr int kNumFullLayers = kNumLayers / kFullLayerPeriod;  // 5
inline constexpr int kNumSlidingLayers = kNumLayers - kNumFullLayers; // 25

// ── Numeric knobs ──────────────────────────────────────────────────────────
inline constexpr double kRmsNormEps = 1e-6;
inline constexpr double kRopeThetaSliding = 10000.0;
inline constexpr double kRopeThetaFull = 1000000.0;

// "proportional" RoPE on the full layers (rope_type = "proportional",
// partial_rotary_factor = 0.25 over the whole 512-wide head): the first
// kFullRotaryAngles rotate_half pairs carry a frequency, the rest are identity.
inline constexpr double kPartialRotaryFactor = 0.25;
inline constexpr int kFullRotaryAngles =
    static_cast<int>(kPartialRotaryFactor * kGlobalHeadDim / 2);  // 64

// Gemma-4 attention has NO score scale: q and k are per-head RMS-normalised
// before the product (Gemma4TextAttention.scaling = 1.0), so an inherited
// 1/sqrt(head_dim) is a real numeric defect, not a rounding difference.
inline constexpr float kAttentionScale = 1.0f;

// logits = tanh(l / cap) * cap.
inline constexpr float kFinalLogitSoftcap = 30.0f;

// The tied output table IS the embedding table, scaled by
// bf16(sqrt(hidden_size)): 53.0659... rounded onto the 7-explicit-bit bf16 grid
// above 32 (step 0.25) is exactly 53.0.
inline constexpr bool kTieWordEmbeddings = true;
inline constexpr float kEmbedScale = 53.0f;

// Full-attention layers tie V to K: no v_proj tensor exists in the checkpoint.
inline constexpr bool kAttentionKEqV = true;

// ── Special tokens ─────────────────────────────────────────────────────────
// bos/pad live in text_config (2 / 0); eos is declared at three nesting levels
// and the widest wins: config.json top level [1, 106] plus generation_config's
// 50 (<end_of_turn>), which is what MergeGenerationConfigEos accumulates.
inline constexpr int32_t kBosId = 2;
inline constexpr int32_t kPadId = 0;
inline constexpr std::array<int32_t, 3> kEosIds{1, 106, 50};

// ── Geometry invariants ────────────────────────────────────────────────────
static_assert(kHiddenSize > 0 && kIntermediateSize > 0 && kMoeIntermediateSize > 0,
              "positive Gemma-4 MoE geometry required");
static_assert(kNumHeads % kNumKVHeads == 0 && kNumKVHeads > 0,
              "num_attention_heads must be a multiple of num_key_value_heads");
static_assert(kNumHeads % kNumGlobalKVHeads == 0 && kNumGlobalKVHeads > 0,
              "num_attention_heads must be a multiple of the global kv heads");
static_assert(kNumFullLayers * kFullLayerPeriod == kNumLayers,
              "the 5:1 pattern must divide the depth exactly");
static_assert(kNumFullLayers >= 1 && kNumSlidingLayers >= 1,
              "both attention types must exist");
static_assert(kTopK > 0 && kTopK <= kNumExperts,
              "top_k_experts must be within (0, num_experts]");
static_assert(kFullRotaryAngles ==
                  static_cast<int>(kPartialRotaryFactor * kGlobalHeadDim / 2),
              "kFullRotaryAngles must be partial_rotary_factor*head_dim/2");
static_assert(kFullRotaryAngles > 0 &&
                  kFullRotaryAngles * 2 <= kGlobalHeadDim / 2,
              "the rotated pairs must fit inside the first rotate_half half");
// The tied head: the same 262144-row table is the embedding and the logits
// projection, so the head's K is the hidden width and its N is the vocab.
static_assert(kVocabSize > 0 && kHiddenSize > 0,
              "the tied table needs both a vocabulary and a width");
// Routed-expert GEMV floor: the decode rejects a K that is not a multiple of
// 32, and the MoE intermediate width is the downgoing K.
static_assert(kMoeIntermediateSize % 32 == 0,
              "moe_intermediate_size must be a multiple of 32 for the routed GEMV");

} // namespace frozen
} // namespace gemma_med2
} // namespace lsxcommon

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::gemma_med2::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::gemma_med2::frozen

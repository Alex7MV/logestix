#pragma once
#include "lsxcommon/verification_kind.h"

// Muse-Glimmer-1.5-30B frozen geometry passport (Model Ingestion Protocol
// stage 3, sibling variant of muse-glimmer-30b).
//
// Source of truth: /mnt/fast_storage/lsx_model/meta-models/Muse-Glimmer-1.5-30B
// (config.json text_config + safetensors headers, audited 2026-12-19).
// Stage 0 triage compared the 1.5-30B checkpoint field by field with
// meta-models/Muse-Glimmer-30B:
//   * every one of the 1436 tensor names / shapes / dtypes is identical;
//   * tokenizer.json is byte-identical;
//   * text_config geometry is identical, with ONE difference:
//     max_position_embeddings 1048576 (1M) instead of 131072;
//   * text_config.pad_token_id is now 200018 (parent carried null in
//     text_config and generation_config supplied it);
//   * vision_config adds use_ij_pos_encoding + video_compression_ratio (ballast,
//     never applied);
//   * chat_template.jinja is a new ATEM revision (system prompt, tool schema
//     rendering, reasoning_effort mapping) handled by the v15 codec in
//     muse_tool_format.{h,cpp}.
//
// The independence guard requires one namespace per REGISTERED model, so these
// constants are re-declared here instead of shared with the parent's
// `lsxcommon::muse_dense::frozen` (same pattern as the Feynman / DeepSeek-1017
// siblings). This header is a LEAF: it includes no other model's passport and is
// device-safe (no abseil, no arrow).

#include <cstddef>
#include <cstdint>

namespace lsxcommon {
namespace muse_dense_15 {
namespace frozen {

// ── Identity ────────────────────────────────────────────────────────────────
inline constexpr const char *kModelType = "muse-glimmer-1.5-30b";
inline constexpr const char *kSourceModelType = "muse_glimmer";
inline constexpr const char *kCardName = "Muse-Glimmer-1.5-30B";
inline constexpr int kTokenizerKind = 3;   // o200k/Llama-3 byte-level BPE

// ── Frozen compile-time geometry (config.json + safetensors, 2026-12-19) ───
inline constexpr int kHiddenSize = 6656;
inline constexpr int kNumLayers = 52;
inline constexpr int kIntermediateSize = 19968;
inline constexpr int kVocabSize = 202048;
inline constexpr int kBaseVocabSize = 200000;   // BPE table; rest are added
inline constexpr int kNumHeads = 32;
inline constexpr int kNumKVHeads = 2;
inline constexpr int kHeadDim = 128;
inline constexpr int kQRows = kNumHeads * kHeadDim;      // 4096 (NOT hidden)
inline constexpr int kKvRows = kNumKVHeads * kHeadDim;   // 256
inline constexpr int kSlidingWindow = 2048;
// 1.5-30B: 1M declared context (parent: 131072). This is the one text_config
// geometry delta; the Load gate checks it against model.index.json.
inline constexpr int kMaxPositionEmbeddings = 1048576;

// The [sliding, sliding, sliding, full] pattern: layer l is full iff
// l % 4 == 3 (3, 7, …, 51 — verified against config.json `layer_types`).
inline constexpr int kFullLayerPeriod = 4;
inline constexpr int kNumFullLayers = kNumLayers / kFullLayerPeriod;   // 13
inline constexpr int kNumSlidingLayers = kNumLayers - kNumFullLayers;  // 39

constexpr bool IsFullLayer(int layer) { return layer % kFullLayerPeriod == 3; }

// RoPE theta 500000 on the sliding layers ONLY; the full-attention layers
// are NoPE (config `layer_rope_theta[i] == 0` -> position_embeddings=None).
inline constexpr double kRopeTheta = 500000.0;
constexpr double RopeThetaForLayer(int layer)
{
    return IsFullLayer(layer) ? 0.0 : kRopeTheta;
}
constexpr int WindowForLayer(int layer)
{
    return IsFullLayer(layer) ? 0 : kSlidingWindow;
}

// ── Attention semantics ─────────────────────────────────────────────────────
// Weightless per-head RMSNorm on q and k, then Q *= qk_scale_factor, then the
// STANDARD 1/sqrt(head_dim) score scale. The attention output is multiplied
// elementwise by sigmoid(self_attn.gate_proj(x)) BEFORE o_proj.
inline constexpr float kQkScaleFactor = 3.87f;
inline constexpr float kAttentionScale = 0.08838834764831845f;  // 1/sqrt(128)

// ── Norms ───────────────────────────────────────────────────────────────────
inline constexpr double kRmsNormEps = 1e-5;
inline constexpr double kPostNormEps = 1e-8;

// ── Logits ──────────────────────────────────────────────────────────────────
// logits = cap * tanh(raw * multiplier / cap).
inline constexpr float kFinalLogitSoftcap = 20.0f;
inline constexpr float kOutputMultiplier = 0.19611613513818404f;

// ── Special tokens (tokenizer.json added_tokens / generation_config.json) ──
inline constexpr int32_t kBosId = 200000;         // <|begin_of_text|>
inline constexpr int32_t kEosIdText = 200001;     // <|end_of_text|>
inline constexpr int32_t kEosIdTurn = 200008;     // <|eot|>
inline constexpr int32_t kPadId = 200018;         // <|finetune_right_pad|>
inline constexpr int32_t kMarkerEom = 200007;     // <|eom|>
inline constexpr int32_t kMarkerStart = 200022;   // <|start|>
inline constexpr int32_t kMarkerMessage = 200023; // <|message|>
inline constexpr int32_t kMarkerImage = 200090;   // <|image|>
inline constexpr int32_t kMarkerVideo = 200091;   // <|video|>
inline constexpr int32_t kMarkerPatch = 200092;   // <|patch|>

// ── Geometry invariants ─────────────────────────────────────────────────────
static_assert(kHiddenSize > 0 && kIntermediateSize > 0 && kVocabSize > 0,
              "positive Muse-Glimmer geometry required");
static_assert(kNumHeads % kNumKVHeads == 0 && kNumKVHeads > 0,
              "num_attention_heads must be a multiple of num_key_value_heads");
static_assert(kQRows != kHiddenSize,
              "q/o rows are heads*head_dim, not hidden_size");
static_assert(kNumFullLayers * kFullLayerPeriod == kNumLayers,
              "the 3:1 sliding/full pattern must divide the depth exactly");
static_assert(kBaseVocabSize < kVocabSize,
              "added special tokens live above the BPE table");
static_assert(kBosId >= kBaseVocabSize && kMarkerPatch < kVocabSize,
              "special ids must sit in the added-token range");
static_assert(kMaxPositionEmbeddings == 1048576,
              "1.5-30B declares a 1M token context");

} // namespace frozen
} // namespace muse_dense_15
} // namespace lsxcommon

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::muse_dense_15::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::muse_dense_15::frozen

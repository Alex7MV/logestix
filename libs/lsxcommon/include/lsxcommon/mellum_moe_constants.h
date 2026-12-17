#pragma once
#include "lsxcommon/verification_kind.h"

// JetBrains/Mellum2-12B-A2.5B-Thinking frozen passport.
//
// Stage 0 triage: `MellumForCausalLM` — a decoder-only MoE built on the
// Qwen3-MoE contour (GQA + per-head QK RMSNorm + SwiGLU + softmax router with
// renormalized top-k) plus four deltas that exist in no ingested family:
//
//   1. TWO RoPE TABLES, selected by layer type (`config.rope_parameters` is a
//      map keyed by "sliding_attention"/"full_attention", not a scalar theta).
//      The sliding layers use plain RoPE theta 500000 over all 128 dims; the
//      seven full-attention layers use YaRN (factor 16, original 8192,
//      beta_fast 32 / beta_slow 1) AND multiply cos and sin by the config's
//      `attention_factor` 1.2772588722239782. A single global theta, or a YaRN
//      port that drops the attention factor, still produces fluent text.
//   2. HYBRID attention from `config.layer_types`: three sliding-window layers
//      then one full-attention layer, repeating — 7 full layers.
//   3. ROUTED-ONLY MoE. `mlp_layer_types` is "sparse" on all 28 layers and the
//      checkpoint carries NO `shared_expert*` and no dense `mlp.gate_proj`.
//   4. NO projector/vision tower, no MTP head: nothing to strip.
//
// Verified against the source checkpoint on 2026-11-29
// (config.json + 5-shard inventory, 36 734 tensors... 12 149 923 072 params,
// 24.30 GB BF16):
//   attention      : q [4096,2304], k/v [512,2304], o [2304,4096],
//                    q_norm/k_norm [128]; `attention_bias: false` (no biases)
//   router         : layers.N.mlp.gate.weight [64,2304] BF16
//   routed experts : 28 layers x 64 experts x {gate,up [896,2304],
//                    down [2304,896]} BF16
//   embed / lm_head: [98304,2304], NOT tied
//   norms          : input/post_attention/self_attn q_norm/k_norm, all [..]
//   ballast        : none
//
// Semantics pinned here (each was a candidate for a silently wrong token):
//   - attention scale 1/sqrt(128) at QK only, no value scale, no output gate
//   - per-head RMSNorm over head_dim (plain weight form, eps 1e-6) applied to
//     q and k BEFORE the rotary
//   - sliding window 1024 INCLUDING the current token -> start = pos-1023
//   - router: fp32 logits, softmax over ALL 64 experts, top-8 (lower index wins
//     ties), renormalize the eight (`norm_topk_prob: true`)
//   - residual stream FP16; router and MoE combination F32
//   - the reference tokenizer prepends no BOS id: `bos_token_id` is 0 but
//     `add_special_tokens=True` on "Hello" is {7995}, and the chat template
//     spells `<|im_start|>` itself. Feeding a bos id would duplicate the frame.
#include <cstdint>

namespace lsxcommon {
namespace mellum {
namespace frozen {

inline constexpr char kType[] = "mellum2-12b-a2.5b-thinking";
inline constexpr char kFormatTag[] = "logestix-mellum-nvfp4";
// The vault directory. model.index.json's "model" field carries THIS, not the
// display name: gpu::detect_model_type folds it (lower-case, spaces -> '-') and
// the result must be a registered factory key, or loading a model BY PATH dies
// with "no registered model for type 'jetbrains-mellum2-...'". Verified against
// the two existing artifacts (Qwen3.5-9B, Phi-4), which both write the directory.
inline constexpr char kModelDir[] = "Mellum2-12B-A2.5B-Thinking";
inline constexpr char kModelName[] = "JetBrains Mellum2 12B A2.5B Thinking";

// ── Frozen backbone geometry ────────────────────────────────────────────────
inline constexpr int kHidden = 2304;
inline constexpr int kLayers = 28;
inline constexpr int kHeads = 32;
inline constexpr int kKvHeads = 4;
inline constexpr int kHeadDim = 128;
inline constexpr int kVocab = 98304;

inline constexpr int kMoeIntermediate = 896;
inline constexpr int kNumExperts = 64;
inline constexpr int kTopK = 8;
// `intermediate_size` is unused by this checkpoint (all layers are sparse) but
// the config carries 7168; recorded so a future dense sibling cannot be
// mistaken for this one.
inline constexpr int kDenseIntermediate = 7168;

// Sliding window INCLUDING the current token (HF create_sliding_window_causal_mask).
inline constexpr int kWindow = 1024;
inline constexpr int kNumFullAttnLayers = 7;
// full_attention at layers 3, 7, 11, ... 27 (i % 4 == 3).
inline constexpr int kFullAttnLayers[kNumFullAttnLayers] = {3, 7, 11, 15, 19, 23, 27};

inline constexpr int kMaxPositionEmbeddings = 131072;

// ── Numeric constants ──────────────────────────────────────────────────────
inline constexpr float kRmsEps = 1e-6f;
inline constexpr float kAttnScale = 0.08838834764831845f;  // 1/sqrt(128)

// Sliding layers: plain RoPE over all 128 dims.
inline constexpr float kRopeThetaSliding = 500000.0f;
// Full layers: YaRN. attention_factor multiplies BOTH cos and sin.
inline constexpr float kRopeThetaFull = 500000.0f;
inline constexpr float kYarnFactor = 16.0f;
inline constexpr int kYarnOriginalMaxPos = 8192;
inline constexpr float kYarnBetaFast = 32.0f;
inline constexpr float kYarnBetaSlow = 1.0f;
inline constexpr float kYarnAttentionFactor = 1.2772588722239782f;
// No partial rotary: `rope_parameters` carries no partial_rotary_factor for
// either layer type, so rotary_dim == head_dim.
inline constexpr int kRotaryDim = 128;

// ── Tokenizer / chat protocol ids ──────────────────────────────────────────
// tokenizer.json added_tokens: ids 0..22, 25..28, 33, 34 are special; 23, 24
// and 29..32 are plain (they survive decode, so the parser scans text for them).
inline constexpr int kEndOfTextId = 0;            // <|endoftext|> (bos/pad/unk)
inline constexpr int kBosId = -1;                 // reference prepends nothing
inline constexpr int kPadId = 0;                  // <|endoftext|>
inline constexpr int kEosId = 28;                 // <|im_end|>

inline constexpr int kImStartId = 27;             // <|im_start|>   special
inline constexpr int kImEndId = 28;               // <|im_end|>     special
inline constexpr int kThinkBeginId = 23;          // <think>        plain
inline constexpr int kThinkEndId = 24;            // </think>       plain
inline constexpr int kToolCallBeginId = 29;       // <tool_call>    plain
inline constexpr int kToolCallEndId = 30;         // </tool_call>   plain
inline constexpr int kToolResponseBeginId = 31;   // <tool_response> plain
inline constexpr int kToolResponseEndId = 32;     // </tool_response> plain
inline constexpr int kSystemTokenId = 21;         // <system>       special
inline constexpr int kUserTokenId = 25;           // <user>         special
inline constexpr int kAssistantTokenId = 1;       // <assistant>    special

// `<tools>` / `</tools>` are NOT added tokens: the template writes them as
// plain text, so the codec BPE-encodes them like any other word.
inline constexpr char kToolsBeginText[] = "<tools>";
inline constexpr char kToolsEndText[] = "</tools>";

// ── Compile-time relations (MODEL INGEST INVARIANT step 3) ─────────────────
static_assert(kLayers == 28, "mellum backbone is 28 layers");
static_assert(kHidden == 2304, "mellum hidden is 2304");
static_assert(kHidden % 256 == 0, "hidden tiles cleanly on Blackwell");
static_assert(kMoeIntermediate % 128 == 0, "moe intermediate tiles cleanly");
static_assert(kHeads * kHeadDim == 4096, "q/o projection width");
static_assert(kKvHeads * kHeadDim == 512, "k/v projection width");
static_assert(kHeads % kKvHeads == 0, "GQA groups");
static_assert(kHeads / kKvHeads == 8, "mellum GQA group is 8");
static_assert(kHeadDim % 2 == 0, "rotate-half pairing");
static_assert(kRotaryDim == kHeadDim, "no partial rotary in this checkpoint");
static_assert(kTopK > 0 && kTopK <= kNumExperts, "bad top-k");
static_assert(kWindow > 1, "sliding window includes the current token");
static_assert(kNumFullAttnLayers > 0 && kNumFullAttnLayers < kLayers,
              "hybrid attention needs both layer kinds");
static_assert(kLayers == 4 * kNumFullAttnLayers,
              "the checkpoint repeats sliding x3 + full x1");
static_assert(kVocab == 98304, "vocabulary size");
static_assert(kEosId < kVocab && kPadId >= 0 && kBosId < 0,
              "tokenizer specials");

// The hybrid pattern is positional, so it is a function, not a table lookup in
// the hot loop: layer l is full attention iff (l % 4) == 3.
constexpr bool IsFullAttn(int layer)
{
    return layer >= 0 && layer < kLayers && (layer % 4) == 3;
}

constexpr bool IsSlidingAttn(int layer) { return !IsFullAttn(layer); }

constexpr bool IsEosId(int id) { return id == kEosId; }

// Guards the function against the frozen table, so a change to one without the
// other is a compile error rather than a kernel that rotates the wrong table.
constexpr bool FullAttnTableMatchesPattern()
{
    for (int i = 0; i < kNumFullAttnLayers; ++i)
        if (!IsFullAttn(kFullAttnLayers[i])) return false;
    for (int l = 0; l < kLayers; ++l) {
        bool in_table = false;
        for (int i = 0; i < kNumFullAttnLayers; ++i)
            if (kFullAttnLayers[i] == l) in_table = true;
        if (in_table != IsFullAttn(l)) return false;
    }
    return true;
}
static_assert(FullAttnTableMatchesPattern(),
              "the full-attention table and the l%4==3 pattern must agree");

} // namespace frozen
} // namespace mellum
} // namespace lsxcommon

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::mellum::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::mellum::frozen

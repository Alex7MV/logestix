#pragma once
#include "lsxcommon/verification_kind.h"

// Nanbeige4.3-3B frozen geometry passport (Model Ingestion Protocol stage 3).
//
// Nanbeige4.3-3B is a looped dense decoder (NanbeigeForCausalLM, model_type
// "nanbeige"): 22 physical decoder layers applied twice (num_loops = 2), with
// model.norm applied after EVERY loop (skip_loop_final_norm = false). Attention
// is rectangular GQA (48 Q heads x 128 = 6144 rows, 8 KV heads x 128 = 1024,
// hidden_size = 3072), full-dimension rotate-half RoPE (theta 1.2e8), SwiGLU
// MLP, RMSNorm eps 1e-5, untied BF16 embed/lm_head. Every layer owns ONE KV
// cache slot per loop (loop_idx * num_layers + layer_idx -> 44 slots).
//
// This header is a LEAF: no other model's passport may be included
// (model-independence invariant). Device-safe: no abseil containers/streams.

#include <cstdint>
#include <string>

#include "lsxcommon/vram_estimate.h"

namespace lsxcommon {
namespace nanbeige {

// Loaded/converted topology of a Nanbeige checkpoint (geometry + loop fields +
// special tokens + mandatory conversion-time VRAM profile). Device-safe.
struct NanbeigeTopology {
    int64_t layout = 0;  // model.index.json schema generation
    int num_layers = 0;          // physical decoder layers
    int num_loops = 0;           // applications of the physical stack
    bool skip_loop_final_norm = false;
    int hidden_size = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int max_position_embeddings = 0;
    double rms_norm_eps = 1e-5;
    double rope_theta = 120000000.0;
    double attention_scale = 0.08838834764831845;
    int bos_id = -1;
    int eos_id = -1;
    int pad_id = -1;
    int total_pinned_tensors = 0;
    std::string model;
    std::string codec_profile;
    VramProfile vram{};      // conversion-time VRAM requirements (mandatory)
    std::string error_msg;   // non-empty when model.index.json is invalid

    int QSize() const { return num_attention_heads * head_dim; }
    int KvSize() const { return num_key_value_heads * head_dim; }
    int KvSlots() const { return num_layers * num_loops; }
};

namespace frozen {

// ── Frozen compile-time geometry (config.json, 2027-01-02) ─────────────────
inline constexpr int kHiddenSize = 3072;
inline constexpr int kNumLayers = 22;
inline constexpr int kNumLoops = 2;
inline constexpr int kKvSlots = kNumLayers * kNumLoops;  // 44
inline constexpr int kNumHeads = 48;
inline constexpr int kNumKVHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kQSize = kNumHeads * kHeadDim;     // 6144
inline constexpr int kKvSize = kNumKVHeads * kHeadDim;  // 1024
inline constexpr int kIntermediateSize = 10752;
inline constexpr int kVocabSize = 166144;

inline constexpr double kRmsNormEps = 1e-5;
inline constexpr double kRopeTheta = 120000000.0;
inline constexpr float kAttentionScale = 0.08838834764831845f;  // 1/sqrt(128)
inline constexpr int kMaxPositionEmbeddings = 524288;
inline constexpr bool kSkipLoopFinalNorm = false;

// Special / added token ids (config.json + tokenizer_config.json).
inline constexpr int32_t kBosId = 166100;         // <|im_start|>
inline constexpr int32_t kEosId = 166101;         // <|im_end|>
inline constexpr int32_t kPadId = 0;              // <unk>
inline constexpr int32_t kMarkerEndOfText = 166102;
inline constexpr int32_t kMarkerThink = 166103;
inline constexpr int32_t kMarkerThinkEnd = 166104;
inline constexpr int32_t kMarkerToolCall = 166105;
inline constexpr int32_t kMarkerToolCallEnd = 166106;

// Compile-time geometry invariants.
static_assert(kQSize == kNumHeads * kHeadDim,
              "Q projection width must be num_attention_heads * head_dim");
static_assert(kKvSize == kNumKVHeads * kHeadDim,
              "KV projection width must be num_key_value_heads * head_dim");
static_assert(kNumHeads % kNumKVHeads == 0 && kNumKVHeads > 0,
              "GQA group size must divide the query heads");
static_assert(kHiddenSize != kQSize,
              "Nanbeige attention is rectangular (3072 hidden vs 6144 Q rows)");
static_assert(kNumLayers > 0 && kNumLoops >= 1 &&
                  kKvSlots == kNumLayers * kNumLoops,
              "positive looped geometry required");
static_assert(kVocabSize > kNumHeads, "vocab must cover the special ids");
static_assert(kBosId > 0 && kEosId > kBosId && kMarkerToolCallEnd < kVocabSize,
              "special ids must sit in the checkpoint vocab");

} // namespace frozen
} // namespace nanbeige
} // namespace lsxcommon

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::nanbeige::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::nanbeige::frozen

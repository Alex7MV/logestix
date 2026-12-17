#pragma once
#include "lsxcommon/verification_kind.h"

// Frozen Qwen4-35B-A3B geometry (compile-time passport).
// Source of truth: /mnt/fast_storage/lsx_model/Qwen/Qwen4-35B-A3B/config.json
// (text_config, model_type qwen4_moe_text), audited 2026-12-04 against the
// 33-shard index and the shard headers:
//   40 layers -> 10 x (3 GatedDeltaNet + 1 QSA), 16Q/2KV x 256d QSA with
//   partial RoPE on 64 dims, indexer 4Q/1KV x 128d budget 2048 compress 4,
//   GDN 16 key / 32 value heads x 128d conv 4, hc_count 4 lowrank 256,
//   MoE 256 experts top-8 I=512, shared I=512, vocab 248320,
//   PLE layer idx 1 (config ple_layer_ids [2], 1-based) 16 heads x 128d,
//   ngram base 10000000 with make_ngram_vocab_size_divisible_by 512,
//   padded row space 160003584 in 128 shards of 1250028 rows,
//   eos [<|im_end|>=248046, <|endoftext|>=248044], pad 248044.
//
// The module graph is identical to qwen3.8-flash-next (qwen4_exp_text) —
// verified 2026-12-04: instantiating the qwen4_exp text model from this
// checkpoint's text_config yields 973 tensors with 0 shape mismatches, the only
// difference being that this release ships the PLE table as 128 shards of
// [1250028, 128] rather than one fused tensor. What differs is this geometry,
// the n-gram row divisor, and the chat template.

#include <cstdint>

namespace lsxcommon::qwen_moe_v4 {
namespace frozen {

// Dense backbone.
inline constexpr int kHidden = 2048;
inline constexpr int kLayers = 40;
inline constexpr int kFullAttnInterval = 4;  // full attention at i%4==3
inline constexpr int kHeads = 16;
inline constexpr int kKVHeads = 2;
inline constexpr int kHeadDim = 256;
inline constexpr int kRotaryDim = 64;  // 256 * partial_rotary_factor 0.25

// Gated DeltaNet (linear attention).
inline constexpr int kLinearNumKeyHeads = 16;
inline constexpr int kLinearNumValueHeads = 32;
inline constexpr int kLinearKeyHeadDim = 128;
inline constexpr int kLinearValueHeadDim = 128;
inline constexpr int kLinearConvKernelDim = 4;
inline constexpr int kLinearKvRepeat = 2;  // 32/16 repeat_interleave

// QSA indexer (micro-block selection).
inline constexpr int kIndexerNHeads = 4;
inline constexpr int kIndexerKVHeads = 1;
inline constexpr int kIndexerHeadDim = 128;
inline constexpr int kIndexerBudget = 2048;    // tokens
inline constexpr int kIndexerCompress = 4;     // tokens per block
inline constexpr int kIndexerBlockTopk = 512;  // 2048 / 4

// Hyper-connections (GatedResidual).
inline constexpr int kHcCount = 4;
inline constexpr int kHcLowrank = 256;
inline constexpr int kHcHidden = kHidden * kHcCount;  // 8192

// MoE.
inline constexpr int kNumExperts = 256;
inline constexpr int kTopK = 8;
inline constexpr int kMoeIntermediate = 512;
inline constexpr int kSharedIntermediate = 512;
inline constexpr int kVocab = 248320;

// PLE (n-gram embedding, layer 2 / HF layer_idx 1).
inline constexpr int kPleLayerIdx = 1;  // HF layer_idx; tensor prefix layers.1.ple
inline constexpr int kPleNgramSize = 3;
inline constexpr int kPleHeadsPerNgram = 8;
inline constexpr int kPleHeads = (kPleNgramSize - 1) * kPleHeadsPerNgram;  // 16
inline constexpr int kPleEmbedDim = 2048;                                  // == kHidden
inline constexpr int kPleHeadDim = kPleEmbedDim / kPleHeads;               // 128
inline constexpr int kPleSplitParts = 128;
// The checkpoint declares 512 here where qwen4_exp declares 128. For THIS
// checkpoint's row total both happen to produce a valid padded size, which is
// exactly why it must be a gate: the row space is padded to a multiple of the
// divisor and the shard arithmetic divides by it.
inline constexpr int kPleRowDivisor = 512;
inline constexpr int64_t kPleNgramVocabBase = 10000000;
inline constexpr int64_t kPleSeed = 1234;
inline constexpr int kPleConvKernel = 4;
inline constexpr int kPleConvDilation = kPleNgramSize;                           // 3
inline constexpr int kPleConvStateLen = (kPleConvKernel - 1) * kPleConvDilation; // 9
// Padded row space and its per-shard row count, from the checkpoint's own
// shard shape [1250028, 128] * 128 shards.
inline constexpr int64_t kPlePaddedRows = 160003584;
inline constexpr int kPleRowsPerShard = 1250028;

// Special tokens.
inline constexpr int kBosTokenId = 248044;    // explicit in the 4.x config
inline constexpr int kEosPrimary = 248046;    // <|im_end|>
inline constexpr int kEosSecondary = 248044;  // <|endoftext|>
inline constexpr int kPadId = 248044;
inline constexpr int kImStart = 248045;
inline constexpr int kImEnd = 248046;
inline constexpr int kToolCall = 248058;
inline constexpr int kThink = 248068;
inline constexpr int kThinkEnd = 248069;

// Numerics.
inline constexpr double kRmsNormEps = 1e-6;
inline constexpr double kPartialRotaryFactor = 0.25;
inline constexpr double kRopeTheta = 10000000.0;

// Verified window: the checkpoint declares 1048576, which a 32 GB card cannot
// hold once the indexer and KV state are charged. kMaxContext in
// qwen_moe_exp_inference.h is the shipped policy (262144) and is shared with
// the qwen4_exp member.
inline constexpr int kDeclaredMaxContext = 1048576;

// Frozen-geometry passport invariants (MODEL INGEST INVARIANT step 3).
static_assert(kLayers % kFullAttnInterval == 0, "hybrid pattern incomplete");
static_assert(kTopK <= kNumExperts, "top-k exceeds expert count");
static_assert(kLinearNumValueHeads % kLinearNumKeyHeads == 0,
              "GDN repeat mismatch");
static_assert(kLinearNumValueHeads / kLinearNumKeyHeads == kLinearKvRepeat,
              "GDN repeat factor");
static_assert(kPleHeads * kPleHeadDim == kPleEmbedDim, "PLE head geometry");
static_assert(kHcCount * kHidden == kHcHidden, "hc layout");
static_assert(kIndexerBudget % kIndexerCompress == 0,
              "indexer block geometry");
static_assert(kIndexerBudget / kIndexerCompress == kIndexerBlockTopk,
              "indexer top-k blocks");
static_assert(kPlePaddedRows % kPleSplitParts == 0,
              "PLE row space must split evenly across its shards");
static_assert(kPlePaddedRows / kPleSplitParts == kPleRowsPerShard,
              "rows per PLE shard, from the checkpoint's own shard shape");
static_assert(kPlePaddedRows % kPleRowDivisor == 0,
              "the padded row space is a multiple of the declared divisor");
static_assert(kPleHeadDim == 128, "PLE head dim fixed by checkpoint shards");
static_assert(kPleEmbedDim == kHidden, "PLE row width equals the hidden size");

} // namespace frozen
} // namespace lsxcommon::qwen_moe_v4

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::qwen_moe_v4::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::qwen_moe_v4::frozen

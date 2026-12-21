#pragma once
#include "lsxcommon/verification_kind.h"

// Frozen Nemotron-Labs-Cascade-3-30B-A3B geometry (compile-time passport).
//
// Source of truth:
// <source root>/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/config.json
// (model_type nemotron_h, NemotronHForCausalLM) + the safetensors inventory
// audit: 52 layers (23 mamba / 23 moe / 6 full attention at 5/12/19/26/33/42),
// hidden 2688, mamba2 d_inner 4096 (64x64), n_groups 8, state 128, conv 4,
// in_proj 10304, MoE 128 experts top-6 relu2 I=1856 + shared I=3712,
// vocab 131072, eps 1e-5.
//
// The architecture and geometry are identical to
// Nemotron-3.5-Lightning-30B-A3B; the MODEL is not. This row owns a distinct
// namespace and passport because it carries its own chat template, tokenizer
// post-processor (a TemplateProcessing `<s>` prefix) and parity goldens.

#include <cstdint>

namespace lsxcommon::nemotron_cascade {
namespace frozen {

inline constexpr const char *kType = "nemotron-labs-cascade-3-30b-a3b";
inline constexpr const char *kModelName =
    "Nemotron-Labs-Cascade-3-30B-A3B";

inline constexpr int kHidden = 2688;
inline constexpr int kLayers = 52;
inline constexpr int kVocab = 131072;
inline constexpr int kMambaLayers = 23;
inline constexpr int kMoeLayers = 23;
inline constexpr int kAttnLayers = 6;
inline constexpr int kAttnLayerIdx[kAttnLayers] = {5, 12, 19, 26, 33, 42};
inline constexpr double kRmsEps = 1e-5;

// Mamba-2 (NemotronHMamba2Mixer).
inline constexpr int kMambaHeads = 64;
inline constexpr int kMambaHeadDim = 64;
inline constexpr int kMambaDInner = kMambaHeads * kMambaHeadDim;      // 4096
inline constexpr int kSsmStateSize = 128;
inline constexpr int kSsmGroups = 8;
inline constexpr int kMambaConvKernel = 4;
inline constexpr int kMambaConvDim =
    kMambaDInner + 2 * kSsmGroups * kSsmStateSize;                    // 6144
inline constexpr int kMambaInProj =
    kMambaDInner + kMambaConvDim + kMambaHeads;                       // 10304
inline constexpr int kMambaGroupSize = kMambaDInner / kSsmGroups;     // 512
inline constexpr int kMambaChunk = 128;
inline constexpr float kDtMin = 0.001f;

// Full attention (NemotronHAttention). Like the Lightning sibling, these
// layers are NoPE: position comes from the Mamba-2 layers.
inline constexpr int kHeads = 32;
inline constexpr int kKVHeads = 2;
inline constexpr int kHeadDim = 128;
inline constexpr double kRopeTheta = 10000.0;

// MoE (NemotronHMoE / NemotronHTopkRouter).
inline constexpr int kNumRouted = 128;
inline constexpr int kTopK = 6;
inline constexpr int kMoeIntermediate = 1856;
inline constexpr int kSharedIntermediate = 3712;
inline constexpr float kRoutedScale = 2.5f;

// Tokenizer ids. config.json carries eos_token_id 11; generation_config.json
// declares the full stop set [2, 11].
inline constexpr int kBosTokenId = 1;
inline constexpr int kPadTokenId = 0;
inline constexpr int kEosTokenIds[] = {2, 11};
inline constexpr int kNumEosTokenIds =
    static_cast<int>(sizeof(kEosTokenIds) / sizeof(kEosTokenIds[0]));

static_assert(kMambaLayers + kMoeLayers + kAttnLayers == kLayers,
              "layer mix must sum to kLayers");
static_assert(kMambaHeads * kMambaHeadDim == kMambaDInner,
              "mamba d_inner geometry");
static_assert(kMambaDInner + kMambaConvDim + kMambaHeads == kMambaInProj,
              "in_proj geometry");
static_assert(kMambaDInner % kSsmGroups == 0, "gated-norm group geometry");
static_assert(kTopK <= kNumRouted, "top-k exceeds expert count");
static_assert(kHeadDim * kHeads == 4096 && kHeadDim * kKVHeads == 256,
              "attention projection geometry");
static_assert(kNumEosTokenIds == 2 && kEosTokenIds[0] == 2 &&
                  kEosTokenIds[1] == 11,
              "the vault's stop set is [2, 11]");

}  // namespace frozen
}  // namespace lsxcommon::nemotron_cascade

namespace lsxcommon::nemotron_cascade::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
}  // namespace lsxcommon::nemotron_cascade::frozen
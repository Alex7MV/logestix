#pragma once

// Zyphra/ZONOS3-Small frozen geometry passport.
//
// Source of truth: lm/zonos3/params.json (model block) of the checkpoint.
// The converter and loader both static_assert against these values; a
// synthetic-geometry test may relax them only through
// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1.

#include "lsxcommon/verification_kind.h"

namespace lsxcommon {
namespace zonos {
namespace frozen {

inline constexpr int kNumLayers = 48;
inline constexpr int kHidden = 2560;
inline constexpr int kNumAttentionHeads = 32;
inline constexpr int kNumKeyValueHeads = 4;
inline constexpr int kHeadDim = 128;
inline constexpr int kMaxSeqLen = 16384;

inline constexpr int kGdnLayers = 36;
inline constexpr int kFullAttnLayers = 12;
inline constexpr int kGdnQkHeads = 12;
inline constexpr int kGdnVHeads = 24;
inline constexpr int kGdnHeadDim = 128;
inline constexpr int kGdnInnerDim = 1536;
inline constexpr int kGdnValueDim = 3072;
inline constexpr int kGdnConvDim = 6144;
inline constexpr int kGdnConvKernel = 4;

inline constexpr int kDenseFfnHidden = 5120;
inline constexpr int kMoeExperts = 256;
inline constexpr int kMoeTopK = 8;
inline constexpr int kMoeExpertHidden = 2560;
inline constexpr int kMoeLatentDim = 640;
inline constexpr int kMoeStartLayer = 1;

inline constexpr int kAttnResQueries = 97;
inline constexpr int kAttnResBlocks = 12;
inline constexpr int kAttnResLayersPerBlock = 4;
inline constexpr int kAttnResBlockSize = 8;

inline constexpr int kTextVocab = 41088;
inline constexpr int kTextPadId = 41088;
inline constexpr int kAudioCodebooks = 10;
inline constexpr int kAudioVocab = 4098;
inline constexpr int kAudioPadId = 4097;
inline constexpr int kAudioHeadRows = 40980;

inline constexpr int kBosId = 2;
inline constexpr int kEosId = 3;
inline constexpr int kChatEndId = 40967;
inline constexpr int kChatSystemId = 40964;
inline constexpr int kChatUserId = 40965;
inline constexpr int kChatAssistantId = 40966;
inline constexpr int kChatChatId = 40973;

inline constexpr float kNormEps = 1e-5f;
inline constexpr float kQkNormEps = 1e-6f;
inline constexpr float kRopeTheta = 10000.0f;
inline constexpr float kLogitSoftcap = 15.0f;

// The vendor runs the residual stream in BF16, whose range is ~3e38. The
// neutral engine stores activations in FP16 (max 65504), which ZONOS exceeds
// by layer 3. Scaling the residual and every branch output by 2^-14 keeps
// FP16 storage finite without pushing the small post-block activations into
// the subnormal range (2^-16 did, and the resulting precision loss moved
// router choices and flipped near-tie logits). AttnRes RMS-normalizes every
// source before use, so its outputs (and therefore the final logits) are
// invariant to this factor.
inline constexpr float kResidualScale = 1.0f / 16384.0f;

inline constexpr const char *kModelType = "zonos3-small";
inline constexpr const char *kFamily = "zonos";
inline constexpr const char *kFormatTag = "logestix-zonos3-nvfp4";

} // namespace frozen
} // namespace zonos
} // namespace lsxcommon

namespace lsxcommon::zonos::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::zonos::frozen

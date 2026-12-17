#pragma once
#include "lsxcommon/verification_kind.h"

// Zyphra/ZAYA1.5-8B-Diffusion frozen geometry passport.
//
// Source of truth: config.json shipped with the checkpoint (2026-12-10).
// The text backbone is 40 x (Compressed Convolutional Attention + top-1 MoE).
// The checkpoint's separate diffusion draft heads are NOT part of the AR
// graph: v1 counts and names their tensors, but stores no plane for them and
// never executes them.
//
// This header is a LEAF: no other model passport may be included and no
// abseil container may be reachable from a .cu including it.

#include <cstdint>

namespace lsxcommon {
namespace zaya {
namespace frozen {

inline constexpr int kHidden = 2048;
inline constexpr int kLayers = 40;
inline constexpr int kHeads = 8;
inline constexpr int kKvHeads = 2;
inline constexpr int kHeadDim = 128;
inline constexpr int kQSize = kHeads * kHeadDim;      // 1024
inline constexpr int kKvSize = kKvHeads * kHeadDim;   // 256
inline constexpr int kIntermediate = 2048;
inline constexpr int kExperts = 16;
inline constexpr int kTopK = 1;
inline constexpr int kRouterClasses = kExperts + 1;  // + skip expert
inline constexpr int kRouterHidden = 256;
inline constexpr int kCcaTime0 = 2;
inline constexpr int kCcaTime1 = 2;
inline constexpr int kCcaKernel = (kCcaTime0 - 1) + (kCcaTime1 - 1); // 2
inline constexpr int kConvChannels = kQSize + kKvSize;                // 1280
inline constexpr int kVocab = 262272;
inline constexpr int kMaxPositionEmbeddings = 131072;
inline constexpr double kRmsNormEps = 1e-5;
inline constexpr double kRopeTheta = 5000000.0;
inline constexpr double kPartialRotaryFactor = 0.5;
inline constexpr int kRotaryDim = 64;
inline constexpr int kBosId = 2;
inline constexpr int kPadId = 0;
inline constexpr int kEosPrimary = 106;
inline constexpr int kEosSecondary = 1;  // generation_config.json eos list

// Source tensor inventory, measured from the checkpoint's own
// model.safetensors.index.json (2026-12-10):
//
//   1283 active + 3 diffusion draft = 1286 total keys
//
// The 1283 split as 40 layers x 32 tensors, minus layer 0's missing
// `router_states_scale` (the cross-layer state starts at layer 1), plus the four
// global tensors (embed, final norm, input affine scale and bias). A layer's 32
// are: 2 norms, o_proj, q/k/v_current/v_delayed, 4 convolution tensors,
// qk_norm.temp, 8 residual-affine vectors, router down w+b, router_states_scale,
// 5 router-MLP tensors, balancing_biases, and the 2 fused expert tensors.
inline constexpr int kSourceActiveTensors = 1283;
inline constexpr int kSpeculativeTensors = 3;
inline constexpr int kSourceTotalTensors =
    kSourceActiveTensors + kSpeculativeTensors;
inline constexpr int kPerLayerTensors = 32;
inline constexpr int kGlobalTensors = 4;

static_assert(kHeads % kKvHeads == 0, "GQA groups must be integral");
static_assert(kQSize == 1024 && kKvSize == 256, "projection widths");
static_assert(kConvChannels == kQSize + kKvSize && kConvChannels == 1280,
              "CCA convolution channels");
static_assert(kRotaryDim * 2 == kHeadDim, "partial rotary is half a head");
static_assert(kTopK == 1, "ZAYA currently supports top-1 routing only");
static_assert(kRouterClasses == kExperts + 1, "16 compute experts + skip");
static_assert(kIntermediate == kHidden, "the expert MLP is square");
static_assert(kSourceTotalTensors == 1286, "checkpoint index key count");
static_assert(kLayers * kPerLayerTensors - 1 + kGlobalTensors ==
                  kSourceActiveTensors,
              "per-layer inventory must reproduce the active count");

constexpr bool IsEos(int32_t id)
{
    return id == kEosPrimary || id == kEosSecondary;
}

} // namespace frozen
} // namespace zaya
} // namespace lsxcommon

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::zaya::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::zaya::frozen

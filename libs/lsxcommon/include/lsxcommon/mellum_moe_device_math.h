#pragma once

// Mellum2 device math: the sliding window predicate and the TWO rotary tables
// this checkpoint needs.
//
// Why this header exists at all: `config.rope_parameters` is a MAP keyed by
// layer type, not a scalar theta. The 21 sliding layers rotate with plain RoPE
// (theta 500000, all 128 dims), while the 7 full-attention layers rotate with
// YaRN (factor 16, original_max_position_embeddings 8192, beta_fast 32,
// beta_slow 1) and — the part a hand ported YaRN drops — multiply cos AND sin by
// `attention_factor` 1.2772588722239782. Both tables are precomputed once per
// session because neither depends on the layer index, only on the layer TYPE.
//
// Host-only in this TU set: the tables are built on the host and uploaded as
// FP16 [positions, 128] buffers, so the kernels take a pointer and never do
// float math per token. The header is `__host__ __device__`-friendly (window is
// a predicate, the frequency math is host) and includes no absl, so it stays
// includable from .cu TUs.
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "lsxcommon/mellum_moe_constants.h"

namespace lsxcommon {
namespace mellum {

// The rotary parameters of ONE layer type.
struct MellumRopeParams {
    float theta = 500000.0f;      // base
    bool yarn = false;            // YaRN blend + attention scaling
    float factor = 1.0f;
    int original_max_position_embeddings = 0;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    // Multiplies BOTH cos and sin (transformers: cos = emb.cos()*attention_scaling).
    float attention_factor = 1.0f;
    int rotary_dim = frozen::kRotaryDim;
};

inline MellumRopeParams SlidingRopeParams()
{
    MellumRopeParams p;
    p.theta = frozen::kRopeThetaSliding;
    p.yarn = false;
    p.factor = 1.0f;
    p.attention_factor = 1.0f;
    return p;
}

inline MellumRopeParams FullRopeParams()
{
    MellumRopeParams p;
    p.theta = frozen::kRopeThetaFull;
    p.yarn = true;
    p.factor = frozen::kYarnFactor;
    p.original_max_position_embeddings = frozen::kYarnOriginalMaxPos;
    p.beta_fast = frozen::kYarnBetaFast;
    p.beta_slow = frozen::kYarnBetaSlow;
    p.attention_factor = frozen::kYarnAttentionFactor;
    return p;
}

// First cached position a query at `pos` may attend to. window <= 0 means full
// attention. The window INCLUDES the current token, so a window of 1024 at
// pos 1023 starts at 0 and at pos 1024 starts at 1 (HF's
// create_sliding_window_causal_mask, which this mirrors exactly).
inline int WindowStart(int pos, int window)
{
    return window > 0 ? std::max(0, pos + 1 - window) : 0;
}

// transformers.modeling_rope_utils.find_correction_dim — inverse dimension
// formula for the number of rotations.
inline double MellumCorrectionDim(double num_rotations, int dim, double base,
                                  int max_position_embeddings)
{
    return (dim * std::log(max_position_embeddings /
                           (num_rotations * 2.0 * 3.14159265358979323846))) /
           (2.0 * std::log(base));
}

// The YaRN ramp bounds in HALF-dimension indices: floor/ceil applied, then
// clamped to [0, dim-1] (truncate defaults to true in transformers).
inline void MellumYarnBounds(const MellumRopeParams &p, int *low, int *high)
{
    const int dim = p.rotary_dim;
    double lo = MellumCorrectionDim(p.beta_fast, dim, p.theta,
                                    p.original_max_position_embeddings);
    double hi = MellumCorrectionDim(p.beta_slow, dim, p.theta,
                                    p.original_max_position_embeddings);
    lo = std::floor(lo);
    hi = std::ceil(hi);
    const int l = static_cast<int>(std::max(lo, 0.0));
    const int h = static_cast<int>(std::min(hi, static_cast<double>(dim - 1)));
    if (low) *low = l;
    if (high) *high = h;
}

// Inverse frequency for half-dimension index i in [0, dim/2).
//   plain: 1 / theta^(2i/dim)
//   yarn : interpolate(plain/factor, plain, 1 - ramp), ramp = clamp((i-low)/(high-low))
inline double MellumInvFreq(int i, const MellumRopeParams &p)
{
    const int half = p.rotary_dim / 2;
    const double theta = static_cast<double>(p.theta);
    const double pos_freq = std::pow(theta, (2.0 * i) / p.rotary_dim);
    const double extrapolation = 1.0 / pos_freq;
    if (!p.yarn) return extrapolation;

    int low = 0, high = 0;
    MellumYarnBounds(p, &low, &high);
    const double factor = static_cast<double>(p.factor);
    const double interpolation = 1.0 / (factor * pos_freq);
    double ramp = 0.0;
    if (high == low) {
        ramp = (i <= low) ? 0.0 : 1.0;
    } else {
        ramp = (static_cast<double>(i) - low) / static_cast<double>(high - low);
        ramp = std::min(1.0, std::max(0.0, ramp));
    }
    // inv = interpolation*(1-ef) + extrapolation*ef, with ef = 1 - ramp.
    const double ef = 1.0 - ramp;
    (void)half;
    return interpolation * (1.0 - ef) + extrapolation * ef;
}

// ── FFN intermediate prescale ──────────────────────────────────────────────
//
// The checkpoint's `silu(gate) * up` reaches ~1.4e4 on its own, and the down
// projection sums 896 of those terms, so the FP16 intermediate overflows:
// measured on the real tree (2026-11-29) the expert output held 1211 NaN and
// 1096 inf of 18432 elements at layer 26 with max finite 45184 — right at the
// 65504 ceiling. Once the body planes are accurate this is reachable, so the
// intermediate is stored PRE-SCALED by the smallest power of two that keeps it
// inside a 1/4-of-FP16 headroom, and the down output is multiplied back by
// that power of two (exact: it is a power of two, so no bits are lost).
//
// The device-side twins live in lsx_kernels_act.cuh (SwigluF32/AbsMax/Alpha/
// StoreScaled); this is the same formula, host-testable.
inline constexpr float kFfnFp16Headroom = 16384.0f;

// The `1/alpha` factor the swiglu product is multiplied by before the FP16
// store (1.0 when it already fits).
inline float MellumFfnInvPrescale(float absmax)
{
    if (!(absmax > kFfnFp16Headroom)) return 1.0f;   // also catches NaN
    int k = 0;
    for (float t = kFfnFp16Headroom; t < absmax && k < 60; t *= 2.0f) ++k;
    return std::ldexp(1.0f, -k);
}

// The factor the down projection's output is multiplied by to restore the true
// scale (the exact reciprocal of MellumFfnInvPrescale).
inline float MellumFfnPrescale(float absmax)
{
    return 1.0f / MellumFfnInvPrescale(absmax);
}

// Builds one rope table: cos/sin as [positions][rotary_dim] FP16-shaped floats,
// rotate-half pairing (dim i and dim i + rotary_dim/2 share a frequency), and
// `attention_factor` folded into BOTH (that is what the checkpoint's full
// layers do; dropping it on sin alone is a silent degradation).
inline bool BuildMellumRopeTable(const MellumRopeParams &p, int positions,
                                 float *cos_out, float *sin_out)
{
    if (positions <= 0 || cos_out == nullptr || sin_out == nullptr) return false;
    const int dim = p.rotary_dim;
    const int half = dim / 2;
    for (int pos = 0; pos < positions; ++pos) {
        for (int i = 0; i < half; ++i) {
            const double w = MellumInvFreq(i, p) * static_cast<double>(pos);
            const double c =
                std::cos(w) * static_cast<double>(p.attention_factor);
            const double s =
                std::sin(w) * static_cast<double>(p.attention_factor);
            const size_t base = static_cast<size_t>(pos) * dim;
            cos_out[base + i] = static_cast<float>(c);
            cos_out[base + i + half] = static_cast<float>(c);
            sin_out[base + i] = static_cast<float>(s);
            sin_out[base + i + half] = static_cast<float>(s);
        }
    }
    return true;
}

} // namespace mellum
} // namespace lsxcommon

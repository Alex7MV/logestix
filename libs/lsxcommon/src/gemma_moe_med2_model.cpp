#include "gemma_moe_med2_model.h"

#include <algorithm>
#include <cmath>

#include <absl/strings/str_cat.h>

#include "lsxcommon/log.h"
#include "lsxcommon/synthetic_geometry.h"

namespace lsxcommon {

const std::string Gemma4_Med2_26BA4BModel::kType =
    gemma_med2::frozen::kModelType;

namespace {

// One `"<field>: expected <a>, got <b>"` fragment per mismatch; empty when the
// topology is this checkpoint's. Integers and floats are formatted separately so
// the float rows print the values the checkpoint declares instead of a rounded
// integer (rope theta 1e6 vs 500000 must read as a difference).
void Check(std::string &out, const char *name, long long expected,
           long long actual)
{
    if (expected == actual) return;
    if (!out.empty()) out += "; ";
    absl::StrAppend(&out, name, ": expected ", expected, ", got ", actual);
}

void CheckF(std::string &out, const char *name, double expected, double actual)
{
    // The topology stores these as float, so a double constant that fits float
    // exactly (0.25, 30, 1e4, 1e6) compares equal, while 1e-6 does not: compare
    // at float precision with a relative floor instead of bit-equality.
    const double scale = std::max(1.0, std::max(std::abs(expected),
                                                std::abs(actual)));
    if (std::abs(expected - actual) <= 1e-6 * scale) return;
    if (!out.empty()) out += "; ";
    absl::StrAppend(&out, name, ": expected ", expected, ", got ", actual);
}

} // namespace

std::string Gemma4_Med2_26BA4BModel::GeometryMismatch(
    const gemma::GemmaTopology &top)
{
    namespace f = gemma_med2::frozen;
    std::string out;
    if (!top.error_msg.empty()) return "topology: " + top.error_msg;

    Check(out, "hidden_size", f::kHiddenSize, top.hidden_size);
    Check(out, "num_layers", f::kNumLayers, top.num_layers);
    Check(out, "num_attention_heads", f::kNumHeads, top.num_attention_heads);
    Check(out, "num_key_value_heads", f::kNumKVHeads, top.num_key_value_heads);
    Check(out, "num_global_key_value_heads", f::kNumGlobalKVHeads,
          top.num_global_key_value_heads);
    Check(out, "head_dim", f::kHeadDim, top.head_dim);
    Check(out, "global_head_dim", f::kGlobalHeadDim, top.global_head_dim);
    Check(out, "intermediate_size", f::kIntermediateSize, top.intermediate_size);
    Check(out, "moe_intermediate_size", f::kMoeIntermediateSize,
          top.moe_intermediate_size);
    Check(out, "num_experts", f::kNumExperts, top.num_experts);
    Check(out, "top_k_experts", f::kTopK, top.top_k_experts);
    Check(out, "vocab_size", f::kVocabSize, top.vocab_size);
    Check(out, "sliding_window", f::kSlidingWindow, top.sliding_window);
    Check(out, "bos_id", f::kBosId, top.bos_id);
    Check(out, "pad_id", f::kPadId, top.pad_id);
    CheckF(out, "rms_norm_eps", f::kRmsNormEps,
           static_cast<double>(top.rms_norm_eps));
    CheckF(out, "rope_theta_sliding", f::kRopeThetaSliding,
           static_cast<double>(top.rope_theta_sliding));
    CheckF(out, "rope_theta_full", f::kRopeThetaFull,
           static_cast<double>(top.rope_theta_full));
    CheckF(out, "partial_rotary_factor", f::kPartialRotaryFactor,
           static_cast<double>(top.partial_rotary_factor));
    CheckF(out, "final_logit_softcapping", f::kFinalLogitSoftcap,
           static_cast<double>(top.final_logit_softcapping));

    // The attention pattern is as load-bearing as a width: a demoted full layer
    // decodes at the sliding geometry and reads the wrong RoPE. A tree with no
    // recorded pattern is refused rather than assumed.
    if (static_cast<int>(top.layer_types.size()) != f::kNumLayers) {
        if (!out.empty()) out += "; ";
        absl::StrAppend(&out, "layer_types: expected ", f::kNumLayers,
                        " entries, got ", top.layer_types.size());
    } else {
        for (int l = 0; l < f::kNumLayers; ++l) {
            const bool want_full = (l + 1) % f::kFullLayerPeriod == 0;
            const bool is_full = top.layer_types[static_cast<size_t>(l)] ==
                                 "full_attention";
            if (want_full == is_full) continue;
            if (!out.empty()) out += "; ";
            absl::StrAppend(&out, "layer_types[", l, "]: expected ",
                            want_full ? "full_attention" : "sliding_attention",
                            ", got ",
                            top.layer_types[static_cast<size_t>(l)]);
            break;
        }
    }
    return out;
}

bool Gemma4_Med2_26BA4BModel::ValidateGeometry(
    const gemma::GemmaTopology &top) const
{
    if (!top.error_msg.empty()) return false;
    // Synthetic fixtures use tiny geometry by construction; production runs
    // never set this (lsxcommon/synthetic_geometry.h).
    if (SyntheticGeometryAllowed()) return true;
    const std::string mismatch = GeometryMismatch(top);
    if (mismatch.empty()) return true;
    lsxcommon::log::error("[gemma4-med2-26b-a4b] geometry mismatch: " +
                          mismatch);
    return false;
}

} // namespace lsxcommon

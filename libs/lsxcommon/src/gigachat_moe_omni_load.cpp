// GigaChat3.5-Omni-432B-A28B loader-stage passport (Model Ingestion Protocol
// stage 3/6). Host-only: it reads a parsed index, never a weight.
#include "lsxcommon/gigachat_moe_omni_load.h"

#include "gigachat_moe_omni_constants.h"
#include "lsxcommon/synthetic_geometry.h"

#include <absl/strings/str_format.h>

namespace lsxcommon::gigachat_omni {

namespace {

bool Fail(std::string &error, const char *what, auto got, auto want)
{
    error = absl::StrFormat("omni frozen geometry mismatch: %s is %d, "
                            "passport requires %d",
                            what, static_cast<int>(got),
                            static_cast<int>(want));
    return false;
}

} // namespace

bool ValidateOmniGeometryAgainst(const gigachat::GigaChatIndex &idx,
                                 std::string &error)
{
    // The member-specific value FIRST, and before the synthetic escape hatch:
    // a fixture relaxes the geometry it cannot build at full size, never the rope
    // schedule the checkpoint was trained with. 0.0 means the index carries no
    // `yarn_factor` at all — that is the Reasoning pipeline's tree, whose tables
    // this model must not use.
    if (idx.yarn_factor != frozen::kYarnFactor)
    {
        error = absl::StrFormat(
            "omni yarn factor mismatch: model.index.json reports %.1f, the Omni "
            "text tower was trained at %.1f (the Reasoning sibling is 8.0); "
            "re-convert with --gigachat_omni",
            idx.yarn_factor, frozen::kYarnFactor);
        return false;
    }

    // A synthetic fixture relaxes the geometry gates exactly like the family
    // converter does — one gate, one env var (synthetic_geometry.h).
    if (SyntheticGeometryAllowed()) return true;

    using namespace frozen;
    if (idx.hidden_size != kHidden)
        return Fail(error, "hidden_size", idx.hidden_size, kHidden);
    if (idx.num_layers != kLayers)
        return Fail(error, "num_layers", idx.num_layers, kLayers);
    if (idx.vocab_size != kVocab)
        return Fail(error, "vocab_size", idx.vocab_size, kVocab);
    if (idx.num_attention_heads != kHeads)
        return Fail(error, "num_attention_heads", idx.num_attention_heads, kHeads);
    if (idx.num_key_value_heads != kKVHeads)
        return Fail(error, "num_key_value_heads", idx.num_key_value_heads, kKVHeads);
    if (idx.num_experts != kNumRouted)
        return Fail(error, "num_experts", idx.num_experts, kNumRouted);
    if (idx.num_experts_per_tok != kTopK)
        return Fail(error, "num_experts_per_tok", idx.num_experts_per_tok, kTopK);
    if (idx.moe_intermediate_size != kMoeIntermediate)
        return Fail(error, "moe_intermediate_size", idx.moe_intermediate_size,
                    kMoeIntermediate);
    if (idx.first_k_dense_replace != kFirstKDense)
        return Fail(error, "first_k_dense_replace", idx.first_k_dense_replace,
                    kFirstKDense);
    if (idx.full_attention_layers.size() != static_cast<std::size_t>(kNumFullAttn))
    {
        error = absl::StrFormat("omni frozen geometry mismatch: %u full-attention "
                                "layers, passport requires %d",
                                static_cast<unsigned>(
                                    idx.full_attention_layers.size()),
                                kNumFullAttn);
        return false;
    }
    for (int i = 0; i < kNumFullAttn; ++i)
        if (idx.full_attention_layers[static_cast<std::size_t>(i)] !=
            kFullAttnLayers[i])
        {
            error = absl::StrFormat(
                "omni frozen geometry mismatch: full-attention layer %d is %d, "
                "passport requires %d",
                i, idx.full_attention_layers[static_cast<std::size_t>(i)],
                kFullAttnLayers[i]);
            return false;
        }

    return true;
}

} // namespace lsxcommon::gigachat_omni

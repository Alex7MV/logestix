#include "lsxcommon/nemotron_moe_cascade_load.h"

#include "nemotron_moe_cascade_constants.h"

#include <absl/strings/str_cat.h>

namespace lsxcommon::nemotron_cascade {
namespace {

nemotron_moe::NemotronGeometryExpectation CascadeExpectation()
{
    using namespace frozen;
    nemotron_moe::NemotronGeometryExpectation e;
    e.num_layers = kLayers;
    e.hidden_size = kHidden;
    e.vocab_size = kVocab;
    e.mamba_num_heads = kMambaHeads;
    e.mamba_head_dim = kMambaHeadDim;
    e.ssm_state_size = kSsmStateSize;
    e.n_groups = kSsmGroups;
    e.conv_kernel = kMambaConvKernel;
    e.num_attention_heads = kHeads;
    e.num_key_value_heads = kKVHeads;
    e.head_dim = kHeadDim;
    e.num_experts = kNumRouted;
    e.num_experts_per_tok = kTopK;
    e.moe_intermediate_size = kMoeIntermediate;
    e.shared_expert_intermediate_size = kSharedIntermediate;
    e.mamba_layers = kMambaLayers;
    e.moe_layers = kMoeLayers;
    e.attn_layers = kAttnLayers;
    e.attn_layer_idx = kAttnLayerIdx;
    return e;
}

}  // namespace

bool ValidateNemotronCascadeGeometry(
    const nemotron_moe::NemotronIndex &idx, std::string &error)
{
    return nemotron_moe::ValidateNemotronGeometry(idx, CascadeExpectation(),
                                                 error);
}

bool LoadNemotronCascadeIndex(const std::string &model_path,
                             nemotron_moe::NemotronIndex &out,
                             std::string &error)
{
    if (!nemotron_moe::LoadNemotronIndex(model_path, out, error))
        return false;
    if (out.model != frozen::kModelName) {
        error = absl::StrCat(
            "model.index.json declares model '", out.model,
            "' but this loader serves '", frozen::kModelName,
            "' - the sibling tree is a different model");
        return false;
    }
    return ValidateNemotronCascadeGeometry(out, error);
}

}  // namespace lsxcommon::nemotron_cascade
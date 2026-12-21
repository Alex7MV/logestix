#include "lsxcommon/nemotron_moe_cascade_convert.h"

#include "nemotron_moe_cascade_constants.h"

#include "lsxcommon/nemotron_moe_convert.h"
#include "lsxcommon/nemotron_moe_load.h"

namespace lsxcommon::nemotron_cascade {

arrow::Status ConvertNemotronCascadeModel(const std::string &input_dir,
                                         const std::string &output_root)
{
    using namespace frozen;
    nemotron_moe::NemotronGeometryExpectation geometry;
    geometry.num_layers = kLayers;
    geometry.hidden_size = kHidden;
    geometry.vocab_size = kVocab;
    geometry.mamba_num_heads = kMambaHeads;
    geometry.mamba_head_dim = kMambaHeadDim;
    geometry.ssm_state_size = kSsmStateSize;
    geometry.n_groups = kSsmGroups;
    geometry.conv_kernel = kMambaConvKernel;
    geometry.num_attention_heads = kHeads;
    geometry.num_key_value_heads = kKVHeads;
    geometry.head_dim = kHeadDim;
    geometry.num_experts = kNumRouted;
    geometry.num_experts_per_tok = kTopK;
    geometry.moe_intermediate_size = kMoeIntermediate;
    geometry.shared_expert_intermediate_size = kSharedIntermediate;
    geometry.mamba_layers = kMambaLayers;
    geometry.moe_layers = kMoeLayers;
    geometry.attn_layers = kAttnLayers;
    geometry.attn_layer_idx = kAttnLayerIdx;

    nemotron_moe::NemotronConvertOptions options;
    options.model_name = kModelName;
    options.tokenizer_pretokenizer = 7;       // MistralWordStream, kind 9
    options.tokenizer_prepend_bos = true;    // TemplateProcessing `<s>` prefix
    options.eos_from_generation_config = true;
    options.geometry = &geometry;
    return nemotron_moe::ConvertNemotronModel(input_dir, output_root, options);
}

}  // namespace lsxcommon::nemotron_cascade
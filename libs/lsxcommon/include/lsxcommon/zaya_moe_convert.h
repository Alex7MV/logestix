#pragma once

// ZAYA1.5-8B-Diffusion converter and structural classifier.
//
// The source checkpoint is a NEW architecture for logestix: compressed
// convolutional attention + top-1 MoE with a 17th (skip) routing class and
// cross-layer router state. This header is host-only.

#include <arrow/api.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "lsxcommon/codec_profile.h"
#include "lsxcommon/vram_estimate.h"
#include "lsxcommon/zaya_moe_constants.h"

namespace lsxcommon {
namespace zaya {

// .../experts/layer_<L>/exp_<E>_res.arrow — the second NVFP4 plane (the
// residual). Kept beside the base expert file; the verifier's `experts/`
// reachability rule and layer-from-parent-directory rule both apply.
std::filesystem::path ZayaExpertResidualArrowPath(
    const std::filesystem::path &root, int layer, int expert);

struct ZayaTopology {
    int num_layers = 0;
    int hidden_size = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int q_size = 0;
    int kv_size = 0;
    int intermediate_size = 0;
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int router_classes = 0;
    int router_hidden_size = 0;
    int cca_time0 = 0;
    int cca_time1 = 0;
    int conv_kernel_size = 0;
    int conv_channels = 0;
    int vocab_size = 0;
    double rms_norm_eps = 0.0;
    double rope_theta = 0.0;
    double partial_rotary_factor = 0.0;
    int rotary_dim = 0;
    int bos_id = -1;
    int eos_primary = -1;
    int eos_secondary = -1;
    int pad_id = -1;
    int max_position_embeddings = 0;
    std::vector<std::string> layer_types;

    int total_source_tensors = 0;
    int active_tensors = 0;
    int speculative_tensors = 0;
    // The draft heads' tensor names, recorded in model.index.json. v1 ships no
    // ballast (an artifact plane the load path cannot reach is not written), so
    // the boundary is stated as metadata: what exists in the checkpoint, what
    // this artifact does NOT contain, and therefore what never runs.
    std::vector<std::string> speculative_names;
    int expert_tensor_count = 0;   // source fused expert tensors
    int nvfp4_tensor_count = 0;    // NVFP4 profile: output matrices incl. residual
    int int8_tensor_count = 0;     // int8-w8a16 profile: output matrices
    int total_pinned_tensors = 0;

    VramProfile vram;
    std::string error_msg;
};

enum class ZayaTensorKind {
    Unknown,
    Embed,
    FinalNorm,
    InputScale,
    InputBias,
    InputNorm,
    PostAttentionNorm,
    AttnQ,
    AttnK,
    AttnVCurrent,
    AttnVDelayed,
    AttnO,
    AttnCcaDepthwise,
    AttnCcaDepthwiseBias,
    AttnCcaGrouped,
    AttnCcaGroupedBias,
    AttnQkTemp,
    RouterDown,
    RouterDownBias,
    RouterStateScale,
    RouterNorm,
    RouterFc1,
    RouterFc1Bias,
    RouterFc2,
    RouterFc2Bias,
    RouterOut,
    RouterBalancing,
    ExpertsGateUp,
    ExpertsDown,
    PostAttnResidualScale,
    PostAttnResidualBias,
    PostAttnHiddenScale,
    PostAttnHiddenBias,
    PostMlpResidualScale,
    PostMlpResidualBias,
    PostMlpHiddenScale,
    PostMlpHiddenBias,
    Speculative,
};

struct ParsedZayaTensor {
    ZayaTensorKind kind = ZayaTensorKind::Unknown;
    int layer = -1;
};

ParsedZayaTensor classify_zaya_tensor(const std::string &name);
bool zaya_tensor_is_nvfp4(ZayaTensorKind kind);
bool zaya_tensor_is_int8(ZayaTensorKind kind);
bool zaya_tensor_is_routed_expert(ZayaTensorKind kind);

ZayaTopology ParseZayaConfig(const std::string &input_dir);
ZayaTopology LoadZayaTopology(const std::string &model_path);
arrow::Status WriteZayaModelIndex(const std::string &output_root,
                                  const ZayaTopology &top);

// Converts one source checkpoint into the selected codec profile layout:
// nvfp4 = BF16/F32 dense + NVFP4 routed experts (optionally residual);
// int8-w8a16 = BF16/F32 sensitive params + INT8 expert/attention/embed.
arrow::Status ConvertZayaModel(const std::string &input_dir,
                              const std::string &output_root,
                              CodecProfile profile);
arrow::Status ConvertZayaModel(const std::string &input_dir,
                              const std::string &output_root);

} // namespace zaya
} // namespace lsxcommon

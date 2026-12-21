#pragma once

// NVIDIA-Nemotron-3.5-Decision-8B converter (Model Ingestion Protocol stage 1).
//
// Dense Ministral-3 decoder used as a one-pass decision scorer. Tensor classes:
//   * globals: model.embed_tokens.weight, lm_head.weight, model.norm.weight
//   * per layer: input_layernorm, post_attention_layernorm (norms, never
//     quantized), self_attn.{q,k,v,o}_proj and mlp.{gate,up,down}_proj
//     (NVFP4 in the nvfp4 profile; edges stay FP16).
// Every tensor is classified; an unclassified name is a converter error
// (the checkpoint carries no ballast).

#include <arrow/api.h>

#include <string>
#include <vector>

#include "lsxcommon/codec_profile.h"
#include "lsxcommon/nemotron_dense_constants.h"
#include "lsxcommon/vram_estimate.h"

namespace lsxcommon {
namespace nemotron_decision {

enum class TensorKind {
    Unknown,
    Embed,        // model.embed_tokens.weight
    LmHead,       // lm_head.weight
    FinalNorm,    // model.norm.weight
    InputNorm,    // model.layers.N.input_layernorm.weight
    PostNorm,     // model.layers.N.post_attention_layernorm.weight
    AttnQ,        // model.layers.N.self_attn.q_proj.weight
    AttnK,        // model.layers.N.self_attn.k_proj.weight
    AttnV,        // model.layers.N.self_attn.v_proj.weight
    AttnO,        // model.layers.N.self_attn.o_proj.weight
    MlpGate,      // model.layers.N.mlp.gate_proj.weight
    MlpUp,        // model.layers.N.mlp.up_proj.weight
    MlpDown,      // model.layers.N.mlp.down_proj.weight
};

struct ParsedTensor {
    TensorKind kind = TensorKind::Unknown;
    int layer = -1;
};

// Classifies a checkpoint tensor name. Unknown kinds are reported and never
// skipped: ConvertNemotronDecisionModel fails on one.
ParsedTensor classify_nemotron_dense_tensor(const std::string &name);

// True when `kind` is quantized to NVFP4. Edges (embed/lm_head) stay FP16 and
// norms are never quantized.
bool nemotron_dense_tensor_is_nvfp4(TensorKind kind);

// Reads the converted model.index.json. Fills error_msg on failure.
NemotronDecisionTopology load_nemotron_decision_topology(
    const std::string &index_path);

// Writes model.index.json. `decision_json` is the checkpoint's decision.json
// object text (embedded verbatim under "decision"); `decision_template` is the
// decision_template.jinja text (JSON-escaped under "decision_template").
arrow::Status WriteNemotronDecisionModelIndex(
    const std::string &output_root, const NemotronDecisionTopology &top,
    const std::string &decision_json, const std::string &decision_template);

// Converts a Nemotron Decision checkpoint into the logestix arrow layout under
// <output_root>:
//   * nvfp4 profile: pinned/global.arrow (FP16 edges + final norm),
//     pinned/layer_N.arrow (norms), pinned/layer_N_nvfp4.arrow (7 projections,
//     plus a `<name>.res` plane for each when `residual_plane` is true);
//   * int8-w8a16 profile: pinned/global.arrow (FP16 edges + final norm),
//     pinned/layer_N.arrow (norms + 7 I8 projection planes each with its F32
//     `<name>.scale` row-scale companion), no `*_nvfp4.arrow` files.
// Both write tokenizer arrows + model.index.json. bf16 is not implemented.
arrow::Status ConvertNemotronDecisionModel(
    const std::string &input_path, const std::string &output_root,
    lsxcommon::CodecProfile profile = lsxcommon::CodecProfile::kNvFp4,
    bool residual_plane = false);

// Recomputes the "vram" block of model.index.json from the source inventory.
arrow::Status RecomputeNemotronDecisionVram(const std::string &input_path,
                                            const std::string &output_root);

} // namespace nemotron_decision
} // namespace lsxcommon

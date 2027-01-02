#pragma once

#include <arrow/api.h>

#include <filesystem>
#include <string>
#include <vector>

#include "lsxcommon/codec_profile.h"
#include "lsxcommon/nanbeige_dense_constants.h"

namespace lsxcommon {
namespace nanbeige {

enum class TensorKind {
    Unknown,
    Embed,       // model.embed_tokens.weight
    LmHead,      // lm_head.weight
    FinalNorm,   // model.norm.weight
    InputNorm,   // model.layers.N.input_layernorm.weight
    PostNorm,    // model.layers.N.post_attention_layernorm.weight
    AttnQ,       // model.layers.N.self_attn.q_proj.weight
    AttnK,       // model.layers.N.self_attn.k_proj.weight
    AttnV,       // model.layers.N.self_attn.v_proj.weight
    AttnO,       // model.layers.N.self_attn.o_proj.weight
    MlpGate,     // model.layers.N.mlp.gate_proj.weight
    MlpUp,       // model.layers.N.mlp.up_proj.weight
    MlpDown,     // model.layers.N.mlp.down_proj.weight
};

struct ParsedTensor {
    TensorKind kind = TensorKind::Unknown;
    int layer = -1;
};

ParsedTensor classify_nanbeige_tensor(const std::string &name);

// True for the seven dense projections stored as I8 codes + F32 row scales.
// Norms and the untied embed/lm_head stay in source precision.
bool nanbeige_tensor_is_quantized(TensorKind kind);

NanbeigeTopology load_nanbeige_topology(const std::string &index_path);

arrow::Status WriteNanbeigeModelIndex(const std::string &output_root,
                                      const NanbeigeTopology &top);

// Builds the SentencePiece-BPE tokenizer Arrow files for this family:
// tokenizer.model plus the checkpoint's added_tokens_decoder extras (ids above
// the piece table). Host-only; called BEFORE the converter's first weight write.
arrow::Status BuildNanbeigeTokenizer(const std::string &input_dir,
                                     const std::filesystem::path &pinned_dir);

// Converts a Nanbeige4.3-3B source directory into the int8-w8a16 artifact.
// Only kInt8W8A16 is implemented; bf16 / nvfp4 are refused.
arrow::Status ConvertNanbeigeModel(
    const std::string &input_path, const std::string &output_root,
    CodecProfile profile = CodecProfile::kInt8W8A16);

arrow::Status RecomputeNanbeigeVram(const std::string &input_path,
                                    const std::string &output_root);

} // namespace nanbeige
} // namespace lsxcommon

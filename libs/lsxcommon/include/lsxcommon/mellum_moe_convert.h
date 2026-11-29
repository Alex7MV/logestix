#pragma once

// JetBrains/Mellum2-12B-A2.5B-Thinking converter surface (Model Ingestion
// Protocol stages 1/2): config parsing, tensor classification and the NVFP4
// conversion policy.
//
// Storage policy (the same one flint uses, for the same reasons):
//   NVFP4  — every attention projection and every routed-expert projection.
//   BF16   — the router gate (`mlp.gate.weight`): it decides the top-k
//            SELECTION, so a 4-bit rounding of it can change which experts run.
//   FP16   — every norm, and embed_tokens / lm_head: the head's per-row error
//            multiplies every logit.
#include <arrow/api.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/mellum_moe_device_math.h"
#include "lsxcommon/vram_estimate.h"

namespace lsxcommon {
namespace mellum {

// Every tensor name the Mellum2 checkpoint carries. Unknown is an ERROR in the
// converter, never a silent skip: this checkpoint has no ballast at all, so an
// unrecognised name means the source tree is not the one this passport
// describes.
enum class MellumTensorKind {
    Unknown,
    Embed,        // model.embed_tokens.weight           [V, H]
    LmHead,       // lm_head.weight                      [V, H]
    FinalNorm,    // model.norm.weight                   [H]
    InputNorm,    // layers.N.input_layernorm.weight      [H]
    PostNorm,     // layers.N.post_attention_layernorm.weight [H]
    AttnQ,        // layers.N.self_attn.q_proj.weight    [NH*HD, H]
    AttnK,        // layers.N.self_attn.k_proj.weight    [NKV*HD, H]
    AttnV,        // layers.N.self_attn.v_proj.weight    [NKV*HD, H]
    AttnO,        // layers.N.self_attn.o_proj.weight    [H, NH*HD]
    AttnQNorm,    // layers.N.self_attn.q_norm.weight    [HD]
    AttnKNorm,    // layers.N.self_attn.k_norm.weight    [HD]
    RouterGate,   // layers.N.mlp.gate.weight            [E, H]
    ExpertGate,   // layers.N.mlp.experts.E.gate_proj.weight [I, H]
    ExpertDown,   // layers.N.mlp.experts.E.down_proj.weight [H, I]
    ExpertUp,     // layers.N.mlp.experts.E.up_proj.weight   [I, H]
};

struct ParsedMellumTensor {
    MellumTensorKind kind = MellumTensorKind::Unknown;
    int layer = -1;
    int expert = -1;   // >= 0 for ExpertGate/Down/Up
};

// Classifies an HF tensor name. Unrecognised names (a shared expert, a dense
// MLP, a bias, a ballast tower, an out-of-range layer) return Unknown.
ParsedMellumTensor classify_mellum_tensor(const std::string &name);

// True when `kind` is NVFP4-quantized by the converter.
bool mellum_tensor_is_nvfp4(MellumTensorKind kind);

// True when `kind` is a routed-expert payload.
bool mellum_tensor_is_routed_expert(MellumTensorKind kind);

// True when the converter writes a SECOND NVFP4 plane carrying the residual
// (w - dequant(base), decoded with acc=true). Placement is measured, not
// assumed: the attention projections only. They are 0.33 GiB at NVFP4, so the
// plane costs ~0.33 GiB — while a plane on the routed experts would double the
// 6.24 GiB the decode streams for every token and buy the same gate.
bool mellum_tensor_has_residual(MellumTensorKind kind);

// True when the converter also writes a residual plane for the ROUTED EXPERTS
// (`experts/layer_NNN/residual.arrow`, same DenseNvfp4 schema, `.res` names).
// Measured need, not symmetry: the attention plane alone left the FSI-01 fork
// untouched, and the experts are where 11.09 B of the 12.1 B parameters live.
// Stored family-locally so the shared ExpertSchema keeps its shape for every
// other family.
bool mellum_experts_have_residual();

// This checkpoint has no shared expert on any layer (`mlp_layer_types` is
// "sparse" throughout). Exposed so the loader/model can assert the absence
// instead of carrying dead code for a tensor that does not exist.
bool mellum_tensor_has_shared_expert();

// Geometry + semantics read out of config.json and model.index.json.
struct MellumTopology {
    int num_layers = 0;
    int hidden_size = 0;
    int vocab_size = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int moe_intermediate_size = 0;
    int dense_intermediate_size = 0;   // config carries it; unused by the tree
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int sliding_window = 0;
    int num_full_attn_layers = 0;
    double rms_norm_eps = 0.0;
    // Two rope blocks, never one scalar theta. The converter fills both from
    // config.rope_parameters and the kernels select by layer type.
    double rope_theta_sliding = 0.0;
    double rope_theta_full = 0.0;
    MellumRopeParams sliding_rope;
    MellumRopeParams full_rope;
    std::vector<std::string> layer_types;  // "full_attention"|"sliding_attention"
    int eos_token_id = -1;
    int bos_token_id = -1;
    int pad_token_id = -1;

    int total_pinned_tensors = 0;
    // This checkpoint has no ballast (no vision tower, no MTP head). Recorded
    // rather than assumed, so a future upload with a tower is visible.
    int skipped_ballast_tensors = 0;
    VramProfile vram;        // conversion-time VRAM requirements
    std::string error_msg;   // non-empty when config/index is invalid
};

// Parses <input_dir>/config.json via simdjson.
MellumTopology ParseMellumConfig(const std::string &input_dir);

// Converts a Mellum2 checkpoint directory into the unified artifact layout
// (<output_root>/pinned, <output_root>/experts, model.index.json, artifact.fb).
arrow::Status ConvertMellumModel(const std::string &input_dir,
                                 const std::string &output_root);

} // namespace mellum
} // namespace lsxcommon

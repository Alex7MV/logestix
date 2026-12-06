#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "arrow/api.h"
#include "lsxcommon/vram_estimate.h"

namespace lsxcommon {
namespace gemma {

enum class TensorKind {
    Unknown,
    Visual,
    Embed,
    FinalNorm,
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    AttnQNorm,
    AttnKNorm,
    MlpGate,
    MlpUp,
    MlpDown,
    ExpertsGateUp,
    ExpertsDown,
    RouterProj,
    RouterScale,
    RouterPerExpertScale,
    InputNorm,
    PostNorm,
    PreFFN,
    PostFFN,
    PreFFN2,
    PostFFN2,
    PostFFN1,
    LayerScalar,
};

struct ParsedTensor {
    TensorKind kind = TensorKind::Unknown;
    int layer = -1;
};

ParsedTensor classify_gemma_tensor(const std::string &name);
bool gemma_tensor_is_nvfp4(TensorKind kind);

struct GemmaTopology {
    int num_layers = 30;
    std::vector<std::string> layer_types; // "sliding_attention" | "full_attention"
    int hidden_size = 2816;
    int num_attention_heads = 16;
    int num_key_value_heads = 8;
    int num_global_key_value_heads = 2;
    int head_dim = 256;
    int global_head_dim = 512;
    int sliding_window = 1024;
    int intermediate_size = 2112; // dense MLP
    int moe_intermediate_size = 704;
    int num_experts = 128;
    int top_k_experts = 8;
    float rms_norm_eps = 1e-6f;
    float rope_theta_full = 1000000.0f;
    float partial_rotary_factor = 0.25f;
    float rope_theta_sliding = 10000.0f;
    int vocab_size = 262144;
    float final_logit_softcapping = 30.0f;
    int bos_id = 2;
    std::vector<int> eos_ids;
    int pad_id = 0;
    int total_pinned_tensors = 0;
    // Provenance of the converted tree: the checkpoint's own name. Recorded in
    // model.index.json's "model" field. It used to be the literal
    // "gemma-4-26B-A4B-it" for every member of the family, which made a
    // converted tree describe a checkpoint it was not built from.
    std::string model_name;
    // Multimodal ballast the converter identified and dropped (Model Ingestion
    // Protocol stage 0.4: stored and counted, never applied).
    int skipped_visual_tensors = 0;
    // Second NVFP4 plane placement written by the conversion, as recorded in
    // model.index.json: "attn+mlp" when the residual plane was requested,
    // "none" for a 4-bit-only tree.
    std::string residual = "attn+mlp";
    VramProfile vram;
    std::string error_msg;
};

// Per-checkpoint conversion choices. The pipeline is the family's; these are the
// two things that legitimately differ between the members it serves.
struct GemmaConvertOptions {
    // Second NVFP4 plane carrying the residual w - dequant(base) on the
    // attention projections and the dense MLP (decoded as one more GEMV with
    // acc=true: ~8 effective bits for 2x the bytes). It DOUBLES those tensors'
    // bytes, so it is a measured per-checkpoint decision, not a constant;
    // today's default keeps the shipped 26B tree's layout.
    bool residual_plane = true;
    // Name written to model.index.json's "model" field — the provenance of the
    // converted tree. Empty means "the checkpoint's own directory name".
    std::string model_name;
};

// Parses text_config out of <input>/config.json. Mandatory file; hard error_msg.
GemmaTopology load_gemma_topology(const std::string &config_path);

// Writes <output_root>/model.index.json (format "logestix-gemma": layout 2,
// per-layer geometry, the residual-plane placement and the counted ballast).
arrow::Status WriteGemmaModelIndex(const std::string &output_root,
                                   const GemmaTopology &top);

// Full conversion pipeline (protocol stage 1): safetensors -> the family layout
// (pinned/global.arrow + pinned/layer_N.arrow holding NVFP4 triples and raw
// BF16/F32 tensors; routed experts NVFP4-packed one file per expert under
// experts/).
arrow::Status ConvertGemmaModel(const std::string &input_path,
                                const std::string &output_root,
                                const GemmaConvertOptions &opts = {});

} // namespace gemma
} // namespace lsxcommon

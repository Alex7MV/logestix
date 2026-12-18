#pragma once

// Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview converter (Model Ingestion
// Protocol stages 1-2). Reads the Mistral consolidated checkpoint layout
// (`params.json` + `consolidated.safetensors.index.json` + `tekken.json`) and
// emits the logestix nvfp4 artifact:
//   * dense projections the source kept at lower precision (full-attention
//     wq/wk/wv/wo + indexer wq_b, shared experts, dense FFN) -> NVFP4;
//   * GDP projections, norms, routers, latent projections, embeddings and head
//     stay BF16 (the source itself keeps GDP projections BF16; the exponential
//     decay recurrence amplifies quantization error);
//   * routed experts (source MXFP4) -> per-16 E4M3 NVFP4 in the neutral
//     ExpertSchema, non-gated: w3 = up [I, latent], w2 = down [latent, I],
//     w1 empty;
//   * vision tower and MTP head stripped and counted.

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <arrow/status.h>

namespace lsxcommon {
namespace mistral_flash {

enum class FlashTensorKind {
    Unknown = 0,
    Global,
    Ballast,
    RawBf16,       // copied verbatim into pinned/layer_<b>.arrow
    RawF32,        // BF16 scalar/converted to F32 (logits, A_log, dt_bias)
    AttnProj,      // wq/wk/wv/wo: BF16 for GDP, NVFP4 for full attention
    QScale,        // source qscale_weight companion (metadata, unused in nvfp4)
    Nvfp4Proj,     // always NVFP4 (indexer wq_b, shared experts, dense FFN)
    ExpertProj,    // routed expert MXFP4 payload / E8M0 scales
};

struct FlashParsedTensor {
    FlashTensorKind kind = FlashTensorKind::Unknown;
    int sublayer = -1;      // source `layers.<s>.*` index (sublayer space)
    int expert = -1;        // for ExpertProj / qscale
    std::string base;       // canonical artifact tensor name
    int expert_proj = 0;    // 1 = up (source w1), 2 = down (source w2)
    bool scale = false;     // ExpertProj: scale companion
    bool is_ballast_mtp = false;
};

FlashParsedTensor mistral_flash_classify(const std::string &name);

struct FlashTopology {
    int hidden = 0;
    int vocab = 0;
    int sublayers = 0;  // pattern length (source n_layers)
    int layers = 0;     // blocks
    int heads = 0;      // full attention heads
    int kv_heads = 0;
    int head_dim = 0;
    int dense_inter = 0;
    int moe_inter = 0;
    int shared_inter = 0;
    int routed_latent = 0;
    int num_experts = 0;
    int top_k = 0;
    int first_dense_block = 0;
    int gdp_heads = 0;
    int gdp_k_head = 0;
    int gdp_v_head = 0;
    int gdp_householder = 0;
    int conv_kernel = 0;
    int index_heads = 0;
    int index_head_dim = 0;
    int index_topk = 0;
    double rms_eps = 0.0;
    double act_clamp_scale = 0.0;
    double routed_scale = 0.0;
    double max_forget = 0.0;
    int router_bias_logit = 0;         // 1 = top-k keys are logit + bias
    double gdp_decay_lower_bound = 0.0; // finite clamp on log_decay (-20.0)
    int residual_streams = 0;
    int max_context = 0;
    std::string hybrid_pattern;
    std::vector<std::string> layer_types;      // "linear" | "full"
    std::vector<std::string> ffn_layer_types;  // "dense" | "none" | "moe"
    std::vector<int> indexer_layers;           // 0/1 per block
    std::string model_path;                    // loader: artifact dir
    int bos_id = 1;
    int eos_id = 2;
    int pad_id = 11;
    int unk_id = 0;
    int tokenizer_kind = 15;
    int total_experts = 0;
    int skipped_visual = 0;
    int skipped_mtp = 0;
    std::string error_msg;
};

FlashTopology parse_mistral_flash_params(const std::string &input_dir);

// Splits hybrid_layer_pattern ("M" linear, "*" full, "-" dense, "E" moe) and
// returns sublayer -> block mapping (any symbol belongs to the block of the
// most recent mixer).
bool parse_mistral_flash_pattern(const std::string &pattern,
                                std::vector<std::string> &layer_types,
                                std::vector<std::string> &ffn_layer_types,
                                std::vector<int> &sublayer_block,
                                std::string &error);

arrow::Status ConvertMistralFlashModel(const std::string &input_dir,
                                      const std::string &output_root);

} // namespace mistral_flash
} // namespace lsxcommon

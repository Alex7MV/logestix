#pragma once

// GLM-5.4 (glm_loop) converter — Model Ingestion Protocol stage 1/2.
//
// Source: the 754B MXFP8 checkpoint (E4M3 payload + one UE8M0 scale per 32
// values, `weight_block_size: [1, 32]`) with 78 physical text layers
// (26 prelude + 28 looped twice + 24 coda), a 78th MTP block that the main
// loop never executes, and a vision tower. Target: one nvfp4 profile in the
// artifact store, with a second (residual) NVFP4 plane on the quantization-
// sensitive resident projections.
#include "lsxcommon/vram_estimate.h"

#include <arrow/api.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace lsxcommon::glm_moe_loop {

enum class LoopTensorKind {
    Unknown,
    Embed,
    LmHead,
    FinalNorm,
    LoopGate,
    Visual,
    Mtp,
    DenseMlp,
    Attention,
    Indexer,
    Router,
    LayerNorm,
    SharedExpert,
    RoutedExpert,
    ScaleCompanion,
};

struct ParsedLoopTensor {
    LoopTensorKind kind = LoopTensorKind::Unknown;
    int layer = -1;
    int expert = -1;
    int proj_id = 0;  // gate=1, down=2, up=3
    std::string base;
};

// Classification of the original checkpoint's tensor names. Both the
// `model.language_model.*` wrapper and the bare `model.*` spelling are
// accepted; scale companions are recognised before their payload.
ParsedLoopTensor ClassifyGlmLoopTensor(const std::string &name);

struct LoopConfig {
    int hidden = 0;
    int layers = 0;
    int heads = 0;
    int q_lora = 0;
    int kv_lora = 0;
    int qk_nope = 0;
    int qk_rope = 0;
    int v_head = 0;
    int dense_inter = 0;
    int moe_inter = 0;
    int experts = 0;
    int top_k = 0;
    int shared_experts = 0;
    int index_heads = 0;
    int index_dim = 0;
    int index_topk = 2048;
    int first_dense = 0;
    int vocab = 0;
    int loop_prelude = 0;
    int loop_layers = 0;
    int loop_cycles = 0;
    int loop_coda = 0;
    int loop_swa = 0;
    int mtp_layer = -1;
    int64_t context = 0;
    float rms_eps = 1e-5f;
    float routed_scaling = 2.5f;
    std::vector<int> eos_ids;
    std::vector<int> indexer_full;
    std::vector<int> dense_layers;
    std::vector<int> moe_layers;
    VramProfile vram;
    std::string error;
};

// Reads <input_dir>/config.json (nested text_config) and validates the frozen
// geometry unless LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1. Missing fields or an
// inconsistent loop decomposition are hard errors.
LoopConfig ParseLoopConfig(const std::string &input_dir);

arrow::Status ConvertGlmLoopModel(const std::string &input_path,
                                  const std::filesystem::path &output_root);

arrow::Status RecomputeGlmLoopVram(const std::string &input_path,
                                   const std::filesystem::path &output_root);

}  // namespace lsxcommon::glm_moe_loop
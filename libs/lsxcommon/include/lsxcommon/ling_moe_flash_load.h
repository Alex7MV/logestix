#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/lsx_moe_inference.h"
#include "lsxcommon/vram_estimate.h"

namespace lsxcommon::ling_flash {

struct LingFlashIndex {
    int64_t layout = 0;
    int num_layers = 0;
    int hidden = 0;
    int vocab = 0;
    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int qk_head_dim = 0;
    int qk_nope = 0;
    int qk_rope = 0;
    int v_head = 0;
    int q_lora = 0;
    int kv_lora = 0;
    int conv_kernel = 0;
    int num_experts = 0;
    int top_k = 0;
    int n_group = 0;
    int topk_group = 0;
    int moe_intermediate = 0;
    int shared_intermediate = 0;
    int dense_intermediate = 0;
    int first_moe_layer = 0;
    int total_experts = 0;
    double rms_eps = 0.0;
    double rope_theta = 0.0;
    double routed_scale = 0.0;
    double kda_lower_bound = -5.0;
    int index_ratio = 0;
    int index_heads = 0;
    int index_head_dim = 0;
    int index_topk = 0;
    double index_k_norm_eps = 0.0;
    int eos_token_id = -1;
    int pad_token_id = -1;
    bool has_residual = false;
    int64_t residual_planes = 0;
    std::vector<float> expert_swiglu_limit;
    std::vector<float> shared_swiglu_limit;
    std::vector<int> mla_layers;
    std::vector<int> kda_layers;
    std::vector<int> moe_layers;
    std::vector<int> dense_layers;
    VramProfile vram;
    std::string error_msg;
};

LingFlashIndex LoadLingFlashIndex(const std::string &model_path);

struct LingFlashLayerWeights {
    bool is_mla = false;
    bool is_moe = false;
    float expert_swiglu_limit = 0.0f;
    float shared_swiglu_limit = 0.0f;

    // Plain RMSNorm weights (FP16, weight form).
    __half *d_input_norm = nullptr;
    __half *d_post_norm = nullptr;

    // KDA projection set (NVFP4 base + optional residual plane).
    lsx_nvfp4::LsxNvfp4Weight kda_q, kda_k, kda_v, kda_o, kda_f, kda_g;
    lsx_nvfp4::LsxNvfp4Weight kda_q_res, kda_k_res, kda_v_res, kda_o_res,
        kda_f_res, kda_g_res;
    __half *d_conv_q = nullptr;    // [heads*head_dim, conv]
    __half *d_conv_k = nullptr;
    __half *d_conv_v = nullptr;
    float *d_a_log = nullptr;      // [heads]
    float *d_dt_bias = nullptr;    // [heads*head_dim]
    __half *d_kda_b = nullptr;     // [heads, hidden]
    __half *d_kda_o_norm = nullptr;  // [head_dim]

    // Sparse absorbed MLA (NVFP4 base + optional residual plane).
    lsx_nvfp4::LsxNvfp4Weight mla_q_a, mla_q_b, mla_kv_a, mla_dense;
    lsx_nvfp4::LsxNvfp4Weight mla_q_a_res, mla_q_b_res, mla_kv_a_res,
        mla_dense_res;
    __half *d_q_a_norm = nullptr;   // [q_lora]
    __half *d_kv_a_norm = nullptr;  // [kv_lora]
    __half *d_mla_g = nullptr;      // [heads, hidden] BF16 bits
    __half *d_q_idx = nullptr;      // UNUSED (kept zero); see inference
    // Absorbed projections (BF16, FP16 device copies for the kernels).
    // w_kc transposed to [heads, qk_nope, kv_lora] (source layout already
    // [heads, qk_nope, kv_lora]); w_vc [heads, kv_lora, v_head].
    __half *d_w_kc = nullptr;
    __half *d_w_vc = nullptr;
    // CSA indexer (all BF16 source precision -> FP16 device copies).
    __half *d_idx_wq_b = nullptr;     // [heads*dim, q_lora]
    __half *d_idx_wk = nullptr;       // [dim, hidden]
    __half *d_idx_wk_gate = nullptr;  // [dim, hidden]
    __half *d_idx_wk_gate_ape = nullptr;  // [ratio, dim]
    __half *d_idx_weights = nullptr;  // [heads, hidden]
    __half *d_idx_k_norm_w = nullptr;  // [dim]
    __half *d_idx_k_norm_b = nullptr;  // [dim]

    // Dense SwiGLU prefix (NVFP4 base + optional residual).
    lsx_nvfp4::LsxNvfp4Weight dense_gate, dense_up, dense_down;
    lsx_nvfp4::LsxNvfp4Weight dense_gate_res, dense_up_res, dense_down_res;

    // MoE.
    __half *d_router = nullptr;      // [experts, hidden] BF16 bits (FP32 dot)
    float *d_router_bias = nullptr;  // [experts]
    std::int64_t router_bytes = 0;
    lsx_nvfp4::LsxNvfp4Weight shared_gate, shared_up, shared_down;
    lsx_nvfp4::LsxNvfp4Weight shared_gate_res, shared_up_res, shared_down_res;

    bool loaded = false;
};

struct LingFlashPinnedWeights {
    LingFlashIndex top;
    __half *d_embed = nullptr;  // [V, H]
    __half *d_head = nullptr;   // [V, H]
    __half *d_final_norm = nullptr;
    int64_t embed_elems = 0;
    int64_t head_elems = 0;
    std::vector<LingFlashLayerWeights> layers;
    moe::MoEExpertRuntime expert_store;
    std::uint64_t resident_bytes = 0;
    void Free();
};

void FreeLingFlashPinnedWeights(LingFlashPinnedWeights &pw);

bool LoadLingFlashDenseWeights(const std::string &model_path,
                               LingFlashPinnedWeights &pw,
                               cudaStream_t stream, std::string &error);

// The MLA layers cache ONE 576-dim latent key per position (pos-major, one
// latent head), not one 192+128 head-key per attention head.
KvCacheGeometry LingFlashKvGeometry(const LingFlashIndex &top, int64_t capacity);

} // namespace lsxcommon::ling_flash

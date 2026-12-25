#pragma once

// GLM-5.4 host loader — dense/resident weights + the neutral routed-expert
// store. Routed experts stay mmap-backed; only the per-token working set is
// staged into the device LRU by the neutral MoE runtime.
#include "lsxcommon/glm_moe_loop_convert.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/vram_estimate.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <string>
#include <vector>

namespace lsxcommon::glm_moe_loop {

struct LoopLayerWeights {
    // Raw norms (FP16).
    __half *d_input_norm = nullptr;
    __half *d_post_attn_norm = nullptr;
    __half *d_q_a_norm = nullptr;
    __half *d_kv_a_norm = nullptr;

    // MLA projections: base + residual NVFP4 plane. Residual pointers stay
    // null when the tree predates the second plane, so old artifacts load.
    lsx_nvfp4::LsxNvfp4Weight q_a, q_a_res;
    lsx_nvfp4::LsxNvfp4Weight q_b, q_b_res;
    lsx_nvfp4::LsxNvfp4Weight kv_a, kv_a_res;
    lsx_nvfp4::LsxNvfp4Weight o, o_res;
    // Absorbed MLA: kv_b split into Wk^T [heads*kv_lora, qk_nope] and
    // Wv [heads*v_head, kv_lora], each with its residual plane.
    lsx_nvfp4::LsxNvfp4Weight wk_t, wk_t_res;
    lsx_nvfp4::LsxNvfp4Weight wv, wv_res;

    // Dense MLP (layers 0..first_dense-1).
    lsx_nvfp4::LsxNvfp4Weight mlp_gate, mlp_gate_res;
    lsx_nvfp4::LsxNvfp4Weight mlp_up, mlp_up_res;
    lsx_nvfp4::LsxNvfp4Weight mlp_down, mlp_down_res;

    // Shared expert (MoE layers).
    lsx_nvfp4::LsxNvfp4Weight sh_gate, sh_gate_res;
    lsx_nvfp4::LsxNvfp4Weight sh_up, sh_up_res;
    lsx_nvfp4::LsxNvfp4Weight sh_down, sh_down_res;

    // Router (FP32 projection and correction bias).
    float *d_router_gate = nullptr;   // [experts, hidden]
    float *d_router_bias = nullptr;   // [experts]

    // DSA indexer (full-indexer layers only).
    bool has_indexer = false;
    lsx_nvfp4::LsxNvfp4Weight idx_wq_b, idx_wq_b_res;
    lsx_nvfp4::LsxNvfp4Weight idx_wk, idx_wk_res;
    float *d_idx_weights_proj = nullptr;  // [index_heads, hidden]
    float *d_idx_k_norm_w = nullptr;      // [index_dim]
    float *d_idx_k_norm_b = nullptr;      // [index_dim]

    // One arena owns the raw FP16/FP32 tensors above.
    void *d_raw_arena = nullptr;

    void Free();
};

struct LoopPinnedWeights {
    LoopConfig top;
    __half *d_embed = nullptr;
    __half *d_head = nullptr;
    __half *d_final_norm = nullptr;
    float *d_loop_gate_w[2] = {nullptr, nullptr};
    float *d_loop_gate_b[2] = {nullptr, nullptr};
    void *d_global_arena = nullptr;
    std::vector<LoopLayerWeights> layers;
    std::uint64_t resident_bytes = 0;

    void Free();
};

// Reads <model_path>/model.index.json and the pinned subtrees. Strict: a
// missing tensor, shape mismatch or frozen-geometry mismatch is an error.
bool LoadGlmLoopDenseWeights(const std::string &model_path,
                             LoopPinnedWeights &pw, cudaStream_t stream,
                             std::string &error);

}  // namespace lsxcommon::glm_moe_loop
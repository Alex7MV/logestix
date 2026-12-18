#pragma once

// Mistral 5 Flash decode pipeline (Model Ingestion Protocol stage 5). One token
// per call: wide-residual reads/writes, GDP (conv + Householder delta rule) and
// DSA sparse-MQA blocks, clamped squared-ReLU dense/shared FFN and latent
// shortcut MoE over the neutral ExpertStore + NVFP4 GEMV layer.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/cpu_moe_hybrid.h"
#include "lsxcommon/mistral_moe_flash_load.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/token_stream.h"

namespace lsxcommon {
namespace mistral_flash {

struct FlashSession {
    int capacity = 0;
    int length = 0;
    int vocab = 0;
    int hidden = 0;
    std::size_t conv_state_bytes = 0;
    std::size_t gdp_state_bytes = 0;
    int full_layers = 0;
    int gdp_layers = 0;

    // Wide residual streams: [3 * H] F32.
    float *d_streams = nullptr;
    // Per-layer scratch.
    float *d_norm = nullptr;
    float *d_ffn_in = nullptr;
    float *d_shortcut = nullptr;
    __nv_bfloat16 *d_shortcut_bf16 = nullptr;
    __nv_bfloat16 *d_bf16 = nullptr;    // [max(H, ...)]
    float *d_tmp_f32 = nullptr;         // [H]
    float *d_update = nullptr;          // [H]
    float *d_aux_f32 = nullptr;         // [H]
    float *d_mlp_h_f32 = nullptr;       // [max(dense_inter, shared_inter)]
    __half *d_mlp_h_f16 = nullptr;      // [max(dense_inter, shared_inter)]
    __half *d_f16 = nullptr;            // [max(H, full_q)]
    __half *d_f16_v = nullptr;          // [max(full_kv, ...)]

    // GDP scratch.
    __nv_bfloat16 *d_conv_raw_bf16 = nullptr;  // [conv_dim]
    __nv_bfloat16 *d_conv_out_bf16 = nullptr;  // [conv_dim]
    __nv_bfloat16 *d_gdp_decay_bf16 = nullptr; // [gdp_heads]
    __nv_bfloat16 *d_gdp_beta_bf16 = nullptr;  // [gdp_heads * householder]
    __nv_bfloat16 *d_gdp_gate_bf16 = nullptr;  // [gdp_out]
    __nv_bfloat16 *d_gdp_o_bf16 = nullptr;     // [gdp_out]
    __nv_bfloat16 *d_gdp_onorm_bf16 = nullptr; // [gdp_out]
    float *d_gdp_conv_state = nullptr;         // [gdp_layers][3*conv_dim]
    float *d_gdp_state = nullptr;              // [gdp_layers][heads*vhead*khead]

    // Full attention scratch + caches.
    float *d_proj_f32 = nullptr;  // [max(KDim, dense_inter, full_q, index_q, moe_inter)]
    float *d_full_q_f32 = nullptr;
    float *d_full_k_f32 = nullptr;
    float *d_full_v_f32 = nullptr;
    float *d_attn_out = nullptr;  // [full_q]
    float *d_idx_k_f32 = nullptr; // [index_dim + index_heads]: k, weights
    float *d_idx_qin_f32 = nullptr; // [H]
    float *d_idx_q_f32 = nullptr;   // [index_heads * index_dim]
    float *d_idx_qdeq = nullptr;    // [index_heads * index_dim]
    float *d_idx_weights = nullptr; // [index_heads]
    float *d_idx_wscaled = nullptr; // [index_heads]
    float *d_idx_scores = nullptr;  // [capacity]
    float *d_mqa_logits = nullptr;  // [heads * index_topk + 4 * heads * head_dim]
    int32_t *d_topk_indices = nullptr; // [index_topk]
    float *d_k_cache = nullptr;     // [full_layers][capacity * full_head_dim]
    float *d_v_cache = nullptr;
    float *d_index_k_cache = nullptr; // [full_layers][capacity * index_dim]

    // MoE scratch.
    int32_t *d_router_ids = nullptr;  // [top_k]
    float *d_router_coeff = nullptr;  // [top_k]
    float *d_router_scratch = nullptr; // [2 * num_experts]: router logits
    // Pinned host mirror of the router selection + the event that says the
    // router (and its D2H copy) is ready. Waiting on that event instead of
    // cudaStreamSynchronize lets the attention/shared-expert kernels queued
    // after it keep running while the host stages the experts.
    int32_t *h_router_ids = nullptr;
    float *h_router_coeff = nullptr;
    cudaEvent_t router_done = nullptr;
    // Side stream for expert slot H2D copies: the copies overlap the attention
    // and shared-expert kernels instead of serialising on the compute stream.
    // The compute stream waits on copy_done before it reads the slots.
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t copy_done = nullptr;
    cudaEvent_t router_sel_done = nullptr;
    __half *d_latent_f16 = nullptr;   // [latent]
    __half *d_exp_up_f16 = nullptr;   // [top_k * moe_inter]
    float *d_exp_out_f32 = nullptr;   // [top_k * latent]
    __half *d_exp_down_f16 = nullptr; // [latent]
    float *d_routed_acc = nullptr;    // [latent]
    float *d_routed_norm_f32 = nullptr;
    __nv_bfloat16 *d_routed_norm_bf16 = nullptr;

    // Host-CPU routed-expert backend (the neutral hybrid seam, class R1).
    // Null when the feature is off, off this host, or LSX_CPU_MOE=off.
    cpu::moe::HybridContext *hybrid = nullptr;
    cpu::moe::RoutedMoeSpec hybrid_spec;
    // Pinned mirror of the latent activation the seam consumes with the id/coeff
    // handoff (the seam's prepared-handoff path skips its own stream rendezvous,
    // so the CPU subset overlaps the queued attention/shared-expert kernels).
    __half *h_latent_f16 = nullptr;   // [latent]

    // Logits + sampling.
    float *d_logits = nullptr;        // [vocab]
    int32_t *d_next_token = nullptr;
    float *d_next_maxv = nullptr;

    std::vector<int32_t> gen_tail;

    void Free();
    // The session owns device buffers, pinned handoff arrays and (when the host
    // routed-expert path is on) a hybrid context with its worker pool: releasing
    // them on destruction is what keeps Load/Unload cycles from leaking a thread
    // pool per load.
    ~FlashSession() { Free(); }
    FlashSession() = default;
    FlashSession(const FlashSession &) = delete;
    FlashSession &operator=(const FlashSession &) = delete;
};

cudaError_t AllocateFlashSession(const FlashPinnedWeights &pw, int capacity,
                                FlashSession &s);

// One decode step: embeds token_id, runs every block at position pos, writes
// the vocab logits into s.d_logits.
cudaError_t MistralFlashDecodeStep(FlashPinnedWeights &pw, FlashSession &s,
                                  int token_id, int pos, cudaStream_t stream,
                                  std::string &error);

struct FlashGenRequest {
    const std::vector<int32_t> *input_ids = nullptr;
    int max_gen_tokens = 0;
    bool ignore_eos = false;
    int eos_id = -1;
    const GenerationStream *gs = nullptr;
};

struct FlashGenOutput {
    std::vector<int32_t> tokens;
    std::vector<float> final_logits;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    float first_maxv = 0.0f;
    bool eos_terminated = false;
    bool aborted = false;
    std::string error_msg;
    std::uint64_t weight_resident_bytes = 0;
    int expert_cache_slots = 0;
    int num_layers = 0;
};

cudaError_t RunMistralFlashGeneration(FlashPinnedWeights &pw, FlashSession &s,
                                     const FlashGenRequest &req,
                                     sample::ISampler &sampler,
                                     cudaStream_t stream, FlashGenOutput &out);

} // namespace mistral_flash
} // namespace lsxcommon

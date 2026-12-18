// Mistral 5 Nano decode pipeline (Model Ingestion Protocol stage 5).

#include "lsxcommon/mistral_moe_nano_inference_pipeline.h"

#include "lsxcommon/mistral_moe_nano_kernels.h"
#include "lsxcommon/log.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_inference_nvfp4.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace lsxcommon {
namespace mistral_nano {
namespace {

using gemv::LxDtype;

inline int Grid(int64_t n) { return static_cast<int>((n + 255) / 256); }

#define NANO_TRY(call, what)                                                   \
    do                                                                         \
    {                                                                          \
        const cudaError_t e_ = (call);                                         \
        if (e_ != cudaSuccess)                                                 \
        {                                                                      \
            error = absl::StrCat(what, ": ", cudaGetErrorString(e_));          \
            return e_;                                                         \
        }                                                                      \
    } while (0)

template <typename T>
cudaError_t AllocT(T **dst, size_t n)
{
    if (n == 0) n = 1;
    void *p = nullptr;
    const cudaError_t e = cudaMalloc(&p, n * sizeof(T));
    if (e != cudaSuccess) return e;
    *dst = static_cast<T *>(p);
    return cudaSuccess;
}

} // namespace

void NanoSession::Free()
{
    auto drop = [](auto **p) {
        if (*p) cudaFree(*p);
        *p = nullptr;
    };
    drop(&d_streams);
    drop(&d_norm);
    drop(&d_ffn_in);
    drop(&d_shortcut);
    drop(&d_shortcut_bf16);
    drop(&d_bf16);
    drop(&d_tmp_f32);
    drop(&d_update);
    drop(&d_aux_f32);
    drop(&d_mlp_h_f32);
    drop(&d_mlp_h_f16);
    drop(&d_f16);
    drop(&d_f16_v);
    drop(&d_conv_raw_bf16);
    drop(&d_conv_out_bf16);
    drop(&d_gdp_decay_bf16);
    drop(&d_gdp_beta_bf16);
    drop(&d_gdp_gate_bf16);
    drop(&d_gdp_o_bf16);
    drop(&d_gdp_onorm_bf16);
    drop(&d_gdp_conv_state);
    drop(&d_gdp_state);
    drop(&d_proj_f32);
    drop(&d_full_q_f32);
    drop(&d_full_k_f32);
    drop(&d_full_v_f32);
    drop(&d_attn_out);
    drop(&d_idx_k_f32);
    drop(&d_idx_qin_f32);
    drop(&d_idx_q_f32);
    drop(&d_idx_qdeq);
    drop(&d_idx_weights);
    drop(&d_idx_wscaled);
    drop(&d_idx_scores);
    drop(&d_mqa_logits);
    drop(&d_topk_indices);
    drop(&d_k_cache);
    drop(&d_v_cache);
    drop(&d_index_k_cache);
    drop(&d_router_ids);
    drop(&d_router_coeff);
    drop(&d_router_scratch);
    drop(&d_latent_in_f32);
    drop(&d_latent_f16);
    drop(&d_exp_up_f16);
    drop(&d_exp_out_f32);
    if (h_router_ids) cudaFreeHost(h_router_ids);
    h_router_ids = nullptr;
    if (h_router_coeff) cudaFreeHost(h_router_coeff);
    h_router_coeff = nullptr;
    if (router_done) cudaEventDestroy(router_done);
    router_done = nullptr;
    if (copy_done) cudaEventDestroy(copy_done);
    copy_done = nullptr;
    if (copy_stream) cudaStreamDestroy(copy_stream);
    copy_stream = nullptr;
    drop(&d_exp_down_f16);
    drop(&d_routed_acc);
    drop(&d_routed_norm_f32);
    drop(&d_routed_norm_bf16);
    drop(&d_logits);
    drop(&d_next_token);
    drop(&d_next_maxv);
    capacity = 0;
    length = 0;
    conv_state_bytes = 0;
    gdp_state_bytes = 0;
    gen_tail.clear();
}

cudaError_t AllocateNanoSession(const NanoPinnedWeights &pw, int capacity,
                                NanoSession &s)
{
    s.Free();
    if (capacity <= 0) return cudaErrorInvalidValue;
    const NanoTopology &t = pw.top;
    const int H = t.hidden;
    const int V = t.vocab;
    const int qdim = t.gdp_heads * t.gdp_k_head;
    const int kdim =
        t.gdp_heads * t.gdp_householder * t.gdp_k_head;
    const int vdim =
        t.gdp_heads * t.gdp_householder * t.gdp_v_head;
    const int odim = t.gdp_heads * t.gdp_v_head;
    const int conv_dim = qdim + kdim + vdim;
    const int full_q = t.heads * t.head_dim;
    const int full_kv = t.kv_heads * t.head_dim;
    const int idx_q = t.index_heads * t.index_head_dim;
    const int max_h = std::max(t.dense_inter, t.shared_inter);
    int num_full = 0, num_gdp = 0;
    for (int b = 0; b < t.layers; ++b)
    {
        if (t.layer_types[static_cast<size_t>(b)] == "full") ++num_full;
        else ++num_gdp;
    }
    s.capacity = capacity;
    s.length = 0;
    s.vocab = V;
    s.hidden = H;
    s.full_layers = num_full;
    s.gdp_layers = num_gdp;

    cudaError_t e = cudaSuccess;
    auto alloc = [&](auto **p, size_t n) -> cudaError_t {
        if (e != cudaSuccess) return e;
        e = AllocT(p, n);
        return e;
    };
    e = alloc(&s.d_streams, static_cast<size_t>(3) * H);
    e = alloc(&s.d_norm, static_cast<size_t>(H));
    e = alloc(&s.d_ffn_in, static_cast<size_t>(H));
    e = alloc(&s.d_shortcut, static_cast<size_t>(H));
    e = alloc(&s.d_shortcut_bf16, static_cast<size_t>(H));
    e = alloc(&s.d_bf16, static_cast<size_t>(H));
    e = alloc(&s.d_tmp_f32, static_cast<size_t>(H));
    e = alloc(&s.d_update, static_cast<size_t>(H));
    e = alloc(&s.d_aux_f32, static_cast<size_t>(H));
    e = alloc(&s.d_mlp_h_f32, static_cast<size_t>(max_h));
    e = alloc(&s.d_mlp_h_f16, static_cast<size_t>(max_h));
    e = alloc(&s.d_f16, static_cast<size_t>(std::max(H, full_q)));
    e = alloc(&s.d_f16_v, static_cast<size_t>(std::max(full_kv, 1)));
    e = alloc(&s.d_conv_raw_bf16, static_cast<size_t>(conv_dim));
    e = alloc(&s.d_conv_out_bf16, static_cast<size_t>(conv_dim));
    e = alloc(&s.d_gdp_decay_bf16, static_cast<size_t>(t.gdp_heads));
    e = alloc(&s.d_gdp_beta_bf16,
              static_cast<size_t>(t.gdp_heads * t.gdp_householder));
    e = alloc(&s.d_gdp_gate_bf16, static_cast<size_t>(odim));
    e = alloc(&s.d_gdp_o_bf16, static_cast<size_t>(odim));
    e = alloc(&s.d_gdp_onorm_bf16, static_cast<size_t>(odim));
    s.conv_state_bytes = static_cast<size_t>(num_gdp) * 3 * conv_dim *
                         sizeof(float);
    s.gdp_state_bytes = static_cast<size_t>(num_gdp) * t.gdp_heads *
                        t.gdp_v_head * t.gdp_k_head * sizeof(float);
    e = alloc(&s.d_gdp_conv_state, s.conv_state_bytes / sizeof(float));
    e = alloc(&s.d_gdp_state, s.gdp_state_bytes / sizeof(float));
    const int max_proj =
        std::max({kdim, t.dense_inter, t.moe_inter, t.shared_inter, full_q,
                  idx_q, H});
    e = alloc(&s.d_proj_f32, static_cast<size_t>(max_proj));
    e = alloc(&s.d_full_q_f32, static_cast<size_t>(full_q));
    e = alloc(&s.d_full_k_f32, static_cast<size_t>(full_kv));
    e = alloc(&s.d_full_v_f32, static_cast<size_t>(full_kv));
    e = alloc(&s.d_attn_out, static_cast<size_t>(full_q));
    e = alloc(&s.d_idx_k_f32, static_cast<size_t>(t.index_head_dim));
    e = alloc(&s.d_idx_qin_f32, static_cast<size_t>(H));
    e = alloc(&s.d_idx_q_f32, static_cast<size_t>(idx_q));
    e = alloc(&s.d_idx_qdeq, static_cast<size_t>(idx_q));
    e = alloc(&s.d_idx_weights, static_cast<size_t>(t.index_heads));
    e = alloc(&s.d_idx_wscaled, static_cast<size_t>(t.index_heads));
    e = alloc(&s.d_idx_scores, static_cast<size_t>(capacity));
    e = alloc(&s.d_mqa_logits,
              static_cast<size_t>(t.heads) *
                  (static_cast<size_t>(std::max(t.index_topk, 1)) +
                   static_cast<size_t>(4) *
                       static_cast<size_t>(t.head_dim)));
    e = alloc(&s.d_topk_indices,
              static_cast<size_t>(std::max(t.index_topk, 1)));
    e = alloc(&s.d_k_cache,
              static_cast<size_t>(num_full) * capacity * t.head_dim);
    e = alloc(&s.d_v_cache,
              static_cast<size_t>(num_full) * capacity * t.head_dim);
    e = alloc(&s.d_index_k_cache, static_cast<size_t>(num_full) * capacity *
                                      t.index_head_dim);
    e = alloc(&s.d_router_ids, static_cast<size_t>(t.top_k));
    e = alloc(&s.d_router_coeff, static_cast<size_t>(t.top_k));
    e = alloc(&s.d_router_scratch, static_cast<size_t>(2) * t.num_experts);
    e = alloc(&s.d_latent_in_f32, static_cast<size_t>(t.routed_latent));
    e = alloc(&s.d_latent_f16, static_cast<size_t>(t.routed_latent));
    e = alloc(&s.d_exp_up_f16,
              static_cast<size_t>(std::max(t.top_k, 1)) *
                  static_cast<size_t>(t.moe_inter));
    e = alloc(&s.d_exp_out_f32,
              static_cast<size_t>(std::max(t.top_k, 1)) *
                  static_cast<size_t>(t.routed_latent));
    e = alloc(&s.d_exp_down_f16, static_cast<size_t>(t.routed_latent));
    e = alloc(&s.d_routed_acc, static_cast<size_t>(t.routed_latent));
    e = alloc(&s.d_routed_norm_f32, static_cast<size_t>(t.routed_latent));
    e = alloc(&s.d_routed_norm_bf16, static_cast<size_t>(t.routed_latent));
    e = alloc(&s.d_logits, static_cast<size_t>(V));
    e = alloc(&s.d_next_token, 1);
    e = alloc(&s.d_next_maxv, 1);
    if (e != cudaSuccess)
    {
        s.Free();
        return e;
    }
    const size_t kk = static_cast<size_t>(std::max(t.top_k, 1));
    if (cudaHostAlloc(reinterpret_cast<void **>(&s.h_router_ids),
                      kk * sizeof(int32_t), cudaHostAllocDefault) !=
            cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void **>(&s.h_router_coeff),
                      kk * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaEventCreateWithFlags(&s.router_done, cudaEventDisableTiming) !=
            cudaSuccess ||
        cudaEventCreateWithFlags(&s.copy_done, cudaEventDisableTiming) !=
            cudaSuccess ||
        cudaStreamCreateWithFlags(&s.copy_stream, cudaStreamNonBlocking) !=
            cudaSuccess)
    {
        s.Free();
        return cudaErrorMemoryAllocation;
    }
    return cudaSuccess;
}

cudaError_t MistralNanoDecodeStep(NanoPinnedWeights &pw, NanoSession &s,
                                  int token_id, int pos, cudaStream_t stream,
                                  std::string &error)
{
    const NanoTopology &t = pw.top;
    if (pos < 0 || pos >= s.capacity)
    {
        error = absl::StrFormat("position %d outside session capacity %d", pos,
                                s.capacity);
        return cudaErrorInvalidValue;
    }
    const int H = t.hidden;
    const int E = t.num_experts;
    const int K = t.top_k;
    const float eps = static_cast<float>(t.rms_eps);
    const float clamp_scale = static_cast<float>(t.act_clamp_scale);
    const float max_forget = static_cast<float>(t.max_forget);
    const int qdim = t.gdp_heads * t.gdp_k_head;
    const int kdim =
        t.gdp_heads * t.gdp_householder * t.gdp_k_head;
    const int vdim =
        t.gdp_heads * t.gdp_householder * t.gdp_v_head;
    const int odim = t.gdp_heads * t.gdp_v_head;
    const int conv_dim = qdim + kdim + vdim;
    const int full_q = t.heads * t.head_dim;
    const int full_kv = t.kv_heads * t.head_dim;
    const int idx_dim = t.index_head_dim;
    const int idx_q = t.index_heads * idx_dim;
    const float full_scale = 1.0f / sqrtf(static_cast<float>(t.head_dim));
    const float idx_weight_scale =
        1.0f / sqrtf(static_cast<float>(t.index_heads * idx_dim));
    const int kv_group =
        (t.head_dim >= 128 && t.head_dim % 128 == 0) ? 128 : t.head_dim;

    NANO_TRY(LaunchNanoEmbed(pw.embed.data, token_id, s.d_streams, H,
                             t.residual_streams, stream),
             "embed");

    int gdp_i = 0, full_i = 0;
    for (int l = 0; l < t.layers; ++l)
    {
        const NanoLayerWeights &lw = pw.layers[static_cast<size_t>(l)];
        const bool full = lw.is_full;
        const bool moe = lw.is_moe;
        const bool dense_ffn = lw.is_dense_ffn;
        float *conv_state_layer = nullptr;
        float *gdp_state_layer = nullptr;
        float *k_cache_layer = nullptr;
        float *v_cache_layer = nullptr;
        float *idx_k_cache_layer = nullptr;
        if (full)
        {
            k_cache_layer = s.d_k_cache +
                            static_cast<size_t>(full_i) * s.capacity *
                                t.head_dim;
            v_cache_layer = s.d_v_cache +
                            static_cast<size_t>(full_i) * s.capacity *
                                t.head_dim;
            idx_k_cache_layer =
                s.d_index_k_cache + static_cast<size_t>(full_i) *
                                        s.capacity * idx_dim;
        }
        else
        {
            conv_state_layer =
                s.d_gdp_conv_state + static_cast<size_t>(gdp_i) * 3 * conv_dim;
            gdp_state_layer =
                s.d_gdp_state + static_cast<size_t>(gdp_i) * t.gdp_heads *
                                    t.gdp_v_head * t.gdp_k_head;
        }

        // ── attention input read ─────────────────────────────────────────
        // GDP consumes the normed row as BF16 (fused cast); full attention
        // also needs the F32 row for the indexer q_input_norm path.
        NANO_TRY(LaunchNanoWideReadNorm(
                     s.d_streams, lw.attn_read_logit, lw.attention_norm, H,
                     t.residual_streams, eps, full ? (void *)s.d_norm
                                                   : (void *)s.d_bf16,
                     full ? 0 : 2, stream),
                 "attn read norm");

        // MoE shortcut read + router + latent down-projection happen BEFORE
        // the attention write, from the same pre-attention residual streams.
        if (moe)
        {
            NANO_TRY(LaunchNanoWideReadNorm(
                         s.d_streams, lw.shortcut_read_logit,
                         lw.shortcut_norm, H, t.residual_streams, eps,
                         s.d_shortcut_bf16, 2, stream),
                     "shortcut read norm");
            NANO_TRY(gemv::RunLxGemmVec(
                         stream, lw.router_gate.data, s.d_shortcut_bf16, 1, E,
                         H, LxDtype::kBF16, LxDtype::kBF16, 1.0f,
                         s.d_router_scratch, LxDtype::kF32, 0.0f),
                     "router gate gemv");
            NANO_TRY(LaunchNanoRouterSelect(
                         s.d_router_scratch, lw.router_biases, E, K,
                         static_cast<float>(t.routed_scale), s.d_router_ids,
                         s.d_router_coeff, stream),
                     "router select");
            // Copy the selection to pinned host memory and mark it ready with
            // an event right here, BEFORE the attention block is enqueued:
            // the host then waits only for the router while the attention
            // kernels keep the GPU busy (the old in-loop stream sync + pageable
            // D2H blocked until the whole layer drained: 20 s of a 37 s trace).
            NANO_TRY(cudaMemcpyAsync(s.h_router_ids, s.d_router_ids,
                                     static_cast<size_t>(K) *
                                         sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream),
                     "router ids copy");
            NANO_TRY(cudaMemcpyAsync(s.h_router_coeff, s.d_router_coeff,
                                     static_cast<size_t>(K) * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream),
                     "router coeff copy");
            NANO_TRY(cudaEventRecord(s.router_done, stream), "router event");
            NANO_TRY(gemv::RunLxGemmVec(
                         stream, lw.routed_down.data, s.d_shortcut_bf16, 1,
                         t.routed_latent, H, LxDtype::kBF16, LxDtype::kBF16,
                         1.0f, s.d_latent_in_f32, LxDtype::kF32, 0.0f),
                     "routed down proj");
            NANO_TRY(LaunchNanoCastF32ToF16(s.d_latent_in_f32, t.routed_latent,
                                            s.d_latent_f16, stream),
                     "latent cast");
        }

        // ── attention mixer ──────────────────────────────────────────────
        if (!full)
        {
            __nv_bfloat16 *qraw = s.d_conv_raw_bf16;
            __nv_bfloat16 *kraw = qraw + qdim;
            __nv_bfloat16 *vraw = kraw + kdim;
            NANO_TRY(gemv::RunLxGemmVec(
                         stream, lw.gdp_wq.data, s.d_bf16, 1, qdim, H,
                         LxDtype::kBF16, LxDtype::kBF16, 1.0f, qraw,
                         LxDtype::kBF16, 0.0f),
                     "gdp wq");
            NANO_TRY(gemv::RunLxGemmVec(
                         stream, lw.gdp_wk.data, s.d_bf16, 1, kdim, H,
                         LxDtype::kBF16, LxDtype::kBF16, 1.0f, kraw,
                         LxDtype::kBF16, 0.0f),
                     "gdp wk");
            NANO_TRY(gemv::RunLxGemmVec(
                         stream, lw.gdp_wv.data, s.d_bf16, 1, vdim, H,
                         LxDtype::kBF16, LxDtype::kBF16, 1.0f, vraw,
                         LxDtype::kBF16, 0.0f),
                     "gdp wv");
            NANO_TRY(gemv::RunLxGemmVec(
                         stream, lw.gdp_wo_gate.data, s.d_bf16, 1, odim, H,
                         LxDtype::kBF16, LxDtype::kBF16, 1.0f,
                         s.d_gdp_gate_bf16, LxDtype::kBF16, 0.0f),
                     "gdp wo_gate");
            NANO_TRY(gemv::RunLxGemmVec(
                         stream, lw.gdp_w_decay.data, s.d_bf16, 1,
                         t.gdp_heads, H, LxDtype::kBF16, LxDtype::kBF16, 1.0f,
                         s.d_gdp_decay_bf16, LxDtype::kBF16, 0.0f),
                     "gdp w_decay");
            NANO_TRY(gemv::RunLxGemmVec(
                         stream, lw.gdp_w_beta.data, s.d_bf16, 1,
                         t.gdp_heads * t.gdp_householder, H, LxDtype::kBF16,
                         LxDtype::kBF16, 1.0f, s.d_gdp_beta_bf16,
                         LxDtype::kBF16, 0.0f),
                     "gdp w_beta");
            NANO_TRY(LaunchNanoGdpConvUpdate(
                         qraw, kraw, vraw, lw.gdp_q_conv.data,
                         lw.gdp_k_conv.data, lw.gdp_v_conv.data, qdim, kdim,
                         vdim, conv_state_layer, s.d_conv_out_bf16, stream),
                     "gdp conv");
            NANO_TRY(LaunchNanoGdpRecurrence(
                         s.d_conv_out_bf16, s.d_gdp_decay_bf16,
                         s.d_gdp_beta_bf16, lw.gdp_a_log, lw.gdp_dt_bias,
                         t.gdp_heads, t.gdp_k_head, t.gdp_v_head,
                         t.gdp_householder, 1e-6f, 1.0f / sqrtf(static_cast<float>(t.gdp_k_head)),
                         gdp_state_layer, s.d_gdp_o_bf16, stream),
                     "gdp recurrence");
            NANO_TRY(LaunchNanoGdpONorm(s.d_gdp_o_bf16, s.d_gdp_gate_bf16,
                                        lw.gdp_o_norm, t.gdp_heads,
                                        t.gdp_v_head, eps, s.d_gdp_onorm_bf16,
                                        stream),
                     "gdp o_norm");
            NANO_TRY(gemv::RunLxGemmVec(
                         stream, lw.gdp_wo.data, s.d_gdp_onorm_bf16, 1, H,
                         odim, LxDtype::kBF16, LxDtype::kBF16, 1.0f,
                         s.d_update, LxDtype::kF32, 0.0f),
                     "gdp wo");
        }
        else
        {
            NANO_TRY(LaunchNanoCastF32ToF16(s.d_norm, H, s.d_f16, stream),
                     "full input cast");
            NANO_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                         stream, s.d_f16, lw.full_wq.d_packed,
                         lw.full_wq.d_scales, lw.full_wq.global_scale,
                         s.d_full_q_f32, H, full_q, false),
                     "full wq");
            NANO_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                         stream, s.d_f16, lw.full_wk.d_packed,
                         lw.full_wk.d_scales, lw.full_wk.global_scale,
                         s.d_full_k_f32, H, full_kv, false),
                     "full wk");
            NANO_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                         stream, s.d_f16, lw.full_wv.d_packed,
                         lw.full_wv.d_scales, lw.full_wv.global_scale,
                         s.d_full_v_f32, H, full_kv, false),
                     "full wv");

            // Indexer: k path always, q path only when the context spills past
            // the top-k window.
            NANO_TRY(LaunchNanoCastF32ToBf16(s.d_norm, H, s.d_bf16, stream),
                     "indexer input cast");
            NANO_TRY(gemv::RunLxGemmVec(
                         stream, lw.indexer_wk.data, s.d_bf16, 1, idx_dim, H,
                         LxDtype::kBF16, LxDtype::kBF16, 1.0f,
                         s.d_idx_k_f32, LxDtype::kF32, 0.0f),
                     "indexer wk");
            NANO_TRY(gemv::RunLxGemmVec(
                         stream, lw.indexer_weights_proj.data, s.d_bf16, 1,
                         t.index_heads, H, LxDtype::kBF16, LxDtype::kBF16,
                         1.0f, s.d_idx_weights, LxDtype::kF32, 0.0f),
                     "indexer weights_proj");
            NANO_TRY(LaunchNanoIndexerKWrite(
                         s.d_idx_k_f32, lw.indexer_k_norm_w,
                         lw.indexer_k_norm_b, idx_dim, 1e-6f, 1e-10f,
                         idx_k_cache_layer, pos, stream),
                     "indexer k write");
            const int n_tokens = pos + 1;
            int n_sel = n_tokens;
            if (n_tokens <= t.index_topk)
            {
                NANO_TRY(LaunchNanoFillIndices(s.d_topk_indices, n_tokens,
                                               t.index_topk, stream),
                         "fill indices");
            }
            else
            {
                NANO_TRY(LaunchNanoLayerNormF32(s.d_norm,
                                                lw.indexer_q_norm_w,
                                                lw.indexer_q_norm_b, H, 1e-6f,
                                                s.d_idx_qin_f32, stream),
                         "indexer q_input_norm");
                NANO_TRY(LaunchNanoCastF32ToF16(s.d_idx_qin_f32, H, s.d_f16,
                                                stream),
                         "indexer q input cast");
                NANO_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                             stream, s.d_f16, lw.indexer_wq_b.d_packed,
                             lw.indexer_wq_b.d_scales,
                             lw.indexer_wq_b.global_scale, s.d_idx_q_f32, H,
                             idx_q, false),
                         "indexer wq_b");
                NANO_TRY(LaunchNanoIndexerQPrep(
                             s.d_idx_q_f32, s.d_idx_weights, t.index_heads,
                             idx_dim, idx_weight_scale, 1e-10f, s.d_idx_qdeq,
                             s.d_idx_wscaled, stream),
                         "indexer q prep");
                NANO_TRY(LaunchNanoIndexerScores(
                             s.d_idx_qdeq, s.d_idx_wscaled, idx_k_cache_layer,
                             n_tokens, t.index_heads, idx_dim,
                             s.d_idx_scores, stream),
                         "indexer scores");
                std::vector<float> hscores(static_cast<size_t>(n_tokens));
                NANO_TRY(cudaMemcpyAsync(
                             hscores.data(), s.d_idx_scores,
                             static_cast<size_t>(n_tokens) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream),
                         "indexer scores copy");
                NANO_TRY(cudaStreamSynchronize(stream), "indexer sync");
                std::vector<int32_t> order(static_cast<size_t>(n_tokens));
                std::iota(order.begin(), order.end(), 0);
                const int topk = t.index_topk;
                std::partial_sort(
                    order.begin(), order.begin() + topk, order.end(),
                    [&](int32_t a, int32_t b) {
                        if (hscores[static_cast<size_t>(a)] !=
                            hscores[static_cast<size_t>(b)])
                            return hscores[static_cast<size_t>(a)] >
                                   hscores[static_cast<size_t>(b)];
                        return a < b;
                    });
                order.resize(static_cast<size_t>(topk));
                NANO_TRY(cudaMemcpyAsync(
                             s.d_topk_indices, order.data(),
                             static_cast<size_t>(topk) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream),
                         "topk indices copy");
                n_sel = topk;
            }

            NANO_TRY(LaunchNanoCastF32ToF16(s.d_full_k_f32, full_kv, s.d_f16,
                                            stream),
                     "k cast");
            NANO_TRY(LaunchNanoCastF32ToF16(s.d_full_v_f32, full_kv,
                                            s.d_f16_v, stream),
                     "v cast");
            NANO_TRY(LaunchNanoKvWrite(s.d_f16, s.d_f16_v, t.head_dim,
                                       kv_group, k_cache_layer, v_cache_layer,
                                       pos, stream),
                     "kv write");
            NANO_TRY(LaunchNanoCastF32ToF16(s.d_full_q_f32, full_q, s.d_f16,
                                            stream),
                     "q cast");
            NANO_TRY(LaunchNanoSparseMqa(
                         s.d_f16, k_cache_layer, v_cache_layer,
                         s.d_topk_indices, n_sel, t.heads, t.head_dim,
                         full_scale, s.d_mqa_logits, s.d_attn_out, stream),
                     "sparse mqa");
            NANO_TRY(LaunchNanoCastF32ToF16(s.d_attn_out, full_q, s.d_f16,
                                            stream),
                     "attn out cast");
            NANO_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                         stream, s.d_f16, lw.full_wo.d_packed,
                         lw.full_wo.d_scales, lw.full_wo.global_scale,
                         s.d_update, full_q, H, false),
                     "full wo");
        }

        // ── attention write into residual streams ────────────────────────
        NANO_TRY(LaunchNanoWideWrite(
                     s.d_streams, s.d_update, lw.attn_write_logit,
                     lw.attn_retention_logit, H, t.residual_streams,
                     max_forget, stream),
                 "attn write");

        if (lw.has_ffn)
        {
            NANO_TRY(LaunchNanoWideReadNorm(
                         s.d_streams, lw.ffn_read_logit, lw.ffn_norm, H,
                         t.residual_streams, eps, s.d_f16, 1, stream),
                     "ffn read norm");
            if (dense_ffn)
            {
                NANO_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                             stream, s.d_f16, lw.dense_w1.d_packed,
                             lw.dense_w1.d_scales, lw.dense_w1.global_scale,
                             s.d_mlp_h_f32, H, t.dense_inter, false),
                         "dense w1");
                NANO_TRY(LaunchNanoCastF32ToF16(s.d_mlp_h_f32, t.dense_inter,
                                                s.d_mlp_h_f16, stream),
                         "dense h cast");
                NANO_TRY(LaunchNanoClampedRelu2Half(
                             s.d_mlp_h_f16, t.dense_inter, clamp_scale,
                             stream),
                         "dense relu2");
                NANO_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                             stream, s.d_mlp_h_f16, lw.dense_w2.d_packed,
                             lw.dense_w2.d_scales, lw.dense_w2.global_scale,
                             s.d_update, t.dense_inter, H, false),
                         "dense w2");
            }
            else if (moe)
            {
                // Shared expert (ffn_norm above already wrote s.d_f16).
                NANO_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                             stream, s.d_f16, lw.shared_w1.d_packed,
                             lw.shared_w1.d_scales, lw.shared_w1.global_scale,
                             s.d_mlp_h_f32, H, t.shared_inter, false),
                         "shared w1");
                NANO_TRY(LaunchNanoCastF32ToF16(s.d_mlp_h_f32, t.shared_inter,
                                                s.d_mlp_h_f16, stream),
                         "shared h cast");
                NANO_TRY(LaunchNanoClampedRelu2Half(
                             s.d_mlp_h_f16, t.shared_inter, clamp_scale,
                             stream),
                         "shared relu2");
                NANO_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                             stream, s.d_mlp_h_f16, lw.shared_w2.d_packed,
                             lw.shared_w2.d_scales, lw.shared_w2.global_scale,
                             s.d_update, t.shared_inter, H, false),
                         "shared w2");

                // Routed experts: stage each selected expert into the device
                // slot cache, then run up -> clamped relu2 -> down as batched
                // GEMVs (8 experts per launch, kernel parity with the single
                // call) and one coefficient-weighted sum. The old loop issued
                // five launches per expert (50 per layer, 1400 per token) and
                // blocked the host on a pageable D2H + stream sync.
                NANO_TRY(cudaEventSynchronize(s.router_done), "router wait");
                const int32_t *h_ids = s.h_router_ids;
                const float *h_coeff = s.h_router_coeff;
                const uint8_t *up_p[16];
                const uint8_t *up_s[16];
                const uint8_t *dn_p[16];
                const uint8_t *dn_s[16];
                float gs_up[16];
                float gs_dn[16];
                int m = 0;
                const bool overlap = pw.experts_pinned;
                const cudaStream_t stage_stream =
                    overlap ? s.copy_stream : stream;
                for (int k = 0; k < K; ++k)
                {
                    const int eid = h_ids[static_cast<size_t>(k)];
                    if (eid < 0 || eid >= E) continue;
                    std::string eerr;
                    const int slot = EnsureMistralNanoExpertResident(
                        pw, l, eid, stage_stream, eerr);
                    if (slot < 0)
                    {
                        error = absl::StrCat("expert stage: ", eerr);
                        return cudaErrorInvalidValue;
                    }
                    const size_t flat = static_cast<size_t>(l * E + eid);
                    const uint8_t *p =
                        pw.cache.d_pack +
                        static_cast<size_t>(slot) *
                            static_cast<size_t>(pw.expert_meta.pack_stride);
                    const uint8_t *sc =
                        pw.cache.d_scale +
                        static_cast<size_t>(slot) *
                            static_cast<size_t>(pw.expert_meta.scale_stride);
                    up_p[m] = p;
                    dn_p[m] = p + pw.expert_meta.up_packed;
                    up_s[m] = sc;
                    dn_s[m] = sc + pw.expert_meta.up_scales;
                    // Scales live in the loader's host arrays: the parsed
                    // entries of the host LRU can be evicted (zeroed) while the
                    // device slot is still resident.
                    gs_up[m] = pw.expert_w3_gs[flat];
                    gs_dn[m] = pw.expert_w2_gs[flat];
                    if (m != k)
                        s.h_router_coeff[m] = h_coeff[static_cast<size_t>(k)];
                    ++m;
                }
                const float *d_coeff = s.d_router_coeff;
                if (overlap)
                {
                    // The copies ran on the side stream while the compute
                    // stream executed this layer's attention/shared kernels;
                    // the compute stream now waits for them before reading the
                    // slots. Prior compute that used recycled slots (earlier
                    // layers / earlier tokens) is already complete: the host
                    // waited on router_done, which follows all of it.
                    NANO_TRY(cudaEventRecord(s.copy_done, s.copy_stream),
                             "expert copy event");
                    NANO_TRY(cudaStreamWaitEvent(stream, s.copy_done, 0),
                             "expert copy wait");
                }
                if (m > 0)
                {
                    for (int off = 0; off < m; off += 8)
                    {
                        const int cnt = std::min(8, m - off);
                        NANO_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                                     stream, s.d_latent_f16, up_p + off,
                                     up_s + off, gs_up + off, cnt, 0,
                                     s.d_exp_up_f16 +
                                         static_cast<size_t>(off) *
                                             t.moe_inter,
                                     t.routed_latent, t.moe_inter, false),
                                 "expert up batch");
                    }
                    NANO_TRY(LaunchNanoClampedRelu2Half(
                                 s.d_exp_up_f16,
                                 static_cast<int64_t>(m) * t.moe_inter,
                                 clamp_scale, stream),
                             "expert relu2");
                    for (int off = 0; off < m; off += 8)
                    {
                        const int cnt = std::min(8, m - off);
                        NANO_TRY(
                            lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatchF32(
                                stream,
                                s.d_exp_up_f16 +
                                    static_cast<size_t>(off) * t.moe_inter,
                                dn_p + off, dn_s + off, gs_dn + off, cnt,
                                t.moe_inter,
                                s.d_exp_out_f32 +
                                    static_cast<size_t>(off) * t.routed_latent,
                                t.moe_inter, t.routed_latent, false),
                            "expert down batch");
                    }
                    if (m != K)
                    {
                        // Compacted order (rare: a negative router id): copy
                        // the compacted pinned coefficients to device scratch.
                        NANO_TRY(cudaMemcpyAsync(
                                     s.d_router_scratch, s.h_router_coeff,
                                     static_cast<size_t>(m) * sizeof(float),
                                     cudaMemcpyHostToDevice, stream),
                                 "expert coeff copy");
                        d_coeff = s.d_router_scratch;
                    }
                    NANO_TRY(LaunchNanoWeightedSumF32(
                                 s.d_routed_acc, s.d_exp_out_f32, d_coeff, m,
                                 t.routed_latent, stream),
                             "expert weighted sum");
                }
                else
                {
                    NANO_TRY(cudaMemsetAsync(
                                 s.d_routed_acc, 0,
                                 static_cast<size_t>(t.routed_latent) *
                                     sizeof(float),
                                 stream),
                             "routed acc zero");
                }
                NANO_TRY(LaunchNanoRmsNormF32(s.d_routed_acc, lw.routed_norm,
                                              t.routed_latent, eps,
                                              s.d_routed_norm_f32, stream),
                         "routed norm");
                NANO_TRY(LaunchNanoCastF32ToBf16(s.d_routed_norm_f32,
                                                 t.routed_latent,
                                                 s.d_routed_norm_bf16, stream),
                         "routed norm cast");
                NANO_TRY(gemv::RunLxGemmVec(
                             stream, lw.routed_up.data, s.d_routed_norm_bf16,
                             1, H, t.routed_latent, LxDtype::kBF16,
                             LxDtype::kBF16, 1.0f, s.d_aux_f32, LxDtype::kF32,
                             0.0f),
                         "routed up proj");
                NANO_TRY(LaunchNanoAccumScaledF32(s.d_update, s.d_aux_f32,
                                                  1.0f, H, stream),
                         "routed add");
            }
            NANO_TRY(LaunchNanoWideWrite(
                         s.d_streams, s.d_update, lw.ffn_write_logit,
                         lw.ffn_retention_logit, H, t.residual_streams,
                         max_forget, stream),
                     "ffn write");
        }
        if (full) ++full_i;
        else ++gdp_i;
    }

    // Final readout + norm + lm_head.
    NANO_TRY(LaunchNanoWideReadNorm(s.d_streams, pw.final_read_logit,
                                    pw.final_norm, H, t.residual_streams,
                                    eps, s.d_bf16, 2, stream),
             "final read norm");
    NANO_TRY(gemv::RunLxGemmVec(stream, pw.head.data, s.d_bf16, 1, t.vocab, H,
                                LxDtype::kBF16, LxDtype::kBF16, 1.0f,
                                s.d_logits, LxDtype::kF32, 0.0f),
             "lm head");
    return cudaSuccess;
}

cudaError_t RunMistralNanoGeneration(NanoPinnedWeights &pw, NanoSession &s,
                                     const NanoGenRequest &req,
                                     sample::ISampler &sampler,
                                     cudaStream_t stream, NanoGenOutput &out)
{
    out = NanoGenOutput{};
    out.weight_resident_bytes = pw.resident_bytes;
    out.expert_cache_slots = pw.expert_slots;
    out.num_layers = pw.top.layers;
    if (!req.input_ids || req.input_ids->empty())
    {
        out.error_msg = "empty prompt";
        return cudaErrorInvalidValue;
    }
    // Reset recurrent state for a fresh session.
    cudaError_t e = cudaMemsetAsync(s.d_gdp_conv_state, 0, s.conv_state_bytes,
                                    stream);
    if (e != cudaSuccess)
    {
        out.error_msg = absl::StrCat("conv state memset: ",
                                     cudaGetErrorString(e));
        return e;
    }
    e = cudaMemsetAsync(s.d_gdp_state, 0, s.gdp_state_bytes, stream);
    if (e != cudaSuccess)
    {
        out.error_msg = absl::StrCat("gdp state memset: ",
                                     cudaGetErrorString(e));
        return e;
    }
    s.length = 0;
    std::string err;
    const auto t_start = std::chrono::steady_clock::now();
    double ttft_ms = 0.0;
    const int prompt_len = static_cast<int>(req.input_ids->size());
    const int max_gen = std::max(0, req.max_gen_tokens);
    if (max_gen <= 0)
    {
        out.total_ms = 0.0;
        out.ttft_ms = 0.0;
        return cudaSuccess;
    }
    const int total_steps = prompt_len + max_gen - 1;
    int cur = (*req.input_ids)[0];
    int generated = 0;
    bool eos_terminated = false;
    for (int step = 0; step < total_steps; ++step)
    {
        const int pos = step;
        if (req.gs && req.gs->Aborted())
        {
            out.aborted = true;
            break;
        }
        e = MistralNanoDecodeStep(pw, s, cur, pos, stream, err);
        if (e != cudaSuccess)
        {
            out.error_msg = err;
            return e;
        }
        s.length = pos + 1;
        if (step < prompt_len - 1)
        {
            cur = (*req.input_ids)[static_cast<size_t>(step) + 1];
            continue;
        }
        e = sampler.Sample(stream, s.d_logits, pw.top.vocab,
                           sample::LogitType::kF32, s.d_next_token,
                           s.d_next_maxv);
        if (e != cudaSuccess)
        {
            out.error_msg = absl::StrCat("sample: ", cudaGetErrorString(e));
            return e;
        }
        int32_t tok = -1;
        float maxv = 0.0f;
        cudaMemcpyAsync(&tok, s.d_next_token, sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&maxv, s.d_next_maxv, sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess)
        {
            out.error_msg = absl::StrCat("sample sync: ",
                                         cudaGetErrorString(e));
            return e;
        }
        if (generated == 0)
        {
            out.first_maxv = maxv;
            ttft_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t_start)
                          .count();
        }
        out.tokens.push_back(tok);
        if (req.gs)
        {
            req.gs->Emit(static_cast<std::uint32_t>(tok),
                         static_cast<std::uint32_t>(generated), maxv);
        }
        ++generated;
        if (!req.ignore_eos && req.eos_id >= 0 && tok == req.eos_id)
        {
            eos_terminated = true;
            break;
        }
        if (generated >= max_gen) break;
        cur = tok;
    }
    const auto t_end = std::chrono::steady_clock::now();
    out.ttft_ms = ttft_ms;
    out.total_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();
    out.eos_terminated = eos_terminated;
    out.final_logits.assign(static_cast<size_t>(pw.top.vocab), 0.0f);
    cudaMemcpyAsync(out.final_logits.data(), s.d_logits,
                    static_cast<size_t>(pw.top.vocab) * sizeof(float),
                    cudaMemcpyDeviceToHost, stream);
    e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess)
    {
        out.error_msg = absl::StrCat("logits copy: ", cudaGetErrorString(e));
        return e;
    }
    s.gen_tail = out.tokens;
    return cudaSuccess;
}

} // namespace mistral_nano
} // namespace lsxcommon

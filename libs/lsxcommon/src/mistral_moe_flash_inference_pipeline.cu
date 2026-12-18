// Mistral 5 Flash decode pipeline (Model Ingestion Protocol stage 5).

#include "lsxcommon/mistral_moe_flash_inference_pipeline.h"

#include "mistral_moe_flash_constants.h"
#include "lsxcommon/exec_dispatch.h"
#include "lsxcommon/hybrid_policy.h"
#include "lsxcommon/mistral_moe_flash_kernels.h"
#include "lsxcommon/log.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_inference_nvfp4.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace lsxcommon {
namespace mistral_flash {
namespace {

using gemv::LxDtype;

inline int Grid(int64_t n) { return static_cast<int>((n + 255) / 256); }

#define FLASH_TRY(call, what)                                                   \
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

// ── Hybrid seam adapters (neutral UngatedActFn / WeightedSumF32Fn) ───────────
// The seam takes the family's own device launchers rather than re-deriving the
// arithmetic (see cpu_moe_hybrid.h). Both wrap the Flash kernels unchanged:
// clamped relu2 at the passport's clamp scale, and the F32 coefficient-weighted
// sum over ascending k.
cudaError_t SeamFlashClampedRelu2(cudaStream_t stream, const __half *in, int n,
                                  __half *out)
{
    return LaunchFlashClampedRelu2HalfOut(
        in, out, n, frozen::kActClampScale, stream);
}

cudaError_t SeamFlashWeightedSumF32(cudaStream_t stream, const float *rows,
                                    const float *coeffs, int count, int n,
                                    float *out)
{
    return LaunchFlashWeightedSumF32(out, rows, coeffs, count, n, stream);
}

// Placement resolver for the hybrid seam: reports whether the expert already
// sits in a device slot (it never does here — the host path does not stage) and
// hands the seam the pinned host views of the routed expert (w3 = up [I, latent],
// w2 = down [latent, I], non-gated: w1 empty). The global scales come from the
// parsed host entry, which the pinned store keeps alive for the session.
struct FlashPlacementCtx {
    FlashPinnedWeights *pw = nullptr;
};

bool FlashResolvePlacement(void *user, int layer, int id,
                           cpu::moe::Placement *out)
{
    auto *ctx = static_cast<FlashPlacementCtx *>(user);
    if (ctx == nullptr || ctx->pw == nullptr || out == nullptr) return false;
    FlashPinnedWeights &pw = *ctx->pw;
    const int E = pw.top.num_experts;
    if (layer < 0 || layer >= pw.top.layers || id < 0 || id >= E)
        return false;
    const size_t flat = static_cast<size_t>(layer) * static_cast<size_t>(E) +
                        static_cast<size_t>(id);
    if (flat >= pw.experts.entries.size()) return false;
    const moe::MoEExpertEntry &e = pw.experts.entries[flat];
    if (e.host_w3 == nullptr || e.host_w2 == nullptr ||
        e.host_w3_scales == nullptr || e.host_w2_scales == nullptr)
        return false;
    const int latent = pw.top.routed_latent;
    const int inter = pw.top.moe_inter;
    out->view.up = {e.host_w3, e.host_w3_scales, e.w3_global_scale, inter,
                    latent};
    out->view.down = {e.host_w2, e.host_w2_scales, e.w2_global_scale, latent,
                      inter};
    out->view.gate = {};
    out->view.bytes = e.w3_bytes + e.w3_scales_bytes + e.w2_bytes +
                      e.w2_scales_bytes;
    // Device residency: the hybrid path never stages experts, so a slot can only
    // exist if a previous run staged it. Report it honestly instead of assuming.
    const int slot = pw.cache.Lookup(static_cast<int>(flat));
    if (slot >= 0)
    {
        out->on_device = true;
        out->device_slot = slot;
        const uint8_t *p = pw.cache.d_pack +
                           static_cast<size_t>(slot) *
                               static_cast<size_t>(pw.expert_meta.pack_stride);
        const uint8_t *sc = pw.cache.d_scale +
                            static_cast<size_t>(slot) *
                                static_cast<size_t>(pw.expert_meta.scale_stride);
        out->device.up_packed = p;
        out->device.up_scales = sc;
        out->device.up_global_scale = pw.expert_w3_gs[flat];
        out->device.down_packed = p + pw.expert_meta.up_packed;
        out->device.down_scales = sc + pw.expert_meta.up_scales;
        out->device.down_global_scale = pw.expert_w2_gs[flat];
    }
    else
    {
        out->on_device = false;
    }
    return true;
}

} // namespace

void FlashSession::Free()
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
    if (router_sel_done) cudaEventDestroy(router_sel_done);
    router_sel_done = nullptr;
    if (copy_stream) cudaStreamDestroy(copy_stream);
    copy_stream = nullptr;
    drop(&d_exp_down_f16);
    drop(&d_routed_acc);
    drop(&d_routed_norm_f32);
    drop(&d_routed_norm_bf16);
    if (hybrid)
    {
        cpu::moe::FreeHybridContext(hybrid);
        hybrid = nullptr;
    }
    if (h_latent_f16) cudaFreeHost(h_latent_f16);
    h_latent_f16 = nullptr;
    drop(&d_logits);
    drop(&d_next_token);
    drop(&d_next_maxv);
    capacity = 0;
    length = 0;
    conv_state_bytes = 0;
    gdp_state_bytes = 0;
    gen_tail.clear();
}

cudaError_t AllocateFlashSession(const FlashPinnedWeights &pw, int capacity,
                                FlashSession &s)
{
    s.Free();
    if (capacity <= 0) return cudaErrorInvalidValue;
    const FlashTopology &t = pw.top;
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
    e = alloc(&s.d_conv_raw_bf16,
              static_cast<size_t>(conv_dim + odim + t.gdp_heads +
                                  t.gdp_heads * t.gdp_householder));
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
    e = alloc(&s.d_idx_k_f32,
              static_cast<size_t>(t.index_head_dim + t.index_heads));
    s.d_idx_weights = s.d_idx_k_f32 + t.index_head_dim;
    e = alloc(&s.d_idx_qin_f32, static_cast<size_t>(H));
    e = alloc(&s.d_idx_q_f32, static_cast<size_t>(idx_q));
    e = alloc(&s.d_idx_qdeq, static_cast<size_t>(idx_q));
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
    e = alloc(&s.d_router_scratch,
              static_cast<size_t>(std::max(2 * t.num_experts,
                                           t.num_experts + t.routed_latent)));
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
        cudaHostAlloc(reinterpret_cast<void **>(&s.h_latent_f16),
                      static_cast<size_t>(t.routed_latent) * sizeof(__half),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaEventCreateWithFlags(&s.router_done, cudaEventDisableTiming) !=
            cudaSuccess ||
        cudaEventCreateWithFlags(&s.copy_done, cudaEventDisableTiming) !=
            cudaSuccess ||
        cudaEventCreateWithFlags(&s.router_sel_done, cudaEventDisableTiming) !=
            cudaSuccess ||
        cudaStreamCreateWithFlags(&s.copy_stream, cudaStreamNonBlocking) !=
            cudaSuccess)
    {
        s.Free();
        return cudaErrorMemoryAllocation;
    }

    // ── Host-CPU routed-expert backend (neutral hybrid seam, class R1) ───────
    // Starts when the host has the AVX-512 expert path, the operator has not
    // chosen off/all-gpu, the model's measured policy allows it, and the routed
    // experts are resident in the pinned host store (the seam's resolver reads
    // the parsed entries directly). LSX_CPU_MOE=off keeps the canonical device
    // path bit-exact.
    {
        // Only auto / all-cpu take the hybrid; `off` and `all-gpu` keep the
        // canonical device path (the hybrid's GPU subset would need staged slots
        // the device path has not warmed, so "all-gpu" means "do not enter the
        // seam" for this family).
        const auto mode = hybrid::ParseMode(std::getenv("LSX_CPU_MOE"));
        const auto &plan = exec::ActiveExecPlan();
        const bool pinned_store = pw.experts_pinned;
        const bool hybrid_mode =
            mode == hybrid::Mode::kAuto || mode == hybrid::Mode::kAllCpu;
        const bool start = t.top_k > 0 && pinned_store && hybrid_mode &&
                           hybrid::ShouldStartHybrid(
                               mode, /*auto_host_experts=*/true,
                               plan.cpu_avx512_expert_gemv);
        if (start)
        {
            cpu::moe::RoutedMoeSpec spec;
            spec.shape.in = t.routed_latent;
            spec.shape.inter = t.moe_inter;
            spec.shape.out = t.routed_latent;
            spec.shape.act = cpu::moe::Activation::kRelu2Ungated;
            spec.shape.relu2_clamp = frozen::kActClampScale;
            spec.shape.down_f32_rows = true;
            spec.shape.fast_dot = true;
            spec.topk = t.top_k;
            spec.experts_per_layer = t.num_experts;
            spec.ungated_act = &SeamFlashClampedRelu2;
            spec.weighted_sum = nullptr;
            spec.weighted_sum_f32 = &SeamFlashWeightedSumF32;
            std::string herr;
            if (cpu::moe::InitHybridContext(&s.hybrid, plan.cpu_threads_default,
                                            t.top_k, spec, &herr))
            {
                s.hybrid_spec = spec;
                cpu::moe::SetHybridCpuBudget(s.hybrid, -1);
                cpu::moe::SetHybridMode(s.hybrid,
                                        mode == hybrid::Mode::kAllGpu,
                                        mode == hybrid::Mode::kAllCpu);
                log::info(absl::StrFormat(
                    "[mistral-flash] hybrid routed-expert backend on: %d threads, "
                    "mode %s",
                    plan.cpu_threads_default, hybrid::ModeName(mode)));
            }
            else
            {
                log::warn("[mistral-flash] hybrid backend unavailable: " + herr);
            }
        }
        else
        {
            const char *reason = "off";
            if (!plan.cpu_avx512_expert_gemv)
                reason = "host has no AVX-512 expert path";
            else if (mode == hybrid::Mode::kOff)
                reason = "LSX_CPU_MOE=off";
            else if (mode == hybrid::Mode::kAllGpu)
                reason = "LSX_CPU_MOE=all-gpu";
            else if (!pinned_store)
                reason = "host expert store is not pinned";
            log::info(absl::StrFormat(
                "[mistral-flash] hybrid routed-expert backend off (%s)", reason));
        }
    }
    return cudaSuccess;
}

cudaError_t MistralFlashDecodeStep(FlashPinnedWeights &pw, FlashSession &s,
                                  int token_id, int pos, cudaStream_t stream,
                                  std::string &error)
{
    const FlashTopology &t = pw.top;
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

    FLASH_TRY(LaunchFlashEmbed(pw.embed.data, token_id, s.d_streams, H,
                             t.residual_streams, stream),
             "embed");

    int gdp_i = 0, full_i = 0;
    for (int l = 0; l < t.layers; ++l)
    {
        const FlashLayerWeights &lw = pw.layers[static_cast<size_t>(l)];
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
        FLASH_TRY(LaunchFlashWideReadNorm(
                     s.d_streams, lw.attn_read_logit, lw.attention_norm, H,
                     t.residual_streams, eps, full ? (void *)s.d_norm
                                                   : (void *)s.d_bf16,
                     full ? 0 : 2, stream),
                 "attn read norm");

        // MoE shortcut read + router + latent down-projection happen BEFORE
        // the attention write, from the same pre-attention residual streams.
        if (moe)
        {
            FLASH_TRY(LaunchFlashWideReadNorm(
                         s.d_streams, lw.shortcut_read_logit,
                         lw.shortcut_norm, H, t.residual_streams, eps,
                         s.d_shortcut_bf16, 2, stream),
                     "shortcut read norm");
            FLASH_TRY(LaunchFlashBf16Gemv(
                         lw.router_gate.data, s.d_shortcut_bf16,
                         E + t.routed_latent, H, s.d_router_scratch, 0,
                         stream),
                     "router gate + down gemv");
            FLASH_TRY(LaunchFlashRouterSelect(
                         s.d_router_scratch, lw.router_biases, E, K,
                         static_cast<float>(t.routed_scale),
                         t.router_bias_logit, s.d_router_ids,
                         s.d_router_coeff, stream),
                     "router select");
            // The latent expert input (f16 cast of the shortcut's down
            // projection) is queued before attention so both placements can
            // rely on it: the device path stages it to the expert slots, the
            // host path copies it to pinned memory with the router ids. Mark
            // the selection done AFTER the cast: the side-stream D2H copies wait
            // on this event and must not overtake the cast kernel.
            FLASH_TRY(LaunchFlashCastF32ToF16(s.d_router_scratch + E,
                                            t.routed_latent, s.d_latent_f16,
                                            stream),
                     "latent cast");
            FLASH_TRY(cudaEventRecord(s.router_sel_done, stream),
                     "router select event");
        }

        // ── attention mixer ──────────────────────────────────────────────
        if (!full)
        {
            // One packed GEMV over [wq|wk|wv|wo_gate|w_decay|w_beta].
            const int gdp_rows = qdim + kdim + vdim + odim + t.gdp_heads +
                                 t.gdp_heads * t.gdp_householder;
            FLASH_TRY(LaunchFlashBf16Gemv(lw.gdp_wq.data, s.d_bf16, gdp_rows, H,
                                        s.d_conv_raw_bf16, 2, stream),
                     "gdp qkv gate gemv");
            __nv_bfloat16 *qraw = s.d_conv_raw_bf16;
            __nv_bfloat16 *kraw = qraw + qdim;
            __nv_bfloat16 *vraw = kraw + kdim;
            __nv_bfloat16 *gatep = vraw + vdim;
            __nv_bfloat16 *decayp = gatep + odim;
            __nv_bfloat16 *betap = decayp + t.gdp_heads;
            FLASH_TRY(LaunchFlashGdpConvUpdate(
                         qraw, kraw, vraw, lw.gdp_q_conv.data,
                         lw.gdp_k_conv.data, lw.gdp_v_conv.data, qdim, kdim,
                         vdim, conv_state_layer, s.d_conv_out_bf16, stream),
                     "gdp conv");
            FLASH_TRY(LaunchFlashGdpRecurrence(
                         s.d_conv_out_bf16, decayp, betap, lw.gdp_a_log,
                         lw.gdp_dt_bias, t.gdp_heads, t.gdp_k_head,
                         t.gdp_v_head, t.gdp_householder, 1e-6f,
                         1.0f / sqrtf(static_cast<float>(t.gdp_k_head)),
                         static_cast<float>(t.gdp_decay_lower_bound),
                         gdp_state_layer, s.d_gdp_o_bf16, stream),
                     "gdp recurrence");
            FLASH_TRY(LaunchFlashGdpONorm(s.d_gdp_o_bf16, gatep, lw.gdp_o_norm,
                                        t.gdp_heads, t.gdp_v_head, eps,
                                        s.d_gdp_onorm_bf16, stream),
                     "gdp o_norm");
            FLASH_TRY(LaunchFlashBf16Gemv(lw.gdp_wo.data, s.d_gdp_onorm_bf16, H,
                                        odim, s.d_update, 0, stream),
                     "gdp wo");
        }
        else
        {
            FLASH_TRY(LaunchFlashCastF32ToF16(s.d_norm, H, s.d_f16, stream),
                     "full input cast");
            FLASH_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                         stream, s.d_f16, lw.full_wq.d_packed,
                         lw.full_wq.d_scales, lw.full_wq.global_scale,
                         s.d_full_q_f32, H, full_q, false),
                     "full wq");
            FLASH_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                         stream, s.d_f16, lw.full_wk.d_packed,
                         lw.full_wk.d_scales, lw.full_wk.global_scale,
                         s.d_full_k_f32, H, full_kv, false),
                     "full wk");
            FLASH_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                         stream, s.d_f16, lw.full_wv.d_packed,
                         lw.full_wv.d_scales, lw.full_wv.global_scale,
                         s.d_full_v_f32, H, full_kv, false),
                     "full wv");

            // Indexer: k path always, q path only when the context spills past
            // the top-k window.
            FLASH_TRY(LaunchFlashCastF32ToBf16(s.d_norm, H, s.d_bf16, stream),
                     "indexer input cast");
            FLASH_TRY(LaunchFlashBf16Gemv(
                         lw.indexer_wk.data, s.d_bf16,
                         idx_dim + t.index_heads, H, s.d_idx_k_f32, 0,
                         stream),
                     "indexer wk + weights gemv");
            FLASH_TRY(LaunchFlashIndexerKWrite(
                         s.d_idx_k_f32, lw.indexer_k_norm_w,
                         lw.indexer_k_norm_b, idx_dim, 1e-6f, 1e-10f,
                         idx_k_cache_layer, pos, stream),
                     "indexer k write");
            const int n_tokens = pos + 1;
            int n_sel = n_tokens;
            if (n_tokens <= t.index_topk)
            {
                FLASH_TRY(LaunchFlashFillIndices(s.d_topk_indices, n_tokens,
                                               t.index_topk, stream),
                         "fill indices");
            }
            else
            {
                FLASH_TRY(LaunchFlashLayerNormF32(s.d_norm,
                                                lw.indexer_q_norm_w,
                                                lw.indexer_q_norm_b, H, 1e-6f,
                                                s.d_idx_qin_f32, stream),
                         "indexer q_input_norm");
                FLASH_TRY(LaunchFlashCastF32ToF16(s.d_idx_qin_f32, H, s.d_f16,
                                                stream),
                         "indexer q input cast");
                FLASH_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                             stream, s.d_f16, lw.indexer_wq_b.d_packed,
                             lw.indexer_wq_b.d_scales,
                             lw.indexer_wq_b.global_scale, s.d_idx_q_f32, H,
                             idx_q, false),
                         "indexer wq_b");
                FLASH_TRY(LaunchFlashIndexerQPrep(
                             s.d_idx_q_f32, s.d_idx_weights, t.index_heads,
                             idx_dim, idx_weight_scale, 1e-10f, s.d_idx_qdeq,
                             s.d_idx_wscaled, stream),
                         "indexer q prep");
                FLASH_TRY(LaunchFlashIndexerScores(
                             s.d_idx_qdeq, s.d_idx_wscaled, idx_k_cache_layer,
                             n_tokens, t.index_heads, idx_dim,
                             s.d_idx_scores, stream),
                         "indexer scores");
                std::vector<float> hscores(static_cast<size_t>(n_tokens));
                FLASH_TRY(cudaMemcpyAsync(
                             hscores.data(), s.d_idx_scores,
                             static_cast<size_t>(n_tokens) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream),
                         "indexer scores copy");
                FLASH_TRY(cudaStreamSynchronize(stream), "indexer sync");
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
                FLASH_TRY(cudaMemcpyAsync(
                             s.d_topk_indices, order.data(),
                             static_cast<size_t>(topk) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream),
                         "topk indices copy");
                n_sel = topk;
            }

            FLASH_TRY(LaunchFlashCastF32ToF16(s.d_full_k_f32, full_kv, s.d_f16,
                                            stream),
                     "k cast");
            FLASH_TRY(LaunchFlashCastF32ToF16(s.d_full_v_f32, full_kv,
                                            s.d_f16_v, stream),
                     "v cast");
            FLASH_TRY(LaunchFlashKvWrite(s.d_f16, s.d_f16_v, t.head_dim,
                                       kv_group, k_cache_layer, v_cache_layer,
                                       pos, stream),
                     "kv write");
            FLASH_TRY(LaunchFlashCastF32ToF16(s.d_full_q_f32, full_q, s.d_f16,
                                            stream),
                     "q cast");
            FLASH_TRY(LaunchFlashSparseMqa(
                         s.d_f16, k_cache_layer, v_cache_layer,
                         s.d_topk_indices, n_sel, t.heads, t.head_dim,
                         full_scale, s.d_mqa_logits, s.d_attn_out, stream),
                     "sparse mqa");
            FLASH_TRY(LaunchFlashCastF32ToF16(s.d_attn_out, full_q, s.d_f16,
                                            stream),
                     "attn out cast");
            FLASH_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                         stream, s.d_f16, lw.full_wo.d_packed,
                         lw.full_wo.d_scales, lw.full_wo.global_scale,
                         s.d_update, full_q, H, false),
                     "full wo");
        }

        // ── attention write into residual streams ────────────────────────
        FLASH_TRY(LaunchFlashWideWrite(
                     s.d_streams, s.d_update, lw.attn_write_logit,
                     lw.attn_retention_logit, H, t.residual_streams,
                     max_forget, stream),
                 "attn write");

        if (lw.has_ffn)
        {
            FLASH_TRY(LaunchFlashWideReadNorm(
                         s.d_streams, lw.ffn_read_logit, lw.ffn_norm, H,
                         t.residual_streams, eps, s.d_f16, 1, stream),
                     "ffn read norm");
            if (dense_ffn)
            {
                FLASH_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                             stream, s.d_f16, lw.dense_w1.d_packed,
                             lw.dense_w1.d_scales, lw.dense_w1.global_scale,
                             s.d_mlp_h_f32, H, t.dense_inter, false),
                         "dense w1");
                FLASH_TRY(LaunchFlashCastF32ToF16(s.d_mlp_h_f32, t.dense_inter,
                                                s.d_mlp_h_f16, stream),
                         "dense h cast");
                FLASH_TRY(LaunchFlashClampedRelu2Half(
                             s.d_mlp_h_f16, t.dense_inter, clamp_scale,
                             stream),
                         "dense relu2");
                FLASH_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                             stream, s.d_mlp_h_f16, lw.dense_w2.d_packed,
                             lw.dense_w2.d_scales, lw.dense_w2.global_scale,
                             s.d_update, t.dense_inter, H, false),
                         "dense w2");
            }
            else if (moe)
            {
                // Shared expert (ffn_norm above already wrote s.d_f16).
                FLASH_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                             stream, s.d_f16, lw.shared_w1.d_packed,
                             lw.shared_w1.d_scales, lw.shared_w1.global_scale,
                             s.d_mlp_h_f32, H, t.shared_inter, false),
                         "shared w1");
                FLASH_TRY(LaunchFlashCastF32ToF16(s.d_mlp_h_f32, t.shared_inter,
                                                s.d_mlp_h_f16, stream),
                         "shared h cast");
                FLASH_TRY(LaunchFlashClampedRelu2Half(
                             s.d_mlp_h_f16, t.shared_inter, clamp_scale,
                             stream),
                         "shared relu2");
                FLASH_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVF32(
                             stream, s.d_mlp_h_f16, lw.shared_w2.d_packed,
                             lw.shared_w2.d_scales, lw.shared_w2.global_scale,
                             s.d_update, t.shared_inter, H, false),
                         "shared w2");

                if (s.hybrid != nullptr)
                {
                    // Host-CPU routed experts (neutral hybrid seam). The router
                    // ids, coefficients and latent f16 input are staged to pinned
                    // host memory on the side stream; waiting on that event is
                    // cheap because the router kernels were queued BEFORE this
                    // layer's attention/shared kernels. The seam then resolves
                    // placement, queues any device-resident hit subset, and folds
                    // the CPU subset while the compute stream still executes the
                    // attention/shared kernels queued above (the prepared
                    // handoff skips the seam's own stream drain).
                    FLASH_TRY(
                        cudaStreamWaitEvent(s.copy_stream, s.router_sel_done, 0),
                        "router select wait");
                    FLASH_TRY(cudaMemcpyAsync(s.h_router_ids, s.d_router_ids,
                                              static_cast<size_t>(K) *
                                                  sizeof(int32_t),
                                              cudaMemcpyDeviceToHost,
                                              s.copy_stream),
                              "router ids copy");
                    FLASH_TRY(cudaMemcpyAsync(s.h_router_coeff,
                                              s.d_router_coeff,
                                              static_cast<size_t>(K) *
                                                  sizeof(float),
                                              cudaMemcpyDeviceToHost,
                                              s.copy_stream),
                              "router coeff copy");
                    FLASH_TRY(cudaMemcpyAsync(
                                  s.h_latent_f16, s.d_latent_f16,
                                  static_cast<size_t>(t.routed_latent) *
                                      sizeof(__half),
                                  cudaMemcpyDeviceToHost, s.copy_stream),
                              "latent handoff copy");
                    FLASH_TRY(cudaEventRecord(s.router_done, s.copy_stream),
                              "router handoff event");
                    FLASH_TRY(cudaEventSynchronize(s.router_done),
                              "router handoff wait");
                    cpu::moe::RoutedMoeHandoff handoff{s.h_router_ids,
                                                       s.h_router_coeff,
                                                       s.h_latent_f16};
                    FlashPlacementCtx rctx{&pw};
                    FLASH_TRY(cpu::moe::RunRoutedMoeHybrid(
                                  s.hybrid, stream, l, s.hybrid_spec,
                                  s.d_router_ids, s.d_router_coeff,
                                  s.d_latent_f16, s.d_routed_acc,
                                  &FlashResolvePlacement, &rctx, nullptr,
                                  &handoff),
                              "hybrid routed moe");
                }
                else
                {
                // Routed experts: stage each selected expert into the device
                // slot cache, then run up -> clamped relu2 -> down as batched
                // GEMVs (up to 16 experts per launch, kernel parity with the
                // single call) and one coefficient-weighted sum. The old loop
                // issued five launches per expert (50 per layer, 1400 per
                // token) and blocked the host on a pageable D2H + stream sync.
                FLASH_TRY(cudaStreamWaitEvent(s.copy_stream, s.router_sel_done,
                                             0),
                         "router select wait");
                FLASH_TRY(cudaMemcpyAsync(s.h_router_ids, s.d_router_ids,
                                         static_cast<size_t>(K) *
                                             sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, s.copy_stream),
                         "router ids copy");
                FLASH_TRY(cudaMemcpyAsync(s.h_router_coeff, s.d_router_coeff,
                                         static_cast<size_t>(K) *
                                             sizeof(float),
                                         cudaMemcpyDeviceToHost, s.copy_stream),
                         "router coeff copy");
                FLASH_TRY(cudaEventRecord(s.router_done, s.copy_stream),
                         "router event");
                FLASH_TRY(cudaEventSynchronize(s.router_done), "router wait");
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
                    const int slot = EnsureMistralFlashExpertResident(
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
                    FLASH_TRY(cudaEventRecord(s.copy_done, s.copy_stream),
                             "expert copy event");
                    FLASH_TRY(cudaStreamWaitEvent(stream, s.copy_done, 0),
                             "expert copy wait");
                }
                if (m > 0)
                {
                    for (int off = 0; off < m; off += 16)
                    {
                        const int cnt = std::min(16, m - off);
                        FLASH_TRY(lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                                     stream, s.d_latent_f16, up_p + off,
                                     up_s + off, gs_up + off, cnt, 0,
                                     s.d_exp_up_f16 +
                                         static_cast<size_t>(off) *
                                             t.moe_inter,
                                     t.routed_latent, t.moe_inter, false),
                                 "expert up batch");
                    }
                    FLASH_TRY(LaunchFlashClampedRelu2Half(
                                 s.d_exp_up_f16,
                                 static_cast<int64_t>(m) * t.moe_inter,
                                 clamp_scale, stream),
                             "expert relu2");
                    for (int off = 0; off < m; off += 16)
                    {
                        const int cnt = std::min(16, m - off);
                        FLASH_TRY(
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
                        FLASH_TRY(cudaMemcpyAsync(
                                     s.d_router_scratch, s.h_router_coeff,
                                     static_cast<size_t>(m) * sizeof(float),
                                     cudaMemcpyHostToDevice, stream),
                                 "expert coeff copy");
                        d_coeff = s.d_router_scratch;
                    }
                    FLASH_TRY(LaunchFlashWeightedSumF32(
                                 s.d_routed_acc, s.d_exp_out_f32, d_coeff, m,
                                 t.routed_latent, stream),
                             "expert weighted sum");
                }
                else
                {
                    FLASH_TRY(cudaMemsetAsync(
                                 s.d_routed_acc, 0,
                                 static_cast<size_t>(t.routed_latent) *
                                     sizeof(float),
                                 stream),
                             "routed acc zero");
                }
                } // end device-placement branch
                FLASH_TRY(LaunchFlashRmsNormF32(s.d_routed_acc, lw.routed_norm,
                                              t.routed_latent, eps,
                                              s.d_routed_norm_f32, stream),
                         "routed norm");
                FLASH_TRY(LaunchFlashCastF32ToBf16(s.d_routed_norm_f32,
                                                 t.routed_latent,
                                                 s.d_routed_norm_bf16, stream),
                         "routed norm cast");
                FLASH_TRY(LaunchFlashBf16Gemv(
                             lw.routed_up.data, s.d_routed_norm_bf16, H,
                             t.routed_latent, s.d_aux_f32, 0, stream),
                         "routed up proj");
                FLASH_TRY(LaunchFlashAccumScaledF32(s.d_update, s.d_aux_f32,
                                                  1.0f, H, stream),
                         "routed add");
            }
            FLASH_TRY(LaunchFlashWideWrite(
                         s.d_streams, s.d_update, lw.ffn_write_logit,
                         lw.ffn_retention_logit, H, t.residual_streams,
                         max_forget, stream),
                     "ffn write");
        }
        if (full) ++full_i;
        else ++gdp_i;
    }

    // Final readout + norm + lm_head.
    FLASH_TRY(LaunchFlashWideReadNorm(s.d_streams, pw.final_read_logit,
                                    pw.final_norm, H, t.residual_streams,
                                    eps, s.d_bf16, 2, stream),
             "final read norm");
    FLASH_TRY(LaunchFlashBf16Gemv(pw.head.data, s.d_bf16, t.vocab, H,
                                s.d_logits, 0, stream),
             "lm head");
    return cudaSuccess;
}

cudaError_t RunMistralFlashGeneration(FlashPinnedWeights &pw, FlashSession &s,
                                     const FlashGenRequest &req,
                                     sample::ISampler &sampler,
                                     cudaStream_t stream, FlashGenOutput &out)
{
    out = FlashGenOutput{};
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
        e = MistralFlashDecodeStep(pw, s, cur, pos, stream, err);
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

} // namespace mistral_flash
} // namespace lsxcommon

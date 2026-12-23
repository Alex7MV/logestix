#include "zonos_moe_inference_pipeline.h"

#include "zonos_moe_kernels.h"
#include "lsxcommon/lsx_attn_inference.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_moe_inference.h"
#include "lsxcommon/sampling.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace lsxcommon::zonos {
namespace {

template <typename T>
struct DevBuf {
    T *p = nullptr;
    DevBuf() = default;
    explicit DevBuf(size_t n) { alloc(n); }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    bool alloc(size_t n) {
        if (n == 0) n = 1;
        return cudaMalloc(reinterpret_cast<void **>(&p),
                          n * sizeof(T)) == cudaSuccess;
    }
};

struct GdnState {
    DevBuf<__half> qkv;   // [4, S]
    DevBuf<float> state;  // [nv*vd*kd]
};

bool IsEos(int32_t id)
{
    return id == frozen::kEosId || id == frozen::kChatEndId;
}

} // namespace

ZonosGenerationResult RunZonosGeneration(ZonosWeights &w,
                                         const ModelRequest &req,
                                         sample::ISampler &sampler,
                                         cudaStream_t stream)
{
    ZonosGenerationResult result;
    result.resident_bytes = w.resident_bytes;
    const auto &cfg = w.cfg;
    const int D = cfg.hidden;
    const int NH = cfg.num_heads;
    const int NKV = cfg.num_kv_heads;
    const int HD = cfg.head_dim;
    const int R = cfg.moe_latent_dim;
    const int E = cfg.moe_experts;
    const int K = cfg.moe_topk;
    const int I = cfg.moe_expert_hidden;
    const int VD = cfg.gdn_value_dim;
    const int KD = cfg.gdn_inner_dim;
    const int S = 2 * KD + VD;
    const int nv = cfg.gdn_v_heads;
    const int V = cfg.text_vocab;

    if (req.input_ids.empty()) {
        result.error_msg = "empty prompt";
        return result;
    }
    if (req.max_gen_tokens < 0) {
        result.error_msg = "negative max_gen_tokens";
        return result;
    }
    const int prompt_len = static_cast<int>(req.input_ids.size());
    const int max_gen = req.max_gen_tokens;
    const int max_total = prompt_len + max_gen + 1;
    if (max_total > cfg.max_seq_len) {
        result.error_msg = "prompt + generation exceeds max_seqlen";
        return result;
    }

    GenerationStream gs{&req.token_callback, req.abort_flag};
    if (gs.Aborted()) {
        result.ok = true;
        return result;
    }

    // Full-attention KV cache (pos-major, one [max_total][NKV*HD] slab per
    // full-attention layer). GDN state is separate below.
    attn::KvCache kv;
    attn::KvGeometry kvg;
    kvg.num_full_layers = cfg.num_layers / 4;
    // The neutral allocator requires a valid linear slice even though this
    // pipeline keeps GDN state in its own per-layer buffers. Use the smallest
    // legal geometry so the unused qkv/col allocation stays negligible.
    kvg.num_linear_layers = 1;
    kvg.num_key_value_heads = NKV;
    kvg.head_dim = HD;
    kvg.linear_num_key_heads = 1;
    kvg.linear_key_head_dim = 1;
    kvg.linear_num_value_heads = 1;
    kvg.linear_value_head_dim = 1;
    if (kv.Allocate(kvg, max_total, stream) != cudaSuccess) {
        result.error_msg = "KV cache allocation failed";
        return result;
    }

    std::vector<GdnState> gdn(static_cast<size_t>(cfg.num_layers));
    std::vector<int> gdn_index(cfg.num_layers, -1), full_index(cfg.num_layers, -1);
    int ng = 0, nf = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (cfg.is_gdn(l)) {
            gdn_index[l] = ng++;
            if (!gdn[l].qkv.alloc(static_cast<size_t>(4) * S) ||
                !gdn[l].state.alloc(static_cast<size_t>(nv) * HD * HD)) {
                result.error_msg = "GDN state allocation failed";
                return result;
            }
            cudaMemsetAsync(gdn[l].qkv.p, 0, 4 * S * sizeof(__half), stream);
            cudaMemsetAsync(gdn[l].state.p, 0,
                            static_cast<size_t>(nv) * HD * HD * sizeof(float),
                            stream);
        } else {
            full_index[l] = nf++;
        }
    }

    DevBuf<__half> x(D), h(D), a_in(D), f_in(D), attn_out(D), hidden(D);
    DevBuf<float> bank(static_cast<size_t>(cfg.attnres_blocks) * D);
    DevBuf<float> rstd(1);
    DevBuf<__half> d_z(VD), d_ab(2 * nv), d_conv(S), d_core(VD), d_gated(VD);
    DevBuf<float> d_g(nv), d_beta(nv);
    DevBuf<__half> d_qc(static_cast<size_t>(NH) * HD * 2);
    DevBuf<__half> d_q(static_cast<size_t>(NH) * HD);
    DevBuf<__half> d_gate(static_cast<size_t>(NH) * HD);
    DevBuf<__half> d_attn(static_cast<size_t>(NH) * HD);
    DevBuf<__half> d_cos(HD), d_sin(HD);
    DevBuf<int32_t> d_pos(1), d_token(1);
    DevBuf<__half> d_mlp_scratch(static_cast<size_t>(2) * cfg.dense_ffn_hidden);
    DevBuf<__half> raw_latent(R), router_logits(E), expert_out(R);
    DevBuf<float> d_acc(R);
    DevBuf<__half> d_yg(static_cast<size_t>(2) * I), d_yu(I), d_y2(R);
    DevBuf<moe::MoERoutedSlot> d_slots(K);
    DevBuf<float> d_logits(V);
    DevBuf<int32_t> d_argmax(1);
    DevBuf<__half> qkv_shift(static_cast<size_t>(3) * S);
    if (!x.p || !h.p || !a_in.p || !f_in.p || !attn_out.p || !hidden.p ||
        !bank.p || !rstd.p || !d_z.p || !d_ab.p || !d_conv.p || !d_core.p ||
        !d_gated.p || !d_g.p || !d_beta.p || !d_qc.p || !d_q.p || !d_gate.p ||
        !d_attn.p || !d_cos.p || !d_sin.p || !d_pos.p || !d_token.p ||
        !d_mlp_scratch.p || !raw_latent.p || !router_logits.p ||
        !expert_out.p || !d_acc.p || !d_yg.p || !d_yu.p || !d_y2.p ||
        !d_slots.p || !d_logits.p || !d_argmax.p || !qkv_shift.p) {
        result.error_msg = "scratch allocation failed";
        return result;
    }

    attn::AttnGeometry geo;
    geo.hidden_size = D;
    geo.intermediate_size = cfg.dense_ffn_hidden;
    geo.vocab_size = V;
    geo.num_attention_heads = NH;
    geo.num_key_value_heads = NKV;
    geo.head_dim = HD;
    geo.linear_num_key_heads = cfg.gdn_qk_heads;
    geo.linear_num_value_heads = cfg.gdn_v_heads;
    geo.linear_key_head_dim = cfg.gdn_head_dim;
    geo.linear_value_head_dim = cfg.gdn_head_dim;
    geo.rms_norm_eps = cfg.norm_eps;
    geo.qk_rms_norm_eps = cfg.qk_norm_eps;
    geo.linear_rms_norm_eps = cfg.norm_eps;
    geo.linear_output_scale = 1.0 / std::sqrt(static_cast<double>(HD));
    geo.partial_rotary_factor = 1.0;
    geo.rope_theta = cfg.rope_theta;
    const float attnres_eps =
        cfg.norm_eps * frozen::kResidualScale * frozen::kResidualScale;

    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed_ms = [&](const std::chrono::steady_clock::time_point &t) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t)
            .count();
    };

    std::vector<int32_t> tokens;
    tokens.reserve(max_gen);
    std::vector<float> final_logits;
    bool have_logits = false;
    bool aborted = false;

    auto forward = [&](int32_t token_id, int pos,
                       bool want_logits) -> bool {
        if (cudaMemcpyAsync(d_token.p, &token_id, sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return false;
        if (cudaMemcpyAsync(d_pos.p, &pos, sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return false;
        ZonosEmbedNorm(stream, d_token.p, cfg.audio_pad, w.d_emb_audio0,
                       w.d_emb_audio1, w.d_emb_text, x.p, 1, D, cfg.norm_eps,
                       frozen::kResidualScale);
        cudaMemsetAsync(bank.p, 0,
                        static_cast<size_t>(cfg.attnres_blocks) * D *
                            sizeof(float),
                        stream);
        int fi = 0;
        for (int l = 0; l < cfg.num_layers; ++l) {
            auto &lw = w.layers[l];
            const bool boundary = (l % cfg.attnres_layers_per_block) == 0;
            if (boundary) {
                ZonosAttnResStore(stream, x.p, bank.p,
                                  l / cfg.attnres_layers_per_block, 1,
                                  cfg.attnres_blocks, D);
            }
            const int before_attn = boundary ? (l / cfg.attnres_layers_per_block)
                                             : (l / cfg.attnres_layers_per_block + 1);
            ZonosAttnResMix(stream, x.p, bank.p, w.d_queries, 2 * l,
                            before_attn, cfg.attnres_blocks, lw.d_attn_res_attn_norm,
                            a_in.p, nullptr, 1, D, attnres_eps,
                            cfg.norm_eps);
            if (lw.is_gdn) {
                const cudaError_t e = qwen::RunAttnLinearAttention(
                    stream, lw.attn, geo, 1, a_in.p, attn_out.p, gdn[l].qkv.p,
                    d_z.p, d_ab.p, d_g.p, d_beta.p, d_conv.p, d_core.p,
                    d_gated.p, 3, gdn[l].state.p);
                if (e != cudaSuccess) return false;
                // Keep the last three pre-conv rows in [0..2], current in [3].
                cudaMemcpyAsync(qkv_shift.p, gdn[l].qkv.p + S,
                                static_cast<size_t>(3) * S * sizeof(__half),
                                cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(gdn[l].qkv.p, qkv_shift.p,
                                static_cast<size_t>(3) * S * sizeof(__half),
                                cudaMemcpyDeviceToDevice, stream);
            } else {
                __half *k_base =
                    kv.d_kv_k + static_cast<int64_t>(fi) * max_total * NKV * HD;
                __half *v_base =
                    kv.d_kv_v + static_cast<int64_t>(fi) * max_total * NKV * HD;
                const cudaError_t e = qwen::RunAttnFullAttention(
                    stream, lw.attn, geo, 1, a_in.p, attn_out.p, d_qc.p, d_q.p,
                    d_gate.p, k_base, v_base, d_attn.p, d_cos.p, d_sin.p,
                    d_pos.p, pos);
                if (e != cudaSuccess) return false;
                ++fi;
            }
            if (boundary) {
                cudaMemcpyAsync(h.p, attn_out.p, D * sizeof(__half),
                                cudaMemcpyDeviceToDevice, stream);
            } else {
                cudaMemcpyAsync(h.p, x.p, D * sizeof(__half),
                                cudaMemcpyDeviceToDevice, stream);
                ZonosAddInPlace(stream, h.p, attn_out.p, D);
            }
            ZonosAttnResMix(stream, h.p, bank.p, w.d_queries, 2 * l + 1,
                            l / cfg.attnres_layers_per_block + 1,
                            cfg.attnres_blocks, lw.d_attn_res_ffn_norm, f_in.p,
                            rstd.p, 1, D, attnres_eps,
                            cfg.norm_eps);
            if (lw.is_moe) {
                cudaError_t e = lsx_nvfp4::RunLsxNvfp4Gemm(
                    stream, f_in.p, lw.latent_down.d_packed,
                    lw.latent_down.d_scales, lw.latent_down.global_scale,
                    raw_latent.p, 1, D, R, false);
                if (e != cudaSuccess) return false;
                e = lsx_nvfp4::RunLsxNvfp4Gemm(
                    stream, f_in.p, lw.router.d_packed, lw.router.d_scales,
                    lw.router.global_scale, router_logits.p, 1, D, E, false);
                if (e != cudaSuccess) return false;
                ZonosRouterSelect(stream, router_logits.p, rstd.p,
                                  lw.d_router_bias, d_slots.p, 1, E, K);
                moe::MoERoutedSlot h_slots[16];
                if (cudaMemcpyAsync(h_slots, d_slots.p, K * sizeof(h_slots[0]),
                                    cudaMemcpyDeviceToHost, stream) !=
                    cudaSuccess)
                    return false;
                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                cudaMemsetAsync(d_acc.p, 0, R * sizeof(float), stream);
                std::string moe_error;
                e = moe::RunMoERoutedFFN(
                    stream, w.experts, w.expert_cache, l, h_slots, K,
                    raw_latent.p, R, I, d_acc.p, d_yg.p, d_yu.p, d_y2.p,
                    moe_error);
                if (e != cudaSuccess) return false;
                e = moe::RunMoEAccToFp16(stream, d_acc.p, expert_out.p, R);
                if (e != cudaSuccess) return false;
                e = lsx_nvfp4::RunLsxNvfp4Gemm(
                    stream, expert_out.p, lw.latent_up.d_packed,
                    lw.latent_up.d_scales, lw.latent_up.global_scale, h.p, 1,
                    R, D, true);
                if (e != cudaSuccess) return false;
                cudaMemcpyAsync(x.p, h.p, D * sizeof(__half),
                                cudaMemcpyDeviceToDevice, stream);
            } else {
                const cudaError_t e = qwen::RunAttnFusedMLP(
                    stream, lw.attn, geo, 1, f_in.p, h.p, d_mlp_scratch.p);
                if (e != cudaSuccess) return false;
                cudaMemcpyAsync(x.p, h.p, D * sizeof(__half),
                                cudaMemcpyDeviceToDevice, stream);
            }
        }
        if (want_logits) {
            ZonosAttnResMix(stream, x.p, bank.p, w.d_queries,
                            2 * cfg.num_layers, cfg.attnres_blocks,
                            cfg.attnres_blocks, w.d_out_norm, hidden.p, nullptr,
                            1, D, attnres_eps,
                            cfg.norm_eps);
            ZonosTextHead(stream, hidden.p, w.d_head_text, d_logits.p, 1, V,
                          D, cfg.logit_softcap);
            ZonosArgmax(stream, d_logits.p, V, d_argmax.p);
            have_logits = true;
        }
        return true;
    };

    // Prefill (token-by-token; the lifecycle prompt is short).
    for (int i = 0; i < prompt_len; ++i) {
        if (gs.Aborted()) {
            aborted = true;
            break;
        }
        if (!forward(req.input_ids[i], i, i == prompt_len - 1)) {
            result.error_msg = "prefill forward failed";
            return result;
        }
    }

    if (!aborted && have_logits) {
        for (int step = 0; step < max_gen; ++step) {
            if (gs.Aborted()) {
                aborted = true;
                break;
            }
            int32_t token = -1;
            if (sampler.IsGreedy()) {
                if (cudaMemcpyAsync(&token, d_argmax.p, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream) !=
                    cudaSuccess)
                    return result;
                if (cudaStreamSynchronize(stream) != cudaSuccess) return result;
            } else {
                float maxv = 0.0f;
                if (sample::SampleToHost(stream, sampler, d_logits.p, V,
                                         sample::LogitType::kF32, &token,
                                         &maxv) != cudaSuccess)
                    return result;
            }
            if (token < 0 || token >= V) {
                result.error_msg = "sampled token out of range";
                return result;
            }
            if (tokens.empty()) {
                result.first_token = token;
                result.ttft_ms = elapsed_ms(t_start);
            }
            tokens.push_back(token);
            gs.Emit(static_cast<uint32_t>(token),
                    static_cast<uint32_t>(step));
            const bool last = (step + 1 == max_gen);
            const bool stop = !req.ignore_eos && IsEos(token);
            if (last || stop) {
                final_logits.resize(V);
                if (cudaMemcpyAsync(final_logits.data(), d_logits.p,
                                    static_cast<size_t>(V) * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream) !=
                    cudaSuccess)
                    return result;
                if (cudaStreamSynchronize(stream) != cudaSuccess) return result;
                if (stop) result.eos_terminated = true;
                break;
            }
            if (!forward(token, prompt_len + step, true)) {
                result.error_msg = "decode forward failed";
                return result;
            }
        }
    }

    result.total_ms = elapsed_ms(t_start);
    result.tokens = std::move(tokens);
    result.final_logits = std::move(final_logits);
    result.ok = true;
    return result;
}
} // namespace lsxcommon::zonos

#include "zonos_moe_load.h"

#include "lsxcommon/schema.h"
#include "lsxcommon/log.h"

#include <simdjson.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace lsxcommon::zonos {
namespace {

namespace fs = std::filesystem;

int64_t JsonInt(simdjson::dom::object obj, const char *key, int64_t fallback)
{
    int64_t v = fallback;
    if (obj[key].get_int64().get(v) == simdjson::SUCCESS) return v;
    return fallback;
}

double JsonDouble(simdjson::dom::object obj, const char *key, double fallback)
{
    double v = fallback;
    if (obj[key].get_double().get(v) == simdjson::SUCCESS) return v;
    return fallback;
}

bool JsonBool(simdjson::dom::object obj, const char *key, bool fallback)
{
    bool v = fallback;
    if (obj[key].get_bool().get(v) == simdjson::SUCCESS) return v;
    return fallback;
}

void *UploadBytes(const void *src, size_t bytes)
{
    if (bytes == 0) return nullptr;
    void *p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    if (cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(p);
        return nullptr;
    }
    return p;
}

bool UploadNvfp4(const DenseNvfp4View &v, lsx_nvfp4::LsxNvfp4Weight &w)
{
    if (v.rank != 2) return false;
    w.rows = static_cast<int>(v.shape[0]);
    w.cols = static_cast<int>(v.shape[1]);
    w.global_scale = v.global_scale;
    w.packed_bytes = v.packed_bytes;
    w.scale_bytes = v.scale_bytes;
    w.d_packed = static_cast<const uint8_t *>(UploadBytes(v.packed,
                                                          v.packed_bytes));
    w.d_scales = static_cast<const uint8_t *>(UploadBytes(v.scales,
                                                          v.scale_bytes));
    return w.d_packed != nullptr && w.d_scales != nullptr;
}

std::vector<__half> ToHalf(const TensorView &v)
{
    const size_t n = static_cast<size_t>(v.bytes) /
                     (v.dtype == "F32" ? 4 : 2);
    std::vector<__half> out(n);
    if (v.dtype == "F32") {
        const float *src = reinterpret_cast<const float *>(v.data);
        for (size_t i = 0; i < n; ++i) out[i] = __float2half(src[i]);
    } else {
        const uint16_t *src = reinterpret_cast<const uint16_t *>(v.data);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
            float f;
            std::memcpy(&f, &bits, sizeof(f));
            out[i] = __float2half(f);
        }
    }
    return out;
}

std::vector<float> ToFloat(const TensorView &v)
{
    const size_t n = static_cast<size_t>(v.bytes) /
                     (v.dtype == "F32" ? 4 : 2);
    std::vector<float> out(n);
    if (v.dtype == "F32") {
        std::memcpy(out.data(), v.data, n * sizeof(float));
    } else {
        const uint16_t *src = reinterpret_cast<const uint16_t *>(v.data);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(&out[i], &bits, sizeof(float));
        }
    }
    return out;
}

const TensorView *FindRaw(const TensorBatchViews &views, const std::string &name)
{
    for (const auto &v : views.tensors)
        if (v.name == name) return &v;
    return nullptr;
}

const DenseNvfp4View *FindNv(const DenseNvfp4BatchViews &views,
                             const std::string &name)
{
    for (const auto &v : views.records)
        if (v.name == name) return &v;
    return nullptr;
}

bool UploadRawHalf(const TensorBatchViews &views, const std::string &name,
                   __half **dst, std::uint64_t &bytes)
{
    const auto *v = FindRaw(views, name);
    if (!v) return false;
    auto host = ToHalf(*v);
    *dst = static_cast<__half *>(UploadBytes(host.data(), host.size() * 2));
    if (!*dst) return false;
    bytes += host.size() * 2;
    return true;
}

bool UploadRawFloat(const TensorBatchViews &views, const std::string &name,
                    float **dst, std::uint64_t &bytes)
{
    const auto *v = FindRaw(views, name);
    if (!v) return false;
    auto host = ToFloat(*v);
    *dst = static_cast<float *>(UploadBytes(host.data(), host.size() * 4));
    if (!*dst) return false;
    bytes += host.size() * 4;
    return true;
}

bool UploadRawBf16(const TensorBatchViews &views, const std::string &name,
                   __nv_bfloat16 **dst, std::uint64_t &bytes)
{
    const auto *v = FindRaw(views, name);
    if (!v || v->dtype != "BF16") return false;
    *dst = static_cast<__nv_bfloat16 *>(UploadBytes(v->data, v->bytes));
    if (!*dst) return false;
    bytes += v->bytes;
    return true;
}

bool UploadNv(const DenseNvfp4BatchViews &views, const std::string &name,
              lsx_nvfp4::LsxNvfp4Weight &w, std::uint64_t &bytes)
{
    const auto *v = FindNv(views, name);
    if (!v) return false;
    if (!UploadNvfp4(*v, w)) return false;
    bytes += static_cast<std::uint64_t>(v->packed_bytes + v->scale_bytes);
    return true;
}

// Compatibility for artifacts written before the converter learned ZONOS's
// interleaved-pair RoPE order. The neutral kernel uses rotate_half pairs, so
// old q/k rows are permuted on upload; newly converted artifacts carry
// `rope_permuted: true` and take the direct path.
bool UploadNvRopeCompat(const DenseNvfp4BatchViews &views,
                        const std::string &name, bool already_permuted,
                        int heads, int head_dim, int rows_per_head,
                        lsx_nvfp4::LsxNvfp4Weight &w,
                        std::uint64_t &bytes)
{
    const auto *v = FindNv(views, name);
    if (!v) return false;
    if (already_permuted) {
        if (!UploadNvfp4(*v, w)) return false;
    } else {
        if (v->rank != 2 || head_dim <= 0 || (head_dim & 1) != 0 ||
            rows_per_head < head_dim ||
            v->shape[0] != heads * rows_per_head ||
            (v->shape[1] & 15) != 0) {
            return false;
        }
        const int cols = static_cast<int>(v->shape[1]);
        const int packed_row = cols / 2;
        const int scale_row = cols / 16;
        std::vector<uint8_t> packed(static_cast<size_t>(v->packed_bytes));
        std::vector<uint8_t> scales(static_cast<size_t>(v->scale_bytes));
        std::memcpy(packed.data(), v->packed, packed.size());
        std::memcpy(scales.data(), v->scales, scales.size());
        const int half = head_dim / 2;
        for (int h = 0; h < heads; ++h) {
            const int base = h * rows_per_head;
            for (int j = 0; j < half; ++j) {
                const int even = base + 2 * j;
                const int odd = even + 1;
                const int lo = base + j;
                const int hi = base + half + j;
                std::memcpy(packed.data() +
                                static_cast<size_t>(lo) * packed_row,
                            v->packed +
                                static_cast<size_t>(even) * packed_row,
                            packed_row);
                std::memcpy(packed.data() +
                                static_cast<size_t>(hi) * packed_row,
                            v->packed +
                                static_cast<size_t>(odd) * packed_row,
                            packed_row);
                std::memcpy(scales.data() +
                                static_cast<size_t>(lo) * scale_row,
                            v->scales +
                                static_cast<size_t>(even) * scale_row,
                            scale_row);
                std::memcpy(scales.data() +
                                static_cast<size_t>(hi) * scale_row,
                            v->scales +
                                static_cast<size_t>(odd) * scale_row,
                            scale_row);
            }
        }
        DenseNvfp4View p = *v;
        p.packed = packed.data();
        p.scales = scales.data();
        if (!UploadNvfp4(p, w)) return false;
    }
    bytes += static_cast<std::uint64_t>(v->packed_bytes + v->scale_bytes);
    return true;
}

} // namespace

void ZonosLayerWeights::Free()
{
    attn.Free();
    latent_down.Free();
    router.Free();
    latent_up.Free();
    if (d_router_bias) cudaFree(d_router_bias);
    if (d_attn_res_attn_norm) cudaFree(d_attn_res_attn_norm);
    if (d_attn_res_ffn_norm) cudaFree(d_attn_res_ffn_norm);
    d_router_bias = nullptr;
    d_attn_res_attn_norm = nullptr;
    d_attn_res_ffn_norm = nullptr;
}

void ZonosWeights::Free()
{
    for (auto &l : layers) l.Free();
    layers.clear();
    if (d_emb_audio0) cudaFree(d_emb_audio0);
    if (d_emb_audio1) cudaFree(d_emb_audio1);
    if (d_emb_text) cudaFree(d_emb_text);
    if (d_head_audio) cudaFree(d_head_audio);
    if (d_head_text) cudaFree(d_head_text);
    if (d_queries) cudaFree(d_queries);
    if (d_out_norm) cudaFree(d_out_norm);
    d_emb_audio0 = d_emb_audio1 = d_emb_text = nullptr;
    d_head_audio = d_head_text = nullptr;
    d_queries = d_out_norm = nullptr;
    experts.Free();
    experts.experts.Free();
    moe::FreeMoEExpertCache(expert_cache);
    expert_slots = 0;
    resident_bytes = 0;
}

ZonosConfig ParseZonosIndex(const std::string &model_path,
                            bool allow_synthetic, std::string &error)
{
    ZonosConfig cfg;
    cfg.input_dir = model_path;
    const fs::path path = fs::path(model_path) / "model.index.json";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        error = "model.index.json not found under " + model_path;
        return cfg;
    }
    const std::string json((std::istreambuf_iterator<char>(f)),
                           std::istreambuf_iterator<char>());
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(json).get(doc) != simdjson::SUCCESS) {
        error = "model.index.json parse failed";
        return cfg;
    }
    simdjson::dom::object obj;
    if (doc.get_object().get(obj) != simdjson::SUCCESS) {
        error = "model.index.json is not an object";
        return cfg;
    }
    cfg.num_layers = static_cast<int>(JsonInt(obj, "num_layers", cfg.num_layers));
    cfg.hidden = static_cast<int>(JsonInt(obj, "hidden_size", cfg.hidden));
    cfg.num_heads = static_cast<int>(JsonInt(obj, "num_attention_heads", cfg.num_heads));
    cfg.num_kv_heads = static_cast<int>(JsonInt(obj, "num_key_value_heads", cfg.num_kv_heads));
    cfg.head_dim = static_cast<int>(JsonInt(obj, "head_dim", cfg.head_dim));
    cfg.max_seq_len = static_cast<int>(JsonInt(obj, "max_position_embeddings", cfg.max_seq_len));
    cfg.text_vocab = static_cast<int>(JsonInt(obj, "vocab_size", cfg.text_vocab));
    cfg.text_pad = static_cast<int>(JsonInt(obj, "text_pad_token_id", cfg.text_pad));
    cfg.moe_experts = static_cast<int>(JsonInt(obj, "num_experts", cfg.moe_experts));
    cfg.moe_topk = static_cast<int>(JsonInt(obj, "num_experts_per_tok", cfg.moe_topk));
    cfg.moe_latent_dim = static_cast<int>(JsonInt(obj, "moe_latent_size", cfg.moe_latent_dim));
    cfg.moe_expert_hidden = static_cast<int>(JsonInt(obj, "moe_intermediate_size", cfg.moe_expert_hidden));
    cfg.moe_start_layer = static_cast<int>(JsonInt(obj, "moe_start_layer", cfg.moe_start_layer));
    cfg.gdn_inner_dim = static_cast<int>(JsonInt(obj, "gdn_inner_dim", cfg.gdn_inner_dim));
    cfg.gdn_head_dim = static_cast<int>(JsonInt(obj, "gdn_head_dim", cfg.gdn_head_dim));
    cfg.gdn_v_heads = static_cast<int>(JsonInt(obj, "gdn_v_heads", cfg.gdn_v_heads));
    cfg.gdn_qk_heads = static_cast<int>(JsonInt(obj, "gdn_qk_heads", cfg.gdn_qk_heads));
    cfg.gdn_conv_dim = static_cast<int>(JsonInt(obj, "gdn_conv_dim", cfg.gdn_conv_dim));
    cfg.dense_ffn_hidden = static_cast<int>(JsonInt(obj, "dense_ffn_hidden", cfg.dense_ffn_hidden));
    cfg.attnres_blocks = static_cast<int>(JsonInt(obj, "attnres_blocks", cfg.attnres_blocks));
    cfg.attnres_layers_per_block = static_cast<int>(JsonInt(obj, "attnres_layers_per_block", cfg.attnres_layers_per_block));
    cfg.audio_vocab = static_cast<int>(JsonInt(obj, "audio_vocab", cfg.audio_vocab));
    cfg.audio_codebooks = static_cast<int>(JsonInt(obj, "audio_codebooks", cfg.audio_codebooks));
    cfg.audio_pad = static_cast<int>(JsonInt(obj, "audio_pad_token_id", cfg.audio_pad));
    cfg.norm_eps = static_cast<float>(JsonDouble(obj, "norm_eps", cfg.norm_eps));
    cfg.rope_theta =
        static_cast<float>(JsonDouble(obj, "rope_theta", cfg.rope_theta));
    cfg.logit_softcap = static_cast<float>(
        JsonDouble(obj, "logit_softcap", cfg.logit_softcap));
    cfg.rope_permuted = JsonBool(obj, "rope_permuted", false);
    cfg.gdn_value_dim = cfg.gdn_v_heads * cfg.gdn_head_dim;
    cfg.gdn_qk_heads = cfg.gdn_inner_dim / cfg.gdn_head_dim;
    cfg.gdn_conv_dim = 2 * cfg.gdn_inner_dim + cfg.gdn_value_dim;
    cfg.audio_head_rows = cfg.audio_codebooks * cfg.audio_vocab;
    cfg.attnres_queries = 2 * cfg.num_layers + 1;

    const bool differs = cfg.num_layers != frozen::kNumLayers ||
                         cfg.hidden != frozen::kHidden;
    cfg.synthetic = allow_synthetic && differs;
    if (differs && !allow_synthetic) {
        error = "artifact geometry differs from the frozen passport";
        return cfg;
    }
    if (!differs) {
        const bool ok =
            cfg.num_heads == frozen::kNumAttentionHeads &&
            cfg.num_kv_heads == frozen::kNumKeyValueHeads &&
            cfg.head_dim == frozen::kHeadDim &&
            cfg.gdn_inner_dim == frozen::kGdnInnerDim &&
            cfg.gdn_head_dim == frozen::kGdnHeadDim &&
            cfg.gdn_v_heads == frozen::kGdnVHeads &&
            cfg.gdn_conv_dim == frozen::kGdnConvDim &&
            cfg.dense_ffn_hidden == frozen::kDenseFfnHidden &&
            cfg.moe_experts == frozen::kMoeExperts &&
            cfg.moe_topk == frozen::kMoeTopK &&
            cfg.moe_expert_hidden == frozen::kMoeExpertHidden &&
            cfg.moe_latent_dim == frozen::kMoeLatentDim &&
            cfg.moe_start_layer == frozen::kMoeStartLayer &&
            cfg.text_vocab == frozen::kTextVocab;
        if (!ok) {
            error = "artifact geometry fails the frozen passport";
            return cfg;
        }
    }
    return cfg;
}

bool LoadZonosMoeWeights(const std::string &model_path, bool allow_synthetic,
                         ZonosWeights &out, std::string &error)
{
    out.Free();
    out.cfg = ParseZonosIndex(model_path, allow_synthetic, error);
    if (!error.empty()) return false;
    const auto &cfg = out.cfg;
    const int D = cfg.hidden;
    const int NH = cfg.num_heads;
    const int NKV = cfg.num_kv_heads;
    const int HD = cfg.head_dim;
    const int CD = cfg.gdn_conv_dim;

    auto global_views = LoadTensorBatchViews(
        fs::path(model_path) / "pinned" / "global.raw.arrow");
    if (!global_views.ok()) {
        error = "global.raw.arrow: " + global_views.status().ToString();
        return false;
    }
    std::uint64_t bytes = 0;
    if (!UploadRawBf16(*global_views, "emb.audio0", &out.d_emb_audio0, bytes) ||
        !UploadRawBf16(*global_views, "emb.audio1", &out.d_emb_audio1, bytes) ||
        !UploadRawBf16(*global_views, "emb.text", &out.d_emb_text, bytes) ||
        !UploadRawBf16(*global_views, "head.audio", &out.d_head_audio, bytes) ||
        !UploadRawBf16(*global_views, "head.text", &out.d_head_text, bytes) ||
        !UploadRawFloat(*global_views, "queries", &out.d_queries, bytes) ||
        !UploadRawFloat(*global_views, "out_norm", &out.d_out_norm, bytes)) {
        error = "global tensor upload failed";
        return false;
    }

    out.layers.resize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto &lw = out.layers[l];
        lw.is_gdn = cfg.is_gdn(l);
        lw.is_moe = cfg.is_moe(l);
        auto nv = LoadDenseNvfp4BatchViews(
            fs::path(model_path) / "pinned" /
            ("layer_" + std::to_string(l) + ".nvfp4.arrow"));
        auto raw = LoadTensorBatchViews(
            fs::path(model_path) / "pinned" /
            ("layer_" + std::to_string(l) + ".raw.arrow"));
        if (!nv.ok() || !raw.ok()) {
            error = "layer " + std::to_string(l) + " planes missing";
            return false;
        }
        const std::string lp = "l" + std::to_string(l) + ".";
        if (!UploadRawHalf(*raw, lp + "attn_norm", &lw.attn.d_input_norm, bytes) ||
            !UploadRawHalf(*raw, lp + "ffn_norm", &lw.attn.d_post_norm, bytes) ||
            !UploadRawFloat(*raw, lp + "attn_norm", &lw.d_attn_res_attn_norm, bytes) ||
            !UploadRawFloat(*raw, lp + "ffn_norm", &lw.d_attn_res_ffn_norm, bytes)) {
            error = "layer " + std::to_string(l) + " norms missing";
            return false;
        }
        lw.attn.norm_size = D;
        if (lw.is_gdn) {
            if (!UploadNv(*nv, lp + "gdn_qkv", lw.attn.qkv, bytes) ||
                !UploadNv(*nv, lp + "gdn_z", lw.attn.z, bytes) ||
                !UploadNv(*nv, lp + "gdn_a", lw.attn.a, bytes) ||
                !UploadNv(*nv, lp + "gdn_b", lw.attn.b, bytes) ||
                !UploadNv(*nv, lp + "gdn_wo", lw.attn.out, bytes) ||
                !UploadRawHalf(*raw, lp + "gdn_conv", &lw.attn.d_conv1d, bytes) ||
                !UploadRawFloat(*raw, lp + "gdn_A_log", &lw.attn.d_A_log, bytes) ||
                !UploadRawFloat(*raw, lp + "gdn_dt_bias", &lw.attn.d_dt_bias, bytes) ||
                !UploadRawHalf(*raw, lp + "gdn_out_weight", &lw.attn.d_attn_norm, bytes)) {
                error = "layer " + std::to_string(l) + " GDN weights missing";
                return false;
            }
            lw.attn.conv_dim = CD;
            lw.attn.conv_kernel = cfg.gdn_conv_kernel;
            lw.attn.attn_norm_size = cfg.gdn_head_dim;
            lw.attn.out.global_scale *= frozen::kResidualScale;
        } else {
            if (!UploadNvRopeCompat(*nv, lp + "attn_q_gate",
                                    cfg.rope_permuted, NH, HD, 2 * HD,
                                    lw.attn.q, bytes) ||
                !UploadNvRopeCompat(*nv, lp + "attn_k", cfg.rope_permuted,
                                    NKV, HD, HD, lw.attn.k, bytes) ||
                !UploadNv(*nv, lp + "attn_v", lw.attn.v, bytes) ||
                !UploadNv(*nv, lp + "attn_o", lw.attn.o, bytes) ||
                !UploadRawHalf(*raw, lp + "attn_q_norm", &lw.attn.d_q_norm, bytes) ||
                !UploadRawHalf(*raw, lp + "attn_k_norm", &lw.attn.d_k_norm, bytes)) {
                error = "layer " + std::to_string(l) + " attention weights missing";
                return false;
            }
            lw.attn.q_norm_size = NH * HD;
            lw.attn.k_norm_size = NKV * HD;
            lw.attn.o.global_scale *= frozen::kResidualScale;
        }
        if (lw.is_moe) {
            if (!UploadNv(*nv, lp + "latent_down", lw.latent_down, bytes) ||
                !UploadNv(*nv, lp + "router", lw.router, bytes) ||
                !UploadNv(*nv, lp + "latent_up", lw.latent_up, bytes) ||
                !UploadRawFloat(*raw, lp + "router_bias", &lw.d_router_bias, bytes)) {
                error = "layer " + std::to_string(l) + " MoE weights missing";
                return false;
            }
            lw.latent_up.global_scale *= frozen::kResidualScale;
        } else {
            if (!UploadNv(*nv, lp + "mlp_gate", lw.attn.mlp_gate, bytes) ||
                !UploadNv(*nv, lp + "mlp_up", lw.attn.mlp_up, bytes) ||
                !UploadNv(*nv, lp + "mlp_down", lw.attn.mlp_down, bytes)) {
                error = "layer " + std::to_string(l) + " dense MLP weights missing";
                return false;
            }
            lw.attn.mlp_down.global_scale *= frozen::kResidualScale;
        }
        lw.attn.loaded = true;
    }

    // Routed experts through the neutral store/cache.
    out.experts.experts.first_moe_layer = cfg.moe_start_layer;
    if (!moe::LoadMoEExpertStore(model_path, out.experts, error)) return false;
    const int moe_layers = std::max(0, cfg.num_layers - cfg.moe_start_layer);
    int total_experts = moe_layers * cfg.moe_experts;
    int slots = total_experts;
    if (const char *env = std::getenv("LSX_ZONOS_EXPERT_SLOTS")) {
        slots = std::max(1, std::atoi(env));
    } else if (!cfg.synthetic) {
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            const int64_t reserve = 2LL << 30;
            const int64_t slot_bytes = std::max<int64_t>(
                1, out.experts.experts.file_bytes);
            const int64_t usable = static_cast<int64_t>(free_bytes) - reserve;
            if (usable > 0)
                slots = static_cast<int>(std::min<int64_t>(
                    total_experts, std::max<int64_t>(64, usable / slot_bytes)));
        }
    }
    slots = std::max(1, std::min(slots, total_experts));
    if (!moe::AllocateMoEExpertCache(out.experts, slots, out.expert_cache,
                                     error))
        return false;
    out.expert_slots = slots;
    bytes += out.expert_cache.DeviceBytes();
    out.resident_bytes = bytes;
    return true;
}

} // namespace lsxcommon::zonos

#include "lsxcommon/nemotron_moe_load.h"
#include "lsxcommon/index_layout.h"
#include "lsxcommon/synthetic_geometry.h"
#include "nemotron_moe_constants.h"
#include "fast_load_internal.h"

#include "lsxcommon/model_integrity.h"
#include "lsxcommon/path_registry.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"

#include <simdjson.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>
#include <algorithm>

namespace lsxcommon::nemotron_moe {
namespace {
// Dedup phase 5: single-tensor upload is the shared lsxcommon::fastload body.
using lsxcommon::fastload::UploadOne;

constexpr const char *kFormatTag = "logestix-nemotron-nvfp4";

bool get_i(simdjson::ondemand::object &o, const char *k, int &out)
{
    int64_t v;
    if (o[k].get_int64().get(v) != simdjson::SUCCESS) return false;
    out = static_cast<int>(v);
    return true;
}

} // namespace

bool LoadNemotronIndex(const std::string &model_path, NemotronIndex &out,
                       std::string &error)
{
    namespace fs = std::filesystem;
    const fs::path idx_path =
        fs::path(model_path) / "model.index.json";
    std::error_code ec;
    if (!fs::exists(idx_path, ec)) {
        error = "model.index.json not found: " + idx_path.string();
        return false;
    }
    std::ifstream f(idx_path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string json = ss.str();

    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json.data(), json.size());
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS) {
        error = "model.index.json parse error";
        return false;
    }
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) {
        error = "model.index.json root is not an object";
        return false;
    }

    int64_t layout_v = 0;
    if (root["layout"].get_int64().get(layout_v) != simdjson::SUCCESS)
        layout_v = 0;
    out.layout = layout_v;
    if (!lsxcommon::IndexLayoutSupported(out.layout)) {
        error = lsxcommon::IndexLayoutError(out.layout);
        return false;
    }
    std::string_view model;
    if (root["model"].get_string().get(model) == simdjson::SUCCESS)
        out.model = std::string(model);

    get_i(root, "num_layers", out.num_layers);
    get_i(root, "hidden_size", out.hidden_size);
    get_i(root, "vocab_size", out.vocab_size);
    get_i(root, "mamba_num_heads", out.mamba_num_heads);
    get_i(root, "mamba_head_dim", out.mamba_head_dim);
    get_i(root, "ssm_state_size", out.ssm_state_size);
    get_i(root, "n_groups", out.n_groups);
    get_i(root, "conv_kernel", out.conv_kernel);
    get_i(root, "num_attention_heads", out.num_attention_heads);
    get_i(root, "num_key_value_heads", out.num_key_value_heads);
    get_i(root, "head_dim", out.head_dim);
    get_i(root, "num_experts", out.num_experts);
    get_i(root, "num_experts_per_tok", out.num_experts_per_tok);
    get_i(root, "moe_intermediate_size", out.moe_intermediate_size);
    get_i(root, "shared_expert_intermediate_size",
          out.shared_expert_intermediate_size);
    get_i(root, "bos_token_id", out.bos_token_id);
    get_i(root, "pad_token_id", out.pad_token_id);
    get_i(root, "fp8_kv_scales_dropped", out.fp8_kv_scales_dropped);
    // eos_token_id is an int for the BF16 sibling and a LIST for the pre-quantized
    // distribution ([2, 11]); both spellings have to load.
    {
        simdjson::ondemand::value eos;
        if (root["eos_token_id"].get(eos) == simdjson::SUCCESS) {
            if (auto arr = eos.get_array(); arr.error() == simdjson::SUCCESS) {
                for (auto e : arr.value()) {
                    int64_t v;
                    if (e.get_int64().get(v) == simdjson::SUCCESS)
                        out.eos_token_ids.push_back(static_cast<int>(v));
                }
            } else {
                int64_t v;
                if (eos.get_int64().get(v) == simdjson::SUCCESS)
                    out.eos_token_ids.push_back(static_cast<int>(v));
            }
        }
    }
    if (!out.eos_token_ids.empty())
        out.eos_token_id = out.eos_token_ids.front();
    get_i(root, "total_pinned_tensors", out.total_pinned_tensors);

    double rd;
    if (root["rope_theta"].get_double().get(rd) == simdjson::SUCCESS)
        out.rope_theta = rd;
    if (root["rms_norm_eps"].get_double().get(rd) == simdjson::SUCCESS)
        out.rms_norm_eps = rd;
    bool b;
    if (root["experts_no_gate"].get_bool().get(b) == simdjson::SUCCESS)
        out.experts_no_gate = b;

    if (auto lt = root["layer_types"].get_array();
        lt.error() == simdjson::SUCCESS) {
        for (auto e : lt.value()) {
            std::string_view sv;
            if (e.get(sv) == simdjson::SUCCESS)
                out.layer_types.emplace_back(sv);
        }
    }
    if (auto ai = root["attn_layer_idx"].get_array();
        ai.error() == simdjson::SUCCESS) {
        for (auto e : ai.value()) {
            int64_t v;
            if (e.get_int64().get(v) == simdjson::SUCCESS)
                out.attn_layer_idx.push_back(static_cast<int>(v));
        }
    }
    if (auto def = root["deferred"].get_object();
        def.error() == simdjson::SUCCESS) {
        get_i(def.value(), "mtp_tensors", out.mtp_tensors);
    }
    if (auto vr = root["vram"].get_object(); vr.error() == simdjson::SUCCESS) {
        uint64_t u;
        auto vo = vr.value();
        if (vo["min_bytes"].get_uint64().get(u) == simdjson::SUCCESS)
            out.vram.min_bytes = u;
        if (vo["optimal_bytes"].get_uint64().get(u) == simdjson::SUCCESS)
            out.vram.optimal_bytes = u;
        if (vo["max_bytes"].get_uint64().get(u) == simdjson::SUCCESS)
            out.vram.max_bytes = u;
        int64_t c;
        if (vo["context_tokens"].get_int64().get(c) == simdjson::SUCCESS)
            out.vram.context_tokens = c;
    }

    if (out.num_layers <= 0 || out.hidden_size <= 0 || out.vocab_size <= 0 ||
        static_cast<int>(out.layer_types.size()) != out.num_layers) {
        error = "index missing required NemotronH fields";
        return false;
    }
    return true;
}

namespace {

NemotronGeometryExpectation LightningExpectation()
{
    using namespace frozen;
    NemotronGeometryExpectation e;
    e.num_layers = kLayers;
    e.hidden_size = kHidden;
    e.vocab_size = kVocab;
    e.mamba_num_heads = kMambaHeads;
    e.mamba_head_dim = kMambaHeadDim;
    e.ssm_state_size = kSsmStateSize;
    e.n_groups = kSsmGroups;
    e.conv_kernel = kMambaConvKernel;
    e.num_attention_heads = kHeads;
    e.num_key_value_heads = kKVHeads;
    e.head_dim = kHeadDim;
    e.num_experts = kNumRouted;
    e.num_experts_per_tok = kTopK;
    e.moe_intermediate_size = kMoeIntermediate;
    e.shared_expert_intermediate_size = kSharedIntermediate;
    e.mamba_layers = kMambaLayers;
    e.moe_layers = kMoeLayers;
    e.attn_layers = kAttnLayers;
    e.attn_layer_idx = kAttnLayerIdx;
    return e;
}

}  // namespace

bool ValidateNemotronGeometry(const NemotronIndex &idx, std::string &error)
{
    return ValidateNemotronGeometry(idx, LightningExpectation(), error);
}

bool ValidateNemotronGeometry(const NemotronIndex &idx,
                              const NemotronGeometryExpectation &e,
                              std::string &error)
{
    auto bad = [&error](const char *field, long long got, long long want) {
        error = absl::StrFormat("%s: got %lld, want %lld", field, got, want);
        return false;
    };
    if (SyntheticGeometryAllowed()) return true;

    if (idx.num_layers != e.num_layers)
        return bad("num_layers", idx.num_layers, e.num_layers);
    if (idx.hidden_size != e.hidden_size)
        return bad("hidden_size", idx.hidden_size, e.hidden_size);
    if (idx.vocab_size != e.vocab_size)
        return bad("vocab_size", idx.vocab_size, e.vocab_size);
    if (idx.mamba_num_heads != e.mamba_num_heads)
        return bad("mamba_num_heads", idx.mamba_num_heads, e.mamba_num_heads);
    if (idx.mamba_head_dim != e.mamba_head_dim)
        return bad("mamba_head_dim", idx.mamba_head_dim, e.mamba_head_dim);
    if (idx.ssm_state_size != e.ssm_state_size)
        return bad("ssm_state_size", idx.ssm_state_size, e.ssm_state_size);
    if (idx.n_groups != e.n_groups)
        return bad("n_groups", idx.n_groups, e.n_groups);
    if (idx.conv_kernel != e.conv_kernel)
        return bad("conv_kernel", idx.conv_kernel, e.conv_kernel);
    if (idx.num_attention_heads != e.num_attention_heads)
        return bad("num_attention_heads", idx.num_attention_heads,
                   e.num_attention_heads);
    if (idx.num_key_value_heads != e.num_key_value_heads)
        return bad("num_key_value_heads", idx.num_key_value_heads,
                   e.num_key_value_heads);
    if (idx.head_dim != e.head_dim)
        return bad("head_dim", idx.head_dim, e.head_dim);
    if (idx.num_experts != e.num_experts)
        return bad("num_experts", idx.num_experts, e.num_experts);
    if (idx.num_experts_per_tok != e.num_experts_per_tok)
        return bad("num_experts_per_tok", idx.num_experts_per_tok,
                   e.num_experts_per_tok);
    if (idx.moe_intermediate_size != e.moe_intermediate_size)
        return bad("moe_intermediate_size", idx.moe_intermediate_size,
                   e.moe_intermediate_size);
    if (idx.shared_expert_intermediate_size != e.shared_expert_intermediate_size)
        return bad("shared_expert_intermediate_size",
                   idx.shared_expert_intermediate_size,
                   e.shared_expert_intermediate_size);
    if (!idx.experts_no_gate)
        return bad("experts_no_gate", 0, 1);

    int mamba = 0, moe = 0, attn = 0;
    for (const auto &t : idx.layer_types) {
        if (t == "mamba") ++mamba;
        else if (t == "moe") ++moe;
        else if (t == "attention") ++attn;
        else return bad("layer_types", 0, 0);
    }
    if (mamba != e.mamba_layers || moe != e.moe_layers ||
        attn != e.attn_layers) {
        return bad("layer mix", mamba * 10000 + moe * 100 + attn,
                   e.mamba_layers * 10000 + e.moe_layers * 100 + e.attn_layers);
    }

    if (static_cast<int>(idx.attn_layer_idx.size()) != e.attn_layers)
        return bad("attn_layer_idx size", (long long)idx.attn_layer_idx.size(),
                   e.attn_layers);
    for (int i = 0; i < e.attn_layers; ++i)
        if (idx.attn_layer_idx[i] != e.attn_layer_idx[i])
            return bad("attn_layer_idx", idx.attn_layer_idx[i],
                       e.attn_layer_idx[i]);
    return true;
}

bool NemotronIsEos(const NemotronIndex &idx, int token)
{
    if (idx.eos_token_ids.empty()) return token == idx.eos_token_id;
    return std::find(idx.eos_token_ids.begin(), idx.eos_token_ids.end(),
                     token) != idx.eos_token_ids.end();
}

// ── Device weight graph ─────────────────────────────────────────────────────

void NmLayerWeights::Free()
{
    cudaFree(d_norm); d_norm = nullptr;
    in_proj.Free(); out_proj.Free();
    cudaFree(d_conv_w); d_conv_w = nullptr;
    cudaFree(d_conv_b); d_conv_b = nullptr;
    cudaFree(d_A_log); d_A_log = nullptr;
    cudaFree(d_D); d_D = nullptr;
    cudaFree(d_dt_bias); d_dt_bias = nullptr;
    cudaFree(d_mamba_norm); d_mamba_norm = nullptr;
    q.Free(); k.Free(); v.Free(); o.Free();
    cudaFree(d_router); d_router = nullptr;
    cudaFree(d_router_bias); d_router_bias = nullptr;
    shared_up.Free(); shared_down.Free();
}

void NmWeights::Free()
{
    cudaFree(d_embed); d_embed = nullptr;
    cudaFree(d_head); d_head = nullptr;
    cudaFree(d_final_norm); d_final_norm = nullptr;
    for (auto &l : layers) l.Free();
    layers.clear();
    resident_bytes = 0;
}

namespace {

using fastload::CvKind;
using fastload::FindNvfp4Suffix;
using fastload::FindTensorSuffix;
using fastload::PinnedStagingRing;
using fastload::UploadJob;
using fastload::UploadNvfp4Weight;

} // namespace

bool LoadNemotronWeights(const std::string &model_path,
                         const NemotronIndex &idx, NmWeights &w,
                         cudaStream_t stream, std::string &error)
{
    namespace fs = std::filesystem;
    const fs::path base = fs::path(model_path);
    PinnedStagingRing ring;
    if (!ring.ok()) {
        error = "pinned staging ring allocation failed";
        return false;
    }
    fastload::StreamDrain drain{stream};
    std::uint64_t acc = 0;

    auto global = LoadTensorBatchViews(base / "pinned" / "global.arrow");
    if (!global.ok()) {
        error = "cannot open pinned/global.arrow: " + global.status().ToString();
        return false;
    }
    if (!UploadOne(FindTensorSuffix(*global, "embeddings.weight"),
                   CvKind::kBf16ToHalf, reinterpret_cast<void **>(&w.d_embed),
                   "embeddings.weight", stream, ring, acc, error))
        return false;
    if (!UploadOne(FindTensorSuffix(*global, "lm_head.weight"),
                   CvKind::kBf16ToHalf, reinterpret_cast<void **>(&w.d_head),
                   "lm_head.weight", stream, ring, acc, error))
        return false;
    if (!UploadOne(FindTensorSuffix(*global, "norm_f.weight"),
                   CvKind::kBf16ToHalf,
                   reinterpret_cast<void **>(&w.d_final_norm), "norm_f.weight",
                   stream, ring, acc, error))
        return false;

    w.layers.resize(idx.num_layers);

    for (int l = 0; l < idx.num_layers; ++l) {
        NmLayerWeights &lw = w.layers[l];
        const auto nv_path = base / "pinned" /
                             absl::StrCat("layer_", l, "_nvfp4.arrow");
        const auto raw_path = base / "pinned" /
                              absl::StrCat("layer_", l, ".arrow");
        auto nv = LoadDenseNvfp4BatchViews(nv_path);
        auto raw = LoadTensorBatchViews(raw_path);
        if (!nv.ok() || !raw.ok()) {
            error = absl::StrCat("cannot open layer ", l, " arrow files");
            w.Free();
            return false;
        }
        const std::string lp = absl::StrCat("layers.", l, ".");
        auto raw_suffix = [&](const char *s) {
            return FindTensorSuffix(*raw, lp + s);
        };

        if (!UploadOne(raw_suffix("norm.weight"), CvKind::kBf16ToHalf,
                       reinterpret_cast<void **>(&lw.d_norm), "layer norm",
                       stream, ring, acc, error)) {
            w.Free();
            return false;
        }

        const std::string &lt = idx.layer_types[l];
        if (lt == "mamba") {
            if (UploadNvfp4Weight(FindNvfp4Suffix(*nv, "mixer.in_proj.weight"),
                                  lw.in_proj, stream, ring, acc, &error) !=
                    cudaSuccess ||
                UploadNvfp4Weight(FindNvfp4Suffix(*nv, "mixer.out_proj.weight"),
                                  lw.out_proj, stream, ring, acc, &error) !=
                    cudaSuccess) {
                w.Free();
                return false;
            }
            if (!UploadOne(raw_suffix("mixer.conv1d.weight"),
                           CvKind::kBf16ToF32,
                           reinterpret_cast<void **>(&lw.d_conv_w), "conv1d.w",
                           stream, ring, acc, error) ||
                !UploadOne(raw_suffix("mixer.conv1d.bias"),
                           CvKind::kBf16ToF32,
                           reinterpret_cast<void **>(&lw.d_conv_b), "conv1d.b",
                           stream, ring, acc, error) ||
                !UploadOne(raw_suffix("mixer.A_log"), CvKind::kBf16ToF32,
                           reinterpret_cast<void **>(&lw.d_A_log), "A_log",
                           stream, ring, acc, error) ||
                !UploadOne(raw_suffix("mixer.D"), CvKind::kBf16ToF32,
                           reinterpret_cast<void **>(&lw.d_D), "D", stream, ring,
                           acc, error) ||
                !UploadOne(raw_suffix("mixer.dt_bias"), CvKind::kBf16ToF32,
                           reinterpret_cast<void **>(&lw.d_dt_bias), "dt_bias",
                           stream, ring, acc, error) ||
                !UploadOne(raw_suffix("mixer.norm.weight"), CvKind::kBf16ToF32,
                           reinterpret_cast<void **>(&lw.d_mamba_norm),
                           "mamba norm", stream, ring, acc, error)) {
                w.Free();
                return false;
            }
        } else if (lt == "attention") {
            if (UploadNvfp4Weight(FindNvfp4Suffix(*nv, "mixer.q_proj.weight"),
                                  lw.q, stream, ring, acc, &error) !=
                    cudaSuccess ||
                UploadNvfp4Weight(FindNvfp4Suffix(*nv, "mixer.k_proj.weight"),
                                  lw.k, stream, ring, acc, &error) !=
                    cudaSuccess ||
                UploadNvfp4Weight(FindNvfp4Suffix(*nv, "mixer.v_proj.weight"),
                                  lw.v, stream, ring, acc, &error) !=
                    cudaSuccess ||
                UploadNvfp4Weight(FindNvfp4Suffix(*nv, "mixer.o_proj.weight"),
                                  lw.o, stream, ring, acc, &error) !=
                    cudaSuccess) {
                w.Free();
                return false;
            }
        } else {  // moe
            // The router weight is BF16 in the BF16-distribution sibling's
            // tree but F32 in the pre-quantized NVFP4 tree (ModelOpt leaves the
            // router high-precision). Pick the upload path from the stored
            // dtype: an F32 record read as BF16 would upload garbage.
            const TensorView *gate = raw_suffix("mixer.gate.weight");
            const CvKind gate_kind = (gate && gate->dtype == "F32")
                                         ? CvKind::kF32ToHalf
                                         : CvKind::kBf16ToHalf;
            if (!UploadOne(gate, gate_kind,
                           reinterpret_cast<void **>(&lw.d_router), "router",
                           stream, ring, acc, error) ||
                !UploadOne(raw_suffix("mixer.gate.e_score_correction_bias"),
                           CvKind::kF32Raw,
                           reinterpret_cast<void **>(&lw.d_router_bias),
                           "router bias", stream, ring, acc, error) ||
                UploadNvfp4Weight(
                    FindNvfp4Suffix(*nv, "mixer.shared_experts.up_proj.weight"),
                    lw.shared_up, stream, ring, acc, &error) != cudaSuccess ||
                UploadNvfp4Weight(
                    FindNvfp4Suffix(*nv, "mixer.shared_experts.down_proj.weight"),
                    lw.shared_down, stream, ring, acc, &error) != cudaSuccess) {
                w.Free();
                return false;
            }
        }
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        error = "weight upload stream sync failed";
        w.Free();
        return false;
    }
    w.resident_bytes = acc;
    return true;
}

} // namespace lsxcommon::nemotron_moe

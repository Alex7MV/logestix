#include "lsxcommon/zaya_moe_convert.h"

#include <charconv>
#include <filesystem>
#include <string>
#include <string_view>

namespace lsxcommon {
namespace zaya {

std::filesystem::path ZayaExpertResidualArrowPath(
    const std::filesystem::path &root, int layer, int expert)
{
    return root / "experts" /
           (std::string("layer_") + std::to_string(layer)) /
           (std::string("exp_") + std::to_string(expert) + "_res.arrow");
}

namespace {

using K = ZayaTensorKind;

bool ParseLayerPrefix(const std::string &name, int &layer, std::string_view &suffix)
{
    static constexpr std::string_view kPrefix = "model.layers.";
    if (name.rfind(kPrefix, 0) != 0) return false;
    const size_t begin = kPrefix.size();
    const size_t dot = name.find('.', begin);
    if (dot == std::string::npos) return false;
    int value = 0;
    const char *first = name.data() + begin;
    const char *last = name.data() + dot;
    const auto parsed = std::from_chars(first, last, value);
    if (parsed.ec != std::errc() || parsed.ptr != last || value < 0)
        return false;
    layer = value;
    suffix = std::string_view(name).substr(dot + 1);
    return true;
}

ParsedZayaTensor LayerKind(int layer, K kind) { return {kind, layer}; }

} // namespace

ParsedZayaTensor classify_zaya_tensor(const std::string &name)
{
    if (name == "model.embed_tokens.weight") return {K::Embed, -1};
    if (name == "model.norm.weight") return {K::FinalNorm, -1};
    if (name == "model.input_hidden_states_scale") return {K::InputScale, -1};
    if (name == "model.input_hidden_states_bias") return {K::InputBias, -1};
    if (name == "diffusion_output_layer.weight" ||
        name == "diffusion_markov_head.w1" ||
        name == "diffusion_markov_head.w2")
        return {K::Speculative, -1};

    int layer = -1;
    std::string_view s;
    if (!ParseLayerPrefix(name, layer, s)) return {};

    if (s == "input_layernorm.weight") return LayerKind(layer, K::InputNorm);
    if (s == "post_attention_layernorm.weight")
        return LayerKind(layer, K::PostAttentionNorm);
    if (s == "self_attn.qkv_proj.q_proj.weight") return LayerKind(layer, K::AttnQ);
    if (s == "self_attn.qkv_proj.k_proj.weight") return LayerKind(layer, K::AttnK);
    if (s == "self_attn.qkv_proj.v_proj_current.weight")
        return LayerKind(layer, K::AttnVCurrent);
    if (s == "self_attn.qkv_proj.v_proj_delayed.weight")
        return LayerKind(layer, K::AttnVDelayed);
    if (s == "self_attn.o_proj.weight") return LayerKind(layer, K::AttnO);
    if (s == "self_attn.qkv_proj.conv_qk_depthwise.weight")
        return LayerKind(layer, K::AttnCcaDepthwise);
    if (s == "self_attn.qkv_proj.conv_qk_depthwise.bias")
        return LayerKind(layer, K::AttnCcaDepthwiseBias);
    if (s == "self_attn.qkv_proj.conv_qk_grouped.weight")
        return LayerKind(layer, K::AttnCcaGrouped);
    if (s == "self_attn.qkv_proj.conv_qk_grouped.bias")
        return LayerKind(layer, K::AttnCcaGroupedBias);
    if (s == "self_attn.qk_norm.temp") return LayerKind(layer, K::AttnQkTemp);

    if (s == "mlp.gate.down_proj.weight") return LayerKind(layer, K::RouterDown);
    if (s == "mlp.gate.down_proj.bias") return LayerKind(layer, K::RouterDownBias);
    if (s == "mlp.gate.router_states_scale") {
        // Layer 0 has no cross-layer state input (source `use_eda = layer != 0`).
        if (layer == 0) return {};
        return LayerKind(layer, K::RouterStateScale);
    }
    if (s == "mlp.gate.router_mlp.norm.weight") return LayerKind(layer, K::RouterNorm);
    if (s == "mlp.gate.router_mlp.fc1.weight") return LayerKind(layer, K::RouterFc1);
    if (s == "mlp.gate.router_mlp.fc1.bias") return LayerKind(layer, K::RouterFc1Bias);
    if (s == "mlp.gate.router_mlp.fc2.weight") return LayerKind(layer, K::RouterFc2);
    if (s == "mlp.gate.router_mlp.fc2.bias") return LayerKind(layer, K::RouterFc2Bias);
    if (s == "mlp.gate.router_mlp.out_proj.weight") return LayerKind(layer, K::RouterOut);
    if (s == "mlp.gate.balancing_biases") return LayerKind(layer, K::RouterBalancing);
    if (s == "mlp.experts.gate_up_proj") return LayerKind(layer, K::ExpertsGateUp);
    if (s == "mlp.experts.down_proj") return LayerKind(layer, K::ExpertsDown);

    if (s == "post_attention_residual_scale.hidden_states_scale")
        return LayerKind(layer, K::PostAttnHiddenScale);
    if (s == "post_attention_residual_scale.hidden_states_bias")
        return LayerKind(layer, K::PostAttnHiddenBias);
    if (s == "post_attention_residual_scale.residual_scale")
        return LayerKind(layer, K::PostAttnResidualScale);
    if (s == "post_attention_residual_scale.residual_bias")
        return LayerKind(layer, K::PostAttnResidualBias);
    if (s == "post_mlp_residual_scale.hidden_states_scale")
        return LayerKind(layer, K::PostMlpHiddenScale);
    if (s == "post_mlp_residual_scale.hidden_states_bias")
        return LayerKind(layer, K::PostMlpHiddenBias);
    if (s == "post_mlp_residual_scale.residual_scale")
        return LayerKind(layer, K::PostMlpResidualScale);
    if (s == "post_mlp_residual_scale.residual_bias")
        return LayerKind(layer, K::PostMlpResidualBias);

    return {};
}

bool zaya_tensor_is_nvfp4(ZayaTensorKind kind)
{
    // The routed expert matrices are the model's NVFP4 plane. Attention,
    // routers, norms and edges stay in source precision: router decisions and
    // the CCA state are the sensitive paths and are a small fraction of bytes.
    return kind == K::ExpertsGateUp || kind == K::ExpertsDown;
}

bool zaya_tensor_is_int8(ZayaTensorKind kind)
{
    // int8-w8a16: the large matrix products. The tied token table and the
    // attention projections are ordinary linear weights; the router matrices
    // stay BF16 because top-1 routing is sensitive and they are only ~26 MB.
    switch (kind) {
    case K::Embed:
    case K::AttnQ:
    case K::AttnK:
    case K::AttnVCurrent:
    case K::AttnVDelayed:
    case K::AttnO:
    case K::ExpertsGateUp:
    case K::ExpertsDown:
        return true;
    default:
        return false;
    }
}

bool zaya_tensor_is_routed_expert(ZayaTensorKind kind)
{
    return kind == K::ExpertsGateUp || kind == K::ExpertsDown;
}

} // namespace zaya
} // namespace lsxcommon

// ── Configuration / conversion ──────────────────────────────────────────────

#include "lsxcommon/config_json.h"
#include "lsxcommon/int8_quant.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include <simdjson.h>

#include <absl/container/btree_map.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <vector>

namespace lsxcommon {
namespace zaya {
namespace {

namespace fs = std::filesystem;

constexpr const char *kModelDir = "ZAYA1.5-8B-Diffusion";

std::string ReadWhole(const fs::path &path)
{
    std::ifstream f(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

arrow::Status WriteWhole(const fs::path &path, const std::string &text)
{
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return arrow::Status::IOError("cannot write ", path.string());
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!f) return arrow::Status::IOError("short write ", path.string());
    return arrow::Status::OK();
}

bool ShapeIs(const TensorInfo &t, std::initializer_list<int64_t> shape)
{
    return t.shape == std::vector<int64_t>(shape);
}

bool ValidateRawShape(const ParsedZayaTensor &p, const TensorInfo &t,
                      const ZayaTopology &top)
{
    const int H = top.hidden_size;
    const int Q = top.q_size;
    const int KV = top.kv_size;
    const int C = top.conv_channels;
    const int R = top.router_hidden_size;
    const int E = top.num_experts;
    const int I = top.intermediate_size;
    if (t.dtype != "BF16" && p.kind != ZayaTensorKind::RouterBalancing)
        return false;
    switch (p.kind) {
    case ZayaTensorKind::Embed:
        return ShapeIs(t, {top.vocab_size, H});
    case ZayaTensorKind::FinalNorm:
    case ZayaTensorKind::InputScale:
    case ZayaTensorKind::InputBias:
        return ShapeIs(t, {H});
    case ZayaTensorKind::InputNorm:
    case ZayaTensorKind::PostAttentionNorm:
        return ShapeIs(t, {H});
    case ZayaTensorKind::AttnQ:
        return ShapeIs(t, {Q, H});
    case ZayaTensorKind::AttnK:
        return ShapeIs(t, {KV, H});
    case ZayaTensorKind::AttnVCurrent:
    case ZayaTensorKind::AttnVDelayed:
        return ShapeIs(t, {KV / 2, H});
    case ZayaTensorKind::AttnO:
        return ShapeIs(t, {H, Q});
    case ZayaTensorKind::AttnCcaDepthwise:
        return ShapeIs(t, {C, 1, top.cca_time0});
    case ZayaTensorKind::AttnCcaDepthwiseBias:
    case ZayaTensorKind::AttnCcaGroupedBias:
        return ShapeIs(t, {C});
    case ZayaTensorKind::AttnCcaGrouped:
        return ShapeIs(t, {C, C / (top.num_attention_heads +
                                   top.num_key_value_heads),
                           top.cca_time1});
    case ZayaTensorKind::AttnQkTemp:
        return ShapeIs(t, {top.num_key_value_heads});
    case ZayaTensorKind::RouterDown:
        return ShapeIs(t, {R, H});
    case ZayaTensorKind::RouterDownBias:
    case ZayaTensorKind::RouterStateScale:
    case ZayaTensorKind::RouterNorm:
    case ZayaTensorKind::RouterFc1Bias:
    case ZayaTensorKind::RouterFc2Bias:
        return ShapeIs(t, {R});
    case ZayaTensorKind::RouterFc1:
    case ZayaTensorKind::RouterFc2:
        return ShapeIs(t, {R, R});
    case ZayaTensorKind::RouterOut:
        return ShapeIs(t, {top.router_classes, R});
    case ZayaTensorKind::RouterBalancing:
        return t.dtype == "F32" && ShapeIs(t, {top.router_classes});
    case ZayaTensorKind::ExpertsGateUp:
        return ShapeIs(t, {E, 2 * I, H});
    case ZayaTensorKind::ExpertsDown:
        return ShapeIs(t, {E, H, I});
    case ZayaTensorKind::PostAttnResidualScale:
    case ZayaTensorKind::PostAttnResidualBias:
    case ZayaTensorKind::PostAttnHiddenScale:
    case ZayaTensorKind::PostAttnHiddenBias:
    case ZayaTensorKind::PostMlpResidualScale:
    case ZayaTensorKind::PostMlpResidualBias:
    case ZayaTensorKind::PostMlpHiddenScale:
    case ZayaTensorKind::PostMlpHiddenBias:
        return ShapeIs(t, {H});
    case ZayaTensorKind::Speculative:
        return t.dtype == "BF16";
    case ZayaTensorKind::Unknown:
        break;
    }
    return false;
}

bool CheckFrozen(const ZayaTopology &top, std::string &why)
{
    using namespace frozen;
    auto bad = [&why](const char *field, int64_t got, int64_t want) {
        why = absl::StrFormat("%s: got %d, want %d", field,
                              static_cast<int>(got), static_cast<int>(want));
        return false;
    };
    if (top.num_layers != kLayers) return bad("num_hidden_layers", top.num_layers, kLayers);
    if (top.hidden_size != kHidden) return bad("hidden_size", top.hidden_size, kHidden);
    if (top.num_attention_heads != kHeads)
        return bad("num_attention_heads", top.num_attention_heads, kHeads);
    if (top.num_key_value_heads != kKvHeads)
        return bad("num_key_value_heads", top.num_key_value_heads, kKvHeads);
    if (top.head_dim != kHeadDim) return bad("head_dim", top.head_dim, kHeadDim);
    if (top.q_size != kQSize) return bad("q_size", top.q_size, kQSize);
    if (top.kv_size != kKvSize) return bad("kv_size", top.kv_size, kKvSize);
    if (top.intermediate_size != kIntermediate)
        return bad("moe_intermediate_size", top.intermediate_size, kIntermediate);
    if (top.num_experts != kExperts) return bad("num_experts", top.num_experts, kExperts);
    if (top.num_experts_per_tok != kTopK)
        return bad("num_experts_per_tok", top.num_experts_per_tok, kTopK);
    if (top.router_classes != kRouterClasses)
        return bad("router_classes", top.router_classes, kRouterClasses);
    if (top.router_hidden_size != kRouterHidden)
        return bad("router_hidden_size", top.router_hidden_size, kRouterHidden);
    if (top.cca_time0 != kCcaTime0) return bad("cca_time0", top.cca_time0, kCcaTime0);
    if (top.cca_time1 != kCcaTime1) return bad("cca_time1", top.cca_time1, kCcaTime1);
    if (top.conv_kernel_size != kCcaKernel)
        return bad("conv_kernel_size", top.conv_kernel_size, kCcaKernel);
    if (top.conv_channels != kConvChannels)
        return bad("conv_channels", top.conv_channels, kConvChannels);
    if (top.vocab_size != kVocab) return bad("vocab_size", top.vocab_size, kVocab);
    if (top.max_position_embeddings != kMaxPositionEmbeddings)
        return bad("max_position_embeddings", top.max_position_embeddings,
                   kMaxPositionEmbeddings);
    if (top.rotary_dim != kRotaryDim) return bad("rotary_dim", top.rotary_dim, kRotaryDim);
    if (top.bos_id != kBosId) return bad("bos_token_id", top.bos_id, kBosId);
    if (top.pad_id != kPadId) return bad("pad_token_id", top.pad_id, kPadId);
    if (top.eos_primary != kEosPrimary)
        return bad("eos_token_id", top.eos_primary, kEosPrimary);
    if (top.eos_secondary != kEosSecondary)
        return bad("generation eos", top.eos_secondary, kEosSecondary);
    if (top.layer_types.size() != static_cast<size_t>(kLayers) ||
        !std::all_of(top.layer_types.begin(), top.layer_types.end(),
                     [](const std::string &s) { return s == "hybrid"; })) {
        why = "layer_types must be 40 hybrid entries";
        return false;
    }
    return true;
}

// Loads the scalar geometry fields from an already-written model.index.json.
bool ParseIndexGeometry(simdjson::ondemand::object &root, ZayaTopology &top,
                        std::string &why)
{
    auto get_i = [&](const char *key, int &dst) {
        int64_t v = 0;
        if (root[key].get_int64().get(v) != simdjson::SUCCESS) return false;
        dst = static_cast<int>(v);
        return true;
    };
    auto get_d = [&](const char *key, double &dst) {
        simdjson::ondemand::value x;
        if (root[key].get(x) != simdjson::SUCCESS) return false;
        if (auto d = x.get_double(); d.error() == simdjson::SUCCESS) {
            dst = d.value();
            return true;
        }
        if (auto i = x.get_int64(); i.error() == simdjson::SUCCESS) {
            dst = static_cast<double>(i.value());
            return true;
        }
        return false;
    };
    int layout = 0;
    if (!get_i("layout", layout) || layout != 2) {
        why = "unsupported or missing layout (want 2)";
        return false;
    }
    if (!get_i("num_layers", top.num_layers) ||
        !get_i("hidden_size", top.hidden_size) ||
        !get_i("num_attention_heads", top.num_attention_heads) ||
        !get_i("num_key_value_heads", top.num_key_value_heads) ||
        !get_i("head_dim", top.head_dim) ||
        !get_i("q_size", top.q_size) ||
        !get_i("kv_size", top.kv_size) ||
        !get_i("moe_intermediate_size", top.intermediate_size) ||
        !get_i("num_experts", top.num_experts) ||
        !get_i("num_experts_per_tok", top.num_experts_per_tok) ||
        !get_i("router_classes", top.router_classes) ||
        !get_i("router_hidden_size", top.router_hidden_size) ||
        !get_i("cca_time0", top.cca_time0) ||
        !get_i("cca_time1", top.cca_time1) ||
        !get_i("conv_kernel_size", top.conv_kernel_size) ||
        !get_i("conv_channels", top.conv_channels) ||
        !get_i("vocab_size", top.vocab_size) ||
        !get_i("rotary_dim", top.rotary_dim) ||
        !get_i("bos_token_id", top.bos_id) ||
        !get_i("pad_token_id", top.pad_id) ||
        !get_i("max_position_embeddings", top.max_position_embeddings) ||
        !get_d("rms_norm_eps", top.rms_norm_eps) ||
        !get_d("rope_theta", top.rope_theta) ||
        !get_d("partial_rotary_factor", top.partial_rotary_factor)) {
        why = "model.index.json is missing a required geometry field";
        return false;
    }
    if (auto lt = root["layer_types"].get_array();
        lt.error() == simdjson::SUCCESS) {
        for (auto v : lt.value()) {
            std::string_view sv;
            if (v.get_string().get(sv) != simdjson::SUCCESS) {
                why = "layer_types contains a non-string";
                return false;
            }
            top.layer_types.emplace_back(sv);
        }
    }
    if (auto arr = root["eos_token_ids"].get_array();
        arr.error() == simdjson::SUCCESS) {
        std::vector<int> ids;
        for (auto v : arr.value()) {
            int64_t id = -1;
            if (v.get_int64().get(id) == simdjson::SUCCESS)
                ids.push_back(static_cast<int>(id));
        }
        if (!ids.empty()) top.eos_primary = ids[0];
        if (ids.size() > 1) top.eos_secondary = ids[1];
    } else if (!get_i("eos_token_id", top.eos_primary)) {
        why = "model.index.json has no eos id";
        return false;
    }
    if (auto v = root["active_tensors"].get_int64();
        v.error() == simdjson::SUCCESS)
        top.active_tensors = static_cast<int>(v.value());
    if (auto v = root["speculative_tensors"].get_int64();
        v.error() == simdjson::SUCCESS)
        top.speculative_tensors = static_cast<int>(v.value());
    top.speculative_names.clear();
    if (auto list = root["speculative"].get_array();
        list.error() == simdjson::SUCCESS) {
        for (auto entry : list.value()) {
            std::string_view nm;
            if (entry.get_string().get(nm) != simdjson::SUCCESS) {
                why = "model.index.json speculative entry is not a string";
                return false;
            }
            top.speculative_names.emplace_back(nm);
        }
    }
    if (auto v = root["total_source_tensors"].get_int64();
        v.error() == simdjson::SUCCESS)
        top.total_source_tensors = static_cast<int>(v.value());
    if (auto v = root["expert_tensor_count"].get_int64();
        v.error() == simdjson::SUCCESS)
        top.expert_tensor_count = static_cast<int>(v.value());
    if (auto v = root["nvfp4_tensor_count"].get_int64();
        v.error() == simdjson::SUCCESS)
        top.nvfp4_tensor_count = static_cast<int>(v.value());
    if (auto v = root["int8_tensor_count"].get_int64();
        v.error() == simdjson::SUCCESS)
        top.int8_tensor_count = static_cast<int>(v.value());
    if (auto v = root["total_pinned_tensors"].get_int64();
        v.error() == simdjson::SUCCESS)
        top.total_pinned_tensors = static_cast<int>(v.value());
    return true;
}

} // namespace

ZayaTopology ParseZayaConfig(const std::string &input_dir)
{
    ZayaTopology top;
    const fs::path cfg_path = fs::path(input_dir) / "config.json";
    const std::string json = ReadWhole(cfg_path);
    if (json.empty()) {
        top.error_msg = "cannot read " + cfg_path.string();
        return top;
    }
    simdjson::ondemand::parser parser;
    simdjson::padded_string padded(json.data(), json.size());
    simdjson::ondemand::document doc;
    if (parser.iterate(padded).get(doc) != simdjson::SUCCESS) {
        top.error_msg = "config.json is not valid JSON";
        return top;
    }
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) {
        top.error_msg = "config.json root is not an object";
        return top;
    }

    auto get_i = [&](simdjson::ondemand::object &obj, const char *key,
                     int &dst) -> bool {
        int64_t v = 0;
        if (obj[key].get_int64().get(v) != simdjson::SUCCESS) return false;
        dst = static_cast<int>(v);
        return true;
    };
    auto get_d = [&](simdjson::ondemand::object &obj, const char *key,
                     double &dst) -> bool {
        simdjson::ondemand::value x;
        if (obj[key].get(x) != simdjson::SUCCESS) return false;
        if (auto d = x.get_double(); d.error() == simdjson::SUCCESS) {
            dst = d.value();
            return true;
        }
        if (auto i = x.get_int64(); i.error() == simdjson::SUCCESS) {
            dst = static_cast<double>(i.value());
            return true;
        }
        return false;
    };
    auto get_b = [&](simdjson::ondemand::object &obj, const char *key,
                     bool &dst) -> bool {
        bool v = false;
        if (obj[key].get_bool().get(v) != simdjson::SUCCESS) return false;
        dst = v;
        return true;
    };
    auto get_s = [&](simdjson::ondemand::object &obj, const char *key,
                     std::string &dst) -> bool {
        std::string_view v;
        if (obj[key].get_string().get(v) != simdjson::SUCCESS) return false;
        dst.assign(v);
        return true;
    };

    std::string model_type, hidden_act;
    bool boolean = false;
    if (!get_s(root, "model_type", model_type) || model_type != "zaya") {
        top.error_msg = "model_type is not zaya";
        return top;
    }
    bool has_arch = false;
    if (auto arch = root["architectures"].get_array();
        arch.error() == simdjson::SUCCESS) {
        for (auto v : arch.value()) {
            std::string_view sv;
            if (v.get_string().get(sv) == simdjson::SUCCESS &&
                sv == "ZayaForCausalLM")
                has_arch = true;
        }
    }
    if (!has_arch) {
        top.error_msg = "architectures does not contain ZayaForCausalLM";
        return top;
    }
    if (!get_s(root, "hidden_act", hidden_act) || hidden_act != "silu") {
        top.error_msg = "hidden_act must be silu";
        return top;
    }
    if (!get_b(root, "attention_bias", boolean) || boolean) {
        top.error_msg = "attention_bias must be false";
        return top;
    }
    if (get_b(root, "lm_head_bias", boolean) && boolean) {
        top.error_msg = "lm_head_bias must be false";
        return top;
    }
    if (!get_b(root, "tie_word_embeddings", boolean) || !boolean) {
        top.error_msg = "tie_word_embeddings must be true";
        return top;
    }

    if (!get_i(root, "hidden_size", top.hidden_size) ||
        !get_i(root, "num_hidden_layers", top.num_layers) ||
        !get_i(root, "num_attention_heads", top.num_attention_heads) ||
        !get_i(root, "num_key_value_heads", top.num_key_value_heads) ||
        !get_i(root, "head_dim", top.head_dim) ||
        !get_i(root, "moe_intermediate_size", top.intermediate_size) ||
        !get_i(root, "num_experts", top.num_experts) ||
        !get_i(root, "num_experts_per_tok", top.num_experts_per_tok) ||
        !get_i(root, "router_hidden_size", top.router_hidden_size) ||
        !get_i(root, "vocab_size", top.vocab_size) ||
        !get_i(root, "cca_time0", top.cca_time0) ||
        !get_i(root, "cca_time1", top.cca_time1) ||
        !get_i(root, "max_position_embeddings",
               top.max_position_embeddings) ||
        top.hidden_size <= 0 || top.num_layers <= 0 ||
        top.head_dim <= 0 || top.num_attention_heads <= 0 ||
        top.num_key_value_heads <= 0 ||
        top.num_attention_heads % top.num_key_value_heads != 0 ||
        top.vocab_size <= 0 || top.intermediate_size <= 0 ||
        top.num_experts <= 0 || top.router_hidden_size <= 0) {
        top.error_msg = "missing or inconsistent model geometry";
        return top;
    }
    if (top.num_experts_per_tok != 1) {
        top.error_msg = "ZAYA supports only num_experts_per_tok=1";
        return top;
    }
    if (top.cca_time0 != 2 || top.cca_time1 != 2) {
        top.error_msg = "this ingestion implements only cca_time0=cca_time1=2";
        return top;
    }
    top.q_size = top.num_attention_heads * top.head_dim;
    top.kv_size = top.num_key_value_heads * top.head_dim;
    top.router_classes = top.num_experts + 1;
    top.conv_kernel_size = (top.cca_time0 - 1) + (top.cca_time1 - 1);
    top.conv_channels = top.q_size + top.kv_size;
    top.layer_types.clear();
    bool all_hybrid = true;
    if (auto lt = root["layer_types"].get_array();
        lt.error() == simdjson::SUCCESS) {
        for (auto v : lt.value()) {
            std::string_view sv;
            if (v.get_string().get(sv) != simdjson::SUCCESS) {
                top.error_msg = "layer_types contains a non-string";
                return top;
            }
            top.layer_types.emplace_back(sv);
            if (sv != "hybrid") all_hybrid = false;
        }
    }
    if (top.layer_types.size() != static_cast<size_t>(top.num_layers) ||
        !all_hybrid) {
        top.error_msg = "layer_types must contain one hybrid entry per layer";
        return top;
    }
    if (!get_d(root, "rms_norm_eps", top.rms_norm_eps) ||
        !get_d(root, "partial_rotary_factor", top.partial_rotary_factor)) {
        top.error_msg = "missing rms_norm_eps or partial_rotary_factor";
        return top;
    }
    double rope_theta = 0.0;
    double declared_rotary = 0.0;
    if (get_d(root, "partial_rotary_factor", declared_rotary) &&
        !(declared_rotary > 0.0 && declared_rotary <= 1.0)) {
        top.error_msg = "top-level partial_rotary_factor must be in (0,1]";
        return top;
    }
    if (auto rope = root["rope_parameters"].get_object();
        rope.error() == simdjson::SUCCESS) {
        simdjson::ondemand::object rope_obj = rope.value();
        if (auto hybrid = rope_obj["hybrid"].get_object();
            hybrid.error() == simdjson::SUCCESS) {
            simdjson::ondemand::object h = hybrid.value();
            double rotary = 0.0;
            if (get_d(h, "rope_theta", rope_theta) &&
                get_d(h, "partial_rotary_factor", rotary)) {
                top.rope_theta = rope_theta;
                top.partial_rotary_factor = rotary;
            }
        }
    }
    if (top.rope_theta <= 0.0) {
        top.error_msg = "rope_parameters.hybrid is missing rope_theta";
        return top;
    }
    if (!(top.partial_rotary_factor > 0.0 &&
          top.partial_rotary_factor <= 1.0)) {
        top.error_msg = "partial_rotary_factor must be in (0,1]";
        return top;
    }
    top.rotary_dim = static_cast<int>(top.head_dim * top.partial_rotary_factor);
    if (top.rotary_dim <= 0 || top.rotary_dim % 2 != 0 ||
        top.rotary_dim > top.head_dim) {
        top.error_msg = "partial rotary dimensions are invalid";
        return top;
    }
    if (!get_i(root, "bos_token_id", top.bos_id) ||
        !get_i(root, "eos_token_id", top.eos_primary) ||
        !get_i(root, "pad_token_id", top.pad_id)) {
        top.error_msg = "missing bos/eos/pad token id";
        return top;
    }
    std::vector<int> eos_ids;
    eos_ids.push_back(top.eos_primary);
    config::MergeGenerationConfigEos(input_dir, eos_ids);
    top.eos_secondary = -1;
    for (int id : eos_ids)
        if (id != top.eos_primary) {
            top.eos_secondary = id;
            break;
        }
    return top;
}

ZayaTopology LoadZayaTopology(const std::string &model_path)
{
    ZayaTopology top;
    const fs::path path = fs::path(model_path) / "model.index.json";
    const std::string json = ReadWhole(path);
    if (json.empty()) {
        top.error_msg = "cannot read " + path.string();
        return top;
    }
    simdjson::ondemand::parser parser;
    simdjson::padded_string padded(json.data(), json.size());
    simdjson::ondemand::document doc;
    if (parser.iterate(padded).get(doc) != simdjson::SUCCESS) {
        top.error_msg = "model.index.json is not valid JSON";
        return top;
    }
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) {
        top.error_msg = "model.index.json root is not an object";
        return top;
    }
    std::string why;
    if (!ParseIndexGeometry(root, top, why)) {
        top.error_msg = why;
        return top;
    }
    if (auto vr = root["vram"].get_object();
        vr.error() == simdjson::SUCCESS) {
        std::string err;
        if (!ParseVramBlock(json, top.vram, err)) {
            top.error_msg = err;
            return top;
        }
    }
    return top;
}

arrow::Status WriteZayaModelIndex(const std::string &output_root,
                                  const ZayaTopology &top)
{
    std::ostringstream j;
    j << "{\n"
      << "  \"layout\": 2,\n"
      << "  \"model\": \"" << kModelDir << "\",\n"
      << "  \"model_type\": \"zaya1.5-8b-diffusion\",\n"
      << "  \"num_layers\": " << top.num_layers << ",\n"
      << "  \"hidden_size\": " << top.hidden_size << ",\n"
      << "  \"num_attention_heads\": " << top.num_attention_heads << ",\n"
      << "  \"num_key_value_heads\": " << top.num_key_value_heads << ",\n"
      << "  \"head_dim\": " << top.head_dim << ",\n"
      << "  \"q_size\": " << top.q_size << ",\n"
      << "  \"kv_size\": " << top.kv_size << ",\n"
      << "  \"moe_intermediate_size\": " << top.intermediate_size << ",\n"
      << "  \"num_experts\": " << top.num_experts << ",\n"
      << "  \"num_experts_per_tok\": " << top.num_experts_per_tok << ",\n"
      << "  \"router_classes\": " << top.router_classes << ",\n"
      << "  \"router_hidden_size\": " << top.router_hidden_size << ",\n"
      << "  \"cca_time0\": " << top.cca_time0 << ",\n"
      << "  \"cca_time1\": " << top.cca_time1 << ",\n"
      << "  \"conv_kernel_size\": " << top.conv_kernel_size << ",\n"
      << "  \"conv_channels\": " << top.conv_channels << ",\n"
      << "  \"vocab_size\": " << top.vocab_size << ",\n"
      << "  \"rms_norm_eps\": " << absl::StrFormat("%.10g", top.rms_norm_eps)
      << ",\n"
      << "  \"rope_theta\": " << absl::StrFormat("%.10g", top.rope_theta)
      << ",\n"
      << "  \"partial_rotary_factor\": "
      << absl::StrFormat("%.10g", top.partial_rotary_factor) << ",\n"
      << "  \"rotary_dim\": " << top.rotary_dim << ",\n"
      << "  \"max_position_embeddings\": " << top.max_position_embeddings
      << ",\n"
      << "  \"bos_token_id\": " << top.bos_id << ",\n"
      << "  \"pad_token_id\": " << top.pad_id << ",\n"
      << "  \"eos_token_ids\": [" << top.eos_primary;
    if (top.eos_secondary >= 0) j << ", " << top.eos_secondary;
    j << "],\n  \"layer_types\": [";
    for (size_t i = 0; i < top.layer_types.size(); ++i) {
        if (i) j << ", ";
        j << "\"" << top.layer_types[i] << "\"";
    }
    j << "],\n"
      << "  \"tokenizer_kind\": 11,\n"
      << "  \"active_tensors\": " << top.active_tensors << ",\n"
      << "  \"speculative_tensors\": " << top.speculative_tensors << ",\n"
      << "  \"speculative\": [";
    for (size_t i = 0; i < top.speculative_names.size(); ++i) {
        if (i) j << ", ";
        j << "\"" << top.speculative_names[i] << "\"";
    }
    j << "],\n"
      << "  \"total_source_tensors\": " << top.total_source_tensors << ",\n"
      << "  \"expert_tensor_count\": " << top.expert_tensor_count << ",\n"
      << "  \"nvfp4_tensor_count\": " << top.nvfp4_tensor_count << ",\n"
      << "  \"int8_tensor_count\": " << top.int8_tensor_count << ",\n"
      << "  \"residual_nvfp4_tensors\": " << (top.nvfp4_tensor_count / 2)
      << ",\n"
      << "  \"total_pinned_tensors\": " << top.total_pinned_tensors << ",\n"
      << FormatVramJson(top.vram) << "\n"
      << "}\n";
    return WriteWhole(fs::path(output_root) / "model.index.json", j.str());
}

arrow::Status ConvertZayaModel(const std::string &input_dir,
                              const std::string &output_root)
{
    return ConvertZayaModel(input_dir, output_root, CodecProfile::kDefault);
}

arrow::Status ConvertZayaModel(const std::string &input_dir,
                              const std::string &output_root,
                              CodecProfile profile)
{
    if (profile == CodecProfile::kDefault)
        profile = CodecProfile::kNvFp4;
    if (profile != CodecProfile::kNvFp4 &&
        profile != CodecProfile::kInt8W8A16)
        return arrow::Status::Invalid(
            "zaya implements only nvfp4 and int8-w8a16; got ",
            CodecProfileName(profile));
    const bool int8 = profile == CodecProfile::kInt8W8A16;

    ZayaTopology top = ParseZayaConfig(input_dir);
    if (!top.error_msg.empty())
        return arrow::Status::Invalid("zaya config error: ", top.error_msg);
    if (!SyntheticGeometryAllowed()) {
        std::string why;
        if (!CheckFrozen(top, why))
            return arrow::Status::Invalid("zaya frozen geometry mismatch: ", why);
    }

    SafetensorsModel model = scan_directory(input_dir);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards found in ",
                                      input_dir);

    struct SrcRef {
        const SafetensorsModel::Shard *shard = nullptr;
        const TensorInfo *tensor = nullptr;
    };
    std::vector<SrcRef> raw;
    std::vector<SrcRef> speculative;
    std::vector<SrcRef> expert_gate_up(static_cast<size_t>(top.num_layers));
    std::vector<SrcRef> expert_down(static_cast<size_t>(top.num_layers));
    std::vector<int> raw_per_layer(static_cast<size_t>(top.num_layers), 0);
    std::vector<int> expert_fused_per_layer(
        static_cast<size_t>(top.num_layers), 0);

    for (const auto &shard : model.shards) {
        for (const auto &t : shard.tensors) {
            const ParsedZayaTensor p = classify_zaya_tensor(t.name);
            if (p.kind == ZayaTensorKind::Unknown)
                return arrow::Status::Invalid(
                    "unrecognized tensor in zaya checkpoint: ", t.name);
            if (p.kind == ZayaTensorKind::Speculative) {
                if (!ValidateRawShape(p, t, top))
                    return arrow::Status::Invalid(
                        "speculative tensor has wrong dtype/shape: ", t.name);
                speculative.push_back({&shard, &t});
                continue;
            }
            if (!ValidateRawShape(p, t, top))
                return arrow::Status::Invalid(
                    "tensor has wrong dtype/shape for its class: ", t.name);
            if (p.layer < 0) {
                raw.push_back({&shard, &t});
                continue;
            }
            if (p.layer >= top.num_layers)
                return arrow::Status::Invalid("tensor has invalid layer: ",
                                              t.name);
            if (zaya_tensor_is_routed_expert(p.kind)) {
                auto &dst = p.kind == ZayaTensorKind::ExpertsGateUp
                                ? expert_gate_up[static_cast<size_t>(p.layer)]
                                : expert_down[static_cast<size_t>(p.layer)];
                if (dst.tensor != nullptr)
                    return arrow::Status::Invalid(
                        "duplicate fused expert tensor: ", t.name);
                dst = {&shard, &t};
                ++expert_fused_per_layer[static_cast<size_t>(p.layer)];
            } else {
                raw.push_back({&shard, &t});
                ++raw_per_layer[static_cast<size_t>(p.layer)];
            }
        }
    }

    int active = 0;
    for (const auto &shard : model.shards)
        for (const auto &t : shard.tensors)
            if (classify_zaya_tensor(t.name).kind != ZayaTensorKind::Speculative)
                ++active;
    top.active_tensors = active;
    top.speculative_tensors = static_cast<int>(speculative.size());
    top.total_source_tensors = top.active_tensors + top.speculative_tensors;
    top.expert_tensor_count = 0;
    for (int n : expert_fused_per_layer) top.expert_tensor_count += n;
    top.nvfp4_tensor_count =
        int8 ? 0 : top.num_layers * top.num_experts * 3 * 2;
    top.int8_tensor_count =
        int8 ? (top.num_layers * top.num_experts * 3 +
                top.num_layers * 5 + 1)
             : 0;
    // The source tensor inventory is the same; residual matrices are counted
    // by nvfp4_tensor_count, not as separate pinned source tensors.
    top.total_pinned_tensors = top.active_tensors;
    if (top.speculative_tensors != frozen::kSpeculativeTensors) {
        return arrow::Status::Invalid(
            "expected 3 speculative tensors, found ",
            top.speculative_tensors);
    }
    if (!SyntheticGeometryAllowed()) {
        if (top.active_tensors != frozen::kSourceActiveTensors)
            return arrow::Status::Invalid(
                "active tensor count ", top.active_tensors,
                " != frozen ", frozen::kSourceActiveTensors);
        if (top.expert_tensor_count != frozen::kLayers * 2)
            return arrow::Status::Invalid(
                "fused expert tensor count ", top.expert_tensor_count,
                " != ", frozen::kLayers * 2);
        for (int l = 0; l < top.num_layers; ++l) {
            if (raw_per_layer[static_cast<size_t>(l)] == 0)
                return arrow::Status::Invalid("layer ", l,
                                              " has no non-expert tensors");
            if (expert_fused_per_layer[static_cast<size_t>(l)] != 2)
                return arrow::Status::Invalid(
                    "layer ", l, " does not have both fused expert tensors");
        }
    } else {
        for (int l = 0; l < top.num_layers; ++l) {
            if (raw_per_layer[static_cast<size_t>(l)] == 0)
                return arrow::Status::Invalid("layer ", l,
                                              " has no non-expert tensors");
            if (expert_fused_per_layer[static_cast<size_t>(l)] != 2)
                return arrow::Status::Invalid(
                    "layer ", l, " does not have both fused expert tensors");
        }
    }

    ARROW_RETURN_NOT_OK(
        integrity::VerifyTensorDescriptors(input_dir, model));

    // Tokenizer and template are inputs to the artifact; verify the tokenizer
    // before any weight payload is written.
    const fs::path base(output_root);
    const fs::path pinned_dir = base / "pinned";
    integrity::TokenizerSpecialIds required{
        .bos_required = false, .eos_required = true, .pad_required = true};
    TokenizerSpecialPolicy tok_policy;
    tok_policy.bos_id = -1;  // the chat template spells <bos>, no auto-BOS
    tok_policy.eos_id = top.eos_primary;
    tok_policy.pad_id = top.pad_id;
    tok_policy.pretokenizer = 9;  // raw-text BPE / byte fallback -> kind 11
    const fs::path tokenizer_json = fs::path(input_dir) / "tokenizer.json";
    if (fs::exists(tokenizer_json)) {
        ARROW_RETURN_NOT_OK(integrity::PrepareTokenizerBeforeWrite(
            input_dir, pinned_dir, required, tok_policy));
    } else if (!SyntheticGeometryAllowed()) {
        return arrow::Status::Invalid("tokenizer.json not found in ", input_dir);
    }

    std::error_code ec;
    fs::create_directories(pinned_dir, ec);

    std::vector<TensorRecord> global_raw;
    absl::btree_map<int, std::vector<TensorRecord>> raw_by_layer;
    auto append_records = [&](std::vector<TensorRecord> &dst,
                              const SrcRef &ref) -> arrow::Status {
        const auto &t = *ref.tensor;
        auto data = ReadTensorData(input_dir, *ref.shard, t);
        if (data.empty() || static_cast<int64_t>(data.size()) != t.byte_size())
            return arrow::Status::IOError("failed to read tensor ", t.name);
        const ParsedZayaTensor p = classify_zaya_tensor(t.name);
        if (int8 && zaya_tensor_is_int8(p.kind)) {
            if (t.shape.size() != 2)
                return arrow::Status::Invalid(
                    "int8 tensor is not rank-2: ", t.name);
            int8q::Int8BlockPlan plan;
            std::vector<uint8_t> codes, scale_f32;
            if (!int8q::QuantizeWeightToPlaneBlocked(
                    data.data(), t.numel(), t.dtype, t.shape, plan, codes,
                    scale_f32))
                return arrow::Status::IOError(
                    "int8 quantization failed for ", t.name);
            TensorRecord w;
            w.name = t.name;
            w.dtype = "I8";
            w.shape = t.shape;
            w.data = std::move(codes);
            TensorRecord sc;
            sc.name = t.name + ".scale";
            sc.dtype = "F32";
            sc.shape = {t.shape[0]};
            sc.data = std::move(scale_f32);
            dst.push_back(std::move(w));
            dst.push_back(std::move(sc));
            if (plan.blocks_used > 1)
                lsxcommon::log::info(absl::StrFormat(
                    "zaya int8 %s: %d rows in %d blocks (window %lld MiB)",
                    t.name.c_str(), static_cast<int>(t.shape[0]),
                    plan.blocks_used,
                    static_cast<long long>(plan.peak_device_bytes >> 20)));
            return arrow::Status::OK();
        }
        TensorRecord r;
        r.name = t.name;
        r.dtype = t.dtype;
        r.shape = t.shape;
        r.data = std::move(data);
        dst.push_back(std::move(r));
        return arrow::Status::OK();
    };
    for (const auto &ref : raw) {
        const auto &t = *ref.tensor;
        if (classify_zaya_tensor(t.name).layer < 0)
            ARROW_RETURN_NOT_OK(append_records(global_raw, ref));
        else
            ARROW_RETURN_NOT_OK(append_records(
                raw_by_layer[classify_zaya_tensor(t.name).layer], ref));
    }
    if (!global_raw.empty())
        ARROW_RETURN_NOT_OK(WriteBatch(PinnedSchema::MakeBatch(global_raw),
                                       pinned_dir / "global.arrow"));
    for (auto &[layer, records] : raw_by_layer)
        ARROW_RETURN_NOT_OK(WriteBatch(
            PinnedSchema::MakeBatch(records),
            pinned_dir / absl::StrCat("layer_", layer, ".arrow")));

    // Speculative tensors (the diffusion draft heads): counted, validated
    // against the frozen geometry and RECORDED by name in model.index.json, but
    // no plane is written for them. v1 ships no ballast — `lsxforge --verify`
    // refuses a file the load path cannot reach, and the artifact's codec mask
    // must mean "the codecs of the planes in this artifact" with no
    // stored-vs-executed distinction. The index therefore states the boundary
    // explicitly: these keys exist in the checkpoint, they are not in this
    // artifact, and the AR engine never executes them.
    for (const auto &ref : speculative)
    {
        top.speculative_names.push_back(ref.tensor->name);
        // Read once so a truncated/missing draft tensor is a conversion error
        // rather than a silent gap in the accounting.
        auto data = ReadTensorData(input_dir, *ref.shard, *ref.tensor);
        if (data.empty() ||
            static_cast<int64_t>(data.size()) != ref.tensor->byte_size())
            return arrow::Status::IOError("failed to read speculative tensor ",
                                          ref.tensor->name);
    }

    // Routed experts: fused source [E, 2I, H] / [E, H, I] -> one NVFP4
    // ExpertSchema record per expert, w1=gate, w2=down, w3=up.
    const int H = top.hidden_size;
    const int I = top.intermediate_size;
    const int E = top.num_experts;
    const int64_t gate_up_elems = static_cast<int64_t>(2) * I * H;
    const int64_t gate_elems = static_cast<int64_t>(I) * H;
    const int64_t down_elems = static_cast<int64_t>(H) * I;
    auto quantize_i8 = [&](const std::vector<uint8_t> &bytes, int64_t rows,
                           int64_t cols, std::vector<uint8_t> &q,
                           std::vector<uint8_t> &scale_f32) {
        int8q::Int8BlockPlan plan;
        return int8q::QuantizeWeightToPlaneBlocked(
            bytes.data(), rows * cols, "BF16", {rows, cols}, plan, q,
            scale_f32);
    };
    int64_t expert_done = 0;
    const int64_t expert_total =
        static_cast<int64_t>(top.num_layers) * top.num_experts;
    for (int l = 0; l < top.num_layers; ++l) {
        const auto &gu = expert_gate_up[static_cast<size_t>(l)];
        const auto &dn = expert_down[static_cast<size_t>(l)];
        if (!gu.tensor || !dn.tensor)
            return arrow::Status::Invalid("missing fused expert tensors at layer ",
                                          l);
        for (int e = 0; e < E; ++e) {
            const int64_t gu_off =
                static_cast<int64_t>(e) * gate_up_elems * 2;
            auto gate_bytes = ReadTensorRangeChecked(
                *gu.shard, *gu.tensor, gu_off, gate_elems * 2, input_dir);
            if (!gate_bytes.ok())
                return arrow::Status::IOError(
                    "gate slice read failed: ", gate_bytes.detail);
            auto up_bytes = ReadTensorRangeChecked(
                *gu.shard, *gu.tensor, gu_off + gate_elems * 2,
                gate_elems * 2, input_dir);
            if (!up_bytes.ok())
                return arrow::Status::IOError(
                    "up slice read failed: ", up_bytes.detail);
            auto down_bytes = ReadTensorRangeChecked(
                *dn.shard, *dn.tensor,
                static_cast<int64_t>(e) * down_elems * 2,
                down_elems * 2, input_dir);
            if (!down_bytes.ok())
                return arrow::Status::IOError(
                    "down slice read failed: ", down_bytes.detail);

            if (int8) {
                PackedExpert pe;
                pe.dtype = "I8";
                pe.w1_shape = {I, H};
                pe.w2_shape = {H, I};
                pe.w3_shape = {I, H};
                pe.w1_global_scale = 1.0f;
                pe.w2_global_scale = 1.0f;
                pe.w3_global_scale = 1.0f;
                if (!quantize_i8(gate_bytes.bytes, I, H, pe.w1_packed,
                                 pe.w1_scales) ||
                    !quantize_i8(down_bytes.bytes, H, I, pe.w2_packed,
                                 pe.w2_scales) ||
                    !quantize_i8(up_bytes.bytes, I, H, pe.w3_packed,
                                 pe.w3_scales))
                    return arrow::Status::IOError(
                        "int8 quantization failed for layer ", l,
                        " expert ", e);
                // One profile, one encoding: an int8 tree must not retain a
                // stale residual sibling from a previous NVFP4 conversion.
                std::error_code rm_ec;
                fs::remove(ZayaExpertResidualArrowPath(base, l, e), rm_ec);
                ARROW_RETURN_NOT_OK(
                    WriteExpertArrow(ExpertArrowPath(base, l, e), pe));
                ++expert_done;
                if (expert_total > 0 && expert_done % 64 == 0)
                    lsxcommon::log::info(absl::StrFormat(
                        "zaya experts: %d/%d", static_cast<int>(expert_done),
                        static_cast<int>(expert_total)));
                continue;
            }

            DenseNvfp4Record gate, down, up;
            gate.name = absl::StrCat("model.layers.", l, ".mlp.experts.",
                                     e, ".gate_proj.weight");
            up.name = absl::StrCat("model.layers.", l, ".mlp.experts.",
                                   e, ".up_proj.weight");
            down.name = absl::StrCat("model.layers.", l, ".mlp.experts.",
                                     e, ".down_proj.weight");
            gate.shape = {I, H};
            up.shape = {I, H};
            down.shape = {H, I};
            gate.dtype = up.dtype = down.dtype = "BF16";
            if (!QuantizeSliceBf16(gate_bytes.bytes.data(), gate_elems, gate) ||
                !QuantizeSliceBf16(up_bytes.bytes.data(), gate_elems, up) ||
                !QuantizeSliceBf16(down_bytes.bytes.data(), down_elems, down))
                return arrow::Status::IOError(
                    "NVFP4 quantization failed for layer ", l,
                    " expert ", e);

            // Second NVFP4 plane per projection: w - dequant(base), decoded
            // with acc=true. Same shape/dtype; a separate file so the base
            // record stays byte-identical to a legacy 4-bit-only artifact.
            DenseNvfp4Record gate_res, down_res, up_res;
            gate_res.shape = gate.shape;
            up_res.shape = up.shape;
            down_res.shape = down.shape;
            gate_res.dtype = up_res.dtype = down_res.dtype = "BF16";
            if (!QuantizeSliceBf16Residual(gate_bytes.bytes.data(), gate_elems,
                                           gate, gate_res) ||
                !QuantizeSliceBf16Residual(up_bytes.bytes.data(), gate_elems,
                                           up, up_res) ||
                !QuantizeSliceBf16Residual(down_bytes.bytes.data(), down_elems,
                                           down, down_res))
                return arrow::Status::IOError(
                    "residual NVFP4 quantization failed for layer ", l,
                    " expert ", e);

            PackedExpert pe;
            pe.w1_packed = std::move(gate.packed);
            pe.w1_scales = std::move(gate.scales);
            pe.w1_shape = gate.shape;
            pe.w1_global_scale = gate.global_scale;
            pe.w2_packed = std::move(down.packed);
            pe.w2_scales = std::move(down.scales);
            pe.w2_shape = down.shape;
            pe.w2_global_scale = down.global_scale;
            pe.w3_packed = std::move(up.packed);
            pe.w3_scales = std::move(up.scales);
            pe.w3_shape = up.shape;
            pe.w3_global_scale = up.global_scale;
            ARROW_RETURN_NOT_OK(
                WriteExpertArrow(ExpertArrowPath(base, l, e), pe));

            PackedExpert res;
            res.w1_packed = std::move(gate_res.packed);
            res.w1_scales = std::move(gate_res.scales);
            res.w1_shape = gate_res.shape;
            res.w1_global_scale = gate_res.global_scale;
            res.w2_packed = std::move(down_res.packed);
            res.w2_scales = std::move(down_res.scales);
            res.w2_shape = down_res.shape;
            res.w2_global_scale = down_res.global_scale;
            res.w3_packed = std::move(up_res.packed);
            res.w3_scales = std::move(up_res.scales);
            res.w3_shape = up_res.shape;
            res.w3_global_scale = up_res.global_scale;
            ARROW_RETURN_NOT_OK(WriteExpertArrow(
                ZayaExpertResidualArrowPath(base, l, e), res));

            ++expert_done;
            if (expert_total > 0 && expert_done % 64 == 0)
                lsxcommon::log::info(absl::StrFormat(
                    "zaya experts: %d/%d", static_cast<int>(expert_done),
                    static_cast<int>(expert_total)));
        }
    }

    const fs::path template_src =
        fs::path(input_dir) / "chat_template.jinja";
    if (fs::exists(template_src)) {
        fs::copy_file(template_src, base / "chat_template.jinja",
                      fs::copy_options::overwrite_existing, ec);
        if (ec)
            return arrow::Status::IOError("cannot copy chat template: ",
                                          ec.message());
    }

    // VRAM estimate: all NVFP4 experts are device-resident (the whole set
    // fits on one 32 GB 5090), as are the dense planes.
    VramGeometry vg;
    vg.hidden_dim = top.hidden_size;
    vg.kv_dim = top.kv_size;
    vg.num_attn_layers = top.num_layers;
    vg.num_moe_layers = top.num_layers;
    vg.experts_per_layer = top.num_experts;
    vg.context_length = top.max_position_embeddings;
    std::vector<VramTensorInfo> inventory;
    for (const auto &shard : model.shards)
        for (const auto &t : shard.tensors)
        {
            // The three draft heads are counted and named in the index, but
            // they are not resident planes in a v1 artifact. Billing them
            // here inflated the profile by 1.25 GiB on the real checkpoint.
            if (classify_zaya_tensor(t.name).kind == ZayaTensorKind::Speculative)
                continue;
            inventory.push_back({t.name, t.numel(), t.byte_size(),
                                 t.shape.size() >= 2 ? t.shape[0] : 0});
        }
    VramTensorPolicy vram_policy;
    vram_policy.mem_class =
        +[](const std::string &) { return VramTensorClass::Resident; };
    if (int8) {
        vram_policy.is_int8 = +[](const std::string &n) {
            return zaya_tensor_is_int8(classify_zaya_tensor(n).kind);
        };
    } else {
        vram_policy.is_nvfp4 = +[](const std::string &n) {
            return zaya_tensor_is_nvfp4(classify_zaya_tensor(n).kind);
        };
        vram_policy.has_residual = vram_policy.is_nvfp4;
    }
    top.vram = EstimateVram(inventory, vram_policy, vg);
    return WriteZayaModelIndex(output_root, top);
}

} // namespace zaya
} // namespace lsxcommon

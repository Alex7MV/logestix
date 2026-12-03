#include "lsxcommon/qwen_dense_convert.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/converter.h"
#include "lsxcommon/int8_quant.h"
#include "lsxcommon/log.h"

#include <simdjson.h>

#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <regex>
#include <sstream>
#include <absl/container/btree_map.h>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <absl/strings/numbers.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

namespace lsxcommon::qwen {

// ── Classifier ──────────────────────────────────────────────────────────────

namespace {

std::optional<ParsedTensor> match_layer(
    const std::string &name, const std::regex &re, TensorKind kind)
{
    std::smatch m;
    if (!std::regex_match(name, m, re)) return std::nullopt;
    ParsedTensor p;
    p.kind = kind;
    if (!absl::SimpleAtoi(m[1].str(), &p.layer)) return std::nullopt;
    return p;
}

std::string layer_regex(const std::string &suffix)
{
    return R"((?:model\.)?language_model\.layers\.(\d+)\.)" + suffix;
}

// Pre-compiled regex patterns (constructed once at first use, then reused).
std::regex &re_embed()   { static auto r = std::regex(R"(model\.language_model\.embed_tokens\.weight$)"); return r; }
std::regex &re_final()   { static auto r = std::regex(R"(model\.language_model\.norm\.weight$)"); return r; }

std::regex &re_linear(const std::string &s) {
    static absl::flat_hash_map<std::string, std::regex> cache;
    auto it = cache.find(s);
    if (it == cache.end())
        it = cache.emplace(s, std::regex(layer_regex(s))).first;
    return it->second;
}

// Generate full expected tensor names for a Qwen config.
std::vector<std::string> generate_qwen_expected_names(const QwenTopology &top)
{
    std::vector<std::string> expected;

    // Global.
    expected.push_back("model.language_model.embed_tokens.weight");
    expected.push_back("lm_head.weight");
    expected.push_back("model.language_model.norm.weight");

    // Per layer.
    for (int l = 0; l < top.num_layers; ++l) {
        std::string base = absl::StrCat("model.language_model.layers.", l, ".");

        // Common to both linear and full attention.
        expected.push_back(base + "input_layernorm.weight");
        expected.push_back(base + "post_attention_layernorm.weight");
        expected.push_back(base + "mlp.gate_proj.weight");
        expected.push_back(base + "mlp.up_proj.weight");
        expected.push_back(base + "mlp.down_proj.weight");

        bool linear = (static_cast<size_t>(l) < top.layer_types.size() &&
                       top.layer_types[static_cast<size_t>(l)] == "linear_attention");
        if (linear) {
            expected.push_back(base + "linear_attn.in_proj_qkv.weight");
            expected.push_back(base + "linear_attn.in_proj_z.weight");
            expected.push_back(base + "linear_attn.in_proj_b.weight");
            expected.push_back(base + "linear_attn.in_proj_a.weight");
            expected.push_back(base + "linear_attn.out_proj.weight");
            expected.push_back(base + "linear_attn.conv1d.weight");
            expected.push_back(base + "linear_attn.norm.weight");
            expected.push_back(base + "linear_attn.A_log");
            expected.push_back(base + "linear_attn.dt_bias");
        } else {
            expected.push_back(base + "self_attn.q_proj.weight");
            expected.push_back(base + "self_attn.k_proj.weight");
            expected.push_back(base + "self_attn.v_proj.weight");
            expected.push_back(base + "self_attn.o_proj.weight");
            expected.push_back(base + "self_attn.q_norm.weight");
            expected.push_back(base + "self_attn.k_norm.weight");
        }
    }
    return expected;
}

// Collect present tensor names (classified, non-MTP/Visual) + layer set.
void collect_qwen_present(
    const SafetensorsModel &model,
    std::vector<std::string> &present_names,
    absl::flat_hash_set<int> &present_layers)
{
    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            auto p = classify_qwen_tensor(t.name);
            if (p.kind == TensorKind::Unknown ||
                p.kind == TensorKind::MTP ||
                p.kind == TensorKind::Visual)
                continue;
            present_names.push_back(t.name);
            if (p.layer >= 0)
                present_layers.insert(p.layer);
        }
    }
}

// Extract tensor-derived dimensions from classified tensors.
void qwen_derive_actual_shapes(const SafetensorsModel &model,
    int &vocab, int &hidden, int &intermediate, int &tensor_layers)
{
    int max_layer = -1;
    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            auto p = classify_qwen_tensor(t.name);
            if (p.kind == TensorKind::Unknown ||
                p.kind == TensorKind::MTP ||
                p.kind == TensorKind::Visual)
                continue;
            if (p.layer >= 0)
                max_layer = std::max(max_layer, p.layer);

            if (t.shape.size() < 2) continue;
            int in_dim = static_cast<int>(t.shape[0]);
            int out_dim = static_cast<int>(t.shape[1]);
            switch (p.kind) {
            case TensorKind::Embed:
            case TensorKind::LmHead:
                vocab = in_dim;
                if (!hidden) hidden = out_dim;
                break;
            case TensorKind::MlpGate:
                // gate_proj.weight is [intermediate_size, hidden_size].
                intermediate = in_dim;
                hidden = out_dim;
                break;
            default:
                break;
            }
        }
    }
    tensor_layers = max_layer + 1;
}

} // namespace

ParsedTensor classify_qwen_tensor(const std::string &name)
{
    using K = TensorKind;

    if (std::regex_match(name, re_embed()))
        return {K::Embed, -1};
    if (name == "lm_head.weight") return {K::LmHead, -1};
    if (std::regex_match(name, re_final()))
        return {K::FinalNorm, -1};

    if (name.rfind("mtp.", 0) == 0) return {K::MTP, -1};
    if (name.rfind("visual.", 0) == 0 || name.rfind("model.visual.", 0) == 0)
        return {K::Visual, -1};

    auto P = [&](K kind, const std::string &suffix) -> std::optional<ParsedTensor> {
        return match_layer(name, re_linear(suffix), kind);
    };

    if (auto p = P(K::LinearAttnQkv,   R"(linear_attn\.in_proj_qkv\.weight$)"))   return *p;
    if (auto p = P(K::LinearAttnZ,     R"(linear_attn\.in_proj_z\.weight$)"))     return *p;
    if (auto p = P(K::LinearAttnB,     R"(linear_attn\.in_proj_b\.weight$)"))     return *p;
    if (auto p = P(K::LinearAttnA,     R"(linear_attn\.in_proj_a\.weight$)"))     return *p;
    if (auto p = P(K::LinearAttnOut,   R"(linear_attn\.out_proj\.weight$)"))      return *p;
    if (auto p = P(K::LinearAttnConv,  R"(linear_attn\.conv1d\.weight$)"))        return *p;
    if (auto p = P(K::LinearAttnNorm,  R"(linear_attn\.norm\.weight$)"))          return *p;
    if (auto p = P(K::LinearAttnA_log, R"(linear_attn\.A_log$)"))                 return *p;
    if (auto p = P(K::LinearAttnDt,    R"(linear_attn\.dt_bias$)"))               return *p;

    if (auto p = P(K::FullAttnQ,       R"(self_attn\.q_proj\.weight$)"))          return *p;
    if (auto p = P(K::FullAttnK,       R"(self_attn\.k_proj\.weight$)"))          return *p;
    if (auto p = P(K::FullAttnV,       R"(self_attn\.v_proj\.weight$)"))          return *p;
    if (auto p = P(K::FullAttnO,       R"(self_attn\.o_proj\.weight$)"))          return *p;
    if (auto p = P(K::FullAttnQNorm,   R"(self_attn\.q_norm\.weight$)"))          return *p;
    if (auto p = P(K::FullAttnKNorm,   R"(self_attn\.k_norm\.weight$)"))          return *p;

    if (auto p = P(K::MlpGate,         R"(mlp\.gate_proj\.weight$)"))             return *p;
    if (auto p = P(K::MlpUp,           R"(mlp\.up_proj\.weight$)"))               return *p;
    if (auto p = P(K::MlpDown,         R"(mlp\.down_proj\.weight$)"))             return *p;
    if (auto p = P(K::InputNorm,       R"(input_layernorm\.weight$)"))            return *p;
    if (auto p = P(K::PostNorm,        R"(post_attention_layernorm\.weight$)"))   return *p;

    return {K::Unknown, -1};
}

bool qwen_tensor_is_nvfp4(TensorKind kind)
{
    switch (kind) {
    case TensorKind::Embed:
    case TensorKind::LmHead:
    case TensorKind::LinearAttnQkv:
    case TensorKind::LinearAttnZ:
    case TensorKind::LinearAttnB:
    case TensorKind::LinearAttnA:
    case TensorKind::LinearAttnOut:
    case TensorKind::FullAttnQ:
    case TensorKind::FullAttnK:
    case TensorKind::FullAttnV:
    case TensorKind::FullAttnO:
    case TensorKind::MlpGate:
    case TensorKind::MlpUp:
    case TensorKind::MlpDown:
        return true;
    default:
        return false;
    }
}

// ── Topology ────────────────────────────────────────────────────────────────

QwenTopology load_qwen_topology(const std::string &index_path)
{
    QwenTopology top;
    std::ifstream f(index_path);
    if (!f) return top;
    std::string json((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json.data(), json.size());
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS) return top;
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) return top;

    auto get_int = [&](const char *k, int dflt) {
        int64_t v;
        simdjson::ondemand::value x;
        if (root[k].get(x) != simdjson::SUCCESS || x.get_int64().get(v) != simdjson::SUCCESS)
            return dflt;
        return static_cast<int>(v);
    };
    auto get_dbl = [&](const char *k, double dflt) {
        if (auto x = root[k].get_double(); x.error() == simdjson::SUCCESS) return x.value();
        return dflt;
    };

    top.num_layers = get_int("num_layers", 0);
    top.hidden_size = get_int("hidden_size", 0);
    top.intermediate_size = get_int("intermediate_size", 0);
    top.vocab_size = get_int("vocab_size", 0);
    top.num_attention_heads = get_int("num_attention_heads", 0);
    top.num_key_value_heads = get_int("num_key_value_heads", 0);
    top.head_dim = get_int("head_dim", 0);
    top.linear_num_key_heads = get_int("linear_num_key_heads", 0);
    top.linear_num_value_heads = get_int("linear_num_value_heads", 0);
    top.linear_key_head_dim = get_int("linear_key_head_dim", 0);
    top.linear_value_head_dim = get_int("linear_value_head_dim", 0);
    top.linear_conv_kernel_dim = get_int("linear_conv_kernel_dim", 0);
    top.rms_norm_eps = get_dbl("rms_norm_eps", 1e-6);
    top.partial_rotary_factor = get_dbl("partial_rotary_factor", 0.25);
    top.rope_theta = get_dbl("rope_theta", 10000000.0);
    top.total_pinned_tensors = get_int("total_pinned_tensors", 0);

    if (auto arr = root["layer_types"].get_array(); arr.error() == simdjson::SUCCESS) {
        for (auto v : arr.value()) {
            std::string_view sv;
            if (v.get_string().get(sv) == simdjson::SUCCESS)
                top.layer_types.emplace_back(sv);
        }
    }

    std::string verr;
    if (!ParseVramBlock(json, top.vram, verr)) {
        QwenTopology failed;   // plain reset: defaults + error_msg
        failed.error_msg = verr;
        return failed;
    }
    return top;
}

// VRAM profile recompute for an already-converted Qwen model (migration of
// index files produced before the mandatory "vram" block).
arrow::Status RecomputeQwenVram(const std::string &input_path,
                                const std::string &output_root)
{
    namespace fs = std::filesystem;
    auto idx = fs::path(output_root) / "model.index.json";
    std::ifstream f(idx);
    if (!f) return arrow::Status::IOError("cannot open ", idx.string());
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());

    auto model = lsxcommon::scan_directory(input_path);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards found in ",
                                      input_path);

    // Lenient geometry read (the old index has no "vram", so the strict
    // load_qwen_topology would reject it).
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json.data(), json.size());
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS)
        return arrow::Status::Invalid("JSON parse error in ", idx.string());
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS)
        return arrow::Status::Invalid("expected JSON object in ",
                                      idx.string());
    QwenTopology top;
    {
        int64_t v;
        if (root["num_layers"].get_int64().get(v) == simdjson::SUCCESS)
            top.num_layers = static_cast<int>(v);
        if (root["hidden_size"].get_int64().get(v) == simdjson::SUCCESS)
            top.hidden_size = static_cast<int>(v);
        if (root["num_key_value_heads"].get_int64().get(v) == simdjson::SUCCESS)
            top.num_key_value_heads = static_cast<int>(v);
        if (root["head_dim"].get_int64().get(v) == simdjson::SUCCESS)
            top.head_dim = static_cast<int>(v);
        if (auto arr = root["layer_types"].get_array();
            arr.error() == simdjson::SUCCESS) {
            for (auto x : arr.value()) {
                std::string_view sv;
                if (x.get_string().get(sv) == simdjson::SUCCESS)
                    top.layer_types.emplace_back(sv);
            }
        }
    }

    VramGeometry vg;
    vg.hidden_dim = top.hidden_size;
    vg.kv_dim = top.head_dim > 0
        ? top.head_dim * top.num_key_value_heads : 0;
    int full_attn_layers = 0;
    for (const auto &lt : top.layer_types)
        if (lt == "full_attention") ++full_attn_layers;
    vg.num_attn_layers = full_attn_layers;
    vg.context_length = ReadContextLength(
        (fs::path(input_path) / "config.json").string());

    std::vector<VramTensorInfo> vram_inventory;
    for (const auto &shard : model.shards)
        for (const auto &t : shard.tensors)
            vram_inventory.push_back({t.name, t.numel(), t.byte_size()});

    // Qwen is dense: no routed experts, mem_class stays nullptr.
    VramProfile profile = EstimateVram(vram_inventory,
        {+[](const std::string &n) {
             return qwen_tensor_is_nvfp4(classify_qwen_tensor(n).kind);
         },
         nullptr},
        vg);
    lsxcommon::log::info(absl::StrFormat(
        "VRAM profile recomputed: min=%s optimal=%s max=%s (ctx=%d)",
        FormatBytesHuman(profile.min_bytes),
        FormatBytesHuman(profile.optimal_bytes),
        FormatBytesHuman(profile.max_bytes),
        profile.context_tokens));

    std::ofstream out(idx, std::ios::trunc);
    if (!out) return arrow::Status::IOError("cannot write ", idx.string());
    out << ReplaceVramBlock(json, profile);
    return arrow::Status::OK();
}

arrow::Status WriteQwenModelIndex(const std::string &output_root, const QwenTopology &top)
{
    namespace fs = std::filesystem;
    auto dir = fs::path(output_root);
    if (!fs::exists(dir)) {
        auto st = fs::create_directories(dir);
        if (!st) return arrow::Status::IOError("cannot create ", dir.string());
    }

    std::string model_name = "Qwen3.5-9B";
    if (top.hidden_size == 5120 && top.num_layers == 64 &&
        top.num_attention_heads == 24 && top.linear_num_value_heads == 48)
        model_name = "Qwen3.8-27B";

    std::ostringstream j;
    j << "{\n"
      << "  \"layout\": 2,\n"
      << "  \"model\": \"" << model_name << "\",\n"
      << "  \"num_layers\": " << top.num_layers
      << ",\n  \"layer_types\": [";
    for (size_t i = 0; i < top.layer_types.size(); ++i) {
        if (i) j << ",";
        j << "\"" << top.layer_types[i] << "\"";
    }
    j << "]"
      << ",\n  \"hidden_size\": " << top.hidden_size
      << ",\n  \"intermediate_size\": " << top.intermediate_size
      << ",\n  \"vocab_size\": " << top.vocab_size
      << ",\n  \"num_attention_heads\": " << top.num_attention_heads
      << ",\n  \"num_key_value_heads\": " << top.num_key_value_heads
      << ",\n  \"head_dim\": " << top.head_dim
      << ",\n  \"linear_num_key_heads\": " << top.linear_num_key_heads
      << ",\n  \"linear_num_value_heads\": " << top.linear_num_value_heads
      << ",\n  \"linear_key_head_dim\": " << top.linear_key_head_dim
      << ",\n  \"linear_value_head_dim\": " << top.linear_value_head_dim
      << ",\n  \"linear_conv_kernel_dim\": " << top.linear_conv_kernel_dim
      << ",\n  \"rms_norm_eps\": " << top.rms_norm_eps
      << ",\n  \"partial_rotary_factor\": " << top.partial_rotary_factor
      << ",\n  \"rope_theta\": " << top.rope_theta
      << ",\n  \"total_pinned_tensors\": " << top.total_pinned_tensors
      << ",\n" << FormatVramJson(top.vram)
      << "\n}";

    std::ofstream out(dir / "model.index.json");
    out << j.str();
    return arrow::Status::OK();
}

// ── Converter ──────────────────────────────────────────────────────────────

arrow::Status ConvertQwenModel(const std::string &input_path, const std::string &output_root,
                              lsxcommon::CodecProfile profile, QwenConversionStats *stats)
{
    namespace fs = std::filesystem;

    // ONE branch for the weight encoding (design §2.6); see the phi twin.
    const bool quantize = lsxcommon::ProfileUsesNvfp4Weights(profile);
    const bool int8_weights = profile == lsxcommon::CodecProfile::kInt8W8A16;
    lsxcommon::log::info(absl::StrFormat(
        "qwen conversion: codec profile '%s' (%s weights)",
        lsxcommon::CodecProfileName(profile),
        quantize ? "NVFP4-packed" : "passthrough"));

    auto model = lsxcommon::scan_directory(input_path);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards found in ", input_path);

    // Determine layer count from tensor names.
    int max_layer = -1;
    absl::btree_map<int, std::string> layer_type;  // layer -> linear_attention | full_attention
    for (auto &shard : model.shards)
        for (auto &t : shard.tensors) {
            auto p = classify_qwen_tensor(t.name);
            if (p.kind == TensorKind::Unknown) continue;
            if (p.layer >= 0) {
                max_layer = std::max(max_layer, p.layer);
                if (p.kind == TensorKind::LinearAttnQkv)
                    layer_type[p.layer] = "linear_attention";
                else if (p.kind == TensorKind::FullAttnQ)
                    layer_type[p.layer] = "full_attention";
            }
        }
    if (max_layer < 0)
        return arrow::Status::Invalid("no recognized layer tensors in ", input_path);

    QwenTopology top;
    top.num_layers = max_layer + 1;
    for (int l = 0; l < top.num_layers; ++l) {
        auto it = layer_type.find(l);
        top.layer_types.push_back(it != layer_type.end() ? it->second : "linear_attention");
    }

    // If config.json is present, it is the authoritative geometry source
    // (matches the real artifact). Otherwise fall back to shape inference.
    auto read_cfg = [](const std::string &path, QwenTopology &t) {
        std::ifstream cf(path);
        if (!cf) return false;
        std::string cj((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
        simdjson::ondemand::parser cp;
        simdjson::ondemand::document cd;
        simdjson::padded_string cpj(cj.data(), cj.size());
        if (cp.iterate(cpj).get(cd) != simdjson::SUCCESS) return false;

        auto get_i = [&](simdjson::ondemand::object &o, const char *k, int dflt) {
            int64_t v;
            if (o[k].get_int64().get(v) != simdjson::SUCCESS) return dflt;
            return static_cast<int>(v);
        };
        auto get_d = [&](simdjson::ondemand::object &o, const char *k, double dflt) {
            simdjson::ondemand::value x;
            if (o[k].get(x) != simdjson::SUCCESS) return dflt;
            if (auto d = x.get_double(); d.error() == simdjson::SUCCESS) return d.value();
            if (auto i = x.get_int64(); i.error() == simdjson::SUCCESS) return (double)i.value();
            return dflt;
        };
        auto rope_d = [&](simdjson::ondemand::object &o, const char *k, double dflt) {
            return get_d(o, k, dflt);
        };

        if (auto root = cd.get_object(); root.error() == simdjson::SUCCESS) {
            simdjson::ondemand::object top_obj = root.value();
            // Qwen3.5 nests geometry under text_config.
            simdjson::ondemand::object src = top_obj;
            if (auto tc = top_obj["text_config"].get_object(); tc.error() == simdjson::SUCCESS)
                src = tc.value();

            t.hidden_size = get_i(src, "hidden_size", t.hidden_size);
            t.intermediate_size = get_i(src, "intermediate_size", t.intermediate_size);
            t.vocab_size = get_i(src, "vocab_size", t.vocab_size);
            t.num_layers = get_i(src, "num_hidden_layers", t.num_layers);
            t.num_attention_heads = get_i(src, "num_attention_heads", t.num_attention_heads);
            t.num_key_value_heads = get_i(src, "num_key_value_heads", t.num_key_value_heads);
            t.head_dim = get_i(src, "head_dim", t.head_dim);
            if (t.head_dim == 0 && t.num_attention_heads > 0 && t.hidden_size > 0)
                t.head_dim = t.hidden_size / t.num_attention_heads;
            t.linear_num_key_heads = get_i(src, "linear_num_key_heads", t.linear_num_key_heads);
            t.linear_num_value_heads = get_i(src, "linear_num_value_heads", t.linear_num_value_heads);
            t.linear_key_head_dim = get_i(src, "linear_key_head_dim", t.linear_key_head_dim);
            t.linear_value_head_dim = get_i(src, "linear_value_head_dim", t.linear_value_head_dim);
            t.linear_conv_kernel_dim = get_i(src, "linear_conv_kernel_dim", t.linear_conv_kernel_dim);
            t.rms_norm_eps = get_d(src, "rms_norm_eps", t.rms_norm_eps);

            if (auto ro = src["rope_parameters"].get_object(); ro.error() == simdjson::SUCCESS) {
                simdjson::ondemand::object rope = ro.value();
                t.partial_rotary_factor = rope_d(rope, "partial_rotary_factor", t.partial_rotary_factor);
                t.rope_theta = rope_d(rope, "rope_theta", t.rope_theta);
            }

            if (auto lt = src["layer_types"].get_array(); lt.error() == simdjson::SUCCESS) {
                t.layer_types.clear();
                for (auto v : lt.value()) {
                    std::string_view sv;
                    if (v.get_string().get(sv) == simdjson::SUCCESS)
                        t.layer_types.emplace_back(sv);
                }
            }
            return true;
        }
        return false;
    };

    auto cfg_path = fs::path(input_path) / "config.json";
    // (2) config.json is mandatory and authoritative for geometry.
    if (!fs::exists(cfg_path))
        return arrow::Status::Invalid("config.json not found in ", input_path);
    if (!read_cfg(cfg_path.string(), top))
        return arrow::Status::Invalid("failed to parse ", cfg_path.string());

    // Capture the config-declared layer count for the geometry cross-check,
    // then keep the tensor-derived count as the operational topology.
    int cfg_num_layers = top.num_layers;
    top.num_layers = max_layer + 1;

    // (3) Every source descriptor must be coherent before any output is
    // written. The payload is not read here: the tensors this converter needs
    // are read next, and reading them twice was a second pass over the weights.
    ARROW_RETURN_NOT_OK(integrity::VerifyTensorDescriptors(input_path, model));

    // (4) Every expected Qwen tensor must be present.
    auto expected = generate_qwen_expected_names(top);
    std::vector<std::string> present_names;
    absl::flat_hash_set<int> present_layers;
    collect_qwen_present(model, present_names, present_layers);
    ARROW_RETURN_NOT_OK(integrity::CheckTensorCoverage(expected, present_names, "qwen"));

    // (5) Layers must be contiguous.
    ARROW_RETURN_NOT_OK(integrity::CheckLayerContiguity(top.num_layers, present_layers));

    // (6) Config geometry vs tensor shapes.
    int tensor_vocab = 0, tensor_hidden = 0, tensor_intermediate = 0, tensor_layers = 0;
    qwen_derive_actual_shapes(model, tensor_vocab, tensor_hidden,
                              tensor_intermediate, tensor_layers);
    ARROW_RETURN_NOT_OK(integrity::CheckGeometryFields({
        {"num_layers", {cfg_num_layers, tensor_layers}},
        {"hidden_size", {top.hidden_size, tensor_hidden}},
        {"vocab_size", {top.vocab_size, tensor_vocab}},
        {"intermediate_size", {top.intermediate_size, tensor_intermediate}},
    }));

    // Build pinned outputs per layer.
    auto pinned_dir = fs::path(output_root) / "pinned";
    // ── Tokenizer, BEFORE the first write (design §6.2.2) ────────────────
    // This ran after the last write until 2026-12-03, so a missing or
    // malformed tokenizer left a complete weight tree on disk that nothing
    // could load. The helper creates the pinned dir, builds into it, and
    // removes it again on failure, so a refusal here costs nothing.
    // (8) Tokenizer, before any weight is written (mandatory).
    auto tok_path = fs::path(input_path) / "tokenizer.json";
    if (!fs::exists(tok_path))
        return arrow::Status::Invalid("tokenizer.json not found in ", input_path);
    TokenizerSpecialPolicy tok_policy;
    tok_policy.pretokenizer = 5;
    ARROW_RETURN_NOT_OK(integrity::PrepareTokenizerBeforeWrite(
        input_path, pinned_dir,
        integrity::TokenizerSpecialIds{.bos_required = false,
                                       .eos_required = true}, tok_policy));

    if (!fs::exists(pinned_dir))
        fs::create_directories(pinned_dir);

    absl::btree_map<int, std::vector<DenseNvfp4Record>> nvfp4_by_layer;
    absl::btree_map<int, std::vector<TensorRecord>> raw_by_layer;
    std::vector<DenseNvfp4Record> global_nvfp4;
    std::vector<TensorRecord> global_raw;

    // B1 gate+up fusion: hold the raw gate_proj bytes until the matching
    // up_proj arrives (same layer), then quantize [2I,K] jointly so both
    // halves share ONE global scale — required by the W4A4 tensor-core path
    // (single epilogue scalar) and enables the single-GEMM fast MLP.
    struct PendingGate {
        std::vector<uint8_t> data;
        std::vector<int64_t> shape;
        std::string dtype;
        std::string name;
    };
    absl::btree_map<int, PendingGate> pending_gate;

    auto fused_gate_up_name = [](const std::string &src) {
        const std::string from = "gate_proj";
        const std::string to = "gate_up_proj";
        const size_t pos = src.rfind(from);
        return pos == std::string::npos ? src : src.substr(0, pos) + to +
                                                    src.substr(pos + from.size());
    };

    int64_t total_pinned = 0;

    // ── Bounded staging: flush a group as soon as it is complete ────────────
    //
    // The loop below accumulates a layer's records and writes them when the
    // layer is done, instead of accumulating the WHOLE model and writing at the
    // end. That distinction is the difference between a conversion and an
    // OOM kill on the target board: a 9B bf16 checkpoint's globals alone
    // (embed_tokens + lm_head) are 4.07 GiB, and the old shape held them beside
    // every layer's records plus an Arrow copy of all of it (measured
    // 2026-12-02: SIGKILL/137 on a 16 GiB Jetson Orin NX).
    //
    // Completion is counted from a PRE-PASS over the scanned inventory, so it
    // does not depend on tensor or shard order: a layer's tensors may be split
    // across shards, and the globals are not necessarily first.
    int64_t expected_global = 0;
    absl::btree_map<int, int64_t> expected_per_layer;
    for (const auto &shard : model.shards)
        for (const auto &t : shard.tensors) {
            const auto p = classify_qwen_tensor(t.name);
            if (p.kind == TensorKind::Unknown || p.kind == TensorKind::MTP ||
                p.kind == TensorKind::Visual)
                continue;
            if (p.layer < 0) ++expected_global;
            else ++expected_per_layer[p.layer];
        }
    int64_t seen_global = 0;
    absl::btree_map<int, int64_t> seen_per_layer;

    // Bytes currently staged in the record vectors (the footprint this fix is
    // about) and its running peak. Measured by walking the staging groups rather
    // than by hand-maintained deltas: a missed `-=` would report a peak that
    // never came down, and the number is the whole point of the exercise.
    int64_t peak_staged = 0;
    int layers_flushed = 0;
    auto staged_size = [](const std::vector<TensorRecord> &recs) {
        int64_t b = 0;
        for (const auto &r : recs) b += static_cast<int64_t>(r.data.size());
        return b;
    };
    auto staged_size_nvfp4 = [](const std::vector<DenseNvfp4Record> &recs) {
        int64_t b = 0;
        for (const auto &r : recs)
            b += static_cast<int64_t>(r.packed.size() + r.scales.size());
        return b;
    };

    // Writes and releases one layer's records. The draining batch appends each
    // record into the column it reserved once and hands the record's bytes back,
    // so the column is not built beside a second copy of itself.
    auto flush_layer = [&](int layer) -> arrow::Status {
        auto nit = nvfp4_by_layer.find(layer);
        if (nit != nvfp4_by_layer.end() && !nit->second.empty()) {
            auto batch = DenseNvfp4Schema::MakeBatch(nit->second);
            if (!batch.ok()) return batch.status();
            ARROW_RETURN_NOT_OK(WriteRecordBatchToFile(
                *batch, pinned_dir / absl::StrCat("layer_", layer, "_nvfp4.arrow")));
            nvfp4_by_layer.erase(nit);
        }
        auto rit = raw_by_layer.find(layer);
        if (rit != raw_by_layer.end() && !rit->second.empty()) {
            auto batch = PinnedSchema::MakeBatchDraining(&rit->second);
            if (!batch.ok()) return batch.status();
            ARROW_RETURN_NOT_OK(WriteRecordBatchToFile(
                *batch, pinned_dir / absl::StrCat("layer_", layer, ".arrow")));
            raw_by_layer.erase(rit);
        }
        ++layers_flushed;
        return arrow::Status::OK();
    };

    auto flush_globals = [&]() -> arrow::Status {
        if (!global_raw.empty()) {
            auto batch = PinnedSchema::MakeBatchDraining(&global_raw);
            if (!batch.ok()) return batch.status();
            ARROW_RETURN_NOT_OK(
                WriteRecordBatchToFile(*batch, pinned_dir / "global.arrow"));
            global_raw.clear();
            global_raw.shrink_to_fit();
        }
        if (!global_nvfp4.empty()) {
            auto batch = DenseNvfp4Schema::MakeBatch(global_nvfp4);
            if (!batch.ok()) return batch.status();
            ARROW_RETURN_NOT_OK(
                WriteRecordBatchToFile(*batch, pinned_dir / "global_nvfp4.arrow"));
            global_nvfp4.clear();
            global_nvfp4.shrink_to_fit();
        }
        return arrow::Status::OK();
    };

    // A group is complete when every tensor the pre-pass counted has been
    // processed AND nothing is parked waiting for a partner (the gate/up fuse).
    auto maybe_flush = [&](int layer) -> arrow::Status {
        if (layer < 0) {
            if (seen_global == expected_global) return flush_globals();
            return arrow::Status::OK();
        }
        if (pending_gate.find(layer) != pending_gate.end())
            return arrow::Status::OK();
        const auto it = expected_per_layer.find(layer);
        if (it == expected_per_layer.end() || seen_per_layer[layer] < it->second)
            return arrow::Status::OK();
        return flush_layer(layer);
    };

    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            auto p = classify_qwen_tensor(t.name);
            if (p.kind == TensorKind::Unknown || p.kind == TensorKind::MTP ||
                p.kind == TensorKind::Visual)
                continue;

            auto data = ReadTensorData(input_path, shard, t);
            if (data.empty())
                return arrow::Status::IOError("failed to read tensor data: ", t.name);

            bool nvfp4 = quantize && qwen_tensor_is_nvfp4(p.kind);

            if (p.kind == TensorKind::Embed || p.kind == TensorKind::LmHead) {
                if (nvfp4) {
                    DenseNvfp4Record r;
                    r.name = t.name; r.shape = t.shape; r.dtype = t.dtype;
                    if (!gpu::quantize_tensor_gpu(data.data(), t.numel(), t.dtype,
                                                  nullptr, t.shape, {},
                                                  r.packed, r.scales, r.global_scale))
                        r.packed.clear();
                    global_nvfp4.push_back(std::move(r));
                } else {
                    TensorRecord r;
                    r.name = t.name; r.dtype = t.dtype; r.shape = t.shape; r.data = std::move(data);
                    global_raw.push_back(std::move(r));
                }
                ++total_pinned;
            } else if (p.kind == TensorKind::FinalNorm) {
                TensorRecord r;
                r.name = t.name; r.dtype = t.dtype; r.shape = t.shape; r.data = std::move(data);
                global_raw.push_back(std::move(r));
                ++total_pinned;
            } else {
            int layer = p.layer;
            bool handled = false;
            if (nvfp4) {
                // B1: intercept gate/up pair for joint quantization.
                if (p.kind == TensorKind::MlpGate) {
                    PendingGate &pg = pending_gate[layer];
                    pg.data = std::move(data);
                    pg.shape = t.shape;
                    pg.dtype = t.dtype;
                    pg.name = t.name;
                    handled = true;   // counted when the fused record is emitted
                } else if (p.kind == TensorKind::MlpUp) {
                    auto it = pending_gate.find(layer);
                    if (it != pending_gate.end()) {
                        const PendingGate &pg = it->second;
                        const int64_t rows = t.shape[0];
                        const int64_t cols = t.shape[1];
                        std::vector<uint8_t> fused(pg.data.size() +
                                                   data.size());
                        std::memcpy(fused.data(), pg.data.data(),
                                    pg.data.size());
                        std::memcpy(fused.data() + pg.data.size(),
                                    data.data(), data.size());
                        std::vector<int64_t> fused_shape = {rows * 2, cols};
                        DenseNvfp4Record r;
                        r.name = fused_gate_up_name(pg.name);
                        r.shape = fused_shape;
                        r.dtype = pg.dtype;
                        if (!gpu::quantize_tensor_gpu(
                                fused.data(), rows * 2 * cols, pg.dtype,
                                nullptr, fused_shape, {}, r.packed, r.scales,
                                r.global_scale))
                            r.packed.clear();
                        nvfp4_by_layer[layer].push_back(std::move(r));
                        pending_gate.erase(it);
                        ++total_pinned;
                        handled = true;
                    }
                    // Unpaired up (gate missing): fall through to the normal
                    // separate path so conversion still succeeds.
                }
                if (!handled) {
                    DenseNvfp4Record r;
                    r.name = t.name; r.shape = t.shape; r.dtype = t.dtype;
                    if (!gpu::quantize_tensor_gpu(data.data(), t.numel(), t.dtype,
                                                  nullptr, t.shape, {},
                                                  r.packed, r.scales, r.global_scale))
                        r.packed.clear();
                    nvfp4_by_layer[layer].push_back(std::move(r));
                }
            } else if (int8_weights && qwen_tensor_is_nvfp4(p.kind)) {
                // `int8-w8a16`: I8 weights + one F32 scale per output row, as a
                // sibling record in the same PinnedSchema file (see
                // lsxcommon/int8_quant.h for the arithmetic).
                TensorRecord r;
                r.name = t.name;
                r.dtype = "I8";
                r.shape = t.shape;
                std::vector<uint8_t> scale_bytes;
                if (!int8q::QuantizeWeightToPlane(
                        data.data(), t.numel(), t.dtype, t.shape, r.data,
                        scale_bytes))
                    return arrow::Status::IOError(
                        "int8 quantisation failed for ", t.name);
                TensorRecord srec;
                srec.name = t.name + ".scale";
                srec.dtype = "F32";
                srec.shape = {t.shape[0]};
                srec.data = std::move(scale_bytes);
                raw_by_layer[layer].push_back(std::move(r));
                raw_by_layer[layer].push_back(std::move(srec));
            } else {
                TensorRecord r;
                r.name = t.name; r.dtype = t.dtype; r.shape = t.shape; r.data = std::move(data);
                raw_by_layer[layer].push_back(std::move(r));
            }
            if (!handled) ++total_pinned;
            }   // layer-local tensors

            // Every processed tensor belongs to the globals or to exactly one
            // layer, so counting here (not inside the branches) is what makes the
            // flush below order-independent.
            if (p.layer < 0) ++seen_global;
            else ++seen_per_layer[p.layer];

            // Peak is measured BEFORE the flush: the number that matters is what
            // the converter actually had to hold, which includes the moment a
            // group became complete. Measuring after would report zero for the
            // globals (they are written the instant they are complete) and make
            // the counter meaningless.
            int64_t staged_now = staged_size(global_raw) +
                                 staged_size_nvfp4(global_nvfp4);
            for (const auto &kv : raw_by_layer) staged_now += staged_size(kv.second);
            for (const auto &kv : nvfp4_by_layer)
                staged_now += staged_size_nvfp4(kv.second);
            for (const auto &kv : pending_gate)
                staged_now += static_cast<int64_t>(kv.second.data.size());
            if (staged_now > peak_staged) peak_staged = staged_now;

            ARROW_RETURN_NOT_OK(maybe_flush(p.layer));
        }
    }

    // Everything should already be on disk: `maybe_flush` released each group as
    // it completed. This block is the safety net for a group the pre-pass did not
    // anticipate (a tensor whose classifier result depends on a sibling), and it
    // asserts rather than silently writing a model the counter did not see.
    if (!global_raw.empty() || !global_nvfp4.empty())
        ARROW_RETURN_NOT_OK(flush_globals());
    for (auto &kv : nvfp4_by_layer)
        if (!kv.second.empty())
            ARROW_RETURN_NOT_OK(flush_layer(kv.first));
    for (auto &kv : raw_by_layer)
        if (!kv.second.empty())
            ARROW_RETURN_NOT_OK(flush_layer(kv.first));

    if (stats != nullptr) {
        stats->peak_staged_host_bytes = peak_staged;
        stats->layers_flushed = layers_flushed;
    }

    top.total_pinned_tensors = static_cast<int>(total_pinned);

    // Conversion-time VRAM profile (spec 2026-08-21-vram-profile-design.md).
    {
        VramGeometry vg;
        vg.hidden_dim = top.hidden_size;
        vg.kv_dim = top.head_dim > 0
            ? top.head_dim * top.num_key_value_heads : 0;
        int full_attn_layers = 0;
        for (const auto &lt : top.layer_types)
            if (lt == "full_attention") ++full_attn_layers;
        vg.num_attn_layers = full_attn_layers;
        vg.context_length = ReadContextLength(cfg_path.string());

        std::vector<VramTensorInfo> vram_inventory;
        for (const auto &shard : model.shards)
            for (const auto &t : shard.tensors)
                vram_inventory.push_back({t.name, t.numel(), t.byte_size()});

        // Qwen is dense: no routed experts, mem_class stays nullptr.
        top.vram = EstimateVram(vram_inventory,
            {+[](const std::string &n) {
                 return qwen_tensor_is_nvfp4(classify_qwen_tensor(n).kind);
             },
             nullptr},
            vg);
        lsxcommon::log::info(absl::StrFormat(
            "VRAM profile: min=%s optimal=%s max=%s (ctx=%d)",
            lsxcommon::FormatBytesHuman(top.vram.min_bytes),
            lsxcommon::FormatBytesHuman(top.vram.optimal_bytes),
            lsxcommon::FormatBytesHuman(top.vram.max_bytes),
            top.vram.context_tokens));
    }

    auto st = WriteQwenModelIndex(output_root, top);
    if (!st.ok()) return st;


    return arrow::Status::OK();
}

} // namespace lsxcommon::qwen

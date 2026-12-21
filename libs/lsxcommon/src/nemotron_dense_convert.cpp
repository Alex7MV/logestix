#include "lsxcommon/nemotron_dense_convert.h"

#include "lsxcommon/converter.h"
#include "lsxcommon/int8_quant.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include <simdjson.h>

#include <cmath>
#include <cstring>
#include <filesystem>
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

namespace lsxcommon {
namespace nemotron_decision {

// ── Classifier ──────────────────────────────────────────────────────────────

namespace {

std::optional<ParsedTensor> MatchLayer(const std::string &name,
                                       const std::regex &re, TensorKind kind)
{
    std::smatch m;
    if (!std::regex_match(name, m, re)) return std::nullopt;
    ParsedTensor p;
    p.kind = kind;
    if (!absl::SimpleAtoi(m[1].str(), &p.layer)) return std::nullopt;
    return p;
}

std::string LayerRegex(const std::string &suffix)
{
    return R"(model\.layers\.(\d+)\.)" + suffix;
}

std::regex &ReLinear(const std::string &s)
{
    static absl::flat_hash_map<std::string, std::regex> cache;
    auto it = cache.find(s);
    if (it == cache.end())
        it = cache.emplace(s, std::regex(LayerRegex(s))).first;
    return it->second;
}

struct JsonDoc {
    std::string text;
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad;
    simdjson::ondemand::document doc;
    bool ok = false;

    explicit JsonDoc(const std::filesystem::path &path)
    {
        std::ifstream f(path);
        if (!f) return;
        text.assign((std::istreambuf_iterator<char>(f)),
                    std::istreambuf_iterator<char>());
        pad = simdjson::padded_string(text.data(), text.size());
        ok = parser.iterate(pad).get(doc) == simdjson::SUCCESS;
    }

    bool Root(simdjson::ondemand::object &root)
    {
        return ok && doc.get_object().get(root) == simdjson::SUCCESS;
    }
};

double GetDouble(simdjson::ondemand::object &o, const char *k, double dflt)
{
    simdjson::ondemand::value x;
    if (o[k].get(x) != simdjson::SUCCESS) return dflt;
    if (auto d = x.get_double(); d.error() == simdjson::SUCCESS) return d.value();
    if (auto i = x.get_int64(); i.error() == simdjson::SUCCESS)
        return static_cast<double>(i.value());
    return dflt;
}

int GetInt(simdjson::ondemand::object &o, const char *k, int dflt)
{
    int64_t v;
    if (o[k].get_int64().get(v) != simdjson::SUCCESS) return dflt;
    return static_cast<int>(v);
}

bool GetOptionalInt(simdjson::ondemand::object &o, const char *k, int &out)
{
    int64_t v;
    if (o[k].get_int64().get(v) == simdjson::SUCCESS) {
        out = static_cast<int>(v);
        return true;
    }
    out = -1;   // null or absent
    return true;
}

bool ReadRope(simdjson::ondemand::object &root,
              NemotronDecisionTopology &t, std::string &err)
{
    simdjson::ondemand::object rp;
    if (root["rope_parameters"].get_object().get(rp) != simdjson::SUCCESS) {
        err = "config.json: missing rope_parameters object";
        return false;
    }
    std::string_view type;
    if (rp["rope_type"].get_string().get(type) != simdjson::SUCCESS ||
        type != "yarn") {
        err = "config.json: rope_type must be \"yarn\"";
        return false;
    }
    t.rope_theta = GetDouble(rp, "rope_theta", t.rope_theta);
    t.rope_factor = GetDouble(rp, "factor", t.rope_factor);
    t.rope_original_max_position_embeddings =
        GetInt(rp, "original_max_position_embeddings",
               t.rope_original_max_position_embeddings);
    t.rope_beta_fast = GetDouble(rp, "beta_fast", t.rope_beta_fast);
    t.rope_beta_slow = GetDouble(rp, "beta_slow", t.rope_beta_slow);
    t.rope_mscale = GetDouble(rp, "mscale", t.rope_mscale);
    t.rope_mscale_all_dim =
        GetDouble(rp, "mscale_all_dim", t.rope_mscale_all_dim);
    t.llama_4_scaling_beta =
        GetDouble(rp, "llama_4_scaling_beta", t.llama_4_scaling_beta);
    return true;
}

bool ReadDecisionConfig(const std::filesystem::path &path,
                        NemotronDecisionTopology &t, std::string &err)
{
    JsonDoc d(path);
    simdjson::ondemand::object root;
    if (!d.Root(root)) {
        err = "decision.json: cannot parse " + path.string();
        return false;
    }
    t.readout_token_id = GetInt(root, "readout_token_id", t.readout_token_id);
    t.state_end_token_id =
        GetInt(root, "state_end_token_id", t.state_end_token_id);
    if (root["labels"].get_object().error() != simdjson::SUCCESS) {
        err = "decision.json: missing labels object";
        return false;
    }
    // The layout string and label tables are validated by the decision bridge
    // at load; the converter only needs the readout/state ids and labels block.
    return true;
}

std::string JsonEscape(const std::string &s)
{
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    return out;
}

bool ReadCheckpointConfig(const std::filesystem::path &path,
                          NemotronDecisionTopology &t, std::string &err)
{
    JsonDoc d(path);
    simdjson::ondemand::object root;
    if (!d.Root(root)) {
        err = "config.json: cannot parse " + path.string();
        return false;
    }
    t.hidden_size = GetInt(root, "hidden_size", 0);
    t.intermediate_size = GetInt(root, "intermediate_size", 0);
    t.vocab_size = GetInt(root, "vocab_size", 0);
    t.num_layers = GetInt(root, "num_hidden_layers", 0);
    t.num_attention_heads = GetInt(root, "num_attention_heads", 0);
    t.num_key_value_heads = GetInt(root, "num_key_value_heads", 0);
    t.head_dim = GetInt(root, "head_dim", 0);
    if (t.head_dim == 0 && t.num_attention_heads > 0 && t.hidden_size > 0)
        t.head_dim = t.hidden_size / t.num_attention_heads;
    t.rms_norm_eps = GetDouble(root, "rms_norm_eps", t.rms_norm_eps);
    if (t.head_dim > 0)
        t.attention_scale = 1.0 / std::sqrt(static_cast<double>(t.head_dim));

    // The checkpoint is a non-causal decision scorer: these semantics are part
    // of the model, not tunables. Refuse a checkpoint that disagrees.
    bool is_causal = true;
    if (root["is_causal"].get_bool().get(is_causal) == simdjson::SUCCESS &&
        is_causal) {
        err = "config.json: is_causal must be false (decision scorer)";
        return false;
    }
    if (auto sw = root["sliding_window"]; sw.error() == simdjson::SUCCESS) {
        // null sliding_window is required (no windowed attention).
        bool non_null = false;
        int64_t v;
        if (sw.get_int64().get(v) == simdjson::SUCCESS) non_null = true;
        if (non_null) {
            err = "config.json: sliding_window must be null";
            return false;
        }
    }
    bool tie = false;
    if (root["tie_word_embeddings"].get_bool().get(tie) == simdjson::SUCCESS &&
        tie) {
        err = "config.json: tie_word_embeddings must be false (untied head)";
        return false;
    }

    // Prompt bytes require no BOS: the reference tokenizer has
    // add_bos_token=false and the template spells every marker out.
    t.bos_id = -1;
    t.eos_id = GetInt(root, "eos_token_id", 11);
    GetOptionalInt(root, "pad_token_id", t.pad_id);

    if (!ReadRope(root, t, err)) return false;

    const std::filesystem::path dec =
        path.parent_path() / "decision.json";
    if (!std::filesystem::exists(dec)) {
        err = "decision.json not found beside config.json";
        return false;
    }
    if (!ReadDecisionConfig(dec, t, err)) return false;

    // Cross-check the config's decision token ids against decision.json: a
    // checkpoint whose two files disagree has two different prompt contracts.
    if (int64_t mask_id = -1;
        root["mask_token_id"].get_int64().get(mask_id) ==
            simdjson::SUCCESS &&
        static_cast<int>(mask_id) != t.readout_token_id) {
        err = "config.json mask_token_id disagrees with decision.json "
              "readout_token_id";
        return false;
    }
    if (int64_t state_id = -1;
        root["state_end_token_id"].get_int64().get(state_id) ==
            simdjson::SUCCESS &&
        static_cast<int>(state_id) != t.state_end_token_id) {
        err = "config.json state_end_token_id disagrees with decision.json";
        return false;
    }

    const std::filesystem::path tmpl =
        path.parent_path() / "decision_template.jinja";
    if (!std::filesystem::exists(tmpl)) {
        err = "decision_template.jinja not found beside config.json";
        return false;
    }
    std::ifstream tf(tmpl, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(tf)),
                           std::istreambuf_iterator<char>());
    if (text != frozen::kDecisionTemplate) {
        err = "decision_template.jinja differs from the frozen template";
        return false;
    }
    return true;
}

std::vector<std::string> GenerateExpectedNames(
    const NemotronDecisionTopology &top)
{
    std::vector<std::string> expected = {
        "model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"};
    for (int l = 0; l < top.num_layers; ++l) {
        const std::string base = absl::StrCat("model.layers.", l, ".");
        expected.push_back(base + "input_layernorm.weight");
        expected.push_back(base + "post_attention_layernorm.weight");
        expected.push_back(base + "self_attn.q_proj.weight");
        expected.push_back(base + "self_attn.k_proj.weight");
        expected.push_back(base + "self_attn.v_proj.weight");
        expected.push_back(base + "self_attn.o_proj.weight");
        expected.push_back(base + "mlp.gate_proj.weight");
        expected.push_back(base + "mlp.up_proj.weight");
        expected.push_back(base + "mlp.down_proj.weight");
    }
    return expected;
}

void DeriveActualShapes(const SafetensorsModel &model, int &vocab, int &hidden,
                        int &intermediate, int &tensor_layers)
{
    int max_layer = -1;
    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            auto p = classify_nemotron_dense_tensor(t.name);
            if (p.kind == TensorKind::Unknown) continue;
            if (p.layer >= 0) max_layer = std::max(max_layer, p.layer);
            if (t.shape.size() < 2) continue;
            const int64_t r = t.shape[0];
            const int64_t c = t.shape[1];
            switch (p.kind) {
            case TensorKind::Embed:
            case TensorKind::LmHead:
                vocab = static_cast<int>(r);
                if (!hidden) hidden = static_cast<int>(c);
                break;
            case TensorKind::MlpDown:
                hidden = static_cast<int>(r);
                intermediate = static_cast<int>(c);
                break;
            default:
                break;
            }
        }
    }
    tensor_layers = max_layer + 1;
}

std::string ReadFileText(const std::filesystem::path &p)
{
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

VramProfile EstimateDecisionVram(const SafetensorsModel &model,
                                 const NemotronDecisionTopology &top,
                                 const std::filesystem::path &cfg_path,
                                 bool int8_weights, bool residual_plane)
{
    VramGeometry vg;
    vg.hidden_dim = top.hidden_size;
    vg.kv_dim = top.head_dim * top.num_key_value_heads;
    // The decision model is stateless per read: NO KV cache is ever allocated
    // (bidirectional one-pass scorer, use_cache=false). Billing a full-context
    // KV cache here would report optimal > the card for a ~6 GiB resident set.
    vg.num_attn_layers = 0;
    vg.context_length = ReadContextLength(cfg_path.string());

    std::vector<VramTensorInfo> inventory;
    for (const auto &shard : model.shards)
        for (const auto &t : shard.tensors)
            inventory.push_back(
                {t.name, t.numel(), t.byte_size(),
                 t.shape.empty() ? 0 : t.shape[0]});
    VramTensorPolicy policy;
    auto is_linear = +[](const std::string &n) {
        return nemotron_dense_tensor_is_nvfp4(
            classify_nemotron_dense_tensor(n).kind);
    };
    // One encoding per tensor: the profile decides which cost model applies,
    // exactly as the converter writes it.
    if (int8_weights)
        policy.is_int8 = is_linear;
    else {
        policy.is_nvfp4 = is_linear;
        if (residual_plane) {
            policy.has_residual = is_linear;
            policy.residual_planes = 1;
        }
    }
    return EstimateVram(inventory, policy, vg);
}

} // namespace

ParsedTensor classify_nemotron_dense_tensor(const std::string &name)
{
    using K = TensorKind;
    if (name == "model.embed_tokens.weight") return {K::Embed, -1};
    if (name == "lm_head.weight") return {K::LmHead, -1};
    if (name == "model.norm.weight") return {K::FinalNorm, -1};

    auto P = [&](K kind, const std::string &suffix) -> std::optional<ParsedTensor> {
        return MatchLayer(name, ReLinear(suffix), kind);
    };
    if (auto p = P(K::InputNorm, R"(input_layernorm\.weight$)")) return *p;
    if (auto p = P(K::PostNorm, R"(post_attention_layernorm\.weight$)")) return *p;
    if (auto p = P(K::AttnQ, R"(self_attn\.q_proj\.weight$)")) return *p;
    if (auto p = P(K::AttnK, R"(self_attn\.k_proj\.weight$)")) return *p;
    if (auto p = P(K::AttnV, R"(self_attn\.v_proj\.weight$)")) return *p;
    if (auto p = P(K::AttnO, R"(self_attn\.o_proj\.weight$)")) return *p;
    if (auto p = P(K::MlpGate, R"(mlp\.gate_proj\.weight$)")) return *p;
    if (auto p = P(K::MlpUp, R"(mlp\.up_proj\.weight$)")) return *p;
    if (auto p = P(K::MlpDown, R"(mlp\.down_proj\.weight$)")) return *p;
    return {K::Unknown, -1};
}

bool nemotron_dense_tensor_is_nvfp4(TensorKind kind)
{
    switch (kind) {
    case TensorKind::AttnQ:
    case TensorKind::AttnK:
    case TensorKind::AttnV:
    case TensorKind::AttnO:
    case TensorKind::MlpGate:
    case TensorKind::MlpUp:
    case TensorKind::MlpDown:
        return true;
    default:
        return false;
    }
}

// ── Topology from the converted index ───────────────────────────────────────

NemotronDecisionTopology load_nemotron_decision_topology(
    const std::string &index_path)
{
    NemotronDecisionTopology top;
    JsonDoc d(index_path);
    simdjson::ondemand::object root;
    if (!d.Root(root)) {
        top.error_msg = "cannot parse " + index_path;
        return top;
    }
    top.layout = GetInt(root, "layout", 0);
    top.num_layers = GetInt(root, "num_layers", 0);
    top.hidden_size = GetInt(root, "hidden_size", 0);
    top.intermediate_size = GetInt(root, "intermediate_size", 0);
    top.vocab_size = GetInt(root, "vocab_size", 0);
    top.num_attention_heads = GetInt(root, "num_attention_heads", 0);
    top.num_key_value_heads = GetInt(root, "num_key_value_heads", 0);
    top.head_dim = GetInt(root, "head_dim", 0);
    top.rms_norm_eps = GetDouble(root, "rms_norm_eps", top.rms_norm_eps);
    top.attention_scale =
        GetDouble(root, "attention_scale", top.attention_scale);
    top.bos_id = GetInt(root, "bos_id", -1);
    top.eos_id = GetInt(root, "eos_id", -1);
    top.pad_id = GetInt(root, "pad_id", -1);
    top.readout_token_id = GetInt(root, "readout_token_id", -1);
    top.state_end_token_id = GetInt(root, "state_end_token_id", -1);
    top.total_pinned_tensors = GetInt(root, "total_pinned_tensors", 0);
    {
        std::string_view cp;
        if (root["codec_profile"].get_string().get(cp) == simdjson::SUCCESS)
            top.codec_profile.assign(cp);
    }
    {
        std::string_view res;
        if (root["residual"].get_string().get(res) == simdjson::SUCCESS)
            top.residual_plane = (res == "attn+mlp");
    }

    simdjson::ondemand::object rp;
    if (root["rope_parameters"].get_object().get(rp) == simdjson::SUCCESS) {
        top.rope_theta = GetDouble(rp, "rope_theta", top.rope_theta);
        top.rope_factor = GetDouble(rp, "factor", top.rope_factor);
        top.rope_original_max_position_embeddings =
            GetInt(rp, "original_max_position_embeddings",
                   top.rope_original_max_position_embeddings);
        top.rope_beta_fast = GetDouble(rp, "beta_fast", top.rope_beta_fast);
        top.rope_beta_slow = GetDouble(rp, "beta_slow", top.rope_beta_slow);
        top.rope_mscale = GetDouble(rp, "mscale", top.rope_mscale);
        top.rope_mscale_all_dim =
            GetDouble(rp, "mscale_all_dim", top.rope_mscale_all_dim);
        top.llama_4_scaling_beta =
            GetDouble(rp, "llama_4_scaling_beta", top.llama_4_scaling_beta);
    } else {
        top.error_msg = "model.index.json: missing rope_parameters";
        return top;
    }

    {
        simdjson::ondemand::value dec;
        if (root["decision"].get(dec) == simdjson::SUCCESS) {
            std::string_view raw;
            if (dec.raw_json().get(raw) == simdjson::SUCCESS)
                top.decision_json.assign(raw.data(), raw.size());
        }
        std::string_view tmpl;
        if (root["decision_template"].get_string().get(tmpl) ==
            simdjson::SUCCESS)
            top.decision_template.assign(tmpl.data(), tmpl.size());
    }

    std::string verr;
    if (!ParseVramBlock(d.text, top.vram, verr)) {
        NemotronDecisionTopology failed;
        failed.error_msg = verr;
        return failed;
    }
    return top;
}

arrow::Status WriteNemotronDecisionModelIndex(
    const std::string &output_root, const NemotronDecisionTopology &top,
    const std::string &decision_json, const std::string &decision_template)
{
    namespace fs = std::filesystem;
    const fs::path dir(output_root);
    if (!fs::exists(dir)) {
        auto st = fs::create_directories(dir);
        if (!st) return arrow::Status::IOError("cannot create ", dir.string());
    }
    std::ostringstream j;
    j.precision(17);
    j << "{\n"
      << "  \"layout\": 2,\n"
      << "  \"model\": \"Nemotron-3.5-Decision-8B\",\n"
      << "  \"codec_profile\": \"" << top.codec_profile << "\",\n"
      << "  \"residual\": \""
      << (top.residual_plane ? "attn+mlp" : "none") << "\",\n"
      << "  \"edges\": \"fp16\",\n"
      << "  \"num_layers\": " << top.num_layers
      << ",\n  \"hidden_size\": " << top.hidden_size
      << ",\n  \"intermediate_size\": " << top.intermediate_size
      << ",\n  \"vocab_size\": " << top.vocab_size
      << ",\n  \"num_attention_heads\": " << top.num_attention_heads
      << ",\n  \"num_key_value_heads\": " << top.num_key_value_heads
      << ",\n  \"head_dim\": " << top.head_dim
      << ",\n  \"rms_norm_eps\": " << top.rms_norm_eps
      << ",\n  \"rope_parameters\": {\n"
      << "    \"rope_type\": \"yarn\",\n"
      << "    \"rope_theta\": " << top.rope_theta << ",\n"
      << "    \"factor\": " << top.rope_factor << ",\n"
      << "    \"original_max_position_embeddings\": "
      << top.rope_original_max_position_embeddings << ",\n"
      << "    \"beta_fast\": " << top.rope_beta_fast << ",\n"
      << "    \"beta_slow\": " << top.rope_beta_slow << ",\n"
      << "    \"mscale\": " << top.rope_mscale << ",\n"
      << "    \"mscale_all_dim\": " << top.rope_mscale_all_dim << ",\n"
      << "    \"llama_4_scaling_beta\": " << top.llama_4_scaling_beta << "\n"
      << "  }"
      << ",\n  \"attention_scale\": " << top.attention_scale
      << ",\n  \"bos_id\": " << top.bos_id
      << ",\n  \"eos_id\": " << top.eos_id
      << ",\n  \"pad_id\": " << top.pad_id
      << ",\n  \"readout_token_id\": " << top.readout_token_id
      << ",\n  \"state_end_token_id\": " << top.state_end_token_id
      << ",\n  \"total_pinned_tensors\": " << top.total_pinned_tensors
      << ",\n  \"decision\": " << decision_json
      << ",\n  \"decision_template\": \"" << JsonEscape(decision_template) << "\""
      << ",\n" << FormatVramJson(top.vram)
      << "\n}";

    std::ofstream out(dir / "model.index.json");
    if (!out) return arrow::Status::IOError("cannot write model.index.json");
    out << j.str();
    return arrow::Status::OK();
}

// ── Converter ───────────────────────────────────────────────────────────────

arrow::Status ConvertNemotronDecisionModel(
    const std::string &input_path, const std::string &output_root,
    lsxcommon::CodecProfile profile, bool residual_plane)
{
    namespace fs = std::filesystem;

    const bool int8_weights = profile == lsxcommon::CodecProfile::kInt8W8A16;
    const bool nvfp4_weights = lsxcommon::ProfileUsesNvfp4Weights(profile);
    if (!int8_weights && !nvfp4_weights)
        return arrow::Status::Invalid(
            "nemotron decision conversion implements the nvfp4 and "
            "int8-w8a16 profiles only (got ",
            lsxcommon::CodecProfileName(profile), ")");
    // The residual plane is a per-model conversion choice (manifest
    // `convert_residual_plane`) and only applies to the NVFP4 encoding.
    const bool residual_nvfp4 = residual_plane && nvfp4_weights;
    log::info(absl::StrFormat(
        "nemotron decision conversion: codec profile '%s' (%s weights, "
        "residual plane: %s)",
        lsxcommon::CodecProfileName(profile),
        nvfp4_weights ? "NVFP4-packed" : "INT8 per-channel",
        residual_nvfp4 ? "attn+mlp" : "none"));

    auto model = lsxcommon::scan_directory(input_path);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards found in ",
                                      input_path);

    int max_layer = -1;
    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            const auto p = classify_nemotron_dense_tensor(t.name);
            if (p.kind == TensorKind::Unknown) continue;
            if (p.layer >= 0) max_layer = std::max(max_layer, p.layer);
        }
    }
    if (max_layer < 0)
        return arrow::Status::Invalid("no recognized layer tensors in ",
                                      input_path);

    NemotronDecisionTopology top;
    const auto cfg_path = fs::path(input_path) / "config.json";
    if (!fs::exists(cfg_path))
        return arrow::Status::Invalid("config.json not found in ", input_path);
    std::string cfg_err;
    if (!ReadCheckpointConfig(cfg_path, top, cfg_err))
        return arrow::Status::Invalid(cfg_err);
    const int cfg_num_layers = top.num_layers;
    top.num_layers = max_layer + 1;

    ARROW_RETURN_NOT_OK(
        integrity::VerifyTensorDescriptors(input_path, model));

    // Every tensor must classify: unknown names are a hard error, never skipped.
    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            if (classify_nemotron_dense_tensor(t.name).kind ==
                TensorKind::Unknown)
                return arrow::Status::Invalid(
                    "unclassified tensor in checkpoint: ", t.name);
        }
    }
    auto expected = GenerateExpectedNames(top);
    std::vector<std::string> present_names;
    absl::flat_hash_set<int> present_layers;
    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            const auto p = classify_nemotron_dense_tensor(t.name);
            if (p.kind == TensorKind::Unknown) continue;
            present_names.push_back(t.name);
            if (p.layer >= 0) present_layers.insert(p.layer);
        }
    }
    ARROW_RETURN_NOT_OK(
        integrity::CheckTensorCoverage(expected, present_names, "nemotron"));
    ARROW_RETURN_NOT_OK(
        integrity::CheckLayerContiguity(top.num_layers, present_layers));

    int tensor_vocab = 0, tensor_hidden = 0, tensor_intermediate = 0,
        tensor_layers = 0;
    DeriveActualShapes(model, tensor_vocab, tensor_hidden, tensor_intermediate,
                       tensor_layers);
    ARROW_RETURN_NOT_OK(integrity::CheckGeometryFields({
        {"num_layers", {cfg_num_layers, tensor_layers}},
        {"hidden_size", {top.hidden_size, tensor_hidden}},
        {"vocab_size", {top.vocab_size, tensor_vocab}},
        {"intermediate_size", {top.intermediate_size, tensor_intermediate}},
    }));

    const fs::path pinned_dir = fs::path(output_root) / "pinned";

    // Tokenizer BEFORE the first weight write, so a missing/malformed
    // tokenizer leaves no half-written tree. Tokenizer kind 9 (MistralWordStream).
    const fs::path tok_path = fs::path(input_path) / "tokenizer.json";
    if (!fs::exists(tok_path))
        return arrow::Status::Invalid("tokenizer.json not found in ",
                                      input_path);
    TokenizerSpecialPolicy tok_policy;
    tok_policy.pretokenizer = frozen::kPretokenizerKind;
    tok_policy.bos_id = top.bos_id;   // -1
    tok_policy.eos_id = top.eos_id;
    tok_policy.pad_id = top.pad_id;   // -1
    ARROW_RETURN_NOT_OK(integrity::PrepareTokenizerBeforeWrite(
        input_path, pinned_dir,
        integrity::TokenizerSpecialIds{
            .bos_required = top.bos_id >= 0,
            .eos_required = top.eos_id >= 0,
            .pad_required = top.pad_id >= 0},
        tok_policy));

    if (!fs::exists(pinned_dir)) fs::create_directories(pinned_dir);

    absl::btree_map<int, std::vector<DenseNvfp4Record>> nvfp4_by_layer;
    absl::btree_map<int, std::vector<TensorRecord>> raw_by_layer;
    std::vector<TensorRecord> global_raw;
    int64_t total_pinned = 0;

    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            const auto p = classify_nemotron_dense_tensor(t.name);
            if (p.kind == TensorKind::Unknown) continue;

            auto data = ReadTensorData(input_path, shard, t);
            if (data.empty())
                return arrow::Status::IOError("failed to read tensor data: ",
                                              t.name);

            if (p.kind == TensorKind::Embed || p.kind == TensorKind::LmHead ||
                p.kind == TensorKind::FinalNorm) {
                // Edges and the final norm stay FP16 (BF16 on disk).
                TensorRecord r;
                r.name = t.name;
                r.dtype = t.dtype;
                r.shape = t.shape;
                r.data = std::move(data);
                global_raw.push_back(std::move(r));
                ++total_pinned;
                continue;
            }

            if (nemotron_dense_tensor_is_nvfp4(p.kind)) {
                if (int8_weights) {
                    // `int8-w8a16`: I8 codes + one F32 scale per output row, in
                    // the raw layer plane (see lsxcommon/int8_quant.h). No
                    // `*_nvfp4.arrow` file is written for this profile.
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
                    raw_by_layer[p.layer].push_back(std::move(r));
                    raw_by_layer[p.layer].push_back(std::move(srec));
                } else {
                    DenseNvfp4Record r;
                    r.name = t.name;
                    r.shape = t.shape;
                    r.dtype = t.dtype;
                    if (!gpu::quantize_tensor_gpu(
                            data.data(), t.numel(), t.dtype, nullptr, t.shape,
                            {}, r.packed, r.scales, r.global_scale))
                        return arrow::Status::IOError(
                            "NVFP4 quantization failed for ", t.name);
                    if (residual_nvfp4) {
                        // Second plane: the residual w - dequant(base). The
                        // decode accumulates it with acc=true, lifting the
                        // effective weight precision without a new codec.
                        DenseNvfp4Record rr;
                        rr.name = t.name + ".res";
                        rr.shape = t.shape;
                        rr.dtype = t.dtype;
                        if (!gpu::quantize_residual_tensor_gpu(
                                data.data(), t.numel(), t.dtype, t.shape,
                                r.packed, r.scales, r.global_scale,
                                rr.packed, rr.scales, rr.global_scale))
                            return arrow::Status::IOError(
                                "NVFP4 residual quantization failed for ",
                                t.name);
                        nvfp4_by_layer[p.layer].push_back(std::move(r));
                        nvfp4_by_layer[p.layer].push_back(std::move(rr));
                    } else {
                        nvfp4_by_layer[p.layer].push_back(std::move(r));
                    }
                }
            } else {
                // Layer norms are never quantized.
                TensorRecord r;
                r.name = t.name;
                r.dtype = t.dtype;
                r.shape = t.shape;
                r.data = std::move(data);
                raw_by_layer[p.layer].push_back(std::move(r));
            }
            ++total_pinned;
        }
    }

    if (!global_raw.empty()) {
        auto batch = PinnedSchema::MakeBatch(global_raw);
        if (!batch.ok()) return batch.status();
        ARROW_RETURN_NOT_OK(
            WriteRecordBatchToFile(*batch, pinned_dir / "global.arrow"));
    }
    for (auto &[layer, recs] : raw_by_layer) {
        auto batch = PinnedSchema::MakeBatch(recs);
        if (!batch.ok()) return batch.status();
        ARROW_RETURN_NOT_OK(WriteRecordBatchToFile(
            *batch, pinned_dir / absl::StrCat("layer_", layer, ".arrow")));
    }
    for (auto &[layer, recs] : nvfp4_by_layer) {
        auto batch = DenseNvfp4Schema::MakeBatch(recs);
        if (!batch.ok()) return batch.status();
        ARROW_RETURN_NOT_OK(WriteRecordBatchToFile(
            *batch,
            pinned_dir / absl::StrCat("layer_", layer, "_nvfp4.arrow")));
    }

    top.total_pinned_tensors = static_cast<int>(total_pinned);
    top.residual_plane = residual_nvfp4;
    top.vram = EstimateDecisionVram(model, top, cfg_path, int8_weights,
                                    residual_nvfp4);
    top.codec_profile = lsxcommon::CodecProfileName(profile);

    const std::string decision_json =
        ReadFileText(fs::path(input_path) / "decision.json");
    if (decision_json.empty())
        return arrow::Status::Invalid("decision.json is empty");
    const std::string decision_template =
        ReadFileText(fs::path(input_path) / "decision_template.jinja");

    auto st = WriteNemotronDecisionModelIndex(output_root, top, decision_json,
                                              decision_template);
    if (!st.ok()) return st;

    log::info(absl::StrFormat(
        "nemotron decision conversion: %d pinned tensors, %d layers, "
        "vram min=%s optimal=%s",
        total_pinned, top.num_layers,
        FormatBytesHuman(top.vram.min_bytes),
        FormatBytesHuman(top.vram.optimal_bytes)));
    return arrow::Status::OK();
}

arrow::Status RecomputeNemotronDecisionVram(const std::string &input_path,
                                            const std::string &output_root)
{
    namespace fs = std::filesystem;
    const auto idx = fs::path(output_root) / "model.index.json";
    const std::string json = ReadFileText(idx);
    if (json.empty())
        return arrow::Status::IOError("cannot open ", idx.string());

    auto model = lsxcommon::scan_directory(input_path);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards found in ",
                                      input_path);

    NemotronDecisionTopology top;
    const auto cfg_path = fs::path(input_path) / "config.json";
    std::string err;
    if (!ReadCheckpointConfig(cfg_path, top, err))
        return arrow::Status::Invalid(err);

    // The tree already on disk names its encoding; the estimate must describe
    // that profile, not the historical one.
    const NemotronDecisionTopology existing =
        load_nemotron_decision_topology(idx.string());
    const bool int8_weights =
        !existing.error_msg.empty()
            ? false
            : (existing.codec_profile == "int8-w8a16");

    const VramProfile profile = EstimateDecisionVram(
        model, top, cfg_path, int8_weights, existing.residual_plane);
    std::ofstream out(idx, std::ios::trunc);
    if (!out) return arrow::Status::IOError("cannot write ", idx.string());
    out << ReplaceVramBlock(json, profile);
    return arrow::Status::OK();
}

} // namespace nemotron_decision
} // namespace lsxcommon

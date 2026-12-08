#include "lsxcommon/gemma_dense_convert.h"
#include "lsxcommon/config_json.h"

#include "lsxcommon/converter.h"
#include "lsxcommon/int8_quant.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"

#include <simdjson.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <regex>
#include <sstream>

#include <absl/container/btree_map.h>
#include <absl/container/btree_set.h>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_join.h>

namespace lsxcommon {
namespace gemma_dense {

namespace {
void MergeGenerationConfigEos(const std::string &dir, GemmaDenseTopology &top)
{
    lsxcommon::config::MergeGenerationConfigEos(dir, top.eos_ids);
}

std::optional<ParsedTensor> match_layer(const std::string &name,
                                        const std::regex &re, TensorKind kind)
{
    std::smatch m;
    if (!std::regex_match(name, m, re)) return std::nullopt;
    ParsedTensor p;
    p.kind = kind;
    if (!absl::SimpleAtoi(m[1].str(), &p.layer)) return std::nullopt;
    return p;
}

std::regex &re_linear(const std::string &suffix)
{
    static absl::flat_hash_map<std::string, std::regex> cache;
    const std::string pat =
        R"((?:model\.)?language_model\.layers\.(\d+)\.)" + suffix;
    auto it = cache.find(suffix);
    if (it == cache.end())
        it = cache.emplace(suffix, std::regex(pat)).first;
    return it->second;
}

bool parse_text_config(const std::string &json, GemmaDenseTopology &t)
{
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json.data(), json.size());
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS) return false;
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) return false;

    simdjson::ondemand::object src = root;
    if (auto tc = root["text_config"].get_object(); tc.error() == simdjson::SUCCESS)
        src = tc.value();

    auto get_i = [&](simdjson::ondemand::object &o, const char *k, int dflt) {
        int64_t v;
        if (o[k].get_int64().get(v) != simdjson::SUCCESS) return dflt;
        return static_cast<int>(v);
    };
    auto get_d = [&](simdjson::ondemand::object &o, const char *k, double dflt) {
        simdjson::ondemand::value x;
        if (o[k].get(x) != simdjson::SUCCESS) return dflt;
        if (auto d = x.get_double(); d.error() == simdjson::SUCCESS)
            return d.value();
        if (auto i = x.get_int64(); i.error() == simdjson::SUCCESS)
            return static_cast<double>(i.value());
        return dflt;
    };

    t.hidden_size = get_i(src, "hidden_size", t.hidden_size);
    t.intermediate_size =
        get_i(src, "intermediate_size", t.intermediate_size);
    t.vocab_size = get_i(src, "vocab_size", t.vocab_size);
    // config.json spells it num_hidden_layers; model.index.json writes
    // num_layers. Accept both so the converted-index round-trip works.
    {
        int64_t v;
        if (src["num_hidden_layers"].get_int64().get(v) == simdjson::SUCCESS)
            t.num_layers = static_cast<int>(v);
        else if (src["num_layers"].get_int64().get(v) == simdjson::SUCCESS)
            t.num_layers = static_cast<int>(v);
    }
    t.total_pinned_tensors =
        get_i(src, "total_pinned_tensors", t.total_pinned_tensors);
    t.skipped_visual_tensors =
        get_i(src, "skipped_visual_tensors", t.skipped_visual_tensors);
    t.skipped_shared_kv_tensors = get_i(src, "skipped_shared_kv_tensors",
                                       t.skipped_shared_kv_tensors);
    if (auto m = root["model"].get_string(); m.error() == simdjson::SUCCESS)
        t.model_name = std::string(m.value());
    else if (auto m2 = src["model"].get_string();
             m2.error() == simdjson::SUCCESS)
        t.model_name = std::string(m2.value());
    t.num_attention_heads =
        get_i(src, "num_attention_heads", t.num_attention_heads);
    t.num_key_value_heads =
        get_i(src, "num_key_value_heads", t.num_key_value_heads);
    t.num_global_key_value_heads = get_i(
        src, "num_global_key_value_heads", t.num_global_key_value_heads);
    t.head_dim = get_i(src, "head_dim", t.head_dim);
    t.global_head_dim = get_i(src, "global_head_dim", t.global_head_dim);
    t.sliding_window = get_i(src, "sliding_window", t.sliding_window);
    // Per-Layer Embeddings (gemma-4 "E4B" variant) and KV sharing. Both default
    // to 0, which is the 31B/12B shape: "absent" must mean "not in this
    // checkpoint", never "a sibling's value".
    t.hidden_size_per_layer_input =
        get_i(src, "hidden_size_per_layer_input", t.hidden_size_per_layer_input);
    t.vocab_size_per_layer_input =
        get_i(src, "vocab_size_per_layer_input", t.vocab_size_per_layer_input);
    t.num_kv_shared_layers =
        get_i(src, "num_kv_shared_layers", t.num_kv_shared_layers);
    {
        bool b = false;
        if (src["attention_k_eq_v"].get_bool().get(b) == simdjson::SUCCESS)
            t.attention_k_eq_v = b;
    }
    t.rms_norm_eps =
        static_cast<float>(get_d(src, "rms_norm_eps", t.rms_norm_eps));
    t.final_logit_softcapping = static_cast<float>(
        get_d(src, "final_logit_softcapping", t.final_logit_softcapping));

    // Per-layer-type RoPE parameters (the real checkpoint nests them under
    // rope_parameters.{full_attention,sliding_attention}).
    if (auto ro = src["rope_parameters"].get_object();
        ro.error() == simdjson::SUCCESS) {
        simdjson::ondemand::object rope = ro.value();
        if (auto fa = rope["full_attention"].get_object();
            fa.error() == simdjson::SUCCESS) {
            simdjson::ondemand::object f = fa.value();
            t.partial_rotary_factor = static_cast<float>(
                get_d(f, "partial_rotary_factor", t.partial_rotary_factor));
            t.rope_theta_full = static_cast<float>(
                get_d(f, "rope_theta", t.rope_theta_full));
        }
        if (auto sa = rope["sliding_attention"].get_object();
            sa.error() == simdjson::SUCCESS) {
            simdjson::ondemand::object s = sa.value();
            t.rope_theta_sliding = static_cast<float>(
                get_d(s, "rope_theta", t.rope_theta_sliding));
        }
    }

    if (auto lt = src["layer_types"].get_array();
        lt.error() == simdjson::SUCCESS) {
        t.layer_types.clear();
        for (auto v : lt.value()) {
            std::string_view sv;
            if (v.get_string().get(sv) == simdjson::SUCCESS)
                t.layer_types.emplace_back(sv);
        }
    }

    // Special ids. The top-level config carries the full eos array (text_config
    // keeps only the first element); the converted index stores `eos_ids`.
    {
        int64_t v;
        if (root["bos_token_id"].get_int64().get(v) == simdjson::SUCCESS)
            t.bos_id = static_cast<int>(v);
        else if (src["bos_token_id"].get_int64().get(v) == simdjson::SUCCESS)
            t.bos_id = static_cast<int>(v);
        if (root["pad_token_id"].get_int64().get(v) == simdjson::SUCCESS)
            t.pad_id = static_cast<int>(v);
        else if (src["pad_token_id"].get_int64().get(v) == simdjson::SUCCESS)
            t.pad_id = static_cast<int>(v);

        t.eos_ids.clear();
        auto collect = [&](simdjson::ondemand::object &o) {
            if (auto arr = o["eos_token_id"].get_array();
                arr.error() == simdjson::SUCCESS) {
                for (auto x : arr.value()) {
                    int64_t e;
                    if (x.get_int64().get(e) == simdjson::SUCCESS)
                        t.eos_ids.push_back(static_cast<int>(e));
                }
                return !t.eos_ids.empty();
            }
            if (o["eos_token_id"].get_int64().get(v) == simdjson::SUCCESS) {
                t.eos_ids.push_back(static_cast<int>(v));
                return true;
            }
            return false;
        };
        if (auto arr = root["eos_ids"].get_array();
            arr.error() == simdjson::SUCCESS) {
            for (auto x : arr.value()) {
                int64_t e;
                if (x.get_int64().get(e) == simdjson::SUCCESS)
                    t.eos_ids.push_back(static_cast<int>(e));
            }
        }
        if (t.eos_ids.empty() && !collect(root)) collect(src);
        if (t.eos_ids.empty() &&
            root["eos_id"].get_int64().get(v) == simdjson::SUCCESS)
            t.eos_ids.push_back(static_cast<int>(v));
    }
    // A config that omits a geometry field cannot be converted: this struct
    // serves several checkpoints, so the value a default would supply is
    // another size's. (The gate would refuse the tree at Load; failing here
    // instead saves the GPU pass.)
    //
    // `num_global_key_value_heads` is the one field the CONVERTER may derive:
    // medgemma-2-E4B ships it as `null`, and the k_proj row count of a
    // full-attention layer states it unambiguously. The converter re-runs the
    // strict gate after deriving, so a checkpoint where the shapes do not
    // settle it still fails here.
    const std::string missing = ValidateGemmaDenseTopology(t, true);
    if (!missing.empty()) {
        t.error_msg = "config.json is missing geometry: " + missing;
        return false;
    }
    // PLE is all-or-nothing: a per-layer width without the packed table's
    // vocabulary (or the reverse) is a config the loader cannot serve.
    if ((t.hidden_size_per_layer_input > 0) !=
        (t.vocab_size_per_layer_input > 0)) {
        t.error_msg =
            "config.json declares one PLE width and not the other "
            "(hidden_size_per_layer_input / vocab_size_per_layer_input)";
        return false;
    }
    if (t.num_kv_shared_layers < 0 || t.num_kv_shared_layers >= t.num_layers) {
        t.error_msg = "config.json: num_kv_shared_layers must be in "
                      "[0, num_hidden_layers)";
        return false;
    }
    return true;
}

std::vector<std::string> generate_expected_names(const GemmaDenseTopology &top)
{
    std::vector<std::string> expected;
    expected.push_back("model.language_model.embed_tokens.weight");
    expected.push_back("model.language_model.norm.weight");
    // Per-Layer Embeddings are globals: the packed token-identity table, the
    // context projection and the 256-wide norm over its output.
    if (top.HasPle()) {
        expected.push_back(
            "model.language_model.embed_tokens_per_layer.weight");
        expected.push_back(
            "model.language_model.per_layer_model_projection.weight");
        expected.push_back(
            "model.language_model.per_layer_projection_norm.weight");
    }

    for (int l = 0; l < top.num_layers; ++l) {
        const std::string base =
            absl::StrCat("model.language_model.layers.", l, ".");
        const bool full = top.IsFull(l);
        // A KV-shared layer ships NO k_proj / v_proj / k_norm: its K/V comes
        // from the last non-shared layer of its own type.
        const bool shared = top.IsKvShared(l);
        // `attention_k_eq_v` (31B/12B) ties V to K on the FULL layers only;
        // the E4B variant sets it false and every layer owns a v_proj.
        const bool tied_v = top.attention_k_eq_v && full;
        for (const char *s : {
                 "input_layernorm.weight",
                 "post_attention_layernorm.weight",
                 "pre_feedforward_layernorm.weight",
                 "post_feedforward_layernorm.weight",
                 "layer_scalar",
                 // PLE triple: present on EVERY layer, shared ones included.
                 top.HasPle() ? "per_layer_input_gate.weight" : nullptr,
                 top.HasPle() ? "per_layer_projection.weight" : nullptr,
                 top.HasPle() ? "post_per_layer_input_norm.weight" : nullptr,
                 "mlp.gate_proj.weight",
                 "mlp.up_proj.weight",
                 "mlp.down_proj.weight",
                 "self_attn.q_proj.weight",
                 shared ? nullptr : "self_attn.k_proj.weight",
                 (shared || tied_v) ? nullptr : "self_attn.v_proj.weight",
                 "self_attn.o_proj.weight",
                 "self_attn.q_norm.weight",
                 shared ? nullptr : "self_attn.k_norm.weight",
             }) {
            if (s) expected.push_back(base + s);
        }
    }
    return expected;
}

// STRICT coverage: this family has no second branch to accommodate, so a
// tensor that is neither expected nor known ballast is a hard error. Silently
// skipping it is how a MoE checkpoint gets fed to a dense loader (or the
// reverse) and produces a model that "answers, but not the model's answers".
arrow::Status CheckNoUnexpectedTensors(
    const std::vector<std::string> &expected,
    const std::vector<std::string> &present)
{
    const absl::flat_hash_set<std::string> want(expected.begin(),
                                                expected.end());
    std::vector<std::string> extra;
    for (const auto &n : present)
        if (!want.count(n)) extra.push_back(n);
    if (extra.empty()) return arrow::Status::OK();
    std::sort(extra.begin(), extra.end());
    return arrow::Status::Invalid(
        "unexpected tensor(s) for the dense Gemma-4 layout: ",
        absl::StrJoin(extra, ", "));
}

} // namespace

ParsedTensor classify_gemma_dense_tensor(const std::string &name)
{
    using K = TensorKind;

    // Multimodal fat (vision tower / vision embed / unified vision_embedder /
    // audio projection) — stored and counted, never applied (this is a
    // text-only runtime). The `gemma4_unified` wrapper (gemma-4-12B-it) ships
    // `model.vision_embedder.*` (patch projection + position table, no
    // transformer) and one `model.embed_audio.embedding_projection` instead of
    // the 26B/31B vision export, so both namings have to be claimed here; an
    // unclaimed name is a hard conversion error, never a silent skip.
    if (name.rfind("model.vision_tower.", 0) == 0 ||
        name.rfind("vision_tower.", 0) == 0 ||
        name.rfind("model.vision_embedder.", 0) == 0 ||
        name.rfind("vision_embedder.", 0) == 0 ||
        // The `gemma4` conditional-generation wrapper (medgemma-2) ships the
        // FULL audio Conformer tower as well. Match on the prefix, not on
        // `.weight`: 744 of its 751 tensors are input_max/input_min/output_max/
        // output_min clip scalars plus per_dim_scale, and a suffix rule would
        // leave them unclassified.
        name.rfind("model.audio_tower.", 0) == 0 ||
        name.rfind("audio_tower.", 0) == 0 ||
        name.rfind("model.embed_vision.", 0) == 0 ||
        name.rfind("embed_vision.", 0) == 0 ||
        name.rfind("model.embed_audio.", 0) == 0 ||
        name.rfind("embed_audio.", 0) == 0)
        return {K::Visual, -1};

    if (name == "model.language_model.embed_tokens.weight")
        return {K::Embed, -1};
    if (name == "model.language_model.norm.weight") return {K::FinalNorm, -1};

    // Per-Layer Embeddings (gemma-4 "E4B" variant). The packed table is a
    // SECOND embedding — folding it into Embed would make the tied-head kernel
    // read 10752-wide rows out of a 2560-wide table.
    if (name == "model.language_model.embed_tokens_per_layer.weight")
        return {K::PleEmbed, -1};
    if (name == "model.language_model.per_layer_model_projection.weight")
        return {K::PleModelProj, -1};
    if (name == "model.language_model.per_layer_projection_norm.weight")
        return {K::PleProjNorm, -1};

    auto P = [&](K kind, const char *suffix) -> std::optional<ParsedTensor> {
        return match_layer(name, re_linear(suffix), kind);
    };

    if (auto p = P(K::PleGate, R"(per_layer_input_gate\.weight$)")) return *p;
    if (auto p = P(K::PleProj, R"(per_layer_projection\.weight$)")) return *p;
    if (auto p = P(K::PlePostNorm, R"(post_per_layer_input_norm\.weight$)"))
        return *p;
    if (auto p = P(K::LayerScalar, R"(layer_scalar$)")) return *p;
    if (auto p = P(K::AttnQNorm, R"(self_attn\.q_norm\.weight$)")) return *p;
    if (auto p = P(K::AttnKNorm, R"(self_attn\.k_norm\.weight$)")) return *p;
    if (auto p = P(K::AttnQ, R"(self_attn\.q_proj\.weight$)")) return *p;
    if (auto p = P(K::AttnK, R"(self_attn\.k_proj\.weight$)")) return *p;
    if (auto p = P(K::AttnV, R"(self_attn\.v_proj\.weight$)")) return *p;
    if (auto p = P(K::AttnO, R"(self_attn\.o_proj\.weight$)")) return *p;
    if (auto p = P(K::MlpGate, R"(mlp\.gate_proj\.weight$)")) return *p;
    if (auto p = P(K::MlpUp, R"(mlp\.up_proj\.weight$)")) return *p;
    if (auto p = P(K::MlpDown, R"(mlp\.down_proj\.weight$)")) return *p;
    if (auto p = P(K::InputNorm, R"(input_layernorm\.weight$)")) return *p;
    if (auto p = P(K::PostNorm, R"(post_attention_layernorm\.weight$)"))
        return *p;
    if (auto p = P(K::PreFFN, R"(pre_feedforward_layernorm\.weight$)")) return *p;
    if (auto p = P(K::PostFFN, R"(post_feedforward_layernorm\.weight$)"))
        return *p;

    return {K::Unknown, -1};
}

ParsedTensor classify_gemma_dense_tensor_for(const std::string &name,
                                             const GemmaDenseTopology &top)
{
    ParsedTensor p = classify_gemma_dense_tensor(name);
    // A KV-shared layer transports its K/V from the producer layer, so its own
    // k_proj / v_proj / k_norm are dead weight. The real checkpoint ships them
    // (the upstream module does not even declare the attributes, and the loader
    // lists them as unexpected keys), which is why this is a strip-and-count and
    // not a refusal.
    if (p.layer >= 0 && top.IsKvShared(p.layer)) {
        switch (p.kind) {
        case TensorKind::AttnK:
        case TensorKind::AttnV:
        case TensorKind::AttnKNorm:
            p.kind = TensorKind::SharedKvBallast;
            break;
        default:
            break;
        }
    }
    return p;
}

bool gemma_dense_tensor_is_nvfp4(TensorKind kind)
{
    switch (kind) {
    case TensorKind::AttnQ:
    case TensorKind::AttnK:
    case TensorKind::AttnV:
    case TensorKind::AttnO:
    case TensorKind::MlpGate:
    case TensorKind::MlpUp:
    case TensorKind::MlpDown:
    case TensorKind::Embed:
    // The PLE projections are ordinary linears and take the same 4-bit plane;
    // the two PLE RMSNorms stay high precision like every other norm.
    case TensorKind::PleEmbed:
    case TensorKind::PleModelProj:
    case TensorKind::PleGate:
    case TensorKind::PleProj:
        return true;
    default:
        return false;
    }
}

// ── Topology ────────────────────────────────────────────────────────────────

GemmaDenseTopology load_gemma_dense_topology(const std::string &config_path)
{
    GemmaDenseTopology top;
    std::ifstream f(config_path);
    if (!f) {
        top.error_msg = "cannot open config file: " + config_path;
        return top;
    }
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    if (!parse_text_config(json, top)) {
        // Keep the reason parse_text_config recorded (a missing geometry field
        // names the field); "failed to parse" alone sends the next reader
        // hunting the whole config.
        GemmaDenseTopology failed;
        failed.error_msg = top.error_msg.empty()
                               ? "failed to parse config JSON: " + config_path
                               : top.error_msg + " (" + config_path + ")";
        return failed;
    }

    MergeGenerationConfigEos(
        std::filesystem::path(config_path).parent_path().string(), top);

    std::string verr;
    if (!ParseVramBlock(json, top.vram, verr)) {
        // Absent vram block is fine at conversion time (it gets written);
        // only a malformed present block is an error.
        if (json.find("\"vram\"") != std::string::npos) {
            GemmaDenseTopology failed;
            failed.error_msg = verr;
            return failed;
        }
    }
    return top;
}

arrow::Status WriteGemmaDenseModelIndex(const std::string &output_root,
                                       const GemmaDenseTopology &top,
                                       bool residual_plane)
{
    namespace fs = std::filesystem;
    const auto dir = fs::path(output_root);
    if (!fs::exists(dir)) {
        auto st = fs::create_directories(dir);
        if (!st) return arrow::Status::IOError("cannot create ", dir.string());
    }

    std::ostringstream j;
    j << "{\n"
      << "  \"layout\": 2,\n"
      << "  \"model\": \"" << top.model_name << "\",\n"
      // No codec keys (design §2.4.3 rule 5): the per-layer map is
      // artifact.fb::layer_codec. The index keeps geometry only.
      << "  \"num_layers\": " << top.num_layers << ",\n  \"layer_types\": [";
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
      << ",\n  \"num_global_key_value_heads\": " << top.num_global_key_value_heads
      << ",\n  \"head_dim\": " << top.head_dim
      << ",\n  \"global_head_dim\": " << top.global_head_dim
      << ",\n  \"sliding_window\": " << top.sliding_window
      // Variant fields (gemma-4 "E4B"): the loader must know whether the tree
      // carries PLE and whether its last layers share K/V, and a tree that
      // claims a mechanism it does not hold has to be visible.
      << ",\n  \"hidden_size_per_layer_input\": "
      << top.hidden_size_per_layer_input
      << ",\n  \"vocab_size_per_layer_input\": "
      << top.vocab_size_per_layer_input
      << ",\n  \"num_kv_shared_layers\": " << top.num_kv_shared_layers
      << ",\n  \"attention_k_eq_v\": "
      << (top.attention_k_eq_v ? "true" : "false")
      << ",\n  \"rms_norm_eps\": " << top.rms_norm_eps
      << ",\n  \"rope_theta_full\": " << top.rope_theta_full
      << ",\n  \"partial_rotary_factor\": " << top.partial_rotary_factor
      << ",\n  \"rope_theta_sliding\": " << top.rope_theta_sliding
      << ",\n  \"final_logit_softcapping\": " << top.final_logit_softcapping
      << ",\n  \"bos_id\": " << top.bos_id << ",\n  \"eos_ids\": [";
    for (size_t i = 0; i < top.eos_ids.size(); ++i) {
        if (i) j << ",";
        j << top.eos_ids[i];
    }
    j << "]"
      << ",\n  \"residual\": \""
      << (residual_plane ? "attn+mlp" : "none") << "\","
      << "\n  \"pad_id\": " << top.pad_id
      << ",\n  \"total_pinned_tensors\": " << top.total_pinned_tensors
      << ",\n  \"skipped_visual_tensors\": " << top.skipped_visual_tensors
      << ",\n  \"skipped_shared_kv_tensors\": "
      << top.skipped_shared_kv_tensors
      << ",\n" << FormatVramJson(top.vram) << "\n}";

    std::ofstream out(dir / "model.index.json");
    if (!out) return arrow::Status::IOError("cannot write model.index.json");
    out << j.str();
    return arrow::Status::OK();
}

// ── Converter ───────────────────────────────────────────────────────────────

arrow::Status ConvertGemmaDenseModel(const std::string &input_path,
                                     const std::string &output_root,
                                     const GemmaDenseConvertOptions &opts,
                                     GemmaDenseConversionStats *stats)
{
    namespace fs = std::filesystem;

    // One profile per tree, resolved HERE so the branch is a property of the
    // conversion rather than of every tensor. `kDefault` is a flagless run, and
    // every artifact measured before profiles existed is nvfp4.
    const lsxcommon::CodecProfile profile =
        opts.profile == lsxcommon::CodecProfile::kDefault
            ? lsxcommon::CodecProfile::kNvFp4
            : opts.profile;
    const bool int8_weights = profile == lsxcommon::CodecProfile::kInt8W8A16;
    if (profile != lsxcommon::CodecProfile::kNvFp4 && !int8_weights)
        return arrow::Status::Invalid(
            "gemma-4 dense writes nvfp4 or int8-w8a16; profile '",
            lsxcommon::CodecProfileName(profile), "' has no converted form");

    auto model = lsxcommon::scan_directory(input_path);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards found in ",
                                      input_path);

    // Layer count + q-projection row counts from tensor names. Full-attention
    // layers carry the global KV geometry (q rows = heads*global_head_dim), so
    // the type decision needs config geometry: rows are collected first.
    int max_layer = -1;
    absl::btree_map<int, int64_t> q_rows_by_layer;
    absl::btree_map<int, int64_t> k_rows_by_layer;
    int64_t skipped_visual = 0;
    for (auto &shard : model.shards)
        for (auto &t : shard.tensors) {
            auto p = classify_gemma_dense_tensor(t.name);
            if (p.kind == TensorKind::Unknown) continue;
            if (p.kind == TensorKind::Visual) {
                ++skipped_visual;
                continue;
            }
            if (p.layer >= 0) {
                max_layer = std::max(max_layer, p.layer);
                if (p.kind == TensorKind::AttnQ && t.shape.size() == 2)
                    q_rows_by_layer[p.layer] = t.shape[0];
                if (p.kind == TensorKind::AttnK && t.shape.size() == 2)
                    k_rows_by_layer[p.layer] = t.shape[0];
            }
        }
    if (max_layer < 0)
        return arrow::Status::Invalid("no recognized layer tensors in ",
                                      input_path);

    // config.json is mandatory and authoritative.
    const auto cfg_path = fs::path(input_path) / "config.json";
    if (!fs::exists(cfg_path))
        return arrow::Status::Invalid("config.json not found in ", input_path);
    GemmaDenseTopology top;
    {
        std::ifstream cf(cfg_path, std::ios::binary | std::ios::ate);
        if (!cf) return arrow::Status::IOError("cannot open ", cfg_path.string());
        const auto csz = cf.tellg();
        cf.seekg(0);
        std::string cjson(static_cast<size_t>(csz), '\0');
        cf.read(cjson.data(), csz);
        if (!parse_text_config(cjson, top))
            return arrow::Status::Invalid(
                top.error_msg.empty() ? "failed to parse config"
                                      : top.error_msg,
                cfg_path.string());
        MergeGenerationConfigEos(input_path, top);
    }

    const int cfg_num_layers = top.num_layers;
    top.num_layers = max_layer + 1;
    // The checkpoint this tree came from: the input directory's leaf, never a
    // literal (one converter serves every dense Gemma-4 member).
    top.model_name = fs::path(input_path).filename().string();

    // Layer-type decision: a layer is full_attention when its q width matches
    // heads*global_head_dim (real checkpoint: sliding q [8192,5376] =
    // 32x256, full q [16384,5376] = 32x512). The config's layer_types array,
    // when complete and consistent with the shapes, wins; a contradiction is an
    // error, never a silent re-derivation.
    {
        std::vector<std::string> by_shape;
        by_shape.reserve(static_cast<size_t>(top.num_layers));
        for (int l = 0; l < top.num_layers; ++l) {
            const int64_t rows =
                q_rows_by_layer.count(l) ? q_rows_by_layer[l] : -1;
            const bool full =
                rows >= 0 &&
                rows == static_cast<int64_t>(top.num_attention_heads) *
                            top.global_head_dim;
            by_shape.push_back(full ? "full_attention" : "sliding_attention");
        }
        if (static_cast<int>(top.layer_types.size()) == top.num_layers) {
            for (int l = 0; l < top.num_layers; ++l) {
                const bool cfg_full =
                    top.layer_types[static_cast<size_t>(l)] == "full_attention";
                if (cfg_full !=
                    (by_shape[static_cast<size_t>(l)] == "full_attention"))
                    return arrow::Status::Invalid(
                        "layer_types[", l, "]=\"",
                        top.layer_types[static_cast<size_t>(l)],
                        "\" contradicts the tensor-derived attention shape");
            }
        } else {
            top.layer_types = std::move(by_shape);
        }
    }

    // `num_global_key_value_heads` is derivable from the checkpoint and is
    // absent (null) in medgemma-2-E4B's config.json. A full-attention layer's
    // k_proj row count / global_head_dim IS that number; every full layer must
    // agree, and a checkpoint where they disagree is refused rather than
    // averaged. Sliding layers get the same cross-check against
    // num_key_value_heads, which the config does state.
    {
        int derived_global = -1;
        for (int l = 0; l < top.num_layers; ++l) {
            if (!k_rows_by_layer.count(l)) continue;
            const int64_t rows = k_rows_by_layer[l];
            if (top.IsFull(l)) {
                if (rows % top.global_head_dim != 0)
                    return arrow::Status::Invalid(
                        "layers.", l, ".self_attn.k_proj has ", rows,
                        " rows, not a multiple of global_head_dim ",
                        top.global_head_dim);
                const int nkv = static_cast<int>(rows / top.global_head_dim);
                if (derived_global < 0)
                    derived_global = nkv;
                else if (derived_global != nkv)
                    return arrow::Status::Invalid(
                        "full-attention layers disagree on the global KV head "
                        "count: layers.", l, " has ", nkv, ", an earlier full "
                        "layer has ", derived_global);
            } else {
                if (rows % top.head_dim != 0)
                    return arrow::Status::Invalid(
                        "layers.", l, ".self_attn.k_proj has ", rows,
                        " rows, not a multiple of head_dim ", top.head_dim);
                const int nkv = static_cast<int>(rows / top.head_dim);
                if (top.num_key_value_heads > 0 &&
                    nkv != top.num_key_value_heads)
                    return arrow::Status::Invalid(
                        "layers.", l, ".self_attn.k_proj implies ", nkv,
                        " KV heads; config.json says ", top.num_key_value_heads);
            }
        }
        if (top.num_global_key_value_heads > 0) {
            if (derived_global > 0 &&
                derived_global != top.num_global_key_value_heads)
                return arrow::Status::Invalid(
                    "config.json says num_global_key_value_heads = ",
                    top.num_global_key_value_heads, "; the tensors say ",
                    derived_global);
        } else if (derived_global > 0) {
            top.num_global_key_value_heads = derived_global;
        } else {
            // No non-shared full layer to measure (a sliding-only tree is
            // legal): fall back to the sliding count, which is what upstream's
            // `num_key_value_heads` means when the global field is absent.
            top.num_global_key_value_heads =
                top.num_key_value_heads > 0 ? top.num_key_value_heads : 1;
        }
    }
    {
        const std::string missing = ValidateGemmaDenseTopology(top);
        if (!missing.empty())
            return arrow::Status::Invalid("geometry still incomplete after "
                                          "derivation: ", missing);
    }

    ARROW_RETURN_NOT_OK(integrity::VerifyTensorDescriptors(input_path, model));

    const auto expected = generate_expected_names(top);
    std::vector<std::string> present_names;
    absl::flat_hash_set<int> present_layers;
    std::vector<std::string> unclassified;
    int64_t skipped_shared_kv = 0;
    for (auto &shard : model.shards)
        for (auto &t : shard.tensors) {
            // Topology-aware: a K/V weight on a KV-shared layer is dead ballast
            // the real checkpoint ships (see classify_gemma_dense_tensor_for).
            auto p = classify_gemma_dense_tensor_for(t.name, top);
            if (p.kind == TensorKind::Unknown) {
                unclassified.push_back(t.name);
                continue;
            }
            if (p.kind == TensorKind::Visual) continue;
            if (p.kind == TensorKind::SharedKvBallast) {
                ++skipped_shared_kv;
                continue;
            }
            present_names.push_back(t.name);
            if (p.layer >= 0) present_layers.insert(p.layer);
        }
    if (!unclassified.empty()) {
        std::sort(unclassified.begin(), unclassified.end());
        return arrow::Status::Invalid(
            "unclassified tensor(s) — the dense Gemma-4 converter refuses to "
            "drop them: ",
            absl::StrJoin(unclassified, ", "));
    }
    ARROW_RETURN_NOT_OK(
        integrity::CheckTensorCoverage(expected, present_names, "gemma_dense"));
    ARROW_RETURN_NOT_OK(CheckNoUnexpectedTensors(expected, present_names));
    ARROW_RETURN_NOT_OK(
        integrity::CheckLayerContiguity(top.num_layers, present_layers));

    // Geometry cross-check: embed [V,H].
    int64_t embed_v = 0, embed_h = 0;
    for (auto &shard : model.shards)
        for (auto &t : shard.tensors) {
            auto p = classify_gemma_dense_tensor(t.name);
            if (p.kind == TensorKind::Embed && t.shape.size() == 2) {
                embed_v = t.shape[0];
                embed_h = t.shape[1];
            }
        }
    ARROW_RETURN_NOT_OK(integrity::CheckGeometryFields({
        {"num_layers", {cfg_num_layers, top.num_layers}},
        {"vocab_size", {top.vocab_size, static_cast<int>(embed_v)}},
        {"hidden_size", {top.hidden_size, static_cast<int>(embed_h)}},
    }));

    // ── Staging pre-pass: how many tensors each group will produce ─────────
    //
    // The converter writes a group (the globals, or one layer) the moment it is
    // complete and releases its records, so the bytes it holds are bounded by
    // "globals + the layers still in flight" instead of by the model. What makes
    // that order-independent is counting the members up front: the same loop that
    // classified the tensors already walks every one of them.
    //
    // Measured motivation (2026-12-02, qwen3.5-9b on this board): the converter
    // accumulated every layer and wrote at the end, so the peak was "whole model
    // + one Arrow copy of it" and the run was SIGKILLed (exit 137) while writing
    // `global.arrow`.
    int64_t expected_global = 0;
    absl::btree_map<int, int64_t> expected_per_layer;
    for (auto &shard : model.shards)
        for (auto &t : shard.tensors) {
            auto p = classify_gemma_dense_tensor_for(t.name, top);
            if (p.kind == TensorKind::Unknown || p.kind == TensorKind::Visual ||
                p.kind == TensorKind::SharedKvBallast)
                continue;
            if (p.layer < 0) ++expected_global;
            else ++expected_per_layer[p.layer];
        }
    int64_t seen_global = 0;
    absl::btree_map<int, int64_t> seen_per_layer;
    int64_t peak_staged = 0;
    int layers_flushed = 0;

    // Dense weights are emitted as a triple of pinned records
    // (<name>.packed E2M1 nibbles | <name>.scales E4M3 per 16 | <name>.
    // global_scale F32); the loader detects the triple and uploads an
    // LsxNvfp4Weight instead of the raw BF16 tensor.
    //
    // Each record NAMES its codec. Verifier rule D1 rejects `U8` on a weight
    // plane (it was the old ambiguous spelling of "NVFP4 nibbles, if a .scales
    // sibling exists"), and the codec-profile path runs ScanArtifactTree before
    // it publishes anything: a tree written with U8 quantised on the GPU for
    // minutes and was then thrown away with "the converted tree is not a valid
    // artifact".
    auto append_nvfp4_records = [](const std::string &base,
                                   const std::vector<uint8_t> &packed,
                                   const std::vector<uint8_t> &scales,
                                   float global_scale,
                                   const std::vector<int64_t> &shape,
                                   std::vector<TensorRecord> &dst) {
        TensorRecord pk, sc, gs;
        pk.name = base + ".packed";
        pk.dtype = "NVFP4";
        pk.shape = shape;
        pk.data = packed;
        sc.name = base + ".scales";
        // E4M3 block scales: a companion (no codec bit of its own, D2), named
        // for what it is rather than as bytes.
        sc.dtype = "F8_E4M3";
        sc.shape = shape;
        sc.data = scales;
        gs.name = base + ".global_scale";
        gs.dtype = "F32";
        gs.shape = {1};
        const auto *p = reinterpret_cast<const uint8_t *>(&global_scale);
        gs.data.assign(p, p + 4);
        dst.push_back(std::move(pk));
        dst.push_back(std::move(sc));
        dst.push_back(std::move(gs));
    };

    // `int8-w8a16`: one I8 plane plus its `<name>.scale` F32 companion (one
    // scale per OUTER row), as two sibling records in the same PinnedSchema file
    // the NVFP4 triple would have lived in. The arithmetic is
    // lsxcommon/int8_quant.h; this only chooses the record layout, which is the
    // one `fastload::AppendStoredPlaneJobs` reads back on the load side.
    //
    // No residual plane: the residual exists to recover 4-bit body error, and
    // 8-bit codes do not need it (granite-switch records the same decision).
    // The device window is a MEMORY knob and never a numeric one: the quantizer
    // is per row, so blocking changes no code and no scale (pinned by
    // tests/test_int8_quant.cu). 256 MiB holds a block of rows comfortably while
    // leaving the pool to the page cache and the decode arena — measured
    // 2026-12-08, the one-shot upload of the PLE table is 5.62 GiB of source plus
    // 2.81 GiB of codes and fails as cudaMalloc ENOMEM on this board.
    // ── The int8 plane, STREAMED from the shard ──────────────────────────
    //
    // This deliberately does NOT take the tensor's bytes. The packed PLE table is
    // 5.25 GiB of BF16 source; holding it beside the 2.62 GiB of codes it becomes
    // measured 9.69 GiB peak RSS for one conversion, which on a 15.29 GiB unified
    // pool (page cache and device memory are the SAME physical memory) is what
    // made this conversion fail six times and succeed on the seventh at identical
    // input.
    //
    // So: read one row block at a time and hand it to the quantiser. Rows are
    // independent — one scale per row, reduced within the row — so the split
    // changes no code and no scale; `test_int8_quant_blocked` pins blocked ==
    // one-shot and `test_gemma_dense_e4b_convert` pins the record layout.
    auto append_int8_records = [&](const std::string &base,
                                   const SafetensorsModel::Shard &shard,
                                   const TensorInfo &t,
                                   std::vector<TensorRecord> &dst) -> bool {
        if (t.shape.size() != 2) return false;
        const int64_t rows = t.shape[0];
        const int64_t cols = t.shape[1];
        int64_t row_bytes = 0;
        if (rows <= 0 || cols <= 0 ||
            !int8q::Int8SourceRowBytes(cols, t.dtype, &row_bytes))
            return false;
        int8q::Int8BlockPlan plan;
        const int64_t block_rows =
            std::min(int8q::Int8BlockRows(cols, t.dtype, plan.max_block_bytes),
                     rows);
        if (block_rows <= 0) {
            spdlog::error("[gemma_dense_convert] {}: the block window cannot "
                          "hold one row of {} columns — refusing rather than "
                          "allocating past the requested ceiling",
                          base, cols);
            return false;
        }

        std::vector<uint8_t> codes, scale_bytes;
        // Reserve what the plane will be: a 5.25 GiB reallocation storm mid-table
        // would double the peak the streaming is here to avoid.
        codes.reserve(static_cast<size_t>(rows * cols));
        scale_bytes.reserve(static_cast<size_t>(rows) * sizeof(float));

        for (int64_t first = 0; first < rows; first += block_rows) {
            const int64_t n = std::min(block_rows, rows - first);
            auto blk = ReadTensorRowRangeChecked(input_path, shard, t, row_bytes,
                                                 first, n);
            if (!blk.ok()) {
                spdlog::error("[gemma_dense_convert] {}", blk.detail);
                return false;
            }
            if (!int8q::QuantizeRowBlockToPlane(blk.bytes.data(), n, cols, t.dtype,
                                                codes, scale_bytes))
                return false;
            ++plan.blocks_used;
        }

        TensorRecord w, sc;
        w.name = base;
        w.dtype = "I8";
        w.shape = t.shape;
        w.data = std::move(codes);
        sc.name = base + ".scale";
        sc.dtype = "F32";
        sc.shape = {rows};
        sc.data = std::move(scale_bytes);
        dst.push_back(std::move(w));
        dst.push_back(std::move(sc));
        // Only the SPLIT case is worth a line: a plane that went in as one block
        // says nothing a reader needs, and there are hundreds of them. The split
        // case is the 5 GiB table, and the number to state is the realised
        // window, not the requested ceiling.
        if (block_rows < rows)
            spdlog::info("[gemma_dense_convert] {}: {}x{} int8 streamed in {} "
                         "block(s) of {} rows (window {} MiB)",
                         base, rows, cols, plan.blocks_used, block_rows,
                         (block_rows * (row_bytes + cols + 4)) >> 20);
        return true;
    };

    const auto pinned_dir = fs::path(output_root) / "pinned";
    // ── Tokenizer, BEFORE the first write (design §6.2.2) ────────────────
    // This ran after the last write until 2026-12-03, so a missing or
    // malformed tokenizer left a complete weight tree on disk that nothing
    // could load. The helper creates the pinned dir, builds into it, and
    // removes it again on failure, so a refusal here costs nothing.
    // Tokenizer bridge (mandatory): the real checkpoint resolves specials via
    // tokenizer_config.json strings ("<bos>"/"<eos>"/"<pad>").
    const auto tok_path = fs::path(input_path) / "tokenizer.json";
    if (!fs::exists(tok_path))
        return arrow::Status::Invalid("tokenizer.json not found in ",
                                      input_path);
    // Gemma-4 is raw-text BPE (tokenizer.json vocab/merges verbatim,
    // U+2581 space normalization, byte fallback), written as
    // tokenizer_kind 11.
    TokenizerSpecialPolicy tok_policy;
    tok_policy.pretokenizer = 9;
    ARROW_RETURN_NOT_OK(integrity::PrepareTokenizerBeforeWrite(
        input_path, pinned_dir,
        integrity::TokenizerSpecialIds{.bos_required = true,
                                       .eos_required = true}, tok_policy));

    fs::create_directories(pinned_dir);
    const auto logestix_dir = fs::path(output_root);

    std::vector<TensorRecord> global_raw;
    std::vector<lsxcommon::DenseNvfp4Record> global_nvfp4;
    absl::btree_map<int, std::vector<TensorRecord>> raw_by_layer;
    int64_t total_pinned = 0;
    // The shard the layer currently being staged was read from: `flush_layer`
    // drops ITS cached pages, and the flush happens before the loop reaches the
    // next shard. Empty until the first tensor sets it.
    std::string source_shard_in_flight;

    // Bytes currently staged, measured by walking the groups rather than by
    // hand-maintained deltas: a missed `-=` would report a peak that never came
    // down, and the number is the whole point of the exercise.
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
    auto staged_now = [&]() {
        int64_t b = staged_size(global_raw) + staged_size_nvfp4(global_nvfp4);
        for (const auto &kv : raw_by_layer) b += staged_size(kv.second);
        return b;
    };
    auto note_peak = [&]() {
        const int64_t b = staged_now();
        if (b > peak_staged) peak_staged = b;
    };

    // Writes and releases one layer's records. The draining batch appends each
    // record into the column it reserved once and hands the record's bytes back,
    // so the column is not built beside a second copy of itself.
    auto flush_layer = [&](int layer) -> arrow::Status {
        auto it = raw_by_layer.find(layer);
        if (it == raw_by_layer.end() || it->second.empty())
            return arrow::Status::OK();
        auto batch = PinnedSchema::MakeBatchDraining(&it->second);
        if (!batch.ok()) return batch.status();
        // Drop the SOURCE shard's cached pages at the layer boundary. Reading
        // 15.99 GB of safetensors through std::ifstream fills the page cache with
        // bytes that have already been consumed, and on this board that cache is
        // the same physical memory the quantiser's cudaMalloc has to come out of.
        // Once per layer (42 times) is the balance: often enough to bound the
        // cache, rare enough that the re-reads it causes stay trivial.
        if (int8_weights && !source_shard_in_flight.empty())
            ReleaseFilePages(fs::path(input_path) / source_shard_in_flight);
        ARROW_RETURN_NOT_OK(WriteRecordBatchToFile(
            *batch, pinned_dir / absl::StrCat("layer_", layer, ".arrow")));
        raw_by_layer.erase(it);
        ++layers_flushed;
        return arrow::Status::OK();
    };

    auto flush_globals = [&]() -> arrow::Status {
        if (global_raw.empty()) return arrow::Status::OK();
        auto batch = PinnedSchema::MakeBatchDraining(&global_raw);
        if (!batch.ok()) return batch.status();
        ARROW_RETURN_NOT_OK(
            WriteRecordBatchToFile(*batch, pinned_dir / "global.arrow"));
        global_raw.clear();
        global_raw.shrink_to_fit();
        return arrow::Status::OK();
    };

    // A group is complete when every tensor the pre-pass counted for it has been
    // processed. This family has no fused pairs, so there is no "parked waiting
    // for a partner" condition.
    auto maybe_flush = [&](int layer) -> arrow::Status {
        if (layer < 0)
            return seen_global == expected_global ? flush_globals()
                                                  : arrow::Status::OK();
        const auto it = expected_per_layer.find(layer);
        if (it == expected_per_layer.end()) return arrow::Status::OK();
        if (seen_per_layer[layer] < it->second) return arrow::Status::OK();
        return flush_layer(layer);
    };

    for (auto &shard : model.shards)
        for (auto &t : shard.tensors) {
            // Topology-aware: dead K/V weights of a KV-shared layer are never
            // read, quantized or stored (the loader refuses to see them).
            auto p = classify_gemma_dense_tensor_for(t.name, top);
            if (p.kind == TensorKind::Unknown || p.kind == TensorKind::Visual ||
                p.kind == TensorKind::SharedKvBallast)
                continue;

            // Reading is DEFERRED: the int8 branches stream their tensor block by
            // block and never materialise it, so an eager read here would undo
            // the streaming (and is exactly the 5.25 GiB copy that made this
            // conversion non-deterministic). Everything else reads as it always
            // did, through the same helper, at the same point.
            source_shard_in_flight = fs::path(shard.filename).string();

            TensorRecord r;
            r.name = t.name;
            r.dtype = t.dtype;
            r.shape = t.shape;
            auto ensure_raw = [&]() {
                if (!r.data.empty()) return true;
                r.data = ReadTensorData(input_path, shard, t);
                return !r.data.empty();
            };

            // Every processed tensor belongs to the globals or to exactly one
            // layer, so counting HERE (outside the branches) is what makes the
            // flush below order-independent.
            if (p.layer < 0) ++seen_global;
            else ++seen_per_layer[p.layer];

            // Tied embed/lm_head table + the PLE packed table + any global
            // (layer < 0) projection: NVFP4 in global_nvfp4.arrow (6-column
            // DenseNvfp4Schema, the repo's shared layout).
            //
            // The PLE table is a SECOND embedding, kept as its own record: the
            // tied-head kernel reads the `embed_tokens` record by name, and a
            // tree that merged the two would make it read 10752-wide rows out
            // of a 2560-wide table.
            const bool global_nvfp4_plane =
                p.kind == TensorKind::Embed || p.kind == TensorKind::PleEmbed ||
                (gemma_dense_tensor_is_nvfp4(p.kind) && p.layer < 0);
            if (global_nvfp4_plane && int8_weights) {
                // Both gather tables and the PLE context projection are int8,
                // for the same reason the projections are: on GA10x W8A16 is
                // the densest encoding that exists. The tied head is the widest
                // GEMV of every step and the PLE table is the largest tensor of
                // the checkpoint, so leaving either in BF16 costs resident read
                // volume (head) or does not fit at all (PLE: 10.33 GiB of a
                // 10.55 GiB pool).
                if (!append_int8_records(t.name, shard, t, global_raw))
                    return arrow::Status::IOError(
                        "int8 quantisation failed for ", t.name);
                total_pinned += 2;
                // Nothing to clear: this branch streamed the tensor and never
                // held its bytes. The comment that used to sit here described
                // the 5.25 GiB transient this path no longer creates.
                continue;
            }
            if (global_nvfp4_plane) {
                if (!ensure_raw())
                    return arrow::Status::IOError("failed to read tensor data: ",
                                                  t.name);
                lsxcommon::DenseNvfp4Record rec;
                rec.name = t.name;
                rec.shape = t.shape;
                rec.dtype = t.dtype;
                if (!gpu::quantize_tensor_gpu(
                        r.data.data(), static_cast<int64_t>(r.data.size()) / 2,
                        "BF16", nullptr, r.shape, {}, rec.packed, rec.scales,
                        rec.global_scale))
                    return arrow::Status::IOError(
                        "GPU NVFP4 quantization failed for ", t.name);
                // NO residual plane on the tied table. Measured 2026-11-28:
                // +0.6 GiB and a byte-identical FSI 2/3, so it was reverted.
                // The projections' planes are what clears this family's gate.
                global_nvfp4.push_back(std::move(rec));
                ++total_pinned;
                continue;
            }

            if (gemma_dense_tensor_is_nvfp4(p.kind) && int8_weights) {
                if (!append_int8_records(t.name, shard, t,
                                         raw_by_layer[p.layer]))
                    return arrow::Status::IOError(
                        "int8 quantisation failed for ", t.name);
                total_pinned += 2;   // the codes and their row scale are one plane
                continue;
            }

            if (gemma_dense_tensor_is_nvfp4(p.kind)) {
                if (!ensure_raw())
                    return arrow::Status::IOError("failed to read tensor data: ",
                                                  t.name);
                std::vector<uint8_t> packed, scales;
                float gs = 1.0f;
                if (!gpu::quantize_tensor_gpu(
                        r.data.data(), static_cast<int64_t>(r.data.size()) / 2,
                        "BF16", nullptr, r.shape, {}, packed, scales, gs))
                    return arrow::Status::IOError(
                        "GPU NVFP4 quantization failed for ", t.name);
                append_nvfp4_records(t.name, packed, scales, gs, r.shape,
                                     raw_by_layer[p.layer]);
                total_pinned += 3;  // packed + scales + global_scale records

                // Second NVFP4 plane: the residual `w - dequant(base)`, decoded
                // as one more GEMV with acc=true. A single 4-bit plane carries
                // ~0.09 relative L2 error over the whole body, and this family's
                // FSI gate is a near-tie decision that the accumulated error
                // moves. Two planes give ~8 effective bits for 2x the projection
                // bytes.
                //
                // PER MODEL, not unconditional: the cost is roughly the size of
                // the projection set, so it is +5.7 GB at 12B (fits a 32 GB
                // card) and ~+17 GB at 31B (33.7 GiB total, which does NOT fit).
                // The caller passes the manifest row's declaration; see
                // GemmaDenseConvertOptions.
                if (opts.residual_plane && p.kind != TensorKind::Embed) {
                    std::vector<uint8_t> rpk, rsc;
                    float rgs = 1.0f;
                    if (!gpu::quantize_residual_tensor_gpu(
                            r.data.data(),
                            static_cast<int64_t>(r.data.size()) / 2, "BF16",
                            r.shape, packed, scales, gs, rpk, rsc, rgs))
                        return arrow::Status::IOError(
                            "GPU NVFP4 residual quantization failed for ",
                            t.name);
                    append_nvfp4_records(t.name + ".res", rpk, rsc, rgs,
                                         r.shape, raw_by_layer[p.layer]);
                    total_pinned += 3;
                }
                continue;
            }

            // Everything that reaches here is stored as-is (norms, layer
            // scalars, the PLE norms): it needs its bytes.
            if (!ensure_raw())
                return arrow::Status::IOError("failed to read tensor data: ",
                                              t.name);
            if (p.layer < 0) {
                global_raw.push_back(std::move(r));
            } else {
                raw_by_layer[p.layer].push_back(std::move(r));
            }
            ++total_pinned;

            // Peak BEFORE the flush: the number that matters is what the
            // converter actually had to hold, which includes the moment a group
            // became complete. Measuring after would report zero for the globals
            // and make the counter meaningless.
            note_peak();
            ARROW_RETURN_NOT_OK(maybe_flush(p.layer));
        }

    // Everything should already be on disk: `maybe_flush` released each group as
    // it completed. This block is the safety net for a group the pre-pass did not
    // anticipate, and it writes through the SAME draining path so a fallback
    // never reintroduces the whole-model peak it exists to avoid.
    ARROW_RETURN_NOT_OK(flush_globals());
    if (!global_nvfp4.empty()) {
        auto batch = lsxcommon::DenseNvfp4Schema::MakeBatch(global_nvfp4);
        if (!batch.ok()) return batch.status();
        ARROW_RETURN_NOT_OK(
            WriteRecordBatchToFile(*batch, pinned_dir / "global_nvfp4.arrow"));
        global_nvfp4.clear();
        global_nvfp4.shrink_to_fit();
    }
    while (!raw_by_layer.empty())
        ARROW_RETURN_NOT_OK(flush_layer(raw_by_layer.begin()->first));

    if (stats != nullptr) {
        stats->peak_staged_host_bytes = peak_staged;
        stats->layers_flushed = layers_flushed;
    }
    spdlog::info("gemma-4 dense: {} layers converted, {} vision tensors and {} "
                 "dead KV-shared weights stored and counted, {} pinned records, "
                 "profile: {}, residual plane: {}",
                 top.num_layers, skipped_visual, skipped_shared_kv, total_pinned,
                 lsxcommon::CodecProfileName(profile),
                 opts.residual_plane && !int8_weights
                     ? "attn+mlp"
                     : (int8_weights ? "n/a (int8 tree)"
                                     : "none (4-bit only)"));

    top.total_pinned_tensors = static_cast<int>(total_pinned);
    top.skipped_visual_tensors = static_cast<int>(skipped_visual);
    top.skipped_shared_kv_tensors = static_cast<int>(skipped_shared_kv);

    // Conversion-time VRAM profile. Everything this family stores is resident
    // (there are no routed experts); the vision ballast is NOT uploaded, so it
    // is excluded from the resident inventory.
    {
        VramGeometry vg;
        vg.hidden_dim = top.hidden_size;
        vg.kv_dim = top.head_dim * top.num_key_value_heads;
        vg.num_attn_layers = top.num_layers;
        vg.num_moe_layers = 0;
        vg.experts_per_layer = 0;
        vg.context_length = ReadContextLength(cfg_path.string());

        std::vector<VramTensorInfo> vram_inventory;
        for (const auto &shard : model.shards)
            for (const auto &t : shard.tensors) {
                // Ballast is never uploaded, so it must not enter the resident
                // inventory: the vision/audio towers AND the dead K/V weights
                // of the KV-shared layers.
                const auto k =
                    classify_gemma_dense_tensor_for(t.name, top).kind;
                if (k == TensorKind::Visual ||
                    k == TensorKind::SharedKvBallast)
                    continue;
                // `rows` is the OUTPUT-channel count, and an int8 plane bills
                // one F32 scale per output row on top of its codes. Leaving it 0
                // makes the estimate under-bill by rows*4 bytes — measured
                // 2026-12-08: 1,879,040 rows = 7.2 MiB on this checkpoint,
                // small against 7.0 GiB but exactly the kind of "the artifact
                // never had that number" the policy comment warns about, and
                // free to get right (shape[0] is right here).
                const int64_t vram_rows =
                    t.shape.size() == 2 ? t.shape[0] : 0;
                vram_inventory.push_back(
                    {t.name, t.numel(), t.byte_size(), vram_rows});
            }

        // The policy is consulted only for tensors still IN the inventory, so
        // the name-only classifier is exact here: the ballast (including the
        // dead KV-shared K/V) was filtered out above.
        //
        // The estimate follows the tree's OWN encoding: int8 codes cost
        // numel + 4 bytes per output row, NVFP4 nibbles numel/2 + numel/16. A
        // policy that always said nvfp4 would advertise 7.0 GiB for a tree that
        // is 3.5 GiB of planes, and the governor would size the KV cache and
        // slots against a number the artifact never had.
        VramTensorPolicy vram_policy;
        vram_policy.is_nvfp4 = +[](const std::string &n) {
            return gemma_dense_tensor_is_nvfp4(
                classify_gemma_dense_tensor(n).kind);
        };
        vram_policy.mem_class = +[](const std::string &) {
            return VramTensorClass::Resident;
        };
        if (int8_weights) {
            // Same set of tensors: the predicate answers "is this a quantized
            // linear/table", and this tree encodes that set as int8.
            vram_policy.is_int8 = vram_policy.is_nvfp4;
            vram_policy.is_nvfp4 = nullptr;
        }
        top.vram = EstimateVram(vram_inventory, vram_policy, vg);
        spdlog::info("VRAM profile: min={} optimal={} max={} (ctx={})",
                     FormatBytesHuman(top.vram.min_bytes),
                     FormatBytesHuman(top.vram.optimal_bytes),
                     FormatBytesHuman(top.vram.max_bytes),
                     top.vram.context_tokens);
    }

    ARROW_RETURN_NOT_OK(
        WriteGemmaDenseModelIndex(output_root, top,
                                  opts.residual_plane && !int8_weights));


    return arrow::Status::OK();
}

} // namespace gemma_dense
} // namespace lsxcommon

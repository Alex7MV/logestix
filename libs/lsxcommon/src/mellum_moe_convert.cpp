#include "lsxcommon/mellum_moe_convert.h"

#include "lsxcommon/mellum_moe_constants.h"

#include "lsxcommon/converter.h"
#include "lsxcommon/log.h"
#include "lsxcommon/synthetic_geometry.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>
#include <simdjson.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string_view>

namespace lsxcommon::mellum {
namespace {

using frozen::kType;

} // namespace

// ── Classifier ──────────────────────────────────────────────────────────────

namespace {

struct SuffixKind {
    const char *suffix;
    MellumTensorKind kind;
};

// Order matters only for readability: no suffix is a prefix of another.
constexpr SuffixKind kLayerSuffixes[] = {
    {"input_layernorm.weight", MellumTensorKind::InputNorm},
    {"post_attention_layernorm.weight", MellumTensorKind::PostNorm},
    {"self_attn.q_proj.weight", MellumTensorKind::AttnQ},
    {"self_attn.k_proj.weight", MellumTensorKind::AttnK},
    {"self_attn.v_proj.weight", MellumTensorKind::AttnV},
    {"self_attn.o_proj.weight", MellumTensorKind::AttnO},
    {"self_attn.q_norm.weight", MellumTensorKind::AttnQNorm},
    {"self_attn.k_norm.weight", MellumTensorKind::AttnKNorm},
    {"mlp.gate.weight", MellumTensorKind::RouterGate},
};

bool ParseInt(const std::string &s, size_t begin, size_t end, int &out)
{
    if (begin >= end || end > s.size()) return false;
    int v = 0;
    for (size_t i = begin; i < end; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        if (v > 1000000) return false;   // absurd index, not a tensor we know
        v = v * 10 + (s[i] - '0');
    }
    out = v;
    return true;
}

} // namespace

ParsedMellumTensor classify_mellum_tensor(const std::string &name)
{
    ParsedMellumTensor p;
    // Globals first (no layer index).
    if (name == "model.embed_tokens.weight") {
        p.kind = MellumTensorKind::Embed;
        return p;
    }
    if (name == "lm_head.weight") {
        p.kind = MellumTensorKind::LmHead;
        return p;
    }
    if (name == "model.norm.weight") {
        p.kind = MellumTensorKind::FinalNorm;
        return p;
    }

    constexpr std::string_view kLayerPrefix = "model.layers.";
    if (name.compare(0, kLayerPrefix.size(), kLayerPrefix) != 0) return p;

    // model.layers.<N>.<rest>
    const size_t num_begin = kLayerPrefix.size();
    size_t dot = name.find('.', num_begin);
    if (dot == std::string::npos) return p;
    int layer = -1;
    if (!ParseInt(name, num_begin, dot, layer)) return p;
    // Frozen range: a 29th layer means this is a different checkpoint.
    if (layer < 0 || layer >= frozen::kLayers) return p;
    p.layer = layer;

    const std::string rest = name.substr(dot + 1);

    // Routed expert: mlp.experts.<E>.<proj>.weight
    constexpr std::string_view kExperts = "mlp.experts.";
    if (rest.compare(0, kExperts.size(), kExperts) == 0) {
        const size_t exp_begin = kExperts.size();
        const size_t exp_dot = rest.find('.', exp_begin);
        if (exp_dot == std::string::npos) return p;
        int expert = -1;
        if (!ParseInt(rest, exp_begin, exp_dot, expert)) return p;
        if (expert < 0 || expert >= frozen::kNumExperts) return p;
        const std::string proj = rest.substr(exp_dot + 1);
        if (proj == "gate_proj.weight") p.kind = MellumTensorKind::ExpertGate;
        else if (proj == "down_proj.weight") p.kind = MellumTensorKind::ExpertDown;
        else if (proj == "up_proj.weight") p.kind = MellumTensorKind::ExpertUp;
        else return p;
        p.expert = expert;
        return p;
    }

    for (const auto &s : kLayerSuffixes)
        if (rest == s.suffix) {
            p.kind = s.kind;
            return p;
        }
    // Anything else (a shared expert, a dense MLP, a bias, an MTP head) is not
    // part of this checkpoint.
    return p;
}

bool mellum_tensor_is_nvfp4(MellumTensorKind kind)
{
    switch (kind) {
    case MellumTensorKind::AttnQ:
    case MellumTensorKind::AttnK:
    case MellumTensorKind::AttnV:
    case MellumTensorKind::AttnO:
    case MellumTensorKind::ExpertGate:
    case MellumTensorKind::ExpertDown:
    case MellumTensorKind::ExpertUp:
        return true;
    default:
        return false;
    }
}

bool mellum_tensor_is_routed_expert(MellumTensorKind kind)
{
    return kind == MellumTensorKind::ExpertGate ||
           kind == MellumTensorKind::ExpertDown ||
           kind == MellumTensorKind::ExpertUp;
}

bool mellum_tensor_has_shared_expert() { return false; }

// ── config.json ─────────────────────────────────────────────────────────────

MellumTopology ParseMellumConfig(const std::string &input_dir)
{
    MellumTopology top;
    const std::filesystem::path path =
        std::filesystem::path(input_dir) / "config.json";
    std::ifstream f(path);
    if (!f.good()) {
        top.error_msg = absl::StrCat("config.json not readable: ", path.string());
        return top;
    }
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(simdjson::padded_string(json)).get(doc) !=
        simdjson::SUCCESS) {
        top.error_msg = "config.json is not valid JSON";
        return top;
    }
    simdjson::dom::object obj;
    if (doc.get_object().get(obj) != simdjson::SUCCESS) {
        top.error_msg = "config.json is not a JSON object";
        return top;
    }

    // simdjson's DOM object supports the same key() API as ondemand for the
    // scalar readers above, so re-wrap it.
    auto key_i = [&obj](const char *k, int dflt) {
        simdjson::dom::element v;
        if (obj[k].get(v) != simdjson::SUCCESS) return dflt;
        int64_t i = 0;
        if (v.get_int64().get(i) == simdjson::SUCCESS)
            return static_cast<int>(i);
        return dflt;
    };
    auto key_d = [&obj](const char *k, double dflt) {
        simdjson::dom::element v;
        if (obj[k].get(v) != simdjson::SUCCESS) return dflt;
        double d = 0.0;
        if (v.get_double().get(d) == simdjson::SUCCESS) return d;
        int64_t i = 0;
        if (v.get_int64().get(i) == simdjson::SUCCESS)
            return static_cast<double>(i);
        return dflt;
    };
    auto key_s = [&obj](const char *k, std::string dflt) {
        simdjson::dom::element v;
        if (obj[k].get(v) != simdjson::SUCCESS) return dflt;
        std::string_view s;
        if (v.get_string().get(s) == simdjson::SUCCESS) return std::string(s);
        return dflt;
    };

    const std::string model_type = key_s("model_type", "");
    if (model_type != "mellum") {
        top.error_msg = absl::StrFormat(
            "model_type is %s, expected mellum", model_type);
        return top;
    }

    top.hidden_size = key_i("hidden_size", 0);
    top.num_layers = key_i("num_hidden_layers", 0);
    top.num_attention_heads = key_i("num_attention_heads", 0);
    top.num_key_value_heads = key_i("num_key_value_heads", 0);
    top.head_dim = key_i("head_dim", 0);
    top.vocab_size = key_i("vocab_size", 0);
    top.moe_intermediate_size = key_i("moe_intermediate_size", 0);
    top.dense_intermediate_size = key_i("intermediate_size", 0);
    top.num_experts = key_i("num_experts", 0);
    top.num_experts_per_tok = key_i("num_experts_per_tok", 0);
    top.sliding_window = key_i("sliding_window", 0);
    top.rms_norm_eps = key_d("rms_norm_eps", 0.0);
    top.eos_token_id = key_i("eos_token_id", -1);
    top.bos_token_id = key_i("bos_token_id", -1);
    top.pad_token_id = key_i("pad_token_id", -1);

    const std::string act = key_s("hidden_act", "");
    if (act != "silu") {
        top.error_msg = absl::StrFormat(
            "hidden_act is %s, the SwiGLU kernel implements silu", act);
        return top;
    }
    if (key_i("tie_word_embeddings", 0) != 0) {
        top.error_msg =
            "tie_word_embeddings is true; this checkpoint ships an untied "
            "lm_head and the converter assumes it";
        return top;
    }
    if (key_i("attention_bias", 0) != 0) {
        top.error_msg =
            "attention_bias is true; the kernels have no bias path";
        return top;
    }

    // layer_types: the hybrid pattern, the most-missed item in stage 0.
    simdjson::dom::array layer_types;
    if (obj["layer_types"].get_array().get(layer_types) != simdjson::SUCCESS) {
        top.error_msg = "config.json carries no layer_types array";
        return top;
    }
    for (auto e : layer_types) {
        std::string_view s;
        if (e.get_string().get(s) != simdjson::SUCCESS) {
            top.error_msg = "layer_types holds a non-string entry";
            return top;
        }
        top.layer_types.emplace_back(s);
    }
    if (static_cast<int>(top.layer_types.size()) != top.num_layers) {
        top.error_msg = absl::StrFormat(
            "layer_types has %zu entries, num_hidden_layers is %d",
            top.layer_types.size(), top.num_layers);
        return top;
    }
    for (int l = 0; l < top.num_layers; ++l) {
        const std::string &t = top.layer_types[static_cast<size_t>(l)];
        const bool full = t == "full_attention";
        if (!full && t != "sliding_attention") {
            top.error_msg = absl::StrFormat(
                "layer_types[%d] is %s: only sliding_attention and "
                "full_attention exist in this checkpoint",
                l, t);
            return top;
        }
        // The frozen pattern (l % 4 == 3) is what the kernels dispatch on. A
        // tree whose pattern differs is a different model; refuse it here so it
        // cannot decode with the wrong rope table.
        if (!SyntheticGeometryAllowed() &&
            full != frozen::IsFullAttn(l)) {
            top.error_msg = absl::StrFormat(
                "layer_types[%d] is %s, the frozen pattern says %s "
                "(sliding x3 + full x1)",
                l, t, frozen::IsFullAttn(l) ? "full_attention"
                                            : "sliding_attention");
            return top;
        }
        if (full) ++top.num_full_attn_layers;
    }

    // mlp_layer_types: all sparse. A dense layer would need an MLP this family
    // does not carry.
    simdjson::dom::array mlp_types;
    if (obj["mlp_layer_types"].get_array().get(mlp_types) == simdjson::SUCCESS) {
        int idx = 0;
        for (auto e : mlp_types) {
            std::string_view s;
            if (e.get_string().get(s) != simdjson::SUCCESS) {
                top.error_msg = "mlp_layer_types holds a non-string entry";
                return top;
            }
            if (s != "sparse") {
                top.error_msg = absl::StrFormat(
                    "mlp_layer_types[%d] is %s; this checkpoint is sparse on "
                    "every layer and the family has no dense MLP",
                    idx, s);
                return top;
            }
            ++idx;
        }
        if (idx != top.num_layers) {
            top.error_msg = absl::StrFormat(
                "mlp_layer_types has %d entries, num_hidden_layers is %d", idx,
                top.num_layers);
            return top;
        }
    }

    // rope_parameters: a MAP keyed by layer type.
    simdjson::dom::object rope;
    if (obj["rope_parameters"].get_object().get(rope) != simdjson::SUCCESS) {
        top.error_msg = "config.json carries no rope_parameters object";
        return top;
    }
    auto read_block = [&rope](const char *key, MellumRopeParams &out,
                              std::string &why) {
        simdjson::dom::element v;
        if (rope[key].get(v) != simdjson::SUCCESS) {
            why = absl::StrFormat("rope_parameters.%s is missing", key);
            return false;
        }
        simdjson::dom::object b;
        if (v.get_object().get(b) != simdjson::SUCCESS) {
            why = absl::StrFormat("rope_parameters.%s is not an object", key);
            return false;
        }
        auto bs = [&b](const char *k, std::string dflt) {
            simdjson::dom::element x;
            if (b[k].get(x) != simdjson::SUCCESS) return dflt;
            std::string_view s;
            if (x.get_string().get(s) == simdjson::SUCCESS) return std::string(s);
            return dflt;
        };
        auto bd = [&b](const char *k, double dflt) {
            simdjson::dom::element x;
            if (b[k].get(x) != simdjson::SUCCESS) return dflt;
            double d = 0.0;
            if (x.get_double().get(d) == simdjson::SUCCESS) return d;
            int64_t i = 0;
            if (x.get_int64().get(i) == simdjson::SUCCESS)
                return static_cast<double>(i);
            return dflt;
        };
        auto bi = [&bd](const char *k, int dflt) {
            return static_cast<int>(bd(k, static_cast<double>(dflt)));
        };
        const std::string type = bs("rope_type", "default");
        out.theta = static_cast<float>(bd("rope_theta", 0.0));
        if (out.theta <= 0.0f) {
            why = absl::StrFormat("rope_parameters.%s.rope_theta is missing",
                                  key);
            return false;
        }
        out.rotary_dim = frozen::kHeadDim;
        if (type == "default") {
            out.yarn = false;
            out.factor = 1.0f;
            out.attention_factor = 1.0f;
            return true;
        }
        if (type != "yarn") {
            why = absl::StrFormat(
                "rope_parameters.%s.rope_type=%s is not implemented (default "
                "and yarn only)",
                key, type);
            return false;
        }
        out.yarn = true;
        out.factor = static_cast<float>(bd("factor", 0.0));
        out.original_max_position_embeddings =
            bi("original_max_position_embeddings", 0);
        out.beta_fast = static_cast<float>(bd("beta_fast", 32.0));
        out.beta_slow = static_cast<float>(bd("beta_slow", 1.0));
        out.attention_factor = static_cast<float>(bd("attention_factor", 1.0));
        if (out.factor <= 0.0f || out.original_max_position_embeddings <= 0) {
            why = absl::StrFormat(
                "rope_parameters.%s: yarn needs factor and "
                "original_max_position_embeddings",
                key);
            return false;
        }
        if (bd("partial_rotary_factor", 1.0) != 1.0) {
            why = absl::StrFormat(
                "rope_parameters.%s.partial_rotary_factor is not 1.0; this "
                "passport rotates all %d dims",
                key, frozen::kHeadDim);
            return false;
        }
        return true;
    };
    std::string why;
    if (!read_block("sliding_attention", top.sliding_rope, why) ||
        !read_block("full_attention", top.full_rope, why)) {
        top.error_msg = why;
        return top;
    }
    top.rope_theta_sliding = top.sliding_rope.theta;
    top.rope_theta_full = top.full_rope.theta;

    if (top.num_layers <= 0 || top.hidden_size <= 0 || top.vocab_size <= 0) {
        top.error_msg = "config.json is missing core geometry";
        return top;
    }
    // A checkpoint whose canonical YaRN block disagrees with the frozen
    // attention factor would rotate every full layer differently from the
    // reference; say so instead of silently using the config.
    if (!SyntheticGeometryAllowed() &&
        std::abs(top.full_rope.attention_factor -
                 frozen::kYarnAttentionFactor) > 1e-6f) {
        top.error_msg = absl::StrFormat(
            "full_attention attention_factor is %.10g, the passport pins %.10g",
            top.full_rope.attention_factor, frozen::kYarnAttentionFactor);
        return top;
    }
    return top;
}

} // namespace lsxcommon::mellum

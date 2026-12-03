#include "lsxcommon/mellum_moe_convert.h"

#include "lsxcommon/mellum_moe_constants.h"

#include "lsxcommon/converter.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"
#include "lsxcommon/vram_estimate.h"

#include <absl/container/btree_map.h>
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

bool mellum_tensor_has_residual(MellumTensorKind kind)
{
    return kind == MellumTensorKind::AttnQ || kind == MellumTensorKind::AttnK ||
           kind == MellumTensorKind::AttnV || kind == MellumTensorKind::AttnO;
}

bool mellum_experts_have_residual() { return true; }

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

// ── Conversion ──────────────────────────────────────────────────────────────

namespace {

// Cross-checks the parsed config against the frozen passport. Every branch is a
// silently-wrong-token risk: a wrong layer table rotates the wrong rope table, a
// wrong window changes what a sliding layer can see, a wrong expert count moves
// the router shape.
bool CheckFrozenGeometry(const MellumTopology &top, std::string &why)
{
    using namespace frozen;
    auto bad = [&why](const char *field, int got, int want) {
        why = absl::StrFormat("%s: got %d, want %d", field, got, want);
        return false;
    };
    if (top.hidden_size != kHidden) return bad("hidden_size", top.hidden_size, kHidden);
    if (top.num_layers != kLayers) return bad("num_hidden_layers", top.num_layers, kLayers);
    if (top.num_attention_heads != kHeads)
        return bad("num_attention_heads", top.num_attention_heads, kHeads);
    if (top.num_key_value_heads != kKvHeads)
        return bad("num_key_value_heads", top.num_key_value_heads, kKvHeads);
    if (top.head_dim != kHeadDim) return bad("head_dim", top.head_dim, kHeadDim);
    if (top.vocab_size != kVocab) return bad("vocab_size", top.vocab_size, kVocab);
    if (top.num_experts != kNumExperts)
        return bad("num_experts", top.num_experts, kNumExperts);
    if (top.num_experts_per_tok != kTopK)
        return bad("num_experts_per_tok", top.num_experts_per_tok, kTopK);
    if (top.moe_intermediate_size != kMoeIntermediate)
        return bad("moe_intermediate_size", top.moe_intermediate_size,
                   kMoeIntermediate);
    if (top.sliding_window != kWindow)
        return bad("sliding_window", top.sliding_window, kWindow);
    if (top.num_full_attn_layers != kNumFullAttnLayers)
        return bad("full_attention layers", top.num_full_attn_layers,
                   kNumFullAttnLayers);
    return true;
}

} // namespace

arrow::Status ConvertMellumModel(const std::string &input_dir,
                                 const std::string &output_root)
{
    namespace fs = std::filesystem;

    // (1) Topology: config.json is mandatory and authoritative.
    MellumTopology top = ParseMellumConfig(input_dir);
    if (!top.error_msg.empty())
        return arrow::Status::Invalid("mellum config error: ", top.error_msg);
    if (!SyntheticGeometryAllowed()) {
        std::string why;
        if (!CheckFrozenGeometry(top, why))
            return arrow::Status::Invalid("mellum frozen geometry mismatch: ",
                                          why);
    }

    auto model = lsxcommon::scan_directory(input_dir);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards found in ",
                                      input_dir);

    // Classify the inventory up front: an unknown name is a hard error (this
    // checkpoint has no ballast at all), and routed experts are indexed for the
    // expert-major second pass.
    struct ExpertLoc {
        const SafetensorsModel::Shard *shard = nullptr;
        const TensorInfo *info = nullptr;
    };
    absl::btree_map<std::string, ExpertLoc> expert_index;
    absl::btree_map<int, int> layer_kind_count;
    for (const auto &shard : model.shards) {
        for (const auto &t : shard.tensors) {
            auto p = classify_mellum_tensor(t.name);
            if (p.kind == MellumTensorKind::Unknown)
                return arrow::Status::Invalid(
                    "unrecognized tensor in mellum checkpoint: ", t.name);
            if (mellum_tensor_is_routed_expert(p.kind)) {
                if (p.layer < 0 || p.expert < 0)
                    return arrow::Status::Invalid(
                        "expert tensor without index: ", t.name);
                expert_index.emplace(t.name, ExpertLoc{&shard, &t});
            }
            if (p.layer >= 0) ++layer_kind_count[p.layer];
        }
    }
    for (int l = 0; l < top.num_layers; ++l)
        if (!layer_kind_count.contains(l))
            return arrow::Status::Invalid("layer ", l, " has no tensors");
    const int experts_total = top.num_layers * top.num_experts;
    if (static_cast<int>(expert_index.size()) !=
        top.num_layers * top.num_experts * 3)
        return arrow::Status::Invalid("routed-expert inventory size ",
                                      expert_index.size(),
                                      " != layers * experts * 3");

    // (2) Every source descriptor must be coherent before any output is
    // written. The routed payloads are skipped from this pass and read once by
    // the expert pass below, and nothing here reads a payload at all.
    {
        SafetensorsModel resident_only;
        for (const auto &shard : model.shards) {
            SafetensorsModel::Shard s;
            s.filename = shard.filename;
            s.file_size = shard.file_size;
            for (const auto &t : shard.tensors) {
                auto p = classify_mellum_tensor(t.name);
                if (!mellum_tensor_is_routed_expert(p.kind))
                    s.tensors.push_back(t);
            }
            if (!s.tensors.empty()) resident_only.shards.push_back(std::move(s));
        }
        ARROW_RETURN_NOT_OK(
            integrity::VerifyTensorDescriptors(input_dir, resident_only));
    }

    const fs::path base = fs::path(output_root);
    const fs::path pinned_dir = base / "pinned";
    // ── Tokenizer, BEFORE the first write (design §6.2.2) ────────────────
    // This ran after the last write until 2026-12-03, so a missing or
    // malformed tokenizer left a complete weight tree on disk that nothing
    // could load. The helper creates the pinned dir, builds into it, and
    // removes it again on failure, so a refusal here costs nothing.
    // Tokenizer: tokenizer_kind 14 (Digits + ByteLevel composite), and the
    // reference tokenizer prepends NO bos — the chat template spells
    // <|im_start|> itself, so an auto-BOS would duplicate the frame.
    const fs::path tok_path = fs::path(input_dir) / "tokenizer.json";
    bool tokenizer_ok = false;
    if (fs::exists(tok_path)) {
        TokenizerSpecialPolicy tok_policy;
        tok_policy.bos_id = -1;
        tok_policy.pretokenizer = 12;
        if (top.eos_token_id >= 0) tok_policy.eos_id = top.eos_token_id;
        if (top.pad_token_id >= 0) tok_policy.pad_id = top.pad_token_id;
        ARROW_RETURN_NOT_OK(integrity::PrepareTokenizerBeforeWrite(
            input_dir, pinned_dir,
            integrity::TokenizerSpecialIds{.bos_required = false,
                                           .eos_required = true,
                                           .pad_required = true},
            tok_policy));
        tokenizer_ok = true;
    } else if (!SyntheticGeometryAllowed()) {
        return arrow::Status::Invalid("tokenizer.json not found in ", input_dir);
    }

    {
        std::error_code ec;
        fs::create_directories(pinned_dir, ec);
    }

    absl::btree_map<int, std::vector<DenseNvfp4Record>> nvfp4_by_layer;
    absl::btree_map<int, std::vector<TensorRecord>> raw_by_layer;
    std::vector<TensorRecord> global_raw;
    int64_t total_pinned = 0;

    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            auto p = classify_mellum_tensor(t.name);
            if (mellum_tensor_is_routed_expert(p.kind)) continue;

            auto data = ReadTensorData(input_dir, shard, t);
            if (data.empty() ||
                static_cast<int64_t>(data.size()) != t.byte_size())
                return arrow::Status::IOError("failed to read tensor data: ",
                                              t.name);

            switch (p.kind) {
            case MellumTensorKind::Embed:
            case MellumTensorKind::LmHead:
            case MellumTensorKind::FinalNorm: {
                // FP16 on the device: the head's per-row error multiplies every
                // logit, so it stays out of the 4-bit body.
                TensorRecord r;
                r.name = t.name;
                r.dtype = t.dtype;
                r.shape = t.shape;
                r.data = std::move(data);
                global_raw.push_back(std::move(r));
                ++total_pinned;
                break;
            }
            case MellumTensorKind::InputNorm:
            case MellumTensorKind::PostNorm:
            case MellumTensorKind::AttnQNorm:
            case MellumTensorKind::AttnKNorm:
            case MellumTensorKind::RouterGate: {
                // Norms and the router stay high precision: the router moves the
                // top-k SELECTION, and the per-head norms scale q/k before the
                // rotary.
                TensorRecord r;
                r.name = t.name;
                r.dtype = t.dtype;
                r.shape = t.shape;
                r.data = std::move(data);
                raw_by_layer[p.layer].push_back(std::move(r));
                ++total_pinned;
                break;
            }
            case MellumTensorKind::AttnQ:
            case MellumTensorKind::AttnK:
            case MellumTensorKind::AttnV:
            case MellumTensorKind::AttnO: {
                DenseNvfp4Record r;
                r.name = t.name;
                r.shape = t.shape;
                r.dtype = t.dtype;
                if (!QuantizeSlice(data.data(), t.numel(), t.dtype, r))
                    return arrow::Status::IOError(
                        "GPU quantization failed for ", t.name);
                const bool residual = mellum_tensor_has_residual(p.kind);
                if (residual) {
                    // Second plane: the residual w - dequant(base), decoded with
                    // acc=true. ~8 effective bits for 2x the bytes, no new
                    // codec, schema or kernel.
                    DenseNvfp4Record res;
                    res.name = t.name + ".res";
                    res.shape = t.shape;
                    res.dtype = t.dtype;
                    if (!gpu::quantize_residual_tensor_gpu(
                            data.data(), t.numel(), t.dtype, t.shape, r.packed,
                            r.scales, r.global_scale, res.packed, res.scales,
                            res.global_scale))
                        return arrow::Status::IOError(
                            "GPU residual quantization failed for ", t.name);
                    nvfp4_by_layer[p.layer].push_back(std::move(r));
                    nvfp4_by_layer[p.layer].push_back(std::move(res));
                    total_pinned += 2;
                    break;
                }
                nvfp4_by_layer[p.layer].push_back(std::move(r));
                ++total_pinned;
                break;
            }
            case MellumTensorKind::ExpertGate:
            case MellumTensorKind::ExpertDown:
            case MellumTensorKind::ExpertUp:
                break;  // handled by the expert pass
            default:
                return arrow::Status::Invalid("unhandled tensor kind: ",
                                              t.name);
            }
        }
    }

    // (3) Routed experts: expert-major second pass, one ExpertSchema file per
    // (layer, expert) in the repo layout w1 = gate, w2 = down, w3 = up.
    const int H = top.hidden_size;
    const int I = top.moe_intermediate_size;
    int experts_done = 0;
    int last_pct = -1;
    for (int l = 0; l < top.num_layers; ++l) {
        // Residual planes of this layer's experts, collected here and written as
        // ONE file beside the expert files (DenseNvfp4Schema, `.res` names). A
        // separate file per layer keeps the shared ExpertSchema untouched while
        // giving the decode a second plane to accumulate with acc=true.
        std::vector<DenseNvfp4Record> layer_res;
        layer_res.reserve(static_cast<size_t>(top.num_experts) * 3);
        for (int e = 0; e < top.num_experts; ++e) {
            const int pct =
                experts_total > 0 ? (100 * experts_done) / experts_total : 100;
            if (pct != last_pct && pct % 10 == 0) {
                lsxcommon::log::info(absl::StrFormat(
                    "mellum experts: %d/%d (%d%%) layer %d", experts_done,
                    experts_total, pct, l));
                last_pct = pct;
            }
            ++experts_done;

            const std::string stem =
                absl::StrCat("model.layers.", l, ".mlp.experts.", e, ".");
            const char *kLeaf[3] = {"gate_proj.weight", "down_proj.weight",
                                    "up_proj.weight"};
            DenseNvfp4Record recs[3];
            for (int k = 0; k < 3; ++k) {
                const std::string name = stem + kLeaf[k];
                auto it = expert_index.find(name);
                if (it == expert_index.end())
                    return arrow::Status::Invalid("missing expert tensor: ",
                                                  name);
                auto data =
                    ReadTensorData(input_dir, *it->second.shard, *it->second.info);
                if (data.empty() ||
                    static_cast<int64_t>(data.size()) !=
                        it->second.info->byte_size())
                    return arrow::Status::IOError(
                        "failed to read expert tensor: ", name);
                const auto &shape = it->second.info->shape;
                if (shape.size() != 2)
                    return arrow::Status::Invalid(
                        "expert tensor must be 2-D: ", name);
                if (k == 1) {
                    if (shape[0] != H || shape[1] != I)
                        return arrow::Status::Invalid("down shape != [H,I]: ",
                                                      name);
                } else if (shape[0] != I || shape[1] != H) {
                    return arrow::Status::Invalid("gate/up shape != [I,H]: ",
                                                  name);
                }
                recs[k].name = name;
                recs[k].shape = shape;
                recs[k].dtype = it->second.info->dtype;
                if (!QuantizeSlice(data.data(), it->second.info->numel(),
                                   recs[k].dtype, recs[k]))
                    return arrow::Status::IOError("quantize failed: ", name);
            }
            // Residual planes for the three projections, computed from the
            // source bytes and the base triple just quantized.
            for (int k = 0; k < 3; ++k) {
                const std::string name = stem + kLeaf[k];
                auto it = expert_index.find(name);
                auto data2 = ReadTensorData(input_dir, *it->second.shard,
                                            *it->second.info);
                if (data2.empty()) return arrow::Status::IOError(
                    "failed to re-read expert tensor: ", name);
                DenseNvfp4Record res;
                res.name = name + ".res";
                res.shape = recs[k].shape;
                res.dtype = recs[k].dtype;
                if (!gpu::quantize_residual_tensor_gpu(
                        data2.data(), it->second.info->numel(),
                        recs[k].dtype, recs[k].shape, recs[k].packed,
                        recs[k].scales, recs[k].global_scale, res.packed,
                        res.scales, res.global_scale))
                    return arrow::Status::IOError(
                        "GPU residual quantization failed for ", name);
                layer_res.push_back(std::move(res));
            }

            PackedExpert pe;
            pe.w1_packed = std::move(recs[0].packed);
            pe.w1_scales = std::move(recs[0].scales);
            pe.w1_shape = recs[0].shape;
            pe.w1_global_scale = recs[0].global_scale;
            pe.w2_packed = std::move(recs[1].packed);
            pe.w2_scales = std::move(recs[1].scales);
            pe.w2_shape = recs[1].shape;
            pe.w2_global_scale = recs[1].global_scale;
            pe.w3_packed = std::move(recs[2].packed);
            pe.w3_scales = std::move(recs[2].scales);
            pe.w3_shape = recs[2].shape;
            pe.w3_global_scale = recs[2].global_scale;
            ARROW_RETURN_NOT_OK(
                WriteExpertArrow(ExpertArrowPath(base, l, e), pe));
        }
        // This layer's residual planes, in the same record schema.
        ARROW_RETURN_NOT_OK(WriteBatch(
            DenseNvfp4Schema::MakeBatch(layer_res),
            base / "experts" / absl::StrCat("layer_", l) / "residual.arrow"));
    }

    // (4) Dense-side artifacts.
    if (!global_raw.empty())
        ARROW_RETURN_NOT_OK(WriteBatch(PinnedSchema::MakeBatch(global_raw),
                                       pinned_dir / "global.arrow"));
    for (auto &[layer, recs] : nvfp4_by_layer)
        ARROW_RETURN_NOT_OK(WriteBatch(
            DenseNvfp4Schema::MakeBatch(recs),
            pinned_dir / absl::StrCat("layer_", layer, "_nvfp4.arrow")));
    for (auto &[layer, recs] : raw_by_layer)
        ARROW_RETURN_NOT_OK(WriteBatch(
            PinnedSchema::MakeBatch(recs),
            pinned_dir / absl::StrCat("layer_", layer, ".arrow")));

    top.total_pinned_tensors = static_cast<int>(total_pinned);


    // The profile directory must be self-sufficient (invariant I5): copy the
    // chat template INSIDE the artifact.
    const fs::path templ = fs::path(input_dir) / "chat_template.jinja";
    if (fs::exists(templ)) {
        std::error_code ec;
        fs::copy_file(templ, base / "chat_template.jinja",
                      fs::copy_options::overwrite_existing, ec);
        if (ec)
            return arrow::Status::IOError("cannot copy chat_template.jinja: ",
                                          ec.message());
    }

    // (6) Conversion-time VRAM profile. Every routed expert is resident on the
    // device for this family, so they are classified Resident.
    VramGeometry vg;
    vg.hidden_dim = top.hidden_size;
    vg.kv_dim = top.head_dim * top.num_key_value_heads;
    vg.num_attn_layers = top.num_layers;
    vg.num_moe_layers = top.num_layers;
    vg.experts_per_layer = top.num_experts;
    vg.context_length =
        ReadContextLength((fs::path(input_dir) / "config.json").string());
    std::vector<VramTensorInfo> inv;
    for (auto &shard : model.shards)
        for (auto &t : shard.tensors)
            inv.push_back({t.name, t.numel(), t.byte_size()});
    const VramProfile vram = EstimateVram(
        inv,
        {+[](const std::string &n) {
             return mellum_tensor_is_nvfp4(classify_mellum_tensor(n).kind);
         },
         +[](const std::string &) -> VramTensorClass {
             return VramTensorClass::Resident;
         },
         +[](const std::string &n) {
             return mellum_tensor_has_residual(classify_mellum_tensor(n).kind);
         }},
        vg);

    // (7) Structural manifest (deterministic byte content). BOTH rope blocks are
    // written: a tree that carries only one theta would rotate half its layers
    // like the other half.
    {
        std::ostringstream j;
        j << "{\n  \"layout\": 2,\n"
          << "  \"model\": \"" << frozen::kModelDir << "\",\n"
          << "  \"model_type\": \"" << frozen::kType << "\",\n"
          << "  \"num_layers\": " << top.num_layers << ",\n  \"layer_types\": [";
        for (size_t i = 0; i < top.layer_types.size(); ++i) {
            if (i) j << ",";
            j << "\"" << top.layer_types[i] << "\"";
        }
        j << "],\n  \"full_attention_layers\": [";
        {
            bool first = true;
            for (size_t i = 0; i < top.layer_types.size(); ++i) {
                if (top.layer_types[i] != "full_attention") continue;
                if (!first) j << ",";
                first = false;
                j << i;
            }
        }
        j << "]"
          << ",\n  \"hidden_size\": " << top.hidden_size
          << ",\n  \"vocab_size\": " << top.vocab_size
          << ",\n  \"intermediate_size\": " << top.dense_intermediate_size
          << ",\n  \"num_attention_heads\": " << top.num_attention_heads
          << ",\n  \"num_key_value_heads\": " << top.num_key_value_heads
          << ",\n  \"head_dim\": " << top.head_dim
          << ",\n  \"sliding_window\": " << top.sliding_window
          << ",\n  \"rms_norm_eps\": " << absl::StrFormat("%.10g", top.rms_norm_eps)
          << ",\n  \"rope_theta_sliding\": "
          << absl::StrFormat("%.10g", top.rope_theta_sliding)
          << ",\n  \"rope_theta_full\": "
          << absl::StrFormat("%.10g", top.rope_theta_full)
          << ",\n  \"yarn_factor\": "
          << absl::StrFormat("%.10g", top.full_rope.factor)
          << ",\n  \"yarn_original_max_position_embeddings\": "
          << top.full_rope.original_max_position_embeddings
          << ",\n  \"yarn_beta_fast\": "
          << absl::StrFormat("%.10g", top.full_rope.beta_fast)
          << ",\n  \"yarn_beta_slow\": "
          << absl::StrFormat("%.10g", top.full_rope.beta_slow)
          << ",\n  \"yarn_attention_factor\": "
          << absl::StrFormat("%.9g", top.full_rope.attention_factor)
          << ",\n  \"num_experts\": " << top.num_experts
          << ",\n  \"num_experts_per_tok\": " << top.num_experts_per_tok
          << ",\n  \"moe_intermediate_size\": " << top.moe_intermediate_size
          << ",\n  \"norm_topk_prob\": true"
          << ",\n  \"eos_token_id\": " << top.eos_token_id
          // -1, not the config's 0: the reference tokenizer prepends NO bos
          // (add_special_tokens=True on "Hello" is {7995}) and the chat template
          // spells <|im_start|> itself, so an auto-BOS would duplicate the frame.
          << ",\n  \"bos_token_id\": " << frozen::kBosId
          << ",\n  \"pad_token_id\": " << top.pad_token_id
          << ",\n  \"vram\": {\n    \"min_bytes\": " << vram.min_bytes
          << ",\n    \"optimal_bytes\": " << vram.optimal_bytes
          << ",\n    \"max_bytes\": " << vram.max_bytes
          << ",\n    \"context_tokens\": " << vram.context_tokens << "\n  }"
          << ",\n  \"residual\": \"attn\""
          << ",\n  \"skipped_visual_tensors\": " << top.skipped_ballast_tensors
          << ",\n  \"tokenizer\": \"" << (tokenizer_ok ? "binary" : "fixture")
          << "\""
          << ",\n  \"total_pinned_tensors\": " << top.total_pinned_tensors
          << ",\n  \"total_experts\": " << experts_total << "\n}";
        std::ofstream out(base / "model.index.json");
        out << j.str();
    }

    // (8) Final verification: every produced arrow file must re-open cleanly.
    {
        std::error_code ec;
        for (fs::directory_iterator it(pinned_dir, ec), end;
             !ec && it != end; it.increment(ec)) {
            if (!it->is_regular_file()) continue;
            auto res = ReadRecordBatchFromFile(it->path());
            if (!res.ok())
                return arrow::Status::IOError("unreadable output arrow: ",
                                              it->path().string());
        }
        if (ec) return arrow::Status::IOError("cannot list ", pinned_dir.string());
    }

    lsxcommon::log::info(absl::StrFormat(
        "mellum conversion: %d layers (%d full-attn), %d experts/layer, "
        "%d pinned tensors, %d expert files",
        top.num_layers, top.num_full_attn_layers, top.num_experts,
        top.total_pinned_tensors, experts_total));
    return arrow::Status::OK();
}

} // namespace lsxcommon::mellum

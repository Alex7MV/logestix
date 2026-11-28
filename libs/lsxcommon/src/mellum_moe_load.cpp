#include "lsxcommon/mellum_moe_load.h"

#include "lsxcommon/mellum_moe_constants.h"

#include "lsxcommon/index_layout.h"
#include "lsxcommon/log.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>
#include <simdjson.h>

#include <filesystem>
#include <fstream>
#include <iterator>

namespace lsxcommon::mellum {
namespace {

using frozen::kType;

} // namespace

MellumTopology LoadMellumTopology(const std::string &model_path)
{
    MellumTopology top;
    const std::filesystem::path path =
        std::filesystem::path(model_path) / "model.index.json";
    std::ifstream f(path);
    if (!f.good()) {
        top.error_msg = absl::StrCat("model.index.json not readable: ",
                                     path.string());
        return top;
    }
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(simdjson::padded_string(json)).get(doc) !=
        simdjson::SUCCESS) {
        top.error_msg = "model.index.json is not valid JSON";
        return top;
    }
    simdjson::dom::object obj;
    if (doc.get_object().get(obj) != simdjson::SUCCESS) {
        top.error_msg = "model.index.json is not a JSON object";
        return top;
    }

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

    // Format contract: no backward compatibility (AGENTS.md). The SCHEMA
    // generation is what this loader gates on — the per-model `format` tag it
    // used to compare was retired repo-wide in favour of ModelBase's artifact
    // identity check ("the artifact must be the model the caller named"), which
    // also catches two siblings that share a tower.
    const int64_t layout = key_i("layout", 0);
    if (!IndexLayoutSupported(layout)) {
        top.error_msg = IndexLayoutError(layout);
        return top;
    }

    top.num_layers = key_i("num_layers", 0);
    top.hidden_size = key_i("hidden_size", 0);
    top.vocab_size = key_i("vocab_size", 0);
    top.num_attention_heads = key_i("num_attention_heads", 0);
    top.num_key_value_heads = key_i("num_key_value_heads", 0);
    top.head_dim = key_i("head_dim", 0);
    top.moe_intermediate_size = key_i("moe_intermediate_size", 0);
    top.dense_intermediate_size = key_i("intermediate_size", 0);
    top.num_experts = key_i("num_experts", 0);
    top.num_experts_per_tok = key_i("num_experts_per_tok", 0);
    top.sliding_window = key_i("sliding_window", 0);
    top.rms_norm_eps = key_d("rms_norm_eps", 0.0);
    top.eos_token_id = key_i("eos_token_id", -1);
    top.bos_token_id = key_i("bos_token_id", -1);
    top.pad_token_id = key_i("pad_token_id", -1);
    top.rope_theta_sliding = key_d("rope_theta_sliding", 0.0);
    top.rope_theta_full = key_d("rope_theta_full", 0.0);

    top.sliding_rope.theta = static_cast<float>(top.rope_theta_sliding);
    top.sliding_rope.yarn = false;
    top.sliding_rope.attention_factor = 1.0f;
    top.sliding_rope.rotary_dim = frozen::kRotaryDim;

    top.full_rope.theta = static_cast<float>(top.rope_theta_full);
    top.full_rope.yarn = true;
    top.full_rope.factor = static_cast<float>(key_d("yarn_factor", 0.0));
    top.full_rope.original_max_position_embeddings =
        key_i("yarn_original_max_position_embeddings", 0);
    top.full_rope.beta_fast = static_cast<float>(key_d("yarn_beta_fast", 32.0));
    top.full_rope.beta_slow = static_cast<float>(key_d("yarn_beta_slow", 1.0));
    top.full_rope.attention_factor =
        static_cast<float>(key_d("yarn_attention_factor", 1.0));
    top.full_rope.rotary_dim = frozen::kRotaryDim;

    if (top.num_layers <= 0 || top.hidden_size <= 0 || top.vocab_size <= 0 ||
        top.head_dim <= 0 || top.num_key_value_heads <= 0 ||
        top.num_experts <= 0) {
        top.error_msg = "model.index.json is missing core geometry";
        return top;
    }
    if (top.rope_theta_sliding <= 0.0 || top.rope_theta_full <= 0.0) {
        top.error_msg =
            "model.index.json carries no rope_theta_sliding/rope_theta_full "
            "(a tree written before the two-table passport)";
        return top;
    }

    simdjson::dom::array layer_types;
    if (obj["layer_types"].get_array().get(layer_types) != simdjson::SUCCESS) {
        top.error_msg = "model.index.json carries no layer_types array";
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
            "layer_types has %zu entries, num_layers is %d",
            top.layer_types.size(), top.num_layers);
        return top;
    }
    for (int l = 0; l < top.num_layers; ++l)
        if (top.layer_types[static_cast<size_t>(l)] == "full_attention")
            ++top.num_full_attn_layers;

    simdjson::dom::element vram;
    if (obj["vram"].get(vram) == simdjson::SUCCESS) {
        simdjson::dom::object v;
        if (vram.get_object().get(v) == simdjson::SUCCESS) {
            auto read = [&v](const char *k) {
                simdjson::dom::element x;
                if (v[k].get(x) != simdjson::SUCCESS) return int64_t{0};
                int64_t i = 0;
                if (x.get_int64().get(i) != simdjson::SUCCESS) return int64_t{0};
                return i;
            };
            top.vram.min_bytes = static_cast<std::uint64_t>(read("min_bytes"));
            top.vram.optimal_bytes =
                static_cast<std::uint64_t>(read("optimal_bytes"));
            top.vram.max_bytes = static_cast<std::uint64_t>(read("max_bytes"));
            top.vram.context_tokens = read("context_tokens");
        }
    }
    return top;
}

// ── Weight upload ───────────────────────────────────────────────────────────

// Scaffolding for the model chassis: the frozen-geometry gate, the session and
// the lifecycle contract land before the upload does, so this returns a clear
// failure instead of leaving an undefined symbol. The upload itself (per-layer
// expert slabs, pointer tables, FP16 edges) is pinned by
// tests/test_mellum_moe_loader.cpp in the loader commit.
bool LoadMellumWeights(const std::string &model_path, MellumPinnedWeights &pw,
                       cudaStream_t stream, std::string &error)
{
    (void)model_path;
    (void)pw;
    (void)stream;
    error = "mellum weight upload not implemented yet";
    return false;
}

void MellumPinnedWeights::Free() {}
void FreeMellumPinnedWeights(MellumPinnedWeights &pw) { pw.Free(); }

KvCacheGeometry MellumKvGeometry(const MellumTopology &top, int64_t capacity)
{
    // Geometry comes from the tree (the manifest's job is identity, not
    // arithmetic), and the layout is pos-major: the documented measured default.
    return KvCacheGeometry::Make(KvCacheLayout::kPosMajor, capacity,
                                 top.num_key_value_heads, top.head_dim,
                                 top.num_layers);
}

} // namespace lsxcommon::mellum

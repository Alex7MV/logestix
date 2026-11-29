#include "lsxcommon/cosmos_dense_convert.h"

#include "lsxcommon/converter.h"
#include "lsxcommon/cosmos_dense_constants.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include <simdjson.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include <absl/container/btree_map.h>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

namespace lsxcommon {
namespace cosmos {
namespace fs = std::filesystem;

// ── Classifier ──────────────────────────────────────────────────────────────

namespace {

std::optional<int> ParseLayerNumber(const std::string &name)
{
    static const std::regex re(R"(^layers\.(\d+)\..*$)");
    std::smatch m;
    if (!std::regex_match(name, m, re)) return std::nullopt;
    try {
        return std::stoi(m[1].str());
    } catch (...) {
        return std::nullopt;
    }
}

// Suffix (everything after "layers.N.") of a layer tensor, or "" when the name
// is not a layer tensor.
std::string LayerSuffix(const std::string &name)
{
    const auto pos = name.find('.');
    if (pos == std::string::npos) return {};
    const auto pos2 = name.find('.', pos + 1);
    if (pos2 == std::string::npos) return {};
    return name.substr(pos2 + 1);
}

} // namespace

ParsedTensor ClassifyCosmosTensor(const std::string &name)
{
    ParsedTensor p;
    if (name == "embed_tokens.weight") {
        p.kind = TensorKind::Embed;
        return p;
    }
    if (name == "lm_head.weight") {
        p.kind = TensorKind::LmHead;
        return p;
    }
    if (name == "norm.weight") {
        p.kind = TensorKind::FinalNorm;
        return p;
    }
    const auto layer = ParseLayerNumber(name);
    if (!layer) return p;

    static const absl::flat_hash_map<std::string, TensorKind> kKindBySuffix = {
        {"input_layernorm.weight", TensorKind::InputNorm},
        {"post_attention_layernorm.weight", TensorKind::PostNorm},
        {"self_attn.to_q.weight", TensorKind::AttnQ},
        {"self_attn.to_k.weight", TensorKind::AttnK},
        {"self_attn.to_v.weight", TensorKind::AttnV},
        {"self_attn.to_out.weight", TensorKind::AttnO},
        {"mlp.up_proj.weight", TensorKind::MlpUp},
        {"mlp.down_proj.weight", TensorKind::MlpDown},
    };
    const auto it = kKindBySuffix.find(LayerSuffix(name));
    if (it == kKindBySuffix.end()) return p;
    p.kind = it->second;
    p.layer = *layer;
    return p;
}

std::string ClassifyBallastGroup(const std::string &name)
{
    // The joint transformer's GENERATION pathway: everything the text stream
    // never reads. Grouped by the role the reference code gives it, so the
    // deferred block says WHAT was dropped, not merely how much.
    static const absl::flat_hash_set<std::string> kTimeEmbedder = {
        "time_embedder.linear_1.weight", "time_embedder.linear_1.bias",
        "time_embedder.linear_2.weight", "time_embedder.linear_2.bias"};
    if (kTimeEmbedder.contains(name)) return "time_embedder";

    static const absl::flat_hash_set<std::string> kAction = {
        "action_modality_embed",     "action_proj_in.fc.weight",
        "action_proj_in.bias.weight", "action_proj_out.fc.weight",
        "action_proj_out.bias.weight"};
    if (kAction.contains(name)) return "action_head";

    static const absl::flat_hash_set<std::string> kLatent = {
        "proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias"};
    if (kLatent.contains(name)) return "gen_pathway";

    if (name == "norm_moe_gen.weight") return "gen_pathway";
    if (name.rfind("audio_", 0) == 0 || name.rfind("sound_", 0) == 0)
        return "sound";

    if (name.rfind("layers.", 0) == 0) {
        const std::string suffix = LayerSuffix(name);
        if (suffix.find("_moe_gen") != std::string::npos) return "gen_pathway";
        if (suffix.rfind("self_attn.add_", 0) == 0) return "gen_pathway";
        if (suffix.rfind("self_attn.to_add_out", 0) == 0) return "gen_pathway";
        if (suffix.rfind("self_attn.norm_added_", 0) == 0) return "gen_pathway";
        if (suffix.rfind("self_attn.k_norm_und_for_gen", 0) == 0)
            return "gen_pathway";
    }
    return {};
}

bool CosmosTensorIsNvfp4(TensorKind kind)
{
    switch (kind) {
    case TensorKind::Embed:
    case TensorKind::LmHead:
    case TensorKind::AttnQ:
    case TensorKind::AttnK:
    case TensorKind::AttnV:
    case TensorKind::AttnO:
    case TensorKind::MlpUp:
    case TensorKind::MlpDown:
        return true;
    default:
        // Norms are never quantized (precision invariant), nor is anything
        // unknown.
        return false;
    }
}

// ── JSON helpers (simdjson ondemand, the converters' house style) ──────────

namespace {

std::string Slurp(const fs::path &p)
{
    std::ifstream f(p);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

// One parsed config document. Owns the padded buffer so the ondemand document
// stays valid for this object's lifetime; parse happens in the constructor,
// after the padding exists (a document that outlives its padding reads freed
// memory — simdjson's ondemand reader holds a pointer into it).
class JsonDoc {
public:
    explicit JsonDoc(const fs::path &path) : text_(Slurp(path))
    {
        if (text_.empty()) return;
        padded_ = simdjson::padded_string(text_);
        if (parser_.iterate(padded_).get(doc_) != simdjson::SUCCESS) return;
        if (doc_.get_object().get(obj_) != simdjson::SUCCESS) return;
        ok_ = true;
    }
    bool ok() const { return ok_; }
    simdjson::ondemand::object &obj() { return obj_; }

    int GetInt(simdjson::ondemand::object &o, const char *k, int dflt) const
    {
        int64_t v = 0;
        if (o[k].get_int64().get(v) != simdjson::SUCCESS) return dflt;
        return static_cast<int>(v);
    }
    int64_t GetInt64(simdjson::ondemand::object &o, const char *k,
                     int64_t dflt) const
    {
        int64_t v = 0;
        if (o[k].get_int64().get(v) != simdjson::SUCCESS) return dflt;
        return v;
    }
    double GetDouble(simdjson::ondemand::object &o, const char *k,
                     double dflt) const
    {
        if (auto x = o[k].get_double(); x.error() == simdjson::SUCCESS)
            return x.value();
        return dflt;
    }
    bool GetBool(simdjson::ondemand::object &o, const char *k, bool dflt) const
    {
        bool v = false;
        if (o[k].get_bool().get(v) != simdjson::SUCCESS) return dflt;
        return v;
    }
    std::string GetString(simdjson::ondemand::object &o, const char *k,
                          const std::string &dflt) const
    {
        std::string_view sv;
        if (o[k].get_string().get(sv) != simdjson::SUCCESS) return dflt;
        return std::string(sv);
    }

    // Nested object lookup: simdjson's ondemand field result is not itself an
    // object, so a sub-object needs one explicit conversion step.
    static bool SubObject(simdjson::ondemand::object &o, const char *k,
                          simdjson::ondemand::object *out)
    {
        return o[k].get_object().get(*out) == simdjson::SUCCESS;
    }

private:
    std::string text_;
    simdjson::padded_string padded_{std::string{}};
    simdjson::ondemand::parser parser_;
    simdjson::ondemand::document doc_;
    simdjson::ondemand::object obj_;
    bool ok_ = false;
};

} // namespace

// ── Config reader ──────────────────────────────────────────────────────────

namespace {

// Fills `top` from a config object that carries the text geometry directly
// (transformer/config.json is flat; the root config.json nests it under
// `text_config`).
void ReadTextFields(simdjson::ondemand::object &t, const JsonDoc &doc,
                    CosmosTopology *top, std::string *hidden_act,
                    bool *qk_norm_for_text)
{
    top->hidden_size = doc.GetInt(t, "hidden_size", 0);
    top->num_layers = doc.GetInt(t, "num_hidden_layers", 0);
    top->num_attention_heads = doc.GetInt(t, "num_attention_heads", 0);
    top->num_key_value_heads = doc.GetInt(t, "num_key_value_heads", 0);
    top->head_dim = doc.GetInt(t, "head_dim", 0);
    top->intermediate_size = doc.GetInt(t, "intermediate_size", 0);
    top->vocab_size = doc.GetInt(t, "vocab_size", 0);
    top->rms_norm_eps = doc.GetDouble(t, "rms_norm_eps", 0.0);
    // rope_theta lives either at this level or inside `rope_parameters`
    // (config.json nests it there; transformer/config.json spells it flat).
    top->rope_theta = doc.GetDouble(t, "rope_theta", 0.0);
    if (top->rope_theta == 0.0) {
        simdjson::ondemand::object robj;
        if (JsonDoc::SubObject(t, "rope_parameters", &robj))
            top->rope_theta = doc.GetDouble(robj, "rope_theta", 0.0);
    }
    if (top->rope_theta == 0.0) {
        simdjson::ondemand::object robj;
        if (JsonDoc::SubObject(t, "rope_scaling", &robj))
            top->rope_theta = doc.GetDouble(robj, "rope_theta", 0.0);
    }
    if (top->vocab_size == 0) top->vocab_size = doc.GetInt(t, "vocab_size", 0);
    if (hidden_act != nullptr)
        *hidden_act = doc.GetString(t, "hidden_act", *hidden_act);
    if (qk_norm_for_text != nullptr)
        *qk_norm_for_text = doc.GetBool(t, "qk_norm_for_text",
                                        *qk_norm_for_text);
}

} // namespace

arrow::Status ReadCosmosSourceConfig(const std::string &checkpoint_root,
                                     CosmosTopology *out)
{
    if (out == nullptr) return arrow::Status::Invalid("null topology");
    const fs::path root(checkpoint_root);
    const fs::path tcfg_path = root / "transformer" / "config.json";
    if (!fs::exists(tcfg_path))
        return arrow::Status::Invalid(
            "transformer/config.json not found in ", checkpoint_root,
            " (the text geometry of this checkpoint lives there, not in the "
            "pipeline root config.json)");

    CosmosTopology from_transformer;
    std::string act_transformer = "relu2";
    bool qk_transformer = false;
    {
        JsonDoc doc(tcfg_path);
        if (!doc.ok())
            return arrow::Status::Invalid("failed to parse ",
                                          tcfg_path.string());
        // transformer/config.json is flat, but a future export may nest it the
        // way the pipeline root does; accept both and let the echo check below
        // decide.
        if (doc.GetInt(doc.obj(), "hidden_size", 0) == 0) {
            simdjson::ondemand::object sub;
            if (JsonDoc::SubObject(doc.obj(), "text_config", &sub))
                ReadTextFields(sub, doc, &from_transformer, &act_transformer,
                               &qk_transformer);
            else
                ReadTextFields(doc.obj(), doc, &from_transformer,
                               &act_transformer, &qk_transformer);
        } else {
            ReadTextFields(doc.obj(), doc, &from_transformer, &act_transformer,
                           &qk_transformer);
        }
    }

    // The pipeline root's config.json carries the same numbers under
    // `text_config`. When both exist they MUST agree: two sources of truth that
    // disagree describe two different models, and picking one silently is how a
    // converted tree quietly stops being this checkpoint.
    const fs::path root_cfg = root / "config.json";
    if (fs::exists(root_cfg)) {
        CosmosTopology from_root;
        std::string act_root = "relu2";
        bool qk_root = false;
        JsonDoc doc(root_cfg);
        if (!doc.ok())
            return arrow::Status::Invalid("failed to parse ",
                                          root_cfg.string());
        simdjson::ondemand::object sub;
        if (JsonDoc::SubObject(doc.obj(), "text_config", &sub)) {
            ReadTextFields(sub, doc, &from_root, &act_root, &qk_root);
            const std::pair<const char *, std::pair<int, int>> fields[] = {
                {"hidden_size", {from_root.hidden_size, from_transformer.hidden_size}},
                {"num_hidden_layers", {from_root.num_layers, from_transformer.num_layers}},
                {"num_attention_heads", {from_root.num_attention_heads, from_transformer.num_attention_heads}},
                {"num_key_value_heads", {from_root.num_key_value_heads, from_transformer.num_key_value_heads}},
                {"head_dim", {from_root.head_dim, from_transformer.head_dim}},
                {"intermediate_size", {from_root.intermediate_size, from_transformer.intermediate_size}},
                {"vocab_size", {from_root.vocab_size, from_transformer.vocab_size}},
            };
            for (const auto &[name, pair] : fields) {
                if (pair.first != pair.second)
                    return arrow::Status::Invalid(
                        absl::StrFormat(
                            "text_config.%s disagrees between %s (%d) and %s "
                            "(%d): refusing to pick one",
                            name, root_cfg.string().c_str(), pair.first,
                            tcfg_path.string().c_str(), pair.second));
            }
        }
    }

    *out = from_transformer;
    if (out->num_layers <= 0)
        return arrow::Status::Invalid("no num_hidden_layers in ",
                                      tcfg_path.string());
    if (act_transformer != "relu2")
        return arrow::Status::Invalid(
            absl::StrFormat(
                "hidden_act '%s' in %s: this family implements relu2 only "
                "(a silu backbone stores a gate_proj the ingest does not "
                "have)",
                act_transformer, tcfg_path.string().c_str()));
    if (qk_transformer)
        return arrow::Status::Invalid(
            absl::StrFormat(
                "%s sets qk_norm_for_text=true: the text pathway would carry "
                "norm_q/norm_k tensors, which this ingest does not implement",
                tcfg_path.string().c_str()));
    return arrow::Status::OK();
}

// ── Special ids (alignment invariant: read, never hardcode) ────────────────

namespace {

// Resolves the checkpoint's special-token ids from its own files:
//   * `add_bos_token` decides whether a BOS exists at all (false here);
//   * eos comes from `config.json`'s text_config.eos_token_id;
//   * pad comes from `tokenizer_config.json`'s pad_token NAME, resolved through
//     tokenizer.json's added_tokens (the id it names, not a guess).
void ReadCosmosSpecialIds(const fs::path &root, CosmosTopology *top)
{
    top->bos_id = -1;
    top->eos_id = frozen::kEosId;
    top->pad_id = frozen::kPadId;

    // eos from the pipeline config.
    JsonDoc cfg(root / "config.json");
    if (cfg.ok()) {
        simdjson::ondemand::object sub;
        if (JsonDoc::SubObject(cfg.obj(), "text_config", &sub))
            top->eos_id = cfg.GetInt(sub, "eos_token_id", top->eos_id);
    }

    fs::path tok_cfg = root / "text_tokenizer" / "tokenizer_config.json";
    if (!fs::exists(tok_cfg)) tok_cfg = root / "tokenizer_config.json";
    fs::path tok_json = root / "text_tokenizer" / "tokenizer.json";
    if (!fs::exists(tok_json)) tok_json = root / "tokenizer.json";

    std::string pad_name;
    bool add_bos = false;
    if (fs::exists(tok_cfg)) {
        JsonDoc tc(tok_cfg);
        if (tc.ok()) {
            add_bos = tc.GetBool(tc.obj(), "add_bos_token", false);
            pad_name = tc.GetString(tc.obj(), "pad_token", pad_name);
        }
    }
    if (add_bos) {
        // Only when the reference tokenizer really prepends one.
        JsonDoc tc(tok_cfg);
        const std::string bos_name =
            tc.ok() ? tc.GetString(tc.obj(), "bos_token", "") : std::string();
        if (!bos_name.empty() && fs::exists(tok_json)) {
            JsonDoc tj(tok_json);
                if (tj.ok()) {
                for (auto entry : tj.obj()["added_tokens"].get_array()) {
                    simdjson::ondemand::object o;
                    if (entry.get_object().get(o) != simdjson::SUCCESS) continue;
                    if (tj.GetString(o, "content", "") == bos_name) {
                        top->bos_id = tj.GetInt(o, "id", top->bos_id);
                        break;
                    }
                }
            }
        }
    }
    if (!pad_name.empty() && fs::exists(tok_json)) {
        JsonDoc tj(tok_json);
        if (tj.ok()) {
            for (auto entry : tj.obj()["added_tokens"].get_array()) {
                simdjson::ondemand::object o;
                if (entry.get_object().get(o) != simdjson::SUCCESS) continue;
                if (tj.GetString(o, "content", "") == pad_name) {
                    top->pad_id = tj.GetInt(o, "id", top->pad_id);
                    break;
                }
            }
        }
    }
}

} // namespace

// ── Index writer ──────────────────────────────────────────────────────────

namespace {

struct DeferredCounts {
    int gen_pathway = 0;
    int vision_encoder = 0;
    int vae = 0;
    int time_embedder = 0;
    int action_head = 0;
    int sound = 0;
    int scheduler = 0;

    void Add(const std::string &group)
    {
        if (group == "gen_pathway") ++gen_pathway;
        else if (group == "vision_encoder") ++vision_encoder;
        else if (group == "vae") ++vae;
        else if (group == "time_embedder") ++time_embedder;
        else if (group == "action_head") ++action_head;
        else if (group == "sound") ++sound;
        else if (group == "scheduler") ++scheduler;
    }
    int Total() const
    {
        return gen_pathway + vision_encoder + vae + time_embedder + action_head +
               sound + scheduler;
    }
};

arrow::Status WriteCosmosModelIndex(const std::string &output_root,
                                    const CosmosTopology &top,
                                    const DeferredCounts &deferred)
{
    const fs::path dir(output_root);
    if (!fs::exists(dir)) {
        auto st = fs::create_directories(dir);
        if (!st) return arrow::Status::IOError("cannot create ", dir.string());
    }
    std::ostringstream j;
    j << "{\n"
      << "  \"layout\": 2,\n"
      << "  \"model\": \"Cosmos3-Edge\",\n"
      << "  \"edges\": \"fp16\",\n"
      << "  \"residual\": false,\n"
      << "  \"hidden_act\": \"relu2\",\n"
      << "  \"qk_norm_for_text\": false,\n"
      << "  \"num_layers\": " << top.num_layers
      << ",\n  \"hidden_size\": " << top.hidden_size
      << ",\n  \"intermediate_size\": " << top.intermediate_size
      << ",\n  \"vocab_size\": " << top.vocab_size
      << ",\n  \"num_attention_heads\": " << top.num_attention_heads
      << ",\n  \"num_key_value_heads\": " << top.num_key_value_heads
      << ",\n  \"head_dim\": " << top.head_dim
      << ",\n  \"rms_norm_eps\": " << top.rms_norm_eps
      << ",\n  \"rope_theta\": " << top.rope_theta
      << ",\n  \"attention_scale\": "
      << std::sqrt(static_cast<double>(top.head_dim))
      << ",\n  \"bos_id\": " << top.bos_id
      << ",\n  \"eos_id\": " << top.eos_id
      << ",\n  \"pad_id\": " << top.pad_id
      << ",\n  \"total_pinned_tensors\": " << top.total_pinned_tensors
      << ",\n  \"deferred\": {"
      << "\"gen_pathway\": " << deferred.gen_pathway
      << ", \"vision_encoder\": " << deferred.vision_encoder
      << ", \"vae\": " << deferred.vae
      << ", \"time_embedder\": " << deferred.time_embedder
      << ", \"action_head\": " << deferred.action_head
      << ", \"sound\": " << deferred.sound
      << ", \"scheduler\": " << deferred.scheduler
      << "}"
      << ",\n" << FormatVramJson(top.vram)
      << "\n}";

    std::ofstream out(dir / "model.index.json");
    if (!out) return arrow::Status::IOError("cannot write model.index.json");
    out << j.str();
    return arrow::Status::OK();
}

// Counts the tensors a discarded SAFETENSORS SUBDIRECTORY holds, so the
// deferred block can state the cost of the towers that never enter the
// artifact. A missing directory is not an error (an export may drop it).
int CountShardTensors(const fs::path &dir)
{
    if (!fs::exists(dir)) return 0;
    auto model = scan_directory(dir.string());
    int n = 0;
    for (const auto &shard : model.shards)
        n += static_cast<int>(shard.tensors.size());
    return n;
}

} // namespace

// ── Converter ──────────────────────────────────────────────────────────────

arrow::Status ConvertCosmosModel(const std::string &input_path,
                                 const std::string &output_root,
                                 lsxcommon::CodecProfile profile)
{
    const bool quantize = lsxcommon::ProfileUsesNvfp4Weights(profile);
    lsxcommon::log::info(absl::StrFormat(
        "cosmos conversion: codec profile '%s' (%s weights)",
        lsxcommon::CodecProfileName(profile),
        quantize ? "NVFP4-packed" : "passthrough"));

    const fs::path root(input_path);
    const fs::path transformer_dir = root / "transformer";
    if (!fs::exists(transformer_dir))
        return arrow::Status::Invalid(
            "transformer/ not found in ", input_path,
            " (Cosmos3-Edge keeps its text tower inside the diffusers "
            "transformer subdirectory)");

    auto model = scan_directory(transformer_dir.string());
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards found in ",
                                      transformer_dir.string());

    CosmosTopology top;
    ARROW_RETURN_NOT_OK(ReadCosmosSourceConfig(input_path, &top));
    ReadCosmosSpecialIds(root, &top);

    // ── Classify: text pathway vs counted ballast vs an unknown name ───────
    // An unrecognised name is an ERROR. A tensor nobody classified is either a
    // new text tensor this ingest must learn about, or ballast that would
    // otherwise vanish without a count.
    absl::btree_map<int, absl::flat_hash_set<TensorKind>> layer_kinds;
    std::vector<std::string> present_names;
    absl::flat_hash_set<int> present_layers;
    DeferredCounts deferred;
    int max_layer = -1;
    for (const auto &shard : model.shards) {
        for (const auto &t : shard.tensors) {
            const auto p = ClassifyCosmosTensor(t.name);
            if (p.kind != TensorKind::Unknown) {
                present_names.push_back(t.name);
                if (p.layer >= 0) {
                    present_layers.insert(p.layer);
                    layer_kinds[p.layer].insert(p.kind);
                    max_layer = std::max(max_layer, p.layer);
                }
                continue;
            }
            const std::string group = ClassifyBallastGroup(t.name);
            if (group.empty())
                return arrow::Status::Invalid(
                    absl::StrFormat(
                        "unrecognised tensor '%s' in %s: this classifier knows "
                        "the text pathway and the counted ballast, and nothing "
                        "else — extend it deliberately",
                        t.name.c_str(), transformer_dir.string().c_str()));
            deferred.Add(group);
        }
    }
    if (max_layer < 0)
        return arrow::Status::Invalid(
            "no text-pathway layer tensors found in ",
            transformer_dir.string());

    ARROW_RETURN_NOT_OK(integrity::VerifyAllTensorReads(transformer_dir, model));

    // Expected text tensors, from the CONFIG's layer count, so a checkpoint
    // missing a whole layer fails here rather than at load.
    std::vector<std::string> expected;
    expected.push_back("embed_tokens.weight");
    expected.push_back("lm_head.weight");
    expected.push_back("norm.weight");
    for (int l = 0; l < top.num_layers; ++l) {
        const std::string base = absl::StrCat("layers.", l, ".");
        expected.push_back(base + "input_layernorm.weight");
        expected.push_back(base + "post_attention_layernorm.weight");
        expected.push_back(base + "self_attn.to_q.weight");
        expected.push_back(base + "self_attn.to_k.weight");
        expected.push_back(base + "self_attn.to_v.weight");
        expected.push_back(base + "self_attn.to_out.weight");
        expected.push_back(base + "mlp.up_proj.weight");
        expected.push_back(base + "mlp.down_proj.weight");
    }
    ARROW_RETURN_NOT_OK(
        integrity::CheckTensorCoverage(expected, present_names, "cosmos"));
    ARROW_RETURN_NOT_OK(
        integrity::CheckLayerContiguity(top.num_layers, present_layers));

    // Geometry echoed by the tensors themselves.
    int t_vocab = 0, t_hidden = 0, t_inter = 0;
    for (const auto &shard : model.shards) {
        for (const auto &t : shard.tensors) {
            const auto p = ClassifyCosmosTensor(t.name);
            if (t.shape.size() != 2) continue;
            switch (p.kind) {
            case TensorKind::Embed:
                t_vocab = static_cast<int>(t.shape[0]);
                t_hidden = static_cast<int>(t.shape[1]);
                break;
            case TensorKind::MlpDown:
                t_inter = static_cast<int>(t.shape[1]);
                break;
            case TensorKind::AttnQ:
                if (static_cast<int>(t.shape[0]) != top.num_attention_heads *
                                                     top.head_dim)
                    return arrow::Status::Invalid(
                        absl::StrFormat(
                            "%s has %d rows, expected heads*head_dim = %d",
                            t.name.c_str(), t.shape[0],
                            top.num_attention_heads * top.head_dim));
                break;
            case TensorKind::AttnK:
            case TensorKind::AttnV:
                if (static_cast<int>(t.shape[0]) !=
                    top.num_key_value_heads * top.head_dim)
                    return arrow::Status::Invalid(
                        absl::StrFormat(
                            "%s has %d rows, expected kv_heads*head_dim = %d",
                            t.name.c_str(), t.shape[0],
                            top.num_key_value_heads * top.head_dim));
                break;
            default:
                break;
            }
        }
    }
    ARROW_RETURN_NOT_OK(integrity::CheckGeometryFields({
        {"num_layers",
         {top.num_layers, static_cast<int64_t>(max_layer) + 1}},
        {"hidden_size", {top.hidden_size, t_hidden}},
        {"vocab_size", {top.vocab_size, t_vocab}},
        {"intermediate_size", {top.intermediate_size, t_inter}},
    }));

    // Frozen geometry: production runs must match the passport exactly. The
    // escape hatch is the shared test-only predicate, never a silent fallback.
    if (!SyntheticGeometryAllowed()) {
        ARROW_RETURN_NOT_OK(integrity::CheckGeometryFields({
            {"hidden_size", {frozen::kHiddenSize, top.hidden_size}},
            {"num_layers", {frozen::kNumLayers, top.num_layers}},
            {"num_attention_heads",
             {frozen::kNumHeads, top.num_attention_heads}},
            {"num_key_value_heads",
             {frozen::kNumKVHeads, top.num_key_value_heads}},
            {"head_dim", {frozen::kHeadDim, top.head_dim}},
            {"intermediate_size",
             {frozen::kIntermediateSize, top.intermediate_size}},
            {"vocab_size", {frozen::kVocabSize, top.vocab_size}},
        }));
        if (std::fabs(top.rope_theta - frozen::kRopeTheta) > 0.5)
            return arrow::Status::Invalid(
                absl::StrFormat("rope_theta %.6g does not match the passport "
                                "%.6g",
                                top.rope_theta,
                                static_cast<double>(frozen::kRopeTheta)));
    }

    // ── Write the artifact tree ────────────────────────────────────────────
    const fs::path pinned_dir = fs::path(output_root) / "pinned";
    if (!fs::exists(pinned_dir)) fs::create_directories(pinned_dir);

    std::vector<TensorRecord> global_raw;
    std::vector<DenseNvfp4Record> global_nvfp4;
    // absl, not std: these hold payload records for the lifetime of one
    // conversion pass, and `std::map<K, std::vector<...Record>>` is exactly the
    // owning-container shape test_expert_store_guard forbids (its rule is about
    // a RETAINED payload; a transient one is allowed, but the house spelling for
    // host maps is absl and every other converter already uses it).
    absl::btree_map<int, std::vector<TensorRecord>> raw_by_layer;
    absl::btree_map<int, std::vector<DenseNvfp4Record>> nvfp4_by_layer;
    int total_pinned = 0;

    // One shard scan per layer: q|k|v are fused before they are written, so the
    // layer's three projections must be gathered first.
    absl::btree_map<int, std::vector<uint8_t>> q_bytes, k_bytes, v_bytes;
    absl::btree_map<int, std::vector<int64_t>> q_shape;

    for (const auto &shard : model.shards) {
        for (const auto &t : shard.tensors) {
            const auto p = ClassifyCosmosTensor(t.name);
            if (p.kind == TensorKind::Unknown) continue;
            auto data = ReadTensorData(transformer_dir, shard, t);
            if (data.empty())
                return arrow::Status::IOError("failed to read tensor data: ",
                                              t.name);

            switch (p.kind) {
            case TensorKind::AttnQ:
                q_bytes[p.layer] = std::move(data);
                q_shape[p.layer] = t.shape;
                break;
            case TensorKind::AttnK:
                k_bytes[p.layer] = std::move(data);
                break;
            case TensorKind::AttnV:
                v_bytes[p.layer] = std::move(data);
                break;
            case TensorKind::Embed:
            case TensorKind::LmHead: {
                if (quantize && CosmosTensorIsNvfp4(p.kind)) {
                    DenseNvfp4Record r;
                    r.name = t.name;
                    r.shape = t.shape;
                    r.dtype = t.dtype;
                    if (!gpu::quantize_tensor_gpu(data.data(), t.numel(),
                                                  t.dtype, nullptr, t.shape,
                                                  {}, r.packed, r.scales,
                                                  r.global_scale))
                        return arrow::Status::IOError(
                            "quantization failed for ", t.name);
                    global_nvfp4.push_back(std::move(r));
                } else {
                    global_raw.push_back(
                        TensorRecord{t.name, t.dtype, t.shape, std::move(data)});
                }
                ++total_pinned;
                break;
            }
            case TensorKind::FinalNorm:
            case TensorKind::InputNorm:
            case TensorKind::PostNorm: {
                // Norms are never quantized.
                const std::string out_name =
                    p.kind == TensorKind::FinalNorm ? t.name : LayerSuffix(t.name);
                TensorRecord r;
                r.name = out_name;
                r.dtype = t.dtype;
                r.shape = t.shape;
                r.data = std::move(data);
                if (p.kind == TensorKind::FinalNorm)
                    global_raw.push_back(std::move(r));
                else
                    raw_by_layer[p.layer].push_back(std::move(r));
                ++total_pinned;
                break;
            }
            case TensorKind::AttnO:
            case TensorKind::MlpUp:
            case TensorKind::MlpDown: {
                const std::string out_name =
                    p.kind == TensorKind::AttnO ? "self_attn.o_proj.weight"
                                                : LayerSuffix(t.name);
                if (quantize && CosmosTensorIsNvfp4(p.kind)) {
                    DenseNvfp4Record r;
                    r.name = out_name;
                    r.shape = t.shape;
                    r.dtype = t.dtype;
                    if (!gpu::quantize_tensor_gpu(data.data(), t.numel(),
                                                  t.dtype, nullptr, t.shape,
                                                  {}, r.packed, r.scales,
                                                  r.global_scale))
                        return arrow::Status::IOError(
                            "quantization failed for ", t.name);
                    nvfp4_by_layer[p.layer].push_back(std::move(r));
                } else {
                    TensorRecord r;
                    r.name = out_name;
                    r.dtype = t.dtype;
                    r.shape = t.shape;
                    r.data = std::move(data);
                    raw_by_layer[p.layer].push_back(std::move(r));
                }
                ++total_pinned;
                break;
            }
            default:
                break;
            }
        }
    }

    // Fuse q|k|v per layer: rows [q | k | v]. Row-major, so fusion is a
    // concatenation of the three byte blocks; every dtype the checkpoint can
    // carry is fixed-width, so no element straddles a boundary.
    for (const auto &[layer, q] : q_bytes) {
        const auto itk = k_bytes.find(layer);
        const auto itv = v_bytes.find(layer);
        if (itk == k_bytes.end() || itv == v_bytes.end())
            return arrow::Status::Invalid(
                absl::StrFormat("layer %d has to_q but no to_k/to_v", layer));
        const std::vector<int64_t> &qs = q_shape[layer];
        if (qs.size() != 2 || qs[1] <= 0)
            return arrow::Status::Invalid("to_q must be a rank-2 [rows, cols]");
        const int64_t row_bytes = qs[1] * 2;   // BF16/FP16 element width
        if (q.size() % static_cast<size_t>(row_bytes) != 0 ||
            itk->second.size() % static_cast<size_t>(row_bytes) != 0 ||
            itv->second.size() % static_cast<size_t>(row_bytes) != 0)
            return arrow::Status::Invalid(
                absl::StrFormat("layer %d: projection byte sizes are not a "
                                "whole number of %d-byte rows",
                                layer, row_bytes));
        const int64_t total_rows =
            static_cast<int64_t>(q.size() / row_bytes +
                                 itk->second.size() / row_bytes +
                                 itv->second.size() / row_bytes);
        std::vector<uint8_t> fused;
        fused.reserve(q.size() + itk->second.size() + itv->second.size());
        fused.insert(fused.end(), q.begin(), q.end());
        fused.insert(fused.end(), itk->second.begin(), itk->second.end());
        fused.insert(fused.end(), itv->second.begin(), itv->second.end());

        if (quantize) {
            DenseNvfp4Record r;
            r.name = "self_attn.qkv_proj.weight";
            r.shape = {total_rows, qs[1]};
            r.dtype = "BF16";
            if (!gpu::quantize_tensor_gpu(fused.data(), total_rows * qs[1], "BF16",
                                          nullptr, r.shape, {}, r.packed,
                                          r.scales, r.global_scale))
                return arrow::Status::IOError(
                    "qkv quantization failed for layer ", std::to_string(layer));
            nvfp4_by_layer[layer].push_back(std::move(r));
        } else {
            TensorRecord r;
            r.name = "self_attn.qkv_proj.weight";
            r.shape = {total_rows, qs[1]};
            r.dtype = "BF16";
            r.data = std::move(fused);
            raw_by_layer[layer].push_back(std::move(r));
        }
        ++total_pinned;
    }

    if (!global_raw.empty()) {
        auto batch = PinnedSchema::MakeBatch(global_raw);
        if (!batch.ok()) return batch.status();
        ARROW_RETURN_NOT_OK(WriteBatch(batch, pinned_dir / "global.arrow"));
    }
    if (!global_nvfp4.empty()) {
        auto batch = DenseNvfp4Schema::MakeBatch(global_nvfp4);
        if (!batch.ok()) return batch.status();
        ARROW_RETURN_NOT_OK(
            WriteBatch(batch, pinned_dir / "global_nvfp4.arrow"));
    }
    for (auto &[layer, recs] : raw_by_layer) {
        auto batch = PinnedSchema::MakeBatch(recs);
        if (!batch.ok()) return batch.status();
        ARROW_RETURN_NOT_OK(
            WriteBatch(batch, pinned_dir / absl::StrCat("layer_", layer, ".arrow")));
    }
    for (auto &[layer, recs] : nvfp4_by_layer) {
        auto batch = DenseNvfp4Schema::MakeBatch(recs);
        if (!batch.ok()) return batch.status();
        ARROW_RETURN_NOT_OK(WriteBatch(
            batch, pinned_dir / absl::StrCat("layer_", layer, "_nvfp4.arrow")));
    }

    // Discarded towers: counted from their own headers, never guessed.
    deferred.vision_encoder += CountShardTensors(root / "vision_encoder");
    deferred.vae += CountShardTensors(root / "vae");

    top.total_pinned_tensors = total_pinned;

    {
        VramGeometry vg;
        vg.hidden_dim = top.hidden_size;
        vg.kv_dim = top.head_dim * top.num_key_value_heads;
        vg.num_attn_layers = top.num_layers;
        vg.context_length = ReadContextLength(
            (transformer_dir / "config.json").string());

        std::vector<VramTensorInfo> vram_inventory;
        for (const auto &shard : model.shards)
            for (const auto &t : shard.tensors)
                if (ClassifyCosmosTensor(t.name).kind != TensorKind::Unknown)
                    vram_inventory.push_back(
                        {t.name, t.numel(), t.byte_size()});

        // The estimate must describe the profile that was actually written: a
        // bf16 tree keeps every byte, an nvfp4 tree halves the linears. Asking
        // the nvfp4 predicate about a bf16 tree under-reports by ~2x, and the
        // governor lease is sized from this number.
        const VramTensorPolicy nvfp4_policy{
            +[](const std::string &n) {
                return CosmosTensorIsNvfp4(ClassifyCosmosTensor(n).kind);
            },
            nullptr, nullptr};
        const VramTensorPolicy raw_policy{
            +[](const std::string &) { return false; }, nullptr, nullptr};

        top.vram = EstimateVram(vram_inventory,
                                quantize ? nvfp4_policy : raw_policy, vg);
    }

    ARROW_RETURN_NOT_OK(WriteCosmosModelIndex(output_root, top, deferred));

    fs::path tok_path = root / "text_tokenizer" / "tokenizer.json";
    if (!fs::exists(tok_path)) tok_path = root / "tokenizer.json";
    if (!fs::exists(tok_path))
        return arrow::Status::Invalid("tokenizer.json not found in ",
                                      input_path);
    TokenizerSpecialPolicy tok_policy;
    tok_policy.pretokenizer = 7;   // tokenizer_kind 9 (MistralWordStream)
    tok_policy.bos_id = top.bos_id;
    tok_policy.eos_id = top.eos_id;
    tok_policy.pad_id = top.pad_id;
    ARROW_RETURN_NOT_OK(integrity::BuildAndVerifyTokenizer(
        tok_path.string(), pinned_dir,
        integrity::TokenizerSpecialIds{
            .bos_required = top.bos_id >= 0,
            .eos_required = true,
            .pad_required = top.pad_id >= 0},
        tok_policy));

    lsxcommon::log::info(absl::StrFormat(
        "cosmos conversion: %d pinned tensors, %d deferred "
        "(gen_pathway %d, vision_encoder %d, vae %d, time_embedder %d, "
        "action_head %d, sound %d)",
        total_pinned, deferred.Total(), deferred.gen_pathway,
        deferred.vision_encoder, deferred.vae, deferred.time_embedder,
        deferred.action_head, deferred.sound));
    return arrow::Status::OK();
}

arrow::Status LoadCosmosTopology(const std::string &index_path,
                                 CosmosTopology *out)
{
    if (out == nullptr) return arrow::Status::Invalid("null topology");
    JsonDoc doc(index_path);
    if (!doc.ok())
        return arrow::Status::Invalid("failed to parse ", index_path);
    auto &o = doc.obj();
    out->layout = doc.GetInt(o, "layout", 0);
    out->num_layers = doc.GetInt(o, "num_layers", 0);
    out->hidden_size = doc.GetInt(o, "hidden_size", 0);
    out->intermediate_size = doc.GetInt(o, "intermediate_size", 0);
    out->vocab_size = doc.GetInt(o, "vocab_size", 0);
    out->num_attention_heads = doc.GetInt(o, "num_attention_heads", 0);
    out->num_key_value_heads = doc.GetInt(o, "num_key_value_heads", 0);
    out->head_dim = doc.GetInt(o, "head_dim", 0);
    out->rope_theta = doc.GetDouble(o, "rope_theta", 0.0);
    out->rms_norm_eps = doc.GetDouble(o, "rms_norm_eps", 0.0);
    out->bos_id = doc.GetInt(o, "bos_id", -1);
    out->eos_id = doc.GetInt(o, "eos_id", -1);
    out->pad_id = doc.GetInt(o, "pad_id", -1);
    out->total_pinned_tensors = doc.GetInt(o, "total_pinned_tensors", 0);

    if (out->layout != 2)
        return arrow::Status::Invalid(
            absl::StrFormat("%s: layout %lld is not the schema this loader "
                            "reads (2)",
                            index_path, static_cast<long long>(out->layout)));
    if (out->hidden_size <= 0 || out->num_layers <= 0 || out->head_dim <= 0 ||
        out->num_attention_heads <= 0 || out->num_key_value_heads <= 0 ||
        out->intermediate_size <= 0 || out->vocab_size <= 0)
        return arrow::Status::Invalid(
            absl::StrFormat("%s: incomplete geometry", index_path));

    std::string verr;
    if (!ParseVramBlock(Slurp(index_path), out->vram, verr))
        return arrow::Status::Invalid(
            absl::StrFormat("%s: %s", index_path, verr.c_str()));
    return arrow::Status::OK();
}

arrow::Status RecomputeCosmosVram(const std::string &input_path,
                                  const std::string &output_root)
{
    const fs::path idx = fs::path(output_root) / "model.index.json";
    const std::string json = Slurp(idx);
    if (json.empty()) return arrow::Status::IOError("cannot open ", idx.string());

    CosmosTopology top;
    ARROW_RETURN_NOT_OK(ReadCosmosSourceConfig(input_path, &top));

    const fs::path transformer_dir = fs::path(input_path) / "transformer";
    auto model = scan_directory(transformer_dir.string());
    std::vector<VramTensorInfo> vram_inventory;
    for (const auto &shard : model.shards)
        for (const auto &t : shard.tensors)
            if (ClassifyCosmosTensor(t.name).kind != TensorKind::Unknown)
                vram_inventory.push_back({t.name, t.numel(), t.byte_size()});

    VramGeometry vg;
    vg.hidden_dim = top.hidden_size;
    vg.kv_dim = top.head_dim * top.num_key_value_heads;
    vg.num_attn_layers = top.num_layers;
    vg.context_length =
        ReadContextLength((transformer_dir / "config.json").string());

    const VramProfile profile = EstimateVram(
        vram_inventory,
        {+[](const std::string &) { return false; }, nullptr, nullptr}, vg);

    std::ofstream out(idx, std::ios::trunc);
    if (!out) return arrow::Status::IOError("cannot write ", idx.string());
    out << ReplaceVramBlock(json, profile);
    return arrow::Status::OK();
}

} // namespace cosmos
} // namespace lsxcommon

#include "lsxcommon/cosmos_dense_convert.h"

#include "lsxcommon/int8_quant.h"

#include "lsxcommon/converter.h"
#include "lsxcommon/cosmos_dense_constants.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include "nvfp4_scale.h"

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
    // The EDGES stay FP16 in every profile, including `nvfp4`.
    //
    // `embed_tokens` and the untied `lm_head` are the two tensors the decode
    // reads against the whole 131072-row vocabulary once per token, and 4-bit
    // rows there buy a fraction of a percent of a 1.07 GiB pair while putting
    // quantization error on the one plane whose output IS the answer. They are
    // also the exception every other NVFP4 family with a wide vocabulary makes
    // (phi-4, gemma-4, dory), and the loader's edge path is FP16-only, so
    // quantizing them here would produce a tree the loader cannot build a
    // vocabulary gather from at all.
    case TensorKind::Embed:
    case TensorKind::LmHead:
        return false;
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

std::string CosmosResidualRecordName(const std::string &base_name, int depth)
{
    if (depth <= 0) return base_name;
    return depth == 1 ? base_name + ".res"
                      : absl::StrCat(base_name, ".res", depth);
}

const char *CosmosResidualPlacementName(CosmosResidualPlacement p)
{
    switch (p) {
    case CosmosResidualPlacement::kNone: return "none";
    case CosmosResidualPlacement::kAttn: return "attn";
    case CosmosResidualPlacement::kMlp: return "mlp";
    case CosmosResidualPlacement::kAttnAndMlp: return "attn+mlp";
    }
    return "none";
}

bool CosmosResidualOn(CosmosResidualPlacement p, TensorKind kind)
{
    if (p == CosmosResidualPlacement::kNone) return false;
    // A plane on a tensor the base codec did not quantize would be a record the
    // loader accumulates against nothing, so eligibility is gated on the SAME
    // predicate the base plane uses.
    if (!CosmosTensorIsNvfp4(kind)) return false;
    const bool attn = kind == TensorKind::AttnQ || kind == TensorKind::AttnK ||
                      kind == TensorKind::AttnV || kind == TensorKind::AttnO;
    const bool mlp = kind == TensorKind::MlpUp || kind == TensorKind::MlpDown;
    switch (p) {
    case CosmosResidualPlacement::kAttn: return attn;
    case CosmosResidualPlacement::kMlp: return mlp;
    case CosmosResidualPlacement::kAttnAndMlp: return attn || mlp;
    case CosmosResidualPlacement::kNone: break;
    }
    return false;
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
                                    const DeferredCounts &deferred,
                                    const char *weights_codec,
                                    CosmosResidualPlacement residual,
                                    int residual_planes)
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
      // Which encoding the LINEAR planes hold. The edges and norms are FP16 in
      // both profiles, so this names the layer projections: "bf16" = passthrough
      // raw planes, "nvfp4" = 4-bit nibbles + per-16 E4M3 scales. A consumer
      // that re-derives the VRAM estimate (RecomputeCosmosVram) and the loader
      // both decide from the tree, but an artifact must also SAY what it is.
      << "  \"weights_codec\": \"" << weights_codec << "\",\n"
      << "  \"edges\": \"fp16\",\n"
      << "  \"residual\": \"" << CosmosResidualPlacementName(residual)
      << "\",\n"
      << "  \"residual_planes\": " << residual_planes << ",\n"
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

// The VRAM policy for one encoding. Both halves of the engine ask this: the
// converter about the tree it is writing, the re-estimate about the tree already
// on disk. Two hand-written copies is how the estimate came to describe an
// encoding the artifact did not hold (the raw policy applied to an nvfp4 tree
// under-reports by ~2x, and the governor lease is sized from it).
// The placement the CURRENT conversion pass is writing. A translation-unit
// static rather than a captured lambda because VramTensorPolicy holds plain
// function pointers (`bool(*)(const std::string&)`), and a conversion is one
// single-threaded pass — the same shape granite's LSX_GSW_RESIDUAL takes.
CosmosResidualPlacement g_residual = CosmosResidualPlacement::kNone;
int g_residual_planes = 0;

bool VramPlaneIsNvfp4(const std::string &name)
{
    return CosmosTensorIsNvfp4(ClassifyCosmosTensor(name).kind);
}

bool VramPlaneHasResidual(const std::string &name)
{
    // Depth 1 means one extra plane and EstimateVram doubles the tensor; a deeper
    // stack is priced from the DEPTH, not from this flag (see the estimate below).
    return g_residual_planes >= 1 &&
           CosmosResidualOn(g_residual, ClassifyCosmosTensor(name).kind);
}

// The VRAM policy for one encoding. Both halves of the engine ask this: the
// converter about the tree it is writing, the re-estimate about the tree already
// on disk. Two hand-written copies is how the estimate came to describe an
// encoding the artifact did not hold (the raw policy applied to an nvfp4 tree
// under-reports by ~2x, and the governor lease is sized from it).
VramTensorPolicy CosmosVramPolicy(bool nvfp4_planes,
                                  CosmosResidualPlacement residual,
                                  int residual_planes)
{
    g_residual = residual;
    g_residual_planes = residual_planes;
    if (!nvfp4_planes)
        return {+[](const std::string &) { return false; }, nullptr, nullptr};
    if (residual == CosmosResidualPlacement::kNone)
        return {+[](const std::string &n) { return VramPlaneIsNvfp4(n); },
                nullptr, nullptr, 0};
    VramTensorPolicy p{+[](const std::string &n) { return VramPlaneIsNvfp4(n); },
                       nullptr,
                       +[](const std::string &n) {
                           return VramPlaneHasResidual(n);
                       }};
    // The DEPTH is what turns "one extra record" into "N extra records": the
    // estimator multiplies by 1 + this.
    p.residual_planes = g_residual_planes > 0 ? g_residual_planes : 1;
    return p;
}

// The residual placement a converted tree DECLARES. Unlike the encoding (which a
// file listing answers), the placement is only in the index: an "attn" tree and
// an "attn+mlp" tree differ by which records exist, and re-deriving that from
// file contents would mean opening a layer batch per layer. Reading the field
// the converter wrote is the same act as trusting `weights_codec`.
CosmosResidualPlacement ReadResidualPlacement(const std::string &index_json)
{
    const std::string key = "\"residual\": \"";
    const auto pos = index_json.find(key);
    if (pos == std::string::npos) return CosmosResidualPlacement::kNone;
    const auto start = pos + key.size();
    const auto end = index_json.find('"', start);
    if (end == std::string::npos) return CosmosResidualPlacement::kNone;
    const std::string tag = index_json.substr(start, end - start);
    if (tag == "attn+mlp" || tag == "all")
        return CosmosResidualPlacement::kAttnAndMlp;
    if (tag == "attn") return CosmosResidualPlacement::kAttn;
    if (tag == "mlp") return CosmosResidualPlacement::kMlp;
    // "none" and anything unrecognised: an unknown tag must not silently double
    // an estimate, and the caller re-derives the encoding independently anyway.
    return CosmosResidualPlacement::kNone;
}

// How many residual planes a converted tree DECLARES. Like the placement, this is
// only in the index; a tree written before the field existed reads as 1 when it
// carries a residual at all (that was the only depth), and 0 otherwise.
int ReadResidualPlanes(const std::string &index_json)
{
    const std::string key = "\"residual_planes\": ";
    const auto pos = index_json.find(key);
    if (pos != std::string::npos)
        return std::atoi(index_json.c_str() + pos + key.size());
    return ReadResidualPlacement(index_json) == CosmosResidualPlacement::kNone
               ? 0
               : 1;
}

// Which encoding a converted tree holds, decided from the tree itself: a
// `layer_N_nvfp4.arrow` exists exactly when the layer LINEARS are 4-bit (the raw
// per-layer batch then carries only the two norms). The edges are FP16 in both
// profiles, so they are not a witness.
bool TreeHasNvfp4Planes(const fs::path &pinned_dir)
{
    std::error_code ec;
    if (!fs::exists(pinned_dir, ec)) return false;
    for (const auto &entry : fs::directory_iterator(pinned_dir, ec)) {
        const auto name = entry.path().filename().string();
        if (name.rfind("layer_", 0) == 0 &&
            name.find("_nvfp4.arrow") != std::string::npos)
            return true;
    }
    return false;
}

} // namespace


// Host decode of one stored NVFP4 record. The converter needs this to express a
// residual stack: plane k holds the error the planes BEFORE it still leave, so the
// writer has to know what it wrote. Deliberately independent of the CUDA decoder —
// it reads the same bytes the loader will (E2M1 nibbles x per-16 E4M3 scale x the
// record's own global scale), so a wrong global scale or a byte-order slip shows
// up here instead of hiding inside agreement.
bool DecodeDenseNvfp4Host(const std::vector<uint8_t> &packed,
                          const std::vector<uint8_t> &scales, float global_scale,
                          int64_t numel, std::vector<float> *out)
{
    static const float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    if (packed.size() < static_cast<size_t>((numel + 1) / 2)) return false;
    if (scales.size() < static_cast<size_t>((numel + 15) / 16)) return false;
    out->assign(static_cast<size_t>(numel), 0.f);
    for (int64_t i = 0; i < numel; ++i) {
        const uint8_t byte = packed[static_cast<size_t>(i >> 1)];
        const int nib = (i & 1) ? (byte >> 4) : (byte & 0x0F);
        const float mag = kMag[nib & 7] * ((nib & 8) ? -1.0f : 1.0f);
        const float scale =
            nvfp4::E4m3ToFloat(scales[static_cast<size_t>(i >> 4)]);
        (*out)[static_cast<size_t>(i)] = mag * scale * global_scale;
    }
    return true;
}

// Quantizes one projection into its base plane plus `planes` residual planes and
// appends every record, in depth order, to `out`.
//
// Each plane after the first is the residual of what the planes BEFORE it still
// leave unexplained: plane k holds `w - dequant(base + res + ... + res_{k-1})`.
// That is what makes the stack monotone — writing the same residual twice would
// reconstruct no better and is caught by the converter test.
arrow::Status QuantizeWithResiduals(const std::vector<uint8_t> &data,
                                    int64_t numel, const std::string &dtype,
                                    const std::vector<int64_t> &shape,
                                    const std::string &out_name, int planes,
                                    std::vector<DenseNvfp4Record> *out)
{
    DenseNvfp4Record base;
    base.name = out_name;
    base.shape = shape;
    base.dtype = dtype;
    if (!gpu::quantize_tensor_gpu(data.data(), numel, dtype, nullptr, shape, {},
                                  base.packed, base.scales, base.global_scale))
        return arrow::Status::IOError("quantization failed for ", out_name);

    // The plan: accumulate the decoded approximation so far, then ask the GPU
    // quantizer for the remaining error. `quantize_residual_tensor_gpu` takes the
    // SOURCE bytes and ONE base triple, so a depth above 1 needs the reconstruction
    // of the previous planes — expressed here by re-quantizing the residual of the
    // running sum, which is the same arithmetic the gemma/phi single-plane path
    // performs when its base happens to be exact.
    // `out` accumulates the WHOLE layer, so the base of THIS tensor is at the end
    // after the push — indexing [0] would decode a neighbour's plane.
    const size_t base_idx = out->size();
    out->push_back(std::move(base));
    if (planes <= 0) return arrow::Status::OK();
    if (planes > kMaxResidualPlanes)
        return arrow::Status::Invalid(
            absl::StrFormat("residual depth %d exceeds kMaxResidualPlanes (%d) "
                            "for %s",
                            planes, kMaxResidualPlanes, out_name.c_str()));

    // Reconstruction buffers: `approx` is base + every plane written so far.
    std::vector<float> approx;
    if (!DecodeDenseNvfp4Host((*out)[base_idx].packed, (*out)[base_idx].scales,
                              (*out)[base_idx].global_scale, numel, &approx))
        return arrow::Status::IOError("dequant of the base plane failed for ",
                                      out_name);

    std::vector<float> src(static_cast<size_t>(numel));
    if (dtype == "BF16") {
        const uint16_t *p16 = reinterpret_cast<const uint16_t *>(data.data());
        for (int64_t i = 0; i < numel; ++i) {
            const uint32_t bits = static_cast<uint32_t>(p16[i]) << 16;
            std::memcpy(&src[static_cast<size_t>(i)], &bits, sizeof(uint32_t));
        }
    } else if (dtype == "F32") {
        std::memcpy(src.data(), data.data(),
                    static_cast<size_t>(numel) * sizeof(float));
    } else {
        return arrow::Status::Invalid("residual source dtype '", dtype,
                                      "' is not supported for ", out_name);
    }

    for (int depth = 1; depth <= planes; ++depth) {
        // error = w - approx, quantized as a residual record.
        std::vector<float> err(static_cast<size_t>(numel));
        for (size_t i = 0; i < err.size(); ++i) err[i] = src[i] - approx[i];
        DenseNvfp4Record rr;
        rr.name = CosmosResidualRecordName(out_name, depth);
        rr.shape = shape;
        rr.dtype = "F32";
        if (!gpu::quantize_tensor_gpu(
                reinterpret_cast<const uint8_t *>(err.data()), numel, "F32",
                nullptr, shape, {}, rr.packed, rr.scales, rr.global_scale))
            return arrow::Status::IOError(
                "residual quantization failed for ", rr.name);
        std::vector<float> dq;
        if (!DecodeDenseNvfp4Host(rr.packed, rr.scales, rr.global_scale, numel,
                                  &dq))
            return arrow::Status::IOError("dequant failed for ", rr.name);
        for (size_t i = 0; i < approx.size(); ++i) approx[i] += dq[i];
        out->push_back(std::move(rr));
    }
    return arrow::Status::OK();
}

// ── Converter ──────────────────────────────────────────────────────────────

arrow::Status ConvertCosmosModel(const std::string &input_path,
                                 const std::string &output_root,
                                 lsxcommon::CodecProfile profile,
                                 const CosmosConvertOptions &opts)
{
    const bool quantize = lsxcommon::ProfileUsesNvfp4Weights(profile);
    // Third storage encoding: int8 codes + one F32 scale per output row. Only the
    // 2-D linear weights take it; embeddings (a vocabulary gather reads an FP16
    // plane) and norms stay in the checkpoint's dtype, exactly as the NVFP4 path
    // leaves them.
    const bool int8_weights = profile == lsxcommon::CodecProfile::kInt8W8A16;
    // A residual is a SECOND plane on top of an NVFP4 base: a bf16 tree has no
    // base to add it to, so the option is ignored rather than half-applied.
    const CosmosResidualPlacement residual =
        quantize ? opts.residual_plane : CosmosResidualPlacement::kNone;
    // Depth applies only where a placement exists: a depth with no placement is a
    // tree with no planes, and the index must say so rather than claim a stack.
    const int residual_planes =
        residual == CosmosResidualPlacement::kNone ? 0 : opts.residual_planes;
    if (residual_planes < 0 || residual_planes > kMaxResidualPlanes)
        return arrow::Status::Invalid(
            absl::StrFormat("residual_planes %d is outside 0..%d",
                            residual_planes, kMaxResidualPlanes));
    if (residual_planes > 0 && residual == CosmosResidualPlacement::kNone)
        return arrow::Status::Invalid(
            "residual_planes > 0 with residual_plane = none: the planes need a "
            "placement");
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

    ARROW_RETURN_NOT_OK(integrity::VerifyTensorDescriptors(transformer_dir, model));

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
    // ── Tokenizer, BEFORE the first write (design §6.2.2) ────────────────
    // This ran after the last write until 2026-12-03, so a missing or
    // malformed tokenizer left a complete weight tree on disk that nothing
    // could load. The helper creates the pinned dir, builds into it, and
    // removes it again on failure, so a refusal here costs nothing.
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
    ARROW_RETURN_NOT_OK(integrity::PrepareTokenizerBeforeWrite(
        tok_path.parent_path().string(), pinned_dir,
        integrity::TokenizerSpecialIds{
            .bos_required = top.bos_id >= 0,
            .eos_required = true,
            .pad_required = top.pad_id >= 0},
        tok_policy));

    if (!fs::exists(pinned_dir)) fs::create_directories(pinned_dir);

    // One place that turns a 2-D weight into the int8 plane pair, so the fused
    // qkv and the three single projections cannot disagree about the layout.
    auto push_int8_plane = [](const std::string &name,
                              const std::vector<uint8_t> &data, int64_t numel,
                              const std::string &dtype,
                              const std::vector<int64_t> &shape,
                              std::vector<TensorRecord> *out) -> arrow::Status {
        if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0)
            return arrow::Status::Invalid("int8 plane '", name,
                                          "' needs a 2-D weight");
        TensorRecord r;
        r.name = name;
        r.dtype = "I8";
        r.shape = shape;
        std::vector<uint8_t> scale_bytes;
        if (!lsxcommon::int8q::QuantizeWeightToPlane(data.data(), numel, dtype,
                                                     shape, r.data,
                                                     scale_bytes))
            return arrow::Status::IOError("int8 quantisation failed for ", name);
        TensorRecord srec;
        srec.name = name + ".scale";
        srec.dtype = "F32";
        srec.shape = {shape[0]};
        srec.data = std::move(scale_bytes);
        out->push_back(std::move(r));
        out->push_back(std::move(srec));
        return arrow::Status::OK();
    };

    std::vector<TensorRecord> global_raw;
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
    // The source dtype of the three projections. Fusion is a byte concatenation,
    // which is only sound when all three carry the same element width, and the
    // width must come from the DECLARED dtype rather than a hardcoded 2.
    absl::btree_map<int, std::string> q_dtype, k_dtype, v_dtype;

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
                q_dtype[p.layer] = t.dtype;
                break;
            case TensorKind::AttnK:
                k_bytes[p.layer] = std::move(data);
                k_dtype[p.layer] = t.dtype;
                break;
            case TensorKind::AttnV:
                v_bytes[p.layer] = std::move(data);
                v_dtype[p.layer] = t.dtype;
                break;
            case TensorKind::Embed:
            case TensorKind::LmHead: {
                // Raw in every profile: see CosmosTensorIsNvfp4. Quantizing an
                // edge here is not a precision preference, it is an artifact the
                // loader cannot upload (its vocabulary gather reads an FP16
                // plane) — so this branch has no NVFP4 path on purpose.
                global_raw.push_back(
                    TensorRecord{t.name, t.dtype, t.shape, std::move(data)});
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
                    const int planes =
                        CosmosResidualOn(residual, p.kind) ? residual_planes : 0;
                    ARROW_RETURN_NOT_OK(QuantizeWithResiduals(
                        data, t.numel(), t.dtype, t.shape, out_name, planes,
                        &nvfp4_by_layer[p.layer]));
                } else if (int8_weights && CosmosTensorIsNvfp4(p.kind)) {
                    ARROW_RETURN_NOT_OK(push_int8_plane(
                        out_name, data, t.numel(), t.dtype, t.shape,
                        &raw_by_layer[p.layer]));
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
        // Element width from the declared dtype, and all three must agree: rows
        // of q, k and v are concatenated as BYTES, so a mismatched width would
        // splice one row into another with no error anywhere.
        const std::string &qd = q_dtype[layer];
        const std::string &kd = k_dtype[layer];
        const std::string &vd = v_dtype[layer];
        if (kd != qd || vd != qd)
            return arrow::Status::Invalid(
                absl::StrFormat("layer %d: q/k/v dtypes disagree (%s/%s/%s); "
                                "the fused record is a byte concatenation and "
                                "cannot mix element widths",
                                layer, qd.c_str(), kd.c_str(), vd.c_str()));
        const int64_t elem = TensorDtypeBytes(qd);
        if (elem != 2)
            return arrow::Status::Invalid(
                absl::StrFormat("layer %d: q/k/v dtype '%s'; this ingest fuses "
                                "2-byte projections only (the loader widens "
                                "BF16 to FP16 at upload through "
                                "CvKind::kBf16ToHalf, so another 2-byte dtype "
                                "would be reinterpreted, and a wider one would "
                                "not fit the device handle)",
                                layer, qd.c_str()));
        const int64_t row_bytes = qs[1] * elem;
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
            // The fused record is a q|k|v CONCATENATION, so its residual planes
            // are quantized from the same concatenation: taken per projection and
            // then fused they would be indistinguishable here, and taken from a
            // re-split copy they could disagree with the base's rows.
            const int planes = CosmosResidualOn(residual, TensorKind::AttnQ)
                                   ? residual_planes
                                   : 0;
            const std::vector<int64_t> shape{total_rows, qs[1]};
            ARROW_RETURN_NOT_OK(QuantizeWithResiduals(
                fused, total_rows * qs[1], qd, shape,
                "self_attn.qkv_proj.weight", planes, &nvfp4_by_layer[layer]));
        } else if (int8_weights) {
            ARROW_RETURN_NOT_OK(push_int8_plane(
                "self_attn.qkv_proj.weight", fused, total_rows * qs[1], qd,
                {total_rows, qs[1]}, &raw_by_layer[layer]));
        } else {
            TensorRecord r;
            r.name = "self_attn.qkv_proj.weight";
            r.shape = {total_rows, qs[1]};
            r.dtype = qd;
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
        // bf16 tree keeps every byte (edges included), an nvfp4 tree halves the
        // layer linears and keeps the edges at FP16. Asking the nvfp4 predicate
        // about a bf16 tree under-reports by ~2x, and the governor lease is
        // sized from this number.
        top.vram =
            EstimateVram(vram_inventory,
                         CosmosVramPolicy(quantize, residual, residual_planes), vg);
    }

    ARROW_RETURN_NOT_OK(WriteCosmosModelIndex(
        output_root, top, deferred, lsxcommon::CodecProfileName(profile),
        residual, residual_planes));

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
        CosmosVramPolicy(TreeHasNvfp4Planes(fs::path(output_root) / "pinned"),
                         ReadResidualPlacement(json),
                         ReadResidualPlanes(json)),
        vg);

    std::ofstream out(idx, std::ios::trunc);
    if (!out) return arrow::Status::IOError("cannot write ", idx.string());
    out << ReplaceVramBlock(json, profile);
    return arrow::Status::OK();
}

} // namespace cosmos
} // namespace lsxcommon

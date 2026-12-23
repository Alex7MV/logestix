// Preflight: the gate a conversion runs before it reads a payload byte.
//
// The checks are ordered by cost and each one aborts before the next can spend
// more (design §6.1). The whole point is that a wrong checkpoint is refused in
// milliseconds: measured 2026-12-03, a Llama-shaped source handed to `--xing`
// was only caught by the family's geometry assertion, and a shard the index
// names but the disk lacks surfaced as "geometry mismatch: num_layers", which
// points the operator at the model instead of at the download.
#include "preflight.h"

#include "artifact_estimate.h"

#include "lsxcommon/qwen_moe_v4_convert.h"
#include "lsxcommon/safetensors.h"
#include "lsxstorage/artifact_writer.h"

#include "model_identity.h"
#include "model_manifest.h"

#include <absl/strings/str_cat.h>

#include <simdjson.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace lsxforge {

namespace {

void Refuse(PreflightPlan &plan, const std::string &code,
            const std::string &detail)
{
    plan.issues.push_back(
        {PreflightIssue::Severity::kRefusal, code, detail});
    plan.verdict = PreflightVerdict::kRefused;
}

void Warn(PreflightPlan &plan, const std::string &code,
          const std::string &detail)
{
    plan.issues.push_back(
        {PreflightIssue::Severity::kWarning, code, detail});
}

void Note(PreflightPlan &plan, const std::string &code,
          const std::string &detail)
{
    plan.issues.push_back(
        {PreflightIssue::Severity::kNote, code, detail});
}

// Free bytes on the filesystem that would receive `dir`, walking up to the
// nearest existing ancestor because the artifact directory usually does not
// exist yet. nullopt when even that cannot be asked (the space step then has no
// number to compare, which Task 5 turns into a refusal rather than a pass).
std::optional<uint64_t> FreeBytesAt(const std::string &dir,
                                   const PreflightEnv &env)
{
    // An injected probe wins: that is how the space gate is tested without a
    // full disk. Production passes no env and asks the storage layer, which is
    // the SAME implementation the writer consults — one answer to "how much room
    // is there", so the two can never disagree.
    if (env.free_bytes_at) return env.free_bytes_at(dir);
    return lsx::storage::FreeBytesNear(dir);
}

// ── Step 4: config.json ─────────────────────────────────────────────────────
//
// One read answers four questions, which is why they are one step and not four.
struct ConfigFacts {
    bool present = false;
    bool parsed = false;
    std::string model_type;  // config's own spelling
    std::string arch;        // architectures[0]
    bool has_model_type = false;
    bool has_arch = false;
};

ConfigFacts ReadConfig(const fs::path &dir)
{
    ConfigFacts facts;
    std::error_code ec;
    fs::path path = dir / "config.json";
    if (!fs::is_regular_file(path, ec)) {
        // Mistral's consolidated checkpoints ship params.json (no config.json);
        // it is the config document for that layout and carries no model_type /
        // architectures, so the source-class check stays a declared-vs-undeclared
        // comparison.
        path = dir / "params.json";
        if (!fs::is_regular_file(path, ec)) {
            // ZONOS3's native layout keeps its config beside the LM weights.
            path = dir / "lm" / "zonos3" / "params.json";
            if (!fs::is_regular_file(path, ec)) return facts;
        }
    }
    facts.present = true;

    std::ifstream in(path, std::ios::binary);
    if (!in) return facts;
    std::string json((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    if (json.empty()) return facts;

    // DOM, not on-demand: a config truncated after a complete value must be
    // rejected rather than half-read, and a config is small enough that the
    // extra pass is free (same reason ParseTensorInfos uses DOM).
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    if (parser.parse(simdjson::padded_string(json)).get(root) !=
        simdjson::SUCCESS)
        return facts;
    simdjson::dom::object obj;
    if (root.get_object().get(obj) != simdjson::SUCCESS) return facts;
    facts.parsed = true;

    std::string_view sv;
    if (obj["model_type"].get_string().get(sv) == simdjson::SUCCESS) {
        facts.model_type = std::string(sv);
        facts.has_model_type = true;
    }
    simdjson::dom::array archs;
    if (obj["architectures"].get_array().get(archs) == simdjson::SUCCESS) {
        for (auto a : archs) {
            if (a.get_string().get(sv) == simdjson::SUCCESS) {
                facts.arch = std::string(sv);
                facts.has_arch = true;
                break;
            }
        }
    }
    return facts;
}

// ── Step 5: tokenizer ───────────────────────────────────────────────────────
//
// Three source shapes exist in this tree and the converter picks by what it
// finds beside the weights, not by tokenizer_kind (measured 2026-12-03:
// kimi-k2.7-code declares tokenizer_kind 0 and ships only tiktoken.model; alice
// and xing ship only tokenizer.model). So the check is "one of the three is
// present AND is not obvious garbage", in the same order the builders resolve.
enum class TokenizerShape { kJson, kSentencePiece, kTikToken, kTekken };

const char *ShapeName(TokenizerShape s)
{
    switch (s) {
    case TokenizerShape::kJson: return "tokenizer.json";
    case TokenizerShape::kSentencePiece: return "tokenizer.model";
    case TokenizerShape::kTikToken: return "tiktoken.model";
    case TokenizerShape::kTekken: return "tekken.json";
    }
    return "tokenizer";
}

std::optional<TokenizerShape> FindTokenizer(const fs::path &dir, fs::path *out)
{
    std::error_code ec;
    // A checkpoint may keep its byte-level BPE in a subdirectory rather than at
    // the root. `tokenizer-compat/` is not a guess: it is the SAME constant the
    // family's converter reads (kQwen4TokenizerSubdir), so the gate and the
    // converter cannot look in different places. Searching it BEFORE the root
    // matters for Qwen4-35B-A3B, whose root carries a `tiktoken.model`
    // reference encoder that is not the tokenizer this engine reads.
    for (const fs::path &base :
         {dir / lsxcommon::qwen_moe_v4::kQwen4TokenizerSubdir, dir}) {
        for (const auto &[name, shape] :
             std::vector<std::pair<const char *, TokenizerShape>>{
                 {"tokenizer.json", TokenizerShape::kJson},
                 {"tiktoken.model", TokenizerShape::kTikToken},
                 {"tokenizer.model", TokenizerShape::kSentencePiece},
                 {"tekken.json", TokenizerShape::kTekken}}) {
            const fs::path p = base / name;
            if (fs::is_regular_file(p, ec)) {
                *out = p;
                return shape;
            }
        }
    }
    // ZONOS3 names its SuperBPE file in params.json rather than at the root.
    const fs::path zparams = dir / "lm" / "zonos3" / "params.json";
    if (fs::is_regular_file(zparams, ec)) {
        std::ifstream in(zparams, std::ios::binary);
        const std::string json((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        if (parser.parse(simdjson::padded_string(json)).get(root) ==
            simdjson::SUCCESS) {
            std::string_view rel;
            if (root["model"]["text_tokenizer_spec"]["path"]
                    .get_string().get(rel) == simdjson::SUCCESS) {
                const fs::path p = zparams.parent_path() / std::string(rel);
                if (fs::is_regular_file(p, ec)) {
                    *out = p;
                    return TokenizerShape::kJson;
                }
            }
        }
    }
    return std::nullopt;
}

// A minimal protobuf varint reader, used only to ask "is the first tag of this
// file a SentencePiece field?". This is a shape check, not a validator: the
// builder still owns the real parse. It exists because a zero-byte or
// text-substituted tokenizer.model is the failure the gate is for, and an
// existence check alone could never report `tokenizer-unparseable`.
bool LooksLikeSentencePiece(const fs::path &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    unsigned char first[2] = {0, 0};
    in.read(reinterpret_cast<char *>(first), 2);
    if (in.gcount() < 1) return false;  // empty file: no pieces at all
    uint64_t tag = first[0];
    if (first[0] & 0x80) {
        if (in.gcount() < 2) return false;
        if (first[1] & 0x80) return false;  // 3+ byte tag on a real file
        tag = (first[0] & 0x7f) | (static_cast<uint64_t>(first[1]) << 7);
    }
    const uint32_t field = static_cast<uint32_t>(tag >> 3);
    const uint32_t wire = static_cast<uint32_t>(tag & 7);
    // 1 = pieces (length-delimited), 2 = trainer_spec (length-delimited). Those
    // are the only fields a SentencePiece model may start with.
    return (field == 1 || field == 2) && wire == 2;
}

// "base64 id" per line, per the tiktoken ranks format the Kimi bridge parses.
// First non-empty line only: the gate's question is "is this file the format",
// and one well-formed line answers it without reading 2.7 MB.
bool LooksLikeTikToken(const fs::path &path)
{
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const auto sp = line.find(' ');
        if (sp == std::string::npos || sp == 0) return false;
        if (sp + 1 >= line.size()) return false;
        for (std::size_t i = sp + 1; i < line.size(); ++i)
            if (line[i] < '0' || line[i] > '9') return false;
        return true;
    }
    return false;  // no lines at all
}

bool LooksLikeTekken(const fs::path &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string json((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    if (json.empty()) return false;
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    if (parser.parse(simdjson::padded_string(json)).get(root) !=
        simdjson::SUCCESS)
        return false;
    simdjson::dom::object obj;
    if (root.get_object().get(obj) != simdjson::SUCCESS) return false;
    simdjson::dom::array vocab;
    if (obj["vocab"].get_array().get(vocab) != simdjson::SUCCESS) return false;
    return vocab.size() > 0;
}

bool LooksLikeTokenizerJson(const fs::path &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string json((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    if (json.empty()) return false;
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    if (parser.parse(simdjson::padded_string(json)).get(root) !=
        simdjson::SUCCESS)
        return false;
    simdjson::dom::object obj;
    if (root.get_object().get(obj) != simdjson::SUCCESS) return false;
    // Every builder in this tree starts at `model`; a document without one is a
    // config, not a tokenizer (and the builders' first refusal says exactly
    // "tokenizer: no model object").
    simdjson::dom::object model;
    return obj["model"].get_object().get(model) == simdjson::SUCCESS;
}

// ── Step 7: shard inventory ─────────────────────────────────────────────────

struct ShardFile {
    std::string name;  // as the index spells it (may contain a subdirectory)
    int64_t bytes = 0;
};

// The index's weight_map values, deduplicated in first-seen order. Empty when
// the file is absent, unparseable, or carries no weight_map.
std::vector<std::string> IndexShards(const fs::path &dir, bool *parsed)
{
    std::vector<std::string> names;
    *parsed = false;
    std::error_code ec;
    const fs::path index = dir / "model.safetensors.index.json";
    if (!fs::is_regular_file(index, ec)) return names;

    std::ifstream in(index);
    if (!in) return names;
    std::string json((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    if (json.empty()) return names;

    simdjson::dom::parser parser;
    simdjson::dom::element root;
    if (parser.parse(simdjson::padded_string(json)).get(root) !=
        simdjson::SUCCESS)
        return names;
    simdjson::dom::object obj;
    if (root.get_object().get(obj) != simdjson::SUCCESS) return names;
    simdjson::dom::object weight_map;
    if (obj["weight_map"].get_object().get(weight_map) != simdjson::SUCCESS)
        return names;

    for (auto field : weight_map) {
        std::string_view shard;
        if (field.value.get_string().get(shard) != simdjson::SUCCESS) continue;
        const std::string name(shard);
        if (std::find(names.begin(), names.end(), name) == names.end())
            names.push_back(name);
    }
    *parsed = true;
    return names;
}

// Total bytes of the files under `dir` (metadata only: the space gate needs a
// size, not a digest). Used for the appeal number described at the space step.
uint64_t TreeBytes(const fs::path &dir)
{
    uint64_t total = 0;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end;
         it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const auto size = it->file_size(ec);
        if (!ec) total += static_cast<uint64_t>(size);
    }
    return total;
}

std::vector<std::string> ShardsOnDisk(const fs::path &dir)
{
    std::vector<std::string> names;
    std::error_code ec;
    for (const auto &entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() != ".safetensors") continue;
        names.push_back(entry.path().filename().string());
    }
    if (names.empty()) {
        // ZONOS3's native layout keeps the single shard beside params.json.
        const fs::path nested = dir / "lm" / "zonos3";
        if (fs::is_regular_file(nested / "model.safetensors", ec))
            names.push_back("lm/zonos3/model.safetensors");
    }
    std::sort(names.begin(), names.end());
    return names;
}

} // namespace

// The row's own recorded `artifact.tree_bytes` for one profile, 0 when the
// profile was never built. The registry emits it precisely so a first conversion
// can appeal to what the model already weighed instead of being refused for the
// want of a directory that does not exist yet.
uint64_t RecordedTreeBytes(const std::string &model_type,
                           const std::string &profile)
{
    if (model_type.empty() || profile.empty()) return 0;
    for (std::size_t i = 0; i < lsxmanifest::kProfileTreeCount; ++i) {
        const auto &row = lsxmanifest::kProfileTrees[i];
        if (row.model_type == nullptr || row.profile == nullptr) continue;
        if (model_type == row.model_type && profile == row.profile)
            return row.tree_bytes;
    }
    return 0;
}

bool PreflightApplies(Pipeline pipeline)
{
    // The side paths do not convert a checkpoint. `--tokenizer` builds one file
    // inside the SOURCE tree, the two repacks and the DeepSeek NVFP4 repack read
    // a CONVERTED tree, `--vram-recompute` rewrites an index, and generation /
    // the version banner read nothing at all. A config/shard/tokenizer gate
    // would refuse work that has none of those inputs.
    switch (pipeline) {
    case Pipeline::kVersion:
    case Pipeline::kGenerate:
    case Pipeline::kTokenizer:
    case Pipeline::kVramRecompute:
    case Pipeline::kRepackShared:
    case Pipeline::kRepackRouted:
    case Pipeline::kDeepseekNvfp4:
    case Pipeline::kError:
        return false;
    default:
        return true;
    }
}

PreflightPlan RunPreflight(const PreflightRequest &req,
                           const PreflightEnv &env)
{
    PreflightPlan plan;
    plan.profile = CodecProfileName(ResolveCodecProfile(req.codec));
    plan.source_dir = req.input;
    plan.target_dir = req.output;

    // ── 1. Dispatch is unambiguous ─────────────────────────────────────────
    // ResolvePipeline already refuses "no family flag" and "two families"; this
    // is the same verdict restated at the gate, so a caller that builds a
    // PreflightRequest by hand cannot skip it. The label is assigned after the
    // check because kError has no CLI spelling (PipelineLabel returns a
    // placeholder for it).
    if (req.pipeline == Pipeline::kError) {
        // The registry knows this model's own flag, so the refusal names the
        // command the operator can retype instead of sending them to a document
        // they are already reading.
        const auto row = ModelIdentityFor(req.input);
        const std::string flag =
            row.has_value() && !row->forge_flag.empty()
                ? absl::StrCat("pass ", row->forge_flag, " (this row's flag)")
                : std::string("pass the model's forge flag (see docs/MODELS.md)");
        Refuse(plan, "no-family-flag",
               absl::StrCat("no conversion pipeline selected for '", req.input,
                            "': ", flag, " or --generic"));
        return plan;
    }

    plan.pipeline = PipelineLabel(req.pipeline);
    if (!PreflightApplies(req.pipeline)) return plan;  // nothing to gate

    // ── 2. Manifest row ────────────────────────────────────────────────────
    const std::optional<ModelIdentity> identity = ModelIdentityFor(req.input);
    if (!identity.has_value() && !req.allow_unregistered) {
        Refuse(plan, "no-manifest-row",
               absl::StrCat("'", req.input,
                            "' is not a model in the manifest "
                            "(models/<org>/<model>.json): every convertible "
                            "model needs a row, because only the registry "
                            "knows where its artifact belongs. Pass "
                            "--allow-unregistered for a scratch conversion."));
        return plan;
    }

    std::string declared_type = req.declared_type;
    std::string declared_arch = req.declared_arch;
    if (identity.has_value()) {
        plan.model_type = identity->model_type;
        plan.family = identity->family;
        declared_type = identity->source_class_type;
        declared_arch = identity->source_class_arch;
    } else {
        plan.model_type = fs::path(req.input).filename().string();
        plan.family = plan.model_type;
    }

    // ── 3. Profile is implementable ────────────────────────────────────────
    const std::string profile_refusal = ProfileRefusal(req.pipeline, req.codec);
    if (!profile_refusal.empty()) {
        Refuse(plan, "profile-not-implementable", profile_refusal);
        return plan;
    }

    const fs::path src(req.input);

    // ── 4. config.json: present, parseable, the right class ────────────────
    const ConfigFacts config = ReadConfig(src);
    if (!config.present) {
        Refuse(plan, "config-missing",
               absl::StrCat(src.string(),
                            "/config.json is required: the checkpoint's class "
                            "cannot be checked without it"));
        return plan;
    }
    if (!config.parsed) {
        Refuse(plan, "config-unparseable",
               absl::StrCat(src.string(), "/config.json is not a JSON object"));
        return plan;
    }
    if (!declared_type.empty() || !declared_arch.empty()) {
        // "present but not the shape the row declares" is a different problem
        // from "the class is wrong", so it gets its own code: the first is a
        // damaged/incomplete config, the second is the wrong checkpoint.
        if (!declared_type.empty() && !config.has_model_type) {
            Refuse(plan, "config-unparseable",
                   absl::StrCat("config.json carries no model_type string, so "
                                "the row's declared class '",
                                declared_type, "' cannot be checked"));
            return plan;
        }
        if (!declared_arch.empty() && !config.has_arch) {
            Refuse(plan, "config-unparseable",
                   absl::StrCat("config.json carries no architectures[0], so "
                                "the row's declared class '",
                                declared_arch, "' cannot be checked"));
            return plan;
        }
        std::string differences;
        if (!declared_type.empty() && config.model_type != declared_type)
            differences = absl::StrCat(differences, " model_type '",
                                       config.model_type, "' != declared '",
                                       declared_type, "';");
        if (!declared_arch.empty() && config.arch != declared_arch)
            differences = absl::StrCat(differences, " architectures[0] '",
                                       config.arch, "' != declared '",
                                       declared_arch, "';");
        if (!differences.empty()) {
            Refuse(plan, "source-class-mismatch",
                   absl::StrCat("the checkpoint at '", src.string(),
                                "' is not the class the manifest row declares:",
                                differences,
                                " this is a different model, not a different "
                                "size"));
            return plan;
        }
    } else {
        Warn(plan, "source-class-undeclared",
             absl::StrCat("no source_class declared for '", plan.model_type,
                          "': the checkpoint's class was NOT checked against "
                          "config.json"));
    }

    // ── 5. Tokenizer ───────────────────────────────────────────────────────
    fs::path tokenizer_path;
    const auto tokenizer_shape = FindTokenizer(src, &tokenizer_path);
    if (!tokenizer_shape.has_value()) {
        Refuse(plan, "tokenizer-missing",
               absl::StrCat("no tokenizer.json, tiktoken.model, "
                            "tokenizer.model or tekken.json in '",
                            src.string(),
                            "': a conversion that reaches this point would "
                            "write weights it cannot then tokenize"));
        return plan;
    }
    {
        const char *name = ShapeName(*tokenizer_shape);
        const bool ok = *tokenizer_shape == TokenizerShape::kJson
                            ? LooksLikeTokenizerJson(tokenizer_path)
                        : *tokenizer_shape == TokenizerShape::kTikToken
                            ? LooksLikeTikToken(tokenizer_path)
                        : *tokenizer_shape == TokenizerShape::kTekken
                            ? LooksLikeTekken(tokenizer_path)
                            : LooksLikeSentencePiece(tokenizer_path);
        if (!ok) {
            Refuse(plan, "tokenizer-unparseable",
                   absl::StrCat(tokenizer_path.string(),
                                " is present but is not a ", name,
                                " this tree can read"));
            return plan;
        }
    }

    // ── 6. Shard inventory ─────────────────────────────────────────────────
    bool index_parsed = false;
    std::vector<std::string> declared = IndexShards(src, &index_parsed);
    if (!declared.empty() && !index_parsed) declared.clear();  // defensive
    if (declared.empty()) {
        if (fs::is_regular_file(src / "model.safetensors.index.json")) {
            if (!index_parsed)
                Warn(plan, "shard-index-unparseable",
                     absl::StrCat(src.string(),
                                  "/model.safetensors.index.json does not "
                                  "parse; falling back to listing "
                                  "*.safetensors, as the converter does"));
        }
        declared = ShardsOnDisk(src);
        if (declared.empty()) {
            Refuse(plan, "source-has-no-shards",
                   absl::StrCat("'", src.string(),
                                "' holds no *.safetensors file: there is "
                                "nothing to convert"));
            return plan;
        }
    } else {
        // A shard the index names but the disk lacks is the measured failure
        // this check exists for, so every one of them is reported, not just the
        // first: the operator is fixing a download.
        for (const auto &name : declared) {
            const fs::path path = src / name;
            std::error_code ec;
            if (!fs::is_regular_file(path, ec))
                Refuse(plan, "shard-declared-absent",
                       absl::StrCat("the index names '", name,
                                    "' but it is not in '", src.string(), "'"));
        }
        if (plan.verdict == PreflightVerdict::kRefused) return plan;

        // A stray shard is a NOTE, not a warning: the index is what the
        // converter reads (`scan_directory` honours it), so the file is ignored
        // either way, and three rows in this tree ship `mtp.safetensors` on
        // purpose (inkling's MTP head). A warning that fires on every plan for a
        // legitimate checkpoint is how operators learn to ignore warnings.
        std::vector<std::string> on_disk = ShardsOnDisk(src);
        std::vector<std::string> strays;
        for (const auto &name : on_disk) {
            if (std::find(declared.begin(), declared.end(), name) ==
                declared.end())
                strays.push_back(name);
        }
        if (!strays.empty()) {
            std::string joined;
            for (const auto &name : strays) {
                if (!joined.empty()) joined += ", ";
                joined += name;
            }
            Note(plan, "shard-stray",
                 absl::StrCat(strays.size(), " shard file(s) on disk are not "
                              "named by the index (", joined,
                              "); the converter reads the index, so they are "
                              "ignored"));
        }
    }

    // Headers only from here: read_safetensors_file parses the 8-byte length and
    // the JSON header, never a payload (design §6.1). It is the same reader the
    // converters use, so "readable header" means exactly what it means there.
    for (const auto &name : declared) {
        const auto shard =
            lsxcommon::read_safetensors_file((src / name).string());
        if (shard.tensors.empty()) {
            Refuse(plan, "shard-header-unreadable",
                   absl::StrCat("'", name,
                                "' has no readable safetensors header"));
            continue;
        }
        plan.source_bytes +=
            static_cast<uint64_t>(std::max<int64_t>(0, shard.file_size));
    }
    if (plan.verdict == PreflightVerdict::kRefused) return plan;

    // ── 7. Target directory state ──────────────────────────────────────────
    const fs::path target(req.output);
    std::error_code ec;
    plan.target_exists = false;
    if (fs::is_directory(target, ec)) {
        fs::directory_iterator it(target, ec);
        if (!ec) plan.target_exists = it != fs::directory_iterator();
    }
    plan.target_holds_artifact =
        fs::is_regular_file(target / "artifact.fb", ec);
    if (plan.target_holds_artifact && !req.force) {
        Refuse(plan, "target-holds-artifact",
               absl::StrCat("'", target.string(),
                            "' already holds a published artifact.fb; "
                            "overwriting it must be explicit (--force). A "
                            "re-conversion after a converter fix is the "
                            "expected use."));
        return plan;
    }
    if (plan.target_exists && !plan.target_holds_artifact) {
        // A killed run leaves exactly this. Re-running over it is the repair,
        // never a refusal.
        Warn(plan, "target-not-empty",
             absl::StrCat("'", target.string(),
                          "' already holds files but no artifact.fb: the "
                          "converter will write into it (a previous run that "
                          "did not finish leaves this shape)"));
    }

    // ── 8. Space ───────────────────────────────────────────────────────────
    // Last, because it is the only check that needs the whole shard inventory:
    // the estimate is source_bytes × the measured worst-case ratio for this
    // profile. Never a constant — an 8 GiB constant cannot refuse any real
    // artifact on this host (they run 4.7 GiB to 1.0× the source).
    const ArtifactEstimate estimate = EstimateArtifactBytes(
        plan.source_bytes, req.codec, PipelineKeepsFp8(req.pipeline));
    plan.artifact_estimate = estimate.bytes;
    const auto free_bytes = FreeBytesAt(req.output, env);
    if (free_bytes.has_value()) {
        plan.free_bytes = *free_bytes;
    } else {
        // A gate that silently passes because it could not read a number is the
        // failure mode this step exists to prevent, so it says so out loud.
        Warn(plan, "space-unknown",
             absl::StrCat("cannot determine the free space under '", req.output,
                          "': the size estimate was NOT checked against disk"));
    }

    // The appeal a conservative estimate gets is the model's OWN measured tree,
    // from two sources in this order:
    //   1. the tree sitting at the target — for a store conversion that is this
    //      profile's published artifact, and it is fresher than a recorded figure
    //      that nothing re-checks (docs/OPEN_TASKS.md I3). Only when the target
    //      holds an ARTIFACT: a half-written tree from a killed run is not
    //      evidence of what a complete one weighs.
    //   2. the row's recorded `artifact.tree_bytes` for this profile. This is the
    //      source the design names, and it is the one that matters on a FIRST
    //      conversion: measured 2026-12-03, nemotron-ultra-550b-a55b records
    //      291 GiB while the conservative estimate is 650 GiB against ~580 free.
    //      Reading only the target refused a conversion the registry itself says
    //      fits, and `--force` — the flag an operator would reach for — did not
    //      waive the space step at all.
    if (plan.target_holds_artifact)
        plan.measured_tree = TreeBytes(target);
    else
        plan.measured_tree = RecordedTreeBytes(plan.model_type, plan.profile);

    if (free_bytes.has_value()) {
        switch (DecideSpace(plan.free_bytes, estimate, plan.measured_tree)) {
        case SpaceVerdict::kOk:
            break;
        case SpaceVerdict::kWarnConservative:
            Warn(plan, "space-conservative",
                 absl::StrCat("the conservative estimate of ",
                              plan.artifact_estimate, " bytes (",
                              estimate.basis, " ratio ", estimate.ratio,
                              ") does not fit in the ", plan.free_bytes,
                              " free, but this profile's own tree weighed ",
                              plan.measured_tree, " and did"));
            break;
        case SpaceVerdict::kRefuse:
            if (req.force) {
                // --force waives the target's state; a shortfall is the same
                // kind of fact ("this target is not pristine") and the operator
                // asked for the run anyway. It is still printed: a waiver that
                // left no trace would be the silent pass this step prevents.
                Warn(plan, "space-forced",
                     absl::StrCat("this artifact is estimated at ",
                                  plan.artifact_estimate, " bytes (",
                                  estimate.basis, " ratio ", estimate.ratio,
                                  ") but only ", plan.free_bytes,
                                  " are free; continuing because --force was "
                                  "given. The conversion can still run out of "
                                  "space part-way."));
                break;
            }
            Refuse(plan, "not-enough-space",
                   absl::StrCat("this artifact is estimated at ",
                                plan.artifact_estimate, " bytes (", estimate.basis,
                                " ratio ", estimate.ratio,
                                ", +5% headroom) but only ", plan.free_bytes,
                                " are free under the target's filesystem; pass "
                                "--force to run anyway"));
            break;
        }
    }

    return plan;
}

} // namespace lsxforge

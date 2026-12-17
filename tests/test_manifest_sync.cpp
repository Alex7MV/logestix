// Model manifest sync guard (host-only, label fast).
//
// `models/<org>/<model>.json` is the single source of truth for the model
// registry, and every other representation is generated from it. This test is
// the machine that keeps that true:
//
//   1. the COMPILED table (model_manifest.h) equals the generator's own
//      projection of the manifests - one JSON implementation, two views. A
//      difference means a stale build tree or a wrong emitter.
//   2. the COMMITTED docs (docs/MODELS.md) are byte-identical to a fresh
//      regeneration (`--check`), so nobody can hand-edit the catalogue.
//   3. every tests/test_*.{cpp,cu} file is claimed by a manifest (or is a
//      declared infrastructure test). This is the check that a model's tests
//      cannot silently stop running: Review Focus #1 of the migration plan.
//
// A mutated manifest MUST fail here - see the plan's Task 10 negative test.
#include "lsxstorage/roots.h"

#include <catch2/catch_test_macros.hpp>

#include <absl/strings/str_cat.h>
#include <absl/strings/str_split.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include <lsxstorage/roots.h>

#include "test_manifest_query_root.h"

#include <lsxcommon/model.h>
#include <lsxcommon/model_factory.h>

#include "model_manifest.h"

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif
#ifndef LSX_PYTHON3
#define LSX_PYTHON3 "python3"
#endif
#ifndef LSX_GENERATED_DIR
#define LSX_GENERATED_DIR ""
#endif

namespace {

namespace fs = std::filesystem;

const fs::path kRoot(LSX_SOURCE_DIR);

// Runs the generator with `args` and returns (exit_code, stdout_text).
// Output goes through a temp file: std::system cannot capture a pipe portably
// (this test also has to build under MSVC).
std::pair<int, std::string> RunGenerator(const std::string &args)
{
    const fs::path out =
        fs::temp_directory_path() / "lsx_manifest_projection.txt";
    std::error_code ec;
    fs::remove(out, ec);
    const std::string cmd = absl::StrCat("\"", LSX_PYTHON3, "\" \"",
                                         (kRoot / "tools" / "gen_model_manifest.py").string(),
                                         "\" --root \"", kRoot.string(), "\" ",
                                         args, " > \"", out.string(), "\"");
    const int rc = std::system(cmd.c_str());
    std::ifstream in(out);
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    return {rc, text};
}

std::vector<std::string> Lines(const std::string &text)
{
    std::vector<std::string> out;
    for (absl::string_view line : absl::StrSplit(text, '\n'))
        if (!line.empty()) out.emplace_back(line);
    return out;
}

std::string RowKey(const lsxmanifest::ModelRow &r)
{
    return absl::StrCat(r.model_type, "\t", r.family, "\t",
                        r.variant ? r.variant : "", "\t", r.model_class, "\t",
                        r.verification_class, "\t",
                        r.model_header, "\t", r.passport, "\t", r.ns, "\t",
                        r.format_tag, "\t", r.vault_org, "\t", r.vault_dir,
                        "\t", r.vault_profile, "\t", r.vault_env,
                        "\t", r.tokenizer_kind, "\t",
                        r.tool_roundtrip ? 1 : 0, "\t",
                        r.auto_path_determinism ? 1 : 0, "\t",
                        r.cooperative_cancel ? 1 : 0, "\t",
                        r.selfcheck_frame_prompt ? 1 : 0, "\t",
                        r.selfcheck_max_gen, "\t",
                        r.selfcheck_bit_exact ? 1 : 0, "\t",
                        r.convert_residual_plane ? 1 : 0, "\t",
                        r.source_class_type ? r.source_class_type : "", "\t",
                        r.source_class_arch ? r.source_class_arch : "", "\t",
                        r.forge_flag ? r.forge_flag : "");
}

std::string Escaped(const std::string &s)
{
    std::string out;
    for (char c : s)
    {
        if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

} // namespace

TEST_CASE("manifest sync: generated table matches the manifests",
          "[manifest][fast]")
{
    REQUIRE(lsxmanifest::kModelCount > 0);   // a tree with no manifests is a bug
    const auto [rc, text] = RunGenerator("--print-model-rows");
    INFO("generator exit " << rc);
    REQUIRE(rc == 0);

    std::vector<std::string> generated = Lines(text);
    REQUIRE(generated.size() == lsxmanifest::kModelCount);

    std::vector<std::string> compiled;
    compiled.reserve(lsxmanifest::kModelCount);
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i)
    {
        const auto &row = lsxmanifest::kModels[i];
        compiled.push_back(RowKey(row));
        // The compiled table must be sorted by model_type so that a diff of the
        // two lists points at the model, not at an arbitrary permutation.
        if (i > 0)
            CHECK(std::string(lsxmanifest::kModels[i - 1].model_type) <
                  std::string(row.model_type));
    }

    for (std::size_t i = 0; i < compiled.size(); ++i)
    {
        INFO("model row " << i << ": compiled='" << Escaped(compiled[i])
                          << "' generated='" << Escaped(generated[i]) << "'");
        REQUIRE(compiled[i] == generated[i]);
    }

    // Every target row must belong to a declared model and name its stage.
    for (std::size_t i = 0; i < lsxmanifest::kTargetCount; ++i)
    {
        const auto &t = lsxmanifest::kTargets[i];
        INFO("target " << t.target << " of " << t.model_type);
        bool known = false;
        for (std::size_t m = 0; m < lsxmanifest::kModelCount; ++m)
            if (std::string(lsxmanifest::kModels[m].model_type) == t.model_type)
                known = true;
        REQUIRE(known);
        REQUIRE(t.stage != nullptr);
        REQUIRE(t.label != nullptr);
    }
}

TEST_CASE("manifest sync: --check reports no drift", "[manifest][fast]")
{
    // --check: the committed catalogue is current. --strict: every test file is
    // owned. Both together are the state a release must be in.
    const auto [rc, _unused] = RunGenerator("--check --strict");
    INFO("regenerate docs/MODELS.md with: tools/gen_model_manifest.py --docs "
         "docs/MODELS.md --root .");
    REQUIRE(rc == 0);
}

TEST_CASE("manifest sync: the factory registers every manifest row",
          "[manifest][fast]")
{
    // The registry TU used to be a hand-maintained list of 35 Register<T>() calls
    // plus 3 vault-normalized aliases. A model added to the manifests but not to
    // that list "does not exist" at runtime while every guard stays green, so the
    // list is generated and this case proves it reaches every row.
    lsxcommon::EnsureModelRegistry();
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i)
    {
        const auto &row = lsxmanifest::kModels[i];
        lsxcommon::ModelInitConfig cfg;
        cfg.model_type = row.model_type;
        cfg.model_path = "/nonexistent";   // construction must not need weights
        INFO("model_type " << row.model_type);
        REQUIRE(lsxcommon::LsxModelFactory::Create(cfg) != nullptr);
    }

    // Aliases resolve to the same class (that is their whole purpose).
    const char *alias = std::getenv("LSX_TEST_ALIAS_PROBE");
    if (alias)
    {
        lsxcommon::ModelInitConfig cfg;
        cfg.model_type = alias;
        cfg.model_path = "/nonexistent";
        REQUIRE(lsxcommon::LsxModelFactory::Create(cfg) != nullptr);
    }
}

TEST_CASE("manifest sync: no unclaimed model test file", "[manifest][fast]")
{
    // Every tests/test_*.{cpp,cu} is either claimed by a manifest stage (or is
    // the second TU of a claimed target) or is a frozen infrastructure test.
    // A model test that no manifest names would silently stop running when the
    // ctest registration moves to the manifest: Review Focus #1.
    const auto [rc, text] = RunGenerator("--print-non-model-tests");
    INFO("generator exit " << rc);
    REQUIRE(rc == 0);
    const auto lines = Lines(text);
    const std::set<std::string> allowed(lines.begin(), lines.end());
    REQUIRE(allowed.size() > 100);

    std::vector<std::string> offenders;
    std::size_t seen = 0;
    for (const auto &entry : fs::directory_iterator(kRoot / "tests"))
    {
        if (!entry.is_regular_file()) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind("test_", 0) != 0) continue;
        const auto ext = entry.path().extension().string();
        if (ext != ".cpp" && ext != ".cu") continue;
        ++seen;
        if (!allowed.count(entry.path().stem().string())) offenders.push_back(name);
    }
    INFO("scanned " << seen << " test files");
    REQUIRE(seen > 100);   // a directory scan that finds nothing proves nothing

    std::string report;
    for (const auto &n : offenders)
        report += "unclaimed model test file (add it to a manifest stage, or to "
                  "the generator's NON_MODEL_TESTS): " + n + "\n";
    INFO(report);
    REQUIRE(offenders.empty());
}

TEST_CASE("manifest sync: every forge_flag is a flag the binary SENDS work to",
          "[manifest][fast]")
{
    // Measured 2026-12-03: models/ai-sage/GigaChat4-708B-A41B.json declared
    // "--gigachat4-708b" while the binary's flag is "--gigachat4_708b";
    // `lsxforge --gigachat4-708b` exits 1 with "Unknown command line flag",
    // so the flag documented in docs/MODELS.md was a command nobody could run.
    const auto [rc, out] = RunGenerator("--list-forge-flags");
    INFO("generator exit " << rc);
    REQUIRE(rc == 0);

    // Every line is "<model_type>\t<flag>". Each flag must appear in the
    // binary's own ABSL_FLAG(bool, ...) declarations.
    const fs::path forge_src = kRoot / "apps" / "lsxforge" / "src";
    std::string declared;
    for (const auto &e : fs::directory_iterator(forge_src))
        if (e.path().extension() == ".cpp") {
            std::ifstream in(e.path());
            declared += std::string((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
        }

    int checked = 0;
    for (const auto &line : Lines(out)) {
        const std::vector<std::string> parts =
            absl::StrSplit(line, '\t');
        REQUIRE(parts.size() == 2);
        const std::string flag = parts[1];
        INFO(line);
        CHECK(flag.rfind("--", 0) == 0);
        // ABSL_FLAG(bool, gigachat4_708b, ...) is spelled without the dashes.
        CHECK(declared.find("ABSL_FLAG(bool, " + flag.substr(2)) !=
              std::string::npos);
        ++checked;
    }
    CHECK(checked >= 50);

    // The SAME fact through the compiled table, because the text scan above
    // cannot see wiring: a flag can be a real ABSL_FLAG and still never reach the
    // selector (the row's documented command then exits "no family flag" while
    // every text check passes). The generator refuses that at configure time; this
    // asserts the emitted column carries the flag so a refusal can name it.
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i)
    {
        const auto &row = lsxmanifest::kModels[i];
        INFO("model " << row.model_type);
        REQUIRE(row.forge_flag != nullptr);
        CHECK(std::string(row.forge_flag).rfind("--", 0) == 0);
        // And the binary really declares it: the name after `--` appears as an
        // ABSL_FLAG(bool, <name>, ...) in the source the generator scanned.
        CHECK(declared.find(std::string("ABSL_FLAG(bool, ") +
                            (row.forge_flag + 2) + ",") != std::string::npos);
    }

    // Declaring a flag is not wiring it. A flag can be a real ABSL_FLAG and never
    // reach the selector, in which case the row's documented command exits "no
    // family flag" while every text check passes — the --gigachat4-708b defect in
    // its second form. The generator refuses that at configure time (it reads the
    // same cli.cpp the compiler compiles, and requires the flag to be in the
    // kFamilies table or in an `if (flags.<name>) return {Pipeline::...}` line);
    // this asserts the check is live rather than describing itself.
    const auto [vrc, vout] = RunGenerator("--validate-forge-flags");
    INFO(vout);
    CHECK(vrc == 0);
    CHECK(vout.find("nothing was converted") == std::string::npos);
}

// ── Store layout: a row must name a place that exists ─────────────────────
//
// The store is ORG-NESTED (`<source root>/<org>/<model>`), the way Hugging Face
// lays a download out, and the artifact store mirrors it
// (`<artifact root>/<org>/<model>/<profile>`). A row that carried only a bare
// directory name resolved to `<root>/phi-4`, a path that has never existed:
// every real-weight gate then SKIPped for a reason ("model.index.json is not
// there") that named the symptom and hid the cause.
//
// This asserts the two halves the registry owes the gates: the SOURCE path is
// real, and `ModelRoot()` names the ARTIFACT (which is what every gate driver
// can actually load), not the checkpoint.
namespace {

bool HoldsCheckpoint(const std::filesystem::path &dir)
{
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return false;
    for (const auto &e : std::filesystem::directory_iterator(dir, ec)) {
        if (!e.is_regular_file()) continue;
        const std::string n = e.path().filename().string();
        if (n == "config.json" || n == "params.json") return true;
        if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0)
            return true;
    }
    return false;
}

struct SourceStoreAudit {
    int present = 0;      // directory exists and holds a checkpoint
    int placeholders = 0; // directory exists but has no checkpoint payload
    int absent = 0;       // directory is not on this (possibly sliced) store
};

// An edge/CI box holds a slice of the source vault. Directory absence is a
// property of the store, not of the registry row, so it is COUNTED rather than
// failed. Present rows are still checked in full, and the caller must require
// at least one of them or the walk is vacuous.
template <typename Rows>
SourceStoreAudit AuditSourceStore(const fs::path &source_root,
                                  const Rows &rows)
{
    SourceStoreAudit audit;
    for (const auto &row : rows) {
        const fs::path dir =
            source_root / row.vault_org / row.vault_dir;
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) {
            ++audit.absent;
            continue;
        }
        if (!HoldsCheckpoint(dir)) {
            ++audit.placeholders;
            continue;
        }
        ++audit.present;
    }
    return audit;
}

}  // namespace

TEST_CASE("manifest sync: every row names its org and its artifact profile",
          "[manifest][fast]")
{
    // Non-vacuity first: the table must be big enough for the loop to mean
    // something, and every row must carry a usable identity.
    REQUIRE(lsxmanifest::kModelCount > 40);
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i)
    {
        const auto &row = lsxmanifest::kModels[i];
        INFO("model " << row.model_type);
        REQUIRE(row.vault_org != nullptr);
        REQUIRE(std::string(row.vault_org).find('/') == std::string::npos);
        REQUIRE(std::string(row.vault_dir) != "");
        REQUIRE(row.vault_profile != nullptr);
        REQUIRE(std::string(row.vault_profile) != "");
    }
}

TEST_CASE("manifest sync: a partial source store is a slice, not a failure",
          "[manifest][fast]")
{
    const fs::path root =
        fs::temp_directory_path() / "lsx_manifest_partial_source_audit";
    std::error_code ec;
    fs::remove_all(root, ec);
    const auto &row0 = lsxmanifest::kModels[0];
    const fs::path present = root / row0.vault_org / row0.vault_dir;
    fs::create_directories(present);
    std::ofstream(present / "config.json") << "{}";

    const SourceStoreAudit audit =
        AuditSourceStore(root, lsxmanifest::kModels);
    CHECK(audit.present == 1);
    CHECK(audit.placeholders == 0);
    CHECK(audit.absent == static_cast<int>(lsxmanifest::kModelCount - 1));

    fs::remove_all(root, ec);
}

TEST_CASE("manifest sync: the source path a row names holds its checkpoint",
          "[manifest][fast]")
{
    // Only rows whose weights are on this box can be checked; a row whose
    // directory is an empty placeholder is a download gap, not a manifest bug.
    const std::optional<std::filesystem::path> configured =
        lsx::storage::SourceRoot();
    if (!configured)
        SKIP("LSX_SOURCE_ROOT is not set — there is no checkpoint store to "
             "resolve against, and it has no default");
    const std::filesystem::path source_root = *configured;
    std::error_code ec;
    if (!std::filesystem::is_directory(source_root, ec))
        SKIP("source store not present: " << source_root.string());

    const SourceStoreAudit audit =
        AuditSourceStore(source_root, lsxmanifest::kModels);
    INFO("rows with weights on disk: " << audit.present
                                       << ", empty placeholders: "
                                       << audit.placeholders
                                       << ", absent from this store slice: "
                                       << audit.absent);
    // A green run that checked nothing would prove nothing. Absent rows are
    // allowed (an edge box holds a slice), but a store with no real checkpoint
    // at all is not a green run.
    REQUIRE(audit.present > 0);
}

TEST_CASE("manifest sync: a `built` row with no tree is a WARN, not a pass "
          "and not a failure",
          "[manifest][fast]")
{
    // `--check-store` had ONE bucket, so it was red for a missing manifest row
    // and green for a row whose 900 GB tree had been deleted. The three-way
    // report separates the two, and this case pins the C++ view to it so the
    // Python classification cannot drift from the C++ one: a row claiming
    // `built` whose artifact directory is absent while its source is present is
    // RECLAIMED (a warning), and the same row with neither tree is an
    // unfalsifiable claim (a failure).
    //
    // The generator is the only side that can answer it (it reads `profiles`),
    // so the case runs the generator's self-test, which constructs exactly those
    // two rows on a synthetic store.
    const auto [rc, out] = RunGenerator("--store-self-test");
    INFO("store self-test output:\n" << out);
    CHECK(rc == 0);
    CHECK(out.find("store-check behaviours proven") != std::string::npos);

    // And it must be the THREE-WAY report: the self-test names all of them, so a
    // regression that collapses the buckets again shows up here as a missing
    // case rather than as a silently shorter list. The expectation is
    // "every case the self-test lists passed", not a hard-coded denominator: a
    // pinned count only tests that nobody added a case.
    CHECK(out.find("error: store self-test") == std::string::npos);
    {
        // "<passed>/<total> store-check behaviours proven": a green run must
        // have proven every case it lists, and a real number of them.
        const auto slash = out.find('/');
        REQUIRE(slash != std::string::npos);
        const auto space = out.find(' ', slash);
        REQUIRE(space != std::string::npos);
        const int passed =
            std::stoi(out.substr(out.find_last_of(' ', slash) + 1,
                                 slash - out.find_last_of(' ', slash) - 1));
        const int total = std::stoi(out.substr(slash + 1, space - slash - 1));
        CHECK(passed == total);
        CHECK(passed >= 20);
    }
}

TEST_CASE("manifest sync: ModelRoot resolves the ARTIFACT, not the checkpoint",
          "[manifest][fast]")
{
    // The gates load converted trees; `model.index.json` and `artifact.fb` live
    // in the artifact store and never in a Hugging Face download. A ModelRoot
    // that answers with the source directory makes every real-weight target
    // SKIP by default and work only when an operator exports
    // LSX_TEST_<MODEL>_ROOT by hand — which is how every measured verdict in
    // docs/SELFCHECK_MATRIX.md was obtained, i.e. the registry described a path
    // nobody used.
    const std::optional<std::filesystem::path> root = lsx::storage::ArtifactRoot();
    if (!root) SKIP("LSX_ARTIFACT_ROOT is unset — there is no artifact store to "
                    "resolve against, and inventing a default is the bug");
    const std::filesystem::path artifact_root = *root;
    int checked = 0;
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i)
    {
        const auto &row = lsxmanifest::kModels[i];
        const std::filesystem::path want =
            artifact_root / row.vault_org / row.vault_dir / row.vault_profile;
        std::error_code ec;
        if (!std::filesystem::exists(want / "artifact.fb", ec)) continue;

        // The env override still wins (an operator may point at a tree
        // anywhere), so the default path is what is under test here.
        const std::filesystem::path got = manifest_query::ModelRoot(row);
        INFO("model " << row.model_type << ": ModelRoot='" << got.string()
                      << "', artifact='" << want.string() << "'");
        CHECK(got == want);
        CHECK(std::filesystem::exists(got / "artifact.fb", ec));
        ++checked;
    }
    INFO("rows with an artifact on disk: " << checked);
    // The two bootstrap artifacts must be covered, or this case is vacuous.
    REQUIRE(checked >= 2);
}

TEST_CASE("manifest sync: ModelRoot without an artifact still names the "
          "artifact path",
          "[manifest][fast]")
{
    // For a row with no artifact, answering with the SOURCE directory makes the
    // gate's SKIP message name a file the checkpoint never holds ("no
    // model.index.json"), which reads as a broken conversion instead of "not
    // converted yet". The path must point where the artifact WOULD be.
    const std::optional<std::filesystem::path> root = lsx::storage::ArtifactRoot();
    if (!root) SKIP("LSX_ARTIFACT_ROOT is unset — there is no artifact store to "
                    "resolve against, and inventing a default is the bug");
    const std::filesystem::path artifact_root = *root;
    int checked = 0;
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i)
    {
        const auto &row = lsxmanifest::kModels[i];
        const std::filesystem::path want =
            artifact_root / row.vault_org / row.vault_dir / row.vault_profile;
        std::error_code ec;
        if (std::filesystem::exists(want / "artifact.fb", ec)) continue;
        const std::filesystem::path got = manifest_query::ModelRoot(row);
        INFO("model " << row.model_type << ": ModelRoot='" << got.string() << "'");
        CHECK(got == want);
        ++checked;
        if (checked >= 5) break;   // one honest sample is enough
    }
    INFO("rows without an artifact checked: " << checked);
    REQUIRE(checked > 0);
}

// ── The catalogue must describe the STORE, not a bare directory name ──────
//
// `docs/MODELS.md` is the only per-model page a reader gets, and it said
// "- vault `phi-4`". Nobody can find that: the checkpoint is
// `<source root>/microsoft/phi-4` and the artifact is
// `<artifact root>/microsoft/phi-4/nvfp4`. A catalogue that omits the org and
// the profile sends the reader to a path no `ls` shows, which is how the
// registry came to describe a layout the store had already stopped using.
TEST_CASE("manifest sync: the catalogue names each row's store path",
          "[manifest][fast]")
{
    const std::filesystem::path docs =
        std::filesystem::path(LSX_SOURCE_DIR) / "docs" / "MODELS.md";
    std::ifstream in(docs);
    REQUIRE(in.good());
    const std::string text((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());

    // Every row must appear with its qualified store path: org/model, and the
    // artifact profile. Checked for all rows rather than a sample, because the
    // one row a sample skips is the row that regresses.
    std::vector<std::string> missing;
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i)
    {
        const auto &row = lsxmanifest::kModels[i];
        const std::string want =
            std::string(row.vault_org) + "/" + row.vault_dir;
        if (text.find(want) == std::string::npos)
            missing.push_back(std::string(row.model_type) + ": " + want);
    }
    std::string joined;
    for (const auto &m : missing) joined += "  " + m + "\n";
    INFO("rows whose qualified store path is absent from docs/MODELS.md:\n"
         << joined);
    CHECK(missing.empty());

    // And the profile ON THE ROW, so "is this the nvfp4 tree or a bf16 one?"
    // is answerable from the model's own section rather than by guessing. A
    // document that mentioned the profile once for all 47 rows would pass a
    // weaker check and help nobody.
    std::vector<std::string> no_profile;
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i)
    {
        const auto &row = lsxmanifest::kModels[i];
        const std::string prefix = "- store `" + std::string(row.vault_org) +
                                   "/" + row.vault_dir + "`";
        const std::size_t at = text.find(prefix);
        if (at == std::string::npos) continue;   // reported by the check above
        const std::size_t eol = text.find('\n', at);
        const std::string line = text.substr(at, eol - at);
        if (line.find(std::string("`") + row.vault_profile + "`") ==
            std::string::npos)
            no_profile.push_back(std::string(row.model_type) + ": " + line);
    }
    std::string joined_profile;
    for (const auto &m : no_profile) joined_profile += "  " + m + "\n";
    INFO("rows whose store line omits the profile:\n" << joined_profile);
    CHECK(no_profile.empty());
}

// ── The compiled table must carry the profile the registry declares ───────
//
// `profiles` is the registry's answer to "what does this model hold, and how was
// each variant measured". If the block never reaches the compiled table, every
// guard and gate driver reads a registry that knows one profile per model while
// the manifests describe several — and the manifest becomes documentation.
TEST_CASE("manifest sync: the compiled row carries the preferred profile",
          "[manifest][fast]")
{
    // Non-vacuity: the table must be the real registry.
    REQUIRE(lsxmanifest::kModelCount > 40);
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i)
    {
        const auto &row = lsxmanifest::kModels[i];
        INFO("model " << row.model_type);
        REQUIRE(row.vault_profile != nullptr);
        REQUIRE(std::string(row.vault_profile) != "");
        // The profile a gate looks for must be a profile the store can hold,
        // i.e. it names a directory level, never a path or an empty string.
        const std::string profile = row.vault_profile;
        CHECK(profile.find('/') == std::string::npos);
    }

    // And the bootstrap artifacts must agree with their manifests: the profile
    // directory on disk IS the row's preferred profile.
    const auto *phi = manifest_query::FindModel("phi-4");
    REQUIRE(phi != nullptr);
    CHECK(std::string(phi->vault_profile) == "nvfp4");
    CHECK(std::string(phi->vault_org) == "microsoft");

    // qwen3.5-9b is asserted by PROPERTY, not by a literal: its preferred
    // profile became `int8-w8a16` when that profile was re-converted and gated on
    // a Jetson Orin NX (sm_87) — the board it actually ships for — while phi-4's
    // stayed `nvfp4` on the 5090. A literal here would make "which profile does
    // this model prefer" a fact about the test instead of about the registry.
    const auto *qwen = manifest_query::FindModel("qwen3.5-9b");
    REQUIRE(qwen != nullptr);
    const std::string qwen_profile = qwen->vault_profile;
    CHECK(qwen_profile.find('/') == std::string::npos);
    CHECK(qwen_profile != "");
    CHECK(std::string(qwen->vault_org) == "Qwen");
    // ... and it must be one the manifest declares, i.e. a profile the store can
    // hold. `manifest_query` is the generated table; the profile string is the
    // one the gates will look for.
    const auto qwen_targets =
        manifest_query::TargetsOf("qwen3.5-9b", "selfcheck");
    REQUIRE_FALSE(qwen_targets.empty());
}

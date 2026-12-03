// Preflight: the checks that run before any payload byte is read.
//
// Every case builds its own tree, because a preflight that has only ever seen a
// good checkpoint has not been shown to refuse anything: the failures below are
// the measured ones (a foreign class passing as far as geometry, a declared
// shard missing from disk surfacing as "geometry mismatch", a published
// artifact silently overwritten).
#include <catch2/catch_test_macros.hpp>

#include <absl/strings/str_cat.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

#include "artifact_estimate.h"
#include "preflight.h"

namespace fs = std::filesystem;
using lsxforge::PreflightIssue;
using lsxforge::PreflightPlan;
using lsxforge::PreflightRequest;
using lsxforge::PreflightVerdict;
using lsxforge::RunPreflight;

namespace {

struct Tree {
    fs::path dir;
    explicit Tree(const std::string &name) {
        dir = fs::temp_directory_path() / ("lsx_pf_" + name);
        fs::remove_all(dir);
        fs::create_directories(dir);
    }
    ~Tree() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    fs::path src() const { return dir / "src"; }
    fs::path out() const { return dir / "out"; }
};

bool HasCode(const PreflightPlan &p, const std::string &code) {
    for (const auto &i : p.issues)
        if (i.severity == PreflightIssue::Severity::kRefusal && i.code == code)
            return true;
    return false;
}

bool HasWarning(const PreflightPlan &p, const std::string &code) {
    for (const auto &i : p.issues)
        if (i.severity == PreflightIssue::Severity::kWarning && i.code == code)
            return true;
    return false;
}

// A minimal, VALID safetensors shard: 8-byte length prefix, 8-byte-aligned JSON
// header, raw payload. The padding matters — read_safetensors_file rejects a
// header whose length prefix disagrees with the file, and the suite's shared
// fixture pads for the same reason.
void write_min_shard(const fs::path &path, const std::string &name)
{
    std::string header = absl::StrCat(
        R"({"__metadata__":{},")", name,
        R"(":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})");
    header.resize((header.size() + 7) / 8 * 8, ' ');
    const uint64_t hlen = header.size();
    std::ofstream f(path, std::ios::binary);
    REQUIRE(f.is_open());
    for (int i = 0; i < 8; ++i)
        f.put(static_cast<char>((hlen >> (8 * i)) & 0xff));
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    const float one = 1.0f;
    f.write(reinterpret_cast<const char *>(&one), sizeof(one));
}

// The tokenizer the preflight parses (structure only, no build). A real
// checkpoint's tokenizer.json is 13 MB; the check is "a document with a model
// object", so the fixture is as small as that contract allows.
void write_min_tokenizer(const fs::path &dir)
{
    std::ofstream(dir / "tokenizer.json")
        << R"({"model":{"type":"BPE","vocab":{},"merges":[]}})";
}

void write_min_config(const fs::path &dir, const std::string &model_type,
                      const std::string &arch)
{
    std::ofstream(dir / "config.json")
        << absl::StrCat(R"({"model_type":")", model_type,
                        R"(","architectures":[")", arch,
                        R"("],"hidden_size":64,"num_hidden_layers":2,)"
                        R"("vocab_size":128})");
}

// A source tree the preflight accepts: config, tokenizer, one shard. The
// fixtures below then remove or spoil exactly one of those.
void write_good_source(const fs::path &dir)
{
    fs::create_directories(dir);
    write_min_config(dir, "llama", "LlamaForCausalLM");
    write_min_tokenizer(dir);
    write_min_shard(dir / "model.safetensors", "model.embed_tokens.weight");
}

} // namespace

TEST_CASE("preflight: a checkpoint of a foreign class is refused",
          "[lsxforge][preflight]")
{
    Tree t("foreign_class");
    fs::create_directories(t.src());
    std::ofstream(t.src() / "config.json")
        << R"({"model_type":"llama","architectures":["LlamaForCausalLM"],)"
           R"("hidden_size":64,"num_hidden_layers":2,"vocab_size":128})";

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.pipeline = lsxforge::Pipeline::kXing;
    req.codec = lsxforge::CodecProfile::kDefault;
    req.allow_unregistered = true;  // no manifest row for a temp tree
    req.declared_type = "xing4_0";  // what the row declares
    req.declared_arch = "Xing4_0ForCausalLM";

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kRefused);
    CHECK(HasCode(plan, "source-class-mismatch"));
}

TEST_CASE("preflight: a config that does not parse is named as a config problem",
          "[lsxforge][preflight]")
{
    Tree t("config_bad");
    fs::create_directories(t.src());
    std::ofstream(t.src() / "config.json") << "{ not json";
    write_min_tokenizer(t.src());
    write_min_shard(t.src() / "model.safetensors", "t.a");

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;
    req.allow_unregistered = true;

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kRefused);
    CHECK(HasCode(plan, "config-unparseable"));
}

TEST_CASE("preflight: a shard the index names but the disk lacks is refused "
          "as a missing shard, not as a geometry error",
          "[lsxforge][preflight]")
{
    // Measured 2026-12-03: today this surfaces as
    // "geometry mismatch: num_layers: config=4 ...", which sends the operator
    // looking at the model instead of at the download.
    Tree t("shard_missing");
    fs::create_directories(t.src());
    std::ofstream(t.src() / "config.json")
        << R"({"model_type":"llama","architectures":["LlamaForCausalLM"],)"
           R"("hidden_size":64,"num_hidden_layers":4,"vocab_size":128})";
    write_min_tokenizer(t.src());
    std::ofstream(t.src() / "model.safetensors.index.json")
        << R"({"weight_map":{)"
           R"("a":"a.safetensors","b":"b.safetensors","c":"c.safetensors"}})";
    write_min_shard(t.src() / "a.safetensors", "t.a");
    write_min_shard(t.src() / "c.safetensors", "t.c");
    // b.safetensors is absent on purpose.

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.pipeline = lsxforge::Pipeline::kGeneric;
    req.generic = true;
    req.allow_unregistered = true;

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kRefused);
    CHECK(HasCode(plan, "shard-declared-absent"));
    // The refusal must name the shard, not just the class of problem.
    bool names_b = false;
    for (const auto &i : plan.issues)
        if (i.code == "shard-declared-absent" &&
            i.detail.find("b.safetensors") != std::string::npos)
            names_b = true;
    CHECK(names_b);
}

TEST_CASE("preflight: a shard the index does not name is a warning",
          "[lsxforge][preflight]")
{
    // A stray shard is the residue of an interrupted download. It is worth
    // saying out loud, but it is not a reason to refuse a tree whose declared
    // shards are all present and readable.
    Tree t("shard_stray");
    write_good_source(t.src());
    std::ofstream(t.src() / "model.safetensors.index.json")
        << R"({"weight_map":{"t.a":"model.safetensors"}})";
    write_min_shard(t.src() / "extra.safetensors", "t.extra");

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;
    req.allow_unregistered = true;

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kOk);
    CHECK(HasWarning(plan, "shard-stray"));
}

TEST_CASE("preflight: a source with no tokenizer is refused before the shards",
          "[lsxforge][preflight]")
{
    // 31 converters build the tokenizer AFTER their last write (measured
    // 2026-12-03), so this is the failure that leaves a full weight tree with no
    // way to load it.
    Tree t("no_tokenizer");
    fs::create_directories(t.src());
    write_min_config(t.src(), "llama", "LlamaForCausalLM");
    write_min_shard(t.src() / "model.safetensors", "t.a");

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;
    req.allow_unregistered = true;

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kRefused);
    CHECK(HasCode(plan, "tokenizer-missing"));
}

TEST_CASE("preflight: an existing published artifact needs --force",
          "[lsxforge][preflight]")
{
    Tree t("target_artifact");
    write_good_source(t.src());
    fs::create_directories(t.out());
    std::ofstream(t.out() / "artifact.fb") << "not really";

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;
    req.allow_unregistered = true;

    CHECK(HasCode(RunPreflight(req), "target-holds-artifact"));
    req.force = true;
    const auto forced = RunPreflight(req);
    CHECK_FALSE(HasCode(forced, "target-holds-artifact"));
    // --force waives the target's state and nothing else: the rest of the
    // preflight still has to pass for the run to be admitted.
    CHECK(forced.verdict == PreflightVerdict::kOk);
}

TEST_CASE("preflight: a half-written target is reported but admitted",
          "[lsxforge][preflight]")
{
    // A killed run leaves a tree with no artifact.fb. Re-running over it is the
    // normal repair, so this can never be a refusal.
    Tree t("target_partial");
    write_good_source(t.src());
    fs::create_directories(t.out() / "pinned");
    std::ofstream(t.out() / "pinned" / "nvfp4.planes") << "half";

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;
    req.allow_unregistered = true;

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kOk);
    CHECK(HasWarning(plan, "target-not-empty"));
    CHECK(plan.target_exists);
    CHECK_FALSE(plan.target_holds_artifact);
}

TEST_CASE("preflight: a plan reports the estimate and the free space",
          "[lsxforge][preflight]")
{
    Tree t("plan_ok");
    write_good_source(t.src());

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;
    req.allow_unregistered = true;

    const auto plan = RunPreflight(req);
    REQUIRE(plan.verdict == PreflightVerdict::kOk);
    CHECK(plan.source_bytes > 0);
    // The estimate is the measured worst-case ratio for the profile, applied to
    // the header-summed source bytes. The fixture's shard is 4 payload bytes, so
    // the only thing worth pinning is that it is derived rather than a constant
    // (see the estimator's own case below for the numbers).
    CHECK(plan.artifact_estimate > 0);
    CHECK(plan.free_bytes > 0);
    CHECK(plan.pipeline == "generic");
    CHECK(plan.profile == "nvfp4");
    CHECK(plan.source_dir == t.src().string());
    CHECK(plan.target_dir == t.out().string());
    CHECK_FALSE(plan.target_exists);
}

TEST_CASE("preflight: a refused plan never reports a success estimate",
          "[lsxforge][preflight]")
{
    // The expensive fields are filled by the checks that survive; a refusal at
    // the class check must not leave a plausible-looking plan behind.
    Tree t("refused_early");
    fs::create_directories(t.src());
    std::ofstream(t.src() / "config.json")
        << R"({"model_type":"llama","architectures":["LlamaForCausalLM"]})";

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;
    req.allow_unregistered = true;
    req.declared_type = "qwen3_5";

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kRefused);
    CHECK(plan.source_bytes == 0);
    CHECK(plan.free_bytes == 0);
}

TEST_CASE("preflight: a checkpoint with no manifest row needs "
          "--allow-unregistered",
          "[lsxforge][preflight]")
{
    Tree t("no_row");
    write_good_source(t.src());

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kRefused);
    CHECK(HasCode(plan, "no-manifest-row"));

    req.allow_unregistered = true;
    CHECK(RunPreflight(req).verdict == PreflightVerdict::kOk);
}

TEST_CASE("preflight: an undeclared source class is a warning, not a pass",
          "[lsxforge][preflight]")
{
    // "The row does not say" and "the checkpoint matches what the row says" must
    // not look alike: the first is a gap in the registry.
    Tree t("undeclared");
    write_good_source(t.src());

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;
    req.allow_unregistered = true;

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kOk);
    CHECK(HasWarning(plan, "source-class-undeclared"));
}

TEST_CASE("preflight: the family flag is required when no pipeline resolved",
          "[lsxforge][preflight]")
{
    Tree t("no_flag");
    write_good_source(t.src());

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.pipeline = lsxforge::Pipeline::kError;

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kRefused);
    CHECK(HasCode(plan, "no-family-flag"));

    // --generic is the explicit opt-in; the same request with the pipeline
    // selected is admitted.
    req.pipeline = lsxforge::Pipeline::kGeneric;
    req.generic = true;
    req.allow_unregistered = true;
    CHECK(RunPreflight(req).verdict == PreflightVerdict::kOk);
}

TEST_CASE("preflight: a profile the pipeline cannot produce is refused",
          "[lsxforge][preflight]")
{
    Tree t("profile");
    write_good_source(t.src());

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.pipeline = lsxforge::Pipeline::kXing;
    req.codec = lsxforge::CodecProfile::kBf16;
    req.allow_unregistered = true;

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kRefused);
    CHECK(HasCode(plan, "profile-not-implementable"));
}

TEST_CASE("preflight: the estimate is the measured max, not 8 GiB",
          "[lsxforge][preflight]")
{
    using lsxforge::CodecProfile;
    using lsxforge::EstimateArtifactBytes;
    const uint64_t gib = 1ull << 30;

    // Measured 2026-12-03, artifact.tree_bytes / source bytes:
    //   qwen3.5-9b     nvfp4 0.262   bf16 0.928   int8-w8a16 0.570
    //   phi-4          nvfp4 0.593   bf16 1.000   int8-w8a16 0.536
    //   nemotron-ultra nvfp4 0.279   dory bf16 1.001
    //   gemma-4-12b    nvfp4 0.538   gigachat4-708b nvfp4 0.557
    //   mellum2        nvfp4 0.579   deepseek-v4-pro nvfp4 1.007 (fp8 kept)
    //
    // nvfp4 dense spans 0.262..0.593 and nvfp4 MoE spans 0.279..0.579, so the
    // spread is INSIDE each class. That is why the estimator keeps one row per
    // profile — the worst — and not one per dense/MoE: a class-keyed table
    // under-estimates the other member of its own class by up to 2.3x.
    //
    // 27.3 GiB (phi-4's own source) at nvfp4: the worst observed ratio is
    // phi-4's own 0.593, so 27.3 * 0.593 * 1.05 = 17.0 GiB. Not 8 (the old
    // constant), not 6.8 (a flat quarter), not 27.
    const auto nvfp4 = EstimateArtifactBytes(27 * gib + (3 * gib) / 10,
                                             CodecProfile::kNvFp4, false);
    CHECK(nvfp4.bytes > 16 * gib);
    CHECK(nvfp4.bytes < 18 * gib);
    CHECK(nvfp4.ratio >= 0.593);
    CHECK(std::string(nvfp4.basis) == "phi-4");

    // bf16 is at or just above the source (dory measured 1.001).
    CHECK(EstimateArtifactBytes(27 * gib, CodecProfile::kBf16, false).bytes >=
          27 * gib);

    // The fp8-preserving pipeline is +0.7% and must not be estimated at a
    // quarter. PipelineKeepsFp8 is a PIPELINE property, so it is a key.
    const auto fp8 = EstimateArtifactBytes(100 * gib, CodecProfile::kNvFp4,
                                           /*keeps_fp8=*/true);
    CHECK(fp8.bytes > 100 * gib);
    CHECK(fp8.ratio >= 1.007);
    CHECK(std::string(fp8.basis) == "deepseek-v4-pro-0813");

    // A profile with no measurement must not return 0: a space gate that reads
    // 0 never refuses. It falls back to the worst ratio of any profile and says
    // so in `basis`.
    const auto unmeasured = EstimateArtifactBytes(10 * gib,
                                                  CodecProfile::kDefault, false);
    CHECK(unmeasured.bytes > 0);
    CHECK(unmeasured.basis != nullptr);
    // kDefault is "the flag was absent", which every consumer resolves to nvfp4
    // first; an unmeasured profile is a different state (no row in the table).
    CHECK(unmeasured.bytes ==
          EstimateArtifactBytes(10 * gib, CodecProfile::kNvFp4, false).bytes);
}

TEST_CASE("preflight: a conservative estimate does not block a measured tree",
          "[lsxforge][preflight]")
{
    using lsxforge::ArtifactEstimate;
    using lsxforge::CodecProfile;
    using lsxforge::DecideSpace;
    using lsxforge::EstimateArtifactBytes;
    using lsxforge::SpaceVerdict;
    const uint64_t gib = 1ull << 30;

    // qwen3.5-9b is the case this rule exists for: the worst nvfp4 ratio
    // (phi-4's 0.593) puts an 18 GiB source at 11.2 GiB, while its real
    // artifact is 4.7 GiB. A bare refusal on the estimate would refuse a
    // conversion that already fits in the free space.
    const ArtifactEstimate est =
        EstimateArtifactBytes(18 * gib, CodecProfile::kNvFp4, false);
    CHECK(est.bytes > 11 * gib);  // conservative, as designed

    // So the decision takes BOTH numbers: the worst-case estimate and the row's
    // own measured tree. Only a shortfall the row's history cannot explain
    // blocks the run.
    CHECK(DecideSpace(/*free=*/6 * gib, est, /*measured_tree=*/5 * gib) ==
          SpaceVerdict::kWarnConservative);
    CHECK(DecideSpace(/*free=*/3 * gib, est, /*measured_tree=*/5 * gib) ==
          SpaceVerdict::kRefuse);
    CHECK(DecideSpace(/*free=*/20 * gib, est, /*measured_tree=*/5 * gib) ==
          SpaceVerdict::kOk);
    // A row that has never been built has no history to appeal to, so a
    // shortfall against the estimate is a real refusal.
    CHECK(DecideSpace(/*free=*/6 * gib, est, /*measured_tree=*/0) ==
          SpaceVerdict::kRefuse);
}

TEST_CASE("preflight: an artifact that cannot fit is refused, and a measured "
          "row that fits is only warned about",
          "[lsxforge][preflight]")
{
    // The space step is the LAST check, so it must not run (and must not
    // refuse) when an earlier, cheaper one already refused the tree; and its
    // two outcomes must be distinguishable in the issue list.
    Tree t("space");
    write_good_source(t.src());

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;
    req.allow_unregistered = true;

    const auto plan = RunPreflight(req);
    REQUIRE(plan.verdict == PreflightVerdict::kOk);
    // This host has more free space than a 4-byte shard implies, so the gate
    // must not fire. Non-vacuity for the refusal path is DecideSpace's case.
    CHECK_FALSE(HasCode(plan, "not-enough-space"));
}

TEST_CASE("preflight: the side paths are not checkpoint conversions",
          "[lsxforge][preflight]")
{
    // --tokenizer, --vram-recompute, --repack_* and the DeepSeek NVFP4 repack
    // read a converted tree or build one file; a config/shard/tokenizer gate
    // would refuse work that does not convert a checkpoint at all.
    using lsxforge::Pipeline;
    CHECK_FALSE(lsxforge::PreflightApplies(Pipeline::kTokenizer));
    CHECK_FALSE(lsxforge::PreflightApplies(Pipeline::kVramRecompute));
    CHECK_FALSE(lsxforge::PreflightApplies(Pipeline::kRepackShared));
    CHECK_FALSE(lsxforge::PreflightApplies(Pipeline::kRepackRouted));
    CHECK_FALSE(lsxforge::PreflightApplies(Pipeline::kDeepseekNvfp4));
    CHECK_FALSE(lsxforge::PreflightApplies(Pipeline::kGenerate));
    CHECK_FALSE(lsxforge::PreflightApplies(Pipeline::kVersion));

    CHECK(lsxforge::PreflightApplies(Pipeline::kQwenDense));
    CHECK(lsxforge::PreflightApplies(Pipeline::kGeneric));
    CHECK(lsxforge::PreflightApplies(Pipeline::kXing));
}

// lsxforge pipeline dispatch (host-only; no CUDA, no model, no conversion).
//
// main() of lsxforge is a 490-line chain of `if (flag) { convert; return; }`
// branches — one per ingested family plus the tokenizer / repack / vram-recompute
// / generation side paths. Before this suite only Core::Initialize/Shutdown was
// covered, so a reordered or dropped flag silently changed which converter ran.
//
// ResolvePipeline() is the extracted decision: flags in, one Pipeline out. This
// suite pins the precedence and the ambiguity contract; main() keeps only the
// execution of the resolved pipeline.
#include <catch2/catch_test_macros.hpp>

#include <string>

#include "cli.h"

using lsxforge::Flags;
using lsxforge::Pipeline;
using lsxforge::ResolvePipeline;

namespace {

Flags Base()
{
    Flags f;
    f.input = "/src/model";
    f.output = "/dst/model";
    return f;
}

} // namespace

TEST_CASE("forge cli: an empty input selects the version banner",
          "[lsxforge][cli]")
{
    Flags f;  // no --input
    CHECK(ResolvePipeline(f).pipeline == Pipeline::kVersion);
}

TEST_CASE("forge cli: --run selects generation before any converter",
          "[lsxforge][cli]")
{
    Flags f = Base();
    f.run = true;
    f.glm = true;  // generation must win: it bypasses the conversion dispatch
    CHECK(ResolvePipeline(f).pipeline == Pipeline::kGenerate);
}

TEST_CASE("forge cli: --tokenizer selects the tokenizer bridge", "[lsxforge][cli]")
{
    Flags f;
    f.tokenizer = "/src/tok";
    CHECK(ResolvePipeline(f).pipeline == Pipeline::kTokenizer);
}

TEST_CASE("forge cli: every family flag maps to its own pipeline",
          "[lsxforge][cli]")
{
    const std::pair<const char *, Pipeline> kCases[] = {
        {"glm", Pipeline::kGlm},
        {"glmloop", Pipeline::kGlmLoop},
        {"kimi", Pipeline::kKimi},
        {"kimi_k3", Pipeline::kKimiK3},
        {"kimi_k31_pro", Pipeline::kKimiK31Pro},
        {"qwen", Pipeline::kQwenDense},
        {"qwen35moe", Pipeline::kQwen35Moe},
        {"qwen36moe", Pipeline::kQwen36Moe},
        {"ornith", Pipeline::kOrnith},
        {"qwen38flashnext", Pipeline::kQwen38FlashNext},
        {"gemma4", Pipeline::kGemma4},
        {"gemma4dense", Pipeline::kGemma4Dense},
        {"nemotron", Pipeline::kNemotron},
        {"nemotron_cascade", Pipeline::kNemotronCascade},
        {"nemotron_nvfp4", Pipeline::kNemotronNvfp4},
        {"nemotron_ultra", Pipeline::kNemotronUltra},
        {"gigachat", Pipeline::kGigachat},
        {"gigachat4", Pipeline::kGigachat4},
        {"glmflash", Pipeline::kGlmFlash},
        {"granite", Pipeline::kGranite},
        {"phi", Pipeline::kPhi},
        {"nanbeige", Pipeline::kNanbeige},
        {"mimo", Pipeline::kMimo},
        {"alice", Pipeline::kAlice},
        {"mistral", Pipeline::kMistral},
        {"mistral_nano", Pipeline::kMistralNano},
        {"mistral_flash", Pipeline::kMistralFlash},
        {"minimax", Pipeline::kMinimax},
        {"minimax_flash", Pipeline::kMinimaxFlash},
        {"hy", Pipeline::kHy},
        {"hy_simulmt", Pipeline::kHySimulMT},
    };
    for (const auto &[name, expected] : kCases) {
        CAPTURE(name);
        Flags f = Base();
        if (std::string(name) == "glm") f.glm = true;
        else if (std::string(name) == "glmloop") f.glmloop = true;
        else if (std::string(name) == "kimi") f.kimi = true;
        else if (std::string(name) == "kimi_k3") f.kimi_k3 = true;
        else if (std::string(name) == "kimi_k31_pro") f.kimi_k31_pro = true;
        else if (std::string(name) == "qwen") f.qwen = true;
        else if (std::string(name) == "qwen35moe") f.qwen35moe = true;
        else if (std::string(name) == "qwen36moe") f.qwen36moe = true;
        else if (std::string(name) == "ornith") f.ornith = true;
        else if (std::string(name) == "qwen38flashnext") f.qwen38flashnext = true;
        else if (std::string(name) == "gemma4") f.gemma4 = true;
        else if (std::string(name) == "gemma4dense") f.gemma4dense = true;
        else if (std::string(name) == "nemotron") f.nemotron = true;
        else if (std::string(name) == "nemotron_cascade") f.nemotron_cascade = true;
        else if (std::string(name) == "nemotron_nvfp4") f.nemotron_nvfp4 = true;
        else if (std::string(name) == "nemotron_ultra") f.nemotron_ultra = true;
        else if (std::string(name) == "gigachat") f.gigachat = true;
        else if (std::string(name) == "gigachat4") f.gigachat4 = true;
        else if (std::string(name) == "glmflash") f.glmflash = true;
        else if (std::string(name) == "granite") f.granite = true;
        else if (std::string(name) == "phi") f.phi = true;
        else if (std::string(name) == "nanbeige") f.nanbeige = true;
        else if (std::string(name) == "mimo") f.mimo = true;
        else if (std::string(name) == "alice") f.alice = true;
        else if (std::string(name) == "mistral") f.mistral = true;
        else if (std::string(name) == "mistral_nano") f.mistral_nano = true;
        else if (std::string(name) == "mistral_flash") f.mistral_flash = true;
        else if (std::string(name) == "minimax") f.minimax = true;
        else if (std::string(name) == "minimax_flash") f.minimax_flash = true;
        else if (std::string(name) == "hy") f.hy = true;
        else if (std::string(name) == "hy_simulmt") f.hy_simulmt = true;
        const auto r = ResolvePipeline(f);
        CHECK(r.error.empty());
        CHECK(r.pipeline == expected);
    }
}

TEST_CASE("forge cli: --nemotron_decision selects the memoryless decision pipeline",
          "[lsxforge][cli]")
{
    Flags f = Base();
    f.nemotron_decision = true;
    const auto r = ResolvePipeline(f);
    CHECK(r.error.empty());
    CHECK(r.pipeline == Pipeline::kNemotronDecision);
}

TEST_CASE("forge cli: --cosmos selects the Cosmos3-Edge text-tower pipeline",
          "[lsxforge][cli]")
{
    Flags f = Base();
    f.cosmos = true;
    const auto r = ResolvePipeline(f);
    CHECK(r.error.empty());
    CHECK(r.pipeline == Pipeline::kCosmos);
}

TEST_CASE("forge cli: --inkling_base selects the Inkling base pipeline",
          "[lsxforge][cli]")
{
    Flags f = Base();
    f.inkling_base = true;
    const auto r = ResolvePipeline(f);
    CHECK(r.error.empty());
    CHECK(r.pipeline == Pipeline::kInklingBase);

    // The two inkling converters are different architectures: selecting both
    // is ambiguous, never first-flag-wins.
    Flags both = Base();
    both.inkling = true;
    both.inkling_base = true;
    const auto rb = ResolvePipeline(both);
    CHECK(rb.pipeline == Pipeline::kError);
    CHECK(rb.error.find("--inkling") != std::string::npos);
}

TEST_CASE("forge cli: --inkling_loop selects the Inkling-2-Mini pipeline",
          "[lsxforge][cli]")
{
    Flags f = Base();
    f.inkling_loop = true;
    const auto r = ResolvePipeline(f);
    CHECK(r.error.empty());
    CHECK(r.pipeline == Pipeline::kInklingLoop);

    // The looped converter is a third architecture: combining it with either
    // of the other inkling flags is ambiguous, never first-flag-wins.
    Flags both = Base();
    both.inkling = true;
    both.inkling_loop = true;
    const auto rb = ResolvePipeline(both);
    CHECK(rb.pipeline == Pipeline::kError);
    CHECK(rb.error.find("--inkling") != std::string::npos);
}

TEST_CASE("forge cli: --muse selects the Muse-Glimmer pipeline",
          "[lsxforge][cli]")
{
    Flags f = Base();
    f.muse = true;
    const auto r = ResolvePipeline(f);
    CHECK(r.error.empty());
    CHECK(r.pipeline == Pipeline::kMuse);

    // --muse with another family is ambiguous, never first-flag-wins.
    Flags both = Base();
    both.muse = true;
    both.gemma4dense = true;
    const auto rb = ResolvePipeline(both);
    CHECK(rb.pipeline == Pipeline::kError);
    CHECK(rb.error.find("--muse") != std::string::npos);
}

TEST_CASE("forge cli: every family flag is an action flag",
          "[lsxforge][cli]")
{
    // Seven flags were missing from the hand-written any_action list, so
    // `--mellum` with no --input printed nothing and exited 0: a typo in a
    // conversion command read as success. Measured 2026-12-03 against
    // build/linux-debug/apps/lsxforge/lsxforge.
    using Setter = void (*)(Flags &);
    const struct { const char *name; Setter set; } cases[] = {
        {"--mellum",      [](Flags &f) { f.mellum = true; }},
        {"--xing",        [](Flags &f) { f.xing = true; }},
        {"--mistral",     [](Flags &f) { f.mistral = true; }},
        {"--mistral_large4", [](Flags &f) { f.mistral_large4 = true; }},
        {"--mistral_nano", [](Flags &f) { f.mistral_nano = true; }},
        {"--mistral_flash", [](Flags &f) { f.mistral_flash = true; }},
        {"--nemotron_ultra", [](Flags &f) { f.nemotron_ultra = true; }},
        {"--hy4_flash",   [](Flags &f) { f.hy4_flash = true; }},
        {"--granite_switch", [](Flags &f) { f.granite_switch = true; }},
    };
    for (const auto &c : cases) {
        CAPTURE(c.name);
        Flags f;                       // no --input at all
        c.set(f);
        const auto r = ResolvePipeline(f);
        REQUIRE(r.pipeline == Pipeline::kError);
        CHECK(r.error.find("--input") != std::string::npos);
    }

    // Control: --gigachat4_708b was ALREADY in any_action (it exits 2 today,
    // measured), so this case must not regress while the seven above are fixed.
    Flags g4;
    g4.gigachat4_708b = true;
    CHECK(ResolvePipeline(g4).pipeline == Pipeline::kError);
}

TEST_CASE("forge cli: the generic converter is opt-in", "[lsxforge][cli]")
{
    // A flagless run used to fall through to the historical generic converter,
    // which no manifest row declares: forgetting the family flag silently took
    // a different code path instead of being refused.
    const auto r = ResolvePipeline(Base());
    REQUIRE(r.pipeline == Pipeline::kError);
    CHECK(r.error.find("--generic") != std::string::npos);

    Flags g = Base();
    g.generic = true;
    CHECK(ResolvePipeline(g).pipeline == Pipeline::kGeneric);
}

TEST_CASE("forge cli: repack and vram-recompute side paths", "[lsxforge][cli]")
{
    Flags f = Base();
    f.repack_shared = true;
    CHECK(ResolvePipeline(f).pipeline == Pipeline::kRepackShared);

    Flags g = Base();
    g.repack_experts = true;
    CHECK(ResolvePipeline(g).pipeline == Pipeline::kRepackRouted);

    Flags v = Base();
    v.vram_recompute = true;
    CHECK(ResolvePipeline(v).pipeline == Pipeline::kVramRecompute);

    Flags d = Base();
    d.deepseek_nvfp4 = true;
    CHECK(ResolvePipeline(d).pipeline == Pipeline::kDeepseekNvfp4);

    Flags e = Base();
    e.deepseek_v41 = true;
    CHECK(ResolvePipeline(e).pipeline == Pipeline::kDeepseekV41);

    Flags p = Base();
    p.deepseek_pro = true;
    CHECK(ResolvePipeline(p).pipeline == Pipeline::kDeepseekPro);
}

TEST_CASE("forge cli: two family flags are rejected as ambiguous",
          "[lsxforge][cli]")
{
    // Previously first-match-wins in main()'s order, so `--glm --alice` ran
    // the alice pipeline and the typo in the other flag went unnoticed while
    // the wrong converter ran. Selecting two different converters is now a
    // usage error (exit 2).
    for (const auto &[a, b] : {std::pair{"glm", "alice"},
                                std::pair{"kimi", "granite"},
                                {"kimi_k3", "kimi_k31_pro"},
                                {"phi", "glm"}, {"gemma4", "mimo"}}) {
        CAPTURE(a);
        CAPTURE(b);
        Flags f = Base();
        const std::string first(a), second(b);
        if (first == "glm") f.glm = true;
        else if (first == "alice") f.alice = true;
        else if (first == "kimi") f.kimi = true;
        else if (first == "kimi_k3") f.kimi_k3 = true;
        else if (first == "kimi_k31_pro") f.kimi_k31_pro = true;
        else if (first == "granite") f.granite = true;
        else if (first == "phi") f.phi = true;
        else if (first == "gemma4") f.gemma4 = true;
        else if (first == "mimo") f.mimo = true;
        if (second == "glm") f.glm = true;
        else if (second == "alice") f.alice = true;
        else if (second == "kimi") f.kimi = true;
        else if (second == "kimi_k3") f.kimi_k3 = true;
        else if (second == "kimi_k31_pro") f.kimi_k31_pro = true;
        else if (second == "granite") f.granite = true;
        else if (second == "phi") f.phi = true;
        else if (second == "gemma4") f.gemma4 = true;
        else if (second == "mimo") f.mimo = true;

        const auto r = ResolvePipeline(f);
        CHECK(r.pipeline == Pipeline::kError);
        CHECK_FALSE(r.error.empty());
        // The message must name both flags so the user can find the typo.
        CHECK(r.error.find("--") != std::string::npos);
    }
}

TEST_CASE("forge cli: a family flag without --input is a usage error",
          "[lsxforge][cli]")
{
    Flags f;  // no --input
    f.alice = true;
    const auto r = ResolvePipeline(f);
    CHECK(r.pipeline == Pipeline::kError);
    CHECK_FALSE(r.error.empty());
}

TEST_CASE("forge cli: the precedence order is version < generate < side paths "
          "< tokenizer < families",
          "[lsxforge][cli]")
{
    // Everything on at once: the earliest rule in the dispatch order must win.
    Flags f = Base();
    f.run = true;
    f.tokenizer = "/src/tok";
    f.vram_recompute = true;
    f.repack_shared = true;
    f.deepseek_v41 = true;
    f.alice = true;
    CHECK(ResolvePipeline(f).pipeline == Pipeline::kGenerate);

    Flags g = Base();
    g.vram_recompute = true;
    g.repack_shared = true;
    g.tokenizer = "/src/tok";
    g.alice = true;
    CHECK(ResolvePipeline(g).pipeline == Pipeline::kVramRecompute);

    Flags h = Base();
    h.repack_shared = true;
    h.tokenizer = "/src/tok";
    h.alice = true;
    CHECK(ResolvePipeline(h).pipeline == Pipeline::kRepackShared);

    Flags i = Base();
    i.tokenizer = "/src/tok";
    i.alice = true;
    CHECK(ResolvePipeline(i).pipeline == Pipeline::kTokenizer);
}

TEST_CASE("--layers parses a resumable conversion window", "[lsxforge][cli]")
{
    int first = -1, last = -2;
    std::string err;
    REQUIRE(lsxforge::ParseLayerWindow("40:41", first, last, err));
    CHECK(first == 40);
    CHECK(last == 41);

    // Empty means "every layer": no window, not a zero-width one.
    REQUIRE(lsxforge::ParseLayerWindow("", first, last, err));
    CHECK(first == 0);
    CHECK(last == -1);

    // Malformed and inverted ranges are refused rather than half-parsed: a
    // silently accepted window is a partially converted tree.
    CHECK_FALSE(lsxforge::ParseLayerWindow("40", first, last, err));
    CHECK(err.find("first:last") != std::string::npos);
    err.clear();
    CHECK_FALSE(lsxforge::ParseLayerWindow("a:b", first, last, err));
    CHECK_FALSE(err.empty());
    err.clear();
    CHECK_FALSE(lsxforge::ParseLayerWindow("41:40", first, last, err));
    CHECK(err.find("inverted") != std::string::npos);
    err.clear();
    CHECK_FALSE(lsxforge::ParseLayerWindow(":5", first, last, err));
}

TEST_CASE("forge cli: --gigachat_omni selects the omni text-tower pipeline",
          "[lsxforge][cli]")
{
    Flags f = Base();
    f.gigachat_omni = true;
    const auto r = ResolvePipeline(f);
    CHECK(r.error.empty());
    CHECK(r.pipeline == Pipeline::kGigachatOmni);
    // The operator-facing label is pinned by test_forge_codec_profile, which is
    // the target that already links the label table.

    // The sibling's flag stays a different pipeline: one flag, one converter.
    Flags both = Base();
    both.gigachat = true;
    both.gigachat_omni = true;
    const auto rb = ResolvePipeline(both);
    CHECK(rb.pipeline == Pipeline::kError);
    CHECK(rb.error.find("--gigachat") != std::string::npos);
}

TEST_CASE("forge cli: --zaya selects the ZAYA conversion pipeline",
          "[lsxforge][cli]")
{
    Flags f = Base();
    f.zaya = true;
    const auto r = ResolvePipeline(f);
    CHECK(r.error.empty());
    CHECK(r.pipeline == Pipeline::kZaya);

    Flags both = Base();
    both.zaya = true;
    both.mellum = true;
    const auto rb = ResolvePipeline(both);
    CHECK(rb.pipeline == Pipeline::kError);
    CHECK(rb.error.find("--zaya") != std::string::npos);
    CHECK(rb.error.find("--mellum") != std::string::npos);
}

TEST_CASE("forge cli: --zonos selects the ZONOS3 conversion pipeline",
          "[lsxforge][cli]")
{
    Flags f = Base();
    f.zonos = true;
    const auto r = ResolvePipeline(f);
    CHECK(r.error.empty());
    CHECK(r.pipeline == Pipeline::kZonos);

    Flags both = Base();
    both.zonos = true;
    both.zaya = true;
    const auto rb = ResolvePipeline(both);
    CHECK(rb.pipeline == Pipeline::kError);
    CHECK(rb.error.find("--zonos") != std::string::npos);
    CHECK(rb.error.find("--zaya") != std::string::npos);
}

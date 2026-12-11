// Golden-corpus regression for the shared FSI/CODE/DET extractors.
//
// Every committed golden carries the decoded raw stream and the expected
// answer. Re-running the extractor over every non-empty raw is the cheap
// before/after sweep that makes a shared extractor change reviewable: a new
// heuristic may not silently rewrite verdicts for the other model families.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include <lsxcommon/atem_channel.h>
#include <lsxcommon/code_selfcheck.h>
#include <lsxcommon/det_selfcheck.h>
#include <lsxcommon/fsi_selfcheck.h>
#include <lsxcommon/selfcheck_common.h>

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace {

namespace fs = std::filesystem;

struct CorpusStats {
    int files = 0;
    int cases = 0;
    int extracted = 0;
};

std::vector<fs::path> GoldenFiles(const char *kind)
{
    std::vector<fs::path> out;
    const fs::path dir = fs::path(LSX_SOURCE_DIR) / "tests" / "fixtures" / kind;
    std::error_code ec;
    for (const auto &entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_regular_file() && entry.path().extension() == ".json")
            out.push_back(entry.path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string CodeAnswer(const lsxcommon::code::CodeGoldenCase &c)
{
    const std::string channel = lsxcommon::atem::SelectAnswerChannel(
        c.raw, c.answer_channel, c.reasoning_channel);
    return lsxcommon::code::ExtractCodeAnswer(
        c.kind, c.anchor,
        lsxcommon::selfcheck::CutPromptEcho(channel, c.body));
}

std::string DetAnswer(const lsxcommon::det::DetGoldenCase &c)
{
    const std::string channel = lsxcommon::atem::SelectAnswerChannel(
        c.raw, c.answer_channel, c.reasoning_channel);
    return lsxcommon::det::ExtractDetAnswer(
        c.kind, lsxcommon::selfcheck::CutPromptEcho(channel, c.body));
}

std::string FsiAnswer(const lsxcommon::fsi::FsiGoldenCase &c)
{
    const std::string channel = lsxcommon::atem::SelectAnswerChannel(
        c.raw, c.answer_channel, c.reasoning_channel);
    return lsxcommon::fsi::ExtractFsiFormula(
        c.kind, c.anchor, channel, c.prefer_last_answer);
}

std::string FsiExpected(const lsxcommon::fsi::FsiGoldenCase &c)
{
    // The harness compares against this canonical form, not the raw golden
    // spelling (associativity/redundant parentheses are normalized).
    return lsxcommon::fsi::ExtractFsiFormula(c.kind, c.anchor, c.expected);
}

// A few goldens intentionally record a SOURCE answer that differs from the
// prompt template (the DET-02 CRITICAL/CATASTROPHIC class). Their raw is real
// evidence and the extractor must keep returning the source's word, so the
// corpus checks that exact value instead of pretending the golden is wrong.
std::string DetCorpusExpected(const fs::path &path,
                              const lsxcommon::det::DetGoldenCase &c)
{
    const std::string file = path.stem().string();
    if (c.id == "DET-TEST-02" &&
        (file == "granite-switch-4.1-30b" ||
         file == "granite-switch-4.1-8b" ||
         file == "medgemma-2-e4b-it" || file == "qwen3.5-9b"))
        return "CRITICAL";
    return c.expected;
}

} // namespace

TEST_CASE("extractor corpus: every committed CODE raw keeps its verdict",
          "[extractors][corpus]")
{
    CorpusStats stats;
    for (const fs::path &path : GoldenFiles("code")) {
        ++stats.files;
        lsxcommon::code::CodeGolden golden;
        std::string error;
        REQUIRE(lsxcommon::code::LoadCodeGoldenFile(path.string(), golden,
                                                   &error));
        for (const auto &c : golden.cases) {
            ++stats.cases;
            if (c.raw.empty()) continue;
            ++stats.extracted;
            const std::string got = CodeAnswer(c);
            CAPTURE(path.string(), c.id, c.expected, got);
            CHECK(got == c.expected);
        }
    }
    INFO("code files=" << stats.files << " cases=" << stats.cases
                        << " extracted=" << stats.extracted);
    REQUIRE(stats.files > 20);
    REQUIRE(stats.extracted > 50);
}

TEST_CASE("extractor corpus: every committed DET raw keeps its verdict",
          "[extractors][corpus]")
{
    CorpusStats stats;
    for (const fs::path &path : GoldenFiles("det")) {
        ++stats.files;
        lsxcommon::det::DetGolden golden;
        std::string error;
        REQUIRE(lsxcommon::det::LoadDetGoldenFile(path.string(), golden,
                                                 &error));
        for (const auto &c : golden.cases) {
            ++stats.cases;
            if (c.raw.empty()) continue;
            ++stats.extracted;
            const std::string got = DetAnswer(c);
            const std::string expected = DetCorpusExpected(path, c);
            CAPTURE(path.string(), c.id, expected, got);
            CHECK(got == expected);
        }
    }
    INFO("det files=" << stats.files << " cases=" << stats.cases
                       << " extracted=" << stats.extracted);
    REQUIRE(stats.files > 20);
    REQUIRE(stats.extracted > 40);
}

TEST_CASE("extractor corpus: every committed FSI raw keeps its verdict",
          "[extractors][corpus]")
{
    CorpusStats stats;
    for (const fs::path &path : GoldenFiles("fsi")) {
        ++stats.files;
        lsxcommon::fsi::FsiGolden golden;
        std::string error;
        REQUIRE(lsxcommon::fsi::LoadFsiGoldenFile(path.string(), golden,
                                                 &error));
        for (const auto &c : golden.cases) {
            ++stats.cases;
            if (c.raw.empty()) continue;
            ++stats.extracted;
            const std::string got = FsiAnswer(c);
            const std::string expected = FsiExpected(c);
            CAPTURE(path.string(), c.id, expected, got);
            CHECK(got == expected);
        }
    }
    INFO("fsi files=" << stats.files << " cases=" << stats.cases
                       << " extracted=" << stats.extracted);
    REQUIRE(stats.files > 20);
    REQUIRE(stats.extracted > 80);
}
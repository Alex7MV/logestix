// TDD — Model report canonical shape guard (host-only static scan).
//
// docs/model-reports/README.md is the contract for an ingestion report, and
// AGENTS.md routes "an ingested model's report" to it. Until this guard the
// contract lived only in prose: the 2026-12-17 NemoChonk report was first
// written as a free-form status file and had to be restructured by hand into
// the canonical shape. A rule the tree states but never checks rots the moment
// the next ingestion writes its report from memory.
//
// Canonical shape (reports dated on/after kCanonicalSince, unless listed in
// kLegacyReports):
//   1. first non-empty line is an H1 title with " — " (name — report kind);
//   2. a metadata table (markdown table rows) appears before the first `## `
//      section;
//   3. `## Publish-ready post` exists, followed by `## Evidence` (in that
//      order), both non-empty (>= 400 chars);
//   4. the first non-empty line after `## Publish-ready post` is the unified
//      post heading
//      `### Notes from a LogestiX <CODEC> port of <Model Name> on a single <Hardware>`
//      (embedded boards carry their power budget: `on a 15 W Jetson Orin NX`);
//   5. the publishable section contains NO repository-internal path prefix
//      (/mnt/, libs/, tests/, docs/, tools/, apps/, src/) — those belong in
//      Evidence;
//   6. the publishable section states what was not measured ("not measured"
//      or "did not measure"), per README's mandatory list.
//
// Tree-wide rule: every docs/model-reports/YYYY-MM-DD-*.md file is listed in
// the README index table (backticked filename). Three older reports (Ergo, the
// two MedGemma E4B files) had been missed; the index rows were restored with
// this guard.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace {

// Reports dated on/after this day must satisfy the canonical shape. Older
// reports keep their historical shapes (they are measurements, not templates);
// they are NOT grandfathered individually — the cut is the date in the name.
const std::string kCanonicalSince = "2026-12-17";

// Same-date reports that predate the guard and are not restructured here (they
// are other models' artifacts). Each must still MISS the canonical shape: when
// one is migrated, the stale entry fails and is removed in the same commit.
const std::vector<std::string> &LegacyReports()
{
    static const std::vector<std::string> v = {
        "2026-12-17-NVIDIA-Nemotron-3.5-Decision-8B-BF16.md",
        "2026-12-17-NVIDIA-Nemotron-3.5-Decision-8B-BF16-int8-w8a16.md",
    };
    return v;
}

std::string ReadFile(const fs::path &p)
{
    std::ifstream in(p, std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    return text;
}

std::vector<std::string> Lines(const std::string &text)
{
    std::vector<std::string> out;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        out.push_back(line);
    }
    return out;
}

std::string Trim(std::string s)
{
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool IsReportName(const std::string &name)
{
    static const std::regex re(R"(^\d{4}-\d{2}-\d{2}-.+\.md$)");
    return std::regex_match(name, re);
}

// The unified publishable-post heading (docs/model-reports/README.md
// § "Canonical shape"): a GPU card reads `on a single <Hardware>`, an embedded
// board carries its power budget (`on a 15 W Jetson Orin NX`).
const std::regex &PostHeadingRe()
{
    static const std::regex re(
        R"(^### Notes from a LogestiX [A-Z][A-Z0-9_-]* port of .+ on a (single .+|\d+ W .+)$)");
    return re;
}

// Every canonical-shape violation of one report. Exposed so the unit case below
// can prove the rule bites on a bad document.
std::vector<std::string> CheckCanonical(const std::string &text)
{
    std::vector<std::string> v;
    const auto lines = Lines(text);

    // 1. H1 title.
    size_t h1 = 0;
    while (h1 < lines.size() && Trim(lines[h1]).empty()) ++h1;
    if (h1 >= lines.size() || lines[h1].rfind("# ", 0) != 0)
        v.push_back("first non-empty line must be an H1 title ('# ...')");
    else if (lines[h1].find(" \u2014 ") == std::string::npos &&
             lines[h1].find(" - ") == std::string::npos)
        v.push_back("H1 title must separate name and report kind with ' — '");

    // 2. Metadata table before the first `## ` section.
    size_t first_h2 = lines.size();
    for (size_t i = 0; i < lines.size(); ++i)
        if (lines[i].rfind("## ", 0) == 0)
        {
            first_h2 = i;
            break;
        }
    bool has_meta = false;
    for (size_t i = 0; i < first_h2; ++i)
    {
        const std::string t = Trim(lines[i]);
        if (t.size() >= 3 && t.front() == '|' && t.back() == '|')
        {
            has_meta = true;
            break;
        }
    }
    if (!has_meta)
        v.push_back("metadata table (markdown |...| rows) missing before the "
                    "first '## ' section");

    // 3. Publish-ready post, then Evidence.
    size_t post_at = lines.size(), ev_at = lines.size();
    for (size_t i = 0; i < lines.size(); ++i)
    {
        const std::string t = Trim(lines[i]);
        if (t == "## Publish-ready post" && post_at == lines.size()) post_at = i;
        if (t == "## Evidence" && ev_at == lines.size()) ev_at = i;
    }
    if (post_at == lines.size())
        v.push_back("missing '## Publish-ready post' section");
    if (ev_at == lines.size())
        v.push_back("missing '## Evidence' section");
    if (post_at < lines.size() && ev_at < lines.size() && ev_at < post_at)
        v.push_back("'## Evidence' precedes '## Publish-ready post'");
    if (post_at < lines.size())
    {
        const size_t post_end =
            (ev_at < lines.size() && ev_at > post_at) ? ev_at : lines.size();
        std::string post;
        for (size_t i = post_at + 1; i < post_end; ++i)
            post += lines[i] + "\n";
        if (post.size() < 400)
            v.push_back("'## Publish-ready post' is empty or too short");

        // 4. Unified post heading on the first non-empty line of the post.
        size_t head = post_at + 1;
        while (head < post_end && Trim(lines[head]).empty()) ++head;
        if (head >= post_end ||
            !std::regex_match(lines[head], PostHeadingRe()))
            v.push_back("first line under '## Publish-ready post' must be "
                        "'### Notes from a LogestiX <CODEC> port of <Model "
                        "Name> on a single <Hardware>'");

        // 5. No repository-internal path prefixes in the publishable section.
        for (const char *tok :
             {"/mnt/", "libs/", "tests/", "docs/", "tools/", "apps/", "src/"})
            if (post.find(tok) != std::string::npos)
                v.push_back(std::string("publishable section names an "
                                        "internal path prefix '") + tok + "'");

        // 6. What was not measured.
        std::string low = post;
        std::transform(low.begin(), low.end(), low.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        if (low.find("not measured") == std::string::npos &&
            low.find("did not measure") == std::string::npos)
            v.push_back("publishable section does not state what was not "
                        "measured");
    }
    if (ev_at < lines.size())
    {
        std::string ev;
        for (size_t i = ev_at + 1; i < lines.size(); ++i) ev += lines[i] + "\n";
        if (ev.size() < 400)
            v.push_back("'## Evidence' is empty or too short");
    }
    return v;
}

std::vector<fs::path> Reports()
{
    std::vector<fs::path> out;
    std::error_code ec;
    for (const auto &e :
         fs::directory_iterator(fs::path(LSX_SOURCE_DIR) / "docs" /
                                "model-reports", ec))
    {
        if (ec) break;
        if (!e.is_regular_file()) continue;
        const std::string name = e.path().filename().string();
        if (IsReportName(name)) out.push_back(e.path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace

TEST_CASE("every model report is listed in the model-reports index",
          "[reports][guard]")
{
    const fs::path readme =
        fs::path(LSX_SOURCE_DIR) / "docs" / "model-reports" / "README.md";
    REQUIRE(fs::exists(readme));
    const std::string index = ReadFile(readme);
    std::vector<std::string> missing;
    for (const auto &p : Reports())
    {
        const std::string name = p.filename().string();
        if (index.find("`" + name + "`") == std::string::npos)
            missing.push_back(name);
    }
    INFO("reports absent from docs/model-reports/README.md:\n  "
         << [&] {
                std::string j;
                for (const auto &m : missing) j += m + "\n  ";
                return j;
            }());
    CHECK(missing.empty());
}

TEST_CASE("canonical model reports keep the README shape", "[reports][guard]")
{
    const auto reports = Reports();
    REQUIRE(!reports.empty());
    std::vector<std::string> violations;
    std::vector<std::string> stale_legacy;
    int canonical_checked = 0;
    for (const auto &p : reports)
    {
        const std::string name = p.filename().string();
        const std::string date = name.substr(0, 10);
        const bool legacy = std::find(LegacyReports().begin(),
                                      LegacyReports().end(),
                                      name) != LegacyReports().end();
        if (date < kCanonicalSince && !legacy) continue;
        const auto problems = CheckCanonical(ReadFile(p));
        if (legacy)
        {
            if (problems.empty()) stale_legacy.push_back(name);
            continue;
        }
        ++canonical_checked;
        for (const auto &msg : problems)
            violations.push_back(name + ": " + msg);
    }
    INFO("canonical reports checked: " << canonical_checked);
    REQUIRE(canonical_checked >= 1);
    for (const auto &x : violations) WARN("non-canonical report: " << x);
    CHECK(violations.empty());

    // A legacy report that now satisfies the canonical shape must leave the
    // list, so the grandfather entry cannot outlive the problem.
    for (const auto &x : stale_legacy)
        WARN("legacy report is now canonical - delete it from LegacyReports(): "
             << x);
    CHECK(stale_legacy.empty());

    // Entries naming a file that does not exist are dead weight.
    std::vector<std::string> unknown;
    for (const auto &l : LegacyReports())
        if (!fs::exists(fs::path(LSX_SOURCE_DIR) / "docs" / "model-reports" / l))
            unknown.push_back(l);
    for (const auto &x : unknown) WARN("legacy entry with no report file: " << x);
    CHECK(unknown.empty());
}

TEST_CASE("the report shape rule bites", "[reports][guard][unit]")
{
    // Non-vacuity: an unstructured status file is rejected for every reason,
    // and a minimally canonical document passes.
    const std::string bad =
        "# some notes\n\n## Publish-ready post\n\nWe converted the model, "
        "see libs/lsxcommon for details.\n";
    const auto problems = CheckCanonical(bad);
    REQUIRE(problems.size() >= 4);

    std::string good =
        "# Model-X — NVFP4 ingestion report (2026-12-17)\n\n"
        "| | |\n|---|---|\n| Model | `org/Model-X` |\n\n"
        "## Publish-ready post\n\n"
        "### Notes from a LogestiX NVFP4 port of Model-X on a single RTX 5090\n\n";
    for (int i = 0; i < 12; ++i)
        good += "Measured on real weights; what was not measured and why is "
                "stated below without any repository-internal path.\n";
    good += "\n## Evidence\n\n";
    for (int i = 0; i < 12; ++i)
        good += "tests/test_model_x.cpp and tools/x_capture.py carry the "
                "evidence for the numbers quoted above.\n";
    CHECK(CheckCanonical(good).empty());

    // The unified heading is mandatory and must name the codec and hardware.
    std::string old_style = good;
    const std::string unified =
        "### Notes from a LogestiX NVFP4 port of Model-X on a single RTX 5090";
    const std::string legacy = "### Notes from an independent NVFP4 port of Model-X";
    old_style.replace(old_style.find(unified), unified.size(), legacy);
    bool flagged = false;
    for (const auto &m : CheckCanonical(old_style))
        if (m.find("LogestiX <CODEC>") != std::string::npos) flagged = true;
    CHECK(flagged);

    // Embedded boards carry their power budget instead of "single".
    std::string embedded = good;
    embedded.replace(
        embedded.find(unified), unified.size(),
        "### Notes from a LogestiX INT8 port of Model-Y on a 15 W Jetson Orin NX");
    CHECK(CheckCanonical(embedded).empty());
}

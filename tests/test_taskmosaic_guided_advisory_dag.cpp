// GuidedAdvisoryDag — the domain-neutral advisory pipeline (host-only).
//
// One file, one target: every node of the 4-node DAG, its declarative config,
// the reference instantiation and the neutrality scan that keeps the library
// free of any single vertical's vocabulary. Spec:
// docs/superpowers/specs/2026-12-07-taskmosaic-guided-advisory-dag-design.md
#include <catch2/catch_test_macros.hpp>

#include <taskmosaic/advisory/text.h>
#include <taskmosaic/advisory/value.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace {

std::string ReadTextFile(const fs::path& p)
{
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// ASCII word-boundary search, used by the neutrality scan for the short Latin
// stems ("fund", "etf") that would otherwise hit "fundamental" or "etfplus".
bool ContainsWord(const std::string& hay, const std::string& needle)
{
    std::size_t pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos)
    {
        const bool left_ok = pos == 0 ||
            !std::isalnum(static_cast<unsigned char>(hay[pos - 1]));
        const std::size_t after = pos + needle.size();
        const bool right_ok = after >= hay.size() ||
            !std::isalnum(static_cast<unsigned char>(hay[after]));
        if (left_ok && right_ok) return true;
        ++pos;
    }
    return false;
}

}  // namespace

using namespace taskmosaic::advisory;

TEST_CASE("advisory text: case folding, whitespace, yo",
          "[taskmosaic][advisory]")
{
    CHECK(NormalizeUtf8("  ПРИВЕТ,   Мир \n") == "привет, мир");
    CHECK(NormalizeUtf8("Ёжик") == "ёжик");
    CHECK(NormalizeUtf8("Ёжик", true) == "ежик");
    CHECK(NormalizeUtf8("a\tb\r\nc") == "a b c");
    CHECK(NormalizeUtf8("") == "");
    CHECK(NormalizeUtf8("   ") == "");
}

TEST_CASE("advisory text: word boundaries", "[taskmosaic][advisory]")
{
    CHECK(FindPhrase("я неквалифицированный инвестор",
                     "квалифицированный") == std::string::npos);
    CHECK(FindPhrase("я квалифицированный инвестор",
                     "квалифицированный") == 3);
    CHECK(FindPhrase("на два года", "год") == std::string::npos);
    CHECK(FindPhrase("на год вперёд", "год") == 5);
    CHECK(CountPhrase("год, год и ещё год", "год") == 3);
    CHECK(CountPhrase("года", "год") == 0);
    // A phrase that starts the string and one that ends it are both bounded.
    CHECK(FindPhrase("год", "год") == 0);
    CHECK(CountPhrase("", "год") == 0);
}

TEST_CASE("advisory value: micros round-trip is integer-only",
          "[taskmosaic][advisory]")
{
    CHECK(ToMicros(0.45) == 450000);
    CHECK(ToMicros(-1.25) == -1250000);
    CHECK(ToMicros(0.0) == 0);
    CHECK(ToMicros(18.0) == 18000000);
    CHECK(FormatMicros(450000, 2, ',') == "0,45");
    CHECK(FormatMicros(-1250000, 2, '.') == "-1.25");
    CHECK(FormatMicros(18000000, 0, '.') == "18");
    CHECK(FormatMicros(0, 2, '.') == "0.00");
    CHECK(FormatMicros(1200000, 2, ',') == "1,20");
    CHECK(ToString(AdvisoryValue{std::int64_t{24}}) == "24");
    CHECK(ToString(AdvisoryValue{std::string{"x"}}) == "x");
    CHECK(ToString(AdvisoryValue{true}) == "true");
    CHECK(ToString(AdvisoryValue{false}) == "false");
    CHECK(ToString(AdvisoryValue{18.0}) == "18");
    CHECK(ToString(AdvisoryValue{0.45}) == "0.45");
}

TEST_CASE("advisory value: slot types round-trip through their names",
          "[taskmosaic][advisory]")
{
    for (SlotType t : {SlotType::kInteger, SlotType::kFloat, SlotType::kEnum,
                       SlotType::kBoolean, SlotType::kString})
    {
        SlotType parsed = SlotType::kString;
        REQUIRE(ParseSlotType(SlotTypeName(t), parsed));
        CHECK(parsed == t);
    }
    SlotType untouched = SlotType::kEnum;
    CHECK_FALSE(ParseSlotType("decimal", untouched));
    CHECK(untouched == SlotType::kEnum);
}

TEST_CASE("advisory: library source carries no domain vocabulary",
          "[taskmosaic][advisory]")
{
    // Requirement: libs/taskmosaic must stay domain-blind, so the stems live
    // here (tests/ is allowed) and never in the library. Cyrillic stems match as
    // substrings; the short Latin stems match at word boundaries.
    const std::vector<std::string> stems = {
        "finmayak", "фин маяк", "пиф", "бпиф", "фонд", "fund", "инвест",
        "облигац", "акци", "доходност", "офз", "золот", "просадк",
        "квалифицирован", "портфел", "portfolio", "etf"};
    const std::vector<std::string> short_latin = {"fund", "etf"};

    const fs::path root{LSX_SOURCE_DIR};
    REQUIRE(fs::exists(root / "libs" / "taskmosaic"));

    std::vector<std::string> violations;
    std::size_t scanned = 0;
    for (const char* sub : {"include", "src"})
    {
        const fs::path dir = root / "libs" / "taskmosaic" / sub;
        std::error_code ec;
        if (!fs::exists(dir, ec)) continue;
        for (auto& entry : fs::recursive_directory_iterator(dir, ec))
        {
            if (!entry.is_regular_file()) continue;
            const std::string ext = entry.path().extension().string();
            if (ext != ".h" && ext != ".cpp") continue;
            ++scanned;
            const std::string text = ReadTextFile(entry.path());
            const std::string lower = NormalizeUtf8(text, false);
            const std::string lower_yo = NormalizeUtf8(text, true);
            for (const std::string& stem : stems)
            {
                const bool is_short_latin =
                    std::find(short_latin.begin(), short_latin.end(), stem) !=
                    short_latin.end();
                const bool hit = is_short_latin
                    ? (ContainsWord(lower, stem) || ContainsWord(lower_yo, stem))
                    : (lower.find(stem) != std::string::npos ||
                       lower_yo.find(stem) != std::string::npos);
                if (!hit) continue;
                violations.push_back(entry.path().string() + ": " + stem);
            }
        }
    }
    INFO("scanned " << scanned << " files");
    INFO("violations:\n" << [&] {
        std::string s;
        for (const auto& v : violations) s += v + "\n";
        return s;
    }());
    CHECK(scanned > 0);
    CHECK(violations.empty());
}

// GuidedAdvisoryDag — the domain-neutral advisory pipeline (host-only).
//
// One file, one target: every node of the 4-node DAG, its declarative config,
// the reference instantiation and the neutrality scan that keeps the library
// free of any single vertical's vocabulary. Spec:
// docs/superpowers/specs/2026-12-07-taskmosaic-guided-advisory-dag-design.md
#include <catch2/catch_test_macros.hpp>

#include <taskmosaic/advisory/catalog.h>
#include <taskmosaic/advisory/config.h>
#include <taskmosaic/advisory/engine.h>
#include <taskmosaic/advisory/extract.h>
#include <taskmosaic/advisory/guard.h>
#include <taskmosaic/advisory/solver.h>
#include <taskmosaic/advisory/template_renderer.h>
#include <taskmosaic/advisory/text.h>
#include <taskmosaic/advisory/value.h>

#include <algorithm>
#include <cctype>
#include <chrono>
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
    CHECK(NormalizeUtf8("  \u041f\u0420\u0418\u0412\u0415\u0422,   \u041c\u0438\u0440 \n") == "\u043f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440");
    CHECK(NormalizeUtf8("\u0401\u0436\u0438\u043a") == "\u0451\u0436\u0438\u043a");
    CHECK(NormalizeUtf8("\u0401\u0436\u0438\u043a", true) == "\u0435\u0436\u0438\u043a");
    CHECK(NormalizeUtf8("a\tb\r\nc") == "a b c");
    CHECK(NormalizeUtf8("") == "");
    CHECK(NormalizeUtf8("   ") == "");
}

TEST_CASE("advisory text: word boundaries", "[taskmosaic][advisory]")
{
    CHECK(FindPhrase("\u044f \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439 \u0438\u043d\u0432\u0435\u0441\u0442\u043e\u0440",
                     "\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439") == std::string::npos);
    CHECK(FindPhrase("\u044f \u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439 \u0438\u043d\u0432\u0435\u0441\u0442\u043e\u0440",
                     "\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439") == 3);
    CHECK(FindPhrase("\u043d\u0430 \u0434\u0432\u0430 \u0433\u043e\u0434\u0430", "\u0433\u043e\u0434") == std::string::npos);
    CHECK(FindPhrase("\u043d\u0430 \u0433\u043e\u0434 \u0432\u043f\u0435\u0440\u0451\u0434", "\u0433\u043e\u0434") == 5);
    CHECK(CountPhrase("\u0433\u043e\u0434, \u0433\u043e\u0434 \u0438 \u0435\u0449\u0451 \u0433\u043e\u0434", "\u0433\u043e\u0434") == 3);
    CHECK(CountPhrase("\u0433\u043e\u0434\u0430", "\u0433\u043e\u0434") == 0);
    // A phrase that starts the string and one that ends it are both bounded.
    CHECK(FindPhrase("\u0433\u043e\u0434", "\u0433\u043e\u0434") == 0);
    CHECK(CountPhrase("", "\u0433\u043e\u0434") == 0);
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
        "finmayak", "\u0444\u0438\u043d \u043c\u0430\u044f\u043a", "\u043f\u0438\u0444", "\u0431\u043f\u0438\u0444", "\u0444\u043e\u043d\u0434", "fund", "\u0438\u043d\u0432\u0435\u0441\u0442",
        "\u043e\u0431\u043b\u0438\u0433\u0430\u0446", "\u0430\u043a\u0446\u0438", "\u0434\u043e\u0445\u043e\u0434\u043d\u043e\u0441\u0442", "\u043e\u0444\u0437", "\u0437\u043e\u043b\u043e\u0442", "\u043f\u0440\u043e\u0441\u0430\u0434\u043a",
        "\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d", "\u043f\u043e\u0440\u0442\u0444\u0435\u043b", "portfolio", "etf"};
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

// ── Task 2: declarative config ─────────────────────────────────────────────

namespace {

const char* kSlotA =
    R"J({"key":"a","type":"integer","required":true,"label":"A","question":"A?",)J"
    R"J("regex":[{"pattern":"(\\d+)","multiplier":1}],)J"
    R"J("phrases":[{"phrase":"one","value":1}]})J";

const char* kCriterionA =
    R"J({"id":"c","weight":100,"kind":"numeric_range","field":"score",)J"
    R"J("direction":"higher_better","range":[0,10]})J";

const char* kGuardBanned = "\"banned_phrases\":[\"\u0433\u0430\u0440\u0430\u043d\u0442\u0438\u0440\u043e\u0432\u0430\u043d\u043d\"]";

/// The minimal valid document, with every knob exposed so one test can break
/// exactly one thing. Defaults are the frozen values later tasks rely on.
struct ConfigDoc
{
    std::string schema_version = "1";
    std::string slots = kSlotA;
    std::string catalog_fields = R"([{"key":"score","type":"float"}])";
    std::string constraints = "";
    std::string criteria = kCriterionA;
    std::string top_k = "3";
    std::string diversification = "{}";
    std::string guard_ident = R"("[A-Z]{2,6}")";
    std::string guard_number = R"("\\d+(?:[.,]\\d+)?")";
    std::string guard_banned = kGuardBanned;
    std::string extra_identifiers = "[]";
    std::string disclaimer = "\"\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f\"";
    std::string tolerance = "0";
    std::string retries = "1";
    std::string clarifier_limit = "2";
    std::string reply_template = R"("x{{disclaimer}}")";
    std::string objection_template = R"("y{{disclaimer}}")";
    std::string fallback_template = R"("z{{disclaimer}}")";

    std::string Render() const
    {
        std::string s;
        s += R"({"schema_version":)" + schema_version;
        s += R"(,"domain":{"id":"d","title":"t"})";
        s += R"(,"slots":[)" + slots + "]";
        s += R"(,"catalog":{"fields":)" + catalog_fields + "}";
        s += R"(,"hard_constraints":[)" + constraints + "]";
        s += R"(,"scoring":{"criteria":[)" + criteria + R"(],"top_k":)" +
             top_k + R"(,"diversification":)" + diversification + "}";
        s += R"(,"guard":{"identifier_pattern":)" + guard_ident +
             R"(,"number_pattern":)" + guard_number +
             R"(,"extra_identifiers":)" + extra_identifiers +
             R"(,"number_tolerance_micros":)" + tolerance +
             "," + guard_banned + R"(,"required_disclaimer":)" + disclaimer + "}";
        s += R"(,"render":{"max_retries":)" + retries +
             R"(,"clarifier_limit":)" + clarifier_limit +
             R"(,"reply_template":)" + reply_template +
             R"(,"objection_template":)" + objection_template +
             R"(,"fallback_template":)" + fallback_template + "}}";
        return s;
    }
};

std::string Joined(const std::vector<ConfigError>& errs)
{
    std::string s;
    for (const auto& e : errs) s += e.path + ": " + e.message + "\n";
    return s;
}

std::vector<ConfigError> ErrorsFor(const ConfigDoc& doc)
{
    AdvisoryConfig cfg;
    std::vector<ConfigError> errs;
    ParseAdvisoryConfig(doc.Render(), cfg, errs);
    return errs;
}

void ExpectPath(const ConfigDoc& doc, const std::string& want)
{
    const std::vector<ConfigError> errs = ErrorsFor(doc);
    std::string joined;
    for (const auto& e : errs) joined += e.path + ": " + e.message + "\n";
    INFO(joined);
    REQUIRE_FALSE(errs.empty());
    bool found = false;
    for (const auto& e : errs)
        if (e.path.find(want) != std::string::npos) found = true;
    CHECK(found);
}

}  // namespace

TEST_CASE("advisory config: minimal document parses", "[taskmosaic][advisory]")
{
    const ConfigDoc doc;
    AdvisoryConfig cfg;
    std::vector<ConfigError> errs;
    const bool ok = ParseAdvisoryConfig(doc.Render(), cfg, errs);
    INFO(Joined(errs));
    REQUIRE(ok);
    CHECK(errs.empty());
    CHECK(cfg.schema_version == 1);
    CHECK(cfg.domain.id == "d");
    REQUIRE(cfg.slots.size() == 1);
    CHECK(cfg.slots[0].type == SlotType::kInteger);
    CHECK(cfg.slots[0].required);
    REQUIRE(cfg.slots[0].phrases.size() == 1);
    CHECK(cfg.slots[0].phrases[0].first == "one");
    CHECK(std::get<std::int64_t>(cfg.slots[0].phrases[0].second) == 1);
    REQUIRE(cfg.catalog.fields.size() == 1);
    CHECK(cfg.catalog.fields[0].type == SlotType::kFloat);
    REQUIRE(cfg.scoring.criteria.size() == 1);
    CHECK(cfg.scoring.criteria[0].weight == 100);
    CHECK(cfg.scoring.top_k == 3);
    CHECK(cfg.render.max_retries == 1);
    CHECK(cfg.guard.required_disclaimer == "\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f");
    REQUIRE(cfg.FindSlot("a") != nullptr);
    CHECK(cfg.FindSlot("b") == nullptr);
    CHECK(cfg.FindCatalogField("score") != nullptr);
    CHECK(cfg.FindCatalogField("nope") == nullptr);
}

TEST_CASE("advisory config: validation rejects with a document path",
          "[taskmosaic][advisory]")
{
    {   // invalid JSON
        AdvisoryConfig cfg;
        std::vector<ConfigError> errs;
        CHECK_FALSE(ParseAdvisoryConfig("{", cfg, errs));
        REQUIRE_FALSE(errs.empty());
        CHECK(errs[0].path == "json");
    }
    {   // unsupported schema version
        ConfigDoc d;
        d.schema_version = "2";
        ExpectPath(d, "schema_version");
    }
    {   // unknown slot type
        ConfigDoc d;
        d.slots = R"({"key":"a","type":"decimal","label":"A","question":"A?"})";
        ExpectPath(d, "slots[0].type");
    }
    {   // duplicate slot key
        ConfigDoc d;
        d.slots = std::string(kSlotA) + "," + kSlotA;
        ExpectPath(d, "slots[1].key");
    }
    {   // a required slot must ask something
        ConfigDoc d;
        d.slots = R"({"key":"a","type":"integer","required":true,"label":"A"})";
        ExpectPath(d, "slots[0].question");
    }
    {   // an enum slot needs its members
        ConfigDoc d;
        d.slots = R"J({"key":"a","type":"enum","required":true,"label":"A",)J"
                  R"("question":"A?"})";
        ExpectPath(d, "slots[0].values");
    }
    {   // a phrase may not name a member the enum does not declare
        ConfigDoc d;
        d.slots = R"J({"key":"a","type":"enum","required":true,"label":"A",)J"
                  R"J("question":"A?","values":["one","two"],)J"
                  R"("phrases":[{"phrase":"one","value":1}]})";
        ExpectPath(d, "slots[0].phrases[0].value");
    }
    {   // an uncompilable numeric rule is a config bug, not a runtime surprise
        ConfigDoc d;
        d.slots = R"J({"key":"a","type":"integer","label":"A","question":"A?",)J"
                  R"("regex":[{"pattern":"(\\d+"}]})";
        ExpectPath(d, "slots[0].regex[0].pattern");
    }
    {   // weights are integer points that must total 100
        ConfigDoc d;
        d.criteria = R"J({"id":"c","weight":90,"kind":"numeric_range",)J"
                     R"("field":"score","direction":"higher_better","range":[0,10]})";
        ExpectPath(d, "scoring.criteria");
    }
    {   // top_k must be positive
        ConfigDoc d;
        d.top_k = "0";
        ExpectPath(d, "scoring.top_k");
    }
    {   // a criterion may only score a declared catalogue field
        ConfigDoc d;
        d.criteria = R"J({"id":"c","weight":100,"kind":"numeric_range",)J"
                     R"("field":"nope","direction":"higher_better","range":[0,10]})";
        ExpectPath(d, "scoring.criteria[0].field");
    }
    {   // a numeric range cannot score a string field
        ConfigDoc d;
        d.catalog_fields = R"([{"key":"score","type":"string"}])";
        ExpectPath(d, "scoring.criteria[0].kind");
    }
    {   // a client_cap criterion must name a declared slot
        ConfigDoc d;
        d.criteria = R"J({"id":"c","weight":100,"kind":"client_cap",)J"
                     R"("field":"score","slot":"nope"})";
        ExpectPath(d, "scoring.criteria[0].slot");
    }
    {   // diversification needs a positive cap and a declared field
        ConfigDoc d;
        d.diversification = R"({"field":"score","max_per_group":0})";
        ExpectPath(d, "scoring.diversification.max_per_group");
    }
    {   // a hard constraint must compare a declared field
        ConfigDoc d;
        d.constraints = R"J({"id":"k","reason":"r","check":{"field":"nope",)J"
                        R"("op":"eq","value":1}})";
        ExpectPath(d, "hard_constraints[0].check.field");
    }
    {   // ... and name exactly one right-hand side
        ConfigDoc d;
        d.constraints = R"J({"id":"k","reason":"r","check":{"field":"score",)J"
                        R"("op":"eq"}})";
        ExpectPath(d, "hard_constraints[0].check");
    }
    {   // ... or a declared client slot
        ConfigDoc d;
        d.constraints = R"J({"id":"k","reason":"r","check":{"field":"score",)J"
                        R"("op":"eq","slot":"nope"}})";
        ExpectPath(d, "hard_constraints[0].check.slot");
    }
    {   // an unknown operator is refused
        ConfigDoc d;
        d.constraints = R"J({"id":"k","reason":"r","check":{"field":"score",)J"
                        R"("op":"approximately","value":1}})";
        ExpectPath(d, "hard_constraints[0].check.op");
    }
    {   // a guard with no banned list can never fire
        ConfigDoc d;
        d.guard_banned = R"("banned_phrases":[])";
        ExpectPath(d, "guard.banned_phrases");
    }
    {   // the disclaimer is the one text the guard insists on
        ConfigDoc d;
        d.disclaimer = R"("")";
        ExpectPath(d, "guard.required_disclaimer");
    }
    {   // a negative retry budget is nonsense
        ConfigDoc d;
        d.retries = "-1";
        ExpectPath(d, "render.max_retries");
    }
    {   // the render templates are what the caller sees; they are not optional
        ConfigDoc d;
        d.reply_template = R"("")";
        ExpectPath(d, "render.reply_template");
    }
    {   // at most one question is still "at most two"
        ConfigDoc d;
        d.clarifier_limit = "0";
        ExpectPath(d, "render.clarifier_limit");
    }
}

TEST_CASE("advisory config: banned phrases and phrase tables are stored normalised",
          "[taskmosaic][advisory]")
{
    ConfigDoc d;
    d.guard_banned = "\"banned_phrases\":[\"\u0413\u0410\u0420\u0410\u041d\u0422\u0418\u0420\u041e\u0412\u0410\u041d\u041d\",\"  \u041f\u043e\u043a\u0443\u043f\u0430\u0439\u0442\u0435   \u0442\u043e\u043b\u044c\u043a\u043e \"]";
    d.slots = R"J({"key":"a","type":"integer","label":"A","question":"A?",)J"
              "\"phrases\":[{\"phrase\":\"\u0414\u0432\u0430 \u0413\u043e\u0434\u0430\",\"value\":24}]}";
    AdvisoryConfig cfg;
    std::vector<ConfigError> errs;
    const bool ok = ParseAdvisoryConfig(d.Render(), cfg, errs);
    INFO(Joined(errs));
    REQUIRE(ok);
    CHECK(cfg.guard.banned_phrases[0] == "\u0433\u0430\u0440\u0430\u043d\u0442\u0438\u0440\u043e\u0432\u0430\u043d\u043d");
    CHECK(cfg.guard.banned_phrases[1] == "\u043f\u043e\u043a\u0443\u043f\u0430\u0439\u0442\u0435 \u0442\u043e\u043b\u044c\u043a\u043e");
    CHECK(cfg.slots[0].phrases[0].first == "\u0434\u0432\u0430 \u0433\u043e\u0434\u0430");
}

// ── Task 3: declarative catalogue ──────────────────────────────────────────

namespace {

/// The config a catalogue is parsed against: one required float, one group
/// string, and a diversification cap on the group.
ConfigDoc CatalogConfigDoc()
{
    ConfigDoc d;
    d.catalog_fields =
        R"J([{"key":"score","type":"float","required":true},)J"
        R"J({"key":"g","type":"string"}])J";
    d.diversification = R"J({"field":"g","max_per_group":2})J";
    return d;
}

const char* kCatalogDoc =
    R"J({"schema_version":1,"items":[)J"
    R"J({"id":"A1","ticker":"AAA","name":"Alpha","score":1.5,"g":"g1",)J"
    R"J("pros":["p1","p2"],"cons":["c1"]},)J"
    R"J({"id":"A2","ticker":"BBB","name":"Beta","score":2.5,"g":"g2"},)J"
    R"J({"id":"A3","ticker":"CCC","name":"Gamma","score":3.5,"g":"g1"}]})J";

AdvisoryConfig CatalogConfig()
{
    AdvisoryConfig cfg;
    std::vector<ConfigError> errs;
    const ConfigDoc doc = CatalogConfigDoc();
    const bool ok = ParseAdvisoryConfig(doc.Render(), cfg, errs);
    INFO(Joined(errs));
    INFO(doc.Render());
    REQUIRE(ok);
    return cfg;
}

std::vector<ConfigError> CatalogErrors(const std::string& doc)
{
    Catalog cat;
    std::vector<ConfigError> errs;
    ParseCatalog(doc, CatalogConfig(), cat, errs);
    return errs;
}

void ExpectCatalogPath(const std::string& doc, const std::string& want)
{
    const std::vector<ConfigError> errs = CatalogErrors(doc);
    INFO("doc: " << doc);
    INFO(Joined(errs));
    REQUIRE_FALSE(errs.empty());
    bool found = false;
    for (const auto& e : errs)
        if (e.path.find(want) != std::string::npos) found = true;
    CHECK(found);
}

}  // namespace

TEST_CASE("advisory catalog: parses declared fields and derives the group",
          "[taskmosaic][advisory]")
{
    Catalog cat;
    std::vector<ConfigError> errs;
    const bool ok = ParseCatalog(kCatalogDoc, CatalogConfig(), cat, errs);
    INFO(Joined(errs));
    REQUIRE(ok);
    REQUIRE(cat.items.size() == 3);

    const CatalogItem& a = cat.items[0];
    CHECK(a.index == 0);
    CHECK(a.id == "A1");
    CHECK(a.token == "AAA");
    CHECK(a.label == "Alpha");
    CHECK(a.group == "g1");
    REQUIRE(a.pros.size() == 2);
    CHECK(a.pros[1] == "p2");
    REQUIRE(a.cons.size() == 1);
    CHECK(a.cons[0] == "c1");

    const AdvisoryValue* score = cat.Get(a, "score");
    REQUIRE(score != nullptr);
    CHECK(ToMicros(std::get<double>(*score)) == 1500000);
    CHECK(cat.Get(a, "nope") == nullptr);

    CHECK(cat.items[1].group == "g2");
    REQUIRE(cat.FindByToken("BBB") != nullptr);
    CHECK(cat.FindByToken("BBB")->index == 1);
    REQUIRE(cat.FindById("A3") != nullptr);
    CHECK(cat.FindById("A3")->index == 2);
    CHECK(cat.FindById("nope") == nullptr);
    CHECK(cat.FindByToken("nope") == nullptr);
}

TEST_CASE("advisory catalog: rejects malformed items with a document path",
          "[taskmosaic][advisory]")
{
    {   // invalid JSON
        Catalog cat;
        std::vector<ConfigError> errs;
        CHECK_FALSE(ParseCatalog("{", CatalogConfig(), cat, errs));
        REQUIRE_FALSE(errs.empty());
        CHECK(errs[0].path == "json");
    }
    {   // a required declared field is missing
        ExpectCatalogPath(
            R"J({"items":[{"id":"A1","ticker":"AAA","score":1.5},)J"
            R"J({"id":"A2","ticker":"BBB"}]})J",
            "items[1].score");
    }
    {   // a declared float cannot hold a string
        ExpectCatalogPath(
            R"J({"items":[{"id":"A1","ticker":"AAA","score":"high"}]})J",
            "items[0].score");
    }
    {   // identity is unique
        ExpectCatalogPath(
            R"J({"items":[{"id":"A1","ticker":"AAA","score":1},)J"
            R"J({"id":"A1","ticker":"BBB","score":2}]})J",
            "items[1].id");
    }
    {   // ... including the token
        ExpectCatalogPath(
            R"J({"items":[{"id":"A1","ticker":"AAA","score":1},)J"
            R"J({"id":"A2","ticker":"AAA","score":2}]})J",
            "items[1].ticker");
    }
    {   // an item with no identity cannot be referenced by the guard
        ExpectCatalogPath(
            R"J({"items":[{"score":1}]})J",
            "items[0].id");
    }
    {   // pros is a list of strings or it is a config bug
        ExpectCatalogPath(
            R"J({"items":[{"id":"A1","ticker":"AAA","score":1,"pros":[1,2]}]})J",
            "items[0].pros");
    }
}

// ── Task 4: SlotExtractorNode ──────────────────────────────────────────────

namespace {

const char* kSlotHorizon = "{\"key\":\"horizon_months\",\"type\":\"integer\",\"required\":true,\"label\":\"\u0441\u0440\u043e\u043a\",\"question\":\"\u041d\u0430 \u043a\u0430\u043a\u043e\u0439 \u0441\u0440\u043e\u043a?\",\"min\":1,\"max\":120,\"regex\":[{\"pattern\":\"(\\\\d+)\\\\s*(?:\u0433\u043e\u0434\\\\w*|\u043b\u0435\u0442\\\\w*)\",\"multiplier\":12}],\"phrases\":[{\"phrase\":\"\u043f\u043e\u043b\u0433\u043e\u0434\u0430\",\"value\":6},{\"phrase\":\"\u0434\u0432\u0430 \u0433\u043e\u0434\u0430\",\"value\":24},{\"phrase\":\"\u0433\u043e\u0434\",\"value\":12}]}";

const char* kSlotTolerance = "{\"key\":\"tolerance\",\"type\":\"float\",\"required\":true,\"label\":\"\u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430\",\"question\":\"\u041a\u0430\u043a\u0430\u044f \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 \u0442\u0435\u0440\u043f\u0438\u043c\u0430?\",\"min\":0,\"max\":100,\"regex\":[{\"pattern\":\"(\\\\d+(?:[.,]\\\\d+)?)\\\\s*(?:\u043f\u0440\u043e\u0446\u0435\u043d\u0442\\\\w*|%)\",\"multiplier\":1}]}";

const char* kSlotQualification = "{\"key\":\"qualification\",\"type\":\"enum\",\"required\":true,\"label\":\"\u0441\u0442\u0430\u0442\u0443\u0441\",\"question\":\"\u0412\u044b \u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439?\",\"values\":[\"qualified\",\"unqualified\"],\"phrases\":[{\"phrase\":\"\u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439\",\"value\":\"unqualified\"},{\"phrase\":\"\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439\",\"value\":\"qualified\"}]}";

const char* kSlotNote = "{\"key\":\"note\",\"type\":\"string\",\"label\":\"\u0437\u0430\u043c\u0435\u0442\u043a\u0430\",\"question\":\"\u0417\u0430\u043c\u0435\u0442\u043a\u0430?\",\"phrases\":[{\"phrase\":\"\u0441\u0440\u043e\u0447\u043d\u043e\",\"value\":\"urgent\"}]}";

const char* kSlotAware = "{\"key\":\"market_aware\",\"type\":\"boolean\",\"label\":\"\u043e\u043f\u044b\u0442\",\"question\":\"\u0415\u0441\u0442\u044c \u043e\u043f\u044b\u0442?\",\"phrases\":[{\"phrase\":\"\u0434\u0430\",\"value\":true},{\"phrase\":\"\u043d\u0435\u0442\",\"value\":false}]}";

AdvisoryConfig ExtractConfig(const std::string& slots)
{
    ConfigDoc d;
    d.slots = slots;
    AdvisoryConfig cfg;
    std::vector<ConfigError> errs;
    const bool ok = ParseAdvisoryConfig(d.Render(), cfg, errs);
    INFO(Joined(errs));
    INFO(d.Render());
    REQUIRE(ok);
    return cfg;
}

AdvisoryConfig FullExtractConfig()
{
    return ExtractConfig(std::string(kSlotHorizon) + "," + kSlotTolerance +
                         "," + kSlotQualification + "," + kSlotNote + "," +
                         kSlotAware);
}

std::int64_t AsInt(const SlotMap& slots, const std::string& key)
{
    const auto it = slots.find(key);
    REQUIRE(it != slots.end());
    return std::get<std::int64_t>(it->second);
}

std::string AsStr(const SlotMap& slots, const std::string& key)
{
    const auto it = slots.find(key);
    REQUIRE(it != slots.end());
    return std::get<std::string>(it->second);
}

}  // namespace

TEST_CASE("advisory extract: integer multiplier and comma decimal",
          "[taskmosaic][advisory]")
{
    const AdvisoryConfig cfg = FullExtractConfig();
    SlotMap slots;
    bool sticky = false;
    const ExtractionResult r =
        ExtractSlots("\u0445\u043e\u0447\u0443 \u043d\u0430 5 \u043b\u0435\u0442, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 \u0434\u043e 20,5 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u0430", slots, cfg, sticky);
    CHECK(AsInt(slots, "horizon_months") == 60);
    const auto tol = slots.find("tolerance");
    REQUIRE(tol != slots.end());
    CHECK(ToMicros(std::get<double>(tol->second)) == 20500000);
    CHECK(r.changed);
    REQUIRE(r.matches.size() >= 2);
    CHECK(r.matches[0].slot == "horizon_months");
    CHECK(r.matches[0].from_regex);
    CHECK_FALSE(r.matches[0].clamped);
}

TEST_CASE("advisory extract: longest phrase wins and a suffix is not a match",
          "[taskmosaic][advisory]")
{
    const AdvisoryConfig cfg = FullExtractConfig();
    SlotMap slots;
    bool sticky = false;

    // "\u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439" must not also satisfy "\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439".
    ExtractSlots("\u044f \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439", slots, cfg, sticky);
    CHECK(AsStr(slots, "qualification") == "unqualified");

    // "\u0434\u0432\u0430 \u0433\u043e\u0434\u0430" (24) beats the bare "\u0433\u043e\u0434" (12).
    ExtractSlots("\u043d\u0430 \u0434\u0432\u0430 \u0433\u043e\u0434\u0430", slots, cfg, sticky);
    CHECK(AsInt(slots, "horizon_months") == 24);
}

TEST_CASE("advisory extract: a correction replaces the earlier value",
          "[taskmosaic][advisory]")
{
    const AdvisoryConfig cfg = FullExtractConfig();
    SlotMap slots;
    bool sticky = false;
    ExtractionResult r = ExtractSlots("\u043d\u0430 2 \u0433\u043e\u0434\u0430", slots, cfg, sticky);
    CHECK(AsInt(slots, "horizon_months") == 24);
    CHECK(r.changed);

    r = ExtractSlots("\u043d\u0435\u0442, \u043b\u0443\u0447\u0448\u0435 \u043d\u0430 7 \u043b\u0435\u0442", slots, cfg, sticky);
    CHECK(AsInt(slots, "horizon_months") == 84);
    CHECK(r.changed);
    // "\u043d\u0435\u0442" is a declared boolean phrase too, so the count is not asserted; the
    // horizon match is what the correction is about.
    bool horizon_seen = false;
    for (const SlotMatch& m : r.matches)
        if (m.slot == "horizon_months")
        {
            horizon_seen = true;
            CHECK(m.matched_text == "7 \u043b\u0435\u0442");
        }
    CHECK(horizon_seen);

    // A turn that repeats the same value changes nothing.
    r = ExtractSlots("\u043d\u0430 7 \u043b\u0435\u0442", slots, cfg, sticky);
    CHECK_FALSE(r.changed);
}

TEST_CASE("advisory extract: clamping keeps the value and records it",
          "[taskmosaic][advisory]")
{
    const AdvisoryConfig cfg = FullExtractConfig();
    SlotMap slots;
    bool sticky = false;
    const ExtractionResult r = ExtractSlots("\u043d\u0430 300 \u043b\u0435\u0442", slots, cfg, sticky);
    CHECK(AsInt(slots, "horizon_months") == 120);  // 3600 clamped to the max
    REQUIRE(r.matches.size() == 1);
    CHECK(r.matches[0].clamped);
    CHECK(r.matches[0].before_clamp == 3600.0);
}

TEST_CASE("advisory extract: missing required slots keep declaration order",
          "[taskmosaic][advisory]")
{
    const AdvisoryConfig cfg = FullExtractConfig();
    SlotMap slots;
    bool sticky = false;
    ExtractionResult r = ExtractSlots("", slots, cfg, sticky);
    REQUIRE(r.missing_required_slots.size() == 3);
    CHECK(r.missing_required_slots[0] == "horizon_months");
    CHECK(r.missing_required_slots[1] == "tolerance");
    CHECK(r.missing_required_slots[2] == "qualification");
    CHECK_FALSE(r.changed);

    r = ExtractSlots("\u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 15 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432", slots, cfg, sticky);
    REQUIRE(r.missing_required_slots.size() == 2);
    CHECK(r.missing_required_slots[0] == "horizon_months");
    CHECK(r.missing_required_slots[1] == "qualification");
}

TEST_CASE("advisory extract: explain-from-scratch is sticky, objection is not",
          "[taskmosaic][advisory]")
{
    ConfigDoc d;
    d.slots = std::string(kSlotHorizon);
    d.constraints = "";
    AdvisoryConfig cfg;
    std::vector<ConfigError> errs;
    REQUIRE(ParseAdvisoryConfig(d.Render(), cfg, errs));
    cfg.explain.phrases = {NormalizeUtf8("\u043d\u0438\u0447\u0435\u0433\u043e \u043d\u0435 \u043f\u043e\u043d\u0438\u043c\u0430\u044e")};
    cfg.objection.phrases = {NormalizeUtf8("\u0430 \u0435\u0441\u043b\u0438 \u0440\u044b\u043d\u043e\u043a \u0443\u043f\u0430\u0434\u0451\u0442")};
    cfg.objection.answer = "\u043f\u0430\u0434\u0435\u043d\u0438\u0435 \u0432\u043e\u0437\u043c\u043e\u0436\u043d\u043e";

    SlotMap slots;
    bool sticky = false;
    ExtractionResult r =
        ExtractSlots("\u044f \u043d\u0438\u0447\u0435\u0433\u043e \u043d\u0435 \u043f\u043e\u043d\u0438\u043c\u0430\u044e", slots, cfg, sticky);
    CHECK(r.wants_explanation);
    CHECK(sticky);

    r = ExtractSlots("\u043d\u0430 3 \u0433\u043e\u0434\u0430", slots, cfg, sticky);
    CHECK(r.wants_explanation);  // session memory
    CHECK_FALSE(r.objection);

    r = ExtractSlots("\u0430 \u0435\u0441\u043b\u0438 \u0440\u044b\u043d\u043e\u043a \u0443\u043f\u0430\u0434\u0435\u0442?", slots, cfg, sticky);
    CHECK(r.objection);  // folded \u0451: "\u0443\u043f\u0430\u0434\u0451\u0442" and "\u0443\u043f\u0430\u0434\u0435\u0442" are the same phrase
    CHECK(r.objection_answer == "\u043f\u0430\u0434\u0435\u043d\u0438\u0435 \u0432\u043e\u0437\u043c\u043e\u0436\u043d\u043e");
}

TEST_CASE("advisory extract: boolean and string slots", "[taskmosaic][advisory]")
{
    const AdvisoryConfig cfg = FullExtractConfig();
    SlotMap slots;
    bool sticky = false;
    ExtractSlots("\u043e\u043f\u044b\u0442 \u0435\u0441\u0442\u044c, \u0434\u0430. \u0438 \u0441\u0440\u043e\u0447\u043d\u043e", slots, cfg, sticky);
    const auto aware = slots.find("market_aware");
    REQUIRE(aware != slots.end());
    CHECK(std::get<bool>(aware->second));
    CHECK(AsStr(slots, "note") == "urgent");
}

// ── Task 5: DeterministicConstraintSolverNode ──────────────────────────────

namespace {

const char* kSolveFields = R"J([{"key":"cost","type":"float","required":true},{"key":"horizon","type":"integer","required":true},{"key":"is_qual_only","type":"boolean","required":true},{"key":"group","type":"string","required":true}])J";

const char* kSolveCatalog = R"J({"items":[{"id":"A1","ticker":"AAA","name":"Alpha","cost":0.0,"horizon":12,"is_qual_only":false,"group":"x"},{"id":"A2","ticker":"BBB","name":"Beta","cost":1.5,"horizon":24,"is_qual_only":false,"group":"y"},{"id":"A3","ticker":"CCC","name":"Gamma","cost":3.0,"horizon":6,"is_qual_only":false,"group":"x"},{"id":"A4","ticker":"DDD","name":"Delta","cost":0.1,"horizon":6,"is_qual_only":true,"group":"z"}]})J";

const char* kSolveCatalogThree = R"J({"items":[{"id":"A1","ticker":"AAA","name":"Alpha","cost":0.0,"horizon":12,"is_qual_only":false,"group":"x"},{"id":"A2","ticker":"BBB","name":"Beta","cost":1.5,"horizon":24,"is_qual_only":false,"group":"y"},{"id":"A3","ticker":"CCC","name":"Gamma","cost":3.0,"horizon":6,"is_qual_only":false,"group":"x"}]})J";

const char* kSolveSlots = R"J({"key":"qualification","type":"enum","required":true,"label":"status","question":"status?","values":["qualified","unqualified"]},{"key":"horizon_months","type":"integer","required":true,"label":"horizon","question":"horizon?"})J";

const char* kSolveConstraints = R"J({"id":"availability","reason":"not available","when":{"slot":"qualification","op":"eq","value":"unqualified"},"check":{"field":"is_qual_only","op":"eq","value":false}},{"id":"horizon_fit","reason":"horizon too long","check":{"field":"horizon","op":"le","slot":"horizon_months"}})J";

const char* kSolveCriteria = R"J({"id":"cost","label":"cost","weight":30,"kind":"numeric_range","field":"cost","direction":"lower_better","range":[0,3]},{"id":"horizon","label":"horizon","weight":70,"kind":"client_cap","field":"horizon","slot":"horizon_months","cap_range":12})J";

struct SolveSetup
{
    AdvisoryConfig cfg;
    Catalog catalog;
};

SolveSetup MakeSolveSetup(const std::string& criteria = kSolveCriteria,
                          const std::string& constraints = kSolveConstraints,
                          int max_per_group = 1, int top_k = 2,
                          const std::string& catalog_doc = kSolveCatalog,
                          const std::string& fields = kSolveFields,
                          const std::string& slots_doc = kSolveSlots)
{
    ConfigDoc d;
    d.slots = slots_doc;
    d.catalog_fields = fields;
    d.criteria = criteria;
    d.constraints = constraints;
    d.top_k = std::to_string(top_k);
    d.diversification = R"J({"field":"group","max_per_group":)J" +
        std::to_string(max_per_group) + "}";

    SolveSetup setup;
    std::vector<ConfigError> errs;
    const bool ok = ParseAdvisoryConfig(d.Render(), setup.cfg, errs);
    INFO(Joined(errs));
    INFO(d.Render());
    REQUIRE(ok);
    const bool cat_ok = ParseCatalog(catalog_doc, setup.cfg, setup.catalog, errs);
    INFO(Joined(errs));
    REQUIRE(cat_ok);
    return setup;
}

SlotMap SolveSlots(const std::string& qualification, std::int64_t horizon)
{
    SlotMap slots;
    slots["qualification"] = qualification;
    slots["horizon_months"] = horizon;
    return slots;
}

std::vector<std::string> RankedIds(const DecisionEvidence& ev)
{
    std::vector<std::string> ids;
    for (const ScoredItem& item : ev.ranked) ids.push_back(item.item->id);
    return ids;
}

std::vector<std::string> TopIds(const DecisionEvidence& ev)
{
    std::vector<std::string> ids;
    for (const ScoredItem& item : ev.top) ids.push_back(item.item->id);
    return ids;
}

bool HasNote(const DecisionEvidence& ev, const std::string& needle)
{
    for (const std::string& note : ev.notes)
        if (note.find(needle) != std::string::npos) return true;
    return false;
}

}  // namespace

TEST_CASE("advisory solver: hard constraints reject and say why",
          "[taskmosaic][advisory]")
{
    SolveSetup setup = MakeSolveSetup();
    const DecisionEvidence ev =
        Solve(SolveSlots("unqualified", 12), setup.catalog, setup.cfg);

    // Rejections are reported in catalogue order, each with its own constraint.
    REQUIRE(ev.rejected.size() == 2);
    CHECK(ev.rejected[0].item_id == "A2");
    CHECK(ev.rejected[0].constraint_id == "horizon_fit");
    CHECK(ev.rejected[0].reason == "horizon too long");
    CHECK(ev.rejected[1].item_id == "A4");
    CHECK(ev.rejected[1].constraint_id == "availability");
    CHECK(ev.rejected[1].reason == "not available");
    CHECK(ev.catalog_size == 4);
    CHECK(ev.ranked.size() == 2);

    // A qualified client makes the qualified-only item eligible again; the
    // horizon constraint still applies to it.
    const DecisionEvidence qual =
        Solve(SolveSlots("qualified", 12), setup.catalog, setup.cfg);
    REQUIRE(qual.rejected.size() == 1);
    CHECK(qual.rejected[0].item_id == "A2");
    CHECK(qual.ranked.size() == 3);

    // With room for the long horizon, nothing is filtered at all.
    const DecisionEvidence long_h =
        Solve(SolveSlots("qualified", 24), setup.catalog, setup.cfg);
    CHECK(long_h.rejected.empty());
    CHECK(long_h.ranked.size() == 4);

    // A short horizon rejects everything that does not fit it.
    const DecisionEvidence short_h =
        Solve(SolveSlots("qualified", 6), setup.catalog, setup.cfg);
    REQUIRE(short_h.rejected.size() == 2);
    CHECK(short_h.rejected[0].item_id == "A1");
    CHECK(short_h.rejected[0].constraint_id == "horizon_fit");
    CHECK(short_h.rejected[1].item_id == "A2");
}

TEST_CASE("advisory solver: totals are exact integer micros",
          "[taskmosaic][advisory]")
{
    // No hard constraints here: this case is about the arithmetic, and the
    // client_cap criterion (not a filter) is what separates the items.
    SolveSetup setup = MakeSolveSetup(kSolveCriteria, "", 1, 2,
                                      kSolveCatalogThree);
    const DecisionEvidence ev =
        Solve(SolveSlots("unqualified", 12), setup.catalog, setup.cfg);

    CHECK(RankedIds(ev) == std::vector<std::string>{"A1", "A3", "A2"});
    REQUIRE(ev.ranked.size() == 3);
    CHECK(ev.ranked[0].total_micros == 1000000);
    CHECK(ev.ranked[1].total_micros == 700000);
    CHECK(ev.ranked[2].total_micros == 150000);

    const ScoredItem& beta = ev.ranked[2];
    REQUIRE(beta.breakdown.size() == 2);
    CHECK(beta.breakdown[0].criterion_id == "cost");
    CHECK(beta.breakdown[0].weight_micros == 300000);
    CHECK(beta.breakdown[0].norm_micros == 500000);
    CHECK(beta.breakdown[0].contribution_micros == 150000);
    CHECK(beta.breakdown[1].criterion_id == "horizon");
    CHECK(beta.breakdown[1].norm_micros == 0);
    CHECK(beta.breakdown[1].contribution_micros == 0);
    CHECK(ev.active_weight_micros == 1000000);
}

TEST_CASE("advisory solver: contributions sum to the total",
          "[taskmosaic][advisory]")
{
    SolveSetup setup = MakeSolveSetup(kSolveCriteria, "", 1, 2,
                                      kSolveCatalogThree);
    const DecisionEvidence ev =
        Solve(SolveSlots("unqualified", 12), setup.catalog, setup.cfg);
    for (const ScoredItem& item : ev.ranked)
    {
        std::int64_t sum = 0;
        for (const CriterionScore& c : item.breakdown)
            sum += c.contribution_micros;
        const std::int64_t expected =
            (sum * 1000000 + ev.active_weight_micros / 2) /
            ev.active_weight_micros;
        CHECK(expected == item.total_micros);
    }
}

TEST_CASE("advisory solver: an optional criterion redistributes its weight",
          "[taskmosaic][advisory]")
{
    // cost 30 + horizon 50 + an optional match 20 whose slot is unset.
    const char* criteria = R"J({"id":"cost","weight":30,"kind":"numeric_range","field":"cost","direction":"lower_better","range":[0,3]},{"id":"horizon","weight":50,"kind":"client_cap","field":"horizon","slot":"horizon_months","cap_range":12},{"id":"pref","weight":20,"kind":"match","field":"group","slot":"asset_preference","optional":true})J";
    const char* slots = R"J({"key":"qualification","type":"enum","required":true,"label":"status","question":"status?","values":["qualified","unqualified"]},{"key":"horizon_months","type":"integer","required":true,"label":"horizon","question":"horizon?"},{"key":"asset_preference","type":"enum","label":"pref","question":"pref?","values":["x","y","z"]})J";
    SolveSetup setup = MakeSolveSetup(criteria, kSolveConstraints, 1, 2,
                                      kSolveCatalog, kSolveFields, slots);

    const DecisionEvidence ev =
        Solve(SolveSlots("unqualified", 12), setup.catalog, setup.cfg);
    CHECK(ev.active_weight_micros == 800000);  // 30 + 50 points
    REQUIRE_FALSE(ev.ranked.empty());
    CHECK(ev.ranked[0].item->id == "A1");
    CHECK(ev.ranked[0].total_micros == 1000000);  // not 800000: scaled to 100

    // With the optional slot answered, its 20 points participate.
    SlotMap answered = SolveSlots("unqualified", 12);
    answered["asset_preference"] = std::string("x");
    const DecisionEvidence with_pref =
        Solve(answered, setup.catalog, setup.cfg);
    CHECK(with_pref.active_weight_micros == 1000000);
    CHECK(with_pref.ranked[0].item->id == "A1");
}

TEST_CASE("advisory solver: diversification caps groups and relaxes with a note",
          "[taskmosaic][advisory]")
{
    SolveSetup setup = MakeSolveSetup(kSolveCriteria, "", 1, 2,
                                      kSolveCatalogThree);
    const DecisionEvidence ev =
        Solve(SolveSlots("unqualified", 12), setup.catalog, setup.cfg);
    // x, x, y already rank as A1, A3, A2; the cap is one per group.
    CHECK(TopIds(ev) == std::vector<std::string>{"A1", "A2"});
    CHECK_FALSE(HasNote(ev, "diversification relaxed"));

    // Two items in one group and top_k 2: the cap cannot be honoured, so the
    // second pass fills the list and records that it did.
    const char* two_in_one_group = R"J({"items":[{"id":"X1","ticker":"XAA","name":"Ex one","cost":0.0,"horizon":12,"is_qual_only":false,"group":"x"},{"id":"X2","ticker":"XBB","name":"Ex two","cost":1.0,"horizon":12,"is_qual_only":false,"group":"x"}]})J";
    SolveSetup tight = MakeSolveSetup(kSolveCriteria, "", 1, 2,
                                      two_in_one_group);
    const DecisionEvidence relaxed =
        Solve(SolveSlots("qualified", 12), tight.catalog, tight.cfg);
    CHECK(TopIds(relaxed) == std::vector<std::string>{"X1", "X2"});
    CHECK(HasNote(relaxed, "diversification relaxed"));
}

TEST_CASE("advisory solver: ties break on id and are reproducible",
          "[taskmosaic][advisory]")
{
    const char* twins = R"J({"items":[{"id":"B1","ticker":"BAA","name":"B one","cost":0.5,"horizon":12,"is_qual_only":false,"group":"x"},{"id":"A9","ticker":"AAA","name":"A nine","cost":0.5,"horizon":12,"is_qual_only":false,"group":"y"}]})J";
    SolveSetup setup = MakeSolveSetup(kSolveCriteria, "", 2, 2, twins);
    const SlotMap slots = SolveSlots("qualified", 12);

    const DecisionEvidence first = Solve(slots, setup.catalog, setup.cfg);
    const DecisionEvidence second = Solve(slots, setup.catalog, setup.cfg);
    const DecisionEvidence third = Solve(slots, setup.catalog, setup.cfg);
    CHECK(RankedIds(first) == std::vector<std::string>{"A9", "B1"});
    CHECK(DescribeEvidence(first) == DescribeEvidence(second));
    CHECK(DescribeEvidence(second) == DescribeEvidence(third));
}

TEST_CASE("advisory solver: an empty eligible set is honest",
          "[taskmosaic][advisory]")
{
    SolveSetup setup = MakeSolveSetup();
    const DecisionEvidence ev =
        Solve(SolveSlots("qualified", 3), setup.catalog, setup.cfg);
    CHECK(ev.ranked.empty());
    CHECK(ev.top.empty());
    CHECK(HasNote(ev, "no_eligible_candidates"));
    CHECK(ev.rejected.size() == 4);
    CHECK(DescribeEvidence(ev).find("no_eligible_candidates") != std::string::npos);
}

// ── Task 6: PostRenderGuard ────────────────────────────────────────────────

namespace {

const char* kGuardFields = R"J([{"key":"ter","type":"float","required":true},{"key":"dd","type":"float","required":true},{"key":"group","type":"string","required":true}])J";

const char* kGuardCatalog = R"J({"items":[{"id":"A11","ticker":"AAA","name":"Alpha","ter":0.45,"dd":18,"group":"x"},{"id":"A22","ticker":"AA2","name":"Beta","ter":1.20,"dd":30,"group":"y"}]})J";

struct GuardFixture
{
    AdvisoryConfig cfg;
    Catalog catalog;
    DecisionEvidence evidence;
};

GuardFixture MakeGuardFixture()
{
    ConfigDoc d;
    d.slots = "";
    d.catalog_fields = kGuardFields;
    d.criteria = R"J({"id":"cost","weight":100,"kind":"numeric_range","field":"ter","direction":"lower_better","range":[0,3]})J";
    d.diversification = R"J({"field":"group","max_per_group":2})J";
    d.top_k = "2";
    d.disclaimer = "\"\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f\"";
    d.guard_banned = "\"banned_phrases\":[\"\u0433\u0430\u0440\u0430\u043d\u0442\u0438\u0440\u043e\u0432\u0430\u043d\u043d\",\"\u043f\u043e\u043a\u0443\u043f\u0430\u0439\u0442\u0435 \u0442\u043e\u043b\u044c\u043a\u043e\"]";

    GuardFixture f;
    std::vector<ConfigError> errs;
    const bool cfg_ok = ParseAdvisoryConfig(d.Render(), f.cfg, errs);
    INFO(Joined(errs));
    INFO(d.Render());
    REQUIRE(cfg_ok);
    const bool cat_ok = ParseCatalog(kGuardCatalog, f.cfg, f.catalog, errs);
    INFO(Joined(errs));
    REQUIRE(cat_ok);
    f.evidence = Solve(SlotMap{}, f.catalog, f.cfg);
    REQUIRE(f.evidence.top.size() == 2);
    return f;
}

std::size_t CountCode(const GuardVerdict& v, GuardCode code)
{
    std::size_t n = 0;
    for (const GuardViolation& x : v.violations)
        if (x.code == code) ++n;
    return n;
}

bool HasOffender(const GuardVerdict& v, GuardCode code, const std::string& text)
{
    for (const GuardViolation& x : v.violations)
        if (x.code == code && x.offender.find(text) != std::string::npos)
            return true;
    return false;
}

std::string Describe(const GuardVerdict& v)
{
    std::string s;
    for (const GuardViolation& x : v.violations)
        s += std::string(GuardCodeName(x.code)) + ":" + x.offender + "\n";
    return s;
}

}  // namespace

TEST_CASE("advisory guard: a clean reply passes", "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeGuardFixture();
    const std::string text =
        "AAA — \u0438\u0437\u0434\u0435\u0440\u0436\u043a\u0438 0,45%, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 18\n"
        "AA2 — \u0438\u0437\u0434\u0435\u0440\u0436\u043a\u0438 1,20%, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 30\n"
        "\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f";
    const GuardVerdict v =
        CheckRenderedReply(text, f.evidence, SlotMap{}, f.cfg);
    INFO(Describe(v));
    CHECK(v.ok);
    CHECK(v.violations.empty());
}

TEST_CASE("advisory guard: an invented identifier is refused",
          "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeGuardFixture();
    const std::string text =
        "AAA — 0,45%\nAA2 — 1,20%\nZZZ \u043e\u0431\u0435\u0449\u0430\u0435\u0442 18\n\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f";
    const GuardVerdict v =
        CheckRenderedReply(text, f.evidence, SlotMap{}, f.cfg);
    INFO(Describe(v));
    CHECK_FALSE(v.ok);
    CHECK(HasOffender(v, GuardCode::kUnknownIdentifier, "ZZZ"));
    CHECK(CountCode(v, GuardCode::kUnknownNumber) == 0);
}

TEST_CASE("advisory guard: a number that is nowhere in evidence is refused",
          "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeGuardFixture();
    const std::string text =
        "AAA — 0,45%\nAA2 — 1,20%\n\u0434\u043e\u0445\u043e\u0434\u043d\u043e\u0441\u0442\u044c 9,99\n\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f";
    const GuardVerdict v =
        CheckRenderedReply(text, f.evidence, SlotMap{}, f.cfg);
    INFO(Describe(v));
    CHECK_FALSE(v.ok);
    CHECK(HasOffender(v, GuardCode::kUnknownNumber, "9,99"));
    CHECK(CountCode(v, GuardCode::kUnknownIdentifier) == 0);
}

TEST_CASE("advisory guard: swapped values are misattributed, not unknown",
          "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeGuardFixture();
    const std::string text =
        "AAA — 1,20%\nAA2 — 0,45%\n\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f";
    const GuardVerdict v =
        CheckRenderedReply(text, f.evidence, SlotMap{}, f.cfg);
    INFO(Describe(v));
    CHECK_FALSE(v.ok);
    CHECK(CountCode(v, GuardCode::kUnknownNumber) == 0);
    CHECK(CountCode(v, GuardCode::kMisattributedNumber) == 2);
    CHECK(HasOffender(v, GuardCode::kMisattributedNumber, "1,20"));
    CHECK(HasOffender(v, GuardCode::kMisattributedNumber, "0,45"));
}

TEST_CASE("advisory guard: a directive phrase is refused",
          "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeGuardFixture();
    const std::string text =
        "AAA — 0,45%, AA2 — 1,20%. \u0413\u0430\u0440\u0430\u043d\u0442\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u0430\u044f \u0434\u043e\u0445\u043e\u0434\u043d\u043e\u0441\u0442\u044c!\n"
        "\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f";
    const GuardVerdict v =
        CheckRenderedReply(text, f.evidence, SlotMap{}, f.cfg);
    INFO(Describe(v));
    CHECK_FALSE(v.ok);
    CHECK(CountCode(v, GuardCode::kBannedPhrase) == 1);
    CHECK(HasOffender(v, GuardCode::kBannedPhrase, "\u0433\u0430\u0440\u0430\u043d\u0442\u0438\u0440\u043e\u0432\u0430\u043d\u043d"));
}

TEST_CASE("advisory guard: the disclaimer is mandatory",
          "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeGuardFixture();
    const std::string clean = "AAA — 0,45%\nAA2 — 1,20%";
    GuardVerdict v = CheckRenderedReply(clean, f.evidence, SlotMap{}, f.cfg);
    INFO(Describe(v));
    CHECK_FALSE(v.ok);
    CHECK(CountCode(v, GuardCode::kMissingDisclaimer) == 1);
    CHECK(v.violations.size() == 1);

    // Case and spacing do not matter: the guard compares normalised text.
    const std::string shouty =
        "AAA — 0,45%\nAA2 — 1,20%\n\u041d\u0415   \u0420\u0415\u041a\u041e\u041c\u0415\u041d\u0414\u0410\u0426\u0418\u042f";
    v = CheckRenderedReply(shouty, f.evidence, SlotMap{}, f.cfg);
    INFO(Describe(v));
    CHECK(v.ok);
}

TEST_CASE("advisory guard: every evidenced item must be mentioned",
          "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeGuardFixture();
    const std::string text = "AAA — 0,45%, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 18\n\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f";
    const GuardVerdict v =
        CheckRenderedReply(text, f.evidence, SlotMap{}, f.cfg);
    INFO(Describe(v));
    CHECK_FALSE(v.ok);
    CHECK(HasOffender(v, GuardCode::kMissingEvidenceItem, "AA2"));
    CHECK(CountCode(v, GuardCode::kUnknownIdentifier) == 0);
}

TEST_CASE("advisory guard: an empty reply is refused", "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeGuardFixture();
    for (const std::string& text : {std::string(""), std::string("   \n\t")})
    {
        const GuardVerdict v =
            CheckRenderedReply(text, f.evidence, SlotMap{}, f.cfg);
        CHECK_FALSE(v.ok);
        REQUIRE(v.violations.size() == 1);
        CHECK(v.violations[0].code == GuardCode::kEmptyReply);
    }
}

// ── Task 7: generator interface and template renderer ──────────────────────

namespace {

/// Builds a guard-shaped fixture whose config carries the render templates this
/// task exercises (comma decimal mark, an explanation preamble, two templates).
GuardFixture MakeRenderFixture()
{
    ConfigDoc d;
    d.slots = "{\"key\":\"horizon_months\",\"type\":\"integer\",\"required\":true,\"label\":\"\u0441\u0440\u043e\u043a\",\"question\":\"\u0421\u0440\u043e\u043a?\"}";
    d.catalog_fields = kGuardFields;
    d.criteria = R"J({"id":"cost","weight":100,"kind":"numeric_range","field":"ter","direction":"lower_better","range":[0,3]})J";
    d.diversification = R"J({"field":"group","max_per_group":2})J";
    d.top_k = "2";
    d.disclaimer = "\"\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f\"";
    d.reply_template =
        R"J("{{preamble}}{{#each items}}{{item.rank}} {{item.ticker}} — {{item.ter}}% {{item.dd}} {{slot.horizon_months}}\n{{/each}}{{disclaimer}}")J";
    d.objection_template = R"J("{{preamble}}{{objection_answer}} {{disclaimer}}")J";
    d.fallback_template =
        R"J("{{#each items}}{{item.ticker}}: {{item.ter}}% {{item.dd}}\n{{/each}}{{disclaimer}}")J";
    ConfigDoc with_render = d;

    GuardFixture f;
    std::vector<ConfigError> errs;
    const bool cfg_ok = ParseAdvisoryConfig(with_render.Render(), f.cfg, errs);
    INFO(Joined(errs));
    INFO(with_render.Render());
    REQUIRE(cfg_ok);
    f.cfg.render.decimal_separator = ',';
    f.cfg.domain.explanation_preamble = "\u041d\u0430\u0447\u043d\u0451\u043c \u0441 \u043e\u0441\u043d\u043e\u0432.";
    f.cfg.objection.answer = "\u043f\u0430\u0434\u0435\u043d\u0438\u0435 \u0432\u043e\u0437\u043c\u043e\u0436\u043d\u043e";
    const bool cat_ok = ParseCatalog(kGuardCatalog, f.cfg, f.catalog, errs);
    INFO(Joined(errs));
    REQUIRE(cat_ok);
    f.evidence = Solve(SlotMap{}, f.catalog, f.cfg);
    REQUIRE(f.evidence.top.size() == 2);
    return f;
}

SlotMap RenderSlots()
{
    SlotMap slots;
    slots["horizon_months"] = std::int64_t{60};
    return slots;
}

RenderRequest MakeRenderRequest(const GuardFixture& f, const SlotMap& slots,
                                RenderKind kind = RenderKind::kReply,
                                bool wants_explanation = false)
{
    RenderRequest request;
    request.evidence = &f.evidence;
    request.slots = &slots;
    request.config = &f.cfg;
    request.utterance = "\u0442\u0435\u0441\u0442";
    request.kind = kind;
    request.wants_explanation = wants_explanation;
    return request;
}

}  // namespace

TEST_CASE("advisory render: every placeholder resolves from evidence",
          "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeRenderFixture();
    const SlotMap slots = RenderSlots();
    TemplateTextGenerator gen(f.cfg);
    const RenderResult r = gen.Generate(MakeRenderRequest(f, slots));
    INFO(r.text);
    REQUIRE(r.ok);
    // Floats render with two decimals and the configured decimal mark, so a
    // comparison table reads consistently down the column.
    CHECK(r.text ==
          "1 AAA — 0,45% 18,00 60\n2 AA2 — 1,20% 30,00 60\n\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f");

    // By construction the deterministic renderer is guard-clean.
    const GuardVerdict v = CheckRenderedReply(r.text, f.evidence, slots, f.cfg);
    INFO(Describe(v));
    CHECK(v.ok);
}

TEST_CASE("advisory render: the preamble appears only when asked",
          "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeRenderFixture();
    const SlotMap slots = RenderSlots();
    TemplateTextGenerator gen(f.cfg);

    const RenderResult quiet = gen.Generate(MakeRenderRequest(f, slots));
    CHECK(quiet.text.find("\u041d\u0430\u0447\u043d\u0451\u043c \u0441 \u043e\u0441\u043d\u043e\u0432.") == std::string::npos);

    const RenderResult explained =
        gen.Generate(MakeRenderRequest(f, slots, RenderKind::kReply, true));
    INFO(explained.text);
    CHECK(explained.text.rfind("\u041d\u0430\u0447\u043d\u0451\u043c \u0441 \u043e\u0441\u043d\u043e\u0432.", 0) == 0);
}

TEST_CASE("advisory render: the objection template carries the configured answer",
          "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeRenderFixture();
    const SlotMap slots = RenderSlots();
    TemplateTextGenerator gen(f.cfg);
    const RenderResult r =
        gen.Generate(MakeRenderRequest(f, slots, RenderKind::kObjection));
    INFO(r.text);
    REQUIRE(r.ok);
    CHECK(r.text == "\u043f\u0430\u0434\u0435\u043d\u0438\u0435 \u0432\u043e\u0437\u043c\u043e\u0436\u043d\u043e \u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f");
}

TEST_CASE("advisory render: an unknown placeholder renders empty",
          "[taskmosaic][advisory]")
{
    GuardFixture f = MakeRenderFixture();
    const SlotMap slots = RenderSlots();
    f.cfg.render.reply_template = "a{{nope}}b";
    TemplateTextGenerator gen(f.cfg);
    const RenderResult r = gen.Generate(MakeRenderRequest(f, slots));
    REQUIRE(r.ok);
    CHECK(r.text == "ab");
}

TEST_CASE("advisory render: the fallback card names every compared item",
          "[taskmosaic][advisory]")
{
    const GuardFixture f = MakeRenderFixture();
    const SlotMap slots = RenderSlots();
    TemplateTextGenerator gen(f.cfg);
    const std::string card = gen.RenderFallback(f.evidence, slots, false);
    INFO(card);
    CHECK(card.find("AAA") != std::string::npos);
    CHECK(card.find("AA2") != std::string::npos);
    CHECK(card.find("\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f") != std::string::npos);
    const GuardVerdict v = CheckRenderedReply(card, f.evidence, slots, f.cfg);
    INFO(Describe(v));
    CHECK(v.ok);
}

// ── Task 8: the AdvisoryEngine ──────────────────────────────────────────────

namespace {

const char* kEngineFields = R"J([{"key":"cost","type":"float","required":true},{"key":"horizon","type":"integer","required":true},{"key":"is_qual_only","type":"boolean","required":true},{"key":"group","type":"string","required":true}])J";

const char* kEngineSlots = "{\"key\":\"qualification\",\"type\":\"enum\",\"required\":true,\"label\":\"\u0441\u0442\u0430\u0442\u0443\u0441\",\"question\":\"\u0412\u044b \u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439?\",\"help\":\"\u042d\u0442\u043e \u043f\u0440\u043e \u0434\u043e\u0441\u0442\u0443\u043f \u043a \u043d\u0435\u043a\u043e\u0442\u043e\u0440\u044b\u043c \u0438\u043d\u0441\u0442\u0440\u0443\u043c\u0435\u043d\u0442\u0430\u043c.\",\"values\":[\"qualified\",\"unqualified\"],\"phrases\":[{\"phrase\":\"\u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439\",\"value\":\"unqualified\"},{\"phrase\":\"\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439\",\"value\":\"qualified\"}]},{\"key\":\"horizon_months\",\"type\":\"integer\",\"required\":true,\"label\":\"\u0441\u0440\u043e\u043a\",\"question\":\"\u041d\u0430 \u043a\u0430\u043a\u043e\u0439 \u0441\u0440\u043e\u043a?\",\"help\":\"\u0421\u0440\u043e\u043a — \u044d\u0442\u043e \u043a\u043e\u0433\u0434\u0430 \u0434\u0435\u043d\u044c\u0433\u0438 \u043f\u043e\u043d\u0430\u0434\u043e\u0431\u044f\u0442\u0441\u044f \u043e\u0431\u0440\u0430\u0442\u043d\u043e.\",\"min\":1,\"max\":600,\"regex\":[{\"pattern\":\"(\\\\d+)\\\\s*(?:\u0433\u043e\u0434\\\\w*|\u043b\u0435\u0442\\\\w*)\",\"multiplier\":12}],\"phrases\":[{\"phrase\":\"\u0434\u0432\u0430 \u0433\u043e\u0434\u0430\",\"value\":24}]},{\"key\":\"tolerance\",\"type\":\"float\",\"required\":true,\"label\":\"\u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430\",\"question\":\"\u041a\u0430\u043a\u0430\u044f \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 \u0442\u0435\u0440\u043f\u0438\u043c\u0430?\",\"regex\":[{\"pattern\":\"(\\\\d+(?:[.,]\\\\d+)?)\\\\s*(?:\u043f\u0440\u043e\u0446\u0435\u043d\u0442\\\\w*|%)\",\"multiplier\":1}]},{\"key\":\"asset_preference\",\"type\":\"enum\",\"label\":\"\u043f\u0440\u0435\u0434\u043f\u043e\u0447\u0442\u0435\u043d\u0438\u0435\",\"question\":\"\u041a\u0430\u043a\u0438\u0435 \u0430\u043a\u0442\u0438\u0432\u044b \u0431\u043b\u0438\u0436\u0435?\",\"values\":[\"x\",\"y\",\"z\"]}";

const char* kEngineCriteria = R"J({"id":"cost","weight":30,"kind":"numeric_range","field":"cost","direction":"lower_better","range":[0,3]},{"id":"horizon","weight":70,"kind":"client_cap","field":"horizon","slot":"horizon_months","cap_range":12})J";

/// One catalogue for the engine tests: the same four items the solver cases use,
/// so the expectations here and there describe the same world.
struct EngineFixture
{
    AdvisoryConfig cfg;
    Catalog catalog;
};

EngineFixture MakeEngineFixture(bool fallback_with_disclaimer = true)
{
    ConfigDoc d;
    d.slots = kEngineSlots;
    d.catalog_fields = kEngineFields;
    d.criteria = kEngineCriteria;
    d.constraints = kSolveConstraints;
    d.top_k = "2";
    d.retries = "2";  // the demo's budget: two retries, then the card
    d.diversification = R"J({"field":"group","max_per_group":1})J";
    d.disclaimer = "\"\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f\"";
    d.guard_banned = "\"banned_phrases\":[\"\u0433\u0430\u0440\u0430\u043d\u0442\u0438\u0440\u043e\u0432\u0430\u043d\u043d\",\"\u043f\u043e\u043a\u0443\u043f\u0430\u0439\u0442\u0435 \u0442\u043e\u043b\u044c\u043a\u043e\"]";
    d.reply_template = R"J("{{preamble}}{{#each items}}{{item.ticker}} — {{item.cost}}\n{{/each}}{{disclaimer}}")J";
    d.objection_template = R"J("{{preamble}}{{objection_answer}} {{disclaimer}}")J";
    d.fallback_template = fallback_with_disclaimer
        ? R"J("{{#each items}}{{item.ticker}} — {{item.cost}}\n{{/each}}{{disclaimer}}")J"
        : R"J("{{#each items}}{{item.ticker}} — {{item.cost}}\n{{/each}}")J";

    EngineFixture f;
    std::vector<ConfigError> errs;
    const bool cfg_ok = ParseAdvisoryConfig(d.Render(), f.cfg, errs);
    INFO(Joined(errs));
    INFO(d.Render());
    REQUIRE(cfg_ok);
    f.cfg.render.decimal_separator = ',';
    f.cfg.domain.explanation_preamble = "\u041e\u0431\u044a\u044f\u0441\u043d\u044f\u044e \u0441 \u043d\u0443\u043b\u044f.";
    f.cfg.explain.phrases = {NormalizeUtf8("\u043d\u0438\u0447\u0435\u0433\u043e \u043d\u0435 \u043f\u043e\u043d\u0438\u043c\u0430\u044e")};
    f.cfg.objection.phrases = {NormalizeUtf8("\u0430 \u0435\u0441\u043b\u0438 \u0440\u044b\u043d\u043e\u043a \u0443\u043f\u0430\u0434\u0451\u0442")};
    f.cfg.objection.answer = "\u043f\u0430\u0434\u0435\u043d\u0438\u0435 \u0432\u043e\u0437\u043c\u043e\u0436\u043d\u043e";
    const bool cat_ok = ParseCatalog(kSolveCatalog, f.cfg, f.catalog, errs);
    INFO(Joined(errs));
    REQUIRE(cat_ok);
    return f;
}

/// A generator that answers from the templates (so it is guard-clean by
/// construction) unless the test wants the first attempt to be broken.
class ScriptedGenerator : public IGuidedTextGenerator
{
public:
    enum class Mode { kClean, kFirstBroken, kAlwaysBroken };

    explicit ScriptedGenerator(const AdvisoryConfig& cfg) : tpl_(cfg) {}

    RenderResult Generate(const RenderRequest& request) override
    {
        retry_indices.push_back(request.retry_index);
        violation_counts.push_back(request.violations.size());
        if (mode == Mode::kAlwaysBroken)
            return RenderResult{true, broken_reply, std::string()};
        if (mode == Mode::kFirstBroken && request.retry_index == 0)
            return RenderResult{true, broken_reply, std::string()};
        return tpl_.Generate(request);
    }

    Mode mode = Mode::kClean;
    std::string broken_reply = "ZZZ — 9,99%";
    std::vector<int> retry_indices;
    std::vector<std::size_t> violation_counts;

private:
    TemplateTextGenerator tpl_;
};

bool TraceHas(const AdvisoryTurn& turn, const std::string& needle)
{
    for (const TraceEvent& event : turn.trace)
        if (event.node.find(needle) != std::string::npos ||
            event.action.find(needle) != std::string::npos ||
            event.note.find(needle) != std::string::npos)
            return true;
    return false;
}

std::size_t CountChar(const std::string& text, char c)
{
    std::size_t n = 0;
    for (char x : text)
        if (x == c) ++n;
    return n;
}

std::int64_t SlotInt(const SessionState& state, const std::string& key)
{
    const auto it = state.slots.find(key);
    REQUIRE(it != state.slots.end());
    return std::get<std::int64_t>(it->second);
}

}  // namespace

TEST_CASE("advisory engine: two turns fill the slots then recommend",
          "[taskmosaic][advisory]")
{
    EngineFixture f = MakeEngineFixture();
    ScriptedGenerator gen(f.cfg);
    AdvisoryEngine engine(f.cfg, f.catalog, gen);

    AdvisoryTurn turn = engine.Converse("\u043d\u0430 2 \u0433\u043e\u0434\u0430, \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439");
    CHECK(turn.kind == TurnKind::kClarify);
    REQUIRE(turn.missing.size() == 1);
    CHECK(turn.missing[0] == "tolerance");
    CHECK(turn.reply.find("\u041a\u0430\u043a\u0430\u044f \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 \u0442\u0435\u0440\u043f\u0438\u043c\u0430?") != std::string::npos);
    CHECK(turn.attempts == 0);
    CHECK_FALSE(turn.evidence.has_value());

    turn = engine.Converse("\u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 \u0434\u043e 20 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432");
    INFO(turn.reply);
    CHECK(turn.kind == TurnKind::kRecommend);
    REQUIRE(turn.evidence.has_value());
    CHECK(turn.evidence->top.size() == 2);
    CHECK(turn.guard.ok);
    CHECK(turn.reply.find("\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f") != std::string::npos);
    for (const ScoredItem& item : turn.evidence->top)
        CHECK(turn.reply.find(item.item->token) != std::string::npos);
}

TEST_CASE("advisory engine: three turns with a mid-dialogue correction",
          "[taskmosaic][advisory]")
{
    EngineFixture f = MakeEngineFixture();
    ScriptedGenerator gen(f.cfg);
    AdvisoryEngine engine(f.cfg, f.catalog, gen);

    AdvisoryTurn turn = engine.Converse("\u043d\u0430 2 \u0433\u043e\u0434\u0430, \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439");
    CHECK(turn.kind == TurnKind::kClarify);
    CHECK(SlotInt(engine.state(), "horizon_months") == 24);

    turn = engine.Converse("\u043d\u0435\u0442, \u043b\u0443\u0447\u0448\u0435 \u043d\u0430 7 \u043b\u0435\u0442");
    CHECK(turn.kind == TurnKind::kClarify);  // tolerance is still missing
    CHECK(SlotInt(engine.state(), "horizon_months") == 84);
    CHECK(turn.missing.size() == 1);
    CHECK(turn.missing[0] == "tolerance");

    turn = engine.Converse("\u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 20 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432");
    CHECK(turn.kind == TurnKind::kRecommend);
    REQUIRE(turn.evidence.has_value());
    CHECK(turn.guard.ok);
}

TEST_CASE("advisory engine: the clarifier asks at most two questions and explains",
          "[taskmosaic][advisory]")
{
    EngineFixture f = MakeEngineFixture();
    ScriptedGenerator gen(f.cfg);
    AdvisoryEngine engine(f.cfg, f.catalog, gen);

    const AdvisoryTurn turn = engine.Converse("\u044f \u043d\u0438\u0447\u0435\u0433\u043e \u043d\u0435 \u043f\u043e\u043d\u0438\u043c\u0430\u044e");
    INFO(turn.reply);
    CHECK(turn.kind == TurnKind::kClarify);
    CHECK(turn.missing.size() == 3);          // all three required slots
    CHECK(CountChar(turn.reply, '?') <= 2);   // clarifier_limit
    CHECK(turn.reply.rfind("\u041e\u0431\u044a\u044f\u0441\u043d\u044f\u044e \u0441 \u043d\u0443\u043b\u044f.", 0) == 0);
    const bool has_help = turn.reply.find("\u042d\u0442\u043e \u043f\u0440\u043e \u0434\u043e\u0441\u0442\u0443\u043f") != std::string::npos ||
        turn.reply.find("\u0421\u0440\u043e\u043a — \u044d\u0442\u043e \u043a\u043e\u0433\u0434\u0430") != std::string::npos;
    CHECK(has_help);
    CHECK(TraceHas(turn, "SlotExtractor"));
    CHECK(TraceHas(turn, "Clarifier"));
}

TEST_CASE("advisory engine: a guard violation triggers a diagnosed retry",
          "[taskmosaic][advisory]")
{
    EngineFixture f = MakeEngineFixture();
    ScriptedGenerator gen(f.cfg);
    gen.mode = ScriptedGenerator::Mode::kFirstBroken;
    AdvisoryEngine engine(f.cfg, f.catalog, gen);

    engine.Converse("\u043d\u0430 2 \u0433\u043e\u0434\u0430, \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 20 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432");
    const AdvisoryTurn turn =
        engine.Converse("\u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 20 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432");

    INFO(turn.reply);
    CHECK(turn.kind == TurnKind::kRecommend);
    CHECK(turn.guard.ok);
    CHECK(turn.attempts == 2);
    REQUIRE(gen.retry_indices.size() >= 2);
    CHECK(gen.retry_indices[gen.retry_indices.size() - 2] == 0);
    CHECK(gen.retry_indices.back() == 1);
    CHECK(gen.violation_counts.back() > 0);  // the diagnostics reached the retry
}

TEST_CASE("advisory engine: exhausted retries fall back to a guarded card",
          "[taskmosaic][advisory]")
{
    EngineFixture f = MakeEngineFixture();
    ScriptedGenerator gen(f.cfg);
    gen.mode = ScriptedGenerator::Mode::kAlwaysBroken;
    AdvisoryEngine engine(f.cfg, f.catalog, gen);

    const AdvisoryTurn turn =
        engine.Converse("\u043d\u0430 2 \u0433\u043e\u0434\u0430, \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 20 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432");
    INFO(turn.reply);
    CHECK(turn.kind == TurnKind::kRecommend);
    CHECK(turn.attempts == 3);  // max_retries 2 -> three attempts
    CHECK(turn.guard.ok);       // the card itself passes the guard
    CHECK(TraceHas(turn, "used_fallback"));
    REQUIRE(turn.evidence.has_value());
    for (const ScoredItem& item : turn.evidence->top)
        CHECK(turn.reply.find(item.item->token) != std::string::npos);
}

TEST_CASE("advisory engine: a broken fallback is an error, never an unguarded answer",
          "[taskmosaic][advisory]")
{
    EngineFixture f = MakeEngineFixture(/*fallback_with_disclaimer=*/false);
    ScriptedGenerator gen(f.cfg);
    gen.mode = ScriptedGenerator::Mode::kAlwaysBroken;
    AdvisoryEngine engine(f.cfg, f.catalog, gen);

    const AdvisoryTurn turn =
        engine.Converse("\u043d\u0430 2 \u0433\u043e\u0434\u0430, \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 20 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432");
    INFO(turn.reply);
    CHECK(turn.kind == TurnKind::kError);
    CHECK_FALSE(turn.guard.ok);
    // The emitted text makes no claim at all: no digits, no identifiers.
    CHECK(CountChar(turn.reply, '0') == 0);
    CHECK(CountChar(turn.reply, '9') == 0);
    CHECK(turn.reply.find_first_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ") ==
          std::string::npos);
}

TEST_CASE("advisory engine: an objection reuses the same evidence",
          "[taskmosaic][advisory]")
{
    EngineFixture f = MakeEngineFixture();
    ScriptedGenerator gen(f.cfg);
    AdvisoryEngine engine(f.cfg, f.catalog, gen);

    const AdvisoryTurn rec =
        engine.Converse("\u043d\u0430 2 \u0433\u043e\u0434\u0430, \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 20 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432");
    REQUIRE(rec.kind == TurnKind::kRecommend);
    REQUIRE(rec.evidence.has_value());

    const AdvisoryTurn objection = engine.Converse("\u0430 \u0435\u0441\u043b\u0438 \u0440\u044b\u043d\u043e\u043a \u0443\u043f\u0430\u0434\u0451\u0442?");
    INFO(objection.reply);
    INFO("guard: " << Describe(objection.guard));
    CHECK(objection.kind == TurnKind::kObjection);
    REQUIRE(objection.evidence.has_value());
    CHECK(DescribeEvidence(*objection.evidence) ==
          DescribeEvidence(*rec.evidence));
    CHECK(objection.guard.ok);
    CHECK(objection.reply.find("\u043f\u0430\u0434\u0435\u043d\u0438\u0435 \u0432\u043e\u0437\u043c\u043e\u0436\u043d\u043e") != std::string::npos);
}

TEST_CASE("advisory engine: an objection before any evidence is grounded, not invented",
          "[taskmosaic][advisory]")
{
    EngineFixture f = MakeEngineFixture();
    ScriptedGenerator gen(f.cfg);
    AdvisoryEngine engine(f.cfg, f.catalog, gen);

    const AdvisoryTurn turn = engine.Converse("\u0430 \u0435\u0441\u043b\u0438 \u0440\u044b\u043d\u043e\u043a \u0443\u043f\u0430\u0434\u0451\u0442?");
    INFO(turn.reply);
    CHECK(turn.kind == TurnKind::kObjection);
    CHECK_FALSE(turn.evidence.has_value());
    CHECK(TraceHas(turn, "objection_without_evidence"));
    CHECK(turn.reply == "\u043f\u0430\u0434\u0435\u043d\u0438\u0435 \u0432\u043e\u0437\u043c\u043e\u0436\u043d\u043e");
}

TEST_CASE("advisory engine: a turn that adds nothing is recorded",
          "[taskmosaic][advisory]")
{
    EngineFixture f = MakeEngineFixture();
    ScriptedGenerator gen(f.cfg);
    AdvisoryEngine engine(f.cfg, f.catalog, gen);

    engine.Converse("\u043d\u0430 2 \u0433\u043e\u0434\u0430");
    const AdvisoryTurn second = engine.Converse("\u043d\u0430 2 \u0433\u043e\u0434\u0430");
    CHECK(second.kind == TurnKind::kClarify);
    CHECK(TraceHas(second, "no_slot_progress"));
}

TEST_CASE("advisory engine: timings are measured per node",
          "[taskmosaic][advisory]")
{
    EngineFixture f = MakeEngineFixture();
    ScriptedGenerator gen(f.cfg);
    AdvisoryEngine engine(f.cfg, f.catalog, gen);

    const AdvisoryTurn turn =
        engine.Converse("\u043d\u0430 2 \u0433\u043e\u0434\u0430, \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 20 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432");
    REQUIRE(turn.evidence.has_value());
    CHECK(turn.evidence->solver_micros > 0);
    CHECK(turn.turn_micros >= turn.evidence->solver_micros);
    CHECK(turn.turn_micros > 0);
    REQUIRE_FALSE(turn.trace.empty());
    bool solver_traced = false;
    for (const TraceEvent& event : turn.trace)
        if (event.node == "Solver")
        {
            solver_traced = true;
            CHECK(event.micros > 0);
        }
    CHECK(solver_traced);
}

TEST_CASE("advisory render: pros and cons render as a readable list",
          "[taskmosaic][advisory]")
{
    // The catalogue keeps pros/cons outside the typed field map (they are lists
    // of prose), so the renderer joins them itself.
    const char* fields = R"J([{"key":"ter","type":"float","required":true},{"key":"group","type":"string","required":true}])J";
    const char* catalog = "{\"items\":[{\"id\":\"A11\",\"ticker\":\"AAA\",\"name\":\"Alpha\",\"ter\":0.45,\"group\":\"x\",\"pros\":[\"\u043d\u0438\u0437\u043a\u0438\u0435 \u0438\u0437\u0434\u0435\u0440\u0436\u043a\u0438\",\"\u0432\u044b\u0441\u043e\u043a\u0430\u044f \u043b\u0438\u043a\u0432\u0438\u0434\u043d\u043e\u0441\u0442\u044c\"],\"cons\":[\"\u043c\u0430\u043b\u043e \u0440\u0438\u0441\u043a\u0430\"]},{\"id\":\"A22\",\"ticker\":\"AA2\",\"name\":\"Beta\",\"ter\":1.20,\"group\":\"y\"}]}";
    ConfigDoc d;
    d.slots = "";
    d.catalog_fields = fields;
    d.criteria = R"J({"id":"cost","weight":100,"kind":"numeric_range","field":"ter","direction":"lower_better","range":[0,3]})J";
    d.diversification = R"J({"field":"group","max_per_group":2})J";
    d.top_k = "2";
    d.reply_template = R"J("{{#each items}}{{item.ticker}} +: {{item.pros}} -: {{item.cons}}\n{{/each}}{{disclaimer}}")J";

    AdvisoryConfig cfg;
    Catalog cat;
    std::vector<ConfigError> errs;
    const bool ok = ParseAdvisoryConfig(d.Render(), cfg, errs);
    INFO(Joined(errs));
    REQUIRE(ok);
    REQUIRE(ParseCatalog(catalog, cfg, cat, errs));
    const DecisionEvidence ev = Solve(SlotMap{}, cat, cfg);
    REQUIRE(ev.top.size() == 2);

    TemplateTextGenerator gen(cfg);
    RenderRequest request;
    request.evidence = &ev;
    const SlotMap slots;
    request.slots = &slots;
    request.config = &cfg;
    const RenderResult r = gen.Generate(request);
    INFO(r.text);
    REQUIRE(r.ok);
    CHECK(r.text.find("+: \u043d\u0438\u0437\u043a\u0438\u0435 \u0438\u0437\u0434\u0435\u0440\u0436\u043a\u0438; \u0432\u044b\u0441\u043e\u043a\u0430\u044f \u043b\u0438\u043a\u0432\u0438\u0434\u043d\u043e\u0441\u0442\u044c") !=
          std::string::npos);
    CHECK(r.text.find("-: \u043c\u0430\u043b\u043e \u0440\u0438\u0441\u043a\u0430") != std::string::npos);
    CHECK(r.text.find("AA2 +:  -:") != std::string::npos);
}

TEST_CASE("advisory guard: the rejected count is evidence too",
          "[taskmosaic][advisory]")
{
    // A reply that says "one candidate was filtered out" is making a claim the
    // evidence supports, so that integer must be quotable.
    const char* fields = R"J([{"key":"ter","type":"float","required":true},{"key":"horizon","type":"integer","required":true},{"key":"group","type":"string","required":true}])J";
    const char* catalog = R"J({"items":[{"id":"A11","ticker":"AAA","name":"Alpha","ter":0.45,"horizon":12,"group":"x"},{"id":"A22","ticker":"AA2","name":"Beta","ter":1.20,"horizon":12,"group":"y"},{"id":"A33","ticker":"AA3","name":"Gamma","ter":2.00,"horizon":120,"group":"z"}]})J";
    ConfigDoc d;
    d.slots = "{\"key\":\"horizon_months\",\"type\":\"integer\",\"required\":true,\"label\":\"\u0441\u0440\u043e\u043a\",\"question\":\"\u0421\u0440\u043e\u043a?\"}";
    d.catalog_fields = fields;
    d.criteria = R"J({"id":"cost","weight":100,"kind":"numeric_range","field":"ter","direction":"lower_better","range":[0,3]})J";
    d.constraints = R"J({"id":"horizon_fit","reason":"too long","check":{"field":"horizon","op":"le","slot":"horizon_months"}})J";
    d.diversification = R"J({"field":"group","max_per_group":2})J";
    d.top_k = "2";

    AdvisoryConfig cfg;
    Catalog cat;
    std::vector<ConfigError> errs;
    const bool ok = ParseAdvisoryConfig(d.Render(), cfg, errs);
    INFO(Joined(errs));
    REQUIRE(ok);
    REQUIRE(ParseCatalog(catalog, cfg, cat, errs));
    SlotMap slots;
    slots["horizon_months"] = std::int64_t{24};
    const DecisionEvidence ev = Solve(slots, cat, cfg);
    REQUIRE(ev.top.size() == 2);
    REQUIRE(ev.rejected.size() == 1);

    const std::string text =
        "AAA — 0,45\nAA2 — 1,20\n\u0438\u0441\u043a\u043b\u044e\u0447\u0451\u043d 1 \u0432\u0430\u0440\u0438\u0430\u043d\u0442\n\u043d\u0435 \u0440\u0435\u043a\u043e\u043c\u0435\u043d\u0434\u0430\u0446\u0438\u044f";
    const GuardVerdict v = CheckRenderedReply(text, ev, slots, cfg);
    INFO(Describe(v));
    CHECK(v.ok);
}

// ── Task 9: the reference declarative instantiation ────────────────────────

namespace {

std::string ExamplePath(const char* leaf)
{
    return std::string(LSX_SOURCE_DIR) + "/examples/finmayak_advisor/" + leaf;
}

struct ExampleFixture
{
    AdvisoryConfig cfg;
    Catalog catalog;
};

ExampleFixture LoadExample()
{
    ExampleFixture f;
    std::vector<ConfigError> errs;
    const bool cfg_ok = LoadAdvisoryConfigFile(ExamplePath("advisory_dag.json"),
                                               f.cfg, errs);
    INFO(Joined(errs));
    REQUIRE(cfg_ok);
    const bool cat_ok = LoadCatalogFile(ExamplePath("funds_catalog.json"),
                                        f.cfg, f.catalog, errs);
    INFO(Joined(errs));
    REQUIRE(cat_ok);
    return f;
}

}  // namespace

TEST_CASE("advisory example: the shipped catalogue and config validate",
          "[taskmosaic][advisory]")
{
    const ExampleFixture f = LoadExample();
    CHECK(f.cfg.domain.id == "finmayak_advisor");
    REQUIRE(f.catalog.items.size() >= 12);

    std::vector<std::string> ids, tickers, classes;
    std::size_t qualitative = 0;
    for (const CatalogItem& item : f.catalog.items)
    {
        CHECK(item.id.rfind("fund_", 0) != 0);
        ids.push_back(item.id);
        tickers.push_back(item.token);
        classes.push_back(item.group);
        if (item.token.size() < 3 || item.token.size() > 7)
            FAIL_CHECK("ticker length out of the guard pattern: " << item.token);
        if (!std::isupper(static_cast<unsigned char>(item.token[0])))
            FAIL_CHECK("ticker must start uppercase: " << item.token);

        const auto* qual_only = std::get_if<bool>(f.catalog.Get(item, "is_qual_only"));
        REQUIRE(qual_only != nullptr);
        if (*qual_only) ++qualitative;

        const auto* ter = std::get_if<double>(f.catalog.Get(item, "ter_percent"));
        const auto* dd = std::get_if<double>(f.catalog.Get(item, "max_drawdown_percent"));
        const auto* horizon =
            std::get_if<std::int64_t>(f.catalog.Get(item, "min_horizon_months"));
        REQUIRE(ter != nullptr);
        REQUIRE(dd != nullptr);
        REQUIRE(horizon != nullptr);
        CHECK(*ter > 0.0);
        CHECK(*dd >= 0.0);
        CHECK(*horizon >= 0);
        CHECK_FALSE(item.pros.empty());
        CHECK_FALSE(item.cons.empty());
    }

    // Identity is unique, which the guard depends on to attribute a number.
    std::sort(ids.begin(), ids.end());
    CHECK(std::adjacent_find(ids.begin(), ids.end()) == ids.end());
    std::sort(tickers.begin(), tickers.end());
    CHECK(std::adjacent_find(tickers.begin(), tickers.end()) == tickers.end());

    // Every asset class the config scores is represented, and exactly one fund
    // is qualification-gated so the availability constraint has work to do.
    for (const char* wanted : {"money_market", "ofz_short", "ofz_long",
                               "corporate_bonds", "equity_broad", "gold",
                               "mixed"})
    {
        CHECK(std::find(classes.begin(), classes.end(), wanted) != classes.end());
    }
    CHECK(qualitative == 1);

    // Internal consistency: cash funds are the safest thing in the catalogue.
    const CatalogItem* mm = f.catalog.FindByToken("MMF");
    REQUIRE(mm != nullptr);
    const auto* mm_dd = std::get_if<double>(f.catalog.Get(*mm, "max_drawdown_percent"));
    REQUIRE(mm_dd != nullptr);
    for (const CatalogItem& item : f.catalog.items)
    {
        const auto* dd = std::get_if<double>(f.catalog.Get(item, "max_drawdown_percent"));
        REQUIRE(dd != nullptr);
        CHECK(*mm_dd <= *dd);
    }
}

TEST_CASE("advisory example: the scripted three-turn scenario is grounded",
          "[taskmosaic][advisory]")
{
    ExampleFixture f = LoadExample();
    TemplateTextGenerator gen(f.cfg);
    AdvisoryEngine engine(f.cfg, f.catalog, gen);

    // Turn 1: a beginner asks for the basics.
    AdvisoryTurn turn = engine.Converse("\u044f \u043d\u0438\u0447\u0435\u0433\u043e \u043d\u0435 \u043f\u043e\u043d\u0438\u043c\u0430\u044e \u0432 \u0444\u043e\u043d\u0434\u0430\u0445");
    INFO(turn.reply);
    CHECK(turn.kind == TurnKind::kClarify);
    CHECK(turn.reply.rfind(f.cfg.domain.explanation_preamble, 0) == 0);
    CHECK(CountChar(turn.reply, '?') <= 2);
    CHECK(turn.missing.size() == 3);

    // Turn 2: the conditions arrive in one reply.
    turn = engine.Converse(
        "\u043d\u0430 5 \u043b\u0435\u0442, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 \u0434\u043e 20 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432, \u044f \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439");
    INFO(turn.reply);
    INFO("missing=" << [&] { std::string s; for (const auto& m : turn.missing) s += m + ","; return s; }());
    INFO("slots=" << engine.state().slots.size() << " kind=" << static_cast<int>(turn.kind));
    INFO("guard: " << Describe(turn.guard));
    for (const TraceEvent& e : turn.trace) UNSCOPED_INFO(e.node << " | " << e.action << " | " << e.note);
    for (const TraceEvent& e : turn.trace) INFO(e.node << " | " << e.note);
    CHECK(turn.kind == TurnKind::kRecommend);
    REQUIRE(turn.evidence.has_value());
    CHECK(turn.guard.ok);
    REQUIRE(turn.evidence->top.size() == 3);
    CHECK(turn.reply.find(f.cfg.guard.required_disclaimer) != std::string::npos);
    for (const ScoredItem& item : turn.evidence->top)
    {
        CHECK(turn.reply.find(item.item->token) != std::string::npos);
        const auto* qual_only =
            std::get_if<bool>(f.catalog.Get(*item.item, "is_qual_only"));
        REQUIRE(qual_only != nullptr);
        CHECK_FALSE(*qual_only);
        const auto* horizon = std::get_if<std::int64_t>(
            f.catalog.Get(*item.item, "min_horizon_months"));
        const auto* dd = std::get_if<double>(
            f.catalog.Get(*item.item, "max_drawdown_percent"));
        REQUIRE(horizon != nullptr);
        REQUIRE(dd != nullptr);
        CHECK(*horizon <= 60);
        CHECK(*dd <= 20.0);
    }
    // The three picks are genuinely different asset classes.
    std::vector<std::string> groups;
    for (const ScoredItem& item : turn.evidence->top) groups.push_back(item.item->group);
    std::sort(groups.begin(), groups.end());
    CHECK(std::adjacent_find(groups.begin(), groups.end()) == groups.end());

    // Turn 3: the user pushes back, and the answer is grounded in turn 2.
    const std::string evidence_before = DescribeEvidence(*turn.evidence);
    const AdvisoryTurn objection = engine.Converse("\u0430 \u0435\u0441\u043b\u0438 \u0440\u044b\u043d\u043e\u043a \u0443\u043f\u0430\u0434\u0451\u0442?");
    INFO(objection.reply);
    CHECK(objection.kind == TurnKind::kObjection);
    REQUIRE(objection.evidence.has_value());
    CHECK(DescribeEvidence(*objection.evidence) == evidence_before);
    CHECK(objection.guard.ok);
    CHECK(objection.reply.find(f.cfg.guard.required_disclaimer) != std::string::npos);
}

TEST_CASE("advisory example: scoring is bit-exact across runs",
          "[taskmosaic][advisory]")
{
    const ExampleFixture f = LoadExample();
    SlotMap slots;
    slots["qualification"] = std::string("unqualified");
    slots["horizon_months"] = std::int64_t{60};
    slots["drawdown_tolerance_percent"] = 20.0;

    const DecisionEvidence first = Solve(slots, f.catalog, f.cfg);
    const DecisionEvidence second = Solve(slots, f.catalog, f.cfg);
    const DecisionEvidence third = Solve(slots, f.catalog, f.cfg);
    REQUIRE(first.top.size() == 3);
    CHECK(DescribeEvidence(first) == DescribeEvidence(second));
    CHECK(DescribeEvidence(second) == DescribeEvidence(third));

    // Ranking is monotonically non-increasing, and the top is capped by top_k.
    for (std::size_t i = 1; i < first.ranked.size(); ++i)
        CHECK(first.ranked[i - 1].total_micros >= first.ranked[i].total_micros);
    CHECK(first.top.size() <=
          static_cast<std::size_t>(f.cfg.scoring.top_k));
}

TEST_CASE("advisory render: the objection answer may cite a slot",
          "[taskmosaic][advisory]")
{
    // The configured answer is itself a template: an answer that cannot name the
    // user's own horizon would have to be rewritten per turn.
    GuardFixture f = MakeRenderFixture();
    f.cfg.objection.answer = "\u0432\u0430\u0448 \u0441\u0440\u043e\u043a — {{slot.horizon_months}} \u043c\u0435\u0441.";
    const SlotMap slots = RenderSlots();
    TemplateTextGenerator gen(f.cfg);
    const RenderResult r =
        gen.Generate(MakeRenderRequest(f, slots, RenderKind::kObjection));
    INFO(r.text);
    REQUIRE(r.ok);
    CHECK(r.text.find("\u0432\u0430\u0448 \u0441\u0440\u043e\u043a — 60 \u043c\u0435\u0441.") != std::string::npos);
    CHECK(r.text.find("{{") == std::string::npos);
}

TEST_CASE("advisory render: the preamble separates itself from the body",
          "[taskmosaic][advisory]")
{
    // A template that writes {{preamble}}{{objection_answer}} must not glue the
    // two sentences together when the preamble is present.
    GuardFixture f = MakeRenderFixture();
    f.cfg.render.objection_template = "{{preamble}}{{objection_answer}}";
    f.cfg.objection.answer = "\u043f\u0430\u0434\u0435\u043d\u0438\u0435 \u0432\u043e\u0437\u043c\u043e\u0436\u043d\u043e";
    const SlotMap slots = RenderSlots();
    TemplateTextGenerator gen(f.cfg);
    const RenderResult r =
        gen.Generate(MakeRenderRequest(f, slots, RenderKind::kObjection, true));
    INFO(r.text);
    REQUIRE(r.ok);
    CHECK(r.text == "\u041d\u0430\u0447\u043d\u0451\u043c \u0441 \u043e\u0441\u043d\u043e\u0432.\n\n\u043f\u0430\u0434\u0435\u043d\u0438\u0435 \u0432\u043e\u0437\u043c\u043e\u0436\u043d\u043e");
}

TEST_CASE("advisory perf: the deterministic nodes cost microseconds",
          "[taskmosaic][advisory][perf]")
{
    // The pipeline's claim is that everything except the generator is arithmetic
    // on in-memory values. The generator is the only thing allowed to be slow.
    // Both numbers below are measured after a warm-up, so a first-call page-fault
    // or a cold allocator is not what the assertion sees.
    const ExampleFixture f = LoadExample();
    SlotMap slots;
    slots["qualification"] = std::string("unqualified");
    slots["horizon_months"] = std::int64_t{60};
    slots["drawdown_tolerance_percent"] = 20.0;

    // Warm up: compile the declarative regexes and touch every code path once.
    bool sticky = false;
    const std::string utterance =
        "\u043d\u0430 5 \u043b\u0435\u0442, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 \u0434\u043e 20 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432, \u044f \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439";
    ExtractSlots(utterance, slots, f.cfg, sticky);
    const DecisionEvidence warm = Solve(slots, f.catalog, f.cfg);
    CheckRenderedReply("x", warm, slots, f.cfg);

    constexpr int kRuns = 50;
    auto time_solver = [&] {
        const auto started = std::chrono::steady_clock::now();
        for (int i = 0; i < kRuns; ++i) Solve(slots, f.catalog, f.cfg);
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now() - started)
                   .count() / kRuns;
    };
    const DecisionEvidence ev = Solve(slots, f.catalog, f.cfg);
    const std::string clean =
        "MMF «\u0414\u0435\u043d\u0435\u0436\u043d\u044b\u0439 \u0440\u044b\u043d\u043e\u043a», \u0438\u0437\u0434\u0435\u0440\u0436\u043a\u0438 0,25%, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 0,50%\n"
        "OZS \u043a\u043e\u0440\u043e\u0442\u043a\u0438\u0435 \u041e\u0424\u0417 0,60% 4,00%\nOZL \u0434\u043b\u0438\u043d\u043d\u044b\u0435 \u041e\u0424\u0417 0,70% 15,00%\n"
        "\u0418\u0441\u043a\u043b\u044e\u0447\u0435\u043d\u043e: 6. " + f.cfg.guard.required_disclaimer;
    auto time_guard = [&] {
        const auto started = std::chrono::steady_clock::now();
        for (int i = 0; i < kRuns; ++i)
            CheckRenderedReply(clean, ev, slots, f.cfg);
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now() - started)
                   .count() / kRuns;
    };
    const long long solver_us = time_solver();
    const long long guard_us = time_guard();

    // Extraction compiles nothing per turn any more (the regex cache), but it
    // still runs the regex engine over the utterance, so its budget is looser.
    const auto started = std::chrono::steady_clock::now();
    for (int i = 0; i < kRuns; ++i) ExtractSlots(utterance, slots, f.cfg, sticky);
    const long long extract_us =
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started)
            .count() / kRuns;

    INFO("solver " << solver_us << " us, guard " << guard_us
                   << " us, extract " << extract_us << " us");
    // These are ceilings, not expectations: this target runs in the Debug tree
    // (-O0), where the same arithmetic measures 20-50x slower than Release. What
    // the case proves is that no node hides I/O, file parsing or an allocation
    // storm behind a name that says "arithmetic"; the demo run reports the
    // actual per-turn microseconds.
    CHECK(solver_us < 20000);
    CHECK(guard_us < 20000);
    CHECK(extract_us < 50000);
}


TEST_CASE("advisory solver: top_k larger than the catalogue returns what exists",
          "[taskmosaic][advisory]")
{
    // The config cannot know how many items a catalogue holds, so top_k is not
    // validated against it. A short list is the honest result, not a padding.
    SolveSetup setup =
        MakeSolveSetup(kSolveCriteria, "", 2, /*top_k=*/10, kSolveCatalogThree);
    const DecisionEvidence ev =
        Solve(SolveSlots("qualified", 24), setup.catalog, setup.cfg);
    CHECK(ev.top.size() == ev.ranked.size());
    CHECK(ev.top.size() == 3);
    CHECK(HasNote(ev, "diversification relaxed") == false);
    for (std::size_t i = 0; i < ev.top.size(); ++i)
        CHECK(ev.top[i].rank == static_cast<int>(i + 1));
}

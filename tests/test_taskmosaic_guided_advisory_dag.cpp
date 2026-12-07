// GuidedAdvisoryDag — the domain-neutral advisory pipeline (host-only).
//
// One file, one target: every node of the 4-node DAG, its declarative config,
// the reference instantiation and the neutrality scan that keeps the library
// free of any single vertical's vocabulary. Spec:
// docs/superpowers/specs/2026-12-07-taskmosaic-guided-advisory-dag-design.md
#include <catch2/catch_test_macros.hpp>

#include <taskmosaic/advisory/catalog.h>
#include <taskmosaic/advisory/config.h>
#include <taskmosaic/advisory/extract.h>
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

// ── Task 2: declarative config ─────────────────────────────────────────────

namespace {

const char* kSlotA =
    R"J({"key":"a","type":"integer","required":true,"label":"A","question":"A?",)J"
    R"J("regex":[{"pattern":"(\\d+)","multiplier":1}],)J"
    R"J("phrases":[{"phrase":"one","value":1}]})J";

const char* kCriterionA =
    R"J({"id":"c","weight":100,"kind":"numeric_range","field":"score",)J"
    R"J("direction":"higher_better","range":[0,10]})J";

const char* kGuardBanned = R"("banned_phrases":["гарантированн"])";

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
    std::string disclaimer = R"("не рекомендация")";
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
    CHECK(cfg.guard.required_disclaimer == "не рекомендация");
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
    d.guard_banned = R"("banned_phrases":["ГАРАНТИРОВАНН","  Покупайте   только "])";
    d.slots = R"J({"key":"a","type":"integer","label":"A","question":"A?",)J"
              R"("phrases":[{"phrase":"Два Года","value":24}]})";
    AdvisoryConfig cfg;
    std::vector<ConfigError> errs;
    const bool ok = ParseAdvisoryConfig(d.Render(), cfg, errs);
    INFO(Joined(errs));
    REQUIRE(ok);
    CHECK(cfg.guard.banned_phrases[0] == "гарантированн");
    CHECK(cfg.guard.banned_phrases[1] == "покупайте только");
    CHECK(cfg.slots[0].phrases[0].first == "два года");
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

const char* kSlotHorizon = R"J({"key":"horizon_months","type":"integer","required":true,"label":"срок","question":"На какой срок?","min":1,"max":120,"regex":[{"pattern":"(\\d+)\\s*(?:год\\w*|лет\\w*)","multiplier":12}],"phrases":[{"phrase":"полгода","value":6},{"phrase":"два года","value":24},{"phrase":"год","value":12}]})J";

const char* kSlotTolerance = R"J({"key":"tolerance","type":"float","required":true,"label":"просадка","question":"Какая просадка терпима?","min":0,"max":100,"regex":[{"pattern":"(\\d+(?:[.,]\\d+)?)\\s*(?:процент\\w*|%)","multiplier":1}]})J";

const char* kSlotQualification = R"J({"key":"qualification","type":"enum","required":true,"label":"статус","question":"Вы квалифицированный?","values":["qualified","unqualified"],"phrases":[{"phrase":"неквалифицированный","value":"unqualified"},{"phrase":"квалифицированный","value":"qualified"}]})J";

const char* kSlotNote = R"J({"key":"note","type":"string","label":"заметка","question":"Заметка?","phrases":[{"phrase":"срочно","value":"urgent"}]})J";

const char* kSlotAware = R"J({"key":"market_aware","type":"boolean","label":"опыт","question":"Есть опыт?","phrases":[{"phrase":"да","value":true},{"phrase":"нет","value":false}]})J";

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
        ExtractSlots("хочу на 5 лет, просадка до 20,5 процента", slots, cfg, sticky);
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

    // "неквалифицированный" must not also satisfy "квалифицированный".
    ExtractSlots("я неквалифицированный", slots, cfg, sticky);
    CHECK(AsStr(slots, "qualification") == "unqualified");

    // "два года" (24) beats the bare "год" (12).
    ExtractSlots("на два года", slots, cfg, sticky);
    CHECK(AsInt(slots, "horizon_months") == 24);
}

TEST_CASE("advisory extract: a correction replaces the earlier value",
          "[taskmosaic][advisory]")
{
    const AdvisoryConfig cfg = FullExtractConfig();
    SlotMap slots;
    bool sticky = false;
    ExtractionResult r = ExtractSlots("на 2 года", slots, cfg, sticky);
    CHECK(AsInt(slots, "horizon_months") == 24);
    CHECK(r.changed);

    r = ExtractSlots("нет, лучше на 7 лет", slots, cfg, sticky);
    CHECK(AsInt(slots, "horizon_months") == 84);
    CHECK(r.changed);
    // "нет" is a declared boolean phrase too, so the count is not asserted; the
    // horizon match is what the correction is about.
    bool horizon_seen = false;
    for (const SlotMatch& m : r.matches)
        if (m.slot == "horizon_months")
        {
            horizon_seen = true;
            CHECK(m.matched_text == "7 лет");
        }
    CHECK(horizon_seen);

    // A turn that repeats the same value changes nothing.
    r = ExtractSlots("на 7 лет", slots, cfg, sticky);
    CHECK_FALSE(r.changed);
}

TEST_CASE("advisory extract: clamping keeps the value and records it",
          "[taskmosaic][advisory]")
{
    const AdvisoryConfig cfg = FullExtractConfig();
    SlotMap slots;
    bool sticky = false;
    const ExtractionResult r = ExtractSlots("на 300 лет", slots, cfg, sticky);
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

    r = ExtractSlots("просадка 15 процентов", slots, cfg, sticky);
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
    cfg.explain.phrases = {NormalizeUtf8("ничего не понимаю")};
    cfg.objection.phrases = {NormalizeUtf8("а если рынок упадёт")};
    cfg.objection.answer = "падение возможно";

    SlotMap slots;
    bool sticky = false;
    ExtractionResult r =
        ExtractSlots("я ничего не понимаю", slots, cfg, sticky);
    CHECK(r.wants_explanation);
    CHECK(sticky);

    r = ExtractSlots("на 3 года", slots, cfg, sticky);
    CHECK(r.wants_explanation);  // session memory
    CHECK_FALSE(r.objection);

    r = ExtractSlots("а если рынок упадет?", slots, cfg, sticky);
    CHECK(r.objection);  // folded ё: "упадёт" and "упадет" are the same phrase
    CHECK(r.objection_answer == "падение возможно");
}

TEST_CASE("advisory extract: boolean and string slots", "[taskmosaic][advisory]")
{
    const AdvisoryConfig cfg = FullExtractConfig();
    SlotMap slots;
    bool sticky = false;
    ExtractSlots("опыт есть, да. и срочно", slots, cfg, sticky);
    const auto aware = slots.find("market_aware");
    REQUIRE(aware != slots.end());
    CHECK(std::get<bool>(aware->second));
    CHECK(AsStr(slots, "note") == "urgent");
}

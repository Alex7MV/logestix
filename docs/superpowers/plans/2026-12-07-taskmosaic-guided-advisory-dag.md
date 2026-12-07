# GuidedAdvisoryDag Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **This tree forbids subagents** (`AGENTS.md`, "Autonomous Mode: No parallel/subagents"). Use `superpowers:executing-plans` (native) only.

**Goal:** Add `libs/taskmosaic` — a domain-neutral, in-process 4-node advisory DAG — plus a declarative `examples/finmayak_advisor/` instantiation and a demo runner, each task driven RED → GREEN.

**Architecture:** One C++20 static library (`lsxtaskmosaic`) owns slot extraction, deterministic constraint solving and scoring, grounded rendering through an injectable `IGuidedTextGenerator`, and a post-render anti-hallucination guard. All state crosses node boundaries as typed in-memory values; the only external surface is the generator interface. A second binary in `apps/taskmosaic/` runs a scripted dialogue and prints a per-node trace.

**Tech Stack:** C++20, simdjson (DOM) for declarative JSON, `std::regex` (ECMAScript) for numeric rules, `absl::flat_hash_map`/`absl::strings`, Catch2 v3, CMake + CTest (`lsx_add_test`).

**Spec:** `docs/superpowers/specs/2026-12-07-taskmosaic-guided-advisory-dag-design.md`

## Global Constraints

- Library links `simdjson::simdjson`, `absl::strings`, `absl::flat_hash_map`, `absl::btree` only. **Never `lsxcommon`, `lsxnetwork`, Arrow or CUDA.**
- The library **never logs** and never prints. Trace is data (`TraceEvent`); the demo renders it with `lsxcommon::log::info`.
- `absl::StrFormat` is printf-style: `%s`, `%d`, `%u`, `%.2f`. Never `{}`.
- No `std::cout`/`printf`/`fprintf` in `libs/` or `apps/` (`test_logging_guard`).
- Every new CTest target: one label (`fast` here), no `RESOURCE_LOCK` (host-only).
- New `tests/test_*.cpp` must be added to `_NON_MODEL_TESTS` in `tools/gen_model_manifest.py`.
- Fixture paths are absolute via the `LSX_SOURCE_DIR` compile define; never relative to the CWD.
- `libs/taskmosaic/**` must contain **zero** domain stems (finmayak, fund, ПИФ, облигац, акци, ОФЗ, золот, просадк, квалифицирован, портфел, etf, …). The scan in Task 1 enforces it from the first commit.
- Integer micro-units (`1e6`) everywhere in scoring and in the guard's number comparison. Doubles only at the JSON boundary.

## Review Focus

1. **Overlapping phrases in one utterance** — "я неквалифицированный" must not also match "квалифицированный"; "два года" must beat a bare "год". Test in Task 4.
2. **Correct-looking but swapped numbers** — two mentioned items whose fees are exchanged must be rejected as `misattributed_number`, not accepted. Test in Task 6.
3. **User skips the optional slot** — the remaining weights must still produce a full 100-point scale (active-weight normalisation), not a silently lower score. Test in Task 5.
4. **Diversification cap cannot be met** — must relax with a recorded note and still return `top_k`, never fewer or an infinite loop. Test in Task 5.
5. **Mid-dialogue correction** — "нет, лучше на 7 лет" replaces an earlier horizon and re-derives the missing set. Test in Task 4.

---

### Task 1: Library skeleton, text/value primitives, neutrality guard

**Files:**
- Create: `libs/taskmosaic/CMakeLists.txt`
- Modify: `libs/CMakeLists.txt` (add `add_subdirectory(taskmosaic)`)
- Create: `libs/taskmosaic/include/taskmosaic/advisory/value.h`
- Create: `libs/taskmosaic/include/taskmosaic/advisory/text.h`
- Create: `libs/taskmosaic/src/value.cpp`
- Create: `libs/taskmosaic/src/text.cpp`
- Create: `tests/test_taskmosaic_guided_advisory_dag.cpp`
- Modify: `tests/CMakeLists.txt` (register the target near the other `lsx_add_test` blocks, e.g. after `test_config_json`)
- Modify: `tools/gen_model_manifest.py` (`_NON_MODEL_TESTS` frozenset)

**Interfaces:**
- Produces:
  - `namespace taskmosaic::advisory`
  - `enum class SlotType { kInteger, kFloat, kEnum, kBoolean, kString };`
  - `bool ParseSlotType(std::string_view, SlotType&);` / `const char* SlotTypeName(SlotType);`
  - `using AdvisoryValue = std::variant<std::int64_t, double, bool, std::string>;`
  - `std::int64_t ToMicros(double v);` — `llround(v * 1e6)`
  - `std::string FormatMicros(std::int64_t micros, int decimals, char separator);`
  - `std::string ToString(const AdvisoryValue&);`
  - `std::string NormalizeUtf8(std::string_view in, bool fold_yo = false);`
  - `bool IsWordByte(unsigned char c);` — `isalnum(c) || c >= 0x80`
  - `std::size_t FindPhrase(std::string_view normalized_hay, std::string_view phrase, std::size_t from = 0);` — boundary-aware, `npos` if none
  - `std::size_t CountPhrase(std::string_view, std::string_view);`

- [ ] **Step 1: Write the failing tests**

In `tests/test_taskmosaic_guided_advisory_dag.cpp`:

```cpp
#include <catch2/catch_test_macros.hpp>
#include <taskmosaic/advisory/text.h>
#include <taskmosaic/advisory/value.h>

using namespace taskmosaic::advisory;

TEST_CASE("advisory text: case folding, whitespace, yo", "[taskmosaic][advisory]") {
    CHECK(NormalizeUtf8("  ПРИВЕТ,   Мир \n") == "привет, мир");
    CHECK(NormalizeUtf8("Ёжик") == "ёжик");
    CHECK(NormalizeUtf8("Ёжик", true) == "ежик");
    CHECK(NormalizeUtf8("a\tb\r\nc") == "a b c");
}

TEST_CASE("advisory text: word boundaries", "[taskmosaic][advisory]") {
    CHECK(FindPhrase("я неквалифицированный инвестор", "квалифицированный") == std::string::npos);
    CHECK(FindPhrase("я квалифицированный инвестор", "квалифицированный") == 2);
    CHECK(FindPhrase("на два года", "год") == std::string::npos);
    CHECK(CountPhrase("год, год и ещё год", "год") == 3);
}

TEST_CASE("advisory value: micros round-trip is integer-only", "[taskmosaic][advisory]") {
    CHECK(ToMicros(0.45) == 450000);
    CHECK(ToMicros(-1.25) == -1250000);
    CHECK(FormatMicros(450000, 2, ',') == "0,45");
    CHECK(FormatMicros(-1250000, 2, '.') == "-1.25");
    CHECK(FormatMicros(18000000, 0, '.') == "18");
    CHECK(ToString(AdvisoryValue{std::int64_t{24}}) == "24");
    CHECK(ToString(AdvisoryValue{std::string{"x"}}) == "x");
    CHECK(ToString(AdvisoryValue{true}) == "true");
}

TEST_CASE("advisory: library source carries no domain vocabulary", "[taskmosaic][advisory]") {
    // Scans libs/taskmosaic/{include,src}. Stems live here, in tests/ only.
    // Cyrillic stems match as substrings; Latin stems shorter than 5 chars match
    // at word boundaries.
}
```

The neutrality case body: recursively walk `${LSX_SOURCE_DIR}/libs/taskmosaic/include` and `/src`, read every `.h`/`.cpp`, `NormalizeUtf8` each file (both `fold_yo=false` and `true`), and `FAIL_CHECK` each hit with `file:stem`. Banned list (exact strings):

```
finmayak, фин маяк, пиф, бпиф, фонд, fund, инвест, облигац, акци,
доходност, офз, золот, просадк, квалифицирован, портфел, portfolio, etf
```

- [ ] **Step 2: Run to verify RED**

Run: `cmake --build build/linux-debug --target test_taskmosaic_guided_advisory_dag 2>&1 | tail -20`
Expected: configure error (`examples`/lib target absent) or compile error — no `lsxtaskmosaic` target yet.

- [ ] **Step 3: Create the library and register it**

`libs/taskmosaic/CMakeLists.txt`:

```cmake
add_library(lsxtaskmosaic STATIC
    src/value.cpp
    src/text.cpp)
target_include_directories(lsxtaskmosaic
    PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_link_libraries(lsxtaskmosaic PUBLIC
    simdjson::simdjson absl::strings absl::flat_hash_map absl::btree)
set_target_properties(lsxtaskmosaic PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
```

`normalize`: walk bytes; ASCII `A-Z` → `+0x20`; two-byte `D0 90..AF` → `D0 B0..AF`; `D0 81` (`Ё`) → `D1 91` (`ё`); `fold_yo` maps `D1 91` → `D0 B5`. Whitespace (`\t\n\r `) collapses to one space; leading/trailing space trimmed.

`tests/CMakeLists.txt` — after the `test_config_json` block:

```cmake
# ── TaskMosaic advisory DAG (host-only, domain-neutral pipeline) ───────────
lsx_add_test(NAME test_taskmosaic_guided_advisory_dag
    LINK lsxtaskmosaic
    DEFINE "LSX_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\""
    LABEL fast)
```

`tools/gen_model_manifest.py`: add `"test_taskmosaic_guided_advisory_dag"` to `_NON_MODEL_TESTS` with a one-line comment (`TaskMosaic advisory pipeline: infrastructure, owns no model`).

- [ ] **Step 4: Run to verify GREEN**

Run: `cmake --build build/linux-debug --target test_taskmosaic_guided_advisory_dag && ctest --test-dir build/linux-debug -R '^test_taskmosaic_guided_advisory_dag$' -V`
Expected: 4 test cases pass.

- [ ] **Step 5: Guard tests still green**

Run: `ctest --test-dir build/linux-debug -R 'test_manifest_sync|test_ctest_labels_guard|test_logging_guard|test_absl_format_guard' -V`
Expected: all pass (the claim row and label are in place).

- [ ] **Step 6: Commit**

```bash
git add libs/CMakeLists.txt libs/taskmosaic tests/test_taskmosaic_guided_advisory_dag.cpp \
        tests/CMakeLists.txt tools/gen_model_manifest.py
git commit -m "feat: add lsxtaskmosaic with UTF-8 text and micro-unit value primitives"
```

---

### Task 2: Declarative config model and exhaustive validation

**Files:**
- Create: `libs/taskmosaic/include/taskmosaic/advisory/config.h`
- Create: `libs/taskmosaic/src/config.cpp`
- Modify: `libs/taskmosaic/CMakeLists.txt` (add `src/config.cpp`)
- Modify: `tests/test_taskmosaic_guided_advisory_dag.cpp`

**Interfaces:**
- Consumes: `SlotType`, `AdvisoryValue`, `NormalizeUtf8` (Task 1).
- Produces (all in `taskmosaic::advisory`):

```cpp
struct RegexRule { std::string pattern; int capture_group = 1;
                   double multiplier = 1.0; double offset = 0.0; };
struct SlotSchemaEntry {
    std::string key, label, question, help;
    SlotType type = SlotType::kString;
    bool required = false;
    bool has_min = false, has_max = false;
    double min_value = 0.0, max_value = 0.0;
    std::vector<std::string> values;                                   // enum
    std::vector<std::pair<std::string, AdvisoryValue>> phrases;        // normalised phrase -> value
    std::vector<RegexRule> regex;
};
struct IntentConfig { std::vector<std::string> phrases; std::string answer; };
struct CatalogFieldSchema { std::string key; SlotType type = SlotType::kString; bool required = false; };
struct CatalogSchema { std::string id_field = "id", label_field = "name",
                       token_field = "ticker", pros_field = "pros", cons_field = "cons";
                       std::vector<CatalogFieldSchema> fields;
                       const CatalogFieldSchema* Find(std::string_view key) const; };
struct Operand { std::string field, slot, op; std::optional<AdvisoryValue> literal; };
struct ConstraintWhen { std::string slot, op; AdvisoryValue value{}; };
struct HardConstraint { std::string id, reason;
                        std::optional<ConstraintWhen> when; Operand check; };
enum class CriterionKind { kNumericRange, kEnumRank, kClientCap, kMatch };
enum class Direction { kHigherBetter, kLowerBetter };
struct Criterion { std::string id, label; int weight = 0; CriterionKind kind = CriterionKind::kNumericRange;
                   std::string field; Direction direction = Direction::kHigherBetter;
                   double lo = 0.0, hi = 0.0;                 // numeric_range
                   std::vector<std::string> ranks;            // enum_rank
                   std::string slot; bool optional = false;   // client_cap / match
                   double cap_range = 0.0; };                 // client_cap falloff, 0 = hard cut
struct Diversification { std::string field; int max_per_group = 0; };
struct ScoringConfig { std::vector<Criterion> criteria; int top_k = 3; Diversification diversification; };
struct GuardConfig { std::string identifier_pattern, number_pattern;
                     std::vector<std::string> extra_identifiers;
                     std::int64_t number_tolerance_micros = 0;
                     bool numbers_from_slots = true, numbers_from_top_k = true;
                     std::vector<double> extra_numbers;
                     std::vector<std::string> banned_phrases;      // stored normalised
                     std::string required_disclaimer;
                     bool must_mention_all_evidence = true; };
struct RenderConfig { int max_retries = 2, clarifier_limit = 2;
                      std::string brief, reply_template, objection_template, fallback_template;
                      char decimal_separator = '.'; };
struct DomainConfig { std::string id, title, persona, explanation_preamble, tone; };
struct AdvisoryConfig {
    int schema_version = 1; DomainConfig domain;
    std::vector<SlotSchemaEntry> slots;
    IntentConfig explain, objection;
    CatalogSchema catalog; std::vector<HardConstraint> hard_constraints;
    ScoringConfig scoring; GuardConfig guard; RenderConfig render;
    const SlotSchemaEntry* FindSlot(std::string_view key) const;
    const CatalogFieldSchema* FindCatalogField(std::string_view key) const;
};
struct ConfigError { std::string path, message; };
bool ParseAdvisoryConfig(std::string_view json, AdvisoryConfig& out,
                         std::vector<ConfigError>& errs);
bool LoadAdvisoryConfigFile(const std::string& path, AdvisoryConfig& out,
                            std::vector<ConfigError>& errs);
```

- [ ] **Step 1: Write the failing tests**

Use a `MinimalConfig()` helper returning the JSON below (all ids/values pinned so later tasks can reuse it):

```json
{"schema_version":1,
 "domain":{"id":"d","title":"t"},
 "slots":[{"key":"a","type":"integer","required":true,"label":"A","question":"A?",
           "regex":[{"pattern":"(\\d+)","multiplier":1}],
           "phrases":[{"phrase":"one","value":1}]}],
 "catalog":{"fields":[{"key":"score","type":"float"}]},
 "scoring":{"criteria":[{"id":"c","weight":100,"kind":"numeric_range",
                         "field":"score","direction":"higher_better","range":[0,10]}],
            "top_k":3},
 "guard":{"identifier_pattern":"[A-Z]{2,6}","number_pattern":"\\d+(?:[.,]\\d+)?",
          "banned_phrases":["гарантированн"],"required_disclaimer":"не рекомендация"},
 "render":{"max_retries":1,"reply_template":"x{{disclaimer}}",
           "objection_template":"y{{disclaimer}}","fallback_template":"z{{disclaimer}}"}}
```

Cases (each mutates the minimal document and asserts on `errs`):

```cpp
TEST_CASE("advisory config: minimal document parses", "[taskmosaic][advisory]") {
    AdvisoryConfig cfg; std::vector<ConfigError> errs;
    REQUIRE(ParseAdvisoryConfig(MinimalConfig(), cfg, errs));
    CHECK(errs.empty());
    REQUIRE(cfg.slots.size() == 1);
    CHECK(cfg.slots[0].type == SlotType::kInteger);
    CHECK(cfg.slots[0].phrases[0].first == "one");
    CHECK(cfg.scoring.criteria[0].weight == 100);
    CHECK(cfg.render.max_retries == 1);
    REQUIRE(cfg.FindSlot("a") != nullptr);
    CHECK(cfg.FindSlot("b") == nullptr);
}

TEST_CASE("advisory config: validation rejects with a JSON path", "[taskmosaic][advisory]") {
    // one REQUIRE per row: exact path substring in errs[0].path
    // {mutator, expected_path}
    // unknown slot type            -> "slots[0].type"
    // duplicate slot key           -> "slots[1].key"
    // required slot without question -> "slots[0].question"
    // enum slot without values     -> "slots[0].values"
    // phrase value outside values  -> "slots[0].phrases[0].value"
    // weights not summing to 100   -> "scoring.criteria"
    // top_k < 1                    -> "scoring.top_k"
    // criterion on unknown field   -> "scoring.criteria[0].field"
    // numeric_range on string field -> "scoring.criteria[0].kind"
    // max_per_group < 1            -> "scoring.diversification.max_per_group"
    // empty banned_phrases         -> "guard.banned_phrases"
    // missing required_disclaimer  -> "guard.required_disclaimer"
    // max_retries < 0              -> "render.max_retries"
    // missing reply_template       -> "render.reply_template"
    // invalid JSON                 -> "json"
}
```

Also assert banned phrases are stored **normalised** (`"ГАРАНТИРОВАНН"` → `"гарантированн"`).

- [ ] **Step 2: Run to verify RED**

Run: `cmake --build build/linux-debug --target test_taskmosaic_guided_advisory_dag 2>&1 | tail -20`
Expected: compile error — `config.h` absent.

- [ ] **Step 3: Implement the parser**

simdjson DOM (`simdjson::dom::parser`, `padded_string`), mirroring `apps/taskmosaic/src/config.cpp:27-83` in style. Validation runs **after** the structural walk and appends to `errs`; `ParseAdvisoryConfig` returns `errs.empty()`. Every message is a short English sentence; `path` is built as `slots[2].phrases[0].value`.

Operand shape: `{field, op, value}` (literal, coerced by the declared catalog field type) **or** `{field, op, slot}` (client slot), never both and never neither — both malformed forms are validation errors with the contract's path (`hard_constraints[0].check`).

- [ ] **Step 4: Run to verify GREEN**

Run: `cmake --build build/linux-debug --target test_taskmosaic_guided_advisory_dag && ctest --test-dir build/linux-debug -R '^test_taskmosaic_guided_advisory_dag$' -V`
Expected: all cases pass, including 15 validation rows.

- [ ] **Step 5: Commit**

```bash
git add libs/taskmosaic tests/test_taskmosaic_guided_advisory_dag.cpp
git commit -m "feat: parse and validate the declarative advisory DAG config"
```

---

### Task 3: Declarative catalogue

**Files:**
- Create: `libs/taskmosaic/include/taskmosaic/advisory/catalog.h`
- Create: `libs/taskmosaic/src/catalog.cpp`
- Modify: `libs/taskmosaic/CMakeLists.txt`, `tests/test_taskmosaic_guided_advisory_dag.cpp`

**Interfaces:**
- Consumes: `AdvisoryConfig`, `CatalogSchema`, `AdvisoryValue` (Tasks 1–2).
- Produces:

```cpp
struct CatalogItem {
    std::size_t index = 0;              // position in Catalog::items
    std::string id, label, token, group;
    std::vector<std::string> pros, cons;
    absl::flat_hash_map<std::string, AdvisoryValue> fields;   // every catalog.fields entry
};
struct Catalog {
    std::vector<CatalogItem> items;
    const AdvisoryValue* Get(const CatalogItem&, std::string_view field) const;
    const CatalogItem* FindById(std::string_view id) const;
    const CatalogItem* FindByToken(std::string_view token) const;
};
bool ParseCatalog(std::string_view json, const AdvisoryConfig&, Catalog& out,
                  std::vector<ConfigError>& errs);
bool LoadCatalogFile(const std::string& path, const AdvisoryConfig&, Catalog& out,
                     std::vector<ConfigError>& errs);
```

`group` is the item's value for `cfg.scoring.diversification.field`, rendered with `ToString` (empty when the field is undeclared or absent). `pros`/`cons` are `pros_field`/`cons_field` string arrays.

- [ ] **Step 1: Write the failing tests**

Synthetic 3-item document, then:

```cpp
TEST_CASE("advisory catalog: parses declared fields and derives group", ...)
// items[0]: id "A1", ticker "AAA", name "Alpha", score 1.5, group from diversification field "g1"
// CHECK cat.items[0].token == "AAA"; CHECK(ToString(*cat.Get(cat.items[0], "score")) == "1.5");
// CHECK cat.items[0].group == "g1"; CHECK cat.FindByToken("AAA")->index == 0;
// CHECK(cat.Get(cat.items[0], "nope") == nullptr);

TEST_CASE("advisory catalog: rejects malformed items with a path", ...)
// required field missing on items[1]        -> "items[1].score"
// duplicate id                              -> "items[2].id"
// duplicate ticker                          -> "items[2].AAA"   (path prefix "items[2]")
// declared float field holding a string     -> "items[0].score"
// pros not an array of strings              -> "items[0].pros"
// invalid JSON                              -> "json"
```

- [ ] **Step 2: RED** — `cmake --build build/linux-debug --target test_taskmosaic_guided_advisory_dag`; expect missing `catalog.h`.

- [ ] **Step 3: Implement** `ParseCatalog` (DOM, same style). Numbers: `float` fields keep the double verbatim (micros are produced by the solver/guard, not stored); `integer` fields store `int64_t`; arrays of strings are copied in document order.

- [ ] **Step 4: GREEN** — build the target and run the Catch2 test; all cases pass.

- [ ] **Step 5: Commit** — `git commit -m "feat: parse the declarative advisory catalogue"`.

---

### Task 4: SlotExtractorNode

**Files:**
- Create: `libs/taskmosaic/include/taskmosaic/advisory/extract.h`
- Create: `libs/taskmosaic/src/extract.cpp`
- Modify: `libs/taskmosaic/CMakeLists.txt`, `tests/test_taskmosaic_guided_advisory_dag.cpp`

**Interfaces:**
- Consumes: `AdvisoryConfig`, `SlotSchemaEntry`, `RegexRule`, `NormalizeUtf8`, `FindPhrase`, `SlotType`.
- Produces:

```cpp
using SlotMap = absl::flat_hash_map<std::string, AdvisoryValue>;
struct SlotMatch { std::string slot; std::string matched_text; bool from_regex = false;
                   bool clamped = false; double before_clamp = 0.0; };
struct ExtractionResult {
    std::vector<SlotMatch> matches;              // declaration order of slots
    bool wants_explanation = false;
    bool objection = false;
    std::string objection_answer;                // cfg.objection.answer when objection
    bool changed = false;                        // any slot value differs from before
    std::vector<std::string> missing_required_slots;   // declaration order
};
ExtractionResult ExtractSlots(std::string_view utterance, SlotMap& inout,
                              const AdvisoryConfig& cfg, bool& wants_explanation_sticky);
std::vector<std::string> MissingRequired(const SlotMap&, const AdvisoryConfig&);
```

Rule order (pinned): normalise → longest-phrase match per slot at a word boundary → regex override for numeric slots only → coerce by type → clamp → merge (last write wins) → sticky `wants_explanation` → objection flag → `changed` → missing list.

- [ ] **Step 1: Write the failing tests**

```cpp
TEST_CASE("advisory extract: integer with multiplier and float with comma", ...)
// "хочу на 5 лет, просадка до 20,5 процента" against slots
//   horizon_months (integer, regex "(\\d+)\\s*лет?" multiplier 12)
//   tolerance (float, regex "(\\d+(?:[.,]\\d+)?)\\s*(?:процент|%)" multiplier 1)
// CHECK horizon == 60; CHECK ToMicros(tolerance) == 20500000;

TEST_CASE("advisory extract: longest phrase wins and negation is not a prefix", ...)
// qualification enum with phrases "неквалифицированный"->unqualified, "квалифицированный"->qualified
// "я неквалифицированный" -> unqualified  (NOT qualified)
// horizon phrase "два года"->24 beats "год"->12 in "на два года"

TEST_CASE("advisory extract: a correction replaces the earlier value", ...)
// turn 1 "на 2 года" -> 24 ; turn 2 "нет, лучше на 7 лет" -> 84 ; CHECK changed == true

TEST_CASE("advisory extract: clamp keeps the value and records it", ...)
// slot min 1 max 120, utterance "на 300 лет" -> 120, match.clamped, before_clamp == 3600

TEST_CASE("advisory extract: missing required slots come back in declaration order", ...)
// 3 required slots, only the third supplied -> {"a1","a2"}

TEST_CASE("advisory extract: intents", ...)
// "я ничего не понимаю в этом" -> wants_explanation, sticky across a second call
// "а если рынок упадёт?" -> objection, objection_answer == cfg.objection.answer

TEST_CASE("advisory extract: booleans and strings", ...)
// boolean phrase "да"/"нет"; string slot filled from a quoted phrase table
```

- [ ] **Step 2: RED** — build; missing `extract.h`.

- [ ] **Step 3: Implement.** `std::regex` with `ECMAScript`, compiled per call is acceptable (µs scale, and the demo reports the measurement); phrase scan uses `FindPhrase` in a loop, remembering (length, slot index, position) and taking the first match per slot; regex first-match per slot in declaration order.

- [ ] **Step 4: GREEN** — build + run; all cases pass.

- [ ] **Step 5: Commit** — `git commit -m "feat: extract typed slots declaratively from an utterance"`.

---

### Task 5: DeterministicConstraintSolverNode

**Files:**
- Create: `libs/taskmosaic/include/taskmosaic/advisory/solver.h`
- Create: `libs/taskmosaic/src/solver.cpp`
- Modify: `libs/taskmosaic/CMakeLists.txt`, `tests/test_taskmosaic_guided_advisory_dag.cpp`

**Interfaces:**
- Consumes: `Catalog`, `CatalogItem`, `SlotMap`, `AdvisoryConfig`, `ToMicros`.
- Produces:

```cpp
struct CriterionScore { std::string criterion_id; std::int64_t weight_micros = 0;
                        std::int64_t norm_micros = 0; std::int64_t contribution_micros = 0; };
struct ScoredItem { std::size_t item_index = 0; const CatalogItem* item = nullptr;
                    std::int64_t total_micros = 0;
                    std::vector<CriterionScore> breakdown; int rank = 0; };
struct Rejection { std::string item_id, constraint_id, reason; };
struct DecisionEvidence {
    std::vector<ScoredItem> top;        // diversified, rank 1..n
    std::vector<ScoredItem> ranked;     // every eligible item, sorted, pre-diversification
    std::vector<Rejection> rejected;    // catalogue order
    std::int64_t active_weight_micros = 0;
    std::size_t catalog_size = 0;
    std::vector<std::string> notes;
    std::uint64_t solver_micros = 0;
};
DecisionEvidence Solve(const SlotMap&, const Catalog&, const AdvisoryConfig&);
std::string DescribeEvidence(const DecisionEvidence&);
```

`DecisionEvidence` holds pointers into the `Catalog`; the engine owns both and documents the lifetime.

- [ ] **Step 1: Write the failing tests**

Shared fixture for this task (pinned values, hand-computed):

```
catalog: A(cost 0.0, horizon 12, group x), B(cost 1.5, horizon 24, group y),
         C(cost 3.0, horizon 6,  group x), D(qual-only, cost 0.1, horizon 6, group z)
scoring: cost  30 weight numeric_range [0,3] lower_better
         horizon 70 weight client_cap field min_horizon slot horizon_months, cap_range 12
top_k 2, diversification {asset_class, max_per_group 1}
hard: availability (when qualification==unqualified, check is_qual_only eq false),
      horizon_fit (check min_horizon_months le slot horizon_months)
slots: qualification=unqualified, horizon_months=12
```

Expected (hand-computed, integer micros): `A` cost norm `1e6` → contribution `300000`; horizon 12 ≤ 12 → `700000`; **total `1000000`**.
`B` cost norm `1e6 - 1.5/3*1e6 = 500000` → `150000`; horizon 24 > 12, cap_range 12 → `1e6 - 12*1e6/12 = 0` → `0`; **total `150000`**.
`C` cost norm `0` → `0`; horizon `700000`; **total `700000`**. `D` rejected by `availability` (qual-only).

```cpp
TEST_CASE("advisory solver: hard constraints reject with the constraint id", ...)
// CHECK rejected.size() == 1; CHECK rejected[0].item_id == "D";
// CHECK rejected[0].constraint_id == "availability";
// horizon_fit case: horizon_months = 6 -> B and A rejected by "horizon_fit"

TEST_CASE("advisory solver: totals are exact integer micros", ...)
// ranked order {A,C,B}; CHECK ranked[0].total_micros == 1000000;
// CHECK ranked[1].total_micros == 700000; CHECK ranked[2].total_micros == 150000;
// breakdown: cost norm/weight/contribution of B == {500000, 300000, 150000}

TEST_CASE("advisory solver: contributions sum to the total", ...)
// for every ranked item: sum(contribution) == round(total * active_weight / 1e6)

TEST_CASE("advisory solver: optional criterion redistributes weight", ...)
// scoring variant {cost 30, horizon 50, optional "pref" 20 whose slot is unset}:
// active_weight_micros == 800000 and A total still == 1000000 (not 800000)

TEST_CASE("advisory solver: diversification caps groups and relaxes with a note", ...)
// max_per_group 1, top_k 2 -> top {A,B}
// max_per_group 1 with only A and C eligible, top_k 2 -> top {A,C} and
// notes contains "diversification relaxed"

TEST_CASE("advisory solver: ties break on id and are reproducible", ...)
// two items with identical numbers -> id ascending; DescribeEvidence() equal across 3 runs

TEST_CASE("advisory solver: an empty eligible set is honest", ...)
// horizon_months 3 -> top empty, notes contains "no_eligible_candidates"
```

- [ ] **Step 2: RED** — build; missing `solver.h`.

- [ ] **Step 3: Implement.** Ops `eq,ne,lt,le,gt,ge,in`; numbers compared in micros, strings byte-wise, bools by value. Norm table exactly as the spec §5.7, rounding half-up on the contribution only. Sort by `(total desc, id asc)`. Diversification: one greedy pass, then a relaxation pass appending the remainder and pushing `"diversification relaxed"` once. `DescribeEvidence` prints one line per ranked item: `#<rank> <id> total=<micros> active=<micros>` then `  <criterion> w=… n=… c=…`, then `rejected <id> <constraint>` lines, then `note <text>`.

- [ ] **Step 4: GREEN** — build + run; all cases pass, including the three-run reproducibility check.

- [ ] **Step 5: Commit** — `git commit -m "feat: deterministic constraint solving, scoring and diversification"`.

---

### Task 6: PostRenderGuard

**Files:**
- Create: `libs/taskmosaic/include/taskmosaic/advisory/guard.h`
- Create: `libs/taskmosaic/src/guard.cpp`
- Modify: `libs/taskmosaic/CMakeLists.txt`, `tests/test_taskmosaic_guided_advisory_dag.cpp`

**Interfaces:**
- Consumes: `DecisionEvidence`, `AdvisoryConfig`, `SlotMap`, `NormalizeUtf8`, `ToMicros`.
- Produces:

```cpp
enum class GuardCode { kEmptyReply, kUnknownIdentifier, kUnknownNumber,
                       kMisattributedNumber, kBannedPhrase, kMissingDisclaimer,
                       kMissingEvidenceItem };
struct GuardViolation { GuardCode code; std::string offender;   // the exact token/text
                        std::string detail; };
struct GuardVerdict { bool ok = false; std::vector<GuardViolation> violations;
                      std::uint64_t micros = 0; };
GuardVerdict CheckRenderedReply(std::string_view text, const DecisionEvidence&,
                                const SlotMap&, const AdvisoryConfig&);
const char* GuardCodeName(GuardCode);
```

Order of checks is fixed: `empty_reply` → identifier set → number set → attribution → banned → disclaimer → evidence coverage. Every check appends instead of returning early.

- [ ] **Step 1: Write the failing tests**

Fixture: evidence with two top items `A1` (fees 0.45, drawdown 18) and `A2` (fees 1.20, drawdown 30), `must_mention_all_evidence=true`, disclaimer `"не рекомендация"`, banned stem `"гарантированн"`.

```cpp
TEST_CASE("advisory guard: a clean reply passes", ...)
// "A1 — 0,45% , просадка 18\nA2 — 1,20% , просадка 30\nне рекомендация"

TEST_CASE("advisory guard: invented identifier", ...)
// "A3 — 0,45%" -> kUnknownIdentifier, offender == "A3"

TEST_CASE("advisory guard: invented number", ...)
// "A1 — 0,45%\nA2 — 1,20%\nдоходность 9,99\nне рекомендация" -> kUnknownNumber, offender "9,99"

TEST_CASE("advisory guard: swapped fees are misattributed, not unknown", ...)
// "A1 — 1,20%\nA2 — 0,45%\nне рекомендация" ->
// exactly one kMisattributedNumber with offender "1,20", and zero kUnknownNumber

TEST_CASE("advisory guard: directive phrase", ...)
// "... гарантированная доходность ..." -> kBannedPhrase

TEST_CASE("advisory guard: disclaimer must be present", ...)
// clean text without "не рекомендация" -> kMissingDisclaimer (and nothing else)
// disclaimer present with different case / extra spaces -> passes

TEST_CASE("advisory guard: every evidenced item must be mentioned", ...)
// text mentions only A1 -> kMissingEvidenceItem with offender "A2"

TEST_CASE("advisory guard: empty reply", ...)
// "" and "   \n" -> kEmptyReply
```

- [ ] **Step 2: RED** — build; missing `guard.h`.

- [ ] **Step 3: Implement.** Number parsing accepts `,` and `.` and an optional trailing `%`; `ToMicros` at the boundary. Identifier matches are masked (replaced by spaces of equal length) **before** number extraction. Attribution: mentions of top-item tokens in text order; the window from one mention to the next may contain only that item's numeric catalog fields plus {`rank`, `score_percent`-equivalent micros, slot numerics, `top.size()`}. Tolerance from `guard.number_tolerance_micros`.

- [ ] **Step 4: GREEN** — build + run; all cases pass.

- [ ] **Step 5: Commit** — `git commit -m "feat: add the post-render anti-hallucination guard"`.

---

### Task 7: Generator interface and deterministic template renderer

**Files:**
- Create: `libs/taskmosaic/include/taskmosaic/advisory/generator.h`
- Create: `libs/taskmosaic/include/taskmosaic/advisory/template_renderer.h`
- Create: `libs/taskmosaic/src/template_renderer.cpp`
- Modify: `libs/taskmosaic/CMakeLists.txt`, `tests/test_taskmosaic_guided_advisory_dag.cpp`

**Interfaces:**
- Produces:

```cpp
enum class RenderKind { kReply, kObjection };
struct RenderRequest {
    const DecisionEvidence* evidence = nullptr;
    const SlotMap* slots = nullptr;
    const AdvisoryConfig* config = nullptr;
    std::string_view utterance;
    RenderKind kind = RenderKind::kReply;
    int retry_index = 0;
    std::span<const GuardViolation> violations;
};
struct RenderResult { bool ok = false; std::string text, error; };
class IGuidedTextGenerator {
public:
    virtual ~IGuidedTextGenerator() = default;
    virtual RenderResult Generate(const RenderRequest&) = 0;
};
class TemplateTextGenerator final : public IGuidedTextGenerator {
public:
    explicit TemplateTextGenerator(const AdvisoryConfig& cfg);
    RenderResult Generate(const RenderRequest&) override;
    std::string RenderFallback(const DecisionEvidence&, const SlotMap&) const;
};
```

- [ ] **Step 1: Write the failing tests**

```cpp
TEST_CASE("advisory render: every placeholder resolves from evidence", ...)
// template "{{preamble}}{{#each items}}{{item.rank}} {{item.ticker}} {{item.ter_percent}} {{slot.horizon_months}} {{/each}}{{disclaimer}}"
// -> "1 A1 0,45 60 " + disclaimer, in that order, rank/delimiter exact

TEST_CASE("advisory render: preamble only when the user asked to explain", ...)
// wants_explanation false -> renders ""; true -> domain.explanation_preamble

TEST_CASE("advisory render: objection template uses the configured answer", ...)
// kind kObjection -> render.objection_template with {{objection_answer}}

TEST_CASE("advisory render: unknown placeholder renders empty", ...)
// "{{nope}}" -> "" (a typo cannot inject text; the guard catches the consequence)

TEST_CASE("advisory render: fallback names every top item", ...)
// RenderFallback mentions every top token and the disclaimer
```

Template syntax implemented (pinned): `{{slot.<key>}}`, `{{item.<field>}}` (catalog field; numerics via `FormatMicros(ToMicros(v), decimals, separator)` where decimals come from the declared float's magnitude — fixed rule: floats render with 2 decimals, integers with 0), `{{item.ticker}}`, `{{item.id}}`, `{{item.name}}`, `{{item.rank}}`, `{{#each items}}…{{/each}}`, `{{eligible_count}}`, `{{rejected_count}}`, `{{top_k}}`, `{{disclaimer}}`, `{{preamble}}`, `{{objection_answer}}`, `{{brief}}`. Objection answer text is taken from `config.objection.answer` and itself rendered (one nesting level).

- [ ] **Step 2: RED** — build; missing headers.

- [ ] **Step 3: Implement** the renderer as a single-pass scanner; no regex.

- [ ] **Step 4: GREEN** — build + run.

- [ ] **Step 5: Commit** — `git commit -m "feat: add the generator interface and deterministic template renderer"`.

---

### Task 8: AdvisoryEngine — 4-node orchestration, retry, fallback, objections

**Files:**
- Create: `libs/taskmosaic/include/taskmosaic/advisory/engine.h`
- Create: `libs/taskmosaic/src/engine.cpp`
- Modify: `libs/taskmosaic/CMakeLists.txt`, `tests/test_taskmosaic_guided_advisory_dag.cpp`

**Interfaces:**
- Consumes: everything above.
- Produces:

```cpp
enum class TurnKind { kClarify, kRecommend, kObjection, kError };
struct TraceEvent { std::string node, action, note; std::uint64_t micros = 0; };
struct SessionState { SlotMap slots; bool wants_explanation = false;
                      std::optional<DecisionEvidence> evidence; int turn = 0; };
struct AdvisoryTurn { TurnKind kind = TurnKind::kClarify; std::string reply;
                      std::vector<std::string> missing;
                      std::optional<DecisionEvidence> evidence;
                      GuardVerdict guard; int attempts = 0;
                      std::vector<TraceEvent> trace; std::uint64_t turn_micros = 0; };
class AdvisoryEngine {
public:
    AdvisoryEngine(AdvisoryConfig cfg, Catalog catalog, IGuidedTextGenerator& generator);
    AdvisoryTurn Converse(std::string_view utterance);
    const SessionState& state() const noexcept;
private:
    std::string BuildClarification(const ExtractionResult&) const;
};
```

- [ ] **Step 1: Write the failing tests**

`ScriptedGenerator` helper in the test: holds `std::vector<RenderResult>` and records every `RenderRequest` seen (`retry_index`, `violations.size()`, `kind`).

```cpp
TEST_CASE("advisory engine: two turns fill the slots then recommend", ...)
// turn 1 "на 2 года, неквалифицированный" (tolerance missing) -> kClarify,
//   missing == {"tolerance"}, reply contains the tolerance question, attempts == 0
// turn 2 "просадка до 20 процентов" -> kRecommend, evidence present, guard.ok,
//   reply mentions 3 tokens + disclaimer

TEST_CASE("advisory engine: three turns with a mid-dialogue correction", ...)
// turn 1 clarification; turn 2 "нет, лучше на 7 лет" -> horizon 84, still kClarify;
// turn 3 completes -> kRecommend and the evidence reflects 84

TEST_CASE("advisory engine: clarifier asks at most two questions and explains", ...)
// three required slots missing + "я ничего не понимаю" ->
// two "?" in the reply, reply starts with domain.explanation_preamble,
// trace has a SlotExtractor and a Clarifier event

TEST_CASE("advisory engine: a guard violation triggers a diagnosed retry", ...)
// generator returns a broken reply on attempt 0, clean on attempt 1 ->
// attempts == 2, requests[1].retry_index == 1, requests[1].violations non-empty,
// reply == the clean text, guard.ok

TEST_CASE("advisory engine: exhausted retries fall back to a guarded card", ...)
// generator always returns "A3 — 9,99" -> attempts == 3 (max_retries 2),
// trace contains "used_fallback", guard.ok, reply mentions every top token

TEST_CASE("advisory engine: a broken fallback is an error, never an unguarded answer", ...)
// config fallback_template without {{disclaimer}} -> kError, guard.ok == false,
// reply contains no identifier and no digits

TEST_CASE("advisory engine: objection reuses the same evidence", ...)
// recommend, then "а если рынок упадёт?" -> kObjection,
// DescribeEvidence(before) == DescribeEvidence(after), guard.ok

TEST_CASE("advisory engine: objection before any evidence is grounded, not invented", ...)
// "а если рынок упадёт?" on turn 1 -> kObjection, trace note
// "objection_without_evidence", no evidence in the turn

TEST_CASE("advisory engine: a turn that adds nothing is recorded", ...)
// two identical answers -> second turn trace note "no_slot_progress"

TEST_CASE("advisory engine: timings are measured per node", ...)
// kRecommend turn: evidence.solver_micros > 0, guard.micros recorded,
// turn_micros >= solver_micros, and every trace event carries its own micros
```

- [ ] **Step 2: RED** — build; missing `engine.h`.

- [ ] **Step 3: Implement** the pipeline:

1. `ExtractSlots` (timed) → trace `SlotExtractor`.
2. Objection branch when `extraction.objection` (with or without evidence).
3. Otherwise missing non-empty → `BuildClarification` → trace `Clarifier`.
4. Otherwise `Solve` (timed) → trace `Solver` with `catalog_size`, `eligible`, `rejected` note.
5. Render loop: `attempts ∈ [0, max_retries]`, each attempt calls `Generate`; guard each; on success stop; on exhaustion render `RenderFallback` and guard it; if that fails, `kError`.
6. `turn_micros` from `steady_clock`.

`BuildClarification` (pinned shape): `[preamble + "\n"]` then one line per understood slot `"<label>: <value>"` then `"?"`-terminated questions for the first `clarifier_limit` missing slots, then each asked slot's `help` line prefixed with `"— "`.

- [ ] **Step 4: GREEN** — build + run; all cases pass.

- [ ] **Step 5: Commit** — `git commit -m "feat: orchestrate the four-node advisory DAG with retry and fallback"`.

---

### Task 9: The reference declarative instantiation

**Files:**
- Create: `examples/finmayak_advisor/advisory_dag.json`
- Create: `examples/finmayak_advisor/funds_catalog.json`
- Create: `examples/finmayak_advisor/README.md`
- Modify: `tests/test_taskmosaic_guided_advisory_dag.cpp`

**Catalogue (15 items, illustrative values; internal consistency is asserted):**

| id | ticker | asset_class | ter % | min_horizon | max_dd % | liquidity | qual |
|---|---|---|---|---|---|---|---|
| mm-01 | MMF | money_market | 0.25 | 0 | 0.5 | daily | no |
| mm-02 | MMF2 | money_market | 0.40 | 0 | 0.8 | daily | no |
| ofz-s-01 | OZS | ofz_short | 0.60 | 6 | 4.0 | daily | no |
| ofz-s-02 | OZS2 | ofz_short | 0.75 | 9 | 4.5 | weekly | no |
| ofz-l-01 | OZL | ofz_long | 0.70 | 36 | 15.0 | daily | no |
| ofz-l-02 | OZL2 | ofz_long | 0.85 | 60 | 18.0 | weekly | no |
| corp-01 | CB1 | corporate | 0.90 | 12 | 7.0 | weekly | no |
| corp-02 | CB2 | corporate | 1.10 | 24 | 9.0 | monthly | no |
| eq-01 | EQB | equity_broad | 1.20 | 60 | 40.0 | daily | no |
| eq-02 | EQB2 | equity_broad | 1.60 | 84 | 45.0 | daily | **yes** |
| eq-03 | EQB3 | equity_broad | 1.05 | 48 | 35.0 | weekly | no |
| gold-01 | GLD | gold | 1.00 | 36 | 28.0 | daily | no |
| gold-02 | GLD2 | gold | 1.40 | 24 | 30.0 | weekly | no |
| mix-01 | MIX | mixed | 1.30 | 24 | 18.0 | weekly | no |
| mix-02 | MIX2 | mixed | 1.50 | 36 | 22.0 | monthly | no |

Every item also carries `name`, `uk_name`, `pros[2..3]`, `cons[1..2]`.

Config: `schema_version 1`; `domain.id "finmayak_advisor"`; slots `qualification` (enum `qualified|unqualified`, required, required-flag phrases both spellings), `horizon_months` (integer 1..600, required, year/month regexes + phrases `"полгода"->6`, `"два года"->24`), `drawdown_tolerance_percent` (float 0..100, required, `%`/`процент` regex), `asset_preference` (optional enum over the six asset classes); `intents.explain_from_scratch.phrases` incl. `"ничего не понимаю"`, `"объясни с нуля"`, `"с чего начать"`; `intents.objection.phrases` incl. `"а если рынок упадёт"`, `"а если будет падение"`, `"что если просадка"`, and an `answer` that cites `{{slot.drawdown_tolerance_percent}}` and names the worst drawdown of the top item; three hard constraints (`availability`, `horizon_fit`, `drawdown_fit`); five criteria (`cost 30`, `risk 25` on `max_drawdown_percent [0,60] lower_better, `liquidity 15` enum_rank over `["daily","weekly","monthly","quarterly"]`, `horizon 20` client_cap `cap_range 24`, `pref 10` optional match); `top_k 3`; diversification `{asset_class, max_per_group 1}`; guard with the identifier/number patterns from the spec, `extra_identifiers ["TER","ОФЗ"]`, `banned_phrases ["гарантированн","покупайте только","без риска","только этот"]`, `required_disclaimer "Это не индивидуальная инвестиционная рекомендация."`, `must_mention_all_evidence true`; render `max_retries 2`, `decimal_separator ","`.

`README.md`: what the instantiation is, that values are illustrative and not market data, and the exact demo command.

- [ ] **Step 1: Write the failing tests**

```cpp
TEST_CASE("advisory example: the shipped catalogue and config validate", ...)
// load from LSX_SOURCE_DIR/examples/finmayak_advisor/
// REQUIRE items.size() >= 12; unique id and ticker;
// every item has all 11 documented fields; asset_class coverage: all six classes present
// exactly one is_qual_only == true; money-market items have the two smallest drawdowns;
// CHECK(ParseAdvisoryConfig errors empty)

TEST_CASE("advisory example: the scripted three-turn scenario is grounded", ...)
// turn 1 "я ничего не понимаю в фондах" -> kClarify, reply starts with the preamble,
//   reply has <= 2 '?' and names what is still missing
// turn 2 "на 5 лет, просадка до 20 процентов, я неквалифицированный" -> kRecommend,
//   guard.ok, evidence.top.size() == 3, every top token appears in the reply,
//   disclaimer present, no top item is_qual_only, all top min_horizon <= 60,
//   all top max_drawdown <= 20
// turn 3 "а если рынок упадёт?" -> kObjection, DescribeEvidence equals turn 2's

TEST_CASE("advisory example: scoring is bit-exact across runs", ...)
// solve the same slots three times -> DescribeEvidence identical
```

- [ ] **Step 2: RED** — build; test fails on missing files.

- [ ] **Step 3: Write both JSON files and the README.**

- [ ] **Step 4: GREEN** — build + run; all cases pass. If a top item violates an assertion, fix the *config/catalogue*, never the assertion.

- [ ] **Step 5: Commit** — `git commit -m "feat: ship the reference advisory instantiation and its catalogue"`.

---

### Task 10: Demo runner

**Files:**
- Create: `apps/taskmosaic/src/advisory_demo_cli.h`
- Create: `apps/taskmosaic/src/advisory_demo_cli.cpp`
- Create: `apps/taskmosaic/src/advisory_demo_main.cpp`
- Modify: `apps/taskmosaic/CMakeLists.txt` (second executable + install)
- Modify: `apps/taskmosaic/tests/CMakeLists.txt` (a `--check` ctest)

**Interfaces:**
- Consumes: `advisory/*` from Task 1–9.
- Produces: `struct DemoCliArgs { std::string config, catalog, script, inject_violation; bool check = false; bool dump_evidence = false; }; DemoCliArgs ParseDemoCliArgs(int, char**);` and a `SabotageGenerator` wrapper (demo TU only) that appends one defect to the first attempt.

- [ ] **Step 1: Write the failing test**

In `apps/taskmosaic/tests/test_taskmosaic_advisory_demo_cli.cpp` (new, plus its `lsx_add_test` with `LINK` on the demo CLI TU — follow `test_taskmosaic_cli`'s pattern of compiling `../src/<x>.cpp`): parse `--config a --catalog b --check`, assert fields; assert `--help`-less argv yields empty config; assert every flag rejects a missing value (no `--config --check`).

- [ ] **Step 2: RED** — build; missing sources.

- [ ] **Step 3: Implement the demo**

`apps/taskmosaic/CMakeLists.txt`:

```cmake
add_executable(taskmosaic_advisory_demo
    src/advisory_demo_main.cpp src/advisory_demo_cli.cpp)
target_link_libraries(taskmosaic_advisory_demo PRIVATE lsxtaskmosaic lsxcommon)
lsx_copy_third_party_notices(taskmosaic_advisory_demo)
lsx_copy_arrow_dlls(taskmosaic_advisory_demo)
install(TARGETS taskmosaic_advisory_demo RUNTIME DESTINATION bin)
```

Behaviour: parse args → load config + catalogue → on `--check` validate and exit 0/2 → build `TemplateTextGenerator` (or `SabotageGenerator` when `--inject-violation` is given) → `Core::Initialize("taskmosaic_advisory_demo_runtime.log")` → run the built-in script (or `--script` file, one utterance per line) → after each turn print via `log::info(absl::StrFormat(...))`:

```
[turn 2] user: <utterance>
[turn 2] SlotExtractor: matched horizon_months=60 drawdown=20 qualification=unqualified missing=0 (14 us)
[turn 2] Solver: catalog=15 eligible=9 rejected[availability=1, horizon_fit=2, drawdown_fit=3] top=3 (31 us)
[turn 2] Guard: ok attempts=1 (7 us)
[turn 2] reply: <text>
[turn 2] turn total: 58 us
```

`--dump-evidence` prints `DescribeEvidence` line by line. `--inject-violation fake_ticker|distorted_number|directive_phrase|no_disclaimer` appends the defect to attempt 0 only, so the retry is visible in the trace.

Also register in `apps/taskmosaic/tests/CMakeLists.txt`:

```cmake
add_test(NAME taskmosaic_advisory_demo_check COMMAND taskmosaic_advisory_demo
    --config "${CMAKE_SOURCE_DIR}/examples/finmayak_advisor/advisory_dag.json"
    --catalog "${CMAKE_SOURCE_DIR}/examples/finmayak_advisor/funds_catalog.json"
    --check)
set_tests_properties(taskmosaic_advisory_demo_check PROPERTIES LABELS fast TIMEOUT 60)
```

- [ ] **Step 4: GREEN** — build; run `taskmosaic_advisory_demo_check` and the CLI test.

- [ ] **Step 5: Run the demo by hand and read the trace**

```bash
build/linux-debug/apps/taskmosaic/taskmosaic_advisory_demo \
  --config examples/finmayak_advisor/advisory_dag.json \
  --catalog examples/finmayak_advisor/funds_catalog.json
build/linux-debug/apps/taskmosaic/taskmosaic_advisory_demo ... --inject-violation distorted_number
```

Expected: three turns, a clarify with the explanation preamble, a Top-3 with per-node microsecond timings, an objection answered from the same evidence; the injected run shows a guard violation, a retry and a clean final answer.

- [ ] **Step 6: Commit** — `git commit -m "feat: add the advisory DAG demo runner with per-node trace"`.

---

### Task 11: Verification sweep and report

**Files:**
- Modify: `docs/OPEN_TASKS.md` only if a real pre-existing red is found (record it, do not fix silently).

- [ ] **Step 1: Full fast suite**

```bash
ctest --preset linux-debug -j 8
```

Expected: green. A red in an unrelated target is checked against
`docs/OPEN_TASKS.md` before being blamed on this change.

- [ ] **Step 2: Targeted re-run, verbose**

```bash
ctest --test-dir build/linux-debug -R 'taskmosaic' -V
```

Expected: `test_taskmosaic_cli`, `test_taskmosaic_config`, `test_taskmosaic_backend`, `test_taskmosaic_bridge`, `test_lsx_framer`, `test_taskmosaic_advisory_demo_cli`, `test_taskmosaic_guided_advisory_dag`, `taskmosaic_advisory_demo_check` all pass.

- [ ] **Step 3: Guard-specific re-run**

```bash
ctest --test-dir build/linux-debug -R 'test_manifest_sync|test_ctest_labels_guard|test_logging_guard|test_absl_format_guard|test_absl_container_guard|test_infrastructure_guard' -V
```

- [ ] **Step 4: Record what was not run** in the final message: `inference`, `perf`, `convert` sweeps (no model/kernel/converter in the diff) and the Windows presets.

- [ ] **Step 5: Commit** — only if Step 1–3 forced a fix; otherwise the branch is complete and waits for the operator's merge instruction (`AGENTS.md`: commit/merge only on explicit request).

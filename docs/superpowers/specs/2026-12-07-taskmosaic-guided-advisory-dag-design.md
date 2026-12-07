# GuidedAdvisoryDag — a domain-neutral, in-process advisory pipeline (design)

Date: 2026-12-07. Status: awaiting operator approval.
Branch: `feat/taskmosaic-guided-advisory-dag`.
Approach chosen by the operator: **A — deterministic schema-driven extraction**
(the alternatives are recorded in §4 so the choice is auditable).

## 1. What this is and why

TaskMosaic today is an HTTP bridge: it takes OpenAI-shaped requests, frames them
and proxies them to a running `lsxfabric` backend (`apps/taskmosaic/`, 6 TUs).
Everything a *multi-turn, evidence-grounded* conversation needs — remembering
what the user said, asking the one question that is still open, filtering a
catalogue deterministically, proving that the answer is not invented — is
either re-derived from scratch each turn or pushed onto the model, which is
exactly where invented tickers and invented fees come from.

GuidedAdvisoryDag adds the missing layer as a **library**, not a service:

* `libs/taskmosaic/` (new, `lsxtaskmosaic` STATIC) owns the 4-node pipeline. All
  state moves between nodes as C++20 values in the same process: `std::span`,
  `std::string_view`, typed structs. No JSON-RPC, no MCP, no HTTP, no ZMQ, no
  worker pool, no serialization at a node boundary.
* The only external dependency of the pipeline is a narrow
  `IGuidedTextGenerator` interface. Production binds it to lsxfabric; tests and
  the demo bind it to an in-process template generator and answer in
  microseconds.
* `examples/finmayak_advisor/` is a **declarative** instantiation: a fund
  catalogue and a DAG config. The library must stay domain-blind, so the demo is
  the only place where the words "fund", "ПИФ" or a ticker exist.

The point of the split is the machine-checked consequence: a second domain is a
new `examples/*.json`, never a new `.cpp`.

## 2. Goals, non-goals, anti-goals

**Goals**

1. Four nodes, in this order, every turn: extract slots → (clarify | solve →
   explain+guard). Node 3 never calls the LLM. Node 4 always guards.
2. Bit-exact, auditable scoring: integer fixed-point arithmetic, a total order
   with an explicit tie-break, and a contribution breakdown whose parts sum to
   the whole without rounding drift.
3. A post-render guard that mechanically rejects invented identifiers, invented
   or misattributed numbers, directive phrasing, and a missing disclaimer — then
   retries with the diagnostic, then falls back to a deterministic card.
4. A demo runnable with zero model weights: scripted multi-turn dialogue, a
   per-node trace, and microsecond timings for the solver and the guard.
5. The domain-neutrality of `libs/taskmosaic/` is enforced by a test, not by a
   promise.

**Non-goals**

* No HTTP/MCP surface in this change. The existing bridge is untouched.
* No llm-driven slot extraction (that is approach C, rejected in §4).
* No learned ranker, no embeddings, no vector catalogue search.
* No persistence: a session is an in-memory object owned by the caller.
* No CUDA, no GPU work, no `RESOURCE_LOCK`.

**Anti-goals** (success would be a failure)

* A second domain requiring a C++ change.
* A score that cannot be reproduced bit-for-bit on a second run.
* A guard that can be satisfied by an invented ticker or a plausible-looking
  fee, or one that passes a reply missing the disclaimer.
* A "fallback" that is a hardcoded English apology instead of an honest
  evidence-derived card.

## 3. Constraints that come from this repository

| rule | source | consequence here |
|---|---|---|
| logging only through `lsxcommon::log` (spdlog) | `AGENTS.md`, `test_logging_guard` (two-way allowlist) | the **library never logs**; it returns `TraceEvent` records and the demo prints them with `log::info` |
| `absl::StrFormat` is printf-style | `test_absl_format_guard` | `%s/%d/%.2f` only, in lib and app |
| host C++ prefers `absl::` containers; no `<absl/container/*>` where NVCC can reach | `test_absl_container_guard` | library is host-only, `absl::flat_hash_map` is allowed and used |
| every new test carries one label; `fast` is host-only and must not hold the GPU lock | `test_ctest_labels_guard` | label `fast`, no `RESOURCE_LOCK` |
| a new `tests/test_*.cpp` must be claimed | `gen_model_manifest.py --strict` ⇒ `_NON_MODEL_TESTS` | add `test_taskmosaic_guided_advisory_dag` there |
| fixtures are absolute, never relative to the cwd | `test_infrastructure_guard` | `LSX_SOURCE_DIR` compile define + `${CMAKE_SOURCE_DIR}/examples/...` |
| no `std::cout`/`printf` outside the declared allowlist | `test_logging_guard` | demo prints the trace via `log::info`; the console sink already writes to stdout (`Core::Initialize`) |
| one GPU workload at a time | `AGENTS.md` | nothing here touches the device |

## 4. Approaches considered

**A. Deterministic schema-driven extraction (chosen).** `SlotSchema` is JSON:
typed slots, phrase tables, regex rules with multipliers. The extractor walks the
utterance once; longest declared phrase wins; regexes fill numeric slots with
`multiplier`/`offset`. The LLM is only ever asked for *wording*.
*Cost*: extraction covers exactly the phrasings the config declares.
*Benefit*: every turn is µs, tests have no mock-as-oracle, and the same code
serves any domain because the phrases are data.

**B. Hard-typed catalogue item** (`struct CatalogItem {ticker, ter_percent, …}`).
Cheapest to write, but the second domain becomes a C++ patch, which defeats the
stated goal. Rejected. (The *declared field types* of B survive inside A: fields
are declared once in the config, not in a struct.)

**C. LLM slot extraction (JSON-mode) + validator.** Handles free text, but puts
latency on every turn, makes the mock the oracle of the test, and needs a second
guard on the extracted slots. Rejected. It can be added later *behind* A: the
generator interface already carries the turn, and extraction is a pure function
that a future node could delegate.

## 5. The library

### 5.1 Layout

```
libs/taskmosaic/CMakeLists.txt                       # lsxtaskmosaic STATIC
libs/taskmosaic/include/taskmosaic/advisory/value.h   # AdvisoryValue, SlotType
libs/taskmosaic/include/taskmosaic/advisory/text.h    # UTF-8 normalize/lower/split
libs/taskmosaic/include/taskmosaic/advisory/config.h  # declarative model + parser
libs/taskmosaic/include/taskmosaic/advisory/catalog.h # CatalogItem/Catalog + parser
libs/taskmosaic/include/taskmosaic/advisory/extract.h # SlotExtractorNode
libs/taskmosaic/include/taskmosaic/advisory/solver.h  # hard constraints + scoring
libs/taskmosaic/include/taskmosaic/advisory/guard.h   # PostRenderGuard
libs/taskmosaic/include/taskmosaic/advisory/generator.h   # IGuidedTextGenerator
libs/taskmosaic/include/taskmosaic/advisory/template_renderer.h # deterministic generator
libs/taskmosaic/include/taskmosaic/advisory/engine.h  # SessionState + AdvisoryEngine
libs/taskmosaic/src/{value,text,config,catalog,extract,solver,guard,template_renderer,engine}.cpp
```

Namespace `taskmosaic::advisory`. Links `simdjson::simdjson` + `absl::strings` +
`absl::flat_hash_map` (from `lsx_dep_includes`); **not** `lsxcommon`, so the
library and its tests pull no Arrow/CUDA runtime.

### 5.2 Values

```cpp
enum class SlotType { kInteger, kFloat, kEnum, kBoolean, kString };
using AdvisoryValue = std::variant<int64_t, double, bool, std::string>;
```

`ToString(AdvisoryValue)` is the single canonical textual form (used by the
trace, the guard's number set and the template renderer). Numeric evidence never
travels as text — it travels as `int64_t` micro-units; text is produced only at
the edge.

### 5.3 Text normalisation (`text.h`)

`NormalizeUtf8(std::string_view)`: ASCII lowercase, Cyrillic `А–Я → а–я` and
`Ё/ё → ё`, `ё` kept distinct, whitespace runs collapsed to one space, leading /
trailing space trimmed, `ё`→`е` folding is **offered** as a flag (`fold_yo`) and
off by default. Punctuation is preserved so word-boundary matching stays honest.
Word boundary = "not a letter and not a digit", UTF-8 aware by continuation-byte
test. This is what makes the Russian demo config work without ICU.

### 5.4 Declarative config (`advisory_dag.json`)

```jsonc
{
  "schema_version": 1,
  "domain": { "id": "...", "title": "...", "persona": "...",
              "explanation_preamble": "...", "tone": "..." },
  "slots": [{
    "key": "horizon_months", "type": "integer", "required": true,
    "label": "срок", "min": 1, "max": 600,
    "question": "На какой срок вы готовы вложить деньги?",
    "help": "Срок — это когда деньги понадобятся обратно.",
    "phrases": [ {"phrase": "полгода", "value": 6},
                 {"phrase": "два года", "value": 24} ],
    "regex":   [ {"pattern": "(\\d+)\\s*(?:год|года|лет)", "multiplier": 12},
                 {"pattern": "(\\d+)\\s*(?:мес|месяц|месяцев|месяца)", "multiplier": 1} ]
  }],
  "intents": {
    "explain_from_scratch": { "phrases": ["ничего не понимаю", "..."] },
    "objection": { "phrases": ["а если рынок упадёт", "..."],
                   "answer": "..." }
  },
  "catalog": {
    "id_field": "id", "label_field": "name", "token_field": "ticker",
    "pros_field": "pros", "cons_field": "cons",
    "fields": [ {"key": "ter_percent", "type": "float", "required": true}, ... ]
  },
  "hard_constraints": [{
    "id": "availability", "reason": "...",
    "when":  {"slot": "qualification", "op": "eq", "value": "unqualified"},
    "check": {"field": "is_qual_only", "op": "eq", "value": false}
  }, {
    "id": "horizon_fit", "reason": "...",
    "check": {"field": "min_horizon_months", "op": "le", "slot": "horizon_months"}
  }],
  "scoring": {
    "criteria": [
      {"id": "cost", "label": "...", "weight": 30, "kind": "numeric_range",
       "field": "ter_percent", "direction": "lower_better", "range": [0.0, 3.0]},
      {"id": "risk", "label": "...", "weight": 25, "kind": "numeric_range",
       "field": "max_drawdown_percent", "direction": "lower_better", "range": [0.0, 60.0]},
      {"id": "liquidity", "label": "...", "weight": 15, "kind": "enum_rank",
       "field": "liquidity", "ranks": ["...", "..."], "direction": "lower_index_better"},
      {"id": "horizon", "label": "...", "weight": 20, "kind": "client_cap",
       "field": "min_horizon_months", "slot": "horizon_months"},
      {"id": "pref", "label": "...", "weight": 10, "kind": "match",
       "field": "asset_class", "slot": "asset_preference", "optional": true}
    ],
    "top_k": 3,
    "diversification": {"field": "asset_class", "max_per_group": 2}
  },
  "guard": {
    "identifier_pattern": "[A-Z][A-Z0-9]{2,6}",
    "extra_identifiers": ["TER"],
    "number_pattern": "\\d+(?:[.,]\\d+)?",
    "number_tolerance_micros": 0,
    "numbers_from_slots": true, "numbers_from_top_k": true,
    "extra_numbers": [],
    "banned_phrases": ["гарантированн", "покупайте только", "без риска"],
    "required_disclaimer": "Это не индивидуальная инвестиционная рекомендация.",
    "must_mention_all_evidence": true
  },
  "render": {
    "max_retries": 2,
    "clarifier_limit": 2,
    "brief": "Сравни варианты по издержкам, риску и сроку...",
    "reply_template": "{{preamble}}{{#each items}}{{item.ticker}} — ...\n{{/each}}{{disclaimer}}",
    "objection_template": "{{preamble}}{{objection_answer}}{{disclaimer}}",
    "fallback_template": "{{#each items}}{{item.ticker}} — ...\n{{/each}}{{disclaimer}}"
  }
}
```

Validation is a **separate, exhaustive step** (`ParseAdvisoryConfig`) returning
`ConfigError {path, message}` with a JSON-ish path (`scoring.criteria[2].weight`).
It rejects: unknown slot type, duplicate slot key, `required` slot without
`question`, enum slot without `values`, enum phrase value outside `values`,
weights not summing to 100, `top_k < 1`, `top_k > catalogue size` is **allowed**
(catalog is not known to the config), criterion referring to an undeclared
catalog field, criterion of the wrong type for its kind (`numeric_range` on a
string field), `max_per_group < 1`, empty `banned_phrases` (a guard with no
banned list is a guard that cannot fire), missing `required_disclaimer`,
`max_retries < 0`.

### 5.5 Node 1 — `SlotExtractorNode`

Pure function over `(utterance, SessionState, AdvisoryConfig)`:

1. `NormalizeUtf8` the utterance plus one trailing and one leading space, so
   boundary checks need no special cases.
2. Collect phrase matches for every slot: for each declared phrase, every
   occurrence at a word boundary. Sort by (phrase length desc, slot declaration
   index asc, position asc). Assign **the first match per slot**, so
   "квалифицированный" cannot be re-read as "неквалифицированный" and
   "два года" beats a bare "год".
3. Collect regex matches for every slot in declaration order; the first match per
   slot wins. **A regex assignment overrides a phrase assignment for numeric
   slots only**, because "5 лет" is more precise than a phrase would be.
4. Convert per slot type: integer (`llround` of the captured number ×
   `multiplier` + `offset`), float (same, micros-rounded on compare), enum
   (must be one of `values`), boolean (`true/false` phrases), string (verbatim
   capture, trimmed).
5. Clamp numerics to `[min, max]` when declared; a value outside is **clamped,
   not dropped**, and the trace records `clamped_from`.
6. Detect intents: `wants_explanation` (sticky, once set it stays set for the
   session) and `objection` (per-turn).
7. Merge into `SlotMap` (`absl::flat_hash_map<std::string, AdvisoryValue>`) —
   last write wins, so a correction ("нет, лучше на 7 лет") replaces 60 with 84.
8. Compute `missing_required_slots` in declaration order (not hash order — the
   clarifier's question order must be reproducible).

Trace: one event with `matched` (slot ← phrase/regex, raw text), `clamped`,
`intent`, `missing` count.

### 5.6 Node 2 — `ClarifierNode`

Deterministic, template-driven, **no LLM and therefore no guard**:

* fires only when `missing` is non-empty;
* asks at most `render.clarifier_limit` (default 2) questions, in declaration
  order, using each slot's `label` + `question`;
* when `wants_explanation` is set, prefixes `domain.explanation_preamble` and
  appends the `help` text of every asked slot;
* echoes what it did understand (`slot.label = value`) so the user can correct a
  mis-parse — the correction path is a first-class case, not an accident;
* when `missing` is empty the node is a no-op and the engine goes to node 3.

### 5.7 Node 3 — `DeterministicConstraintSolverNode` (no LLM, no allocation in the hot loop except the result)

**Hard constraints.** For each catalogue item and each constraint:
`when` (if present) must hold on the client slots, else the constraint does not
apply; `check` compares an item field to a literal or to a client slot. Ops:
`eq, ne, lt, le, gt, ge, in`. Comparisons on numbers are done in **micros**, on
strings byte-wise, on bools by value. A rejected item keeps `{id, constraint_id,
reason}` in `DecisionEvidence::rejected`, which is what the guard needs to prove
it did not silently drop a candidate.

**Scoring.** Every criterion normalises to `norm ∈ [0, 1_000_000]` as an integer:

| kind | normalisation |
|---|---|
| `numeric_range` | `clamp(v, lo, hi)` → `(v - lo) * 1e6 / (hi - lo)`, floor division; `higher_better` keeps it, `lower_better` uses `1e6 - x` |
| `enum_rank` | `1e6 * (n - 1 - i) / (n - 1)` for `lower_index_better` (unknown value ⇒ `0`), the mirror for `higher_index_better` |
| `client_cap` | `item ≤ client ⇒ 1e6`; else `max(0, 1e6 - (item - client) * 1e6 / range)` when `range` is declared, and `0` when it is not |
| `match` | `1e6` when `item == slot value`, else `0` |

Weights are integer points that must sum to 100 ⇒ `weight_micros = weight *
10_000`. Contribution is computed **once** and stored:

```
contribution_micros = (weight_micros * norm_micros + 500_000) / 1_000_000   // round half up
total_micros        = round(Σ contribution_micros * 1_000_000 / active_weight_micros)
```

`active_weight_micros` excludes `optional` criteria whose slot is unset (their
weight is redistributed by the normalisation above, never silently dropped).
Rounding is integer-only, so the same inputs give the same micros on every
compiler, and `Σ contribution` equals the un-normalised total exactly — the
breakdown is auditable, not decorative.

Order: `(total_micros desc, id asc)`. That total order is the reproducibility
contract. Diversification then walks the sorted list greedily and caps
`max_per_group` items per `diversification.field` value; if the cap leaves fewer
than `top_k`, a second pass adds the remaining items in sorted order and records
`notes: ["diversification relaxed"]`. Never non-deterministic, never silent.

No eligible item ⇒ `top` is empty and `notes` gets `no_eligible_candidates`;
node 4 then renders the honest "nothing fits your constraints, here is which
constraint removed the most candidates" card instead of inventing a fund.

Trace: `catalog_size`, `eligible`, `rejected_by_constraint[*]`, `order`,
solver micros.

`DescribeEvidence(const DecisionEvidence&) -> std::string` is the reproducibility
oracle: every norm, weight, contribution, total, rank, group and note as integers,
one per line, in a fixed order. Tests compare it byte-for-byte across runs; the
demo prints it under `--dump-evidence`.

### 5.8 Node 4 — `GroundedExplainerAndGuardNode`

**Explanation.** `IGuidedTextGenerator`:

```cpp
struct RenderRequest {
  const DecisionEvidence* evidence;
  const SlotMap* slots;
  const AdvisoryConfig* config;
  std::string_view utterance;
  int retry_index;                              // 0 on the first attempt
  std::span<const GuardViolation> violations;   // diagnostics of the last attempt
};
struct RenderResult { bool ok; std::string text; std::string error; };
class IGuidedTextGenerator {
public:
  virtual ~IGuidedTextGenerator() = default;
  virtual RenderResult Generate(const RenderRequest&) = 0;
};
```

Production binds this to lsxfabric (a later change: the adapter walks the same
`DecisionEvidence` it would otherwise serialize). Tests and the demo use
`TemplateTextGenerator`, which renders `render.item_line` / `fallback_template`
from evidence through a small renderer — deterministic, provably guard-clean,
and reusable as the production fallback. Template syntax is fixed and tiny:

| placeholder | meaning |
|---|---|
| `{{item.<field>}}`, `{{item.id}}`, `{{item.<token>}}`, `{{item.label}}` | inside `{{#each items}}` |
| `{{item.rank}}`, `{{item.score_percent}}` | position and score, inside the loop |
| `{{#each items}} … {{/each}}` | over the top-k (`items`) or the rejected list |
| `{{eligible_count}}`, `{{rejected_count}}`, `{{top_k}}` | evidence counters |
| `{{slot.<key>}}` | a collected slot value |
| `{{objection_answer}}` | `intents.objection.answer`, only in `objection_template` |
| `{{disclaimer}}` | `guard.required_disclaimer` |
| `{{preamble}}` | `domain.explanation_preamble`, empty unless `wants_explanation` |

Numbers are formatted from micro-units by the renderer itself, so a template
cannot emit a value that is absent from evidence. `TemplateTextGenerator` is
also what renders the objection answer (§ below) and the fallback card.

When `wants_explanation` is set and the turn is a recommendation, the generator
prefixes `{{preamble}}`; the clarifier does the same itself (it is not generated).

**Guard** (`CheckRenderedReply(text, evidence, config)`), all checks
deterministic, in this order, collecting *all* violations rather than the first:

| code | rule |
|---|---|
| `empty_reply` | trimmed text is empty |
| `unknown_identifier` | every token matching `guard.identifier_pattern` must be an evidence token (`catalog.token_field` of a top-3 item), an evidence item id, or in `extra_identifiers` |
| `unknown_number` | every token matching `guard.number_pattern` must equal one evidence number within `number_tolerance_micros` (catalogue numerics of the top-3, client slot numerics when `numbers_from_slots`, `top_k` when `numbers_from_top_k`, plus `extra_numbers`). Identifier matches are masked out **before** number extraction, so a ticker like `SU26207` is not read as the number 26207 |
| `misattributed_number` | with `must_mention_all_evidence`, for each mentioned token the text window from that mention to the next evidence mention may contain only the numbers allowed for *that* item (its numeric catalogue fields) plus the global slot/counter numbers |
| `banned_phrase` | no `guard.banned_phrases` entry (already normalised) occurs in the normalised text |
| `missing_disclaimer` | `guard.required_disclaimer` must occur verbatim after whitespace normalisation |
| `missing_evidence_item` | with `must_mention_all_evidence`, every top-3 token must appear |

Numbers are compared by parsing the token to micros (`0,45` ≡ `0.45`, trailing
`%` ignored), never by string equality, so the guard cannot be beaten by a
formatting change and cannot fire on one either.

**Retry / fallback.** Attempt 0 → if violated and `max_retries > 0`, re-call
`Generate` with `retry_index = 1` and the violations attached as diagnostics;
repeat until attempts are exhausted. Exhausted ⇒ render the deterministic card
from `render.fallback_template` (evidence-derived: one line per top-3 item,
rejected-count note, disclaimer) and guard *that* — a fallback that fails the
guard is a hard `engine_error`, not a silently shipped answer, because we never
emit unguarded text.

Trace: attempts, violation codes per attempt, `used_fallback`, guard micros, and
the total turn micros.

### 5.9 Engine

```cpp
class AdvisoryEngine {
public:
  AdvisoryEngine(AdvisoryConfig cfg, Catalog cat, IGuidedTextGenerator& gen);
  AdvisoryTurn Converse(std::string_view utterance);   // one turn, mutable session
  const SessionState& state() const noexcept;
};

struct AdvisoryTurn {
  TurnKind kind;                       // kClarify | kRecommend | kObjection | kError
  std::string reply;                   // guard-clean, or the fallback card
  std::vector<std::string> missing;     // declaration order
  std::optional<DecisionEvidence> evidence;
  GuardVerdict guard;
  std::vector<TraceEvent> trace;
  std::uint64_t turn_micros;
};
```

Objection turns reuse the last `DecisionEvidence` of the session (so "а если
рынок упадёт?" is answered from the same numbers the comparison showed) and run
the same guard; the answer body is `intents.objection.answer`, itself a
`TemplateTextGenerator` template, so it can cite the worst drawdown and the
disclaimer without hardcoding either. If no evidence exists yet the objection is
answered by a clarifier-style grounded line and the trace says
`objection_without_evidence`.

`kError` is the one non-conversational outcome: it is produced when even the
fallback card fails the guard. Its reply is by construction guard-clean (the
disclaimer plus a short "cannot compose a comparison" sentence, no numbers, no
identifiers) and the trace carries the violation codes — an unguarded answer is
never emitted.

Two turns in a row that extract no new slot are allowed; the clarifier repeats
its questions (that is the honest behaviour) and the trace records
`no_slot_progress` so the demo shows it.

Every node records `TraceEvent {node, action, micros, note}`, timings from
`std::chrono::steady_clock`.

## 6. The demo (`examples/finmayak_advisor/`, app `taskmosaic_advisory_demo`)

`funds_catalog.json` — 15 funds, `schema_version`, `items[]`, each with `id`,
`ticker`, `name`, `uk_name`, `asset_class`, `ter_percent`,
`min_horizon_months`, `max_drawdown_percent`, `liquidity`, `is_qual_only`,
`pros[]`, `cons[]`. Coverage: money market ×2, short OFZ ×2, long OFZ ×2,
corporate bonds ×2, broad equity ×3, gold ×2, mixed ×2. Values are illustrative
and internally consistent (a money-market fund must have the highest
`liquidity` rank and the smallest drawdown; a long-OFZ fund must not carry a
6-month `min_horizon_months`). One fund is `is_qual_only: true`, so the
`availability` constraint has something to reject.

`advisory_dag.json` — the DAG of §5.4. Slots: `qualification` (required enum),
`horizon_months` (required integer, year/month regexes), `drawdown_tolerance_percent`
(required float, `%` regex), `asset_preference` (optional enum → optional
criterion, which exercises the active-weight normalisation).

`taskmosaic_advisory_demo` (new executable in `apps/taskmosaic/`):

```
--config <advisory_dag.json> [--catalog <funds_catalog.json>]
[--script <file|builtin>] [--inject-violation <code>] [--check]
```

* default script walks the required scenario: "я ничего не понимаю в фондах"
  (clarifier + explanation), "на 5 лет, просадка до 20% не пугает, я
  неквалифицированный" (solver + Top-3 + disclaimer), "а если рынок упадёт?"
  (objection from the same evidence);
* after every turn it prints the trace (`log::info`): node, action, matched
  slots, filtered/rejected counts, ordering, guard verdict, and
  `solver_us` / `guard_us` / `turn_us` in microseconds;
* `--inject-violation` makes the demo generator append a chosen defect
  (`fake_ticker`, `distorted_number`, `directive_phrase`, `no_disclaimer`) so the
  retry and the fallback are *observable*, not just tested;
* `--check` validates both files and exits 0/2 without running a turn.

## 7. TDD plan (RED before GREEN, in this order)

`tests/test_taskmosaic_guided_advisory_dag.cpp`, label `fast`, one test file, one
target (the file also carries the neutrality scan, see below):

1. **Values / text**: normalisation of Cyrillic, word boundaries, `ToString`.
2. **Config parsing** (synthetic minimal JSON in the test): every documented
   validation error fires with the right path; the minimal valid config parses.
3. **Extraction**: integer with `multiplier`, float with `,` decimal, enum, bool,
   longest-phrase precedence (`неквалифицированный` ≠ `квалифицированный`,
   `два года` beats `год`), correction across turns, clamp + trace.
4. **Two-turn and three-turn dialogue**: turn 1 asks ≤2 questions and lists the
   missing slots in declaration order; turn 2 with one more slot still asks;
   turn 3 completes → `kRecommend`, evidence present, guard ok.
5. **Hard filtering**: a `is_qual_only` item disappears for `unqualified` and
   stays for `qualified`; a long-horizon item disappears at 12 months and
   appears at 120; `rejected[]` carries the constraint id and reason.
6. **Bit-exact scoring**: `DescribeEvidence()` (a debug dumper: every norm,
   weight, contribution and total as integers) is byte-identical across three
   runs; the expected order is asserted explicitly; contributions sum to the
   un-normalised total; `max_per_group` is respected and the relaxation note
   appears only when it must.
7. **Guard, one case per code**: invented ticker; TER swapped between two top-3
   items (`misattributed_number`); a number that appears nowhere; a directive
   phrase; a reply without the disclaimer; a reply dropping one of the top-3.
   Each asserts the exact violation code and that the offending text is quoted.
8. **Retry then success**: a scripted generator returns the broken text once and
   clean text on retry; asserts `retry_index == 1` was observed, violations were
   passed to the generator, and the final reply is the clean one.
9. **Retry exhaustion → fallback**: generator always broken, `max_retries = 2`
   ⇒ 3 attempts, `used_fallback`, fallback passes the guard, and the fallback
   names all three top-3 tokens.
10. **Objection turn**: "а если рынок упадёт?" after a recommendation reuses the
    same evidence (identical `DescribeEvidence`) and the reply is guard-clean.
11. **Real demo files**: load `examples/finmayak_advisor/advisory_dag.json` +
    `funds_catalog.json` from `LSX_SOURCE_DIR`; assert ≥12 items, the required
    field set, uniqueness of `id`/`ticker`, class coverage, and that the config
    passes validation. Then run the full scripted three-turn scenario against
    the real files and assert: turn 1 is a clarify with the explanation
    preamble, turn 2 is a 3-item recommendation that mentions every top-3
    ticker and the disclaimer, turn 3 is the objection answered from the same
    evidence.
12. **Neutrality scan** (requirement 3, machine-checked): walk
    `libs/taskmosaic/{include,src}` and fail on any banned domain stem
    (`finmayak`, `фин маяк`, `пиф`, `бпиф`, `фонд`, `fund`, `инвест`,
    `облигац`, `акци`, `доходност`, `офз`, `золот`, `просадк`,
    `квалифицирован`, `портфел`, `portfolio`, `etf`). Cyrillic stems match as
    substrings; Latin stems shorter than five characters (`fund`, `etf`) match at
    word boundaries only. The scan is the reason the library cannot drift back
    into a vertical.
13. **Timing**: solver and guard micros are reported and `> 0`; a 3-turn
    in-process run stays under a generous ceiling (assert only that it is
    measured, not a machine-speed-dependent number).

Registration: `tests/CMakeLists.txt` via
`lsx_add_test(NAME test_taskmosaic_guided_advisory_dag LINK lsxtaskmosaic
DEFINE "LSX_SOURCE_DIR=..." LABEL fast)`, plus the name in
`_NON_MODEL_TESTS` (no manifest row: this is infrastructure, not a model).

## 8. Verification

```bash
cmake --build --preset linux-debug --target test_taskmosaic_guided_advisory_dag \
      taskmosaic_advisory_demo
ctest --test-dir build/linux-debug -R test_taskmosaic_guided_advisory_dag -V
ctest --preset linux-debug                     # the fast guards, must stay green
build/linux-debug/apps/taskmosaic/taskmosaic_advisory_demo \
      --config examples/finmayak_advisor/advisory_dag.json \
      --catalog examples/finmayak_advisor/funds_catalog.json
```

Also green after the change: `test_manifest_sync --strict` (claim row),
`test_ctest_labels_guard` (label, no GPU lock), `test_logging_guard` (log only),
`test_absl_format_guard`, `test_infrastructure_guard`.

Not run, and named as such in the report: the `inference` / `perf` / `convert`
sweeps (nothing in this diff is a model, a kernel or a converter), and the
Windows presets (no Windows-only code path is added; the demo is plain C++20).

## 9. Calls made by the builder (operator may overrule)

1. **Branch in the existing checkout**, not a worktree: the warm
   `build/linux-debug` tree is 97 GB and a fresh worktree would re-fetch and
   rebuild Arrow/absl for a host-only library. Temp artifacts go to
   `/mnt/fast_storage/tmp`.
2. **Library logs nothing.** Trace is data (`TraceEvent`); the demo renders it.
   This keeps `lsxtaskmosaic` free of the Arrow/CUDA link closure and keeps the
   logging allowlist untouched.
3. **Integer micro-units everywhere in scoring and in the guard's number
   comparison.** Doubles exist only in JSON parsing (`ToMicros` at the boundary).
4. **Guard is set-level plus per-item attribution**, not a full semantic checker:
   it cannot detect a *correct-looking* number attributed to the wrong fund
   unless the item is mentioned in its own window — which the item-per-line
   render template guarantees. Recorded as a known limit, not hidden.
5. **`must_mention_all_evidence: true`** in the demo config: a "Top-3 comparison"
   that silently drops a candidate is a guard failure.
6. **Fallback card is config-templated and evidence-derived**, and is itself
   guarded; an unguarded answer is never emitted.
7. **Optional criteria redistribute weight** rather than counting as zero, so a
   user who skips the optional slot gets a fair 100-point score.
8. **Catalogue numerics in the demo are illustrative** and flagged as such in
   `examples/finmayak_advisor/README.md`; the DAG does not depend on them being
   real, and the test asserts shape and internal consistency, not market data.

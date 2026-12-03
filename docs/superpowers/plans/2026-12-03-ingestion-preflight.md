# Ingestion preflight, fail-fast ordering and cheap verification — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make a conversion refuse to start unless a cheap, complete preflight
passes; stop the conversion path from reading the weights more than once; make
the documented per-model `ctest` command work for all 50 rows; and make the
store check fail on contradictions instead of on a missing row.

**Architecture:** One `RunPreflight` in `apps/lsxforge` (fed by the generated
manifest table) is called both by a new read-only `--plan` and unconditionally
at the top of every conversion, so the gate cannot be advisory. Ordered,
shared-code fixes inside `lsxcommon`/`lsxstorage` remove the redundant full
pass and the post-write re-read. Labels and manifest fields are emitted by the
one generator that already owns them. Every task starts with a failing test.

**Tech Stack:** C++20, Catch2 v3, CMake 3.25+, abseil flags, simdjson,
Apache Arrow, Python 3 (`tools/gen_model_manifest.py`).

**Spec:** `docs/superpowers/specs/2026-12-03-ingestion-preflight-design.md`

## Global Constraints

- Logging goes through `spdlog` / `lsxcommon::log` only. No `std::cout`, no
  `printf` in `libs/` or `apps/` (`test_logging_guard`).
- `absl::StrFormat` is printf-style: `%s`/`%d`, never `{}`
  (`test_absl_format_guard`).
- Headers reachable from `.cu`/`.cuh` must NOT include `<absl/container/*>`.
  Host-only files prefer `absl::` containers (`test_absl_container_guard`).
- Every CTest target carries exactly one category label from
  `fast|convert|inference|perf`, and every device-labelled target declares
  `RESOURCE_LOCK "gpu"` (`test_ctest_labels_guard`).
- Test registration goes through `cmake/LsxTestHelpers.cmake`
  (`lsx_add_test`/`lsx_add_cuda_test`); skip-capable targets set
  `SKIP_RETURN_CODE 4`.
- Never spell `${CMAKE_BINARY_DIR}/_deps/...` in a target; dependency include
  paths live only in `lsx_dep_includes` (`test_infrastructure_guard`).
- Generated files (`${CMAKE_BINARY_DIR}/generated/*`) are never hand-edited.
  Regenerate with `python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .`.
- No CLI speed flags. The only numeric run flag stays `--bit-exact`.
- No semantic or numerical change to any converter. This plan changes gating,
  ordering and evidence only.
- `--verify`'s behaviour is unchanged: it is a separate process and reads
  everything on purpose.
- Scope the verification: `ctest --preset linux-debug` plus the task's own
  targets. No label sweep; this is not shared-kernel work.

## Review Focus

These are the input classes the spec implies but no single test task fully
covers. Each is pinned by a test in the task named in brackets.

1. **A checkpoint whose `weight_map` names a shard that is absent** — the
   operator must be told the download is incomplete, not that the model has the
   wrong shape. Today the missing shard surfaces as `geometry mismatch`
   (measured). [Task 4]
2. **A model id containing a regex metacharacter under `-L`** — `kimi-k3` must
   not select `kimi-k3.1-pro`, and `minimax-m3` must not select
   `minimax-m3.1-flash`. 23 of 50 ids contain a dot. [Task 9]
3. **A target directory that already holds a published `artifact.fb`** —
   re-running a conversion must require an explicit `--force`, never overwrite
   silently. [Task 4]
4. **A file modified between the write and the post-write scan** — the ledger
   must fall back to a real read, so a corrupted same-size file is still caught.
   [Task 10]
5. **A manifest row that claims `built` with no source and no artifact** — an
   unfalsifiable claim must be a FAIL, while a legitimately reclaimed artifact is
   only a WARN. [Task 11]

---

## File Structure

| file | responsibility |
|---|---|
| `apps/lsxforge/src/cli.h` / `cli.cpp` | flag set, `ResolvePipeline`, one derived `any_action` |
| `apps/lsxforge/src/preflight.h` / `preflight.cpp` | **new** — `RunPreflight`, `PreflightPlan`, refusal codes |
| `apps/lsxforge/src/main.cpp` | `--plan` flag, the unconditional preflight call, estimate wiring |
| `apps/lsxforge/src/model_identity.h` | `ModelIdentity` gains `forge_flag`, `source_class_*` |
| `apps/lsxforge/tests/test_forge_preflight.cpp` | **new** — preflight unit tests |
| `libs/lsxcommon/include/lsxcommon/safetensors.h` | `VerifyTensorDescriptors` declaration |
| `libs/lsxcommon/src/model_integrity.cpp` | `VerifyTensorDescriptors` implementation |
| `libs/lsxcommon/src/*_convert.cpp` | ordering edits; `VerifyAllTensorReads` → `VerifyTensorDescriptors` |
| `libs/lsxcommon/src/schema.cpp` | hashing output-stream decorator + ledger record on commit |
| `libs/lsxstorage/include/lsxstorage/artifact.h` | `WriteLedger`, ledger-aware `ScanArtifactTree` overload |
| `libs/lsxstorage/src/verify.cpp` | ledger lookup in phase 2 |
| `tools/gen_model_manifest.py` | `source_class` field, `model-*` labels, `--print-model-targets`, store check, forge-flag validation |
| `tests/test_ctest_labels_guard.cpp` | label shape `category + model-*` |

---

### Task 1: `any_action` is derived, and `--generic` becomes explicit

Fixes the seven silent no-ops and the silent generic fallback. One list of
families must not exist twice.

**Files:**
- Modify: `apps/lsxforge/src/cli.h:106-135`
- Modify: `apps/lsxforge/src/cli.cpp:8-45` and `:118-133`
- Test: `apps/lsxforge/tests/test_lsxforge_cli.cpp`

**Interfaces:**
- Consumes: nothing.
- Produces: `Flags::generic` (`bool`, default `false`); `ResolvePipeline` returns
  `Pipeline::kError` when no family flag and no `generic` are set.

- [x] **Step 1: Write the failing test**

Append to `apps/lsxforge/tests/test_lsxforge_cli.cpp`:

```cpp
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
```

- [x] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_lsxforge_cli --output-on-failure`
Expected: FAIL. The seven flags return `kGeneric` rather than `kError`; the
flagless case returns `kGeneric`; `Flags::generic` does not exist (compile
error). `--gigachat4_708b` already passes, and must keep passing.

- [x] **Step 3: Add `generic` to `Flags` and derive `any_action`**

In `apps/lsxforge/src/cli.h`, next to the other family bools:

```cpp
    // Explicit opt-in for the historical generic converter. No manifest row
    // declares it, so it must never be reached by omission.
    bool generic = false;
```

In `apps/lsxforge/src/cli.cpp`, the `any_action` block sits **above** the
`kFamilies` table (line 8 vs line 64), so move the table up with it — it depends
only on `flags`. Then replace the hand-written expression with the derived form
below.

While moving it, fix one spelling: `kFamilies` contains
`{"--gigachat4-708b", …}` whose `Flags` field is `gigachat4_708b`. That label is
the same typo Task 2 fixes in the manifest; the label is only used in ambiguity
error messages, but it is the spelling the docs will tell operators to type, so
it must match the real flag.

Note the table's value type is `std::pair<Pipeline, bool>` — the bool is the
flag value, so the derivation reads `.second` of the pair, not a named field.

```cpp
    // Derived, never a second list: the table below is the single statement of
    // which flags select a converter, so it cannot disagree with itself. Seven
    // flags were missing from the hand-written version, and with no --input
    // they exited 0 instead of 2 (measured 2026-12-03).
    bool any_family = flags.generic;
    for (const auto &entry : kFamilies)
        any_family = any_family || entry.second.second;

    const bool any_action =
        any_family || flags.repack_shared || flags.repack_experts ||
        flags.vram_recompute || flags.deepseek_nvfp4 || flags.deepseek_v41 ||
        flags.deepseek_pro;
```

Then replace the tail fallback:

```cpp
    if (chosen) return {pipeline, {}};

    if (flags.generic) return {Pipeline::kGeneric, {}};

    return {Pipeline::kError,
            "no family flag: pass the model's forge flag (see docs/MODELS.md) "
            "or --generic for an unregistered checkpoint"};
```

- [x] **Step 4: Run test to verify it passes**

Run: `ctest --test-dir build/linux-debug -R test_lsxforge_cli --output-on-failure`
Expected: PASS.

- [x] **Step 5: Fix the two pre-existing cases that relied on the fallback**

The old `TEST_CASE("forge cli: no family flag falls back to the generic
converter")` now contradicts the new contract — delete it; Step 1 replaced it
with `"the generic converter is opt-in"`.

- [x] **Step 6: Commit**

```bash
git add apps/lsxforge/src/cli.h apps/lsxforge/src/cli.cpp apps/lsxforge/tests/test_lsxforge_cli.cpp
git commit -m "fix: derive the action-flag list from the family table and make --generic explicit"
```

---

### Task 2: `forge_flag` is validated against the binary

Catches `--gigachat4-708b` (manifest) vs `--gigachat4_708b` (real flag), which
no test reads today.

**Files:**
- Modify: `tools/gen_model_manifest.py` (`load_one` + a new validation pass)
- Modify: `models/ai-sage/GigaChat4-708B-A41B.json:11`
- Test: `tests/test_manifest_sync.cpp`

**Interfaces:**
- Consumes: the manifests and `apps/lsxforge/src/*.cpp`.
- Produces: `validate_forge_flags(manifests, apps_dir) -> list[str]`; the
  generator exits 2 when the list is non-empty.

- [x] **Step 1: Write the failing test**

The check belongs in the **generator**, not in `test_lsxforge_cli`, and this is
the reason: the generator already parses `apps/` text (it reads the source tree
for the `tests/` inventory), so it can compare a row's flag against the flags
the binary actually declares. A C++ test can only do the same thing by either
re-parsing the same text (duplicating the rule) or by mapping flag names to
`Flags` fields — 50 arms of hand-written `if`, which is the very class of
duplicated list Task 1 removes.

`test_manifest_sync.cpp` owns the "generator agrees with the tree" contract, so
the case goes there:

```cpp
TEST_CASE("manifest sync: every forge_flag is a flag the binary declares",
          "[manifest][fast]")
{
    // Measured 2026-12-03: models/ai-sage/GigaChat4-708B-A41B.json declared
    // "--gigachat4-708b" while the binary's flag is "--gigachat4_708b";
    // `lsxforge --gigachat4-708b` exits 1 with "Unknown command line flag",
    // so the flag documented in docs/MODELS.md was a command nobody could run.
    const auto [rc, out] = RunGenerator("--list-forge-flags");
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
        const auto parts = absl::StrSplit(line, '\t');
        REQUIRE(parts.size() == 2);
        const std::string flag = std::string(parts[1]);
        INFO(line);
        CHECK(flag.rfind("--", 0) == 0);
        // ABSL_FLAG(bool, gigachat4_708b, ...) is spelled without the dashes.
        CHECK(declared.find("ABSL_FLAG(bool, " + flag.substr(2)) !=
              std::string::npos);
        ++checked;
    }
    CHECK(checked >= 50);
}
```

Note what this does **not** claim: that the flag is wired to a converter. A
declared-but-unwired flag is Task 1's table (`--mellum` selectable but absent
from `any_action`), and its guard is `test_lsxforge_cli`; this case covers the
other half — a row naming a flag that does not exist. Two checks, two different
defects, no duplicated rule between them.

- [x] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_manifest_sync --output-on-failure`
Expected: FAIL — `--list-forge-flags` is not a recognised argument (the
generator prints usage and exits non-zero).

- [x] **Step 3: Add the flag listing and the validation**

In `tools/gen_model_manifest.py`:

```python
FORGE_FLAG_RE = re.compile(r"^--[A-Za-z0-9_]+$")


def declared_binary_flags(apps_dir: Path) -> set[str]:
    """Every `ABSL_FLAG(bool, <name>, ...)` the lsxforge sources declare."""
    declared: set[str] = set()
    for src in (apps_dir / "lsxforge" / "src").glob("*.cpp"):
        for m in re.finditer(r"ABSL_FLAG\(\s*bool\s*,\s*(\w+)", src.read_text()):
            declared.add("--" + m.group(1))
    return declared


def validate_forge_flags(manifests, apps_dir: Path) -> list[str]:
    """Every forge_flag must name a flag the binary declares.

    Text-level on purpose: the alternative is 50 hand-written flag-to-field
    mappings in a C++ test, which is a second list of the same truth. Wiring
    (does the flag reach a converter?) is test_lsxforge_cli's job; existence is
    this function's.
    """
    declared = declared_binary_flags(apps_dir)
    problems = []
    for m in manifests:
        if not m.forge_flag:
            problems.append(f"{m.model_type}: forge_flag is empty")
        elif not FORGE_FLAG_RE.match(m.forge_flag):
            problems.append(
                f"{m.model_type}: forge_flag {m.forge_flag!r} is not '--name'")
        elif m.forge_flag not in declared:
            problems.append(
                f"{m.model_type}: forge_flag {m.forge_flag} is not an "
                f"ABSL_FLAG(bool) in apps/lsxforge/src")
    return problems


def print_forge_flags(manifests) -> int:
    for m in sorted(manifests, key=lambda r: r.model_type):
        print(f"{m.model_type}\t{m.forge_flag}")
    return 0
```

Wire `--list-forge-flags` into `main()`, and call `validate_forge_flags` from
the same path that emits the header so a bad row cannot produce one:

```python
    problems = validate_forge_flags(manifests, root / "apps")
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 2
```

- [x] **Step 4: Fix the one bad row**

In `models/ai-sage/GigaChat4-708B-A41B.json`, change
`"forge_flag": "--gigachat4-708b"` to `"forge_flag": "--gigachat4_708b"`.

The row is the only one that fails: measured over all 50, 49 already name a
declared flag.

- [x] **Step 5: Regenerate and run both tests**

```bash
python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .
ctest --test-dir build/linux-debug -R "test_manifest_sync|test_lsxforge_cli" --output-on-failure
```
Expected: PASS. `docs/MODELS.md` now shows the corrected flag.

Before the row is fixed, prove the check bites rather than trusting it:

```bash
python3 tools/gen_model_manifest.py --root . --list-forge-flags | grep gigachat4
# temporarily revert the row's flag and confirm the generator exits 2 naming it
```

- [x] **Step 6: Commit**

```bash
git add tools/gen_model_manifest.py models/ai-sage/GigaChat4-708B-A41B.json docs/MODELS.md tests/test_manifest_sync.cpp
git commit -m "fix: validate every manifest forge_flag against the binary's declared flags"
```

---

### Task 3: `source_class` is a declared, machine-checked row fact

A single pipeline serves several source classes (measured: `--gemma4dense` →
`gemma4_unified` and `gemma4`), so the expectation belongs in the row, not in a
table keyed by pipeline.

**Files:**
- Modify: `tools/gen_model_manifest.py` (`MODEL_FIELDS`, `ModelRow`, loader)
- Modify: the 40 `models/*/*.json` whose checkpoint has a `config.json` on this
  host (measured 2026-12-03; the other 10 are listed in Step 4 and stay
  undeclared)
- Test: a new `--verify-source-classes` mode of the generator

**Interfaces:**
- Consumes: `ModelRow` from Task 2.
- Produces: `ModelRow::source_class_type` and `ModelRow::source_class_arch`
  (`const char *`, `nullptr` when undeclared); `ModelIdentity` gains
  `source_class_type`, `source_class_arch`.

- [x] **Step 1: Write the failing test**

Add a mode to `tools/gen_model_manifest.py` that is its own test:

```python
def verify_source_classes(manifests, source_root: Path) -> int:
    """Every declared source_class must match the checkpoint it names.

    A row that omits the field is reported as UNDECLARED, not as passing: an
    unverifiable claim and a verified one must not look alike. A row whose
    checkpoint is absent is reported as UNVERIFIABLE for the same reason.
    """
    bad, undeclared, unverifiable, ok = [], [], [], 0
    for m in manifests:
        if not (m.source_class_type or m.source_class_arch):
            undeclared.append(m.model_type)
            continue
        cfg = source_root / m.vault_org / m.vault_dir / "config.json"
        if not cfg.is_file():
            # A checkpoint in a non-HF layout (Mistral ships params.json +
            # tekken.json, no config.json) cannot be verified by this check, and
            # must not look like a pass.
            unverifiable.append(m.model_type)
            continue
        doc = json.loads(cfg.read_text())
        got_type = doc.get("model_type", "")
        got_arch = (doc.get("architectures") or [""])[0]
        row_bad = []
        if m.source_class_type and got_type != m.source_class_type:
            row_bad.append(f"{m.model_type}: model_type {got_type!r} != declared "
                           f"{m.source_class_type!r}")
        if m.source_class_arch and got_arch != m.source_class_arch:
            row_bad.append(f"{m.model_type}: architectures[0] {got_arch!r} != "
                           f"declared {m.source_class_arch!r}")
        if row_bad:
            bad.extend(row_bad)          # counted per ROW, not per field
        else:
            ok += 1
    print(f"source_class: ok={ok} undeclared={len(undeclared)} "
          f"unverifiable={len(unverifiable)} mismatched={len(bad)}")
    for name in undeclared:
        print(f"  UNDECLARED {name}", file=sys.stderr)
    for name in unverifiable:
        print(f"  UNVERIFIABLE {name}", file=sys.stderr)
    for line in bad:
        print(f"  MISMATCH {line}", file=sys.stderr)
    return 1 if bad else 0
```

Wire it as `--verify-source-classes --source-root <path>`.

- [x] **Step 2: Run it to verify it fails**

```bash
python3 tools/gen_model_manifest.py --verify-source-classes \
    --source-root /mnt/fast_storage/lsx_model --root .
```
Expected: FAIL with `undeclared=50` — the field does not exist yet, and
`MODEL_FIELDS` rejects it if added only to the JSON.

- [x] **Step 3: Add the field to the schema, loader and emitter**

In `tools/gen_model_manifest.py`:

1. `MODEL_FIELDS` gains `"source_class"`.
2. Loader (`load_one`, near `forge_flag=doc.get(...)`):

```python
        source_class = doc.get("source_class") or {}
        if not isinstance(source_class, dict):
            raise ManifestError(f"{path}: source_class must be an object")
        unknown = set(source_class) - {"model_type", "architectures"}
        if unknown:
            raise ManifestError(
                f"{path}: source_class has unknown key(s) {sorted(unknown)}")
```

3. `ModelRow` gains `const char *source_class_type; const char *source_class_arch;`
   after `forge_flag`, initialised with `cstr(source_class.get("model_type"))`
   and `cstr(source_class.get("architectures"))`.
4. `ModelIdentity` in `apps/lsxforge/src/model_identity.h` gains:

```cpp
    // The checkpoint class this row expects (config.json model_type /
    // architectures[0]). Empty when the row does not declare it, in which case
    // the preflight reports "undeclared" rather than passing.
    std::string source_class_type;
    std::string source_class_arch;
```

   and `model_identity.cpp` fills them from the row, next to `model_type`.

- [x] **Step 4: Fill the 40 declarations from the checkpoints on this host**

For each row with a checkpoint, add to its JSON:

```json
  "source_class": {
    "model_type": "<config.json model_type>",
    "architectures": "<config.json architectures[0]>"
  }
```

The measured mapping (from `/mnt/fast_storage/lsx_model/*/*/config.json`) is:

| model_type | config model_type | architectures[0] |
|---|---|---|
| mellum2-12b-a2.5b-thinking | mellum | MellumForCausalLM |
| minimax-m3.1-flash | minimax_m3_vl | MiniMaxM3SparseForConditionalGeneration |
| qwen3.5-35b-a3b, qwen3.6-35b-a3b, ornith-1.5-35b-a3b | qwen3_5_moe | Qwen3_5MoeForConditionalGeneration |
| qwen3.5-9b, qwen3.8-27b | qwen3_5 | Qwen3_5ForConditionalGeneration |
| qwen3.8-flash-next | qwen4_exp | Qwen4ExpForConditionalGeneration |
| xing4.0-29b-a4b | xing4_0 | Xing4_0ForCausalLM |
| gigachat3.5-432b-a28b-reasoning | gigachat3_5 | GigaChat35ForCausalLM |
| gigachat4-37b-a4b, gigachat4-708b-a41b | gigachat4 | GigaChat4ForCausalLM |
| deepseek-v4-flash, deepseek-v4-pro-0813 | deepseek_v4 | DeepseekV4ForCausalLM |
| deepseek-v4.1-flash, deepseek-v4.1-flash-1017 | deepseek_v41 | DeepseekV41ForCausalLM |
| gemma-4-12b-it | gemma4_unified | Gemma4UnifiedForConditionalGeneration |
| gemma-4-31b-it, gemma-4-26b-a4b-it | gemma4 | Gemma4ForConditionalGeneration |
| granite-4.2-30b | granite | GraniteForCausalLM |
| granite-switch-4.1-30b, granite-switch-4.1-8b | granite_switch | GraniteSwitchForCausalLM |
| muse-glimmer-30b | muse_glimmer | MuseGlimmerForConditionalGeneration |
| phi-4 | phi3 | Phi3ForCausalLM |
| kimi-k2.7-code | kimi_k25 | KimiK25ForConditionalGeneration |
| kimi-k3.1-pro | kimi_k31 | KimiK31ForConditionalGeneration |
| cosmos-edge | cosmos3_edge | Cosmos3EdgeForConditionalGeneration |
| nemotron-ultra-550b-a55b, nemotron-3.5-lightning-30b-a3b, nemotron-3.5-lightning-30b-a3b-nvfp4 | nemotron_h | NemotronHForCausalLM |
| dory-1.0-4b | dory | DoryForCausalLM |
| hy-memory-30b-a3b | hy_v3 | HYV3ForCausalLM |
| hy-simulmt-30b-a3b | hy_v3 | HYV3SpeechForCausalLM |
| hy4-flash | hy_v4_flash | HYV4FlashForConditionalGeneration |
| inkling-2-mini, tml-d24-varloop-research | inkling2_loop | Inkling2LoopForConditionalGeneration |
| inkling-2-small | inkling2 | Inkling2ForConditionalGeneration |
| inkling | inkling_mm_model | InklingForConditionalGeneration |
| alice-foundation-80b-a3b | alice_ai | AliceAIForCausalLM |
| glm-5.3-flash | glm5_next | Glm5NextForConditionalGeneration |

- [x] **Step 5: Regenerate and verify**

```bash
python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .
python3 tools/gen_model_manifest.py --verify-source-classes \
    --source-root /mnt/fast_storage/lsx_model --root .
```
Expected, measured 2026-12-03: `ok=40 undeclared=10 unverifiable=0 mismatched=0`,
exit 0. The 10 undeclared rows have no `config.json` on this host:

```
beam, flint, glm-5.2, kimi-k3, ling, mimo-v2.6-flash-rl,
minimax-m3, mistral-large-4-1t, mistral-small-4-119b, step-5-preview
```

Nine of those are empty directories. `mistral-small-4-119b` is **not** empty —
it has 13 shards but no `config.json`, because Mistral ships `params.json` +
`tekken.json` instead. It is therefore `unverifiable`, not `ok`, and that is the
honest verdict: a check that cannot read the class must say so rather than
count the row as verified. If a later task teaches the verifier the Mistral
layout, it becomes `ok` then.

A non-zero `mismatched` means a declaration was filled in from memory instead of
from the file.

- [x] **Step 6: Wire it as a guard**

Add to `tests/CMakeLists.txt` next to `test_manifest_store_guard`:

```cmake
add_test(NAME test_manifest_source_class_guard
         COMMAND "${LSX_PYTHON3}" "${PROJECT_SOURCE_DIR}/tools/gen_model_manifest.py"
                 --verify-source-classes --root "${PROJECT_SOURCE_DIR}")
set_tests_properties(test_manifest_source_class_guard PROPERTIES LABELS fast)
set_tests_properties(test_manifest_source_class_guard PROPERTIES TIMEOUT 120)
set_tests_properties(test_manifest_source_class_guard PROPERTIES SKIP_RETURN_CODE 4)
```

`--source-root` falls back to `LSX_SOURCE_ROOT`, and the process exits 4 when
neither is set, so an unmounted store reports "nothing to verify" instead of a
green run that read nothing. The test command above deliberately passes no
`--source-root`: it relies on the environment, so a CI job without the vault
skips instead of failing.

- [x] **Step 7: Commit**

```bash
git add tools/gen_model_manifest.py models apps/lsxforge/src/model_identity.h apps/lsxforge/src/model_identity.cpp tests/CMakeLists.txt docs/MODELS.md
git commit -m "feat: declare each row's source class and verify it against the checkpoint"
```

---

### Task 4: `RunPreflight` and `--plan`

The gate itself. One function, called by `--plan` and unconditionally by every
conversion.

**Files:**
- Create: `apps/lsxforge/src/preflight.h`
- Create: `apps/lsxforge/src/preflight.cpp`
- Modify: `apps/lsxforge/src/main.cpp` (flag + call site)
- Modify: `apps/lsxforge/CMakeLists.txt:1` (add source)
- Create: `apps/lsxforge/tests/test_forge_preflight.cpp`
- Modify: `apps/lsxforge/tests/CMakeLists.txt`

**Interfaces:**
- Consumes: `ResolvePipeline`, `ProfileRefusal`, `ModelIdentityFor`,
  `ModelRow::source_class_*`.
- Produces:
  - `enum class PreflightVerdict { kOk, kRefused };`
  - `struct PreflightIssue { enum class Severity { kRefusal, kWarning } severity; std::string code; std::string detail; };`
  - `struct PreflightPlan { … }` exactly as the spec §6.1 lists it.
  - `PreflightPlan RunPreflight(const PreflightRequest &req);`
  - `struct PreflightRequest { std::string input, output, profile; Pipeline pipeline; CodecProfile codec; bool allow_unregistered = false, force = false, plan_only = false, generic = false; std::string declared_type, declared_arch; };`
    — `declared_type`/`declared_arch` feed the source-class check for a
    checkpoint with no manifest row; `generic` mirrors the dispatch flag so the
    preflight can tell "no family chosen" from "generic chosen".
  - refusal codes: `no-family-flag`, `no-manifest-row`, `profile-not-implementable`,
    `config-missing`, `config-unparseable`, `source-class-mismatch`,
    `source-class-undeclared`, `tokenizer-missing`, `tokenizer-unparseable`,
    `shard-declared-absent`, `shard-stray`, `target-holds-artifact`,
    `not-enough-space`. **Not** in the list: `geometry-mismatch`. The geometry
    gate belongs to the converter, which keeps the single copy of the numbers —
    see Step 4. Do not add the code "for completeness": a refusal code that no
    check can emit is a promise the preflight cannot keep.

- [x] **Step 1: Write the failing test**

Create `apps/lsxforge/tests/test_forge_preflight.cpp`. Build every fixture on
disk in a temp dir so the checks are exercised on real bytes:

```cpp
// Preflight: the checks that run before any payload byte is read.
// Every case builds its own tree; a preflight that only ever sees a good
// checkpoint has not been shown to refuse anything.
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <string>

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
    ~Tree() { std::error_code ec; fs::remove_all(dir, ec); }
    fs::path src() const { return dir / "src"; }
    fs::path out() const { return dir / "out"; }
};

bool HasCode(const PreflightPlan &p, const std::string &code) {
    for (const auto &i : p.issues)
        if (i.severity == PreflightIssue::Severity::kRefusal && i.code == code)
            return true;
    return false;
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
    req.declared_type = "xing4_0";            // what the row declares
    req.declared_arch = "Xing4_0ForCausalLM";

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kRefused);
    CHECK(HasCode(plan, "source-class-mismatch"));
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

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kRefused);
    CHECK(HasCode(plan, "shard-declared-absent"));
}

TEST_CASE("preflight: an existing published artifact needs --force",
          "[lsxforge][preflight]")
{
    Tree t("target_artifact");
    fs::create_directories(t.src());
    write_min_config(t.src(), "llama", "LlamaForCausalLM");
    fs::create_directories(t.out());
    std::ofstream(t.out() / "artifact.fb") << "not really";

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;

    CHECK(HasCode(RunPreflight(req), "target-holds-artifact"));
    req.force = true;
    CHECK_FALSE(HasCode(RunPreflight(req), "target-holds-artifact"));
}

TEST_CASE("preflight: a plan reports the estimate and the free space",
          "[lsxforge][preflight]")
{
    Tree t("plan_ok");
    fs::create_directories(t.src());
    write_min_config(t.src(), "llama", "LlamaForCausalLM");
    write_min_shard(t.src() / "model.safetensors", "model.embed_tokens.weight");

    PreflightRequest req;
    req.input = t.src().string();
    req.output = t.out().string();
    req.generic = true;
    req.plan_only = true;

    const auto plan = RunPreflight(req);
    CHECK(plan.verdict == PreflightVerdict::kOk);
    CHECK(plan.source_bytes > 0);
    CHECK(plan.artifact_estimate > 0);
    CHECK(plan.free_bytes > 0);
}
```

The two helpers (`write_min_config`, `write_min_shard`) belong in this test
file. Write them with the real byte layout — a valid minimal safetensors file is
`[8-byte LE header length][header JSON][payload]` — and note that the header
must be padded to 8 bytes, because `read_safetensors_file` rejects an unpadded
header as `Invalid safetensors header` only when the length prefix disagrees.
Here is the version to add verbatim:

```cpp
namespace {

// A minimal, VALID safetensors shard: length prefix, 8-byte-aligned JSON header,
// raw payload. The padding matters — WriteSafetensors in the suite's shared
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

void write_min_config(const fs::path &dir, const std::string &model_type,
                      const std::string &arch)
{
    std::ofstream(dir / "config.json")
        << absl::StrCat(R"({"model_type":")", model_type,
                        R"(","architectures":[")", arch,
                        R"("],"hidden_size":64,"num_hidden_layers":2,)"
                        R"("vocab_size":128})");
}

} // namespace
```

Note the shape of `PreflightRequest` the tests use below: it carries
`declared_type`/`declared_arch`/`generic` in addition to the fields the
Interfaces block lists, because a `--plan` on an unregistered fixture has no
manifest row to read them from. The Interfaces block is the source of truth —
update it in Step 3 with exactly these extra three fields rather than letting
the test and the header drift.

- [x] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_forge_preflight --output-on-failure`
Expected: FAIL to build — `preflight.h` does not exist.

- [x] **Step 3: Write `preflight.h`**

Declare exactly the types from the Interfaces block, plus
`declared_type`/`declared_arch`/`generic` on `PreflightRequest` (a `--plan` on
an unregistered fixture has no row to read them from). Document each refusal
code beside the enum.

- [x] **Step 4: Implement the checks in `preflight.cpp`**

Implement in cost order; every check returns early so a later, more expensive
one never runs after a refusal:

1. `no-family-flag` — `req.pipeline` is `kError`.
2. `no-manifest-row` — `ModelIdentityFor` returns nullopt and
   `!req.allow_unregistered`.
3. `profile-not-implementable` — `ProfileRefusal(req.pipeline, req.codec)`.
4. `config-missing` (no `config.json` at all) / `config-unparseable` (present
   but not the shape the row declares), then `source-class-undeclared` as a
   **warning** and `source-class-mismatch` as a refusal — all four come out of
   the same single `config.json` read, so they are one step, not four. Compare
   against `req.declared_type/arch` when non-empty.`
5. `tokenizer-missing` / `tokenizer-unparseable`.
6. `shard-declared-absent` (refusal) / `shard-stray` (warning) — parse
   `model.safetensors.index.json` `weight_map`, `stat` each; also list
   `*.safetensors` on disk and report any the index does not name.
7. `target-holds-artifact` — `fs::is_regular_file(output / "artifact.fb")`
   and `!req.force`.
8. `not-enough-space` — compare the estimate with
   `fs::space(nearest_existing_ancestor(output))`. In this task the estimate is
   still `0` (no space check yet); Task 5 supplies
   `EstimateArtifactBytes`/`DecideSpace`, and this step is where its
   `kRefuse`/`kWarnConservative` verdict becomes an issue. Keep the call site
   here so the ordering (space is checked last, after every cheap refusal) is
   fixed before the number exists.

**Geometry is deliberately NOT one of these checks, and this is a change from
the design's first draft.** The draft said "compare `config.json` against the
passport values the row implies" — but no runtime accessor maps a `model_type`
to its passport numbers: `ModelRow` carries the passport's *header path*
(measured: `models/*/*.json` → `"passport": "libs/lsxcommon/src/…_constants.h"`),
and the numbers themselves are `constexpr` inside per-family namespaces or
anonymous-namespace functions in `libs/lsxcommon/src/`. Building a table in
`lsxforge` would be the second copy of geometry that spec §4 rejects, and 45
converter entry points would have to expose their checks to make it the first.

Measured 2026-12-03 over the 45 `Convert*` entry points, by scanning each entry
for its first geometry/config refusal and its first payload read: 26 refuse
before the first payload read, 10 delegate to a shared body or never read in the
entry itself, and 9 read first — 7 then check (`cosmos_dense`, `gemma_dense`,
`gemma_moe`, `glm_moe`, `granite_dense`, `phi_dense`, `qwen_dense`) and 2 never
check in the entry (`granite_dense_switch`, `kimi_moe`).

(There is a second, unrelated "9" in the audit: 9 converters run their frozen
check *after* their first plane write — `glm_moe_flash`, `hy_moe_flash`,
`mistral_moe`, `muse_dense`, `nemotron_moe`, `nemotron_moe_ultra`, `ornith_moe`,
`qwen_moe`, `qwen_moe_exp`. Different set, different defect: that one wastes
writes, not reads, and is out of scope here.)

So the right place for "is this the right *size* sibling" stays the converter
itself, and `--plan` refuses a wrong *class* (step 4) while letting a wrong
*size* fall through to the converter. Two consequences worth naming:

- **`--plan` cannot promise the size check, and must not claim to.** It stops
  before `scan_directory` on a class refusal, and for a right-class/wrong-size
  source it returns `kOk` and the converter refuses moments later. That is still
  cheap (a refusal, not a 500 GB read), but it is a different exit path and the
  `--plan` docs must say so.
- **Those 9 are a separate ordering defect**, not something `--plan` fixes.
  Moving the check above the read is a small, local edit in each of
  `cosmos_dense`, `gemma_dense`, `gemma_moe`, `glm_moe`, `granite_dense`,
  `phi_dense` and `qwen_dense`; `granite_dense_switch` and `kimi_moe` need the
  check added, not just moved. File it as follow-up rather than folding it into
  this task, whose subject is the preflight. Task 6 is what makes the *first*
  26 cheap; it does not move these 9.

The reworded claim is in spec §6.1/§6.1.1.

Read only headers: use `lsxcommon::scan_directory` for the tensor inventory and
never `ReadTensorData`.

- [x] **Step 5: Add `--plan` and the unconditional call in `main.cpp`**

```cpp
ABSL_FLAG(bool, plan, false,
          "check a conversion without reading any weights: source class, "
          "geometry, tokenizer, shard inventory, target state, space; exit 0 "
          "when the conversion could run");
```

After the codec-profile block (`main.cpp:~560`), before the `switch`:

```cpp
    // One preflight, two modes. `--plan` prints and exits; every conversion
    // runs the same call and treats a refusal as fatal — there is no path where
    // the gate is advisory.
    lsxforge::PreflightRequest pf;
    pf.input = input_path;
    pf.output = output_path;
    pf.pipeline = resolution.pipeline;
    pf.codec = codec_profile;
    pf.profile = codec_profile_name;
    pf.allow_unregistered = absl::GetFlag(FLAGS_allow_unregistered);
    pf.force = absl::GetFlag(FLAGS_force);
    pf.plan_only = absl::GetFlag(FLAGS_plan);
    const auto plan = lsxforge::RunPreflight(pf);
    for (const auto &issue : plan.issues)
        (issue.severity == lsxforge::PreflightIssue::Severity::kRefusal
             ? lsxcommon::log::error
             : lsxcommon::log::warn)(
            absl::StrCat("preflight [", issue.code, "]: ", issue.detail));
    if (plan.verdict != lsxforge::PreflightVerdict::kOk ||
        absl::GetFlag(FLAGS_plan)) {
        if (plan.verdict == lsxforge::PreflightVerdict::kOk)
            lsxcommon::log::info(absl::StrFormat(
                "plan: %s -> %s profile=%s source=%.1f GiB estimate=%.1f GiB "
                "free=%.1f GiB",
                plan.model_type, plan.target_dir, plan.profile,
                plan.source_bytes / 1073741824.0,
                plan.artifact_estimate / 1073741824.0,
                plan.free_bytes / 1073741824.0));
        lsxcommon::Core::Shutdown();
        return plan.verdict == lsxforge::PreflightVerdict::kOk ? 0 : 2;
    }
```

Add `ABSL_FLAG(bool, allow_unregistered, false, …)` and
`ABSL_FLAG(bool, force, false, …)` in the same file, and set
`flags.allow_unregistered`/`flags.generic`/`flags.force` on the `lsxforge::Flags`
copy so `ResolvePipeline` sees them.

- [x] **Step 6: Run the tests**

```bash
ctest --test-dir build/linux-debug -R "test_forge_preflight|test_lsxforge_cli" --output-on-failure
```
Expected: PASS.

- [x] **Step 7: Verify the end-to-end behaviour by hand**

```bash
B=build/linux-release-znver4-aocc/apps/lsxforge/lsxforge
$B --mellum                      ; echo "exit=$?"   # expect 2, "--input is required"
$B --input /tmp/nonexistent --plan ; echo "exit=$?"  # expect 2, no safetensors
$B --input /mnt/fast_storage/lsx_model/Qwen/Qwen3.5-9B --qwen --plan ; echo "exit=$?"
```
Expected: the last one prints one `plan:` line and exits 0 after well under a
second — it must not read the 19 GiB of weights (`du -sh` on the source dir).

One more, because it is the boundary this task draws deliberately:

```bash
$B --input /mnt/fast_storage/lsx_model/Qwen/Qwen3.8-27B --qwen --plan ; echo "exit=$?"
```

`--plan` returns **0 here**: the checkpoint is the right *class* (a `qwen3_5`
config, step 4 passes) but the wrong *size* for either qwen dense row. The
refusal comes from the converter a moment later, and after Task 6 it arrives
after headers only. Verify the exit code and note in the commit message that the
size gate is the converter's, not the preflight's — the check that matters is
that `--plan` does not pretend to a guarantee it cannot make.

- [x] **Step 8: Commit**

```bash
git add apps/lsxforge/src/preflight.h apps/lsxforge/src/preflight.cpp apps/lsxforge/src/main.cpp apps/lsxforge/CMakeLists.txt apps/lsxforge/tests/test_forge_preflight.cpp apps/lsxforge/tests/CMakeLists.txt
git commit -m "feat: refuse a conversion before it reads a byte unless --plan passes"
```

---

### Task 5: the artifact estimate comes from the headers

Replaces the `8 GiB` constant, which cannot refuse any real artifact.

**Files:**
- Create: `apps/lsxforge/src/artifact_estimate.h`
- Create: `apps/lsxforge/src/artifact_estimate.cpp`
- Modify: `apps/lsxforge/src/preflight.cpp`
- Modify: `apps/lsxforge/src/main.cpp`
- Modify: `apps/lsxforge/CMakeLists.txt`
- Test: `apps/lsxforge/tests/test_forge_preflight.cpp`

**Interfaces:**
- Consumes: `PreflightPlan::source_bytes` from Task 4; `PipelineKeepsFp8` from
  `apps/lsxforge/src/codec_profiles.h`.
- Produces:
  - `struct ArtifactEstimate { uint64_t bytes = 0; double ratio = 0; const char *basis = ""; };`
  - `ArtifactEstimate EstimateArtifactBytes(uint64_t source_bytes, CodecProfile profile, bool keeps_fp8);`
  - `enum class SpaceVerdict { kOk, kWarnConservative, kRefuse };`
  - `SpaceVerdict DecideSpace(uint64_t free_bytes, const ArtifactEstimate &, uint64_t measured_tree);`

- [x] **Step 1: Write the failing test**

The ratios below are **measured**, not chosen: `artifact.tree_bytes / source
bytes` over every manifest row that has both a source tree on this host and a
built profile (12 rows, 2026-12-03). A test whose numbers came from the same
table it tests proves nothing, so they are quoted with their model name.

```cpp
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

    // A profile with no measurement must not return 0: a space gate that reads
    // 0 never refuses. It falls back to the worst ratio of any profile and says
    // so in `basis`.
    const auto unmeasured = EstimateArtifactBytes(10 * gib,
                                                  CodecProfile::kDefault, false);
    CHECK(unmeasured.bytes > 0);
    CHECK(unmeasured.basis != nullptr);
}

TEST_CASE("preflight: a conservative estimate does not block a measured tree",
          "[lsxforge][preflight]")
{
    using lsxforge::ArtifactEstimate;
    using lsxforge::CodecProfile;
    using lsxforge::DecideSpace;
    using lsxforge::SpaceVerdict;
    const uint64_t gib = 1ull << 30;

    // qwen3.5-9b is the case this rule exists for: the worst nvfp4 ratio
    // (phi-4's 0.593) puts an 18 GiB source at 11.2 GiB, while its real
    // artifact is 4.7 GiB. A bare refusal on the estimate would refuse a
    // conversion that already fits in the free space.
    const ArtifactEstimate est =
        EstimateArtifactBytes(18 * gib, CodecProfile::kNvFp4, false);
    CHECK(est.bytes > 11 * gib);        // conservative, as designed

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
```

- [x] **Step 2: Run to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_forge_preflight --output-on-failure`
Expected: FAIL — `EstimateArtifactBytes`, `ArtifactEstimate`, `DecideSpace` and
`SpaceVerdict` are not declared.

- [x] **Step 3: Implement the ratio table**

```cpp
namespace {
struct RatioRow {
    CodecProfile profile;
    bool keeps_fp8;        // PipelineKeepsFp8(); deepseek-pro/41 only
    double ratio;          // artifact_bytes / source_bytes, measured
    const char *basis;     // the model that produced the measurement
};
// Measured 2026-12-03 from manifests' artifact.tree_bytes over the source tree's
// bytes; every row that has both on this host. One row per profile holding the
// WORST ratio observed, because the spread is inside a profile (nvfp4 runs 0.262
// on qwen3.5-9b to 0.593 on phi-4) and a space gate must not under-book.
//
// A dense/MoE key was the first draft and the measurements refuted it: dense
// nvfp4 is 0.262..0.593, MoE nvfp4 is 0.279..0.579 - overlapping, so either
// class number under-estimates part of its own class.
constexpr RatioRow kRatios[] = {
    {CodecProfile::kNvFp4, false, 0.593, "phi-4"},
    {CodecProfile::kNvFp4, true,  1.007, "deepseek-v4-pro-0813"},
    {CodecProfile::kBf16,  false, 1.001, "dory-1.0-4b"},
    {CodecProfile::kInt8W8A16, false, 0.570, "qwen3.5-9b"},
};
// No measurement for a profile is a real state (a new profile, a new host), and
// returning 0 would silently disable the gate. Fall back to the largest ratio
// any profile has produced, and name the fallback so the plan can print it.
constexpr double kUnmeasuredRatio = 1.007;
constexpr const char *kUnmeasuredBasis =
    "unmeasured profile: worst observed (deepseek-v4-pro-0813)";
constexpr double kHeadroom = 1.05;
} // namespace
```

`EstimateArtifactBytes` selects the row matching `(profile, keeps_fp8)` (or the
fallback), and returns `source_bytes * ratio * kHeadroom` clamped at
`UINT64_MAX`. It returns the struct rather than a bare integer so the plan can
print `ratio` and `basis` beside the number: a gate that says "needs 11.2 GiB"
without saying "at phi-4's measured 0.593" is not auditable.

Note the `kNvFp4` spelling (`libs/lsxcommon/include/lsxcommon/codec_profile.h:34`).
`kNvfp4` does not exist; it was a bug in the first draft of this task.

Also in this step, the three-way space decision, because the two numbers only
make sense together:

```cpp
enum class SpaceVerdict { kOk, kWarnConservative, kRefuse };

// `estimated` is the conservative header-based number; `measured_tree` is the
// row's own artifact.tree_bytes, 0 when the row has never been built.
SpaceVerdict DecideSpace(uint64_t free_bytes, const ArtifactEstimate &estimated,
                         uint64_t measured_tree)
{
    if (free_bytes >= estimated.bytes) return SpaceVerdict::kOk;
    // The worst-case number does not fit, but this model's own history does.
    if (measured_tree > 0 && free_bytes >= measured_tree)
        return SpaceVerdict::kWarnConservative;
    return SpaceVerdict::kRefuse;
}
```

The `measured_tree == 0` case is the important one: a row that has never been
built has no history to appeal to, so the conservative estimate is the only
evidence and a shortfall against it is a real refusal.

- [x] **Step 4: Drop `kArtifactEstimateBytes` and call the estimator**

In `main.cpp`, replace the `constexpr uint64_t kArtifactEstimateBytes = 8 GiB;`
and its `PreflightDisk` call with the `PreflightPlan`'s `artifact_estimate`
(the preflight now owns the space check, step 9 of Task 4). Remove the constant.
`PreflightDisk` itself stays: it is the `fs::space`-on-the-nearest-ancestor
helper, now called with the estimate instead of the constant.

- [x] **Step 5: Run the tests**

```bash
ctest --test-dir build/linux-debug -R "test_forge_preflight|test_storage_artifact_writer" --output-on-failure
```
Expected: PASS.

- [x] **Step 6: Prove the table does not under-estimate any measured row**

A one-off check, not a committed test — the table is the floor of a gate, so
every row it came from must sit at or below it.

```bash
python3 - <<'EOF'
import json, glob, os
root = '/mnt/fast_storage/lsx_model'
worst = {}
for f in glob.glob('models/*/*.json'):
    d = json.load(open(f))
    src = os.path.join(root, d['vault']['org'], d['vault']['dir'])
    if not os.path.isdir(src):
        continue
    # Only the WEIGHT bytes count. `cosmos-edge` keeps a 17 MB tokenizer and no
    # shards at all (measured 2026-12-03), so dividing its real artifact by its
    # whole-directory size reports 144x-225x and would "disprove" the table with
    # a directory that holds no weights.
    sf = [e for e in os.scandir(src)
          if e.is_file() and e.name.endswith('.safetensors')]
    sbytes = sum(e.stat().st_size for e in sf)
    if not sbytes:
        continue
    for name, p in (d.get('profiles') or {}).items():
        tb = (p.get('artifact') or {}).get('tree_bytes')
        if not tb:
            continue
        r = tb / sbytes
        worst[name] = max(worst.get(name, 0.0), r)
        print(f"{r:7.4f}  {d['model_type']:34s} {name}")
print("worst per profile:", {k: round(v, 4) for k, v in worst.items()})
EOF
```

If any printed ratio exceeds the table's row for that profile, the table is
wrong and must be regenerated — that is the point of the check. The current
output is the 12-row list in Step 1 and, verbatim:

```
worst per profile: {'nvfp4': 1.0072, 'bf16': 1.003, 'int8-w8a16': 0.5706}
```

`nvfp4` reads 1.0072 because the script keys by profile name alone and
`deepseek-v4-pro-0813` keeps its fp8 weights. The table splits that into two
rows — `kNvFp4, false → 0.593` and `kNvFp4, true → 1.007` — so the script's
number is the max over both keys, not a worse sample of the plain one. A script
that does not know `PipelineKeepsFp8` cannot make that distinction; the gate
does, and that is why the key is `(profile, keeps_fp8)`.

- [x] **Step 7: Commit**

```bash
git add apps/lsxforge/src/artifact_estimate.h apps/lsxforge/src/artifact_estimate.cpp apps/lsxforge/src/preflight.cpp apps/lsxforge/src/main.cpp apps/lsxforge/CMakeLists.txt apps/lsxforge/tests/test_forge_preflight.cpp
git commit -m "feat: estimate artifact size from measured ratios instead of an 8 GiB constant"
```


### Task 6: the pre-write pass validates descriptors, not payload

Removes one full read of every weight in 26 call sites (25 converters plus the
shared generic path).

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/safetensors.h` is **not** the place:
  `VerifyAllTensorReads` already lives in
  `libs/lsxcommon/include/lsxcommon/model_integrity.h:47`. Declare the sibling
  next to it.
- Modify: `libs/lsxcommon/src/model_integrity.cpp:122-137`
- Modify: the 25 `libs/lsxcommon/src/*_convert.cpp` that call it, plus
  `libs/lsxcommon/src/converter.cpp:1411` (the shared generic path) — 26 call
  sites, measured 2026-12-03
- Test: `tests/test_safetensors.cpp:554-580`

`kimi_moe_k3_convert.cpp:679` carries a comment saying
`VerifyAllTensorReads` is deliberately not used there (it verifies as it reads).
Leave it alone: it is not a call site, and the `grep -rl` below finds it only
because of the comment.

**Interfaces:**
- Consumes: `ValidateTensorInfo`, `TensorInfoErrorMessage`, `SafetensorsModel`.
- Produces: `arrow::Status lsxcommon::integrity::VerifyTensorDescriptors(const std::filesystem::path &input_path, const SafetensorsModel &model);`

- [x] **Step 1: Write the failing test**

Add beside the existing `VerifyAllTensorReads` cases:

```cpp
TEST_CASE("VerifyTensorDescriptors: validates ranges without reading payload",
          "[safetensors]")
{
    // The point is what it does NOT do: today the pre-write pass reads every
    // payload byte, and 26 converters then read the same bytes again.
    // Uses the file's own helpers (WriteShardFile/FreshDir above): a descriptor
    // check that needs a new fixture would not be testing the real layout.
    const fs::path dir = FreshDir("desc_ok");
    const std::string header =
        R"({"t.a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})";
    WriteShardFile(dir / "model.safetensors", header, SeqBytes(8));
    auto model = lsxcommon::scan_directory(dir.string());
    REQUIRE(!model.shards.empty());

    CHECK(lsxcommon::integrity::VerifyTensorDescriptors(dir, model).ok());

    // A descriptor whose range is past the payload is a hard error. Both
    // offsets move together: shifting only `data_end` would trip
    // ValidateTensorInfo's kSizeMismatch ("data_offsets span != numel * dtype
    // width") before the range check ever runs, and the test would then be
    // asserting the wrong refusal.
    auto bad = model;
    bad.shards[0].tensors[0].data_begin += 64;
    bad.shards[0].tensors[0].data_end += 64;
    const auto st = lsxcommon::integrity::VerifyTensorDescriptors(dir, bad);
    REQUIRE_FALSE(st.ok());
    CHECK(st.ToString().find("exceeds") != std::string::npos);

    // A malformed descriptor is still refused, with its own message — the
    // descriptor validation is not replaced by the range check.
    auto malformed = model;
    malformed.shards[0].tensors[0].data_end += 64;   // span no longer matches
    const auto mst = lsxcommon::integrity::VerifyTensorDescriptors(dir, malformed);
    REQUIRE_FALSE(mst.ok());
    CHECK(mst.ToString().find("data_offsets span") != std::string::npos);

    // Proof it never opens the payload: the file carries the header and NO
    // payload bytes, so the descriptor's claimed range is past EOF. A reader
    // would fail on the read; only the size arithmetic rejects it, which is
    // precisely the trade recorded in the spec (§6.2.1).
    const fs::path hdr_dir = FreshDir("desc_header_only");
    WriteShardFile(hdr_dir / "model.safetensors", header, {});
    auto hdr = lsxcommon::scan_directory(hdr_dir.string());
    REQUIRE(!hdr.shards.empty());
    CHECK_FALSE(lsxcommon::integrity::VerifyTensorDescriptors(hdr_dir, hdr).ok());
}
```

Note on the last block: with the payload absent the check must **fail**, because
`data_end` is past the real file size. What the test proves is that the failure
comes from the size comparison and not from a read — so it also asserts the
message names the file and the tensor rather than an Arrow decompression error.

- [x] **Step 2: Run to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_safetensors --output-on-failure`
Expected: FAIL — `VerifyTensorDescriptors` is not declared.

- [x] **Step 3: Implement it by reusing the existing prefix**

The check must mirror `ReadTensorDataChecked` exactly, including one detail that
is easy to get wrong: **`data_end` is relative to the payload, not to the file**
(`converter.cpp:521`: `info.data_end > payload_size`, where
`payload_size = file_size - 8 - header_len`). Comparing `data_end` against the
raw file size would pass a truncated shard.

```cpp
arrow::Status VerifyTensorDescriptors(const std::filesystem::path &input_path,
                                      const SafetensorsModel &model)
{
    for (const auto &shard : model.shards) {
        const std::filesystem::path path = input_path / shard.filename;
        std::error_code ec;
        const auto size = std::filesystem::file_size(path, ec);
        if (ec)
            return arrow::Status::IOError(path.string(), ": cannot stat: ",
                                          ec.message());

        // The header length is needed to locate the payload start; reading it is
        // 8 bytes plus the JSON, never a tensor.
        int64_t payload_size = 0;
        {
            std::ifstream f(path, std::ios::binary);
            if (!f) return arrow::Status::IOError(path.string(), ": cannot open");
            f.seekg(0, std::ios::end);
            const int64_t file_size = static_cast<int64_t>(f.tellg());
            f.seekg(0, std::ios::beg);
            if (file_size < 8 || !f)
                return arrow::Status::Invalid(path.string(), ": shorter than 8 bytes");
            uint64_t header_len = 0;
            f.read(reinterpret_cast<char *>(&header_len), 8);
            if (!f || f.gcount() != 8)
                return arrow::Status::Invalid(path.string(),
                                              ": cannot read header length");
            if (header_len > static_cast<uint64_t>(file_size) - 8)
                return arrow::Status::Invalid(
                    path.string(), ": header length ", static_cast<int64_t>(header_len),
                    " exceeds file size ", file_size);
            payload_size = file_size - 8 - static_cast<int64_t>(header_len);
        }

        for (const auto &t : shard.tensors) {
            const TensorInfoError d = ValidateTensorInfo(t);
            if (d != TensorInfoError::kOk)
                return arrow::Status::Invalid(t.name, ": ",
                                              TensorInfoErrorMessage(d));
            // The payload is NOT read: 26 converters read it later anyway, and
            // reading it here was a second full pass over the weights.
            if (t.data_end > payload_size)
                return arrow::Status::Invalid(
                    path.string(), ": tensor '", t.name, "' exceeds the ",
                    payload_size, "-byte payload (ends at ", t.data_end, ")");
        }
    }
    return arrow::Status::OK();
}
```

Declare it in `libs/lsxcommon/include/lsxcommon/model_integrity.h` below
`VerifyAllTensorReads`, with the same doc-comment discipline as its sibling:
state that it validates descriptors and ranges only, and name the trade (a
truncated payload in a tensor that is never read is not caught here).

- [x] **Step 4: Switch the 26 call sites**

```bash
grep -rn "VerifyAllTensorReads(" libs/lsxcommon/src/*.cpp | grep -v model_integrity
```
That prints the 26 call sites (25 `*_convert.cpp` + `converter.cpp`). Replace
`integrity::VerifyAllTensorReads(` with `integrity::VerifyTensorDescriptors(`
there and nowhere else — `grep -rl` on the bare name also matches the explanatory
comment in `kimi_moe_k3_convert.cpp`, which is not a call and must not be edited.

Keep `model_integrity.cpp`'s original function intact: `tests/test_safetensors.cpp`
still exercises it, and it stays available to a caller that genuinely needs the
payload read (the `ReadTensorDataChecked` contract it sits beside).

Two of the call sites pass a FILTERED model rather than the whole one
(`ling_moe_convert.cpp:615`, `mellum_moe_convert.cpp:553` pass `resident_only`).
That is fine and must stay: the descriptor check is per-shard and does not care
which tensors were selected, so the filtered subset verifies the same files.

- [x] **Step 5: Run the affected suites**

```bash
ctest --test-dir build/linux-debug -R "test_safetensors" --output-on-failure
ctest --test-dir build/linux-debug -R "_convert$" -j 1 --output-on-failure
```
Expected: PASS. The convert targets use synthetic trees, so they exercise the
new pass end to end.

- [x] **Step 6: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/model_integrity.h libs/lsxcommon/src/model_integrity.cpp libs/lsxcommon/src/converter.cpp libs/lsxcommon/src/*_convert.cpp tests/test_safetensors.cpp
git commit -m "perf: validate tensor descriptors before a conversion instead of reading every payload twice"
```

---

### Task 7: the tokenizer is built before the first write

31 of 47 converters call `BuildAndVerifyTokenizer` **after** their last write
(measured 2026-12-03). Every one of those can write a complete weight tree and
then fail on a missing or malformed `tokenizer.json`, leaving a directory that
looks like a product and is not.

**The guard this task was going to use does not work.** The first draft pinned
the order with a static scan: find `BuildAndVerifyTokenizer`, find the earliest
`WriteBatch|WriteExpertArrow|WriteRecordBatchToFile|ofstream`, assert
tokenizer-first. Measured against the real tree, that scan is wrong in both
directions:

- **False positives (29 files).** Helpers are *defined* above the converter
  (`WriteBatchOr` at `gigachat_moe_convert.cpp:342`), so the earliest textual
  write marker is a definition, not a call. `hy_moe_flash_convert.cpp` reads as
  "wrote at offset 6" because its first character after `{` is a
  `namespace fs = std::filesystem;`, and the marker scan then matched the
  `std::ofstream` inside a helper defined later. The numbers are meaningless.
- **False negatives (`glm_moe_convert.cpp`).** The converter writes through
  `SaveGlmPinnedTensors`/`SaveSharedExpertsToArrow` (`:762`, `:766`) and never
  spells a write marker in its own body — so a body-scoped scan reports it clean
  while it writes a full tree before calling the tokenizer at `:825`.

Any fix to the scan (brace-match the function, follow one level of calls) is a
hand-written C++ parser in a test, which is a worse liability than the bug. This
task therefore does **not** add a static guard. It removes the class of failure
at the one place that can: the shared path.

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/model_integrity.h`
- Modify: `libs/lsxcommon/src/model_integrity.cpp`
- Modify: `libs/lsxcommon/src/converter.cpp` (the shared generic path)
- Modify: the 31 `libs/lsxcommon/src/*_convert.cpp` that build the tokenizer
- Test: `tests/test_safetensors.cpp` (the ordering contract lives with the
  integrity helpers, not in a new scanner)

**Interfaces:**
- Produces: `arrow::Status PrepareTokenizerBeforeWrite(const std::string &input_dir, const fs::path &pinned_dir, const TokenizerSpecialIds &required_specials, const TokenizerSpecialPolicy &policy = {}, const SpSpecialTokens &spm_specials = {});`

- [x] **Step 1: Write the failing test**

The contract to pin is not "where a string appears in a file" but "a tokenizer
problem stops the conversion before any output exists". That is testable without
parsing C++:

```cpp
TEST_CASE("tokenizer: a malformed tokenizer refuses before the output exists",
          "[integrity][tokenizer]")
{
    // Today 31 converters build the tokenizer after their last write, so a
    // checkpoint with a good config and a broken tokenizer.json leaves a full
    // weight tree on disk and then fails. This test pins the new contract at the
    // shared helper: a bad tokenizer fails, and nothing was created.
    namespace fs = std::filesystem;
    const fs::path base =
        fs::temp_directory_path() / "logestix_tokenizer_before_write";
    fs::remove_all(base);
    const fs::path in = base / "model";
    const fs::path out = base / "converted";
    fs::create_directories(in);

    // A tokenizer.json that exists and does not parse.
    std::ofstream(in / "tokenizer.json") << "{ this is not json";

    // The helper is called by the converter BEFORE it creates `out`; here it is
    // called directly, so the assertion is about the helper, not the order.
    const auto st = lsxcommon::integrity::PrepareTokenizerBeforeWrite(
        in.string(), out / "pinned",
        lsxcommon::integrity::TokenizerSpecialIds{.bos_required = true,
                                                 .eos_required = true});
    REQUIRE_FALSE(st.ok());
    CHECK(st.ToString().find("tokenizer") != std::string::npos);

    fs::remove_all(base);
}

TEST_CASE("tokenizer: the good path still builds the two arrow files",
          "[integrity][tokenizer]")
{
    // Non-vacuity: a refusal-only helper that never succeeds would pass the case
    // above and break every conversion.
    namespace fs = std::filesystem;
    const fs::path base =
        fs::temp_directory_path() / "logestix_tokenizer_good";
    fs::remove_all(base);
    const fs::path in = base / "model";
    fs::create_directories(in);
    fs::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
                  in / "tokenizer.json");
    const fs::path pinned = base / "converted" / "pinned";

    const auto st = lsxcommon::integrity::PrepareTokenizerBeforeWrite(
        in.string(), pinned,
        lsxcommon::integrity::TokenizerSpecialIds{});
    INFO("status: " << st.ToString());
    REQUIRE(st.ok());
    CHECK(fs::exists(pinned / "tokenizer_vocab.arrow"));
    CHECK(fs::exists(pinned / "tokenizer_merges.arrow"));
    fs::remove_all(base);
}
```

- [x] **Step 2: Run to verify it fails**

```bash
ctest --test-dir build/linux-debug -R test_safetensors --output-on-failure
```
Expected: FAIL — `PrepareTokenizerBeforeWrite` is not declared.

- [x] **Step 3: Add the shared helper**

In `model_integrity.cpp`, this is the existing body of
`BuildAndVerifyTokenizer` with the format choice made once, plus the SentencePiece
fallback that three families use:

```cpp
arrow::Status PrepareTokenizerBeforeWrite(
    const std::string &input_dir, const std::filesystem::path &pinned_dir,
    const TokenizerSpecialIds &required_specials,
    const TokenizerSpecialPolicy &policy,
    const SpSpecialTokens &spm_specials)
{
    // Called BEFORE the first write, so a tokenizer problem costs nothing.
    // Creating `pinned_dir` here is the only side effect, and a failed call
    // removes it again rather than leaving an empty tree that looks started.
    std::error_code ec;
    const bool created = std::filesystem::create_directories(pinned_dir, ec);
    if (ec)
        return arrow::Status::IOError(pinned_dir.string(), ": ",
                                      ec.message());

    const std::filesystem::path json_path =
        std::filesystem::path(input_dir) / "tokenizer.json";
    const std::filesystem::path spm_path =
        std::filesystem::path(input_dir) / "tokenizer.model";

    arrow::Status st;
    if (std::filesystem::exists(json_path))
        st = BuildAndVerifyTokenizer(json_path.string(), pinned_dir,
                                     required_specials, policy);
    else if (std::filesystem::exists(spm_path))
        st = BuildAndVerifyTokenizerSentencePiece(
            spm_path.string(), pinned_dir, required_specials, spm_specials);
    else
        st = arrow::Status::Invalid("neither tokenizer.json nor tokenizer.model ",
                                    "found in ", input_dir);

    if (!st.ok() && created) {
        std::error_code rm;
        std::filesystem::remove(pinned_dir, rm);
    }
    return st;
}
```

- [x] **Step 4: Call it before the write in all 31 converters**

The mechanical edit per file: find the existing
`BuildAndVerifyTokenizer(...)`/`BuildAndVerifyTokenizerSentencePiece(...)` block,
click it, and move it to immediately after the config/geometry validation and
**before** the first `create_directories` for the output. Replace it with

```cpp
    ARROW_RETURN_NOT_OK(integrity::PrepareTokenizerBeforeWrite(
        input_dir, pinned_dir, integrity::TokenizerSpecialIds{
            /* the same booleans the old call passed */}));
```

keeping each family's `TokenizerSpecialIds` and `TokenizerSpecialPolicy`
exactly as they were (they are per-family facts: gemma requires bos+eos, alice
uses the SentencePiece path, flint requires pad). Do not unify them — only the
*call site* moves.

The 31 files (`grep -l BuildAndVerifyTokenizer libs/lsxcommon/src/*_convert*.cpp`):

```
alice_moe_convert  beam_moe_convert  cosmos_dense_convert  dory_dense_convert
flint_moe_convert  gemma_dense_convert  gemma_moe_convert  gigachat_moe_37b_convert
gigachat_moe_convert  glm_moe_convert  glm_moe_flash_convert  granite_dense_convert
granite_dense_switch_convert  hy_moe_convert  hy_moe_flash_convert  ling_moe_convert
mellum_moe_convert  minimax_moe_convert  mistral_moe_convert
mistral_moe_large4_convert  muse_dense_convert  nemotron_moe_convert
nemotron_moe_nvfp4_convert  nemotron_moe_ultra_convert  ornith_moe_convert
phi_dense_convert  qwen_dense_convert  qwen_moe_convert  qwen_moe_exp_convert
step_moe_convert  xing_moe_convert
```

`gigachat_moe_37b_convert.cpp` and `minimax_moe_convert.cpp` call it from a
thin wrapper rather than the entry point; move the wrapper's call, not the
wrapper.

Two families legitimately build the tokenizer only when the file is present
(`alice` falls back to `SyntheticGeometryAllowed()`); keep that conditional and
move the whole conditional up, not just the call inside it.

- [x] **Step 5: Run the affected suites**

```bash
ctest --test-dir build/linux-debug -R "test_safetensors" --output-on-failure
ctest --test-dir build/linux-debug -R "_convert$" -j 1 --output-on-failure
```
Expected: PASS. Each `test_*_convert` asserts the artifact's tokenizer planes
exist, so a botched move fails the model's own test rather than this task's.

- [ ] **Step 6: Prove the ordering on a real conversion** — **NOT RUN as written
  (it copies an 18 GiB checkpoint and converts it).** The property it wanted is
  proved instead by `tests/test_qwen_dense_convert.cpp` case "Qwen converter
  refuses a broken tokenizer before it writes a tree": a synthetic qwen fixture
  with `{ not a tokenizer` returns an error and leaves neither
  `pinned/layer_0.arrow` nor `model.index.json`. That is the same assertion on the
  same code path, without a real-weight run.

A synthetic fixture cannot show "nothing was written", because the fixture's
tokenizer is valid. Use a copy of a real checkpoint's config with the tokenizer
broken, and check the output directory:

```bash
B=build/linux-release-znver4-aocc/apps/lsxforge/lsxforge
SRC=/mnt/fast_storage/lsx_model/Qwen/Qwen3.5-9B
TMP=$(mktemp -d)
cp "$SRC"/config.json "$SRC"/model.safetensors.index.json "$SRC"/*.safetensors "$TMP"/
printf '{ broken' > "$TMP/tokenizer.json"
$B --input "$TMP" --qwen --output "$TMP/out" --generic 2>&1 | tail -5
echo "exit=$?"
test -e "$TMP/out" && echo "FAIL: output tree exists" || echo "ok: no output tree"
rm -rf "$TMP"
```
Expected before the change: `out/pinned/*.arrow` exists and the run failed late.
After: the run fails with the tokenizer named, and `$TMP/out` does not exist.

- [x] **Step 7: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/model_integrity.h libs/lsxcommon/src/model_integrity.cpp libs/lsxcommon/src/*_convert.cpp tests/test_safetensors.cpp
git commit -m "fix: build the tokenizer before the first write so a bad tokenizer leaves no tree"
```

---

### Task 8: an unclassifiable tensor is a refusal

`glm_moe_convert` logs `Unclassified tensor: … (skipped)` and continues, which
is how a wrong checkpoint slips past a family whose passport only checks
geometry.

**Files:**
- Modify: `libs/lsxcommon/src/glm_moe_convert.cpp:678-690`
- Test: `tests/test_glm_moe_convert.cpp`

**Interfaces:**
- Consumes: nothing.
- Produces: an `arrow::Status::Invalid` from `ConvertGlmModel` naming the tensor.

- [x] **Step 1: Write the failing test**

The file already has the plumbing this needs: `GlmBuildInput(base, with_tok,
drop_names)` builds a synthetic GLM tree, so the case is "the real tree, plus one
tensor no rule claims". Reuse it rather than inventing a fixture:

```cpp
TEST_CASE("GLM converter refuses an unclassifiable tensor",
          "[glm][convert][integrity]")
{
    // "skipped" was indistinguishable from "ballast by a named rule", so a
    // checkpoint from another family converted as long as the geometry
    // matched. `glm_moe_convert.cpp:683` only warned.
    namespace fs = std::filesystem;
    auto base = fs::temp_directory_path() / "logestix_glm_unclassified";

    // Build the normal tree, then append one foreign tensor to the shard.
    auto in = GlmBuildInput(base, /*with_tok=*/true);
    auto tensors = glmtest::BuildSyntheticModel();
    tensors.push_back({"model.layers.0.not_a_glm_tensor.weight", "BF16",
                       {16, 16}, glmtest::MakeBf16(256)});
    glmtest::WriteSafetensors(in, "model-00001-of-00001.safetensors", tensors);

    auto out = base / "converted";
    const auto st = lsxcommon::glm::ConvertGlmModel(in.string(), out);
    INFO("ConvertGlmModel error: " << st.ToString());
    REQUIRE_FALSE(st.ok());
    CHECK(st.ToString().find("not_a_glm_tensor.weight") != std::string::npos);
    CHECK(st.ToString().find("unrecognized tensor") != std::string::npos);
    fs::remove_all(base);
}
```

`not_a_glm_tensor` is chosen because it is *plausible*: it has a layer index and
a `weight` suffix, so it looks like a real tensor and not like metadata. A name
like `__metadata__` would be skipped by any sane reader and would not test the
refusal.

- [x] **Step 2: Run to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_glm_moe_convert --output-on-failure`
Expected: FAIL — the conversion succeeds and only logs a warning.

- [x] **Step 3: Make it an error**

```cpp
            } else {
                // This converter has no ballast list: every tensor in a GLM-5.2
                // checkpoint is claimed by one of the eight parse_* rules, and
                // the flash sibling skips only what it names explicitly
                // (Visual, .weight_scale_inv). So a name no rule claims means
                // this is not a GLM checkpoint, which the geometry check alone
                // cannot tell. Same contract as the 23 converters that already
                // reject unknown names.
                return arrow::Status::Invalid(
                    "unrecognized tensor in GLM checkpoint: ", tensor.name);
            }
```

The vault directory for `glm-5.2` is empty (checkpoint reclaimed), so this
cannot be proved against real weights and the synthetic fixture is the only
evidence available. That is why the error names both the checkpoint class and
the offending tensor: if a future real checkpoint turns out to carry ballast,
the message says exactly which name needs a rule instead of dying anonymously.

- [x] **Step 4: Run the test**

```bash
ctest --test-dir build/linux-debug -R "test_glm_moe_convert" --output-on-failure
```
Expected: PASS.

- [x] **Step 5: Commit**

```bash
git add libs/lsxcommon/src/glm_moe_convert.cpp tests/test_glm_moe_convert.cpp
git commit -m "fix: refuse an unclassifiable tensor in the GLM converter instead of skipping it"
```

---

### Task 9: `model-<id>` labels make the documented command work

`ctest -R "<model_type>"` returns zero tests for 46 of 50 rows.

**Files:**
- Modify: `tools/gen_model_manifest.py` (`emit_cmake`, `sanitise_label`,
  `--print-model-targets`)
- Modify: `tests/CMakeLists.txt` (one `INCLUDE` on `test_ctest_labels_guard`,
  so the guard can read the compiled claim table)
- Modify: `tests/test_ctest_labels_guard.cpp`
- Modify: `.opencode/skills/ingesting-a-model/SKILL.md`,
  `.opencode/skills/running-a-model/SKILL.md`,
  `.opencode/skills/test-lifecycle/SKILL.md`
- **Not** modified: `cmake/LsxTestHelpers.cmake`. The helper's `LABEL` argument
  keeps its one-value type; the generator stops using it and writes the label
  itself. See Step 3 for the measurement that made that the cheaper choice.

**Interfaces:**
- Consumes: every manifest row's `model_type`.
- Produces: a second label `model-<sanitised model_type>` on every target the
  row claims; `gen_model_manifest.py --print-model-targets <id>`.

- [x] **Step 1: Write the failing test**

The oracle is the **compiled** claim table (`lsxmanifest::kTargets`, 673 rows,
one per `(model_type, stage, target)`), not a scan of the fragment's comments: a
target's owner is a fact the registry already states, and re-deriving it from
`# ---- <id>` comments would test the emitter against itself. That needs one new
`INCLUDE` on the guard's registration in `tests/CMakeLists.txt` (it already gets
`LSX_MANIFEST_GENERATED_DIR` as a define; this adds it as an include dir):

```cmake
lsx_add_test(NAME test_ctest_labels_guard
    ...
    INCLUDE "${LSX_MANIFEST_GENERATED_DIR}"
    ...)
```

In `tests/test_ctest_labels_guard.cpp`:

```cpp
#include "model_manifest.h"   // lsxmanifest::kModels / kTargets / kModelCount

namespace {

// The sanitisation rule, stated once. The generator applies the same regex; this
// copy exists so the guard proves the artifact matches the rule instead of
// trusting the emitter to describe itself.
std::string ModelLabel(const std::string &model_type)
{
    std::string out = "model-";
    for (char c : model_type) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-';
        out += ok ? c : '_';
    }
    return out;
}

// Every LABELS value attached to `target`, exactly as CMake will read it.
//
// A generated target usually carries SEVERAL set_tests_properties calls - the
// lock and the timeout are written first (from the target's own block) and the
// label is a later call. A reader that matches the first call for the target and
// then looks for LABELS inside it therefore finds nothing. Measured on the
// fragment this task produces: that reader reports all 635 targets as
// unlabelled. Scan every call for the target, not just the first.
std::vector<std::string> LabelListsOf(const std::string &text,
                                      const std::string &target)
{
    std::vector<std::string> out;
    const std::regex call("set_tests_properties\\(\\s*" + target +
                          "\\b[^)]*\\)");
    // A custom delimiter: the pattern itself contains `)"`, which would close a
    // plain R"(...)" early. Compiling it as R"(\bLABELS\s+"([^"]*)")" fails with
    // "missing terminating \" character".
    static const std::regex labels(R"re(\bLABELS\s+"([^"]*)")re");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), call);
         it != std::sregex_iterator(); ++it) {
        std::smatch lm;
        const std::string body = it->str();
        if (std::regex_search(body, lm, labels)) out.push_back(lm[1]);
    }
    return out;
}

std::set<std::string> LabelsOf(const std::string &text, const std::string &target)
{
    std::set<std::string> out;
    for (const auto &list : LabelListsOf(text, target)) {
        std::istringstream is(list);
        std::string item;
        while (std::getline(is, item, ';'))
            if (!item.empty()) out.insert(item);
    }
    return out;
}

} // namespace

TEST_CASE("ctest labels guard: every target carries its model's label",
          "[labels][guard]")
{
    // `-R "<model_type>"` matched 4 of 50 rows (measured 2026-12-03): the
    // documented per-model command ran nothing for 46 models. The label is the
    // fix, and the compiled claim table says which targets each row needs.
    const std::string text = ReadFileOrThrow(
        LSX_MANIFEST_GENERATED_DIR "/model_targets.cmake");

    std::size_t checked = 0;
    std::set<std::string> labelled_rows;
    for (std::size_t i = 0; i < lsxmanifest::kTargetCount; ++i) {
        const auto &row = lsxmanifest::kTargets[i];
        const std::string want = ModelLabel(row.model_type);
        const auto labels = LabelsOf(text, row.target);
        INFO(row.model_type << " -> " << row.target << " needs " << want);
        CHECK(labels.count(want));
        if (labels.count(want)) {
            labelled_rows.insert(want);
            ++checked;
        }
        // The category label is still exactly one, even after the model labels
        // are appended to the same ';'-list.
        int cats = 0;
        for (const auto &l : labels)
            if (Categories().count(l)) ++cats;
        INFO("categories on " << row.target);
        CHECK(cats == 1);
    }
    REQUIRE(checked > 600);   // 673 (model, target) pairs, all claimed (measured)
    // Every row, not just the popular families: a label on one target per row
    // would satisfy a weaker check while leaving the command useless.
    CHECK(labelled_rows.size() == lsxmanifest::kModelCount);
}

TEST_CASE("ctest labels guard: a label names exactly one model under -L",
          "[labels][guard]")
{
    // `-L` is a regex, so `model-kimi-k3` would also select `kimi-k3.1-pro` if
    // the docs omitted the anchors. This proves the DOCUMENTED form is
    // anchored, and that the sanitised names are distinct - two rows that
    // sanitise alike would make an anchored filter select both.
    CHECK(ModelLabel("kimi-k3") == "model-kimi-k3");
    CHECK(ModelLabel("kimi-k3.1-pro") == "model-kimi-k3_1-pro");
    CHECK(ModelLabel("deepseek-v4.1-flash") == "model-deepseek-v4_1-flash");
    CHECK(ModelLabel("minimax-m3.1-flash") == "model-minimax-m3_1-flash");

    std::set<std::string> seen;
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i) {
        const auto label = ModelLabel(lsxmanifest::kModels[i].model_type);
        INFO("duplicate label " << label);
        CHECK(seen.insert(label).second);
    }

    // The six ids that are a prefix of another id make the anchors load-bearing,
    // so the docs must carry them.
    const char *kDocs[] = {
        "/.opencode/skills/test-lifecycle/SKILL.md",
        "/.opencode/skills/ingesting-a-model/SKILL.md",
        "/.opencode/skills/running-a-model/SKILL.md",
    };
    for (const char *rel : kDocs) {
        const std::string docs = ReadFileOrThrow(std::string(LSX_SOURCE_DIR) + rel);
        INFO(rel);
        CHECK_FALSE(std::regex_search(docs, std::regex(R"(-R\s+"<model_type>")")));
        CHECK_FALSE(std::regex_search(
            docs, std::regex(R"(-L\s+"model-[A-Za-z0-9_.-]+")")));
        CHECK(std::regex_search(
            docs, std::regex(R"(-L\s+"\^model-[A-Za-z0-9_.-]+\$")")));
    }
}

TEST_CASE("ctest labels guard: emitted model labels all name a real row",
          "[labels][guard]")
{
    // The other direction: a `model-` label that matches no manifest row is a
    // typo that makes some documented command select the wrong set (or nothing).
    std::set<std::string> known;
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i)
        known.insert(ModelLabel(lsxmanifest::kModels[i].model_type));

    const std::string text = ReadFileOrThrow(
        LSX_MANIFEST_GENERATED_DIR "/model_targets.cmake");
    static const std::regex model_label(R"(\bmodel-[A-Za-z0-9_-]+)");
    std::size_t found = 0;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), model_label);
         it != std::sregex_iterator(); ++it) {
        const std::string l = it->str();
        INFO("emitted label " << l);
        CHECK(known.count(l) == 1);
        ++found;
    }
    REQUIRE(found >= 600);
}
```

- [x] **Step 2: Run to verify it fails**

```bash
ctest --test-dir build/linux-debug -R test_ctest_labels_guard --output-on-failure
```
Expected: FAIL — no `model-` label is emitted, so every row reports "has no
target carrying model-…"; the docs still use `-R "<model_type>"`.

- [x] **Step 3: Emit the label in the generator**

Add to `tools/gen_model_manifest.py`:

```python
def sanitise_label(model_type: str) -> str:
    """A ctest label that is safe under -L (a regex).

    `.` is the only metacharacter in the 50 ids today, but the rule is general:
    anything outside [A-Za-z0-9_-] becomes `_`. Docs must still anchor the
    filter, because 6 ids are a prefix of another model's id.
    """
    return "model-" + re.sub(r"[^A-Za-z0-9_-]", "_", model_type)
```

`emit_cmake` already dedupes by name with an `emitted` set, so the FIRST row
claiming a target wins and every later row is skipped. A label list is the one
thing that must survive that skip, so build the claimers map BEFORE the emit
loop:

```python
def emit_cmake(manifests) -> str:
    # target name -> every row that claims it. 34 targets are shared
    # (test_deepseek_tool_framing belongs to all four deepseek rows), and a
    # renamed target cannot carry two names while a label list can.
    claimers: dict[str, set[str]] = {}
    for m in manifests:
        for t in m.targets():
            claimers.setdefault(t.name, set()).add(m.model_type)

    emitted = set()
    ...
        for t in sorted(m.targets(), key=lambda x: (STAGES.index(x.stage), x.name)):
            if t.name in emitted:
                continue
            emitted.add(t.name)
            labels = ";".join(
                [t.label] + sorted(sanitise_label(mt) for mt in claimers[t.name]))
```

Then every label site in `emit_cmake` writes that list, **quoted**. There are
six emission shapes in `emit_cmake` and each writes its own label line, so the
edit is mechanical but touches six places:

| shape | today | after |
|---|---|---|
| perf | `props = [f"LABELS {t.label}", ...]` | `props = [f'LABELS "{labels}"', ...]` |
| custom command | same `props` list | same change |
| selfcheck | `f"LABELS {t.label})"` | `f'LABELS "{labels}")'` |
| parity | `f"LABELS {t.label})"` | `f'LABELS "{labels}")'` |
| plain registration | `f"LABELS {t.label})"` | `f'LABELS "{labels}")'` |
| helper | `args.append(f"LABEL {t.label}")` | the argument is **removed**; a separate quoted call is appended (see below) |

Note the quoting is inside the f-string, i.e. `LABELS "{labels}"` must appear in
the generated CMake text. Writing `f'LABELS "{labels}"'` produces exactly that.

**The helper shape (2 of 635 targets) is different, and the measurement below
is why the plan no longer changes `cmake/LsxTestHelpers.cmake`.**

`lsx_add_test` / `lsx_add_cuda_test` declare `LABEL` as a *one-value* keyword
and then write `set_tests_properties(... LABELS ${P_LABEL})`. Measured on
CMake 3.31 against a copy of the tree's helper:

```
LABEL convert;model-a;model-b        ->  LABELS "convert"     # list truncated
LABEL "convert;model-a;model-b"      ->  LABELS "convert"     # quotes do not help
LABEL convert                        ->  LABELS "convert"     # fine
```

`cmake_parse_arguments` splits on `;` before one-value parsing, so the model
labels land in `P_UNPARSED_ARGUMENTS` and are dropped; quoting the argument does
not help because `cmake_parse_arguments` is not the boundary that splits.

Two ways out, and the smaller one wins:

* **Rejected:** make `LABEL` multi-value in both helpers and quote the property
  value. It works (verified), but it changes the calling convention of a shared
  CMake module that 23 hand-written call sites use with a single category, for
  the benefit of 2 generated targets.
* **Chosen:** omit `LABEL` from the helper call and write the canonical quoted
  `LABELS` line immediately after it. This is exactly what the helper's own
  documented contract already says — `cmake/LsxTestHelpers.cmake` line 59 reads
  `[LABEL <label>]            # omit when the grouped label list owns it` — and
  `set_tests_properties` merges with what the helper wrote, so `SKIP`,
  `TIMEOUT`, `ENV` and the `RESOURCE_LOCK` line that follows all survive.

Verified shape (lab build, CMake 3.31, unmodified helper):

```
lsx_add_test(NAME h3 SOURCES main.cpp SKIP TIMEOUT 600)
set_tests_properties(h3 PROPERTIES LABELS "fast;model-a")
  -> LABELS "fast;model-a"  SKIP_RETURN_CODE "4"  TIMEOUT "600"
```

So the helper branch drops `args.append(f"LABEL {t.label}")` and, right after
the `out.append(emit + "(" + " ".join(args) + ")")` line, appends the same
quoted `LABELS` line the other shapes use.

Every generated `LABELS` value is quoted after this change, which is what the
guard's parser keys on; the 23 hand-written `LABEL fast` calls in
`tests/CMakeLists.txt` are untouched and keep their singular spelling.

Add `--print-model-targets <model_type>`: prints one target name per line for
that row (in `STAGES` then name order, matching `emit_cmake`), exit 1 if the row
is unknown. It exists so a future ingestion can answer "which targets does this
row claim" without parsing the generated fragment, and so the docs can point at
one command instead of a `grep`.

- [x] **Step 4: Teach the label guard the new shape**

The guard's own parser must change in the same commit, or it will stop seeing
the labels it is supposed to check. `ParseLabelCalls` matches
`\bLABELS\s+(fast|convert|inference|perf)\b` for `set_tests_properties` and
`\bLABEL\s+(fast|convert|inference|perf)\b` for the registration helpers. Two
different things have to change, and they are not the same edit:

1. **The `set_tests_properties` regex** gains an optional opening quote and lets
   the rest of the `;`-list follow the category:
   `R"re(\bLABELS\s+"?((?:fast|convert|inference|perf)(?:;[^"\s)]*)*)"?)re"`.
   The `re` delimiter is not decoration: the pattern contains `)"`, which
   terminates a plain `R"(...)"` early and fails to compile with
   `missing terminating " character`.
   Verified against the real fragment: it captures
   `convert;model-qwen3_5-9b;model-qwen3_8-27b`, still captures a bare `perf`
   with `TIMEOUT` after it, and still does not match a call that carries no
   `LABELS` at all.
2. **The helper regex stays singular** (`\bLABEL\s+...`). `LABEL` and `LABELS`
   are different keywords: the helper argument is spelled `LABEL`, and 23
   hand-written calls in `tests/CMakeLists.txt` use it. Folding them into one
   `\bLABELS` pattern silently unlabels every one of them — measured: `\bLABELS`
   matches `LABEL fast` zero times, because the `S` is required. Leave this
   regex alone.

Then split the captured list:

```cpp
struct LabelCall
{
    std::vector<std::string> names;
    std::string label;                  // first category, kept for the existing cases
    std::vector<std::string> labels;    // every entry, in emission order
};
```

`label` stays as `labels.front()` so the seven existing readers
(`c.label != "perf"`, `calls[0].label == "fast"`, ...) keep working without
edits. Populate it in both parser branches by splitting the capture on `;`.

`CheckLabelCoverage` then enforces:

- exactly one entry must be in `Categories()` — two categories stay a failure,
  which is the existing negative case and must keep failing;
- every other entry must start with `model-`;
- a `model-` label naming no manifest row is a failure, checked against
  `lsxmanifest::kModels`.

A target that appears twice still trips the existing duplicate check, so keep
`LabelCall` per call and do not merge calls for the same name.

- [x] **Step 5: Regenerate and prove the command works**

```bash
python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .
cmake --build build/linux-debug --target all           # regenerate CTestTestfiles
```

Now prove both halves: that the documented command selects the row, and that
it does **not** select the row whose id begins with it. Measured counts from the
registry's own `kTargets` (673 `(model, target)` pairs over 635 unique targets,
50 rows):

```bash
# name -> expected count (from kTargets), and the sibling the anchors must exclude
for spec in "qwen3.5-9b 24" "phi-4 12" "kimi-k3 13" \
            "kimi-k3.1-pro 13" "nemotron-ultra-550b-a55b 18" \
            "deepseek-v4.1-flash 15" "deepseek-v4.1-flash-1017 15"; do
  set -- $spec; mt=$1; want=$2
  label="^model-${mt//./_}\$"
  got=$(ctest --test-dir build/linux-debug -N -L "$label" | grep -c "Test #")
  echo "$mt: $got (want $want)"
done
```

Expected: every line reports `got == want`. These seven ids are the ones the
audit found interesting — `kimi-k3`/`kimi-k3.1-pro`,
`deepseek-v4.1-flash`/`deepseek-v4.1-flash-1017` and
`nemotron-3.5-lightning-30b-a3b`/`…-a3b-nvfp4` are prefix pairs, so an
unanchored `-L "model-kimi-k3"` reports 23 — not 26, because 3 targets carry
both labels and `-L` lists a test once. Run one of them unanchored by hand to
see the collision, then confirm the anchored form reports the smaller number:

```bash
ctest --test-dir build/linux-debug -N -L "model-kimi-k3"     | grep -c "Test #"   # 23
ctest --test-dir build/linux-debug -N -L "^model-kimi-k3\$" | grep -c "Test #"   # 13
```

And the `-R` form the docs used to print, for the record:

```bash
ctest --test-dir build/linux-debug -R "qwen3.5-9b" -N | grep -c "Test #"   # 0 before this task
```

- [x] **Step 6: Update the docs**

Replace every `-R "<model_type>"` with `-L "^model-<sanitised id>$"`. The exact
sites (verified against the tree on 2026-12-03):

| file | line | context |
|---|---|---|
| `ingesting-a-model/SKILL.md` | 679 | the verification paragraph |
| `ingesting-a-model/SKILL.md` | 743 | step 2 of the runbook |
| `ingesting-a-model/SKILL.md` | 747 | step 3, the sibling line |
| `ingesting-a-model/SKILL.md` | 757 | the second runbook block |
| `ingesting-a-model/SKILL.md` | 770 | "a green `-R <model_type>` is not evidence" |
| `ingesting-a-model/SKILL.md` | 783 | the common-mistake bullet |
| `running-a-model/SKILL.md` | 173 | runbook row 2 |
| `running-a-model/SKILL.md` | 176 | runbook row 5 (`-R "<model_type>|<family>_tool_framing"`) |
| `running-a-model/SKILL.md` | 445 | "never a label sweep" |
| `running-a-model/SKILL.md` | 448 | the same block's command |
| `test-lifecycle/SKILL.md` | 107 | the label table's example |
| `test-lifecycle/SKILL.md` | 202 | "plus `ctest -R ...`" |

Two shapes are in play, and both become `-L`:

- a plain per-model run → `-L "^model-<id>$"`
- a per-model run that also pulls a family target
  (`-R "<model_type>|<family>_tool_framing"`) → the two are different kinds of
  selector, so spell it as two filters:
  `-L "^model-<id>$"` for the row and a separate `-R "<family>_tool_framing"`
  for the family target. Do not try to fuse them into one `-L`.

Add one paragraph (once, in `ingesting-a-model`, and a one-line pointer from the
other two files) stating:

- the label is the **sanitised** id: `.` becomes `_`, so `qwen3.5-9b` is
  `^model-qwen3_5-9b$` and `kimi-k3.1-pro` is `^model-kimi-k3_1-pro$`;
- the anchors are load-bearing, because six ids are a prefix of another id
  (`kimi-k3` / `kimi-k3.1-pro`, `minimax-m3` / `minimax-m3.1-flash`,
  `deepseek-v4.1-flash` / `deepseek-v4.1-flash-1017`,
  `nemotron-3.5-lightning-30b-a3b` / `…-a3b-nvfp4`, `inkling` / `inkling-2-*`,
  and `qwen3.5-` / `qwen3.6-` / `qwen3.8-`). Measured: without the trailing `$`
  the `kimi-k3` filter selects 23 tests instead of 13 (13 + 13, minus the 3
  targets where the two rows' labels overlap, since `-L` does not select a test
  twice);

  **Write that sentence in prose, not as a command.** The guard in Step 1
  forbids *any* unanchored `-L "model-…"` anywhere in these three docs, so a
  copy-pasteable "bad" example would fail the very test that documents the rule.
  Name the ids and the count, never the literal flag-plus-label;
- a target shared by two rows carries both labels, so a shared target can run
  twice when two rows are swept together and that is expected, not a duplicate
  registration;
- `--print-model-targets <model_type>` lists what a row claims, when the count
  matters more than the run.

Also add to `ingesting-a-model` the one-line note that `--plan` (Task 4) is the
cheap preflight and `-L` is the verification command, so the two are not
confused: one never reads weights, the other runs them.

- [x] **Step 7: Run the guards**

```bash
ctest --test-dir build/linux-debug -R "test_ctest_labels_guard|test_manifest_sync|test_model_suite_guard" --output-on-failure
```
Expected: PASS.

- [x] **Step 8: Commit**

```bash
git add tools/gen_model_manifest.py tests/CMakeLists.txt \
        tests/test_ctest_labels_guard.cpp .opencode/skills docs/MODELS.md
git commit -m "feat: give every target a model-<id> label so the documented per-model ctest command works"
```

Note `cmake/LsxTestHelpers.cmake` is deliberately not in this commit: the
generator stopped using its `LABEL` argument rather than changing its type, and
the helper's own comment already prescribes that ("omit when the grouped label
list owns it").

---

### Task 10: the post-write scan does not re-read the tree

Removes the second full read of the artifact. The first draft of this task put
the ledger in `lsxstorage` and the hashing stream in `lsxcommon`; **that cannot
link**, and the plan must say why before it says how:

- `Sha256` lives in `libs/lsxstorage/src/sha256.h`, which is listed `PRIVATE` in
  `libs/lsxstorage/CMakeLists.txt:41`. `lsxcommon` cannot include it, and
  `lsxcommon` is what owns `schema.cpp` (the only Arrow writer).
- `FileFacts`, `SchemaShape` and `ClassifyShape` are inside an anonymous
  namespace in `verify.cpp` (opened at line 46, closed at 396). The scan's
  `Item` struct is local to one function. None of them can be a ledger payload
  from another TU.

So the ledger is **fully inside `lsxstorage`**, where the sha256 implementation
and the scan already live, and `lsxcommon` only makes one call through a small
public header. This keeps the dependency direction (`lsxcommon` → `lsxstorage`,
which already holds) and needs no header in `src/` to become public.

**Files:**
- Create: `libs/lsxstorage/include/lsxstorage/write_ledger.h`
- Create: `libs/lsxstorage/src/write_ledger.cpp`
- Modify: `libs/lsxstorage/CMakeLists.txt` (add the .cpp)
- Modify: `libs/lsxcommon/src/schema.cpp` (hashing stream + one `Record` call)
- Modify: `libs/lsxstorage/src/verify.cpp` (ledger consultation + counter)
- Modify: `libs/lsxstorage/include/lsxstorage/artifact.h` (two-arg overload + counter)
- Modify: `apps/lsxforge/src/main.cpp` (pass the ledger)
- Test: `tests/test_storage_verify.cpp`

**Interfaces:**
- Produces in `lsxstorage/write_ledger.h`:

```cpp
namespace lsx::storage {

// What the writer recorded when it committed a file. The digest is the SHA-256
// of the bytes that were written; `mtime` is taken AFTER the rename, so a later
// touch invalidates the entry.
struct LedgerEntry {
    std::array<uint8_t, 32> digest{};
    int64_t bytes = 0;
    int64_t mtime = 0;
};

// Process-wide record of files THIS process wrote, used by ScanArtifactTree to
// skip re-reading them. Not a cache across runs: a new process starts empty and
// re-reads, which is what `--verify` is for.
class WriteLedger {
public:
    // Hashing happens in the caller (schema.cpp wraps the stream); this only
    // stores the result once the rename succeeded.
    void Record(const std::filesystem::path &path, const LedgerEntry &entry);
    std::optional<LedgerEntry> Lookup(const std::filesystem::path &path) const;
    void Clear();
    std::size_t Size() const;
};

WriteLedger &ProcessWriteLedger();

} // namespace lsx::storage
```

- Produces in `artifact.h`: `ScanReport ScanArtifactTree(const fs::path &, const WriteLedger *ledger);`
  and `int64_t ScanReport::files_from_ledger = 0;`.
- `schema.cpp` needs only `Hasher` for the stream. **Do not expose `Sha256`**:
  give `write_ledger.h` a tiny sink instead —

```cpp
// Appends written bytes to a digest. Kept in the public header so schema.cpp can
// hash without including src/sha256.h (which is PRIVATE to lsxstorage).
class LedgerHasher {
public:
    LedgerHasher();
    ~LedgerHasher();
    LedgerHasher(const LedgerHasher &) = delete;
    LedgerHasher &operator=(const LedgerHasher &) = delete;
    void Update(const void *data, std::size_t len);
    std::array<uint8_t, 32> Final();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
```

- [x] **Step 1: Write the failing test**

The existing `test_storage_verify.cpp` helpers are `TempDir` + `WritePinnedArrow`
(there is no `MakeTreeWithOneArrow`/`ReadAll`/`WriteAll`); use those.

```cpp
TEST_CASE("scan: a file this process wrote is not re-read",
          "[storage_verify]")
{
    // finish() re-reads and re-hashes the whole tree it just wrote. On Ergo that
    // is 586 GB read twice (584 GiB source + 586 GB artifact).
    TempDir d;
    const auto f = d.path() / "pinned" / "layer_0.arrow";
    fs::create_directories(f.parent_path());
    WritePinnedArrow(f, {{"model.layers.0.mlp.up_proj.weight", "BF16"}});

    WriteLedger ledger;
    ledger.Clear();

    // The write path's own contract: hash what was written, record after the
    // rename. Stand it up here without a converter.
    LedgerHasher h;
    const auto bytes = ReadFileBytes(f);   // add this 6-line helper to the file
    h.Update(bytes.data(), bytes.size());
    LedgerEntry e;
    e.digest = h.Final();
    e.bytes = static_cast<int64_t>(bytes.size());
    e.mtime = static_cast<int64_t>(fs::last_write_time(f).time_since_epoch().count());
    ledger.Record(f, e);

    const auto via = ScanArtifactTree(d.path(), &ledger);
    const auto without = ScanArtifactTree(d.path(), nullptr);
    CHECK(via.files_from_ledger >= 1);
    CHECK(without.files_from_ledger == 0);
    CHECK(via.ok == without.ok);
    CHECK(via.mask == without.mask);   // the ledger must not change the verdict

    // A later touch must invalidate the entry: same size, different mtime.
    fs::last_write_time(f, fs::file_time_type::clock::now() + std::chrono::hours(1));
    CHECK(ScanArtifactTree(d.path(), &ledger).files_from_ledger == 0);
}

TEST_CASE("scan: a stale ledger entry never hides a changed file",
          "[storage_verify]")
{
    TempDir d;
    const auto f = d.path() / "pinned" / "layer_0.arrow";
    fs::create_directories(f.parent_path());
    WritePinnedArrow(f, {{"model.layers.0.mlp.up_proj.weight", "BF16"}});

    WriteLedger ledger;
    LedgerEntry e;
    e.bytes = static_cast<int64_t>(fs::file_size(f));
    e.mtime = static_cast<int64_t>(fs::last_write_time(f).time_since_epoch().count());
    e.digest.fill(0xAB);            // deliberately WRONG
    ledger.Record(f, e);

    // Size and mtime match, so the entry is used — and the wrong digest must
    // surface exactly as a fresh read's would, not be swallowed.
    const auto scanned = ScanArtifactTree(d.path(), &ledger);
    const auto fresh = ScanArtifactTree(d.path(), nullptr);
    REQUIRE(scanned.planes.size() == fresh.planes.size());
    CHECK(scanned.planes.front().sha256 != e.digest);
}
```

- [x] **Step 2: Run to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_storage_verify --output-on-failure`
Expected: FAIL — `WriteLedger`, `LedgerHasher`, `files_from_ledger` and the
two-argument `ScanArtifactTree` do not exist.

- [x] **Step 3: Implement the ledger**

`write_ledger.cpp`: a `std::mutex` + `std::unordered_map<std::string, LedgerEntry>`
keyed by `fs::weakly_canonical(path)`. `LedgerHasher` wraps `Sha256` from
`src/sha256.h` (same library, so the PRIVATE include is legal here).
`Lookup` hashes nothing — it only returns the entry; the mtime check lives in
`verify.cpp`, which is the only place that knows the file it just stat'ed.

- [x] **Step 4: Hash on the write path**

In `schema.cpp`, wrap the `FileOutputStream` in an `arrow::io::OutputStream`
decorator that hashes every `Write()` into a `LedgerHasher` and counts bytes.
After the successful rename, call

```cpp
    lsx::storage::LedgerEntry e;
    e.digest = hasher.Final();
    e.bytes = written;
    e.mtime = static_cast<int64_t>(
        std::filesystem::last_write_time(final_path).time_since_epoch().count());
    lsx::storage::ProcessWriteLedger().Record(final_path, e);
```

Keep the temp-file-and-rename contract exactly as it is. `WriteBatch` and
`WriteExpertArrow` both funnel through `WriteRecordBatchToFile`
(`converter.cpp:727-733`), so every converter is covered by the one change.
`lsxcommon/CMakeLists.txt` already links `lsxstorage` PUBLIC, so this needs no
build change on that side.

- [x] **Step 5: Teach the scan to consult the ledger**

Add the `ledger` parameter and `from_ledger` counter. In phase 2's `work`
lambda, immediately after the successful `fs::file_size`, try the ledger and
`return` early when it hits — **including the classification**. That requires
the ledger entry to carry what `ReadFileFactsFromBuffer` would have produced, so
extend `LedgerEntry` in this step with the facts the writer already knows:

```cpp
struct LedgerFacts {
    int num_rows = 0;
    bool has_dtype_column = false;
    std::vector<std::string> dtypes;   // the writer's own batch, not a re-read
    std::vector<std::string> names;
};
```

`Record` takes an optional `LedgerFacts*`; `verify.cpp` maps it onto the same
`role`/`mask` computation the buffer path uses (extract that computation into one
function taking `(shape, dtypes, names, num_rows)` so both callers share it
instead of the ledger path reimplementing the codec rule).

Because `SchemaShape` is anonymous-namespace in `verify.cpp`, the ledger stores
only plain data (`dtypes`, `names`, `num_rows`) and `verify.cpp` re-derives the
shape with its own `ClassifyShape` — no type crosses the TU boundary.

- [x] **Step 6: Pass the ledger from `finish`, and count**

`main.cpp:590`: `ScanArtifactTree(output_path, &lsx::storage::ProcessWriteLedger())`,
and log `files_from_ledger` beside `threads_used` so a scan that silently read
nothing is visible.

- [x] **Step 7: Run the tests**

```bash
ctest --test-dir build/linux-debug -R "test_storage_verify|test_storage_artifact_writer" --output-on-failure
```
Expected: PASS. `test_storage_artifact_writer` matters because it owns the
`WriteRecordBatchToFile` contract the stream decorator now sits inside.

- [ ] **Step 8: Measure it against a real conversion** — **NOT RUN (operator
  directive 2026-12-03: no model conversions on this host unless the artifact
  already exists, and a scan of a pre-existing tree cannot show the effect either,
  because a new process starts with an empty ledger by design).** The ledger's
  effect is proved by counters instead: `test_storage_verify` asserts
  `files_from_ledger` and that the digest/verdict equal a fresh read's, including
  through the real `WriteRecordBatchToFile`. The commit says so.

```bash
B=build/linux-release-znver4-aocc/apps/lsxforge/lsxforge
/usr/bin/time -v $B --input /mnt/fast_storage/lsx_model/Amazon-FMR/Ergo \
    --codec-profile nvfp4 --force 2>&1 | grep -E "files_from_ledger|Elapsed"
```
Record the before/after wall time in the commit message. Ergo is 584 GiB source
and 586 GB artifact; the post-write scan should now report a non-zero
`files_from_ledger` and the total should drop by roughly the scan's share.

Ergo has **no manifest row on this branch** (Task 11 reports it as a FAIL until
`feat/ergo-1-0-ingest` lands), so `--codec-profile` will refuse it. Measure on
any converted tree with `--repack_experts` instead, and name the model in the
commit. Do not fake the number.

- [x] **Step 9: Commit**

```bash
git add libs/lsxstorage/include/lsxstorage/write_ledger.h libs/lsxstorage/src/write_ledger.cpp libs/lsxstorage/CMakeLists.txt libs/lsxcommon/src/schema.cpp libs/lsxstorage/src/verify.cpp libs/lsxstorage/include/lsxstorage/artifact.h apps/lsxforge/src/main.cpp tests/test_storage_verify.cpp
git commit -m "perf: hash artifact bytes on the write path so the post-write scan does not re-read the tree"
```

---

### Task 11: the store check fails on contradictions, warns on absences

Today it is red for a missing row and green for nine empty models.

**Files:**
- Modify: `tools/gen_model_manifest.py` (`store_drift`, `check_store`,
  `store_check_selftest`, `--check-store-source`)
- Modify: `tests/test_manifest_sync.cpp` (the artifact-absent case)
- Test: `tools/gen_model_manifest.py --store-self-test`

**Interfaces:**
- Consumes: manifests, `LSX_ARTIFACT_ROOT`, `LSX_SOURCE_ROOT`.
- Produces: `StoreReport { fails, warns, empties, seen }`; exit 1 on any fail,
  exit 4 when no root is configured.

- [x] **Step 1: Write the failing test**

`store_check_selftest` today builds its base row from `models/RecursiveSI/flint.json`
and its `observe()` returns a single bool from `store_drift`. The three-way
report replaces that. Rewrite the self-test body to:

```python
        def observe(rows=None):
            return check_store_rows(rows or [m], store, source_store)

        # Contradictions fail; absences warn. A check that only rejects one
        # direction has not been shown to be honest about the other.
        mk("SelftestOrg", "SelftestModel", "nvfp4")             # declared
        cases.append(("declared", observe().fails, []))
        mk("OtherOrg", "OtherModel", "nvfp4")                   # undeclared tree
        cases.append(("undeclared_tree_fails", observe().fails,
                      ["OtherOrg/OtherModel/nvfp4"]))
        # A row claiming built with neither source nor artifact is a lie.
        cases.append(("built_with_nothing_fails",
                      [r for r in observe(rows=[built_row_without_tree]).fails
                       if r.startswith("built_with_nothing:")], ["..."]))
        # A row whose artifact was reclaimed is only a warning.
        cases.append(("reclaimed_warns",
                      len(observe(rows=[built_row_reclaimed]).warns), 1))
        # A source dir with no *.safetensors is named, not silently accepted.
        cases.append(("empty_source_is_named",
                      observe().empties, ["SelftestEmpty"]))
```

The two synthetic rows come from the same base row already loaded in the
function, adapted with `dataclasses.replace` (that is how the existing cases do
it):

```python
        built_row_without_tree = dataclasses.replace(
            m, model_type="built_with_nothing", vault_org="NoOrg",
            vault_dir="NoSuchModel")
        # `profiles` is what `built` is read from; give it one built entry.
        built_row_without_tree.profiles = {"nvfp4": dataclasses.replace(
            m.profiles["nvfp4"], status="built")}
        built_row_reclaimed = dataclasses.replace(
            built_row_without_tree, model_type="reclaimed",
            vault_org="SelftestOrg", vault_dir="SelftestModel")
```

and `source_store` is a second `TemporaryDirectory` beside `store`, so the
source half is exercised without the real vault.

- [x] **Step 2: Run to verify it fails**

```bash
python3 tools/gen_model_manifest.py --store-self-test --root .
```
Expected: FAIL — `check_store_rows` / `StoreReport` do not exist; `observe()`
returns a bool.

- [x] **Step 3: Implement the three-way report**

Rewrite `store_drift`/`check_store` around:

```python
@dataclass
class StoreReport:
    fails: list[str] = field(default_factory=list)    # contradictions: exit 1
    warns: list[str] = field(default_factory=list)    # legal absences: exit 0
    empties: list[str] = field(default_factory=list)  # source dirs with no weights
    seen: int = 0                                     # artifact dirs actually read


def check_store_rows(manifests, artifact_root: Path,
                     source_root: Path | None) -> StoreReport:
    """The three-way report. Pure: takes roots, returns buckets, prints nothing."""
```

Conditions, exactly as the spec §6.5 table:

| condition | bucket |
|---|---|
| artifact dir with `artifact.fb`, no row describes it | `fails` |
| source dir with `*.safetensors`, no row describes it | `fails` |
| row `built` + gates passed, no source **and** no artifact | `fails` |
| row `built`, artifact absent (reclaimed) | `warns` |
| row's source dir present but holds no `*.safetensors` | `empties` |
| declared profile, no directory on disk | `warns` |

Keep `store_drift` as a thin wrapper (`return check_store_rows(...).fails,
.seen`) so the existing callers and the old self-test cases keep working while
the new cases are added. `check_store` becomes a printer over `StoreReport`;
`seen == 0` stays a failure ("this check proves nothing"), and exit 4 when the
root is unset.

`source_root` is `None` for `--check-store` when `LSX_SOURCE_ROOT` is unset: in
that case the source conditions are skipped and the report says so, rather than
silently passing. Add `--check-store-source` that runs only the source half, for
a CI job without an artifact store mounted.

The "artifact absent" test must be a **directory probe**, not a profile-status
read: the row's `profiles` says what SHOULD exist. `built` + `artifact.fb`
missing + source dir missing = an unfalsifiable claim (FAIL); `built` +
`artifact.fb` missing + source dir present = reclaimed (WARN). That is the whole
distinction, and it needs `source_root` to exist to be decidable — which is why
`source_root is None` cannot silently pass the FAIL case.

- [x] **Step 4: Run the self-test and the real check**

```bash
python3 tools/gen_model_manifest.py --store-self-test --root .
LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact \
LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model \
python3 tools/gen_model_manifest.py --check-store --root .
```
Expected: the self-test passes. The real run prints, in this order: the FAIL
lines, the WARN line, then the nine EMPTY names. Measured on this host
(2026-12-03):

- **FAIL**: `Amazon-FMR/Ergo/nvfp4` (586 GB, no row on this branch) and three
  source dirs with no row — `Amazon-FMR/Ergo`,
  `JetBrains/Mellum2.1-12B-A2.5B-Instruct` (22.6 GiB, 5 shards),
  `baidu/ERNIE-5.5-Flash-Base-BF16` (533.6 GiB, 128 shards).
- **WARN**: `deepseek-v4-pro-0813` (the only one of 15 `built` profiles whose
  artifact directory is absent).
- **EMPTY**: `minimax-m3`, `flint`, `mimo-v2.6-flash-rl`, `ling`,
  `mistral-large-4-1t`, `kimi-k3`, `beam`, `step-5-preview`, `glm-5.2`.

So this run is expected to be **red until the Ergo row lands**, and it now also
names two large downloads nobody catalogued. Landing
`feat/ergo-1-0-ingest` fixes the first FAIL; the other two source dirs are a
decision for the operator (manifest them, or delete the downloads), not a bug in
the check. Do not silence them to make the suite green — that is the failure mode
this task exists to end.

- [x] **Step 5: Update `test_manifest_sync`'s artifact-absent case**

The C++ case at `tests/test_manifest_sync.cpp:325-360` asserts that a row
without a stored artifact still names the path where it *would* be. That stays.
Add a case asserting the generator's `built`+absent classification is a WARN, so
the C++ and Python views cannot drift.

- [x] **Step 6: Commit**

```bash
git add tools/gen_model_manifest.py tests/test_manifest_sync.cpp
git commit -m "feat: check-store fails on contradictions and reports absences instead of hiding them"
```

---

## Self-Review

**Spec coverage:** §6.1 → Task 4; §6.1.1 → Task 3; §6.1.2 → Task 4 step 5;
§6.1.3 → Task 5; §6.1.4 → Task 1; §6.1.5 → Task 4 (accepted gap, tested by the
`source-class` cases only); §6.2.1 → Task 6; §6.2.2 → Task 7; §6.2.3 → Task 8;
§6.3 → Task 9; §6.4 → Task 10; §6.5 → Task 11; §6.6 → Task 2.

**Type consistency:** `ModelRow::forge_flag` (Task 2) is consumed by Task 3's
`ModelIdentity` extension and Task 4's preflight; `source_class_type`/
`source_class_arch` are the same names in the generator, the header, the
identity struct and `PreflightRequest::declared_type`/`declared_arch`.
`ArtifactEstimate`/`EstimateArtifactBytes`/`DecideSpace` (Task 5) are used only by
Task 4's `preflight.cpp`; the estimate is keyed by `(profile, keeps_fp8)` and has
**no** dense/MoE dimension, because the measured ratios overlap across those
classes. `files_from_ledger` is the same field in `ScanReport`, the tests and the
log line.

**Review Focus → owners:** missing shard → Task 4 step 1 case 2; regex/parent
ids → Task 9 step 1 case 2 and step 5; existing `artifact.fb` → Task 4 step 1
case 3; stale ledger entry → Task 10 step 1 case 2; unfalsifiable `built` row →
Task 11 step 1.

**Checks that were designed and then rejected by measurement** (recorded so a
later reader does not re-invent them):

- A static "tokenizer before first write" scan. Falsely flags 29 of 31 files
  (helper definitions above the converter) and misses `glm_moe_convert`, which
  writes through helpers. Replaced by a shared helper at the call site plus an
  end-to-end assertion.
- A ratio table keyed by dense/MoE. The measured ratios overlap across the two
  classes (dense nvfp4 0.262–0.593, MoE 0.279–0.579), so any per-class number
  under-books part of its own class. Replaced by one worst-observed ratio per
  profile, plus a measured-tree escape hatch.
- A 50-arm `forge_flag` → `Flags` mapping in `test_lsxforge_cli`. That is a second
  copy of the dispatcher table, which is the defect Task 1 removes. Replaced by a
  generator check against the binary's declared flags plus Task 1's
  table-derived `any_action` guard.

**Open choices left to the implementer, deliberately:** the exact wording of
the refusal messages; whether the plan prints a per-shard table beyond 8
shards; how to classify a profile whose ratio table row has been superseded by a
newer measurement; how the plan reports source and target on different
filesystems.

---

## Outcome (2026-12-03)

All eleven tasks are implemented, verified and committed on `feat/ingest-preflight`
(`bf5505fb..HEAD`). Two steps are deliberately open and say why inline: Task 7
Step 6 and Task 10 Step 8 both wanted a run against real weights, and the operator
directed that no model be converted on this host. Everything either step would
have proved is proved by a host-only test on the same code path (the converter
tree-left-behind case, and the ledger's `files_from_ledger` counters), and both
commits name what was not measured.

**Deviations from this plan, each with its measurement** (all recorded in
`.superpowers/sdd/2026-12-03-ingestion-preflight/progress.md`):

1. **No `PreflightRequest::plan_only`** — the checks are identical in both modes,
   so the field would be a declaration nothing reads.
2. **No `PreflightRequest::profile` input** — the plan's own output field derives
   from `codec`, so a caller cannot label one profile while checking another. The
   `generic` field was likewise removed after review: it was set by `main.cpp` and
   read by nothing.
3. **Two refusal codes added**: `shard-header-unreadable` (a present-but-corrupt
   shard is not "declared absent") and `source-has-no-shards` (an empty source is
   not an absent shard either).
4. **A third severity, `kNote`**: a stray shard is a note, not a warning, because
   inkling's three rows ship `mtp.safetensors` on purpose and a warning that fires
   on every legitimate plan trains operators to ignore warnings.
5. **The space appeal number has two sources.** The design names the row's
   `artifact.tree_bytes`; the first implementation measured only the tree at the
   target, which is 0 on a FIRST conversion and refused nemotron-ultra (recorded
   291 GiB) against a 650 GiB estimate on a 580 GiB filesystem. The registry now
   emits `kProfileTrees`, the target still wins when it holds an artifact (fresher;
   `I3`), and `--force` waives a shortfall with a `space-forced` warning.
6. **`measured_tree` is not a `--plan` check either** — same rule as geometry: the
   plan answers "right class and will it fit", the converter answers "right size".
7. **Task 5's `DecideSpace` signature is unchanged**, but its second argument now
   comes from `RecordedTreeBytes` as well as from `TreeBytes(target)`.
8. **Task 9 does not modify `cmake/LsxTestHelpers.cmake`**, as planned: the
   generator drops the helper's one-value `LABEL` and emits its own quoted
   `LABELS "<cat>;model-…"` call. `cmake_parse_arguments` splits on `;` before
   one-value parsing, so a label list cannot be passed through it.
9. **Task 11's self-test snippet used `dataclasses.replace` on a profile entry**,
   which is a dict — `dict(m.profiles[...], status="built")` is what works. A
   `not-built` profile with no directory is silent (43 of 58 declared profiles are
   not built), and the "empty source" probe is recursive (cosmos-edge keeps its
   shards under `transformer/` and `vision_encoder/`).

**Store guard, third pass (2026-12-03).** `test_manifest_store_guard` was red on
any host holding drift nobody had decided about, so an unrelated ingestion
inherited four failures. The check keeps failing an UNDECLARED contradiction and
gains a declaration file, `tools/store_drift.json`: a known contradiction is listed
with a reason and an owner, printed as `WAIVED` on every run. Both directions are
enforced - a waiver whose path the registry now describes is a FAIL (`stale`), so
landing the fix forces the entry out, and `built_with_nothing` cannot be waived at
all because it is a registry defect rather than an undecided download. A waiver
absent from the current host is a `NOTE`, not a pass and not a failure: a clean CI
checkout has no drift to waive. `--check-store-source` no longer judges the
artifact half (measured: it produced 15 bogus `built_with_nothing` failures).

**Review follow-ups (2026-12-03, second pass).** A read-only code review found six
Important issues; all six are closed in the same branch: the space appeal above;
`--plan` refusing the deepseek rows' own `forge_flag` (the message now says what
the repack path does and what to run instead, and the row's `notes` record that
its conversion is two stages); `--input <model_type>` (now resolved through the
registry to the checkpoint, instead of "not a model in the manifest"); spec §6.6
part 2 (the generator now requires every `forge_flag` to reach a selector, emits
it as a `ModelRow` column, and `--validate-forge-flags` lets a test prove the
check is live); the six untested issue codes (each now has a case, and the space
gate is driven through `PreflightEnv` so all four outcomes are exercised); and
this file's entry in `docs/OPEN_TASKS.md` (`I4`).

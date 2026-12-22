# TOOLSelfCheck Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a unified, model-neutral TOOLSelfCheck standard with three strict tool-use cases, prove it on `mistralai/NemoChonk-Nano-95B-A7B-Preview` NVFP4 at `FastMathMode::kOff` with three deterministic runs per case, and make it a required lifecycle gate for every generative model, replacing the legacy single `get_weather` implementation.

**Architecture:** A protocol-defined prompt set (`tools/tool_prompts.json`) defines three similar tool schemas, the three prompts and the exact expected call/arguments. A tokenizer-only capture (`tools/tool_capture.py`) writes a per-model golden with framed `input_ids`; expected values come from the TOOL contract, not from a source-model forward pass. A host-only C++ harness (`tool_selfcheck.{h,cpp}`) runs the three cases through `IModel::BuildConversationInputIds` / `Infer` / `ParseToolCalls`, validates exact tool names and JSON argument types, and closes the tool-result loop through the model's own conversation bridge. The real-model target is the shared parity driver (`test_parity_gate.cpp`, `KIND tool`), registered as `test_mistral_moe_nano_tool_selfcheck`. The legacy `tool_roundtrip` hook is deleted; every generative row declares `stages.tool`.

**Tech Stack:** C++20, simdjson, Catch2, CMake/CTest, Python 3 (tokenizer/mistral-common capture), lsxcommon model-neutral `IModel` surface.

**Spec:** `docs/superpowers/specs/2026-12-22-tool-selfcheck-design.md`.

## Global Constraints

- TDD is mandatory: write the failing test, run it red, implement the minimum, run it green.
- One GPU workload at a time; real-weight gates run from the Release/AOCC tree.
- `FastMathMode::kOff` for the gate; three deterministic runs per case (floored at 3).
- TOOL-TEST-01 requires exactly one call to `get_weather_alerts` with exactly `{"city":"Paris"}`.
- TOOL-TEST-02 requires exactly one call to `get_hourly_forecast` with exactly `{"city":"Paris","hours":12,"units":"metric"}`, where `hours` is a JSON integer, not a string or float.
- TOOL-TEST-03 feeds a tool result back through `BuildConversationInputIds` and requires no further tool call, a non-empty final answer, and EOS termination.
- The standard is model-neutral and must not include a family header or borrow a family fixture.
- Logging goes through `lsxcommon::log` / spdlog only; `absl::StrFormat` uses printf-style specifiers.

## Review Focus

- Malformed or non-object `arguments_json` (for example `"Paris"`, `[]`, empty string) must fail with a named diff, not crash or pass.
- Extra/missing argument keys, a string `hours`, a float `12.0`, or a second tool call must all fail TOOL-TEST-01/02.
- A model that repeats a tool call after the tool result must fail TOOL-TEST-03 even if it also emits text.
- A model that never emits EOS after the tool result, or emits only whitespace, must fail TOOL-TEST-03.
- Any nondeterminism across the three runs (tokens, calls, or final text) must fail the case.
- A missing golden or missing artifact must SKIP (exit 4), never read as a pass.

---

### Task 1: TOOL contract and capture tool

**Files:**
- Create: `tools/tool_prompts.json`
- Create: `tools/tool_capture.py`
- Test: `tools/tool_capture.py --selftest`

**Interfaces:**
- Produces: `tools/tool_prompts.json` with `format: logestix-tool-prompts`, a `tools` array (three `ToolSpec` objects) and a `prompts` array (three cases with `id`, `kind`, `body`, `expected_name`, `expected_arguments`, optional `tool_result`, `max_new_tokens`).
- Produces: `tool_capture.py --selftest` validating the contract; `tool_capture.py --model <dir> --type <model_type> --out <file>` writing `logestix-tool-golden`.

- [ ] **Step 1: Write the prompt set** with the exact three tools and cases. Tools share `city` and `units`; `get_hourly_forecast` adds `hours`. `units` is optional (so TOOL-TEST-01 expects only `city`); `hours` is required for the hourly tool.
- [ ] **Step 2: Write `tool_capture.py --selftest`** asserting ids `TOOL-TEST-01..03`, tool names, shared fields, expected names/argument types, and a JSON-object `tool_result` for case 3.
- [ ] **Step 3: Run `python3 tools/tool_capture.py --selftest`** and confirm it passes.
- [ ] **Step 4: Add the capture path** (generic HF `apply_chat_template(..., tools=...)`; a Mistral-common path for `tekken.json` v15) writing `format: logestix-tool-golden`, `version: 1`, `model_type`, `source`, `runtime`, `tools`, and `prompts` with `input_ids`, `expected_name`, `expected_arguments`, `tool_result`, `max_new_tokens`, `raw: ""`.
- [ ] **Step 5: Capture the NemoChonk golden** to `tests/fixtures/tool/mistral-5-nano-95b.json` with `PYTHONPATH=/mnt/fast_storage/tmp/pydeps` and `LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model`.

### Task 2: Host harness tests (RED)

**Files:**
- Create: `tests/test_tool_selfcheck.cpp`
- Modify: `tests/CMakeLists.txt` (add `test_tool_selfcheck`, label `fast`)
- Modify: `tools/gen_model_manifest.py` (`_NON_MODEL_TESTS` add `test_tool_selfcheck`)

**Interfaces:**
- Consumes: `lsxcommon::tool` API from Task 3.
- Produces: failing Catch2 tests for parsing, exact argument validation, loop closure, and determinism.

- [ ] **Step 1: Write the tests** covering: valid golden parse; malformed golden rejected; exact TOOL-01/02 argument acceptance; extra/missing keys, wrong tool, string/float `hours`, invalid JSON rejected; fake-model TOOL-03 loop closure (pass), repeated call after tool result (fail), empty/non-EOS final (fail); three-run determinism (pass) and a one-token perturbation (fail).
- [ ] **Step 2: Register the test** in `tests/CMakeLists.txt` with `lsx_add_test(NAME test_tool_selfcheck LINK lsxcommon LABEL fast)` and add it to `_NON_MODEL_TESTS`.
- [ ] **Step 3: Build and run** `cmake --build --preset linux-debug --target test_tool_selfcheck -j 160` then `ctest --test-dir build/linux-debug -R '^test_tool_selfcheck$' --output-on-failure`; expect RED (compile failure because `tool_selfcheck.h` does not exist yet).

### Task 3: Host harness implementation (GREEN)

**Files:**
- Create: `libs/lsxcommon/include/lsxcommon/tool_selfcheck.h`
- Create: `libs/lsxcommon/src/tool_selfcheck.cpp`
- Modify: `libs/lsxcommon/CMakeLists.txt` (add `src/tool_selfcheck.cpp`)

**Interfaces:**
- Produces:
  - `tool::ParseToolGolden` / `tool::LoadToolGoldenFile`
  - `tool::ValidateToolArguments(expected_json, actual_json, diff)`
  - `tool::ValidateToolCall(call, expected_name, expected_arguments_json, diff)`
  - `tool::RunToolSelfCheck(IModel&, const ToolGolden&, decode, runs_override)` returning `ToolResult`.

- [ ] **Step 1: Implement the golden parser** with simdjson; `parameters` is serialized into `ToolSpec::parameters_json`, `expected_arguments` into a compact JSON string. Reject missing/invalid fields.
- [ ] **Step 2: Implement strict argument validation**: exact key set, no duplicates, strings exact, expected integers require an integer JSON type (not double), arrays/objects recursive, and a field-named `diff`.
- [ ] **Step 3: Implement the runner**: per case, `runs = max(3, case.runs)`; compare every generated token stream across runs; for case 3 build the second-turn conversation with the actual parsed call and the golden `tool_result`, require empty parsed calls, non-whitespace final text and `eos_terminated`.
- [ ] **Step 4: Rebuild and run** `test_tool_selfcheck`; expect GREEN.
- [ ] **Step 5: Run the fast guard subset** (`test_logging_guard`, `test_absl_format_guard`, `test_code_naming_guard`) to keep the new TU clean.

### Task 4: Lifecycle wiring and CLI

**Files:**
- Modify: `cmake/LsxTestHelpers.cmake` (`KIND tool`)
- Modify: `tools/gen_model_manifest.py` (`STAGES`, defaults/locks, `PARITY_KINDS`, `OPTIONAL_STAGES`, `PROFILE_GATES`, generated docs tuples, `_NON_MODEL_TESTS`)
- Modify: `tests/test_parity_gate.cpp` (include tool, `KIND tool`, `LSX_TOOL_GOLDEN_DIR`, branch)
- Modify: `tests/test_model_suite_guard.cpp` (`kStageOrder`, skip-code stages, golden stages, provenance scan)
- Modify: `tests/CMakeLists.txt` (`test_mistral_moe_nano_tool_selfcheck`, host test, `tool_capture` selftest, label lists)
- Modify: `apps/lsxbenchmark/src/cli.h`, `cli.cpp`, `main.cpp`
- Modify: `libs/lsxcommon/include/lsxcommon/model_runtime.h`, `libs/lsxcommon/src/model_runtime.cpp`
- Modify: `apps/lsxbenchmark/tests/test_lsxbenchmark_cli.cpp`
- Modify: `models/mistralai/NemoChonk-Nano-95B-A7B-Preview.json`

**Interfaces:**
- Consumes: `tool::RunToolSelfCheck`, `tool::LoadToolGoldenFile`.
- Produces: `test_mistral_moe_nano_tool_selfcheck` registered through the manifest with `form: parity`, `kind: tool`, label `inference`, `SKIP_RETURN_CODE 4`, GPU lock; `lsxbenchmark --tool-selfcheck` with `LSX_TOOL_GOLDEN_DIR`.

- [ ] **Step 1: Write the failing CLI test** for `--tool-selfcheck` and run it red.
- [ ] **Step 2: Add the CLI flag/runtime function** and make the CLI test green.
- [ ] **Step 3: Add `tool` to the generator/guards** as a required lifecycle stage for every generative row, a parity kind, a golden stage, and a profile-gate key. `GENERATIVE_GATES` and the suite guard's `kRequired` include it; the legacy `tool_roundtrip` field and `tests/test_tool_roundtrip.h` are deleted.
- [ ] **Step 4: Extend `test_parity_gate.cpp`** with `LSX_GATE_KIND=tool`, the tool golden dir, the tool branch, and tool-specific `ExplainCases` fields.
- [ ] **Step 5: Wire the NemoChonk manifest**: `stages.tool = ["test_mistral_moe_nano_tool_selfcheck"]`, target override `form: parity, kind: tool`, and `profiles.nvfp4.gates.tool` after the real run. Remove the legacy `tool_roundtrip` field from every manifest; the old single `get_weather` case is gone from `test_selfcheck_driver.cpp`.
- [ ] **Step 6: Add the CMake target** `lsx_add_parity_gate(NAME test_mistral_moe_nano_tool_selfcheck MODEL mistral-5-nano-95b KIND tool)` and the host test/selftest registrations.
- [ ] **Step 7: Regenerate** `python3 tools/gen_model_manifest.py --docs docs/MODELS.md --matrix docs/SELFCHECK_MATRIX.md --root .`, then run `test_manifest_sync`, `test_model_suite_guard`, `test_ctest_labels_guard`, `test_model_report_guard`.

### Task 5: Real-weight validation and report

**Files:**
- Modify: `docs/model-reports/2026-12-17-NemoChonk-Nano-95B-A7B-Preview.md`
- Modify: `models/mistralai/NemoChonk-Nano-95B-A7B-Preview.json` (gate result, notes)
- Modify: `docs/MODELS.md`, `docs/SELFCHECK_MATRIX.md` (generated)

- [ ] **Step 1: Build the Release/AOCC target** and run `ctest --test-dir build/linux-release-znver4-aocc -R '^test_mistral_moe_nano_tool_selfcheck$' -j 1 --output-on-failure`.
- [ ] **Step 2: Confirm the three cases** each run 3 times at `kOff`, are deterministic, and meet the exact call/argument contract; inspect the log for `TOOL-TEST-01..03`.
- [ ] **Step 3: Record the result** in the manifest (`gates.tool` with `result: pass`, `cases: 3/3`, `deterministic: true`, date) and update the report's verdict, gate table, evidence, and the replacement of the old `get_weather` hook.
- [ ] **Step 4: Run the model row and fast suite**: `ctest --test-dir build/linux-release-znver4-aocc -L '^model-mistral-5-nano-95b$' -j 1 --output-on-failure` and `ctest --preset linux-debug -j 24 --output-on-failure`.

### Task 6: Documentation of the standard

**Files:**
- Create: `docs/TOOL_SELFCHECK_FINDINGS.md`
- Create: `.opencode/skills/tool-selfcheck/SKILL.md`
- Modify: `AGENTS.md` (lifecycle gate list and skill map)
- Modify: `.opencode/skills/ingesting-a-model/SKILL.md` (stage 8 TOOL row)

- [ ] **Step 1: Document the criterion, golden schema, capture, wiring, CLI, and the required status** (every generative row declares the stage; rows without a checkpoint/tokenizer declare `golden_debt.tool`).
- [ ] **Step 2: Run `python3 tools/tool_capture.py --selftest` and `git diff --check`**.

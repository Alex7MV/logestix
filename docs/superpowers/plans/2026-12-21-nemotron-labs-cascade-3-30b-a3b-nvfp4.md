# Nemotron-Labs-Cascade-3-30B-A3B NVFP4 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Repository rule: no subagents.

**Goal:** Ingest `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` as a distinct `nemotron_h` sibling with an NVFP4 artifact, native Cascade framing/tool calls, tokenizer-faithful BOS handling, all lifecycle gates, a seeded perf row and a canonical model report.

**Architecture:** Reuse the existing Nemotron-3.5 hybrid loader, expert cache and CUDA generation contour because the measured geometry is identical. Add a new manifest row, frozen passport, thin model leaf, converter options, and a Cascade-specific conversation renderer; generalise only the shared seams the new checkpoint actually needs (`hybrid_override_pattern`, generation EOS set, tokenizer post-processor BOS).

**Tech Stack:** C++20, CUDA 13.5/Blackwell sm_120, CMake presets, Catch2, Arrow IPC, simdjson, abseil, Python capture tools, NVFP4 through the model-neutral `lsx_nvfp4` layer.

**Spec:** Stage-0 measurements recorded in this conversation and `docs/superpowers/specs/2026-10-06-nemotron-3.5-lightning-nvfp4-ingestion-design.md` (shared hybrid contour); source checkpoint `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`.

## Global Constraints

- Work only on branch `feat/nemotron-labs-cascade-3-30b-a3b-nvfp4`; commit only when explicitly requested by the operator (the task says "делай в отдельной ветке", not "commit").
- Only this model. Do not run or repair other models' lifecycle tasks.
- TDD for every production change: write the test, watch it fail for the expected reason, implement minimally, watch it pass.
- Source store is read-only: `/mnt/fast_storage/lsx_model`; artifacts go to `/mnt/fast_storage/lsx_artifact/<org>/<model>/nvfp4` via `LSX_ARTIFACT_ROOT`.
- Temporary files go to `/mnt/fast_storage/tmp`; use the 160 hardware threads for builds/conversion.
- CUDA documentation is the operator-provided export in `/home/alexmv2025/projects/cuda/docs` (override for this session; no MCP available).
- No `std::cout`/`printf` in `libs/` or `apps/`; `absl::StrFormat` uses printf-style conversions.
- No abseil containers in headers reachable from `.cu/.cuh`.
- One GPU workload at a time. Perf runs last, in the Release/AOCC tree.
- `AGENTS.md` wins on naming/lifecycle guards; the skill text is guidance where it conflicts with the current tree.

## Review Focus

- A tokenizer post-processor BOS must be emitted exactly once for raw text and exactly once at the start of a sentinel-split chat frame, never once per text segment.
- `hybrid_override_pattern` must map `M`→mamba, `E`→moe, `*`→attention and reject any other symbol or a length mismatch; it must not silently reuse Lightning's `layers_block_type` assumption.
- Cascade's generation prompt is `<|im_start|>assistant\n<think>` (no newline), and tool results use the `tool` role. A renderer copied from Lightning would silently produce the wrong prompt.
- The full stop set is `[2, 11]`; decoding must stop on either id, not only the first.
- The new row must fail closed on a sibling's converted tree (`model.index.json` model name) and on any geometry drift.

---

### Task 1: Tokenizer post-processor BOS support

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/converter.h` (`TokenizerSpecialPolicy`)
- Modify: `libs/lsxcommon/include/lsxcommon/schema.h` (`TokenizerVocabMeta`)
- Modify: `libs/lsxcommon/include/lsxcommon/tokenizer.h` (`ArrowTokenizerDb`)
- Modify: `libs/lsxcommon/src/schema.cpp`
- Modify: `libs/lsxcommon/src/tokenizer_convert.cpp`
- Modify: `libs/lsxcommon/src/tokenizer.cpp`
- Modify: `tests/test_tokenizer.cpp`
- Modify: `libs/lsxcommon/src/qwen_tool_format.cpp`, `libs/lsxcommon/include/lsxcommon/qwen_tool_format.h` (`AppendQwenChatIds` leading-BOS option)

**Interfaces:**
- Produces: `TokenizerSpecialPolicy::prepend_bos`, `TokenizerVocabMeta::prepend_bos`, `ArrowTokenizerDb::prepend_bos`, and `AppendQwenChatIds(tok, text, out_ids, bool leading_bos = false)`.
- Consumes: nothing from earlier tasks.

- [ ] **Step 1: Write the failing test** — in `tests/test_tokenizer.cpp`, add a case that builds a tokenizer with `policy.pretokenizer = 7; policy.prepend_bos = 1`, loads the arrows, and asserts `db.prepend_bos == 1`, that `arrow_tokenizer_encode(db, "The capital of France is")` starts with `db.bos_id`, and that a second encode of a different string also starts with exactly one BOS. Add a schema metadata round-trip assertion for `prepend_bos`.
- [ ] **Step 2: Run RED** — `cmake --build --preset linux-debug --target test_tokenizer -j 160 && ctest --test-dir build/linux-debug -R '^test_tokenizer$' --output-on-failure`; expect failure because the policy/metadata fields do not exist.
- [ ] **Step 3: Implement minimally** — add the metadata key `prepend_bos` with default 0; thread it through policy → `TokenizerVocabMeta` → schema → loader → `ArrowTokenizerDb`. Wrap the existing encode body as `arrow_tokenizer_encode_impl`; the public `arrow_tokenizer_encode` prepends `db.bos_id` exactly once when `db.prepend_bos` is set, preserving `-2` capacity semantics. Extend `AppendQwenChatIds` with a `leading_bos` parameter that puts one BOS at the front while the per-segment `AppendEncoded` continues to strip the per-segment auto-BOS.
- [ ] **Step 4: Run GREEN** — same command; expect PASS.
- [ ] **Step 5: Commit** — deferred unless the operator asks for commits.

### Task 2: Parse `hybrid_override_pattern` and generation EOS lists

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/nemotron_moe_convert.h`
- Modify: `libs/lsxcommon/src/nemotron_moe_convert.cpp`
- Modify: `tests/test_nemotron_moe_convert.cpp`

**Interfaces:**
- Consumes: `NemotronTopology` from the existing parser.
- Produces: `ParseNemotronConfig` fills `layer_types` from `hybrid_override_pattern` when `layers_block_type` is absent; `ParseNemotronGenerationEosIds(input_dir)` returns the `generation_config.json` list.

- [ ] **Step 1: Write the failing test** — add a synthetic config case with `hybrid_override_pattern: "MEM*"` and 4 layers; assert `layer_types == {"mamba","moe","mamba","attention"}`. Add an invalid pattern case (`"MEX*"`) that must produce a non-empty `error_msg`. Add a generation-EOS case whose `generation_config.json` is `{"eos_token_id":[2,11]}`; assert both ids are returned in order.
- [ ] **Step 2: Run RED** — build `test_nemotron_moe_convert` and run it; expect the parser cases to fail (empty layer types / missing EOS helper).
- [ ] **Step 3: Implement minimally** — parse the pattern (M/E/*, reject others), keep `layers_block_type` as the first choice for existing checkpoints, and add the generation-EOS helper beside the parser.
- [ ] **Step 4: Run GREEN** — same command; PASS.
- [ ] **Step 5: Commit** — deferred.

### Task 3: Cascade passport, converter options and synthetic E2E

**Files:**
- Create: `libs/lsxcommon/src/nemotron_moe_cascade_constants.h`
- Create: `libs/lsxcommon/include/lsxcommon/nemotron_moe_cascade_convert.h`
- Create: `libs/lsxcommon/src/nemotron_moe_cascade_convert.cpp`
- Create: `tests/test_nemotron_moe_cascade_convert.cpp`
- Create: `tests/test_nemotron_moe_cascade_fixture.h`
- Modify: `libs/lsxcommon/include/lsxcommon/nemotron_moe_convert.h`
- Modify: `libs/lsxcommon/src/nemotron_moe_convert.cpp`
- Modify: `tests/test_nemotron_moe_fixture.h` (allow overriding the model name in `WriteNemotronIndex`)
- Modify: `libs/lsxcommon/CMakeLists.txt`, `tests/CMakeLists.txt`, `tests/test_code_naming_guard.cpp`, `tests/test_model_independence_guard.cpp`

**Interfaces:**
- Produces:
  - namespace `lsxcommon::nemotron_cascade::frozen` with `kType = "nemotron-labs-cascade-3-30b-a3b"`, `kModelName = "Nemotron-Labs-Cascade-3-30B-A3B"`, `kEosTokenIds[] = {2,11}`, and the measured geometry/attention indices.
  - `struct NemotronConvertOptions { std::string model_name; int tokenizer_pretokenizer = 7; bool tokenizer_prepend_bos = false; bool eos_from_generation_config = false; const NemotronGeometryExpectation *geometry = nullptr; };`
  - `ConvertNemotronModel(input, output, const NemotronConvertOptions &)` plus a two-argument wrapper preserving existing behaviour.
  - `ConvertNemotronCascadeModel(input, output)`.

- [ ] **Step 1: Write the failing test** — `test_nemotron_moe_cascade_convert` builds a synthetic 3-layer checkpoint whose config uses `hybrid_override_pattern: "ME*"`, calls `ConvertNemotronCascadeModel`, and asserts `model.index.json` contains `"model": "Nemotron-Labs-Cascade-3-30B-A3B"`, `"layer_types": ["mamba","moe","attention"]`, `"eos_token_id": [2, 11]`, and the per-expert files. Also assert the old Lightning converter still writes its own model name (regression).
- [ ] **Step 2: Run RED** — build the new target (expected compile failure: new header/function absent).
- [ ] **Step 3: Implement minimally** — add the passport (no includes of another passport), add converter options with defaults that exactly preserve Lightning, make the converter write the selected model name, tokenizer policy and EOS list, and add the Cascade wrapper. Register files/targets in CMake and add the new naming token `cascade` and passport owner entry.
- [ ] **Step 4: Run GREEN** — `ctest --test-dir build/linux-debug -R 'nemotron.*(cascade.*convert|moe_convert)' --output-on-failure`; PASS.
- [ ] **Step 5: Commit** — deferred.

### Task 4: Cascade loader and frozen-geometry gate

**Files:**
- Create: `libs/lsxcommon/include/lsxcommon/nemotron_moe_cascade_load.h`
- Create: `libs/lsxcommon/src/nemotron_moe_cascade_load.cpp`
- Create: `tests/test_nemotron_moe_cascade_loader.cpp`
- Modify: `libs/lsxcommon/include/lsxcommon/nemotron_moe_load.h` (geometry expectation + overload)
- Modify: `libs/lsxcommon/src/nemotron_moe_load.cpp`
- Modify: `libs/lsxcommon/CMakeLists.txt`, `tests/CMakeLists.txt`

**Interfaces:**
- Produces:
  - `struct NemotronGeometryExpectation` (all scalar gates + layer counts + `const int *attn_layer_idx`).
  - `ValidateNemotronGeometry(idx, expectation, error)`; existing two-argument overload keeps Lightning behaviour.
  - `nemotron_cascade::LoadNemotronCascadeIndex(model_path, idx, error)` and `ValidateNemotronCascadeGeometry(idx, error)`.

- [ ] **Step 1: Write the failing test** — `test_nemotron_moe_cascade_loader` writes a real-geometry index with the Cascade model name and asserts load + geometry pass; a second index with `hidden_size=4096` fails with a `hidden_size` message; a third with the Lightning model name is rejected by the Cascade model-name check. The test must not open the source vault.
- [ ] **Step 2: Run RED** — build target, expect compile failure (Cascade loader absent).
- [ ] **Step 3: Implement minimally** — factor the existing validator into a parameterised expectation, keep the old wrapper, and add Cascade's validator using its own passport.
- [ ] **Step 4: Run GREEN** — run the loader target; PASS.
- [ ] **Step 5: Commit** — deferred.

### Task 5: Cascade model leaf and native conversation/tool codec

**Files:**
- Create: `libs/lsxcommon/src/nemotron_moe_cascade_model.h`
- Create: `libs/lsxcommon/src/nemotron_moe_cascade_model.cpp`
- Create: `tests/test_nemotron_moe_cascade_model.cpp`
- Modify: `libs/lsxcommon/include/lsxcommon/qwen_tool_format.h` (already extended in Task 1)
- Modify: `libs/lsxcommon/CMakeLists.txt`, `tests/CMakeLists.txt`, `tests/test_model_independence_guard.cpp` (consumer row)

**Interfaces:**
- Produces: `lsxcommon::NemotronCascadeModel` (`final : NemotronModelBase`) with `kType`, `Type()`, `Infer()` opening `LsxFastMathScope(EffectiveFastMathMode(cfg_))`, `LoadAndValidateIndex()`, `BuildPromptInputIds`, `BuildConversationInputIds`, `ParseToolCalls`, and `RenderNemotronCascadeConversation(conv, out)`.
- Consumes: Tasks 1–4 (`leading_bos` append, passport, converter, loader).

- [ ] **Step 1: Write the failing test** — in `test_nemotron_moe_cascade_model.cpp`:
  - factory resolves `NemotronCascadeModel::kType`;
  - synthetic convert + Load + Infer produces 2 tokens and a non-empty stream;
  - `Load` rejects the Lightning model name;
  - exact single-prompt frame equals `<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<prompt><|im_end|>\n<|im_start|>assistant\n<think>` (no trailing newline);
  - a tool-result turn starts with `<|im_start|>tool\n`;
  - an assistant tool call renders `<|im_start|>assistant\n<think></think>\n<tool_call>\n<function=…>\n<parameter=…>\n…\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n`;
  - `BuildPromptInputIds` starts with BOS id 1 and contains exactly one BOS for a sentinel-rich frame.
- [ ] **Step 2: Run RED** — build target, expect compile failure (model leaf absent).
- [ ] **Step 3: Implement minimally** — add the leaf; implement the Cascade renderer from `chat_template.jinja` (always-present system turn, tools macro including extra keys, `truncate_history_thinking=false`, `render_tool_as_user=false`, no newline after the final `<think>`, assistant content `<think></think>` normalisation, Jinja-style `tojson` spacing). Use `ParseQwenTokenCalls` for the XML call syntax. Reuse `LoadNemotronWeights`, `RunInferShared`, expert cache and lifecycle from `NemotronModelBase`.
- [ ] **Step 4: Run GREEN** — run the model target; PASS.
- [ ] **Step 5: Commit** — deferred.

### Task 6: Cascade tokenizer parity and lsxforge CLI/manifest wiring

**Files:**
- Create: `tests/test_nemotron_moe_cascade_tokenizer_parity.cpp`
- Create: `tests/fixtures/nemotron_cascade/tokenizer_parity.txt` (capture with `add_special_tokens=True`)
- Modify: `tools/nemotron_tokenizer_capture.py` (add `--add-special-tokens`, default false)
- Create: `models/nvidia/Nemotron-Labs-Cascade-3-30B-A3B.json`
- Modify: `apps/lsxforge/src/cli.h`, `apps/lsxforge/src/cli.cpp`, `apps/lsxforge/src/main.cpp`
- Modify: `apps/lsxforge/tests/test_lsxforge_cli.cpp`
- Modify: `tests/CMakeLists.txt`
- Modify: `tests/test_model_independence_guard.cpp`, `tests/test_code_naming_guard.cpp` if not already done

**Interfaces:**
- Produces: forge flag `--nemotron_cascade`, manifest row `nemotron-labs-cascade-3-30b-a3b`, tokenizer target, and generated lifecycle targets.

- [ ] **Step 1: Write the failing test** — extend `test_lsxforge_cli.cpp` with a `--nemotron_cascade` resolution case. The tokenizer parity target reads the Cascade source tokenizer (SKIP with the exact path when absent), builds with `TokenizerSpecialPolicy{.pretokenizer=7, .prepend_bos=1}`, and requires ids to equal the captured HF ids including the leading `<s>`.
- [ ] **Step 2: Run RED** — build and run the CLI test and tokenizer target; expect failure (unknown flag/target).
- [ ] **Step 3: Implement minimally** — wire the CLI enum/flag/dispatch/converter call; add the manifest row (profiles `nvfp4: not-built` initially, stages convert/load/model/kernels/selfcheck/fsi/code/det/mcp/perf, `golden_debt` only for gates whose goldens do not yet exist); add executable targets to `tests/CMakeLists.txt`; use `lsx_add_parity_gate` for all four parity gates. Capture the tokenizer fixture.
- [ ] **Step 4: Run GREEN** — `python3 tools/gen_model_manifest.py --strict --root .` and the CLI/tokenizer tests; PASS.
- [ ] **Step 5: Commit** — deferred.

### Task 7: Shared-driver gates, EOS set, perf registration

**Files:**
- Modify: `libs/lsxcommon/src/nemotron_moe_model.cpp` (honour every `idx_.eos_token_ids`)
- Modify: `tests/test_nemotron_moe_cascade_model.cpp` (EOS-set regression)
- Modify: `tests/test_perf_baseline.cpp` (`kNemotronCascade` + test case)
- Modify: `tests/CMakeLists.txt` (selfcheck driver + parity gates)
- Modify: `tests/fixtures/{fsi,code,det,mcp}/nemotron-labs-cascade-3-30b-a3b.json` (captured goldens)
- Modify: `models/nvidia/Nemotron-Labs-Cascade-3-30B-A3B.json` (remove captured debts)

**Interfaces:**
- Consumes: manifest row, model leaf, tokenizer.
- Produces: `test_nemotron_moe_cascade_selfcheck`, `_fsi_selfcheck`, `_code_selfcheck`, `_det_selfcheck`, `_mcp_selfcheck`, `test_perf_baseline_nemotron_cascade`.

- [ ] **Step 1: Write the failing test** — add a small host-visible EOS predicate test proving ids `{2,11}` are both terminal (e.g. a `NemotronModelBase::IsEos` helper). Capture MCP first (tokenizer-only), then FSI/CODE/DET from the source checkpoint with `enable_thinking=True`, `device_map=auto`, `add_special_tokens=True`; commit the goldens.
- [ ] **Step 2: Run RED** — build the selfcheck/parity targets and run against an absent/short fixture or a unit case; expect failure before the EOS helper and goldens exist.
- [ ] **Step 3: Implement minimally** — make the shared decode loop stop on any id in `idx_.eos_token_ids` (fallback to the scalar for old trees). Add the perf model constant and case. Add selfcheck/parity executables to CMake.
- [ ] **Step 4: Run GREEN** — `python3 tools/mcp_capture.py --selftest`, `python3 tools/{fsi,code,det}_capture.py --selftest`, and the new host/unit tests.
- [ ] **Step 5: Commit** — deferred.

### Task 8: Build and real NVFP4 conversion

**Files:**
- Generated artifact only: `/mnt/fast_storage/lsx_artifact/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/nvfp4/`
- Modify: `models/nvidia/Nemotron-Labs-Cascade-3-30B-A3B.json` (profile `built` after verification)

- [ ] **Step 1: Build** — `cmake --preset linux-debug && cmake --build --preset linux-debug -j 160`, then `cmake --build --preset linux-release-znver4-aocc -j 160` (export `AOCC_ROOT` if present).
- [ ] **Step 2: Preflight** — `LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact TMPDIR=/mnt/fast_storage/tmp build/linux-release-znver4-aocc/apps/lsxforge/lsxforge --plan --input /mnt/fast_storage/lsx_model/nvidia/Nemotron-Labs-Cascade-3-30B-A3B --codec-profile nvfp4 --nemotron_cascade`; expect a valid plan with the correct model_type and target dir.
- [ ] **Step 3: Convert** — run the same command without `--plan`; expect exit 0, `artifact.fb`, tokenizer arrows, 52 layers, 23×128 routed experts, and no unknown tensors.
- [ ] **Step 4: Verify artifact** — `lsxforge --verify --input <artifact>/nvfp4` and `lsxcli --model <artifact>/nvfp4 --info`; expect a valid NVFP4 codec mask.
- [ ] **Step 5: Update manifest** — record artifact sha256/bytes, tree bytes, codecs/mask/target and mark `nvfp4` built only after the gates below pass. Do not invent metrics.

### Task 9: Lifecycle verification (this model only)

**Files:**
- Modify: `docs/SELFCHECK_MATRIX.md`, `docs/MODELS.md`, `models/nvidia/Nemotron-Labs-Cascade-3-30B-A3B.json`

- [ ] **Step 1: Fast guards** — `ctest --preset linux-debug -j 24`; expect 0 failures. Record any pre-existing red by name.
- [ ] **Step 2: Model row** — `ctest --test-dir build/linux-release-znver4-aocc -L '^model-nemotron-labs-cascade-3-30b-a3b$' -j 1 --output-on-failure`; run convert → load → model → kernels → selfcheck → fsi/code/det/mcp. A SKIP is not a pass.
- [ ] **Step 3: Real gates** — confirm SelfCheck Paris ×3 bit-exact, FSI 3/3, CODE 3/3, DET 3/3 deterministic, MCP 3/3 JSON-document parity, tool round-trip, streaming/cancel.
- [ ] **Step 4: Perf last** — `ctest --test-dir build/linux-release-znver4-aocc -R '^test_perf_baseline_nemotron_cascade$' -j 1 --output-on-failure` (correct target name is `test_perf_baseline_nemotron_cascade`); the harness seeds `tests/perf/perf_baselines.json` with TTFT/power evidence. Re-run once to confirm within ~1%.
- [ ] **Step 5: Regenerate** — `python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .` and update `docs/SELFCHECK_MATRIX.md` with measured results.

### Task 10: Report and final review

**Files:**
- Create: `docs/model-reports/2026-12-21-nemotron-labs-cascade-3-30b-a3b.md`
- Modify: `docs/model-reports/README.md`
- Modify: `docs/OPEN_TASKS.md` only if a measured gap remains

- [ ] **Step 1: Write report** — canonical shape from `docs/model-reports/README.md`: H1, metadata table, `## Publish-ready post` (title `### Notes from a LogestiX NVFP4 port of Nemotron-Labs-Cascade-3-30B-A3B on a single RTX 5090`), measured numbers, defects/traps, explicit "not measured"/"did not measure" statements, `## Evidence` with commands and gate results.
- [ ] **Step 2: Guards** — `ctest --test-dir build/linux-debug -R 'test_model_report_guard|test_manifest_sync|test_model_suite_guard|test_code_naming_guard|test_model_independence_guard|test_ctest_labels_guard' --output-on-failure`; PASS.
- [ ] **Step 3: Final self-review** — review the full diff against the Review Focus list; fix Critical/Important findings with RED→GREEN tests; ledger Minor findings.
- [ ] **Step 4: Completion audit** — re-read this plan and report exactly which commands ran and which did not (no other-model sweeps).

---

## Self-review

- Spec coverage: Stage 0 geometry, tokenizer, chat template, converter, passport, loader, model/factory, tool bridge, shared lifecycle, selfcheck, FSI/CODE/DET/MCP, perf, report, manifest/docs and guard updates all have tasks.
- Placeholder scan: no TBD/TODO; target names, paths and assertions are explicit. The one intentionally deferred action is git commits, which require an explicit operator request.
- Type consistency: `NemotronConvertOptions`, `NemotronGeometryExpectation`, `NemotronCascadeModel`, `ConvertNemotronCascadeModel`, and the `prepend_bos`/`leading_bos` names are used consistently across tasks.
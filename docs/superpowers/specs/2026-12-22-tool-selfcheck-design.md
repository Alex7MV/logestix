# TOOLSelfCheck — the tool-use contract gate

Status: implemented 2026-12-22. Pilot: `mistral-5-nano-95b` (NVFP4).

## 1. What it proves, and why it is separate

An agent harness needs a model to choose a tool from a set of similar schemas,
emit its arguments with the exact JSON types, and finish the turn after the
tool result instead of calling another tool. SelfCheck (Paris), FSI, CODE, DET
and MCP do not measure any of those behaviours.

Decoupling invariants, in the same shape as the FSI/MCP specs:

| Dimension | SelfCheck | FSI | **TOOL** |
|---|---|---|---|
| Entry point | `IModel::SelfCheck` | `fsi::RunFsiSelfCheck` | `tool::RunToolSelfCheck` |
| Input | hardcoded Paris prompt | golden `input_ids` | golden `input_ids` + native tool bridge for the loop turn |
| Reference | in-test `"Paris"` | model-defined answer | **contract-defined** tool call |
| Criterion | top-1 / prefix | answer text `==` golden | exact tool name + exact JSON keys/types + loop closure |
| Result | `InferenceResult.selfcheck_passed` | `FsiResult` | `ToolResult` |
| Numeric mode | `kAuto` | `kOff` | `kOff` |
| Env gate | `LSX_SELFCHECK_EXPECT_HASH` | `LSX_FSI_GOLDEN_DIR` | `LSX_TOOL_GOLDEN_DIR` |
| CLI | `--selfcheck` | `--fsi-selfcheck` | `--tool-selfcheck` |
| Host unit test | `test_model_runtime.cpp` | `test_fsi_selfcheck.cpp` | `test_tool_selfcheck.cpp` |
| Real-model test | `test_<family>_selfcheck` | `test_<family>_fsi_selfcheck` | `test_<family>_tool_selfcheck` |
| Golden | — | `fixtures/fsi/<type>.json` | `fixtures/tool/<type>.json` |

`IModel::SelfCheck`, `runtime::RunParisSelfCheck`, `selfcheck_passed` and the
other four harnesses are untouched.

## 2. The three cases

`tools/tool_prompts.json` is the single source of truth. The three tools are
deliberately similar and share `city` and `units`; `get_hourly_forecast` adds
`hours`.

| id | kind | expected |
|---|---|---|
| TOOL-TEST-01 | `schema_disambiguation` | exactly one call to `get_weather_alerts`, exactly `{"city":"Paris"}` |
| TOOL-TEST-02 | `parameter_type_isolation` | exactly one call to `get_hourly_forecast`, exactly `{"city":"Paris","hours":12,"units":"metric"}` |
| TOOL-TEST-03 | `tool_result_loop` | one `get_current_weather({"city":"Paris"})` call, then a non-empty EOS-terminated final answer with no further call |

`units` is optional in the schemas, so TOOL-TEST-01's exact `{"city":"Paris"}`
is meaningful: a model that adds a units key has not followed the request.

## 3. The criterion

The gate compares JSON **semantics with exact types**, not bytes and not a
canonicalized number space:

- object key sets are exact, duplicates are rejected;
- array length and order are exact;
- strings are byte-exact;
- an expected integer requires a JSON integer — `"12"` and `12.0` both fail;
- booleans, nulls, arrays and objects are compared recursively.

Each case runs three times at `FastMathMode::kOff`; the generated token streams
must be identical across runs (both turns for TOOL-TEST-03). A semantic failure
is reported separately from a determinism failure.

## 4. The golden

The golden is **contract-defined**, so no source forward pass is needed. Like
MCP, capture is tokenizer-only and `source` starts with `prompt-template`.

```
{ "format": "logestix-tool-golden", "version": 1,
  "model_type": "<Type()>", "source": "prompt-template (...)",
  "runtime": "...", "system": "...",
  "tools": [ {"name": "...", "description": "...", "parameters": {...}} ],
  "prompts": [ { "id": "TOOL-TEST-01", "kind": "schema_disambiguation",
                 "body": "...", "input_ids": [...], "max_new_tokens": 512,
                 "runs": 3, "expected_name": "get_weather_alerts",
                 "expected_arguments": {"city": "Paris"},
                 "tool_result": "", "raw": "" } ] }
```

The first turn is replayed from `input_ids`, exactly like FSI/MCP. The second
turn of TOOL-TEST-03 cannot be precomputed because it contains the model's
actual call; the harness builds it with `BuildConversationInputIds` from the
golden tools, the user body, the assistant call and the tool result.

## 5. Layer placement and wiring

- `libs/lsxcommon/{include/lsxcommon,src}/tool_selfcheck.{h,cpp}` — host-only,
  model-neutral; the harness never loads weights.
- `tests/test_parity_gate.cpp` — shared driver, `LSX_GATE_KIND=tool`;
  `lsx_add_parity_gate(... KIND tool)` builds the target, and the manifest
  emits the ctest registration, label, skip code and GPU lock.
- `tools/tool_capture.py` — `--selftest` and tokenizer-only capture. Mistral's
  consolidated `tekken.json` releases use `mistral_common`; other checkpoints
  use `apply_chat_template(..., tools=...)`.
- `apps/lsxbenchmark` — `--tool-selfcheck`, `LSX_TOOL_GOLDEN_DIR`, `kOff`.
- Guards extended in the same commit: `test_model_suite_guard` (stage order,
  skip-code stages, golden-or-debt, provenance), `test_manifest_sync` (stage
  kind/target agreement), `test_ctest_labels_guard` (label + GPU lock).

## 6. Rollout

`tool` is a required lifecycle stage for every `generative_llm` row, with the
same standing as SelfCheck/FSI/CODE/DET/MCP. The legacy single-`get_weather`
hook (`tests/test_tool_roundtrip.h`, the `tool_roundtrip` manifest field and
the selfcheck driver case) is removed. Every generative manifest declares
`stages.tool` and a `test_<family>_tool_selfcheck` target; rows whose
checkpoint/tokenizer is unavailable declare `golden_debt.tool`, and rows with
a checkpoint carry a tokenizer-only golden. `test_model_suite_guard` has `tool`
in `kRequired`, so dropping the stage fails like dropping `selfcheck`.

The first measured real-weight row is `mistral-5-nano-95b`; the other rows are
wired but were not part of this model-local verification.

## 7. Anti-goals

- Not a live tool-execution environment. The tool result is a fixed JSON
  payload from the golden; no external service is called.
- Not a replacement for host tool-framing tests. Those prove the codec;
  TOOLSelfCheck proves the model uses it correctly on real weights.
- Not a semantic grading of the final sentence. TOOL-TEST-03 gates loop
  closure, not a particular phrasing of the answer.

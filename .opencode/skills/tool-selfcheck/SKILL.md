---
name: tool-selfcheck
description: Use when adding, running or debugging TOOLSelfCheck in logestix — the tool-use contract gate (schema disambiguation, parameter/type isolation, tool-result loop closure), a separate Model Ingestion Protocol stage. Covers tools/tool_capture.py, the tests/fixtures/tool/<model>.json golden schema, the shared test_parity_gate KIND tool target, lsxbenchmark --tool-selfcheck and LSX_TOOL_GOLDEN_DIR. Triggers - TOOLSelfCheck, TOOL-TEST-01, --tool-selfcheck, tool golden, tool result loop.
---

# TOOLSelfCheck (tool-use contract gate)

> **Registration:** the real-model target is `test_<family>_tool_selfcheck` and
> its SOURCE is the shared `tests/test_parity_gate.cpp` compiled with
> `LSX_GATE_MODEL` / `LSX_GATE_KIND=tool`. Do not create a per-family gate file.
> The model row (artifact dir, SKIP text) comes from
> `models/<org>/<model>.json`, and the build half is one call:
> `lsx_add_parity_gate(NAME … MODEL … KIND tool)`.
>
> **Status: required lifecycle stage.** `tool` is in the generator's
> `GENERATIVE_GATES` and the suite guard's `kRequired`. Every generative row
> declares `stages.tool` and has a target. The legacy single-`get_weather` hook
> (`tests/test_tool_roundtrip.h`, the `tool_roundtrip` manifest field and the
> selfcheck driver case) is deleted. A row whose golden cannot be captured
> declares `golden_debt.tool`.

## Overview

TOOLSelfCheck asks a converted model to do three things an agent harness needs:
choose the right tool from similar schemas, emit arguments with exact JSON
types, and finish a turn after a tool result without calling another tool.

Design and findings: `docs/TOOL_SELFCHECK_FINDINGS.md`.

**Core principle:** TOOL is a separate functionality from SelfCheck, FSI, CODE,
DET and MCP. Do not touch `IModel::SelfCheck`, `runtime::RunParisSelfCheck` or
the other harnesses. It depends only on the neutral `IModel` surface
(`BuildConversationInputIds`, `Infer`, `ParseToolCalls`), `ArrowTokenizerDb` and
`runtime::DecodeGeneratedText`.

## The criterion

The golden is **protocol/contract-defined**, not model-defined: the standard
fixes the tool schemas, prompts and expected calls, so capture needs only the
tokenizer and chat/tool template. The gate compares **JSON semantics with exact
types**, not bytes:

- exactly one call for TOOL-TEST-01/02 (and the first turn of TOOL-TEST-03);
- the exact tool name;
- an argument object with exactly the expected keys — no extra `units` on
  TOOL-TEST-01, no missing `hours` on TOOL-TEST-02;
- `hours` must be a JSON integer. `"12"` and `12.0` both fail;
- TOOL-TEST-03's second turn must have no calls, non-whitespace final text and
  EOS termination. Its first call may carry optional arguments (the model may
  reasonably add `units`); only TOOL-TEST-01/02 are exact about the argument
  object;
- every case runs three times at `FastMathMode::kOff`, and all generated token
  streams (both turns of TOOL-TEST-03) must be identical.

## The prompt set

`tools/tool_prompts.json` (`format: logestix-tool-prompts`) is the single source
of truth. C++ never embeds the bodies or tool schemas; the golden carries them.

| id | kind | expected |
|---|---|---|
| TOOL-TEST-01 | `schema_disambiguation` | `get_weather_alerts({"city":"Paris"})` |
| TOOL-TEST-02 | `parameter_type_isolation` | `get_hourly_forecast({"city":"Paris","hours":12,"units":"metric"})` |
| TOOL-TEST-03 | `tool_result_loop` | `get_current_weather({"city":"Paris"})`, then a final answer with no call |

## Workflow — adding a model

1. **Capture** the golden (tokenizer only):
   ```bash
   python3 tools/tool_capture.py --selftest
   python3 tools/tool_capture.py --model <checkpoint-dir> \
       --type <model_type> --out tests/fixtures/tool/<model_type>.json
   ```
   For the consolidated Mistral 5 `tekken.json` layout, run with
   `PYTHONPATH` pointing at the mistral-common 1.13.x install. Other
   checkpoints use `apply_chat_template(..., tools=...)`. To capture every
   generative row at once:
   ```bash
   PYTHONPATH=<mistral-common install> LSX_SOURCE_ROOT=<store> \
       python3 tools/tool_capture_all.py
   ```
2. **Manifest**: add the stage and override:
   ```json
   "stages": { "tool": ["test_<family>_tool_selfcheck"] },
   "target_overrides": {
     "test_<family>_tool_selfcheck": { "form": "parity", "kind": "tool" }
   }
   ```
   The legacy `tool_roundtrip` field no longer exists.
3. **CMake**: one line:
   ```cmake
   lsx_add_parity_gate(NAME test_<family>_tool_selfcheck MODEL <type> KIND tool)
   ```
4. **Regenerate**: `python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .`
5. **Run** the model's own target at `kOff`, then record
   `profiles.<profile>.gates.tool`.

A FAIL is a real finding: wrong tool, wrong argument type, a repeated call, or
nondeterminism. Do not loosen the criterion.

## Reading a failure

| `diff` | meaning |
|---|---|
| `name: expected '…', got '…'` | the model selected the wrong tool |
| `arguments: missing key 'hours'` | a required parameter was omitted |
| `arguments: unexpected key 'units'` | TOOL-TEST-01 must not add `units` |
| `arguments.hours: expected integer, got string` | `"12"` instead of `12` |
| `arguments.hours: expected integer, got number` | `12.0` instead of `12` |
| `expected exactly one tool call, got 0/2` | no call, or parallel calls |
| `final turn repeated tool_call '…'` | the tool result did not close the loop |
| `final turn is empty` / `did not terminate on EOS` | the turn did not complete |
| `nondeterministic across runs` | the three `kOff` runs differed |

## Common mistakes

- Treating `hours: 12.0` as an integer. The standard is exact; JSON's number
  spelling is observable to the harness.
- Reintroducing the deleted `test_tool_roundtrip.h` / `tool_roundtrip` hook.
  TOOLSelfCheck is the required stage; there is no legacy single-`get_weather`
  path to fall back to.
- Forgetting `tool_result` or `body` on TOOL-TEST-03: the second turn is built
  from them.
- Comparing the final answer text. TOOL-TEST-03 gates loop closure, not a
  particular sentence.
- Running at `kAuto`. The gate is `kOff` and three runs.

## Verification

```bash
python3 tools/tool_capture.py --selftest
ctest --test-dir build/linux-debug -R 'test_tool_selfcheck|test_tool_capture_selftest'
ctest --test-dir build/linux-release-znver4-aocc -R '<model>_tool_selfcheck' -j 1
ctest --test-dir build/linux-debug -R 'test_model_suite_guard|test_manifest_sync|test_ctest_labels_guard'
```

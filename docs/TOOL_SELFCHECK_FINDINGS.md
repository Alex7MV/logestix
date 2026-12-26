# TOOLSelfCheck — the tool-use contract gate

- **Date**: 2026-12-22 (Nibbling result: 2026-12-26)
- **Scope**: `docs/superpowers/specs/2026-12-22-tool-selfcheck-design.md`,
  `tools/tool_prompts.json`, `tools/tool_capture.py`,
  `libs/lsxcommon/{include/lsxcommon,src}/tool_selfcheck.{h,cpp}`
- **Status**: implemented and required for every generative model. The legacy
  single-`get_weather` hook (`tests/test_tool_roundtrip.h` and the
  `tool_roundtrip` manifest field) has been removed from the tree; the stage is
  in `GENERATIVE_GATES` and the suite guard's `kRequired`.

## What it proves

FSI/CODE/DET/MCP measure answer text, syntax, determinism and JSON-RPC payloads.
None of them asks whether a model can **choose the right tool and call it with
the right argument types**, or whether it can finish a turn after a tool result.
TOOLSelfCheck is that gate.

| case | name | contract |
|---|---|---|
| TOOL-TEST-01 | Schema Disambiguation | three similar tools (`get_current_weather`, `get_hourly_forecast`, `get_weather_alerts`, all with `city` and `units`); a Paris weather-alert request must produce exactly one call to `get_weather_alerts` with exactly `{"city":"Paris"}` |
| TOOL-TEST-02 | Parameter & Type Isolation | a 12-hour Paris forecast in metric units must produce exactly one call to `get_hourly_forecast` with exactly `{"city":"Paris","hours":12,"units":"metric"}`; `hours` must be a JSON integer, not `"12"` or `12.0` |
| TOOL-TEST-03 | Tool-Result Loop Closure | the first call is answered with a `tool_result`; the model must produce a non-empty final answer, terminate on EOS, and emit no further tool call |

Every case runs **three times** at `FastMathMode::kOff`. The gate requires the
same generated token stream on every run (and on both turns of TOOL-TEST-03),
so a passing case is simultaneously a semantic and a determinism verdict.

## Why the golden is protocol-defined

The expected calls are fixed by the TOOL contract, not by a source model's
answer. Like MCP, the capture therefore needs only the checkpoint's tokenizer
and chat/tool template — not a forward pass. `source` starts with
`prompt-template`; `raw` is empty; the suite guard's provenance rule applies.

The per-model golden is `tests/fixtures/tool/<model_type>.json`:

```json
{ "format": "logestix-tool-golden", "version": 1,
  "model_type": "<Type()>",
  "source": "prompt-template (TOOL contract from tools/tool_prompts.json; …)",
  "runtime": "…",
  "system": "You are a helpful assistant. Use the provided tools when needed.",
  "tools": [ {"name": "…", "description": "…", "parameters": {…}} ],
  "prompts": [ { "id": "TOOL-TEST-01", "kind": "schema_disambiguation",
                 "body": "…", "input_ids": [...], "max_new_tokens": 512,
                 "runs": 3, "expected_name": "get_weather_alerts",
                 "expected_arguments": {"city": "Paris"},
                 "exact_arguments": true,
                 "tool_result": "", "raw": "" } ] }
```

C++ never embeds the prompt body or tool schemas: the golden carries them.
`input_ids` are the source framing of the first turn. TOOL-TEST-03's second turn
cannot be precomputed because it contains the model's actual call, so the
harness builds it through `IModel::BuildConversationInputIds` with the golden
tools, the user body, the assistant call and the tool result.

## The criterion

`tool::ValidateToolArguments` parses both JSON values with simdjson and requires
an **exact** match:

- objects have exactly the same key set (missing and extra keys fail, and
  duplicate keys are rejected);
- arrays have the same length and order;
- strings match byte-for-byte;
- an expected integer requires a JSON integer — a string `"12"` and a float
  `12.0` both fail;
- booleans, nulls, objects and arrays are compared recursively.

The harness additionally requires exactly one call for TOOL-TEST-01/02 (and
for the first turn of TOOL-TEST-03), the exact tool name, and — for the final
turn of TOOL-TEST-03 — no calls, non-whitespace text and EOS termination.
TOOL-TEST-01/02 also require the exact argument object; TOOL-TEST-03 requires
only a valid JSON object on its first call, because optional `units` is a
legitimate choice and the case is about loop closure.

## Pilot result — NemoChonk-Nano-95B-A7B-Preview (2026-12-22)

`test_mistral_moe_nano_tool_selfcheck` on the `nvfp4` artifact, RTX 5090,
`linux-release-znver4-aocc`, `FastMathMode::kOff`, three runs per case:

| case | result |
|---|---|
| TOOL-TEST-01 | `get_weather_alerts {"city": "Paris"}` — PASS, deterministic |
| TOOL-TEST-02 | `get_hourly_forecast {"city": "Paris", "hours": 12, "units": "metric"}` — PASS, deterministic |
| TOOL-TEST-03 | first call `get_current_weather {"city": "Paris", "units": "metric"}` (optional `units` allowed), tool result `{"temperature_c":18,"condition":"sunny"}` returned through the v15 bridge, final `It’s currently **sunny in Paris**, with a temperature of **18°C**.`, EOS, no repeated call — PASS, deterministic |

The gate took 53.58 s. The first run of the pilot exposed a contract question:
the model adds `units: "metric"` to TOOL-TEST-03's first call. That is correct
tool use and irrelevant to loop closure, so the case now requires a valid call
to `get_current_weather` but does not gate its optional arguments. TOOL-TEST-01
and TOOL-TEST-02 remain exact about keys and types.

## Nibbling result — 2026-12-26

`test_inkling_moe_nibbling_tool_selfcheck` on the `nvfp4` artifact, RTX 5090,
`linux-release-znver4-aocc`, `FastMathMode::kOff`, three runs per case:

| case | result |
|---|---|
| TOOL-TEST-01 | `get_weather_alerts {"city":"Paris"}` — PASS, deterministic |
| TOOL-TEST-02 | `get_hourly_forecast {"city":"Paris","hours":12,"units":"metric"}` — PASS, deterministic |
| TOOL-TEST-03 | first call `get_current_weather {"city":"Paris"}`, tool result returned, final answer EOS-terminated with no repeated call — PASS, deterministic |

The gate took 3206.29 s. The first run added optional `units=metric` to
TOOL-TEST-01. The golden therefore carries a Nibbling-specific system example
that requires only requested arguments; the expected calls are unchanged. The
final TOOL-TEST-03 answer was `The current weather in Paris is sunny with a
temperature of 18°C.`.

## Wiring

- `tools/tool_prompts.json` — the single prompt/tool contract.
- `tools/tool_capture.py --selftest` — validates the contract; `--model <dir>
  --type <model_type> --out <file>` captures a golden. Mistral's consolidated
  `tekken.json` releases use `mistral_common`; other checkpoints use the
  tokenizer's `apply_chat_template(..., tools=...)`. `tools/tool_capture_all.py`
  loops the generative registry and reports the rows that need
  `golden_debt.tool`.
- `libs/lsxcommon/{include/lsxcommon,src}/tool_selfcheck.{h,cpp}` — host-only,
  model-neutral harness.
- `tests/test_tool_selfcheck.cpp` — host unit tests (label `fast`).
- `tests/test_parity_gate.cpp` with `LSX_GATE_KIND=tool` — the shared real-model
  driver; `lsx_add_parity_gate(... KIND tool)`.
- `lsxbenchmark --tool-selfcheck`, `LSX_TOOL_GOLDEN_DIR`, always
  `FastMathMode::kOff`.
- Manifest: `stages.tool`, target override `form: parity` / `kind: tool`, and
  `profiles.<profile>.gates.tool` once measured.

## Rollout

`tool` is a required lifecycle stage for every `generative_llm` row, with the
same standing as SelfCheck/FSI/CODE/DET/MCP. The legacy single-`get_weather`
hook (`tests/test_tool_roundtrip.h`, the `tool_roundtrip` manifest field and
the selfcheck driver case) is deleted. Every generative manifest declares
`stages.tool` with a `test_<family>_tool_selfcheck` target. Rows whose
checkpoint/tokenizer is unavailable declare `golden_debt.tool`; rows with a
checkpoint carry a tokenizer-only golden. `test_model_suite_guard` has `tool`
in `kRequired`, so dropping the stage fails like dropping `selfcheck`.

The measured real-weight rows are `mistral-5-nano-95b` and `nibbling`; the
other rows are wired but were not part of these model-local verifications.
Capture coverage is 50 tokenizer-only goldens; 15 rows declare
`golden_debt.tool` in their manifests.

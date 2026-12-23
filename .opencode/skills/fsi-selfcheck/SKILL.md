---
name: fsi-selfcheck
description: Use when capturing, adding, running or debugging FSISelfCheck in logestix — the financial-services prompt-set parity gate, a separate Model Ingestion Protocol stage (not SelfCheck). Covers tools/fsi_capture.py, the tests/fixtures/fsi/<model>.json golden schema, extraction/canonicalization, the per-family test + CMake + suite-guard wiring, lsxbenchmark --fsi-selfcheck and LSX_FSI_GOLDEN_DIR. Triggers - FSI, fsi_selfcheck, --fsi-selfcheck, FSI golden, parity gate.
---

# FSISelfCheck (financial-services prompt-set parity gate)

> **Registration:** FSI is a manifest-driven parity stage. Its real-model target
> is `test_<family>_fsi_selfcheck`, built from the shared
> `tests/test_parity_gate.cpp` with `LSX_GATE_MODEL` / `LSX_GATE_KIND=fsi`.
> Follow `test-lifecycle` § "Parity gate wiring": one `lsx_add_parity_gate(...)`
> build line plus `target_overrides` in `models/<org>/<model>.json`; do not
> create a per-family gate file.

## Overview

FSISelfCheck is a **model-defined parity gate** and a first-class stage of the
Model Ingestion Protocol (step 8). It captures the **original safetensors**
model's own answer to a fixed 3-prompt financial set, freezes it as a committed
golden, and requires the **converted** NVFP4 model to reproduce the same
canonicalized answer *text* at `FastMathMode::kOff`.

**Core principle:** FSI is a separate functionality from `SelfCheck`, not a
variant of it. Do not touch `IModel::SelfCheck`, `runtime::RunParisSelfCheck`,
`selfcheck_passed` or `LSX_SELFCHECK_EXPECT_HASH`. It depends only on the neutral
`IModel` surface, `ArrowTokenizerDb` and `runtime::DecodeGeneratedText`.

The single source of truth for the design is
`docs/superpowers/specs/2026-09-26-fsi-selfcheck-design.md` (§3.5 decoupling
invariants, §4 extraction, §5 golden schema, §7 capture). Per-model capture
recipes and observed outcomes are in `docs/FSI_SELFCHECK_FINDINGS.md`.

## Relationship to the ingestion protocol

**REQUIRED SUB-SKILL:** `ingesting-a-model` (step 8, SelfCheck harness). FSI is a
separate stage from SelfCheck, never the existing `test_<family>_selfcheck`.

## Decoupling invariants (FSI vs SelfCheck)

These are invariants, not guidelines. Violating one is a design regression.

| Dimension | SelfCheck | FSISelfCheck |
|---|---|---|
| Entry point | `IModel::SelfCheck` / `RunParisSelfCheck` | `fsi::RunFsiSelfCheck` |
| Input | hardcoded `"The capital of France is"` | golden `input_ids` from the source model |
| Reference | in-test literal `"Paris"` | committed golden JSON |
| Criterion | top-1 / short-prefix text (+ optional logits hash) | normalized answer `==` golden `expected` |
| Result type | `gpu::InferenceResult.selfcheck_passed` | `fsi::FsiResult.all_passed` |
| Numeric mode | `kAuto` | `kOff` |
| Env gates | `LSX_SELFCHECK_EXPECT_HASH` | `LSX_FSI_GOLDEN_DIR` only |
| CLI | `--selfcheck` | `--fsi-selfcheck` |
| Host unit test | `tests/test_model_runtime.cpp` | `tests/test_fsi_selfcheck.cpp` |
| Real-model test | `test_<family>_selfcheck` (shared driver) | `test_<family>_fsi_selfcheck` (shared driver) |

## The FSI prompt set

`tools/fsi_prompts.json` (`format: logestix-fsi-prompts`) is the single source of
truth. The C++ side never embeds the bodies — the golden carries the captured
`input_ids`.

| id | kind | anchor | canonical answer |
|---|---|---|---|
| FSI-TEST-01 | arithmetic | `PV` | `PV=CF*((1-exp(-r*n))/(1-exp(-r)))` |
| FSI-TEST-02 | arithmetic | `Balance_Alpha` | `Balance_Alpha=(((100000000*Rate_A)-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C` |
| FSI-TEST-03 | comparison | `Drawdown` | `Drawdown>Threshold` |

## Workflow

1. **Capture** the golden from the source safetensors model.
2. **Commit** it under `tests/fixtures/fsi/<model_type>.json`.
3. **Wire** the manifest stage/override and the one `lsx_add_parity_gate(...)`
   build line (`test-lifecycle` § "Parity gate wiring").
4. **Run** the target on the converted model; a failure is a real finding to
   investigate, not to mask.

### 1. Capture (`tools/fsi_capture.py`)

```bash
python tools/fsi_capture.py --selftest                 # no model; validates the set
python tools/fsi_capture.py --model <safetensors-dir|hf-id> \
    --type <model_type> --out tests/fixtures/fsi/<model_type>.json

# one prompt per run, merged into what an earlier run already wrote:
python tools/fsi_capture.py --model <dir> --type <model_type> \
    --out tests/fixtures/fsi/<model_type>.json \
    --only FSI-TEST-01 --resume [--max-new-tokens 512]
```

- **The capture is incremental and per-prompt-resumable.** Each completed case
  is written to `--out` immediately (atomically), the golden always carries the
  cases in prompt-set order, and `--only <ids>` + `--resume` capture a single
  prompt at a time and merge it into the file. A killed run therefore keeps
  every case it finished — the R21 Muse run that lost 1.5 h of CPU to a partial
  golden is the reason. A failed case is skipped (not fatal), its full raw is
  dumped to `<out>.<ID>.raw.txt`, and the process exits 3 with the ids to retry.

- Greedy (`do_sample=False`), `max_new_tokens` default 128, frames with
  `tokenizer.apply_chat_template(...)` when the tokenizer defines one.
- **If `tokenizer.chat_template` is unset, it loads `chat_template.jinja`** — this
  is required for granite/gemma/nemotron/GLM/Qwen; without it the raw body is
  encoded and the answer is malformed.
- Per-model quirks go in the `OVERRIDES` table keyed by `--type` (never implicit).
  Known ones: `granite-4.2-30b` → `{"enable_thinking": True, "low_effort": True}`;
  `qwen3.8-flash-next` → `{"loader": "qwen4_exp"}` (config allowlist + PLE shards).
  A custom loader may contribute its own capture facts through a
  `capture_opts()` function returning `template_kwargs` / `answer_channel` /
  `reasoning_channel` / `ignore_eos`; `tools/fsi_capture.py` merges it right
  after the loader is imported. `muse-glimmer-30b` is the worked example
  (`tools/muse_golden_oracle.py`): `reasoning_strength: low` plus the ATEM
  channel headers, see "ATEM channel framing" below.
- The golden `expected` is **model-defined**: the source model's own extracted
  answer, not the prompt template. A template difference is a warning, not a
  failure. Structural sanity (non-empty, balanced parens) must pass or capture
  aborts.
- `input_ids` are captured **after** framing and fed verbatim by the verifier, so
  no HF↔logestix chat-template parity is assumed.

**When the source cannot run locally** (own FP8/FP4 stack, unknown arch, too big),
take a **template/API-derived golden** and mark it in the `source` field
(e.g. GLM-5.3-Flash). This is a deliberate deviation from the model-defined rule,
forced by the unrunnable source; it still guards the converted path. See
`docs/FSI_SELFCHECK_FINDINGS.md`.

### 2. Golden schema (`tests/fixtures/fsi/<model_type>.json`)

```json
{ "format": "logestix-fsi-golden", "version": 1, "model_type": "<Type()>",
  "source": "...", "runtime": "transformers X / torch Y",
  "prompts": [ { "id": "FSI-TEST-01", "kind": "arithmetic", "anchor": "PV",
    "input_ids": [151644, 872, ...], "max_new_tokens": 128,
    "ignore_eos": true,
    "answer_channel": "assistant to=user",
    "reasoning_channel": "assistant to=self",
    "expected": "...", "raw": "..." } ] }
```

- Filename is `<model_type>.json` verbatim (dots allowed), matching `IModel::Type()`.
- `kind` ∈ {`arithmetic`,`comparison`}; `anchor`, `input_ids`, `expected`
  non-empty; a malformed file is a parse error, never a silent skip.
- `ignore_eos` (optional) forces the full token budget — set it for reasoning
  models that never emit EOS so the answer line is always produced.
- `answer_channel` / `reasoning_channel` (optional, both-or-none in practice) turn
  on **ATEM channel selection** before extraction: the harness reads the FIRST
  COMPLETE answer channel instead of the raw stream (`fsi::atem::SelectAnswerChannel`
  in `libs/lsxcommon/include/lsxcommon/atem_channel.h`, shared with the CODE and
  DET harnesses). The capture writes the same rule's result as `expected`
  (`tools/muse_golden_oracle.py::select_answer_channel`, pinned against the C++
  side by unit tests). Absent → historical behaviour, every existing golden is
  untouched.
- `raw` is diagnostic only (it is the un-truncated decode, so a looping model
  makes it large; nothing compares it).

### 2a. ATEM channel framing (reasoning checkpoints)

Some checkpoints (Muse-Glimmer) are channel models: `<|start|>assistant to=user<|message|>`
carries the answer, `assistant to=self` carries the reasoning, and the end markers
(`<|eom|>`, `<|eot|>`) are **special tokens**, so `skip_special_tokens=True` drops them
and the channel *headers* survive as literal text. Such a model also **re-emits** its
answer after looping into reasoning, so:

| stream shape | what the answer is |
|---|---|
| `…to=user<answerA> … to=self<reasoning> … to=user<answerA>` | `answerA` (first **complete** channel: another header follows it) |
| `…to=self<reasoning> … to=user<answerA` (budget ran out) | `answerA` (the lone channel is still the answer) |
| no channel header at all | the raw decode, unchanged |

The last answer channel is **not** trustworthy: the token budget can cut it
mid-answer (measured on Muse: `PARADOX_ANTINOM` for `PARADOX_ANTINOMY`). The rule is
implemented once per language and both are pinned by tests:
`fsi::atem::SelectAnswerChannel` (C++, shared by FSI/CODE/DET) and
`muse_golden_oracle.select_answer_channel` (Python capture). At the capture side the
channel text replaces the raw stream before `extract()`, so `expected` is exactly what
the verifier extracts from the same decode.

**The framing is part of the prompt.** Muse's chat template renders
`Reasoning strength: <reasoning_strength>.` into the system block, defaulting to
`high`, and the strength decides what the answer channel says: at `high` the
extraction read the prompt's numeric echo (`Balance_Alpha=100000000`), at `low`
all three answer channels are the canonical formula. Its capture therefore
passes `reasoning_strength: low` via `template_kwargs`; the kwarg is part of the
captured `input_ids`, so the converted model is replayed at the same strength and
the gate stays a parity check. Note `low` does **not** stop the channel loop (the
captured raws still hold 12/7/37 answer channels in 512 tokens) — the
first-complete rule above is what makes the repetition harmless, and a longer
budget is not a substitute for it (R21's 1024-token retry burned 1.5 h).

### 3. Run

```bash
lsxbenchmark --model <vault-model-root> --fsi-selfcheck   # model type from the dir; forces kOff
ctest --test-dir build/linux-debug -L "^model-<sanitised id>$" -j 1
LSX_FSI_GOLDEN_DIR=<dir> <test-binary>                    # ad-hoc golden
```

`lsxbenchmark` takes `--model <root>` (the artifact model directory, not a
type); the type comes from the converted `model.index.json`.

## Extraction / canonicalization contract

`ExtractFsiFormula(kind, anchor, raw)` is pure host code
(`libs/lsxcommon/src/fsi_selfcheck.cpp`):

- Strip everything before the last `</think>` (reasoning CoT can hold competing
  formulas); unfence ``` blocks.
- Pick the **first** line where the anchor is directly followed (spaces allowed)
  by `=` (arithmetic) or a comparison operator; fall back to the first line
  containing the anchor.
- Arithmetic RHS is parsed and re-printed with minimal parentheses and
  equal-precedence chains left-associated, so association-only variants compare
  equal: `CF*((A)/(B))` == `CF*(A)/(B)`, `a*(b/c)` == `(a*b)/c`, `a-(b-c)` ==
  `a-b+c`. Each rewrite is an exact algebraic identity; commutativity is **not**
  applied. The `expected` is canonicalized by the same function.
- Comparison answers are whitespace-normalized and bounded to
  `anchor operator identifier`.

**Fragility to know:** the "first anchor+`=` line" rule can latch onto a reasoning
line that echoes the prompt (e.g. `Balance_Alpha = 100000000`), so a numeric
change that shifts greedy decoding can flip a case even when the model reasons
correctly. If a case fails this way, inspect `raw` before assuming a kernel bug.

## Common mistakes

- Extending/changing `SelfCheck` or `RunParisSelfCheck` to "share" FSI work
  (violates every decoupling invariant).
- Adding a per-family `test_<family>_fsi_selfcheck.cpp`, hand-writing
  `add_test` / `set_tests_properties`, or editing `Suites()` instead of the
  manifest + `lsx_add_parity_gate` (the registration is generated).
- Reusing `test_<family>_selfcheck` or its target for FSI.
- Encoding the prompt with the raw body because `chat_template.jinja` was not
  loaded (granite/gemma/nemotron/GLM/Qwen).
- Expecting the prompt template to equal the golden — the golden is the source
  model's own answer.
- Running the verifier at `kAuto` or comparing logits/timings; FSI compares
  answer text at `kOff`.
- Treating a real converted-model divergence as a gate artifact. FSI failures
  found the Nemotron quantization divergence and the GLM-5.3-Flash DSA
  self-only-attention bug — investigate the runtime/model, do not loosen the gate.

## Verification

```bash
ctest --preset linux-debug -R test_fsi_selfcheck                 # host unit tests (fast)
ctest --test-dir build/linux-debug -L "^model-<sanitised id>$" -j 1  # this model
ctest --preset linux-debug-inference -R "_fsi_selfcheck"         # EVERY model: infra only
ctest --preset linux-debug -R "test_model_suite_guard|test_ctest_labels_guard"
```

Green means: host unit tests pass, the family target PASSes on the converted
model, and both guards are green. Findings (capture feasibility, per-model
recipes, resolved divergences) are recorded in
`docs/FSI_SELFCHECK_FINDINGS.md`.

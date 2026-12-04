# qwen4-35b-a3b

Status: **ingested, two open items** (2026-12-04). RTX 5090, NVFP4 profile,
62.8 GB artifact at `Qwen/Qwen4-35B-A3B/nvfp4` (the dense side carries a residual
NVFP4 plane). CODE/DET/MCP pass, SelfCheck "Paris" is bit-exact x3, perf is
74.64 t/s. Open: `R1` (two measured FSI near-ties) and `R2` (a >38-logit tool
round-trip divergence).

## R1 — FSI-01/02 are red on measured near-ties (0.125 and 1.375 logits)

FSI-03 passes. Both failing cases were measured at their exact fork with
`tools/qwen4_fork_probe.py`, in one model load:

| case | fork text | source choice | engine choice | margin |
|---|---|---|---|---|
| FSI-01 | after `PV=` | `2` +24.125 | `CF` +24.000 | **0.125** |
| FSI-02 | after `Balance_Alpha=((((100000000*` | `Rate` +26.000 | `1` +24.625 | **1.375** |

FSI-01 is the tightest fork anywhere in this matrix, and note which way it moved:
the golden holds the NUMERIC substitution (`PV=2500000*...`) while the prompt's own
`Expected Template` shows the SYMBOLIC form (`PV=CF*((1-exp(-r*n))/(1-exp(-r)))`)
and says "using the exact variable names provided". Before the residual plane the
engine answered numerically; with the plane it answers symbolically, i.e. it now
follows the template it was given. Across the corpus 33 of 38 models answer
symbolically and all three Qwen members answer numerically.

## R1 detail — the FSI-02 fork, as originally measured

The gate asks for the symbolic expression
`Balance_Alpha=(((100000000*Rate_A)-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C`. The
engine emits the same arithmetic with the values substituted
(`...*1.083541)-0.0005)*83.152402...`). FSI-03 passes.

**Measured fork** (teacher-forced through the source bf16 checkpoint on the
golden's own prefix `Balance_Alpha=(((100000000*`, `tools/qwen4_parity_probe.py`):

| candidate | logit | |
|---|---|---|
| `Rate` | **+26.000** | the source's choice |
| `1` | **+24.625** | the engine's choice |
| `Balance` | +18.500 | |
| `0` | +17.125 | |
| `((` | +16.875 | |

margin **1.375**. With the engine's prefix (`...*1.0`) the source commits to the
numeric path at margin 12.5, so the answer contains exactly **one** narrow fork —
it is not a drifting sequence, and it is not a >10-logit kernel bug.

Per the stage-2 decision table this is the borderline band: 4-bit body error on a
genuinely narrow margin. The documented remedy is a **residual plane** on the
cheap placements (attention / dense projections), and it has **not** been
attempted. The stage-2 note is explicit that an HF-side simulation is only
qualitative, so the placement has to be re-converted and probed in this engine —
budget ~2× the plane's bytes and a re-seed of the perf rows.

Not debt: the golden exists and the gate runs. The matrix row says 2/3.

## R2 — the tool round-trip is red on a >38-logit divergence (NOT a tie)

**This supersedes an earlier, wrong reading.** R2 was first filed as "the source's
own top-1 and top-2 are tied at 0.000000", measured at the FIRST generated
position. That number is real but it is irrelevant: at position 0 the two
candidates are `about` / `for`, a paraphrase between near-equal continuations of
"I'll call the tool." The format decision happens 17 tokens later, after
`<tool_call>\n<function`, and it is emphatically not tied.

Measured with `tools/qwen4_fork_probe.py` (source bf16, teacher-forced at the
source's own 21-token prefix):

| candidate | logit | |
|---|---|---|
| `=get` | **+38.250** | the source's choice |
| `=` | +21.125 | |
| `)get` | +19.125 | |
| `=create` | +18.625 | |

margin **17.125** — the BUG class by the stage-2 decision table, not noise.

The engine instead emits `<function_calls>\n<invoke name="get_weather">...`, an
Anthropic-style block. `<function_calls>` and `<invoke` are **not in the
vocabulary** (checked against the artifact's `tokenizer.json`), so that dialect is
assembled from subwords: the model renders the right `<tool_call>` marker and then
invents a foreign body, and repeats it twice.

**Cross-check, because the source's +38 was measured at the SOURCE's prefix while
the engine answered at ITS prefix** (the two diverge at generated index 4:
`about` vs `for`, a benign paraphrase). `tools/qwen4_tool_crosscheck.py`
teacher-forces the ENGINE's exact 21 ids through the source, and the source still
puts `=get` first at **+38.250 (margin 18.500)** with `_calls` **outside the
top 5**. So this is not drift: given identical history the source holds a
confident preference the engine loses. A >38-logit flip is outside what a
validated 4-bit body produces (this artifact's measured base relL2 is 0.093).

Open, not explained. The next step is localising WHERE the logits diverge along
that exact 21-token prefix (per-layer hidden-state comparison against the source,
the same procedure the ingestion's stage-2 used), starting with the positions the
dense plane touched: the LM head is BF16 and untouched, so fsi/attention is where
to look. Until then this entry stays red and no gate claims otherwise.

## R3 — the declared 1 048 576-token window is not shipped

The checkpoint declares `max_position_embeddings: 1048576`. We ship and verify
**262 144** (`kMaxContext` in `qwen_moe_exp_inference.h`, the same policy as the
qwen3.8-flash-next sibling). The larger window's indexer and KV state were not
measured; the per-token arena and QSA state would grow ~4×.

## Closed here (for the record)

- The Qwen4 template renders the first system message as its **own** turn after
  the tools preamble; folding it in (the 3.8 shape) makes the model answer in a
  foreign tool format. Fixed, pinned in `test_qwen_tool_framing`.
- `EmitArtifact` failed when a converter had already written the tokenizer /
  template into its own artifact (`from == to`), after the conversion. Fixed in
  `libs/lsxstorage/src/artifact_writer.cpp`, pinned.
- The preflight looked for the tokenizer only at the checkpoint root, where this
  release keeps a `tiktoken.model` reference encoder. Fixed to search
  `kQwen4TokenizerSubdir` first — the constant the converter reads.
- A failing assertion in the selfcheck driver leaked the loaded model (17.7 GiB
  here) into the next case, which then OOM'd inside the decode. Fixed with an
  RAII handle (`tests/test_loaded_model.h`), pinned.

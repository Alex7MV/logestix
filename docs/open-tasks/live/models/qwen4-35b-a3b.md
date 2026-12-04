# qwen4-35b-a3b

Status: **ingested, one open parity item** (2026-12-04). RTX 5090, NVFP4
profile, 58 GB artifact at `Qwen/Qwen4-35B-A3B/nvfp4`.

## R1 — FSI-02 is red on a 1.375-logit fork (symbolic vs numeric form)

The gate asks for the symbolic expression
`Balance_Alpha=(((100000000*Rate_A)-Slip_A)*Rate_B-Slip_B)*Rate_C-Slip_C`. The
engine emits the same arithmetic with the values substituted
(`...*1.083541)-0.0005)*83.152402...`). FSI-01 and FSI-03 pass.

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

## R2 — the tool round-trip is red on a zero-margin tie

`test_qwen_moe_v4_selfcheck`'s tool case: the source emits the correct
`<tool_call><function=get_weather>...`, the engine answers `</think>` where the
source answers `The`, and **the source's own top-1 and top-2 are tied at the
same bf16 value**:

```
Simple  +21.625
The     +21.625   <- margin 0.000000
I       +18.500
Just    +18.250
</think> +18.125  <- what the engine chose
```

A 4-bit body moving a third candidate by 3.5 logits on a prompt whose top two
are indistinguishable is quantization noise on a coin-flip. The same residual
plane that R1 needs is what would move it; there is nothing else to fix, and the
prompt is byte-identical to the source's (verified against the checkpoint's own
jinja template and against the vendor's `encoding_qwen4.py`).

## R4 — the QSA indexer is loaded but never consumed, and its residual plane is dead bytes

`IndexerQkProj` is in `qwen4_exp_tensor_has_residual`, so the converter emits a
`self_attn.indexer.index_qk_proj.weight.res` record per QSA layer (10 of 40
layers, `[640, 2048]` -> ~7.4 MB per plane, ~7.4 MB total), but **nothing reads
it**: `qwen_moe_exp_load.h` has `indexer_qk` with no `indexer_qk_res`, and
`qwen_moe_exp_inference.cu` never references `indexer_qk` at all. The indexer
projection is uploaded (`qwen_moe_exp_load.cpp:643`) and then unused, so QSA runs
as dense attention rather than block-selected — inherited from the
qwen3.8-flash-next sibling, not introduced by this ingestion.

Cost today: ~7.4 MB of dead plane bytes on disk plus the resident base weight.
Not worth a 25-minute re-conversion on its own. The honest fix is one of two, and
whichever lands should be pinned by a guard that every emitted `.res` record has a
reader:

- implement the indexer block-selection path (the real feature, with its own
  perf row), or
- drop `IndexerQkProj` from `qwen4_exp_tensor_has_residual` and stop loading
  `indexer_qk` until something consumes it.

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

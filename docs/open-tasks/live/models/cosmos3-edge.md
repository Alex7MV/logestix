# Cosmos3-Edge (text tower) — open items

Model: `nvidia/Cosmos3-Edge`, ingested 2026-11-29 as `cosmos-edge` (family
`cosmos`, dense, bf16 profile). Report:
`docs/model-reports/2026-11-29-Cosmos3-Edge.md`. Matrix:
`docs/SELFCHECK_MATRIX.md` §2.

The row is green where the SOURCE let it be green: Paris SelfCheck ×3 bit-exact
(`logits_hash 5a15463afa4eef20`) and a harness-seeded perf row on a Jetson Orin
NX 16 GB (5.25 t/s auto / 5.26 t/s bit-exact, ttft ≈ 966 ms). Three gaps
remain, and none of them is a kernel question.

## R30 — the bf16 loader passed BF16 bits to an FP16 GEMV (CLOSED 2026-12-11)

The `int8-w8a16` work changed `UploadPlanes` to use the shared
`AppendStoredPlaneJobs` for every stored encoding. That helper correctly keeps
BF16 on families whose GEMV consumes BF16, but Cosmos' dense contract is FP16.
The BF16 tree therefore loaded with `kBF16` handles and produced newline garbage
on the RTX 5090 (`selfcheck_passed=false`, `fd0c328012642bfb`). The same wrong
dtype also hit the embedding and untied head.

- Root cause: `AppendStoredPlaneJobs` is not encoding-neutral for this family.
- Fix: Cosmos calls it only for an `I8` record (the one encoding it can pair
  with scales) and keeps the BF16→FP16 conversion for the 16-bit profile.
- TDD: `test_cosmos_dense_loader` first failed 11 dtype assertions (embed,
  head, and four projections × two layers); after the fix all pass.
- Real-weight verification on the present bf16 tree: SelfCheck ×3 bit-exact,
  `The capital of France is Paris.`, top-1 1784,
  `logits_hash=4ad91a97d085dfd9` — the hash the 2026-11-29 report recorded on
  the 5090. The sm_87 gate remains `5a15463afa4eef20`.

This also closed the Cosmos artifact-identity waiver: the present tree is now
verified. `artifact.fb` is `98ab03566cdc…`, 4408 bytes, tree 3 916 596 527
bytes, and `tools/store_drift.json` no longer carries the entry.

## R23 — FSI/CODE/DET goldens cannot be captured from this source

`golden_debt.{fsi,code,det}` in the manifest. **Measured, not assumed:** the
float32 source oracle (`tools/cosmos_oracle.py`, `--selftest` green) was run on
all nine prompts and the 4B checkpoint degenerates into a repeating run inside
roughly 40 tokens on every one:

```
FSI-TEST-01  -> '[F9-19911111111111111111111111111111…'
FSI-TEST-02  -> '[C, [],[],[],[],[],[],[],[],[],…'
CODE-TEST-01 -> '{ "root": "1", "2", "3", "3", "3", "3", …'
DET-TEST-03  -> '[CONTEXT]: [CONTEXT]: [CONTEXT]: [CONTEXT]: …'
```

So there is no formula, program or single-token answer to pin, and a golden
built from the prompts' Expected Template would record a template rather than
the model. Asking an *instruction* of the length this model follows does work
(`…what is the capital of France?` → `Paris` as the first content token), which
is why the SelfCheck probe is worded that way, but no instruction wording tried
produced a usable financial formula or program.

**What would close it:** a larger Cosmos3 checkpoint ingested into the same
family (the converter, loader and kernels are size-agnostic), or a
vendor-published reasoning sample for this checkpoint. Neither exists today, and
the honest state is debt with the raw streams preserved.

## R24 — MCP gate measured red (0/3)

`test_cosmos_dense_mcp_selfcheck` runs and fails, it does not skip. All three
JSON-RPC prompts get a markdown fence and then a byte-repeat run, so the gate
reports `diff='no JSON-RPC … payload'` with the raw stream attached. The failure
mode is the same source degeneration as R23, on a gate whose expected payload is
protocol-defined — which makes it the cleanest available measurement of how far
this checkpoint is from instruction-following.

**Not fixable on our side**: the golden is the protocol, and the model does not
emit it. Re-measure if a larger sibling is ingested.

## R25 — real-weight tool round-trip red

The converted model emits `<parameter=city="Paris">` where the checkpoint's own
template specifies `<parameter=city>` followed by the value on its own line, so
the shared parser (correctly) finds no call. `tool_roundtrip` is declared
`false` in the manifest for this row.

The renderer and the parser are NOT in question: `test_cosmos_tool_framing`
proves render+parse round-trip on a synthetic tokenizer, and it pins the
generation prompt this checkpoint actually uses
(`<|im_start|>assistant\n<think></think>`, no newline inside the closed block —
the shared Qwen renderer spells it differently and the engine now swaps the
suffix explicitly).

**What would close it:** a Cosmos3 checkpoint whose tool-calling fidelity is
better than 4B. The gap is the source's, and it is recorded rather than papered
over with a lenient parser.

## R26 — the `nvfp4` profile's SelfCheck is red on sm_120, and it is a tie, not a defect

The Blackwell profile (`<artifact root>/nvidia/Cosmos3-Edge/nvfp4`, 2.5 GiB,
codec mask 34 = bf16|nvfp4, target `nvidia:sm_120`) was converted 2026-11-29 and
taken through the whole lifecycle on an RTX 5090 32 GB. Its SelfCheck is
**measured red**, and the measurement says why:

| quantity | bf16 tree (same source) | nvfp4 tree |
|---|---|---|
| top-1 at the probe | 1784 `The` | 1044 `,` |
| margin over #2 | **0.181 nats** (`The` vs `th`) | 0.221 nats (`th` vs `The`) |
| logits cosine vs bf16, whole vocabulary | — | **0.9949** |
| logit difference vs bf16, std | — | **0.206** |
| teacher-forced at the same prefix | 8961 `capital` | 8961 `capital`, cosine **0.9982** |

The probe decides on a 0.18-nat preference between two tokenizations of the same
word (`The` / `th`), and the 4-bit body's own logit perturbation is 0.206 std —
larger than the margin. Teacher-forcing the prefix makes the two trees agree on
the next token, so nothing structural is wrong: the body, the fused q|k|v order,
the untied `lm_head` and the mRoPE-as-1D-RoPE claim all reproduce.

**What was tried, and why it is not the lever.** The residual plane (the protocol's
stage-2 fix) takes the per-projection reconstruction from relL2 0.0946 to 0.0090,
and that took the answer from garbage (`1044 ,`) to the tie (`1411 th`). A
DEPTH-2 stack — `.res` plus `.res2` — cuts the weight error another 10x
(0.00090) and moved the model-level cosine against bf16 by 0.99495 → 0.99511
(teacher-forced 0.998216 → 0.998237). That 10x buys nothing, which locates the
floor: it is the FP16 representation of the DEQUANTIZED weight (the bf16 tree
stores BF16→FP16 exactly), not the plane count. Depth 2 was therefore rejected —
it costs +0.84 GiB and one more GEMV pass per projection for +0.00002 cosine.
The machinery stays (converter `residual_planes`, loader `.res2` handles, forward
accumulate, `VramTensorPolicy::residual_planes`) and is TDD-covered, so a family
that needs the depth can ask for it.

**What would close it:** an FP32 accumulate across the planes in the neutral
`lsx_nvfp4` GEMM (today `RunWeightGemm` writes `__half`), so a dequantized weight
is not re-rounded to FP16 before the dot product. That is shared-layer work, not a
cosmos change.

**On this card the profile is also not a speed win**, which is worth stating
plainly: 2048-token decode is attention-bound for both trees (29.4 t/s each), and
at short context nvfp4 is only marginally ahead (235.7 vs 230.3 t/s at 16 tokens)
while using 1.2 GiB less. A 1.9B model fits either way on 32 GB, so `nvfp4` buys
memory here, not throughput — and it costs the SelfCheck. The `bf16` profile
remains the one that passes on every board.

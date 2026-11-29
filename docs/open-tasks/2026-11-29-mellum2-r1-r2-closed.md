# Mellum2-12B-A2.5B-Thinking — open items

*(No open items. R1 and R2 were closed on 2026-11-29; their records are below so
the measurements are not lost.)*

## Closed 2026-11-29

## Closed: FSI-01 was a near-tie decided by the 4-bit expert body (`R1`)

**Symptom.** FSI-01 asks for a formula and supplies both the symbolic template
(`Expected Template: PV=CF*((1-exp(-r*n))/(1-exp(-r)))`) and its numeric values.
The source checkpoint echoed the template; the engine inlined the constants
(`PV=2500000*((1-exp(-0.0835*7))/(1-exp(-0.0835)))`). FSI 2/3.

**Root cause, measured.** The gate replays the golden's own `input_ids`, so this
was never a framing difference. A teacher-forced comparison of the FULL logit
rows on those ids (`tools/mellum_fork_probe.py` for the source, `LSX_MELLUM_DUMP_LOGITS`
for the engine) put the engine 0.677 logits (1 sigma) from the source, while the
fork itself was a 0.62-logit gap between `CF` and `2` — a tie decided by
accumulated 4-bit error in the 11.09 B routed-expert body. The attention
projections already carried a residual plane and it did not move the answer,
which is what pointed at the experts.

**Fix.** A residual NVFP4 plane (`w - dequant(base)`) on the routed experts,
stored FAMILY-LOCALLY as `experts/layer_NNN/residual.arrow` in the same
`DenseNvfp4` schema with `.res` names — the shared `ExpertSchema` is untouched,
so no other family's expert store changes shape. The decode adds one more
batched GEMV per projection with `acc = true`.

**Result.** Engine-vs-source residual sigma **0.677 → 0.144** (4.7x), the fork
gap **−0.83 → +0.64** against the source's +0.62, and **FSI 2/3 → 3/3**. All
five gates green. Reconstruction of one expert's gate projection improves from
relL2 0.100 to 0.0076 (13x). Cost: the tree 7.0 → 14.0 GB, resident
7 144 → 13 417 MiB, 149 → 178 t/s at 128 tokens.

**Two further defects the more accurate model exposed** (both fixed in the same
commit, both would have shipped):

1. **The FP16 expert FFN intermediate overflows.** Measured at layer 26 of a
   128-token run: 1211 NaN + 1096 inf of 18 432 elements, max finite 45 184
   against the 65 504 ceiling — `silu(gate)*up` reaches ~1.4e4 and the down
   projection sums 896 of them. Fix: the flint/gemma power-of-two prescale (F32
   product → absmax → 1/alpha into FP16), with alpha folded into the **FP32**
   routed accumulate rather than back into FP16, which would undo it. Contract
   in `MellumFfnInvPrescale`/`MellumFfnPrescale`, unit-tested.
2. **The stream published the trailing EOS.** The shared contract is "stream ==
   `gen_tokens` minus its trailing EOS" (`lsx_moe_inference_pipeline.cu` checks
   EOS before `Emit`). `test_streaming_assert.h` caught it once the model began
   terminating on `<|im_end|>` instead of running to the budget.

**Lesson for the next ingestion.** A 4-bit body that is "good enough" for
SelfCheck/CODE/DET can still flip a 0.6-logit tie, and the only instrument that
sees it is a full-logit-row comparison against the source — top-1 equality does
not distinguish a near-tie from a structural defect.

## Closed: sliding layers kept full-length KV (`R2`)

The 21 sliding-attention layers attend only to the last `window` (1024)
positions, but stored every position and bounded the range at read time. At the
canonical 2048-token protocol that was 118 MiB and irrelevant; at the
checkpoint's 131 072-token ceiling it was **7.5 GiB of KV where 1.9 GiB
suffices** (the 7 full-attention layers still keep everything).

**Fix.** Position *j* of a sliding layer now lives in row `j % window`, in a
separate ring cache sized `window` rows per sliding layer; the full-attention
layers keep their absolute cache. `MellumKvRow(pos, ring_rows)` is exported and
used by BOTH the append and the read path, so the two cannot disagree, and the
launcher refuses `ring_rows < window` (a smaller ring would silently attend to
overwritten rows).

**Verification.** Two tests, because the risk of a ring is silently reading the
wrong rows: `mellum ring KV matches full-length KV inside the window` proves
equivalence at the last written position (which is the only position the engine
queries, since it decodes one token per step) after 2 and after 8 ring wraps; and
`mellum session keeps sliding-layer KV to the window, not the context` pins the
allocation (131 072-token session = one absolute cache + one window ring, and
`Bytes()` is < 1/3 of full-length-everywhere). **The real-weight
`logits_hash` is bit-identical before and after** (`6554bd3ed7f0d227`), so the
ring changes memory and nothing else.

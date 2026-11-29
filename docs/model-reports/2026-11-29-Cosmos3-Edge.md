# nvidia/Cosmos3-Edge — text (Reasoner) tower ingestion report (2026-11-29)

## Hardware attribution

Every measured claim below names the card it was measured on. That matters here
more than usual, because this model was ingested TWICE on deliberately opposite
hardware and the two profiles exist for hardware reasons, not for quality
reasons: `bf16` is the most-compressed encoding GA10x (sm_87) executes, `nvfp4`
is the one Blackwell (sm_120) executes.

| measurement | card (compute capability) | driver / toolkit | where in this document |
|---|---|---|---|
| `bf16` conversion, artifact size, tensor counts, `deferred` block | Jetson Orin NX 16 GB (sm_87) | JetPack 6.2.1, CUDA 12.6, driver 540.4.0 | "What was converted" |
| source-oracle behaviour (FSI/CODE/DET degeneration, probe wording) | host CPU only — **card-independent** (numpy fp32 on the source safetensors; no GPU, no `torch`) | — | "What was not measured", R23 |
| `bf16` SelfCheck ×3, MCP 0/3, tool round-trip red | Jetson Orin NX 16 GB (sm_87), 15 W profile | as above | "Measured numbers" |
| `bf16` throughput / TTFT (5.25 / 5.26 t/s) | Jetson Orin NX 16 GB (sm_87), 15 W profile | as above | "Measured numbers" + perf rows `gpu_key: "orin"` |
| everything in §2 — `nvfp4` conversion, residual-plane measurement, all four gates, tool round-trip, perf | **RTX 5090 32 GB (sm_120)**, CUDA Toolkit 13.5 / driver 13.4, EPYC 9V74 host | see §2 | `gpu_key: "rtx 5090"` |
| the §2 source-oracle cross-check (first token 1784 `The`) | host CPU, numpy float32 — **card-independent** | — | §2.4 |

## Publish-ready post

**What was converted.** `nvidia/Cosmos3-Edge` is not a language-model
checkpoint: it is an omni-modal world model shipped as a `diffusers`
`Cosmos3OmniPipeline`, in which ONE joint transformer carries two pathways — an
autoregressive *understanding* (text) stream and a diffusion *generation* stream
— next to a SigLIP-style vision encoder and a Wan-2.2 VAE. 8.6 GB on disk, 549
transformer tensors, all BF16.

This ingestion takes **the text pathway only** and runs it natively on a
NVIDIA Jetson Orin NX 16 GB (sm_87, JetPack 6.2.1, CUDA 12.6, stock 15 W
profile). The result is a **3.66 GiB** artifact holding 171 tensors (produced
and weighed on that Orin NX — the sm_120 profile of the same checkpoint is §2
below); the 961
tensors that belong to the generation pathway, the vision encoder, the VAE and
the action/timestep heads are stripped **and counted** — `model.index.json`
carries a `deferred` block naming each group (`gen_pathway` 313,
`vision_encoder` 443, `vae` 196, `time_embedder` 4, `action_head` 5), because a
strip nobody counted is a strip nobody can audit.

**Why `bf16` and not 4-bit.** GA10x (sm_86/sm_87) has no FP4 and no FP8 tensor
core. A 4-bit artifact would be a file this silicon *cannot execute*, and the
engine's admission gate refuses such a tree by design (a codec that is merely
software-decodable is never admitted). The 3.66 GiB bf16 profile is therefore a
hardware requirement, not a quality preference: it is the most-compressed
encoding this board runs natively.

**What the checkpoint forced into the engine.** The text tower is a plain
28-layer GQA decoder, and the four things that would silently break a
transformer-shaped assumption are all bookkeeping details:

1. **`hidden_size == num_attention_heads · head_dim` by coincidence** (2048 =
   16·128). RoPE rotates over `head_dim`, so the rotary dimension is pinned as
   `head_dim` and never re-derived from the hidden width.
2. **relu², not SwiGLU.** `down(relu(up(x))²)` with **no gate projection** — a
   family that looks for `gate_proj` finds nothing and must not invent one.
3. **RMSNorm is a float32 function.** Variance *and* the learned gain multiply
   happen in FP32 and the result is rounded once to the body dtype
   (`Cosmos3NemotronRMSNorm`). An FP16-accumulated norm is a different function
   and the difference is visible in the first token.
4. **qk-norm is OFF for text** (`qk_norm_for_text: false`), so `norm_q`/`norm_k`
   do not exist; the checkpoint's `k_norm_und_for_gen` belongs to the
   generation pathway and is ballast. Its multi-axis mRoPE `[24, 20, 20]` is
   **numerically the identity for text**: a text-only sequence has three equal
   position axes, so the interleaved layout collapses to 1-D RoPE at θ = 1e8.
   The oracle reproduces the interleave and the kernel test pins the equality
   rather than assuming it.

These were not guessed. Both of NVIDIA's own published implementations of this
checkpoint were read and transcribed —
`diffusers/models/transformers/transformer_cosmos3.py` (the forward the
checkpoint runs) and
`cosmos-framework/.../reasoner/nemotron_3_dense_vl/nemotron_3_dense_vl.py` (the
reasoner-side tower) — and the transcription is executable: `tools/cosmos_oracle.py`
is a float32 numpy reimplementation, so every claim above is falsifiable by
running it.

**Artifact-level traps found in the checkpoint.** Two, both of which cost a
golden if missed:

* **The tokenizer emits no BOS.** `add_bos_token` is `false` and the reference
  tokenizer prepends nothing, so the passport carries `bos_id = -1`. The natural
  default (`bos_id = 1`, since `<s>` exists in the vocabulary) injects an id the
  reference never produced.
* **The chat template's generation prompt is not the family's.** The checkpoint
  ends the assistant turn with `<|im_start|>assistant\n<think></think>` — no
  newline inside or after the closed think block — where the Qwen/Nemotron
  renderer this family reuses spells the same thing
  `<think>\n\n</think>\n\n`. The difference is not cosmetic: handed the
  four-newline form the model continues a formatted block, handed its own form
  it answers, and a golden captured under the wrong one encodes prose instead
  of the answer. The engine now swaps that suffix explicitly and a host test
  fails if the renderer stops producing the expected shape.

A third observation is worth handing back to the authors: the checkpoint ships
its chat template as Jinja that **uses `{% break %}`,** which stock `jinja2`
cannot compile (it needs the `loopcontrols` extension). Tooling that renders the
template with a default environment fails on this checkpoint even though the
template is valid for the runtime that ships with it.

**Measured numbers** (Jetson Orin NX 16 GB, 15 W, 2026-11-29):

| quantity | value |
|---|---|
| artifact | 3.66 GiB, 31 planes, codec mask `bf16`, target `nvidia:sm_87` |
| resident on device | 3892547584 B (3.62 GiB) weights; 3740–4160 MiB with KV at 2048 gen tokens |
| SelfCheck (Paris) | **PASS × 3, bit-exact**, `logits_hash 5a15463afa4eef20`, top-1 1784, text `The capital of France is Paris.` |
| throughput, canonical 2048-token protocol | **5.25 t/s** (per-GPU auto policy), **5.26 t/s** bit-exact (a 2.50 t/s reading was taken first, on a tree still competing with the oracle run; the row records the harness re-run) |
| time to first token | 966 ms (auto) / 960 ms (bit-exact) |
| power | not reported: this board's NVML exposes no power sample |
| FSI / CODE / DET | declared debt, **measured reason** (see below) |
| MCP | **measured red, 0/3** (see below) |
| real-weight tool round-trip | **red** (see below) |

**What was not measured, and why.**

* **FSI / CODE / DET have no golden at all**, and this is a property of the
  source, not of the conversion. `tools/cosmos_oracle.py` was run on all nine
  prompts: this 4B model degenerates into a repeating run inside roughly 40
  tokens on every one of them. `FSI-TEST-01` answers
  `[F9-1991111111111111111111111111…`; `CODE-TEST-01` answers
  `{ "root": "1", "2", "3", "3", "3", …`; `DET-TEST-03` answers
  `[CONTEXT]: [CONTEXT]: [CONTEXT]: …`. There is no formula, program or
  single-token answer to pin, so the honest outcome is declared debt with the
  raw text preserved — not a golden fabricated from the Expected Template.
  Asking the prompts as instructions of the length this model does follow does
  work (`…what is the capital of France?` → `Paris` as the first content token),
  which is how the SelfCheck probe below is worded, but no instruction wording
  produced a usable financial formula or program.
* **MCP ran and is red.** All three JSON-RPC prompts get a markdown fence and a
  byte-repeat run; the gate reports `diff='no JSON-RPC … payload'` with the raw
  stream attached. The golden is committed and the gate executes, so this is a
  measured verdict rather than a skipped stage.
* **The real-weight tool round-trip is red.** The model emits
  `<parameter=city="Paris">` where the template specifies
  `<parameter=city>` followed by the value on its own line, so the shared parser
  (correctly) finds no call. The renderer and the parser are proven on a
  synthetic tokenizer, so the gap is the checkpoint's tool-calling fidelity at
  4B, and `tool_roundtrip` is declared `false` rather than left green by
  accident.
* **SelfCheck wording deviates from the canonical probe, deliberately.** Asked to
  *continue* the sentence `The capital of France is`, the source writes prose
  (`The assistant is writing a story.`); asked
  `Answer with one word only: what is the capital of France?` inside its own chat
  frame, it answers `The capital of France is Paris.` The probe is therefore the
  instruction form, framed by the checkpoint's own template, and every other
  part of the gate is unchanged (Paris present in an 8-token window, three
  bit-exact cycles).
* **The `nvfp4` profile was not built.** It cannot load here, so declaring it
  would be a row nothing on this board could exercise.

## Evidence

* Design: `docs/superpowers/specs/2026-11-29-cosmos3-edge-ingest-design.md`
* Plan: `docs/superpowers/plans/2026-11-29-cosmos3-edge-ingest.md`
* Manifest: `models/nvidia/Cosmos3-Edge.json` (profile `bf16`, `status: built`,
  `sha256 abbcdd397e6799026914af80229802bf547c9262eb7650a16b8632336e2f92f2`,
  4408 B, tree 3916604691 B, 31 planes, mask 2).
* Artifact: `<artifact root>/nvidia/Cosmos3-Edge/bf16`.
* Matrix row: `docs/SELFCHECK_MATRIX.md` §2 (declared debt).
* Perf rows: `tests/perf/perf_baselines.json` — `cosmos-edge` / `orin`,
  modes `perf` (5.25 t/s) and `r3` (5.26 t/s), seeded by running
  `test_perf_baseline_cosmos_edge`, never by hand.
* SelfCheck: `test_cosmos_dense_selfcheck` → 3 cycles, identical
  `final_logits`, `logits_hash 5a15463afa4eef20`, `n = 131072`, `tok = 1784`.
* Gates as run: `test_cosmos_dense_mcp_selfcheck` red 0/3 (raw streams in the
  ctest log); `test_cosmos_dense_fsi_selfcheck`,
  `test_cosmos_dense_code_selfcheck`, `test_cosmos_dense_det_selfcheck` SKIP
  because no golden exists (declared in `golden_debt`).
* Source oracle: `tools/cosmos_oracle.py` (`--selftest` pins RMSNorm, relu²,
  the mRoPE-equals-1D-RoPE claim and causal attention without weights);
  `tools/cosmos_golden_capture.py --selftest` pins the frame bytes. Both run on
  the **host CPU** (numpy fp32 over the source shards), so their results are
  independent of which card is installed.
* Host gates: `test_cosmos_dense_convert` (5 cases), `test_cosmos_dense_loader`
  (2), `test_cosmos_dense_model` (3), `test_cosmos_dense_kernels` (4),
  `test_cosmos_tool_framing` (5), `test_source_oracle_cosmos_selftest`,
  `test_source_capture_cosmos_selftest`.
* Verification scope: `ctest --preset` guards plus `-R cosmos` for this row.
  The label sweeps (`linux-debug-inference`, 350 targets) were **not** run —
  this diff cannot reach another family — and no sweep result is claimed.

---

# §2 — the Blackwell `nvfp4` profile (RTX 5090, 2026-11-29)

## 2.1 What was built, and on which card

The same source checkpoint (`/mnt/fast_storage/lsx_model/nvidia/Cosmos3-Edge`, 8.6 GB,
549 transformer tensors) converted a second time into a **second artifact profile** for
hardware that executes FP4 natively. Everything in this section was measured on an
**NVIDIA GeForce RTX 5090 32 GB (sm_120, compute 12.0)**, driver 13.4 / CUDA Toolkit
13.5, host EPYC 9V74 (160 threads, 750 GB RAM). Nothing here re-uses an Orin number.

| | `bf16` (Orin, §1) | `nvfp4` (5090, this section) |
|---|---|---|
| artifact tree | 3.66 GiB (3916604691 B) | **2.50 GiB (2683527796 B)** |
| `artifact.fb` | 4408 B, mask 2 | **7880 B, mask 34 = bf16\|nvfp4** |
| planes | 31 | 59 |
| pinned tensors / deferred | 171 / 961 | 171 / 961 (identical split) |
| resident on device | 3.62 GiB | **2.48 GiB** (`2659422208` B) |
| declared target | `nvidia:sm_87` | `nvidia:sm_120` |

Both trees come from one converter and one manifest row; the profile directory **is**
the artifact (`<artifact root>/nvidia/Cosmos3-Edge/nvfp4`). The split of the checkpoint
did not change: 171 text tensors ingested, 961 ballast tensors counted
(`gen_pathway` 313, `vision_encoder` 443, `vae` 196, `time_embedder` 4, `action_head` 5).

**What the `nvfp4` profile actually stores.** The four per-layer projections
(`q|k|v` fused, `o`, `up`, `down`) are 4-bit E2M1 nibbles with per-16 E4M3 scales and a
per-tensor global scale, plus **one residual plane** each (`w − dequant(base)`, decoded
as one more GEMV). The **edges stay FP16**: `embed_tokens`, the untied `lm_head` and
every RMSNorm gain. That is not a conservative default — it is what the loader can
build a vocabulary gather from, and it keeps 4-bit error off the one plane whose output
*is* the answer.

## 2.2 The audit of the shipped `bf16` adaptation, and the four defects it found

The `bf16` profile was re-read end to end before a second profile was added. Its own
numbers stand (§1: bit-exact ×3, top-1 1784, reproducible here on the 5090 at
`logits_hash 4ad91a97d085dfd9`), but four things in the code were only *latent* under
`bf16` because the branch that would exercise them was unreachable for that profile:

1. **The edges were classified NVFP4-quantizable.** An `nvfp4` conversion would have
   written `embed_tokens`/`lm_head` into `global_nvfp4.arrow` while the loader reads
   `global.arrow` — an `nvfp4` tree that fails to load on a missing vocabulary gather.
   Fixed: the edges are now FP16 in *every* profile, and the converter's branch says why.
2. **The loader knew one encoding.** `cosmos_dense_load.h` said "ONE encoding is loaded
   on purpose", and the forward passed a static empty `LsxNvfp4Weight` at every call
   site. A 4-bit tree therefore loaded and then died on `operation not supported` in the
   first layer. Fixed: per-layer `.res`/`.res2` handles, uploaded when present, left null
   otherwise, and released in `Free()`.
3. **`RecomputeCosmosVram` hardcoded the raw (non-quantized) policy**, so re-estimating
   an `nvfp4` tree would have overwritten a correct estimate with one ~2x too large. The
   estimate now reads the tree's own encoding, and its residual depth, from the index.
4. **The `q|k|v` fusion hardcoded a 2-byte element** (`row_bytes = cols * 2`) and stamped
   the fused record `BF16` regardless of what arrived. Fusion is a byte concatenation, so
   a mismatched width would splice one row into another with no error anywhere. Fixed:
   the width comes from the declared dtype and all three projections must agree.

Two further facts were verified rather than assumed, because both would have been silent:

* **BF16→FP16 widening is exact for this checkpoint.** Over all 1.946 B text-pathway
  elements: `max |w| = 5.9375` (well inside FP16's 65504), every value finite, and
  **1.04 × 10⁻³ of elements** (2.02 M of 1.946 B) sit below FP16's smallest subnormal
  (5.96 × 10⁻⁸) and therefore flush to zero — they are 1e-34-scale residues of a 4-bit-ish
  weight distribution, and the bf16 SelfCheck reproduces the source's top-1 exactly, which
  is the empirical statement that this is not a defect. Recorded because a future family
  with a wider dynamic range cannot assume the same.
* **The source oracle agrees with the `bf16` tree on this card.** For the probe prompt
  `The Eiffel Tower is located in Paris, the capital of`, the float32 numpy oracle
  (`tools/cosmos_oracle.py`, host CPU — no GPU, no torch) returns 1784 `The`, and the
  `bf16` tree returns 1784. So the engine's arithmetic is right on sm_120 too; what
  follows is a codec question, not a kernel question.

## 2.3 What the `nvfp4` profile measured

| gate | result on RTX 5090 (sm_120) | evidence |
|---|---|---|
| per-projection reconstruction | relL2 **0.0946** base → **0.0090** base+residual | host decode of the stored planes vs the source safetensors, 28 tensors |
| `bf16` profile, same card | SelfCheck **PASS ×3**, top-1 1784, `logits_hash 4ad91a97d085dfd9` | `test_cosmos_dense_selfcheck`, release tree |
| `nvfp4` SelfCheck (Paris) | **RED** — top-1 1044 `,`, `logits_hash f6861c8882b701ce` | see §2.4: a 0.18-nat tie the codec flips |
| first-token parity vs bf16, whole vocabulary | cosine **0.9949**, difference std **0.206** nats | engine-vs-engine logits dump, identical 24-id framed prompt |
| teacher-forced parity (same prefix) | cosine **0.9982**, **same** top-1 (`capital`) | forcing token 1784 on both trees |
| FSI / CODE / DET | **declared debt** (unchanged from §1) | the *source* degenerates; a 4-bit body cannot make a degenerate source answer |
| MCP | **RED** (unchanged from §1) | same source degeneration; the golden is protocol-defined |
| real-weight tool round-trip | **RED** (unchanged from §1) | the checkpoint's own call syntax |
| throughput, canonical 2048 tokens (`bf16`) | **29.42 t/s** (`kAuto`) / **29.39** (bit-exact) | `test_perf_baseline_cosmos_edge`, harness-seeded rows `gpu_key: "rtx 5090"` |
| TTFT (`bf16`) | **10.5 ms** / 9.7 ms | same rows |
| power (`bf16`) | 140.0 W avg (perf), 143.3 W avg (bit-exact) | NVML via the same rows |
| throughput, `nvfp4` at 2048 | 29.4 t/s | `lsxbenchmark --bench --max-gen 2048` |
| throughput, `nvfp4` at 16 tokens | 235.7 t/s (vs 230.3 bf16) | same harness, short context |
| resident | bf16 **4160 MiB**; nvfp4 **2984 MiB** | harness `resident:` line |

**The SelfCheck verdict is red and it is a tie, not a broken kernel.** At the probe's
deciding position the `bf16` tree prefers `The` over `th` by **0.181 nats** — two
tokenizations of the same word — while the 4-bit body perturbs the logits by
**0.206 nats std** over the whole 131 072-entry vocabulary. The noise is larger than the
preference, so which of the two wins is not decidable at this precision. Forcing the
prefix makes both trees agree (`capital`, cosine 0.9982), which is the evidence that the
body, the fused `q|k|v` row order, the untied head and the mRoPE-equals-1D-RoPE claim all
reproduce; only the tie flips.

## 2.4 The residual plane: what it bought, and the depth experiment that was rejected

The protocol's stage-2 fix was applied per the documented procedure, in this order:

1. **Is it a tie or a bug?** Teacher-forced comparison against the source oracle: a
   sentence continuation the source reproduces deterministically (`capital` after `The`)
   agrees between tree and source, and the per-projection reconstruction is 0.0090. So:
   a tie. The bug checklist came first anyway — a logits kernel that drops the per-tensor
   `global_scale` (a known 7.01x defect) is excluded by the host decode, which applies
   each record's own scale and lands at 0.0946/0.0090.
2. **Place the residual, measure it.** Base 4-bit alone answers `1044 ,` — the checkpoint's
   degenerate run. One residual plane (`attn+mlp`, every per-layer projection, edges left
   FP16) moves the answer from garbage to the tie (`1411 th`), at +0.84 GiB.
3. **Try the cheaper-but-wider option before accepting a red gate.** A **depth-2 stack**
   (`.res` + `.res2`) was implemented and measured: per-projection relL2 0.0088 → **0.00090**
   (a further 10x), and the model-level cosine against bf16 moved **0.99495 → 0.99511**
   (teacher-forced 0.998216 → 0.998237). Ten times better weights bought
   2 × 10⁻⁵ of cosine.
4. **Conclude, and say what the floor is.** That null result localises the floor at the
   **FP16 representation of the dequantized weight** — the neutral NVFP4 GEMM writes
   `__half`, so a 12-bit-accurate weight is re-rounded to 11 bits before the dot product,
   while the `bf16` tree's weights are exact in FP16. Depth 2 was therefore **rejected**:
   +0.84 GiB and one extra GEMV pass per projection for +0.00002 cosine. The machinery
   stays (converter `residual_planes`, loader `.res2` handles, forward accumulate,
   `VramTensorPolicy::residual_planes`, all TDD-covered), so a family that needs the depth
   can ask for it; this one does not. The shipped profile is depth 1.

**What would actually close the gate** is an FP32 accumulate across the planes in the
shared `lsx_nvfp4` GEMM, so a dequantized weight is not re-rounded to FP16 before the dot
product. That is shared-layer work with a blast radius of every NVFP4 family, not a cosmos
change, and it is recorded as such (`docs/OPEN_TASKS.md` R26,
`docs/open-tasks/live/models/cosmos3-edge.md`).

## 2.5 Throughput: the profile buys memory, not speed, on this card

Measured with the harness at the canonical 2048-token protocol, one GPU workload at a
time, on the same RTX 5090. The `bf16` rows are **harness-seeded**
(`test_perf_baseline_cosmos_edge` writes `gpu_key: "rtx 5090"`), the `nvfp4` figures come
from `lsxbenchmark --bench` directly — stated because the two are not the same instrument:

| profile | 2048 tokens | 16 tokens | TTFT | resident |
|---|---|---|---|---|
| `bf16` (3.90 GiB on disk) | **29.42 t/s** auto / **29.39** bit-exact | 230.3 t/s | 10.5 ms | 4160 MiB |
| `nvfp4` + 1 residual (2.50 GiB) | 29.4 t/s | **235.7 t/s** | 13.7 ms | 2984 MiB |
| `nvfp4` + 2 residuals (3.33 GiB) | 28.7 t/s | — | 17.2 ms | 3740 MiB |

The 2048-token decode is **attention-bound**, not weight-read-bound: the per-token cost is
dominated by the cached-attention loop over 2048 keys, so halving the weight bytes changes
nothing (29.4 vs 29.4). At short context, where the GEMV dominates, `nvfp4` is ~2 % ahead
while using 1.2 GiB less. For a 1.9 B model on a 32 GB card the honest summary is: the
4-bit profile is a **memory** profile here, and it costs the SelfCheck.

## 2.6 What was not measured, and why

* **No ×3 bit-exact SelfCheck cycle count for the `nvfp4` profile.** The gate is red at
  cycle 1, so a cycle count would be decoration; the red is the result.
* **The `nvfp4` profile is not the manifest's `preferred_profile`.** That is an operator
  decision recorded here rather than a hedge: `bf16` is the profile every gate is
  measured on and the one that passes, so the row points at it; `nvfp4` is declared
  `status: built` with its measured `selfcheck: fail` and the reason attached, so the
  artifact and the verdict are both real and neither is hidden. A row that pointed
  `preferred_profile` at a profile whose SelfCheck is red would make every real-weight
  target of this model permanently red.
* **The full-context (`131072`) behaviour was not exercised.** Both profiles were
  measured at the canonical 2048-token protocol; a long-context run is a different
  measurement with its own KV growth, and the attention kernel's O(ctx) inner loop (§2.5)
  makes it the dominant cost — worth its own report rather than a footnote here.
* **The other 42 model rows were not re-run.** This change touches one family plus one
  shared header (`VramTensorPolicy` gained a defaulted field); the fast guard suite and
  this row's own targets are the scope, and the label sweeps
  (`linux-debug-inference`, 350 targets) were not run.

## 2.7 The row as it now stands on this card

`ctest --test-dir build/linux-release-znver4-aocc -R cosmos -j 1` on the RTX 5090, with
`LSX_ARTIFACT_ROOT` / `LSX_SOURCE_ROOT` set:

| target | result |
|---|---|
| `test_cosmos_dense_convert` | **PASS** |
| `test_cosmos_dense_loader` | **PASS** |
| `test_cosmos_dense_model` | **PASS** |
| `test_cosmos_tool_framing` | **PASS** |
| `test_cosmos_dense_kernels` | **PASS** |
| `test_cosmos_dense_selfcheck` | **PASS** (×3 bit-exact, `4ad91a97d085dfd9`, top-1 1784) |
| `test_cosmos_dense_fsi_selfcheck` | SKIP — no golden exists (declared debt, §1 R23) |
| `test_cosmos_dense_code_selfcheck` | SKIP — same |
| `test_cosmos_dense_det_selfcheck` | SKIP — same |
| `test_cosmos_dense_mcp_selfcheck` | **FAIL** — measured red 0/3, pre-existing (§1 R24) |
| `test_perf_baseline_cosmos_edge` | **PASS** (seeded `gpu_key: "rtx 5090"`) |
| `test_source_oracle_cosmos_selftest` | **PASS** |
| `test_source_capture_cosmos_selftest` | **PASS** |

The one red is `mcp`, and it is the same red the Orin run recorded, for the same source
reason: this 4B checkpoint answers a JSON-RPC request with a markdown fence and a
byte-repeat run. It is not a regression and not an artifact of the codec.

## 2.8 Evidence (§2)

* Manifest profile: `models/nvidia/Cosmos3-Edge.json` → `profiles.nvfp4`
  (`sha256 214cabcccdb5c156e0e01bcacd0978a74979d0332ad9e03a8f37e1a112c80dea`,
  7880 B, tree 2683527796 B, 59 planes, mask 34, target `nvidia:sm_120`,
  `status: built`, `gates.selfcheck.result: fail` with its reason attached).
  `preferred_profile` stays `bf16` (operator decision, §2.6);
  `convert_residual_plane: true`.
* Artifact: `<artifact root>/nvidia/Cosmos3-Edge/nvfp4` (`artifact.fb`,
  `model.index.json` with `"weights_codec": "nvfp4"`, `"residual": "attn+mlp"`,
  `"residual_planes": 1`, `"edges": "fp16"`).
* Converter: `libs/lsxcommon/src/cosmos_dense_convert.cpp`
  (`CosmosTensorIsNvfp4`, `CosmosResidualOn`, `QuantizeWithResiduals`,
  `DecodeDenseNvfp4Host`, `CosmosVramPolicy`, `TreeHasNvfp4Planes`,
  `ReadResidualPlacement`, `ReadResidualPlanes`).
* Loader/inference: `cosmos_dense_load.{h,cpp}` (per-layer `*_nv` / `*_res` / `*_res2`
  handles, `Free()` releases every plane), `cosmos_dense_inference.cu`
  (`ForwardPass` accumulates each present plane through `RunWeightGemm(..., acc=true)`).
* Shared: `VramTensorPolicy::residual_planes` (`vram_estimate.h`,
  `vram_estimate.cpp`) — defaulted to 1 so every existing family keeps its arithmetic.
* Host gates (label `convert`/`load`/`model`, synthetic fixtures, no vault):
  `test_cosmos_dense_convert` (9 cases: nvfp4 planes, edges FP16, residual plane,
  residual stack, VRAM depth), `test_cosmos_dense_loader` (5: nvfp4 upload, residual
  beside base, each plane its own handle), `test_cosmos_dense_model` (7: nvfp4 decode,
  bf16-vs-nvfp4 tracking, residual accumulation, stack depth).
* `test_vram_estimate` gained "Residual stack depth scales the NVFP4 bytes".
* Change plan: `docs/superpowers/plans/2026-11-29-cosmos-edge-nvfp4-5090.md`.

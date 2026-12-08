# medgemma-2-e4b-it in `int8-w8a16` on a Jetson Orin NX 16 GB — design

Status: **proposed** (operator approved the acceptance set on 2026-12-07:
the same bar as the NVFP4 row, DET-02 carried as recorded debt)
Date: 2026-12-07
Branch: `feat/medgemma-2-e4b-int8-orin`
Target box: NVIDIA Jetson Orin NX 16 GB — `sm_87`, aarch64, JetPack 6.2.1,
CUDA 12.6 (nvcc V12.6.68), driver 540.4.0, stock **15 W** profile.
Measured on the board before any code: `cudaMemGetInfo` free **13.75 GiB** of
**15.29 GiB** unified, `sharedMemPerBlockOptin` 166 912 B, `cc 8.7`.

## Intent

`google/medgemma-2-E4B-it` is **already ingested** in this tree as an NVFP4
artifact measured on an RTX 5090 (`models/google/medgemma-2-E4B-it.json`, report
`docs/model-reports/2026-12-06-MedGemma-2-E4B-IT.md`, SelfCheck/FSI/CODE/MCP
green, DET 2/3 as debt). That artifact **cannot run on this board**: GA10x has no
FP4 and no FP8 tensor core, so `CheckCodecs` refuses `nvfp4` on `sm_87` and the
only densest encoding this silicon executes is `int8-w8a16`.

The work is therefore a **second profile of an existing model**, not a new
architecture:

- new artifact under `$LSX_ARTIFACT_ROOT/google/medgemma-2-E4B-it/int8-w8a16/`,
  converted on the board;
- the same `kType`, converter, loader, kernel set and lifecycle body, taught to
  carry the per-channel INT8 plane **alongside** the NVFP4 one;
- the full lifecycle proven on the board: SelfCheck ×3, FSI / CODE / DET / MCP,
  perf rows, report.

Why this shape: the gemma dense family has **no `int8-w8a16` path at all**
(`gemma_dense_convert.cpp` / `gemma_dense_load.cpp` / `gemma_dense_inference.cu`
are NVFP4-only, and `--codec-profile` refuses the `gemma4-dense` pipeline by name).
The neutral infrastructure is ready and already carries three int8 families
(`phi-4`, `qwen3.5-9b`, `granite-switch-4.1-8b`) plus `cosmos-edge`:
`int8q::RunInt8QuantizePerChannel` / `QuantizeWeightToPlane`,
`gemv::RunLxGemmVecInt8`, `gemv::DenseWeight` with `d_scale`, and
`RunWeightGemm`'s int8 arm. So this is the cosmos/granite dual-encoding refactor,
applied to the one family that owns two NVFP4-only *gather* kernels.

## Goals

1. An `int8-w8a16` artifact of this checkpoint that **fits** the board's pool and
   loads, at the canonical 2048-token protocol, with every gate of the row green
   at the bar the operator approved.
2. The family keeps its NVFP4 path **bit-identical** — the 5090 numbers in the
   existing `nvfp4` profile block must not move, and `--codec-profile nvfp4`
   must keep producing the same tree (D0).
3. Every engine change is proved by a test that was RED first, and each stage
   lands with its test in the same commit.

## Non-goals

- **No new `kType`, class, converter, loader or kernel set.** This is a profile of
  `medgemma-2-e4b-it`, so the passport, framing descriptor and tool format are
  reused untouched.
- **No multimodal path.** The 1 411 vision/audio tensors stay stripped and
  counted, exactly as the NVFP4 row does.
- **No DET-02 repair.** DET-02 is the source checkpoint's own near-tie
  (`CRITICAL` vs `CATASTROPHIC`, source margin +0.750 logits at the fork) and is
  carried as recorded debt, as the operator confirmed. No golden is rewritten, no
  residual plane is added to move a tie.
- **No MoE.** `medgemma-2-26B-A4B-it` is a different row with its own passport;
  it is out of scope here.
- **No label sweep.** Per the ingestion protocol the verification is the `fast`
  preset plus `-L "^model-medgemma-2-e4b-it$"`.

## Anti-goals (results that would be failures even if they "work")

- An artifact that loads only because the loader silently skips a projection, and
  decodes fluent text from a half-loaded tree.
- A gate that SKIPs and is reported as a pass.
- A converter that succeeds on the board by consuming more host RAM than the
  board has, i.e. one that needs the workstation to re-produce its own artifact.
- Re-baselining a golden, or hand-editing a perf row, to make a gate green.
- A family-private int8 dispatcher, or int8 arithmetic spelled outside the
  neutral `gemv` / `RunWeightGemm` layer.

---

## Approaches

**A — dual-encoding inside the existing gemma-dense family (chosen).**
`GemmaDenseConvertOptions` gains a `CodecProfile`; the converter writes `I8`
codes + `<name>.scale` F32 companions into the raw batch instead of the NVFP4
triple; `GemmaDenseLayerWeights` gains a `gemv::DenseWeight` per projection (the
`GraniteSwitchProjection` shape); the decode swaps `RunLsxNvfp4Gemm` for
`RunWeightGemm`, which already dispatches int8 at `seq == 1` and `W8A16` above
it. Two new gather kernels (int8 embed, int8 PLE) join the family's kernel file.
The NVFP4 plane stays in place, so the 5090 profile is untouched by construction.

*Cost:* touches the family's 4 TUs plus the forge plane table; two new kernels.
*Risk:* the family is the most structurally unusual dense member (PLE + KV
sharing), so the "one encoding per tree" branch has more surfaces than granite's.

**B — reuse the qwen dense int8 engine.** Rejected: qwen's backbone is hybrid
GatedDeltaNet with untied embed/head and no PLE, no KV sharing, and a different
RoPE scheme. Porting would mean a second engine inside qwen's files and would
trip `test_model_independence_guard` (cross-family borrowing).

**C — keep NVFP4 and dequantize it on the host into BF16/FP16 at load.** Rejected
on arithmetic alone: the NVFP4 tree is 4.0 GB and its dequantized resident form
would be ~15 GiB of FP16 against a 15.29 GiB *unified* pool that also hosts the
page cache. It also needs an artifact that cannot even be produced on the board,
because conversion goes through `quantize_tensor_gpu` with FP4 tensor cores.

**D — `bf16` profile.** Rejected: 14.89 GiB of weights on a 15.29 GiB unified
pool. Not a product this board can gate.

---

## Design

### D0. Two profiles, one row — `nvfp4` is refused here, not retired

This family keeps **both** encodings as products. The gemma-dense converter
already writes `nvfp4`, and after this work it also writes `int8-w8a16`; the
choice is the `--codec-profile` flag and the artifact's declared mask, never a
build variant or a second pipeline.

What happens on this board is the **codec gate doing its job**, not a gap:

| target | `SupportedCodecs()` | `nvfp4` artifact (mask 34) | `int8-w8a16` artifact (mask 11) |
|---|---|---|---|
| `nvidia:sm_120` | `f32,bf16,f16,i8,mxfp8,nvfp4,mxfp4` | admitted | admitted |
| `nvidia:sm_87` (this board) | `f32,bf16,f16,i8` | **refused** — `missing = nvfp4` | admitted |

`SupportedCodecs(sm_87) = kAmpereMask` (`hardware_target.cpp`): GA10x has no FP4
tensor core, so the mask genuinely lacks the bit. On an explicit nvfp4 load the
refusal is `artifact uses [nvfp4] which 'nvidia:sm_87' does not execute natively
(it supports [f32,bf16,f16,i8])`, and `ModelBase::BeginLoad` then lists the
profiles of the same model this device *can* run — which, once this work lands,
is `int8-w8a16`. An auto-selection (`Resolve`) filters by the same mask before
ranking, so it never picks the nvfp4 tree here.

Consequences that are requirements, not trivia:

- **The `nvfp4` profile block in the manifest stays `built`** with its own
  `target: nvidia:sm_120`, codecs, mask and gate results. Nothing in this work
  edits it; Task 2's paired test proves the converter still writes it byte for
  byte, and Task 10's diff proves the manifest row did not move.
- **`preferred_profile` is a pin selector, not a support statement.** The
  generated selfcheck target pins one `LSX_SELFCHECK_EXPECT_HASH` per row, taken
  from the preferred profile; this board's gate can only be pinned to a hash it
  can reproduce. The `qwen3.5-9b` row has exactly this shape (three built
  profiles, `preferred_profile: "int8-w8a16"`).
- **The rank puts `nvfp4` first, so a Blackwell box selects it even when both
  artifacts exist.** `CodecProfilePreference()` is the one place that order is
  decided (`hardware_target.h`); it currently leads with `int8-w8a16`, on the
  argument that the densest executable profile also wins on throughput. That
  argument is wrong for this pair: on sm_120 `nvfp4` runs on the FP4 tensor cores
  and is the profile every gate and perf row of the sm_120 tree was measured on,
  so it is the more desirable profile there and `int8-w8a16` is the GA10x
  fallback that must rank below it. The change is model-neutral (one vector, one
  comment) and lands with a test that pins both halves: `nvfp4` on sm_120 from a
  store holding both, `int8-w8a16` on sm_87 because the capability mask excludes
  `nvfp4` before the rank is consulted at all.

### D1. Clip the profile at everything 2-D — measured, not assumed

Sizes from the checkpoint's own safetensors header (2 130 stored tensors,
7.996 B parameters total, 0.478 B of which are the stripped towers):

| group | params | BF16 | int8 (`1 B/param` + `4 B/row`) |
|---|---|---|---|
| 42 decoder layers (attn + MLP + PLE gate/proj) | 3.946 B | 7.35 GiB | 3.69 GiB |
| PLE packed table `[262144, 42×256]` | 2.819 B | 5.25 GiB | 2.63 GiB |
| tied embed / lm_head `[262144, 2560]` | 0.671 B | 1.25 GiB | 0.63 GiB |
| PLE context projection + PLE layer pair (globals) | 0.083 B | 0.10 GiB | 0.08 GiB |
| norms (BF16/F16) + `layer_scalar` (F32) | — | ~0.05 GiB | ~0.05 GiB |
| **text tree total** | **7.52 B** | **14.89 GiB** | **≈ 7.02 GiB** |

So **every 2-D text weight is int8, including both gather tables**. The two
alternatives lose on the board, not on taste:

- embed/head left BF16: 7.65 GiB — fits, but costs 0.63 GiB of resident read
  volume on the single widest GEMV of every step;
- PLE table left BF16: **10.33 GiB** against a measured 10.55 GiB allocatable
  pool, before KV, logits workspace or scratch. Not a candidate.

Precedent for an int8 embedding table on this board: `qwen3.5-9b`'s int8 row is
11 GB of a 9B model — its 248 320 × 4096 table is int8 too — and it holds
SelfCheck/FSI/CODE/MCP green. Declared codec mask for the tree is
`f32|bf16|int8` = **11**, identical in shape to the granite-switch and qwen int8
rows.

Norms, `layer_scalar`, and the PLE per-slice norm stay BF16/F32 (the iron rule:
norms are never quantized).

### D2. Converter: profile plumbing + a streaming write path

Two independent changes, both in `gemma_dense_convert.cpp`, both with their own
RED test:

1. **`CodecProfile` in `GemmaDenseConvertOptions`** and a `--codec-profile
   int8-w8a16` path: `Pipeline::kGemma4Dense` joins `PipelineConsumesProfile()`,
   and `DeclaredPlanes(kInt8W8A16, kDense, …)` already describes exactly what
   will land (`pinned/i8.planes` + `pinned/bf16.planes` + `pinned/f32.planes`).
   Projections and the two gather tables are quantized with
   `int8q::QuantizeWeightToPlane` and written as `<name>` (`I8`) plus
   `<name>.scale` (`F32`, one per output row) — the same two-record shape
   granite-switch writes, which the loader's shared `AppendStoredPlaneJobs` reads.

   **`bf16` is refused for this pipeline, by name and with the reason**, through
   `PipelineImplementsProfile(kGemma4Dense, …) != kBf16` — the granite-switch
   shape. Without that line, teaching the pipeline to read a profile would make
   `--codec-profile bf16` *pass* the refusal check and then write an NVFP4 tree,
   i.e. a silent lie about what landed on disk. No bf16 Gemma artifact exists in
   either store, and the smallest member (this checkpoint) is 14.89 GiB against a
   measured 10.55 GiB allocatable pool on the only target that needs a
   non-NVFP4 profile.

2. **Per-layer flush + draining batches.** Today the converter accumulates every
   record of the whole model (`raw_by_layer`, `global_nvfp4`) and writes at the
   very end, which is the exact shape that SIGKILLed the `qwen3.5-9b` conversion on
   this board (exit 137 while writing `global.arrow`) and that is recorded as
   `R27` for granite-switch (8.86 GiB peak for a 16.3 GiB source). For this
   checkpoint it is fatal by arithmetic: ~7.0 GiB of accumulated int8 records plus
   a 5.25 GiB transient read of the PLE table against 15.29 GiB of unified memory
   that is simultaneously the device pool.
   The fix is the one already shipped for qwen: a **pre-pass count**, a
   `maybe_flush(layer)` after each tensor that writes `layer_<l>.arrow` the moment
   the layer is complete and drops its records, and `PinnedSchema::MakeBatchDraining`
   so the payload column is not built beside a second copy of itself.
   This is what makes the artifact reproducible **on the board**, which is the
   self-sufficiency invariant; a converter that only works on the 768 GB
   workstation does not produce this profile.
   Measured acceptance: peak RSS of the conversion on the board, recorded in the
   report. If it exceeds 9 GiB, the follow-up is row-blocked quantisation of the
   two >1 GiB tables (per-channel int8 is row-decomposable by construction, so the
   block size cannot change the bytes) — designed here, implemented only if the
   measurement demands it.

### D3. Loader: the stored plane, one encoding per tree

`GemmaDenseLayerWeights` gains a `gemv::DenseWeight` beside each NVFP4 handle
(`attn_q/k/v/o`, `mlp_gate/up/down`, `ple_gate/ple_proj`), and
`GemmaDensePinnedWeights` gains `embed_dense` + `ple.embed_dense` +
`ple.model_proj_dense`. Upload goes through the shared
`fastload::AppendStoredPlaneJobs` + `RunUploadJobs` (the granite/phi/qwen helper,
so this family cannot disagree with the others about what "stored" means).

Rules this must honour, each with a test:

- a projection is resident when **either** encoding is present
  (`p.base.d_packed != nullptr || p.dense.valid()`), because testing only
  `d_packed` is what once left every layer of a bf16 tree marked incomplete;
- the stored planes get their **own** arena (`d_arena_dense`), since
  `RunUploadJobs` allocates one per call and two planes cannot share an owner
  without the second `Free()` releasing the first;
- `Free()` releases every arena the loader added, including the new ones — the
  leak that is invisible on one load and is an OOM on the next;
- `resident_bytes_` is counted at the allocation sites, so the governor lease and
  the `resident:` line are honest;
- a legacy NVFP4 tree still loads unchanged, and an int8 tree **fails loudly** if a
  stored plane is missing rather than decoding from a null handle.

### D4. Kernels: swap the GEMM, add two gathers, keep the logits path

- **Projections**: `RunWeightGemm(stream, x, nv, dense, y, {seq, k, n})` at the 10
  NVFP4 call sites. The residual-plane pass keeps calling `RunLsxNvfp4Gemm` and is
  skipped when the base is not NVFP4 (an int8 tree has no residual, as granite
  records).
- **Embed gather**: `RunGemmaDenseEmbedGatherInt8` — gather one row of int8 codes,
  multiply by the row's F32 scale, then by the family's `embed_scale`. Same fixed
  geometry as the mixed-dtype gather in `lsx_kernels_math.cuh`; no workspace.
- **PLE gather**: `RunGemmaDensePleGatherInt8` — identical shape over the
  10 752-wide table with its own `bf16(sqrt(256)) = 16.0` multiplier. The two
  multipliers staying distinct is the whole point of the PLE mechanism and is
  already pinned by the E4B kernel test.
- **Logits**: **no new kernel.** `RunGemmaDenseLogitsArgmax` is already
  GEMV → `gemma_dense_softcap_kernel` → two-pass argmax; the int8 branch replaces
  only the GEMV with `gemv::RunLxGemmVecInt8(…, kF16, …, d_logits_h, kF16, 0.f)`
  and the cap/argmax run unchanged, so the softcap contract and the determinism
  of the reduction are shared between the two profiles.
- One stream, no per-token `cudaDeviceSynchronize`, deterministic reductions, no
  atomics feeding `final_logits`: unchanged from the NVFP4 path.

### D5. The probe is data (SelfCheck / gates)

`int8-w8a16` becomes a second profile block in
`models/google/medgemma-2-E4B-it.json` with its own `codecs`, `codec_mask`,
`target: nvidia:sm_87`, and its **own measured** gate results. The probe knobs
(`selfcheck_max_gen`, `selfcheck_bit_exact`, `selfcheck_frame_prompt`) are
declared per family in the generated table, so they are not re-derived per
profile; `logits_hash` is **recorded from the board**, never copied from the
`sm_120` row and never normalised.

Goldens are source-side captures (`tests/fixtures/{fsi,code,det,mcp}/medgemma-2-e4b-it.json`,
transformer-side, profile-independent), so no new capture is needed; the DET-02
fork is the source's own and is expected to reproduce.

What the gates actually read is decided by `lsxcommon/golden_profile.h`: the
artifact's own profile (`int8-w8a16`) makes the resolver look for
`medgemma-2-e4b-it@int8-w8a16.json` first and fall back to the historical bare
file, logging `GoldenFallbackNote`. This profile therefore reads the
`nvfp4`-captured file — the `qwen3.5-9b` int8 precedent — and every gate log line
plus the report must say so, because "which file graded this run" is evidence and
not decoration.

### D6. What the board may still force (declared, not discovered)

The granite row records R27 (converter host-RAM) and the qwen row records three
defects the *unified* pool exposed (converter staging, a silent loader failure, and
a duplicated FP16 embed/head shadow). D2 is defect 1 by inspection of this
converter. The other two are verified rather than assumed:

- every loader stage names its layer **and** the CUDA error — D3 keeps that
  discipline on the new path, and an over-subscribed arena logs the arena size;
- the decode arena has no FP16 embed/head shadow today (the gathers read the
  resident table), so there is nothing to remove; a peak-RSS/instrumented
  `resident_bytes` reading is what confirms it.

Any further defect found is added to this document and to
`docs/open-tasks/live/models/medgemma-2-e4b-it.md` **before** the fix, with its
RED test.

## Stages and their tests (TDD: RED first, test and code in one commit)

| # | stage | RED test |
|---|---|---|
| 1 | converter profile + streaming | `test_gemma_dense_e4b_convert` "int8-w8a16: I8 codes and per-row scales, verified"; "writes each layer as soon as it is complete" (peak-staged accounting, as qwen's fix pins it); `apps/lsxforge/tests/test_forge_codec_profile.cpp`: `gemma4-dense` consumes a profile, refuses `bf16` with the family's reason, and accepts `int8-w8a16` |
| 2 | quantisation | the same converter case: `base` relL2 of the decoded record vs the source tensor is within `int8q::Int8MaxAbsErrorBound`, and the scale row count is `rows` |
| 3 | registration | none new: `kType` is unchanged; the manifest gains the profile block, `test_manifest_sync` proves the table |
| 4 | tokenizer | unchanged (kind 11, already built); the int8 tree must still carry it — pinned by the loader test reading the artifact |
| 4b | tool bridge | unchanged (`gemma_tool_format`, native format verified 2026-12-06); the suite guard's verdict row stays; the SelfCheck driver's tool round-trip runs on the int8 tree |
| 5 | kernels | `test_gemma_dense_e4b_kernels` + new cases: int8 embed gather at `scale != 1` and with the embed multiplier; int8 PLE gather with the *distinct* 16.0 multiplier; logits GEMV + softcap + argmax against a host reference that rounds per row |
| 6 | sandbox | no new reduction; the existing determinism test covers it |
| 8 | gates | `test_gemma_dense_e4b_selfcheck` ×3 bit-exact; `test_parity_gate` (fsi/code/det/mcp) on the board; perf |
| 9 | report | — |

## Acceptance criteria (the operator's bar, 2026-12-07)

Measured on this board, in `linux-release-znver4-aocc`/`jetson-orin-release`, at
the canonical 2048-token protocol:

- SelfCheck "The capital of France is" → `**Paris**`, **≥3 bit-exact cycles**,
  `logits_hash` recorded from this profile;
- FSI **3/3**, CODE **3/3**, MCP **3/3** (document parity, not bytes);
- DET **2/3**, deterministic, DET-02 red as **recorded debt** with the same
  source-parity cause as the NVFP4 row;
- tool-call round-trip PASS on the int8 tree;
- perf rows in `tests/perf/perf_baselines.json` with `gpu_key: "orin"`, seeded by
  running `test_perf_baseline` (never hand-edited), both `perf` and `r3` routes;
- the NVFP4 profile block in the manifest **unchanged**, and the 5090 perf rows
  untouched;
- `ctest --preset linux-debug -j 24` (guards) and
  `ctest --test-dir build/... -L "^model-medgemma-2-e4b-it$" -j 1` green;
  the label sweeps are **not** run and the report says so.

## Constraints

- `AGENTS.md` invariants: spdlog only, `absl::StrFormat` printf-style, `std::`
  containers in `.cu`-reachable headers, Arrow mmap reads, one GPU workload at a
  time, no CLI speed flags.
- The artifact is written by `lsxforge` into
  `$LSX_ARTIFACT_ROOT/google/medgemma-2-E4B-it/int8-w8a16/` — nothing is written
  into the read-only checkpoint, and no path is hardcoded.
- The 15 W profile is fixed for every measurement; a measurement taken with a
  different `nvpmodel` is not comparable and must be labelled as such.

## What is left to the builder

- The exact seam order in `ForwardLayer` (base GEMM → optional residual → next
  projection) for a tree that holds only one encoding.
- Whether the two gather kernels live in `gemma_dense_inference.cu` (family
  semantics: the PLE multiplier) or are shared via `lsx_kernels_math.cuh` (the
  mechanics). Leading call: family file for the PLE gather, shared header only if
  the embed gather turns out identical to an existing one.
- Row-block size for the chunked quantiser, if D2's measurement demands it.
- The `docs/OPEN_TASKS.md` row wording and the report's publish-facing prose.

## Builder check

`AGENTS.md` forbids subagents, so the builder check was performed in-session
against `builder-check-prompt.md` rather than by a dispatched reviewer. Four
things it changed, all of them in the document above:

1. The forge profile test lives at `apps/lsxforge/tests/test_forge_codec_profile.cpp`
   (the comment in `codec_profiles.cpp` still names a non-existent
   `tests/test_forge_codec_profile.cpp` — stale reference, not a missing test).
2. Teaching `kGemma4Dense` to consume a profile forces an explicit `bf16`
   decision; it is refused with a measured reason (D2).
3. The goldens are read through the profile → bare-file fallback, and the report
   must name the file each gate read (D5).
4. `test_golden_profile_resolution` already pins the fallback rule for `phi-4`,
   so this profile adds no new golden-resolution machinery — only an assertion
   that the same rule holds for a model whose bare golden exists.


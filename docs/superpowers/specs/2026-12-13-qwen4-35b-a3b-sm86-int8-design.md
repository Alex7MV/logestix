# Qwen4-35B-A3B on an RTX 3090 — `int8-w8a16` profile design

Status: **proposed** (awaiting operator approval)
Date: 2026-12-13
Target box: RTX 3090 (24 576 MiB, driver 620.73.04 / UMD 13.5), Ampere **sm_86**,
12 host cores, **15 GiB host RAM (≈13 available)**, 3.3 TB free on `/`.
Source store: `~/lsx_store/models/Qwen/Qwen4-35B-A3B` (33 BF16 shards, 106 GB).
Artifact root: `~/lsx_store/artifacts`.
Engine: the existing `qwen_moe_exp_*` body, shared with `qwen3.8-flash-next`.

## Intent

Give `Qwen/Qwen4-35B-A3B` a second, measurable artifact profile — `int8-w8a16` —
that actually executes on GA10x, and run the whole model lifecycle against it on
the 3090. Today the only profile is `nvfp4`/`sm_120`; GA10x has no FP4 tensor
core, so the codec gate refuses it there by design and the model is
un-runnable on this card.

The work is not "add a flag". Three facts decide its shape:

1. The Qwen4 engine is NVFP4 all the way down (dense projections, hyper-connection
   mixes, QSA indexer, shared experts, PLE projections, routed experts, residual
   planes). There is no int8 arm in `qwen_moe_exp_{convert,load,inference}`.
2. `apps/lsxforge` refuses `--codec-profile` for the `qwen4moe` pipeline
   (`PipelineConsumesProfile`, `DeclaredPlanes`), so no int8 tree can be written
   at all today.
3. The routed-expert set is 32.2 B parameters. At int8 that is **32.2 GB on
   disk**, against **13 GB of usable host RAM** and 24 GB of VRAM: the model can
   only run if experts are *streamed*, and the current loader pins the entire
   expert tree into one `cudaMallocHost` arena (`qwen_moe_exp_load.cpp:1078`).

## Goals

- `--codec-profile int8-w8a16` works for `qwen4moe` and produces a tree under
  `~/lsx_store/artifacts/Qwen/Qwen4-35B-A3B/int8-w8a16/` that `--verify` accepts.
- The qwen4 engine executes that tree on sm_86: dense int8 GEMV/GEMM, int8 routed
  experts, BF16/F32 everything that must not be quantized.
- Routed experts are host-bounded: read as mmap views through the neutral
  `gpu::expert_store::ExpertStore`, never as an owning per-family arena.
- Every lifecycle stage is run on the 3090 and reported: convert → load → model →
  kernels → SelfCheck → FSI/CODE/DET/MCP → perf → report.
- The `nvfp4` path stays bit-identical: `qwen3.8-flash-next` gates, hashes and
  perf rows do not move. That is an acceptance criterion, not a nicety.

## Non-goals

- No BF16 profile (the tree would be ~110 GB and there is nothing to gate it on).
- No residual/2-plane scheme for int8. Eight bits are the body; the 4-bit
  residual remedy does not transfer, and a `.res` file beside an `I8` tree is a
  **load error**, not an ignored file.
- No multimodal path, no MTP application (unchanged from the nvfp4 ingestion).
- No change to the model's frozen passport or its chat/tool wire.
- No work on any other model. `qwen3.8-flash-next` is touched only because it
  shares the engine TUs, and only to prove it did not move.

## Anti-goals

- A family-private expert store, a private pinned arena, or a second copy of the
  expert tree in host RAM (the guard's R1/R2 class; it cannot fit here anyway).
- Rewriting an FSI/CODE/DET/MCP golden, or hand-editing a perf row, to make a
  gate green.
- A gate that SKIPs and is reported as a pass.
- "It answers fluently" as evidence of correctness.
- A per-token `cudaDeviceSynchronize`, a host round-trip for expert ids, or a
  second stream discipline for int8.

## Measured Stage 0 facts

| item | value |
|---|---|
| parameters | 56.82 B — routed experts 32.2 B, PLE n-gram table 20.5 B, dense ≈3 B |
| dense linear kinds that are quantized today | 29 (`qwen4_exp_tensor_is_nvfp4`) |
| geometry | hidden 2048, 40 layers, 30 GDN + 10 QSA, 256 experts/top-8, I=512, 16 Q heads × 256, KV 2 × 256, hc 4 / lowrank 256 |
| source | 106 GB BF16 |
| int8 artifact estimate | experts 32.2 GB + scales 0.25 GB + dense int8 ≈3 GB + embed int8 0.5 GB + `lm_head` BF16 1.0 GB + PLE BF16 mmap 41 GB ≈ **78 GB** |
| VRAM budget | dense ≈5 GB + KV/workspace ≈1.5–2 GB → expert cache ≈17 GB ≈ 53 % of the expert tree |
| host budget | expert tree 32.2 GB vs 13 GB usable → **mmap streaming is mandatory** |
| expected decode | ≈3–6 t/s (≈0.5–1 GB of expert reads per token, half from VRAM cache) |
| goldens | source-parity, profile-agnostic: existing `tests/fixtures/{fsi,code,det,mcp}/qwen4-35b-a3b.json` stay authoritative |
| open defects on record | `R1` FSI 1/3 (source near-ties 0.125 / 1.375), `R2` tool round-trip >38-logit divergence — engine/checkpoint defects, not profile artefacts |

## Approaches considered

**A — full int8 port + streamed experts (chosen).** Teach the converter, the
forge profile router, the loader and the engine an int8 arm, and replace the
pinned expert arena with the neutral mmap `ExpertStore`. Only path that reaches
"all lifecycle stages on this card". Cost: a large diff across five TUs, plus
hours of real-weight gates.

**B — artifact only.** Converter + loader, engine untouched: an int8 tree that
nothing executes. Cheap, but every gate is debt and the operator's request
("check all lifecycle stages") is unmet. Rejected.

**C — declare it infeasible.** Record Stage 0 and stop. Honest about the
resident footprint (it genuinely does not fit), but it declines the streaming
design the engine is already built around. Rejected by operator decision.

## Design

### D1 — The profile and its planes

`int8-w8a16`, target `nvidia:sm_86`. Per (model, profile) the artifact carries
its own codecs and its own measured gates; the `nvfp4` block is untouched.

Quantized to INT8 (per-output-channel symmetric, `int8q`):
GDN qkv/z/b/a/out, QSA q/k/v/o, indexer qk, attn and mlp hyper-connection
down/up/inject, global mixer down/up, shared expert gate/up/down, PLE key/value,
the token embedding table, and the routed experts (gate/up/down).

Kept high precision:
norms and the final norm (F32), router (BF16), PLE conv/ngram tables (BF16,
mmap), `lm_head` (BF16 raw → one fp16 table at load, as today).

Rationale for the embedding: it is a gather, not a product, and the loader
already dequantizes it once into the fp16 gather source — so int8 costs 0.5 GB of
disk and zero runtime. `lm_head` stays BF16 because logit noise is what the R2
divergence already suffers from.

### D2 — Converter (`qwen_moe_exp_convert.cpp`)

Add `CodecProfile` to `ConvertQwen4ExpModel` with a two-argument overload that
resolves to `kNvFp4` (ZAYA's shape). In the int8 arm every quantized tensor emits
`<name>` (I8 codes) + `<name>.scale` (F32, `[rows]`), using
`int8q::QuantizeWeightToPlaneBlocked`; expert records carry `dtype="I8"` with the
same fused `[w1|w3]` / `[w2]` layout; no residual files are written; the index
records `int8_tensor_count`, `nvfp4_tensor_count=0`, and the VRAM policy gains
`is_int8`. A tree that mixes encodings is refused by the writer, not by the
reader.

### D3 — Forge profile router (`apps/lsxforge`)

`PipelineKind::kQwen4Moe` (a new kind, not `kMoe`), `PipelineConsumesProfile`
gains `kQwen4Moe`, `PipelineImplementsProfile(kQwen4Moe)` = {nvfp4, int8-w8a16},
`DeclaredPlanes(int8, kQwen4Moe)` = dense int8 + norm + routed experts int8 +
the BF16 head/embedding plane. `main.cpp` passes the resolved profile to the
converter. The declared→actual emitter cross-check then guards every conversion.

### D4 — Loader (`qwen_moe_exp_load.cpp`)

Every quantized member of `ExpLayerWeights` / `ExpPinnedWeights` gains an int8
companion `gemv::DenseWeight` (`dtype=kI8`, `d_scale` required). Rules, all
exercised by tests:

- an int8 tensor without its `.scale` companion is a **load error**, never a
  silent zero scale;
- a tree that mixes `I8` and NVFP4 planes for the same tensor class is refused;
- a `.res` file beside an `I8` plane is refused;
- residual members stay null and the engine skips the accumulate pass;
- `resident_bytes` counts each plane once, at the allocation site.

### D5 — Host expert store (the streaming change)

Replace `ExpExpertStore`'s pinned arena with the neutral
`gpu::expert_store::ExpertStore<Qwen4ExpExpertEntry>` (mmap + `RecordBatch`
views, `max_open` bounded from host RAM, `PinChunked` only if a measurement asks
for it). The entry stays a trivially-copyable ≤128-byte view: `w1/w3/w2` plane
locators + their byte counts + the per-plane scale locators, so the existing
two-memcpy staging shape survives. Applies to **both** profiles; the nvfp4
payload bytes and their order are unchanged, so its gates cannot move.

The qwen4 rows leave `kLegacyConsumers` in `test_expert_store_guard.cpp` in the
same commit — a new family must not extend the legacy list, and this migration is
what makes the int8 profile runnable at all.

### D6 — Kernels (`qwen_moe_exp_inference.cu`)

Correctness first, and the step is disk-bound anyway:

- simple projections route through the neutral `RunWeightGemm(stream, x, nv,
  dense_int8, y, shape, acc)` — one call site, two encodings, nvfp4 keeps the
  exact call it makes today;
- the fused NVFP4 helpers (gate/up pair, two-views, hc pairs, PLE inject,
  expert-batch) get an int8 path built from `RunLxGemmVecInt8` /
  `RunLxGemmVecInt8Experts` / `RunW8A16Gemm`; where a fusion has no int8
  analogue, it is composed from two calls rather than "improved" into a new
  fusion;
- expert ids stay on the device; no per-token sync; one stream, one Emit per
  token, `abort_flag` polled between steps (unchanged contract).

No int8 kernel lives in a family file if a model-neutral one exists
(`lsx_gemv`, `lsx_tc`); no family-owned dispatcher.

### D7 — Goldens, gates, perf

- Goldens: the existing source-parity files. `ResolveGoldenPath` will report the
  un-suffixed fallback for `int8-w8a16`; that is expected and logged, and it is
  not "profile-specific" evidence. No golden is rewritten. A red stays red and
  is recorded as debt with its measurement (R1/R2 are already on record).
- SelfCheck: the shared driver, ≥3 bit-exact cycles, plus the declared tool
  round-trip and cooperative-cancel hooks.
- Perf: measured through the harness (`test_perf_baseline_qwen4_35b_a3b`), new
  rows keyed `rtx 3090`, `perf` and `r3` modes at the canonical 2048 tokens. The
  `rtx 5090` rows stay untouched.
- Report: `docs/model-reports/2026-12-13-Qwen4-35B-A3B-RTX3090-int8-w8a16.md`,
  publish-ready post + evidence.

## Verification protocol

1. `ctest --preset linux-debug -j 24` (fast guards) green.
2. `ctest --test-dir build/linux-debug -L "^model-qwen4-35b-a3b$" -j 1` green,
   plus the sibling label `^model-qwen3_8-flash-next$` for the shared TUs.
3. Real weights on the sm_86 Release tree (`linux-release-sm86`), not Debug.
4. Anything not run is named in the report, with the reason.

## Risks

| id | risk | mitigation |
|---|---|---|
| K1 | 41 GB PLE copy + int8 conversion on 13 GB host RAM | shard-at-a-time streaming (already the pattern); report peak RSS |
| K2 | qwen3.8-flash-next regression from the shared TUs | nvfp4 call sites untouched by construction; sibling label + its recorded hash re-run |
| K3 | expert streaming slower than estimated on NVMe | measure TTFT/tok-s; report the realised miss rate rather than a projection |
| K4 | gates red for int8 on the same near-ties as nvfp4 | record as debt with the fork measurement; never rewrite the golden |
| K5 | int8 GEMV precision insufficient for the logits margin | `lm_head` stays BF16; if a gate still flips, measure the fork before touching the recipe |

## What is left to the builder

Task decomposition, ordering, per-task test names and the exact file list are the
plan's job (`docs/superpowers/plans/2026-12-13-qwen4-35b-a3b-sm86-int8.md`).

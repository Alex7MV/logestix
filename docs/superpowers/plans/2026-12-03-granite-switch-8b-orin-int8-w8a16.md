# granite-switch-4.1-8b on Jetson Orin NX — `int8-w8a16` profile

Branch: `feat/granite-switch-8b-orin-int8-w8a16`
Date: 2026-12-03
Skill protocol: `ingesting-a-model` (Stage 0 → 9), TDD per stage.

## Stage 0 — triage (measured)

| item | value |
|---|---|
| machine | Jetson Orin NX 16 GB, `sm_87` (GA10B), aarch64, JetPack 6.2.1 (L4T R36.4.7), CUDA 12.6 (V12.6.68), driver 540.4.0, 15 W |
| checkpoint | `~/lsx_store/models/ibm-granite/granite-switch-4.1-8b` (4 shards, 17.15 GB, BF16) |
| classification | **sibling variant already ingested** — `models/ibm-granite/granite-switch-4.1-8b.json`, passport `granite_dense_switch_8b_constants.h`, class `GraniteSwitch41_8BModel`, `kType` registered |
| geometry | hidden 4096, `num_hidden_layers` 42 = **40 decoder** + 2 switch-cache slots, heads 32 / kv 8 / head_dim 128, FFN 12800, vocab 100355, `tie_word_embeddings` true, rope theta 1e7, attention_multiplier 1/128, embedding_multiplier 12, residual_multiplier 0.22, logits_scaling 16, rms eps 1e-5 |
| tokenizer | byte-level BPE (`tokenizer_kind 0`), bos=eos=100257, pad=100256, `chat_template.jinja` present; adapter control ids 100352/100353 → substitutes 27/14711 |
| ballast | none: dense text decoder + 2 aLoRA adapters + switch codebook/LUT; LUT is verified, not stored |
| codec feasibility | GA10x has no FP4/FP8 tensor core → `int8-w8a16` (per-channel INT8 weights, FP32 scale/row, BF16 activations) is the densest native encoding. int8 payload ≈ 7.97 B params ≈ 7.97 GB; embed stays BF16 (tied head) 0.82 GB → ≈ 8.8 GB tree, ≈ 8.2 GiB resident; measured allocatable pool 10.55 GiB. Feasible. |
| existing gates | fixtures for FSI/CODE/DET/MCP already exist for this `model_type`; the row's `nvfp4` profile is `not-built`, so this is the first real tree of this checkpoint |

Gap: the granite-switch pipeline is NVFP4-only end to end (converter writes nibbles,
loader reads nibbles, inference calls `RunLsxNvfp4Gemm` directly). The shell refuses
`--codec-profile int8-w8a16` for it (`PipelineConsumesProfile` is false).

## Tasks

### Task 1 — converter: `int8-w8a16` branch (TDD, label `convert`)
- [x] 1.1 Red: `tests/test_granite_switch_convert.cpp` case converting the synthetic
      checkpoint with `kInt8W8A16`; assert per-projection `I8` record + `<name>.scale`
      `F32` with one scale per row, **no** `.res` plane, embed raw `BF16`, norms/adapters
      raw, and reconstruction ≤ `Int8MaxAbsErrorBound`.
- [x] 1.2 `ConvertGraniteSwitchModel(input, out, CodecProfile profile = kDefault)`;
      base projections → `int8q::QuantizeWeightToPlane`; embed → BF16 passthrough.
- [x] 1.3 `apps/lsxforge`: `PipelineConsumesProfile(kGraniteSwitch) = true`, pass the
      profile at the call site; flag stays refused for a MoE pipeline (unchanged).
- [x] 1.4 Green: `test_granite_switch_convert` (16 583 assertions) + `test_forge_codec_profile` (109).

### Task 2 — loader: read the stored encoding (TDD, label `inference`)
- [x] 2.1 Red: `tests/test_granite_switch_loader.cpp` — an int8 tree loads with
      `dense.valid()` on all four projections, `dtype == kI8`, scales non-null, NVFP4
      handles null, layers `loaded`; and the legacy nvfp4 tree still loads with NVFP4
      handles set and dense absent.
- [x] 2.2 `GraniteSwitchProjection` gains `gemv::DenseWeight dense`; layer gains its own
      dense arena owner; `Free()` releases it.
- [x] 2.3 `LoadLayer` uses `fastload::AppendStoredPlaneJobs`; `loaded` accepts either
      encoding.
- [x] 2.4 Globals: embed from `global_nvfp4.arrow` (nvfp4) **or** `global.arrow` as a
      BF16 dense plane (int8/bf16); head = non-owning view, logits scaling applied at
      sample time (no global scale to fold).
- [x] 2.5 Green (124 assertions, both encodings).

### Task 3 — inference: one GEMM entry point (TDD, label `kernels`/`model`)
- [x] 3.1 Red: `tests/test_granite_switch_kernels.cu` int8 dispatch against a host
      dequantized reference at seq 1 and seq 3; half-armed planes refused.
- [x] 3.2 `GemmWithResidual` → `RunWeightGemm` (nv + dense); residual accumulate only
      when the NVFP4 residual plane exists.
- [x] 3.3 Embed gather: BF16 dense table via `EmbedGatherMixedKernel`.
- [x] 3.4 Logits: dense head GEMM then exact power-of-two `1/logits_scaling` on the row.
- [x] 3.5 Green (202 assertions) + model stage int8 end-to-end case (7 cases, 212 assertions).

### Task 4 — registry + docs
- [x] 4.1 `models/ibm-granite/granite-switch-4.1-8b.json`: `int8-w8a16` profile; a
      `preferred_profile` that names it (the gate reads the tree the manifest names).
- [x] 4.2 `gen_model_manifest.py --self-test` (36/36), regenerated catalogues.
- [ ] 4.3 `docs/SELFCHECK_MATRIX.md` row for this profile.

### Task 5 — real-weight lifecycle on the board
- [x] 5.1 Configure + build `jetson-orin-release`.
- [x] 5.2 `lsxforge --granite_switch --codec_profile int8-w8a16` → 8.7 GB,
      `declared_mask=11 actual_mask=11 problems=0`, 83/83 footers, 2m35s.
- [x] 5.3 SelfCheck Paris ×3 bit-exact, `logits_hash 91791741df6796cf`, top-1 12366.
- [ ] 5.4 FSI / CODE / DET / MCP gates.
- [ ] 5.5 perf row.
- [ ] 5.6 Fast guards.

### Task 6 — report (stage 9)
- [ ] `docs/model-reports/2026-12-04-Granite-Switch-4.1-8B-orin-int8-w8a16.md`
- [ ] `docs/OPEN_TASKS.md` row if a gate is red with a measured reason.

## What the board forced into the engine (measured, so the report can cite it)

1. **Converter host peak 8.86 GiB** (a 16.3 GiB source): `granite_dense_switch_convert`
   accumulates every layer's records and holds the globals live, unlike the qwen/phi
   converters which flush per layer. It survived here (8.86 GiB peak, 5.0 GiB still
   available) but it is the same class that SIGKILLed the 9B on 2026-12-02, and
   `NvMapMemAllocInternalTagged ... error 12` appeared during quantization. Recorded as
   a defect with its measurement, not silently endured.
2. **A dead 822 MB embedding copy in the decode workspace.** `SwitchWorkspace::Alloc`
   always allocated `V*H*2` for the FP16 dequant of the embedding table; an int8/bf16
   tree gathers straight from the resident BF16 plane, so the buffer was written never
   and read never.
3. **The loader went silent at the point of failure** — `RunUploadJobs(..., nullptr)`
   discarded the engine's own message, so an out-of-memory at layer 0 printed nothing.
   Now every stage names itself and the arena message carries the request size and the
   pool it met (`requesting 199389184 B with ... B free`).
4. **Page release ordering.** `ReleaseFilePages` ran while the layer's mmap was still
   alive, so no page could be handed back — the exact mistake `tests/test_schema_views.cpp`
   pins from the qwen run. Scoping the batches first took the load from failing at
   layer 12 to completing.


## Verification notes (scope discipline)
Only this row's targets plus the `fast` guards. No label sweeps (infra-only). Any
skipped target is named in the report.

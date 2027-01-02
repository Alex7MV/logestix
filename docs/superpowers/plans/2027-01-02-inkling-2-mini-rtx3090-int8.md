# Inkling-2-Mini `int8-w8a16` on RTX 3090 — implementation plan

**Goal:** Produce, load, execute and gate an `int8-w8a16` artifact of
`thinkingmachines/Inkling-2-Mini` on an RTX 3090 (`sm_86`, 24 GiB, 31 GiB host
RAM), with every lifecycle stage measured on that profile.

**Spec:** `docs/superpowers/specs/2027-01-02-inkling-2-mini-rtx3090-int8-design.md`
**Branch:** `feat/inkling-2-mini-rtx3090-int8`

## Global constraints

- Codec profile `int8-w8a16` only (no bf16, no nvfp4 rebuild, no residual).
- Source store is read-only (`~/lsx_store/models`); artifacts in
  `~/lsx_store/artifacts`.
- TDD: failing test first, observe the failure, implement, observe green.
- nvfp4 conversion output stays byte-unchanged; no golden rewritten; no perf
  row hand-edited.
- No absl containers in CUDA-reachable headers; no `std::cout`/`printf`; no
  `{}` in `absl::StrFormat`.

## Tasks (all on this branch)

1. **Forge profile routing** — `PipelineConsumesProfile(kInklingLoop)`,
   `PipelineImplementsProfile(kInklingLoop) -> {nvfp4, int8-w8a16}`, bf16
   refused; main forwards the resolved profile.
   Test: `apps/lsxforge/tests/test_forge_codec_profile.cpp` (`inkling-loop`
   case). Status: **green**.
2. **Converter int8 arm** — host `int8q`-contract quantizer for the eight dense
   projection kinds, per-element source decode (NVFP4/MXFP8) + per-row int8
   encode for all routed experts, `profile`/`int8_tensor_count` index fields,
   VRAM policy `is_int8`.
   Test: `tests/test_inkling_moe_loop_convert.cpp` int8 case. Status: **green**.
3. **Loader int8** — `InklingLoopExpertCodec` / `expert_int8` projection from
   artifact layer codec map, `gemv::DenseWeight` companions, strict missing
   `.scale` / mixed-tree refusals, int8 plane offsets (per-row F32 scales),
   `Free()` releases every plane, int8 model keeps experts as mmap views.
   Tests: `tests/test_inkling_moe_loop_loader.cpp` (I8 load + device slab +
   refusal cases). Status: **green**.
4. **Engine int8 execution** — dense projections via neutral `RunWeightGemm`;
   routed experts via `gemv::RunLxGemmVecInt8` + softcapped SwiGLU +
   `RunInklingExpertAccumulate`; int8 block size in scratch allocation.
   Tests: `tests/test_inkling_moe_loop_pipeline.cu` (int8 trace determinism),
   `tests/test_inkling_moe_loop_model.cpp` (int8 model decode/stream/abort).
   Status: **green**.
5. **Real conversion + verify** — `lsxforge --inkling_loop --codec-profile
   int8-w8a16` into `~/lsx_store/artifacts/thinkingmachines/Inkling-2-Mini/int8-w8a16`,
   then `lsxforge --verify`. Status: **in progress**.
6. **Manifest + catalogue** — add `int8-w8a16` profile block with artifact
   digest, tree bytes, planes, codecs/mask, target `nvidia:sm_86`, measured
   gates; preferred_profile = int8-w8a16; report path updated; regenerate
   `docs/MODELS.md`; `--strict` clean.
7. **Lifecycle gates on the 3090** — selfcheck (`test_inkling_moe_loop_selfcheck`,
   framed Paris ×3 bit-exact), FSI/CODE/DET/MCP/TOOL parity gates, model/kernels
   suites. Record every verdict honestly (red = measured debt).
8. **Perf** — run `test_perf_baseline_inkling_2_mini` in the Release sm86 tree;
   seed rows keyed `rtx 3090` (perf + r3) at the canonical 2048-token protocol
   through the harness only.
9. **Report** — `docs/model-reports/2027-01-02-Inkling-2-Mini-RTX3090-int8-w8a16.md`
   in canonical shape + README index row; update `docs/OPEN_TASKS.md` and the
   live `inkling-2-mini` open-tasks file for any measured red.

## Verification commands

```bash
export LSX_SOURCE_ROOT=~/lsx_store/models LSX_ARTIFACT_ROOT=~/lsx_store/artifacts
ctest --preset linux-debug -j 24                                  # fast guards
ctest --test-dir build/linux-release-sm86 -L "^model-inkling-2-mini$" -j 1
```

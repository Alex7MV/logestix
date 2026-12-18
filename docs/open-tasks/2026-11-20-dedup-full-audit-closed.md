# Full duplication audit (41 models): provable body moves — final report

Date: 2026-11-20
Branch: `refactor/dedup-audit-2026-11` (from main @ 911ba823)
Design: `docs/superpowers/specs/2026-11-20-dedup-full-audit-design.md`
Plan: `docs/superpowers/plans/2026-11-20-dedup-full-audit.md`
Operator criterion: Variant 1 — provable body moves only, bit-identical
behaviour, everything inside `libs/lsxcommon`, phase 3 mandatory to close.

## Final numbers

| metric (`tools/dedup_scan.py`) | baseline | after |
|---|---|---|
| kernel duplicate groups | 52 | 21 |
| extra kernel lines | 929 | 578 |
| host groups (≥12 lines, cross-file) | 26 | 7 |
| extra host lines | 1271 | 218 |
| total `__global__` definitions | 660 | 605 |

Branch diff (tracked files): **+1296 / −5558 lines (net −4262)**.
Full commit diff (including new files): code +4453/−5553 (net −1100),
docs +806/−5 — the new neutral layers and their tests/tools add lines the
tracked-diff counter did not see.

## What was moved (by phase)

### Phase 3 (fully closed) — see `2026-11-20-kernel-primitives-closed.md`
- `tools/dedup_scan.py` + `tools/test_dedup_scan.py` (ctest fast).
- `depth_mix_kernel` → `lsx_kernels_attnres.cuh`
  (`kernels::AttnResDepthMixKernel<MaxSrc>`, alice `<64>` / kimi-k3 `<16>`,
  explicit `*_rn` — flag-independent; family guards preserved).
- 6 conversion directions → `lsx_kernels_common.cuh` (grid-stride `int64_t`,
  templated `SrcT/DstT` for weak linkage); 29 family copies removed in 12
  files.
- Tests: `test_attnres_kernels.cu`, `test_kernels_common.cu` (inference).

### Phase 4 — tool-format JSON helpers → `lsxcommon::tools`
Closed byte-identical groups (the check included CALLS into the family — flint
`PyJsonValue` is identical but calls the family `PyJsonString`
ensure_ascii=False, so flint stayed whole):
- `PyJsonString`/`PyJsonValue`/`PyJsonDumps` → hy, muse;
- `SerializeJson` → deepseek, gemma, gigachat;
- `AppendJinjaString` → dory, qwen;
- `AppendEncoded` (cap 65536) → glm-flash, granite, granite-switch, mimo, qwen;
- `AppendEncodedLarge` (cap 1<<20) → hy, minimax, muse, step;
- `AppendTextWithSentinels` (with the sentinels parameter) → hy, minimax, step;
- `AppendSegmentIds<T>` → the inkling pair.
Test: `test_tool_format_json.cpp` (fast, goldens of three DIFFERENT escape
semantics).
Barrier: 29/29 framing tests PASS.

### Phase 5 — small host helpers
- `config_json.h`: `GetDouble` (get_d ×4: alice/inkling×2/kimi-k3),
  `GetInt`, `ParseLayerBody` (alice/kimi-k3 convert),
  `MergeGenerationConfigEos` (gemma pair via `eos_ids`).
- `selfcheck_common.h`: `Unfence` ×3 (fsi/code/det).
- `fast_load_internal.h`: `UploadBytes` ×3 (mistral×2/xing),
  `Bf16ToHalf` ×2 (alice/kimi-k3), `UploadOne` ×2 (nemotron pair).
- `expert_device_cache.h`: `FreeExpertCacheCommon<T>` ×4
  (gigachat/mimo/nemotron×2, CUDA-guarded).
- hy: `HyMemoryPassportGeometry` — one definition (convert.cpp), load calls it.
Test: `test_config_json.cpp` (fast; RED proven by mutation).

### Phase 6 — Ornith ↔ Qwen MoE: one templated contour
- `lsx_moe_load.{h,cpp}`: `moe::MoePinnedWeights<MoeTopology>` /
  `LoadMoeDenseWeights<T>` — ornith load.cpp was a **100 %** rename copy
  (proven by normalised diff). Family headers are aliases + inline delegates.
- `lsx_moe_inference_pipeline.{h,cu}`: `moe::RunMoeGeneration<MoeTopology,
  AbortStream>` — the ornith pipeline was **99.4 %** identical; the only
  semantic deltas: `abort_stream` (compile-time policy: qwen `<true>`,
  ornith `<false>` — the flag compiles out, the break is identical) and the
  fast-math toggle alias. Provenance diff:
  `/mnt/fast_storage/tmp/dedup-audit/pipeline-provenance-diff.txt`.
- `lifecycle_tu` of the three manifests (ornith/qwen3.5/qwen3.6) updated to
  the neutral TU; logging allowlist moved; guards green.
- **Not merged (justified):** the ornith converter (ratio 0.71 — per-expert
  vs fused gate_up, MTP accounting, another format tag; merging = rewriting);
  model.cpp — only trivial delegates are identical (Infer 7L / MsSince 6L /
  ParseToolCalls 6L), extraction yields no volume.

### Phase 7 — Nemotron Lightning ↔ Ultra
- `nemotron_moe_shared_kernels.cuh`: 5 kernels (conv_step/ssm_step/
  relu2_half/moe_weighted_sum/add_half_to_f32) + 4 pipeline kernels
  (embed_gather/rmsnorm_half/residual_add/kv_store) — all byte-identical;
  `ssm_step` took `dt_min` as a parameter from the family passport
  (both 0.001f). `gated_rmsnorm`/`router` are NOT merged (different bodies).
- `nemotron_moe_expert_cache_impl.h`: shared templated engine
  (Load/Plan/Allocate/Stage/Prewarm/Resolve) with a Strings policy — log
  messages preserved byte-for-byte (the only delta of the files was
  `log_prefix`). Provenance:
  `/mnt/fast_storage/tmp/dedup-audit/nemotron-cache-provenance.txt`.

### Scan remainder (additionally closed)
`lsx_kernels_misc.cuh`: `Fp8Tile128ToBf16Kernel` (gigachat/ling/mimo),
`EmbedGatherRowsKernel` (beam/flint/hy), `AddF32Kernel` (flint/inkling×2),
`RelBiasKernel`/`NormF32InKernel`/`LogScaleKernel`/`ScaleToHalfKernel`/
`EmbedGatherRowKernel` (inkling pair), `RepeatHcKernel` (glm-flash/qwen-exp);
inkling `cast_half`/`half_to_f32` → the neutral phase 3 conversions.

## Explained remainder (21 kernel groups / 578 lines, 7 host / 218)

| group | why it stayed |
|---|---|
| deepseek flash/pro pairs (~380 lines: act_quant/compressor/kv_act_quant/rope_apply/clamp/silu_mul/scale/…) | **phase 2 Task 7 blocker**: the shared loader gives Pro +2.2 GiB resident (2 of 61 layers do not fit). This is a memory-accounting defect, not dedup; fixing it changes behaviour, forbidden by Variant 1. The copies live until the memory audit closes (merge `1e050244`). |
| gemma-dense ↔ muse-dense (attn 81L, argmax 35+34L) | the attn/argmax bodies are identical, BUT the TUs use different `-fmad` (gemma on, muse off), and the split/combine bodies are DIFFERENT (muse — another partials layout). Merging attn/argmax would require a `*_rn` rewrite under a common flag — outside Variant 1. |
| gemma_geglu (10L ×2, one file) | an intra-file batched/non-batched pair — different call sites, not cross-family duplication. |
| flint PyJsonValue (66L) | the body is identical to the neutral one but calls the family PyJsonString (ensure_ascii=False) — the group is not closed. |
| CheckOrnithFrozenGeometry / check_frozen_geometry_36 (50L) | passport checks: `using namespace frozen` reads the family's OWN passport — merging breaks the geometry-independence invariant. |
| Infer minimax pair (27L) / hy pair (26L) | thin delegates to the family RenderPolicy — the body is identical but addresses the family policy; extraction yields no volume. (The kimi pair's ParseToolCalls moved to `tools::DecodeAndParseToolCalls`.) |
| ReadGenerationIds hy/minimax (19L) | calls family get_i lambdas (different bodies) — the group is not closed. |
| AppendEncoded mistral/xing (17L) | `static_cast<long>` in insert — semantically identical, not byte-identical; Variant 1's criterion is byte-identical. |
| Free glm/kimi (13L) | different PinnedWeights types with different fields — the body match is accidental, merging requires a common base type (rewriting). |

## Verification

- **Level 0 (provenance):** line-by-line diff artifacts for every non-verbatim
  move (depth_mix, pipeline, expert_cache) — only sanctioned deltas. Verbatim
  moves are proven by normalised diff before switching.
- **Level 1:** debug build 0 new warnings; all guards PASS
  (independence/suite/manifest/naming/infrastructure/absl×2/logging/labels/
  expert_store); final fast sweep (fresh run): **100% passed, 0 failed out of
  156** (3 SKIP — kimi-k3/ling tokenizer parity, expert_store_stage: no
  trees/conditions) (the first run caught a real branch omission:
  `test_expert_store_guard` legacy_spread — phase 6 moved `MoEExpertStore&`
  into `lsx_moe_inference_pipeline.{h,cu}` and the `kLegacyConsumers`
  allowlist was not updated; fixed with a provenance comment, RED→GREEN
  observed; `test_gpu_perf` — a VRAM probe, flaky under parallel GPU tests,
  passes alone, files untouched);
  29/29 tool-framing tests PASS; new neutral tests PASS.
- **Level 2 (bitwise, release-znver4-aocc): 26/26 MATCH, 0 DIFF.**
  `lsxbenchmark --selfcheck` (per-family `--max-gen` from `selfcheck_max_gen`,
  `--bit-exact` from `selfcheck_bit_exact`) was run on the OLD binary of main
  @911ba823 (release-aocc, 19:01, no branch symbols — verified with nm) and on
  the NEW branch binary for all 26 affected models with trees. `logits_hash` +
  first token are bit-identical for each. Where the hash is recorded in the
  matrix/report it matches the reference (alice f900547d25be7914, ornith
  c3fe24e9dbc55b1e, qwen3.5 f4c91be5f2206d56, granite c165e80fde6401cf,
  granite-switch-8b 930dd592ea5f5834, qwen3.8-flash-next 2e3bcd090441ad65,
  dory f100088895adb12d, hy-simulmt 44b846591fd64cb9, qwen3.5-9b
  a2af669548e59c73, qwen3.8-27b 8bf2a2bf937eca91, deepseek-v41
  b759bc84b820b4de). Artifacts: `/mnt/fast_storage/tmp/dedup-audit/barrier/`
  (52 logs) + `barrier-run.log`.
  **The operator criterion (bit-identical behaviour) is met.**
- **Perf barrier (release, 2048 tokens, −3% threshold):** 20/26 PASS, 6
  DEGRADED: alice 40.25 vs 45.7 t/s (−11.9%), mistral-small-4 41.92 vs 45.77
  (−8.4%), inkling 1.547 vs 1.68 (−7.9%), qwen3.8-flash-next 32.50 vs 33.91
  (−4.2%), granite-4.2 73.99 vs 76.79 (−3.65%), nemotron-ultra 1.719 vs 1.78
  (−3.4%). Probe bandwidth is normal in every run (~1522–1526 vs 1533 GB/s).
  The harness, by its own kUpdate mechanics, rewrote 20 rows of
  `perf_baselines.json` — the diff was reverted (`git checkout`), re-seeding
  forbidden.
  **A/B OLD-vs-NEW (app path `lsxbenchmark --bench --max-gen 2048`, clean
  machine, 120 s cooldown, old/new/old/new):**
  alice old 47.1/46.9, new 46.6/46.9 (parity, ~1% noise);
  qwen3.8-flash-next old 42.2/43.8, new 43.8/43.8 (new ≥ old, both ABOVE the
  baseline 33.91); granite-4.2 old 75.5/75.5, new 75.6/75.6 (parity; the app
  path is 98.3% of baseline — inside the −3% allowance, the test path 96.35%
  — outside).
  mistral-small-4 old 42.1/44.7, new 44.7/44.5 (new ≥ old);
  nemotron-ultra old 1.7225/1.7520, new 1.7649/1.7481 (new ≥ old);
  inkling old 1.5301/1.6529, new 1.6382/1.6547 (new ≥ old).
  **No perf regression of the branch on the app path (6/6 parity or better).**
  **OLD-test oracle** (main's `test_perf_baseline`, same machine, same
  baselines): alice/granite/nemotron-ultra PASS; qwen-exp DEGRADED (perf
  41.91/43.39 = 96.6%, r3 30.15/33.91 = 88.9%), mistral DEGRADED (perf
  43.52/45.77 = 95.1%, r3 47.60/49.82 = 95.5%), inkling DEGRADED (perf
  1.5719/1.68 = 93.6%) — **on the OLD main binary**. The nightly NEW runs
  (05:00–08:00) additionally sagged due to the environment (alice test 40.25
  at night vs PASS during the day on OLD). Bottom line: all 6 DEGRADED are the
  test path/environment/stale baselines already present on main; none is a
  branch regression. Baselines were not re-seeded (kUpdate mutations reverted
  in both trees).
  Artifacts: `/mnt/fast_storage/tmp/dedup-audit/perf-ab/` (24 logs),
  `perf-old-test/` (6 logs).
- Full inference sweep in debug (335 tests): all failures are documented debt
  or pre-existing main defects, no new regression:
  deepseek-v4.1 FSI/CODE/DET (matrix 1/3, 1/3, 2/3); gemma_moe_model (A3.7,
  synthetic vocab OOB, confirmed on clean main); gemma_dense FSI-01;
  glm-flash loader/model (A3.8, missing router bias); granite-switch DET-02 ×2;
  nemotron lightning FSI/CODE/DET (matrix 2/3, 2/3, 1/3, budget-sensitive).
  **Found pre-existing RED:** `test_mimo_moe_model` (4/4, «[mimo-model] router
  upload») fails IDENTICALLY on the OLD main @911ba823 binary (19 November,
  before the branch changes) — a main defect, not documented; fixing it is
  outside the dedup audit scope (Variant 1). Recorded here as found.
  **Found pre-existing "Not Run":** `test_gemma_moe_{norm,rotary,attn,moe}`
  are registered in the manifest but not built — main commit `ffd26907`
  (6 November, manifest migration) removed their build wiring (`foreach
  add_executable`), leaving the registration. Neither main nor the branch
  builds them (checked in build.ninja); the exe on main is stale from
  6 November. A main defect, fixing it (restore add_executable) is outside
  the dedup audit scope. The same defect affects 12 more tests:
  `test_qwen_dense_*` (full_attn, full_attn_parallel, fused_linear_attn,
  fused_mlp, linear_attn, mlp, norm, nvfp4, rotary, shuffle_reduce) and
  `test_qwen_nvfp4_{gemv,tile_gemm}` — all "Not Run".
  **Found pre-existing RED:** `test_tokenizer_vocab_contract` —
  Muse-Glimmer-30B is not declared in `FindKnown` (fails identically on the
  OLD main binary); 524/525 assertions pass. A main defect, outside the dedup
  audit scope.

## Limitations (honest)

- Families without a converted tree on this machine (deepseek-pro, gigachat,
  kimi-k3/k3.1-pro, minimax×2, kimi-k2.7, ling, beam, step, flint,
  mistral-large, glm-5.2, mimo): the barrier is unit/kernel tests + provenance
  + fast framing tests. There are no real weights for them — that is a
  limitation, not a pass.
- The ornith converter and model delegates stayed family-side (justified
  above).
- Re-seeding `tests/perf/perf_baselines.json` was not done (forbidden by the
  criterion).

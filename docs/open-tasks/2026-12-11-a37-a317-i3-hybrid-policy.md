# A3.7 / A3.17 / I3 / G11 / O2 / O4 / O5 — TDD closure (2026-12-11)

Branch: `fix/a37-a317-i3-hybrid-policy` (base `f81b5257`). No commit or push:
the operator did not request one.

## A3.7 — Gemma NVFP4 embedding gather OOB

The production fix was already in `ea34fbaf`; the open-task row was stale. This
session added the regression to the binary that originally failed and proved
non-vacuity by mutation.

- New case in `tests/test_gemma_moe_model.cpp`: four invalid prompt ids
  (`INT32_MIN`, `-1`, `64`, `1<<20`) must return `ok=false` with a non-empty
  error, and a subsequent valid request through the same model must succeed.
- Current tree: PASS.
- Mutation: temporarily removed the `RunGemmaGeneration` prompt-id guard. The
  new case FAILED; the log shows `RunGemmaGeneration rc=700`, and the following
  valid request failed with `kv alloc failed`. Restored the guard: the `.cu` is
  byte-identical (`git diff --exit-code` on that file) and the test is green.
- The sibling `test_gemma_moe_med2_model` passes too.

## A3.17 — device-free `test_int8_quant.cu` given to nvcc

- RED: new `test_infrastructure_guard` case checked for a host `.cpp`, no `.cu`,
  an `lsx_add_test` registration and absence from every `foreach(qt ...)` CUDA
  loop. It failed 4 assertions on the old wiring.
- Fix: `git mv tests/test_int8_quant.cu tests/test_int8_quant.cpp`, removed it
  from the CUDA loop, registered with `lsx_add_test(NAME test_int8_quant LINK
  lsxcommon)`. The grouped inference label and GPU resource lock remain: the
  quantizer under test is CUDA code inside `lsxcommon`.
- GREEN: `test_int8_quant` and `test_infrastructure_guard` pass. The compile
  command for `test_int8_quant.cpp` is `/usr/bin/c++`; there is no nvcc/
  `cudafe++` step for this target.

## I3 — artifact identity was never checked against the store

`check_store_rows` now hashes every present declared built profile's
`artifact.fb` and compares its SHA-256 and byte length.

- `tools/test_artifact_identity.py` (registered `fast`) was RED first
  (`AssertionError: []`), then green after the implementation. It pins:
  matching bytes pass; a changed artifact fails; a declared waiver keeps the
  verdict visible and green; a new actual fingerprint escapes the old waiver;
  refreshing the manifest makes the old waiver stale; a wrong byte count fails.
- `store_check_selftest` grew from 23 to 31 behaviours, covering the same
  contract and waiver parsing.
- A waiver for kind `artifact_identity` carries
  `org/model/profile/<actual-sha256>:<actual-bytes>` in its path. It is
  deliberately separate from undeclared-artifact waivers and from the
  non-waivable `built_with_nothing`.
- Mellum2's byte count was a pure metadata error (its digest already matched)
  and is corrected: `243704` → `247176`.
- Three pre-existing mismatches are declared in `tools/store_drift.json`; no
  digest was edited without re-running gates:
  `Qwen/Qwen3.5-9B/int8-w8a16`,
  `google/gemma-4-12B-it/nvfp4`,
  `nvidia/Cosmos3-Edge/bf16`.
- Real-store verification:
  `python3 tools/gen_model_manifest.py --check-store --artifact-root
  /mnt/fast_storage/lsx_artifact --source-root /mnt/fast_storage/lsx_model`
  exits 0 with the three identity mismatches printed as `WAIVED` (plus the two
  pre-existing source waivers and three reclaimed-artifact warnings).
- `python3 tools/gen_model_manifest.py --check --strict` passes;
  `docs/MODELS.md` regenerated for the harness-written perf row.

## G11 / O2 / O4 / O5 — hybrid thread and placement policy

### RED → GREEN

- `test_cpu_moe_hybrid_threads` first failed 6 assertions against the 64-thread
  policy (`HybridThreadTarget(80,210) == 64`, `kHybridMaxThreads == 64`).
- The new `hybrid_policy` tests then failed to link (undefined API), before
  `libs/lsxcommon/src/hybrid_policy.cpp` existed; after implementation the
  policy cases pass.
- `test_gigachat_moe_omni_model` failed against the planned
  `auto_host_experts=false` assertion while the field was still true.
- The Omni auto SelfCheck gate was red twice for the right reasons:
  - expecting the device hash under the old auto host policy produced
    `e8fa6d8fe13eab1e` vs `88558c52b20bf065`;
  - the old auto host policy restored after the first fix reproduced that
    mismatch, proving the gate distinguishes placements.
- The explicit all-cpu SelfCheck was first run with a placeholder hash and
  failed at the measured `8e50e5f37497150e`; the manifest was then set to that
  measured value.

### The measurement that changed the decision

After removing the 64-thread cap, the same Release binary and canonical
2048-token prompt give:

| placement | result |
|---|---|
| device (`LSX_CPU_MOE=off`) | **9.6 t/s** (direct `lsxbenchmark`) |
| automatic host split (`LSX_CPU_MOE=`) | **11.6 t/s** (direct `lsxbenchmark`; perf row **11.61**) |
| explicit all-cpu (`LSX_CPU_MOE=all-cpu`) | **11.0 t/s** (`test_perf_baseline` protocol) |

So the old 5.69/4.79 host numbers were the cap, not a reason to veto the host
path. Omni keeps `auto_host_experts = true`. The policy hook is available for a
future model only on current same-protocol evidence.

### Shipped policy

- `kHybridMaxThreads` is the pool's hard safety ceiling (256), not a measured
  knee. `kHostStreamGbs` / `kPerThreadStreamGbs` are gone; an uncalibrated
  bandwidth argument cannot shrink the pool. `LSX_CPU_MOE_THREADS` remains the
  explicit cap.
- `hybrid_policy.{h,cpp}` is the one pure table for `auto`, `off`, `all-gpu`,
  `all-cpu`: whether to start the hybrid context and whether the host is the
  primary expert reader.
- `GcPipelineDims::auto_host_experts` carries the model-level auto veto, and
  both the GigaChat loader pinning decision and the pipeline startup use the
  shared table. Explicit `all-cpu` still reaches the host backend even when a
  model vetoes auto-host.
- Omni has three SelfCheck targets: device `88558c52b20bf065`, auto
  `e8fa6d8fe13eab1e`, all-cpu `8e50e5f37497150e` — all PASS ×3 bit-exact.
  `test_gigachat_moe_708b_selfcheck_hybrid` also passes at 80 threads.

## Verification

- `ctest --preset linux-debug` → exit 0 (14 skips for absent source stores).
- Scoped debug set → **8/8** pass:
  `test_gemma_moe_model`, `test_gemma_moe_med2_model`,
  `test_gigachat_moe_omni_model`, `test_cpu_moe_hybrid_threads`,
  `test_int8_quant`, `test_exec_dispatch`, `test_infrastructure_guard`,
  `test_artifact_identity`.
- `test_cpu_moe_hybrid_threads`, `test_exec_dispatch` pass.
- Release Omni selfchecks (device/auto/all-cpu) and the 708B hybrid selfcheck
  pass serially: **4/4**.
- `test_perf_baseline_gigachat_omni_cpu_moe` run twice, both PASS; the harness
  wrote `cpu-moe = 11.61 t/s` into `tests/perf/perf_baselines.json`.
- `python3 tools/gen_model_manifest.py --store-self-test` → **31/31**.
- `python3 tools/test_artifact_identity.py` → pass.
- `python3 tools/gen_model_manifest.py --check --strict` → pass.
- `python3 tools/check_open_tasks.py` still reports only the pre-existing
  stale `G5`/`G6`/`V` and missing `A4`/`C`/`Ro` citations; none of the IDs
  touched here is in the failure list.

# ZAYA Residual NVFP4 Expert Plane Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Give every routed ZAYA expert a second, independently quantized NVFP4 residual plane so the real artifact reproduces the BF16-source FSI-02 string while remaining NVFP4-only.

**Architecture:** The converter writes a sibling residual `ExpertSchema` file per expert (`exp_<E>_res.arrow`). The loader reads base and residual payloads into separate `LsxNvfp4Weight` members and separate device pointer tables, accepting legacy base-only trees but rejecting mixed trees. Inference runs the base GEMV followed by `RunLsxNvfp4GemmSeq1GemmVExpertBatchIds(..., acc=true)` into the same output, so the residual dot adds before the single output rounding. The VRAM policy declares the extra plane.

**Tech Stack:** C++20, CUDA 12.6+/13.x, Arrow IPC, model-neutral NVFP4 codec/GEMV, Catch2, Python capture/oracle helpers.

**Spec:** `docs/superpowers/specs/2026-12-11-zaya-residual-nvfp4-design.md`

## Global Constraints

- Only `zaya1.5-8b-diffusion` may be modified or run; no other model target.
- No git commits: the operator did not request one.
- NVFP4-only: residual planes use the same `NVFP4` dtype/codec; no BF16 expert profile, no new codec bit.
- `w_res = BF16_source - dequant(NVFP4_base)` through the shared `QuantizeSliceBf16Residual` / `quantize_residual_tensor_gpu` contract.
- Base expert files must remain byte-identical to the current format; residual files use `ExpertSchema` and live under `experts/` for verifier reachability.
- Tests go red before the implementation exists; do not weaken a test to fit a failure.
- Real files: source `/mnt/fast_storage/lsx_model/Zyphra/ZAYA1.5-8B-Diffusion`, artifact root `/mnt/fast_storage/lsx_artifact`, scratch `/mnt/fast_storage/tmp`.

## Review Focus

- A legacy base-only artifact must still load and run; mixed present/absent residual files must fail loudly.
- A malformed residual payload must fail the same geometry/size checks as the base, not load silently.
- Residual tables must be null when absent, non-null together, and released exactly once (`Free()` is idempotent).
- Residual filenames must keep the verifier's `experts/layer_<n>/` layer assignment and must be declared in `artifact.fb`.
- The reported `nvfp4_tensor_count`, plane count, VRAM profile and `resident_bytes` must all change consistently with the added plane.

---

### Task 1: Converter writes residual expert records and accounts for them

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/zaya_moe_convert.h`
- Modify: `libs/lsxcommon/src/zaya_moe_convert.cpp`
- Test: `tests/test_zaya_moe_convert.cpp`

**Interfaces:**
- Produces: `std::filesystem::path ZayaExpertResidualArrowPath(const std::filesystem::path &root, int layer, int expert);`
- Produces: `nvfp4_tensor_count == layers * experts * 6`, `total_pinned_tensors == active_tensors`.
- Produces: `VramTensorPolicy::has_residual` from routed expert tensors, so `EstimateVram` doubles them and leaves dense planes unchanged.

- [x] **Step 1: Write the failing converter tests.** Extend `tests/test_zaya_moe_convert.cpp`:
  - In `zaya artifact accounting excludes the stored-out draft heads`, pass the residual predicate as the policy's `has_residual` and require `top.nvfp4_tensor_count == layers * experts * 6`.
  - Add `TEST_CASE("zaya writes a residual plane that reconstructs better than the base")`: convert the synthetic checkpoint; for every layer/expert require `ZayaExpertResidualArrowPath(out, l, e)` to exist. Load base/residual `ExpertSchema::UnpackBatch`; dequantize one gate, one up and one down matrix from layer 0/expert 0; compare `base` and `base+res` against the source BF16 matrix from `zayatest::Tensors()`, asserting the residual rel-L2 is less than half the base rel-L2.
  - Add a helper to dequantize a `PackedExpert` plane with `E2M1Value`/`E4M3ScaleToFloat` and a BF16 byte reader.
  - Update existing expectations to `nvfp4_tensor_count = layers * experts * 6`.

- [x] **Step 2: Run RED.**
  Run: `TMPDIR=/mnt/fast_storage/tmp LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1 ./build/linux-debug/tests/test_zaya_moe_convert`
  Expected: the residual path and residual count are absent; the reconstruction case fails.

- [x] **Step 3: Implement the converter.** In `zaya_moe_convert.cpp`:
  - Add `ZayaExpertResidualArrowPath` as `experts/layer_<L>/exp_<E>_res.arrow`.
  - Declare it in `zaya_moe_convert.h` (include `<filesystem>`).
  - For each expert's gate/up/down base record, call `QuantizeSliceBf16Residual(source_bytes, numel, base, residual)` with the residual shape initialized; pack the three residual records into a second `PackedExpert`; write it with `WriteExpertArrow(res_path, pe_res)`.
  - Change `nvfp4_tensor_count` to `num_layers * num_experts * 3 * 2`; keep `total_pinned_tensors = active_tensors`.
  - In the VRAM policy set `has_residual` to the routed-expert predicate (all three projections) and leave `residual_planes` at its default 1.
  - Write a small human-readable index field `"residual_nvfp4_tensors": <count>` alongside `nvfp4_tensor_count`; do not add any codec field.

- [x] **Step 4: Run GREEN.**
  Run: `TMPDIR=/mnt/fast_storage/tmp LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1 ./build/linux-debug/tests/test_zaya_moe_convert`
  Expected: aggregate PASS; residual reconstruction is at least 2x better.

- [x] **Step 5: Record in the ledger.** Append the Task 1 RED/GREEN log paths; no commit.

### Task 2: Loader reads base and residual planes with legacy compatibility

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/zaya_moe_load.h`
- Modify: `libs/lsxcommon/src/zaya_moe_load.cpp`
- Test: `tests/test_zaya_moe_loader.cpp`
- Test: `tests/test_arrow_usage_guard.cpp` only if the single `UnpackBatch` call-site count needs refactoring (keep it at one literal call site)

**Interfaces:**
- Consumes: `ZayaExpertResidualArrowPath(root, layer, expert)` from Task 1.
- Produces: `ZayaExpertWeights::{gate_res,up_res,down_res}`; `ZayaLayerWeights::{d_gate_res_rows,d_up_res_rows,d_down_res_rows}`; all nullable.
- Produces: one literal `ExpertSchema::UnpackBatch` call site shared by base/residual reads.

- [x] **Step 1: Write failing loader tests.** Add to the existing upload test: `ew.gate_res`, `ew.up_res`, `ew.down_res` payloads and `lw.d_*_res_rows` non-null. Add `TEST_CASE("load zaya accepts a legacy base-only tree")`: delete every `*_res.arrow` after conversion, load, require success and null residual members. Add `TEST_CASE("load zaya refuses a mixed residual tree")`: delete one residual file, require failure with `"residual"` in the error.

- [x] **Step 2: Run RED.** Build `test_zaya_moe_loader`; the new tests reference added fields (compile red at first), then after adding fields only they fail at runtime because the loader does not read residual records.

- [x] **Step 3: Implement types and loading.**
  - Add the three residual members to `ZayaExpertWeights` and residual table pointers to `ZayaLayerWeights`; `Free()` releases all residual planes.
  - Factor one anonymous-namespace `UnpackExpert(path, batch)` helper so the literal `ExpertSchema::UnpackBatch` call appears once.
  - Determine residual mode from the first expert, require every other expert to match, and upload base then residual with the same geometry checks as the base (`I x H`, `H x I`, packed/scale sizes).
  - Upload residual pointer tables only in residual mode.

- [x] **Step 4: Run GREEN.** `test_zaya_moe_loader` and `test_arrow_usage_guard` (release/debug as available) pass.

- [x] **Step 5: Record in the ledger.**

### Task 3: Inference accumulates the residual expert dot

**Files:**
- Modify: `libs/lsxcommon/src/zaya_moe_inference.cu`
- Test: `tests/test_zaya_moe_kernels.cu`

**Interfaces:**
- Consumes: residual `LsxExpertPtrRow` tables on `ZayaLayerWeights`.
- Produces: `RunZayaExpert` runs base then residual GEMV with `acc=true` for gate, up, and down when all residual tables are present; rejects partial residual tables.

- [x] **Step 1: Write the failing kernel test.** Add `TEST_CASE("zaya routed expert accumulates the residual plane")`: convert/load the synthetic fixture, run `RunZayaExpert` with route id 1/weight 0.75 into `full`; copy `ZayaLayerWeights` with all three residual table pointers nulled and run into `base`; require non-zero output and require at least one element differs. Also verify a zero-weight route stays exactly zero when residual tables are present.

- [x] **Step 2: Run RED.** The converter now writes residual files but the loader from Task 2 fills them; `RunZayaExpert` ignores them, so `full` equals `base`.

- [x] **Step 3: Implement residual accumulation.** In `RunZayaExpert`, validate all-or-none tables, add the residual `RunLsxNvfp4GemmSeq1GemmVExpertBatchIds(..., acc=true)` after each base call, and leave the base-only path byte-identical when the tables are null. Calls use the same `count/x_stride/K/N` and the same IDs.

- [x] **Step 4: Run GREEN.** `test_zaya_moe_kernels` passes, including zero route and non-zero residual.

- [x] **Step 5: Record in the ledger.**

### Task 4: Build the real residual artifact and measure every lifecycle gate

**Files:** none in code beyond Tasks 1-3; update manifest and generated docs after measuring.

- [x] **Step 1: Full debug build and targeted tests.** `cmake --build --preset linux-debug -j 48`; run `test_zaya_moe_convert`, `test_zaya_moe_loader`, `test_zaya_moe_model`, `test_zaya_moe_kernels`, `test_zaya_moe_tool_framing`, `test_manifest_sync`, `test_model_suite_guard`, `test_model_independence_guard`, `test_code_naming_guard`, `test_arrow_usage_guard`, `test_index_layout`, `test_path_shape_guard`, `test_ctest_labels_guard`.

- [x] **Step 2: Release build and reconvert.** Build the release target set, remove the old artifact directory, convert into `/mnt/fast_storage/lsx_artifact/Zyphra/ZAYA1.5-8B-Diffusion/nvfp4`, and run `lsxforge --verify`.

- [x] **Step 3: Record actual artifact facts.** Read `artifact.fb` sha256/bytes, tree bytes, plane count, codec mask, `nvfp4_tensor_count`, `total_pinned_tensors`, and the new VRAM profile. Update `models/Zyphra/ZAYA1.5-8B-Diffusion.json`, regenerate `docs/MODELS.md`, and re-run registry/source/store checks.

- [x] **Step 4: Real gates.** Run `ctest --test-dir build/linux-release-znver4-aocc -L '^model-zaya1_5-8b-diffusion$' -j 1 --output-on-failure`. Expected: all 11 pass including FSI-02 3/3. If FSI-02 still fails, stop and use the teacher-forced/source-vs-engine probe to localize rather than touching the golden.

- [x] **Step 5: Real source/probe evidence.** Run the `[real]` ZAYA test with `LSX_TEST_ZAYA1_5_8B_DIFFUSION_ROOT`, and confirm FSI answer text against the golden.

### Task 5: Perf, report and final branch audit

**Files:**
- Modify: `tests/perf/perf_baselines.json` only through the harness
- Modify: `docs/model-reports/2026-12-11-ZAYA1.5-8B-Diffusion.md`
- Modify: `docs/open-tasks/live/models/zaya1.5-8b-diffusion.md`, `docs/OPEN_TASKS.md`, `docs/SELFCHECK_MATRIX.md`
- Modify: `.superpowers/sdd/.../progress.md`

- [x] **Step 1: Seed through the harness.** Run the release `test_perf_baseline_zaya1_5_8b_diffusion` once (it writes both modes). Re-run only if the harness requires comparison evidence; never hand-edit JSON.

- [x] **Step 2: Update evidence.** Report the residual architecture, measured base+res weight error, final artifact identity/VRAM/plane count, all gate verdicts including FSI 3/3, and the new perf numbers. Close or narrow R29 based on the actual FSI result.

- [x] **Step 3: Final fast sweep and guards.** `ctest --preset linux-debug -j 24` plus the 10 registry/store/source guards and `gen_model_manifest.py --check --strict`.

- [x] **Step 4: Whole-branch self-review.** `git diff --check`, `git status --short --branch`, review the complete uncommitted diff (no subagents per `AGENTS.md`), and record any remaining limitation. No commit.

## Self-review against the spec

- Two-plane NVFP4 with `acc=true` is Task 3; converter contract and accounting is Task 1; loader all-or-none/legacy behavior is Task 2; VRAM/artifact identity is Task 4; real gates/perf/docs are Tasks 4-5.
- The most likely failure modes are covered by tests: legacy artifact, mixed residual tree, malformed residual, byte accounting, duplicate free, verifier reachability, and a residual plane that exists but is not used.

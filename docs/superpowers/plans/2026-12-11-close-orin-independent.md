# Close Orin-independent Open Work Implementation Plan

> **For agentic workers:** use superpowers:executing-plans. The repository
> forbids subagents; all edits and verification happen in this session.

**Goal:** close every currently open item whose decisive evidence can be
produced on the RTX 5090 host, while leaving Orin-only claims explicit.

**Architecture:** small test-first fixes for the synthetic kernel fixture and
the two guards; a layer-at-a-time writer for Granite-Switch; measured
reconciliation of the existing MedGemma streaming fix; and a gate-backed
artifact-identity refresh for Cosmos bf16.

**Tech Stack:** C++20, CUDA 13.5, Catch2 v3, CMake/CTest, Python 3, Arrow IPC.

**Spec:** `docs/superpowers/specs/2026-12-11-close-orin-independent-design.md`

## Global Constraints

- TDD: observe RED before each implementation; mutation/non-vacuity check every
  new guard.
- Do not commit, merge or push.
- GPU-labelled verification runs serially. `fast` may run in parallel.
- `test_manifest_sync --strict` must stay green; never claim a test file without
  registering it.
- Regenerate `docs/MODELS.md` after a manifest change.

## Review Focus

- A partial store with one valid row must pass, while an empty or
  placeholder-only store must not pass vacuously.
- A ctest command pointing outside the build tree must not be mistaken for a
  missing build artifact.
- Granite's output must remain loadable and identical in content to the current
  converter for both nvfp4 and int8 profiles.
- Flushing a layer must not change adapter trimming or residual-plane
  placement.
- Cosmos identity must be refreshed only after the actual tree passes its gate
  on this host.

---

### Task 1: A3.14 fused-linear fixture

**Files:**
- Modify: `tests/test_qwen_dense_fused_linear_attn.cu:254-265`
- Modify: `docs/open-tasks/live/engine-defects.md`
- Modify: `docs/OPEN_TASKS.md`

**Interfaces:**
- Consumes: `attn::AttnGeometry::hidden_size`, read by
  `RunAttnLinearAttention`.
- Produces: a synthetic fixture satisfying the production contract; no
  production API change.

- [ ] **Step 1: Confirm RED.** Run
  `ctest --test-dir build/linux-debug -R '^test_qwen_dense_fused_linear_attn$' --output-on-failure -j 1`.
  Expected on the current tree: one failure, `1 == 0` at line 297 with
  `geom nk=2 kd=8`; the other two cases pass.
- [ ] **Step 2: Fix the fixture.** In the full-layer `run_geom` lambda set
  `geo.hidden_size = H;` beside the other geometry assignments. The local `H`
  is exactly the value the test allocates and passes to `FillNvfp4`.
- [ ] **Step 3: Verify GREEN.** Rebuild the target and run the same ctest.
  Expected: 3/3 cases, 0 failures. Also run the release target if the release
  binary is current.
- [ ] **Step 4: Record the root cause.** Replace the A3.14 open section with a
  closed note: the neutral entry consumed `geo.hidden_size`, the fixture set
  only head counts/dimensions, and the early `H <= 0` guard correctly rejected
  the call. Update the `OPEN_TASKS.md` row.

### Task 2: partial source store policy

**Files:**
- Modify: `tests/test_manifest_sync.cpp:356-390`

**Interfaces:**
- Produces:
  ```cpp
  struct SourceStoreAudit { int present = 0; int placeholders = 0; int absent = 0; };
  template <typename Rows>
  SourceStoreAudit AuditSourceStore(const fs::path &source_root, const Rows &rows);
  ```
  Counts directories with checkpoint files, directories without them, and
  absent directories respectively.

- [ ] **Step 1: Write the failing test.** Add a case that creates a temporary
  source root with exactly one compiled row's `org/dir/config.json`, calls
  `AuditSourceStore(root, lsxmanifest::kModels)`, and asserts
  `present == 1`, `absent == kModelCount - 1`, `placeholders == 0`.
- [ ] **Step 2: Verify RED.** The test fails to compile because
  `AuditSourceStore` does not exist.
- [ ] **Step 3: Implement the audit and policy.** Extract the directory walk
  into the helper. The existing real-store test requires `present > 0`, prints
  all three counters, and does not fail merely because `absent > 0`. Keep the
  `source_root` absent/not-a-directory SKIP.
- [ ] **Step 4: Verify GREEN.** Run `test_manifest_sync` with the real store
  roots. Expected on this host: pass; the new partial-store case passes with
  one present row and all other rows counted `absent`.
- [ ] **Step 5: Update the open-task note** describing the chosen policy and
  why it does not prove store completeness.

### Task 3: ctest build-rule guard

**Files:**
- Create: `tools/test_ctest_build_rules.py`
- Modify: `tests/CMakeLists.txt` near the other fast Python guards
- Modify: `docs/open-tasks/live/infra-migrations.md`
- Modify: `docs/OPEN_TASKS.md`

**Interfaces:**
- Produces:
  ```python
  def missing_build_commands(ctest_info: dict, build_dir: Path) -> list[tuple[str, str]]
  ```
  Checks only an absolute first command argument lexically inside
  `build_dir`. Commands outside it (Python, shell, system tools) are not build
  artifacts. The script self-tests this function with a present executable,
  a missing executable, and an outside-tree command, then audits the real
  `ctest --show-only=json-v1` output.

- [ ] **Step 1: Write the test and registration.** Register
  `test_ctest_build_rules` as `fast`, passing `${CMAKE_BINARY_DIR}` and
  `${CMAKE_CTEST_COMMAND}`. The Python file contains the synthetic self-test
  and real audit. Expected RED until the implementation is added.
- [ ] **Step 2: Implement the script.** Require at least 500 audited commands;
  print every missing `(test, path)` and exit 1, otherwise print the count and
  exit 0. Use no third-party Python packages.
- [ ] **Step 3: Run GREEN.** On this Debug tree expect 843 commands audited
  and zero missing. Run the Release tree audit too; expect zero missing.
- [ ] **Step 4: Mutation check.** In the synthetic self-test, assert that
  removing the present file changes the verdict. This proves the guard can
  fail rather than merely counting commands.
- [ ] **Step 5: Close the old "98 of 673" note** with the current measured
  state and the new guard. Do not claim the guard rebuilds a missing target;
  it makes the condition visible.

### Task 4: Granite-Switch bounded staging

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/granite_dense_switch_convert.h`
- Modify: `libs/lsxcommon/src/granite_dense_switch_convert.cpp`
- Modify: `tests/test_granite_switch_convert.cpp`

**Interfaces:**
- Produces:
  ```cpp
  struct GraniteSwitchConversionStats {
      int64_t peak_staged_host_bytes = 0;
      int layers_flushed = 0;
  };
  arrow::Status ConvertGraniteSwitchModel(
      const std::string &input_path, const std::string &output_root,
      lsxcommon::CodecProfile profile = lsxcommon::CodecProfile::kDefault,
      GraniteSwitchConversionStats *stats = nullptr);
  ```
  Existing three-argument calls are unchanged.

- [ ] **Step 1: Write the failing test.** Add
  `granite-switch conversion releases each layer as it completes`. Build the
  synthetic model, record total source payload bytes, call with
  `kInt8W8A16` and a stats pointer, and assert `layers_flushed == 2`,
  `peak_staged_host_bytes > 0`, `peak_staged_host_bytes < total_source_bytes`,
  and both `layer_0.arrow` / `layer_1.arrow` exist.
- [ ] **Step 2: Verify RED.** Compile fails because the stats type and fourth
  parameter do not exist.
- [ ] **Step 3: Add the pre-pass.** Count expected source tensors per layer and
  for globals, excluding only `SwitchLut` (verified but not stored). Track
  `seen_per_layer` and `seen_global` as each tensor is processed.
- [ ] **Step 4: Move adapter trimming into a per-layer flush.** When the last
  expected tensor of a layer arrives, trim that layer's stacked LoRA records,
  write its `_nvfp4`, raw and adapter files, release the vectors, and increment
  `layers_flushed`. Use `PinnedSchema::MakeBatchDraining` for raw/adapter
  records. Flush globals as soon as all global tensors arrived. Keep the
  existing final safety flush for an unanticipated group.
- [ ] **Step 5: Track the measured peak.** Before each flush and immediately
  before writing a completed layer, sum the remaining global/raw/NVFP4/adapter
  payload vectors. Store the high-water mark in `stats`.
- [ ] **Step 6: Verify GREEN.** Run `test_granite_switch_convert`,
  `test_granite_switch_loader`, `test_granite_switch_model`, and the int8
  converter cases. Expected: all pass, with the new staging test green.
- [ ] **Step 7: Real conversion on the 5090.** Convert the 8B source to a
  temporary artifact root, record peak RSS with `/usr/bin/time -v`, and run the
  resulting tree's loader/model selfcheck if the target permits it. Do not
  replace the Orin artifact or claim Orin memory evidence.
- [ ] **Step 8: Update R27.** Record the implementation and the 5090
  measurement. Leave an explicit Orin-only validation line unless the task is
  actually exercised there.

### Task 5: MedGemma streaming reconciliation and real 5090 conversion

**Files:**
- Modify if needed: `docs/open-tasks/live/models/medgemma-2-e4b-it.md`
- Modify if needed: `docs/model-reports/2026-12-08-MedGemma-2-E4B-IT-Orin-int8-w8a16.md`

**Interfaces:**
- Consumes: existing `GemmaDenseConversionStats`,
  `gemma_dense::ConvertGemmaDenseModel(..., &stats)`, and the streaming APIs
  from commits `6a3ce7b7`, `c025cae2`, `960b0dd0`.

- [ ] **Step 1: Verify the landed tests.** Run
  `test_gemma_dense_e4b_convert` and `test_int8_quant_blocked` on the 5090.
  Expected: both pass.
- [ ] **Step 2: Real conversion.** Build release `lsxforge`, set
  `LSX_ARTIFACT_ROOT=/tmp/opencode/medgemma-int8-root`, run
  `lsxforge --gemma4dense --input /mnt/fast_storage/lsx_model/google/medgemma-2-E4B-it --codec-profile int8-w8a16`
  under `/usr/bin/time -v`. Record exit code, peak RSS and output tree bytes.
- [ ] **Step 3: Reconcile the stale note.** Replace the statement that the
  source is still materialised with the measured current state. If the output
  peak remains, keep the block-writer/Orin validation item open and say so
  plainly; do not close the task by wording.
- [ ] **Step 4: Verify the temporary artifact** with the available converter/
  loader checks. No manifest identity change unless the artifact is actually
  installed into the store (it is not).

### Task 6: Cosmos bf16 identity on this host

**Files:**
- Modify: `models/nvidia/Cosmos3-Edge.json`
- Modify: `tools/store_drift.json`
- Modify: `docs/MODELS.md` (generated)
- Modify: `docs/open-tasks/live/models/cosmos3-edge.md` if a note is needed

- [ ] **Step 1: Run the gate on the actual tree.** With
  `LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact` and
  `LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model`, run
  `test_cosmos_dense_selfcheck` from the release tree. Expected: pass, ×3
  bit-exact. Record its hash on this host.
- [ ] **Step 2: Compute identity.** SHA-256 of
  `nvidia/Cosmos3-Edge/bf16/artifact.fb`, byte count, tree bytes and plane
  count. Expected current identity:
  `98ab03566cdcd44deb130a3a32cd13992fa787afa5b797ea7e1dd483b6b48a38`,
  4408 bytes.
- [ ] **Step 3: Refresh the manifest and remove the waiver.** Set the bf16
  artifact digest to the measured value; update tree bytes/planes only if the
  measured tree differs. Keep the Orin gate evidence distinct from the 5090
  run. Remove the matching `artifact_identity` entry from
  `tools/store_drift.json`.
- [ ] **Step 4: Verify.** Regenerate `docs/MODELS.md`; run
  `gen_model_manifest.py --check-store` with both real roots and `--check
  --strict`. Expected: zero failures and no Cosmos identity waiver.

### Task 7: final verification and honest status

- [ ] Run the scoped Debug set: A3.14, `test_manifest_sync`,
  `test_infrastructure_guard`, Granite converter/loader/model, MedGemma
  converter, int8 blocked quantizer.
- [ ] Run `ctest --preset linux-debug`; expected exit 0.
- [ ] Run the real store self-tests and checks:
  `--store-self-test`, `tools/test_artifact_identity.py`, `--check --strict`,
  `--check-store`.
- [ ] Update `docs/OPEN_TASKS.md`, the live files and closed-work index with
  measured values. Leave Qwen int8 identity, Orin-only memory validation and
  Cosmos R23/R24/R25 explicitly open.
- [ ] Report exactly which commands ran and which claims were not produced.

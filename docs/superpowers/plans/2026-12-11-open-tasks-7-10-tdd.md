# Open tasks 7–10 TDD closure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close A3.7 (Gemma NVFP4 embedding OOB), A3.17 (device-free CUDA test TU), the I3 artifact-identity gap, and the G11/O2/O4 hybrid-placement defects with regression tests that are observed red before the fix.

**Architecture:** Keep the fixes local to their owning layers. The Gemma token-bound guard is already present on `main`, so the work is a regression test plus mutation proof and closure of the stale record. `test_int8_quant` moves to the host compiler. The store checker gains exact artifact identity verification (SHA-256 and byte length) with a non-silent, fingerprint-scoped waiver path for legacy drift. Hybrid execution gains one pure placement-policy unit, a physical-core thread policy, and three real-weight Omni placement gates (device, automatic host split, explicit all-cpu).

**Tech Stack:** C++20, CUDA 13.5, Catch2, CMake/CTest, Python 3, JSON manifests.

**Spec:** `docs/open-tasks/live/engine-defects.md` (A3.7/A3.17), `docs/open-tasks/live/instruments-and-guards.md` (I3/G11), `docs/open-tasks/live/models/gigachat3.5-omni-432b-a28b.md` (O2/O4/O5).

## Global Constraints

- Work on branch `fix/a37-a317-i3-hybrid-policy`; no commits without an explicit operator request.
- TDD: every new regression test is run and observed failing before the implementation that makes it pass.
- One GPU workload at a time; check `nvidia-smi --query-compute-apps` before every device run.
- Real-weight selfchecks/perf run on `build/linux-release-znver4-aocc`; fast host/synthetic tests on `build/linux-debug`.
- No synthetic perf values: any changed perf row is written by `test_perf_baseline` from the canonical 2048-token protocol.
- Keep `LSX_CPU_MOE=all-cpu` as an explicit test-only placement override even when automatic host placement is vetoed for a model.

## Review Focus

- A malformed or out-of-vocabulary token must never reach the Gemma embedding gather, and the next valid request must still work.
- A host-only test TU must not be reintroduced into an NVCC object library.
- A digest waiver must stop applying when the artifact's actual digest/size changes; a fixed artifact must make its waiver stale.
- Omni's automatic path must stay on the measured host split (`e8fa6d8fe13eab1e`), its explicit `all-cpu` path must reach the host backend (`8e50e5f37497150e`), and its device-only target must keep the existing reference (`88558c52b20bf065`).
- The 64-thread policy must not silently return; the previous 80-thread measurement is the regression baseline.

---

### Task 1: A3.7 — Gemma embedding bounds regression

**Files:**
- Modify: `tests/test_gemma_moe_model.cpp`
- Modify: `docs/open-tasks/live/engine-defects.md`
- Modify: `docs/OPEN_TASKS.md`

**Interfaces:**
- Consumes: `MakeConvertedSynthetic()`, `LsxModelFactory::Create`, the existing `RunGemmaGeneration` input-id guard.
- Produces: a regression case proving invalid prompt ids fail cleanly and a subsequent valid request succeeds.

- [ ] **Step 1: Write the failing regression test** in `tests/test_gemma_moe_model.cpp`:

```cpp
TEST_CASE("gemma MoE refuses out-of-vocabulary input ids without poisoning the model",
          "[gemma][model][bounds]") {
    auto out = MakeConvertedSynthetic();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.synthetic = true;
    cfg.model_type = "gemma-4-26b-a4b-it";
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());

    for (const int32_t bad : {std::numeric_limits<int32_t>::min(), -1, 64,
                              1 << 20}) {
        lsxcommon::ModelRequest req;
        req.input_ids = {0, 3, bad, 7};
        req.max_gen_tokens = 1;
        const auto r = model->Infer(req);
        INFO("id " << bad << ": " << r.error_msg);
        CHECK_FALSE(r.ok);
        CHECK_FALSE(r.error_msg.empty());
    }

    lsxcommon::ModelRequest ok;
    ok.input_ids = {0, 3, 5, 7};
    ok.max_gen_tokens = 2;
    const auto after = model->Infer(ok);
    INFO("valid request after rejected ids: " << after.error_msg);
    CHECK(after.ok);
    CHECK_FALSE(after.gen_tokens.empty());

    model->Unload();
    fs::remove_all(out.parent_path());
}
```

- [ ] **Step 2: Run it against the current tree** (`cmake --build build/linux-debug --target test_gemma_moe_model -j 16 && ctest --test-dir build/linux-debug -R '^test_gemma_moe_model$' --output-on-failure -j 1`). Expected: PASS, because `ea34fbaf` already landed the guard.
- [ ] **Step 3: Mutation-check the test** by temporarily removing the `for (int32_t id : input_ids)` guard from `RunGemmaGeneration`, rebuilding only `test_gemma_moe_model`, and running the new case. Expected: FAIL/illegal-address path. Restore the guard immediately and confirm the original file is byte-identical (`git diff --exit-code -- libs/lsxcommon/src/gemma_moe_inference.cu` after restoring only that file).
- [ ] **Step 4: Re-run the restored test**. Expected: PASS.
- [ ] **Step 5: Close the stale record** in `docs/open-tasks/live/engine-defects.md` and `docs/OPEN_TASKS.md` with the mutation evidence and the existing fix commit `ea34fbaf`.

### Task 2: A3.17 — move `test_int8_quant` off NVCC

**Files:**
- Modify: `tests/test_infrastructure_guard.cpp`
- Rename: `tests/test_int8_quant.cu` → `tests/test_int8_quant.cpp`
- Modify: `tests/CMakeLists.txt`
- Modify: `docs/open-tasks/live/engine-defects.md`
- Modify: `docs/OPEN_TASKS.md`

**Interfaces:**
- Consumes: `StripHashComments`, `ReadFile`, `LSX_SOURCE_DIR`.
- Produces: an infrastructure guard proving the known device-free test is a host TU and is not in the CUDA test loop.

- [ ] **Step 1: Add the guard test** to `tests/test_infrastructure_guard.cpp`:

```cpp
TEST_CASE("infra guard: the device-free int8 quantizer test uses the host compiler",
          "[guard][infra]") {
    const fs::path root(LSX_SOURCE_DIR);
    const std::string cmake = StripHashComments(
        ReadFile(root / "tests" / "CMakeLists.txt"));

    CHECK(fs::exists(root / "tests" / "test_int8_quant.cpp"));
    CHECK_FALSE(fs::exists(root / "tests" / "test_int8_quant.cu"));
    CHECK(cmake.find("lsx_add_test(NAME test_int8_quant ") !=
          std::string::npos);

    const std::string marker = "foreach(qt";
    std::size_t begin = 0;
    bool in_cuda_loop = false;
    while ((begin = cmake.find(marker, begin)) != std::string::npos) {
        const std::size_t end = cmake.find("endforeach()", begin);
        REQUIRE(end != std::string::npos);
        const std::string body = cmake.substr(begin, end - begin);
        if (body.find("test_int8_quant") != std::string::npos)
            in_cuda_loop = true;
        begin = end + 1;
    }
    CHECK_FALSE(in_cuda_loop);
}
```

- [ ] **Step 2: Run it before touching CMake** (`cmake --build build/linux-debug --target test_infrastructure_guard -j 16 && ctest --test-dir build/linux-debug -R '^test_infrastructure_guard$' --output-on-failure -j 1`). Expected: FAIL on `.cpp`/`lsx_add_test` and on the CUDA-loop membership.
- [ ] **Step 3: Rename and rewire** with `mv tests/test_int8_quant.cu tests/test_int8_quant.cpp`; remove `test_int8_quant` from the `foreach(qt ...)` block and add, next to `test_int8_quant_blocked`:

```cmake
# Device-free converter/runtime test: host compiler by contract. The quantizer
# itself is still CUDA code inside lsxcommon, so the grouped inference label and
# GPU RESOURCE_LOCK below stay on this target.
lsx_add_test(NAME test_int8_quant LINK lsxcommon)
```

- [ ] **Step 4: Reconfigure and run the focused tests** (`cmake -S . -B build/linux-debug`, build `test_int8_quant` and `test_infrastructure_guard`, then `ctest --test-dir build/linux-debug -R '^(test_int8_quant|test_infrastructure_guard)$' --output-on-failure -j 1`). Expected: PASS.
- [ ] **Step 5: Verify the compiler split** with `ninja -C build/linux-debug -t commands test_int8_quant | grep 'test_int8_quant.cpp'`: the line must use the C++ compiler, not `nvcc`/`cudafe++`. Record it, then close A3.17.

### Task 3: I3 — verify artifact identity against the store

**Files:**
- Create: `tools/test_artifact_identity.py`
- Modify: `tools/gen_model_manifest.py`
- Modify: `tests/CMakeLists.txt` (register the Python test)
- Modify: `tools/store_drift.json` only for legacy drift measured on this host
- Modify: `docs/open-tasks/live/instruments-and-guards.md`

**Interfaces:**
- Consumes: `load_one`, `dataclasses.replace`, `check_store_rows`, `apply_waivers`, `DriftWaiver`.
- Produces: `StoreProblem(kind="artifact_identity", path="org/model/profile/<sha256>:<bytes>", detail="recorded sha256=… bytes=…")` and deterministic comparison of every present declared `artifact.fb`.

- [ ] **Step 1: Write the failing Python regression** in `tools/test_artifact_identity.py`:

```python
#!/usr/bin/env python3
"""The store check must bind a built profile to the artifact.fb bytes."""
import dataclasses
import hashlib
import tempfile
from pathlib import Path

import gen_model_manifest as g


def row_for(root: Path, payload: bytes, **artifact_overrides):
    row = g.load_one(root / "models" / "RecursiveSI" / "flint.json")
    art = {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }
    art.update(artifact_overrides)
    profiles = {"nvfp4": dict(row.profiles["nvfp4"], status="built",
                              artifact=art)}
    return dataclasses.replace(row, vault_org="IdentityOrg",
                               vault_dir="IdentityModel", profiles=profiles)


def put(store: Path, payload: bytes) -> Path:
    d = store / "IdentityOrg" / "IdentityModel" / "nvfp4"
    d.mkdir(parents=True, exist_ok=True)
    (d / "artifact.fb").write_bytes(payload)
    return d


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as td:
        store = Path(td)
        payload = b"artifact-v1\n"
        put(store, payload)
        row = row_for(root, payload)
        assert g.check_store_rows([row], store, None).fails == []

        put(store, b"artifact-v2-longer\n")
        report = g.check_store_rows([row], store, None)
        assert len(report.fails) == 1, report.fails
        problem = report.fails[0]
        assert problem.kind == "artifact_identity", problem
        assert "artifact.fb" in problem.render()

        waiver = g.DriftWaiver(problem.kind, problem.path, "legacy", "test")
        verdict = g.apply_waivers(report, [waiver],
                                  declared_artifacts={("IdentityOrg",
                                                       "IdentityModel",
                                                       "nvfp4")},
                                  declared_sources=set())
        assert verdict.ok, verdict
        assert len(verdict.waived) == 1

        put(store, b"artifact-v3-after-waiver\n")
        changed = g.check_store_rows([row], store, None)
        verdict = g.apply_waivers(changed, [waiver],
                                  declared_artifacts={("IdentityOrg",
                                                       "IdentityModel",
                                                       "nvfp4")},
                                  declared_sources=set())
        assert not verdict.ok
        assert len(verdict.unwaived) == 1, verdict

        fixed = g.check_store_rows([row_for(root, b"artifact-v3-after-waiver\n")],
                                   store, None)
        verdict = g.apply_waivers(fixed, [waiver],
                                  declared_artifacts={("IdentityOrg",
                                                       "IdentityModel",
                                                       "nvfp4")},
                                  declared_sources=set())
        assert not verdict.ok
        assert len(verdict.stale) == 1, verdict
    print("artifact identity checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Register it** in `tests/CMakeLists.txt` next to the other Python tests:

```cmake
add_test(NAME test_artifact_identity
    COMMAND "${LSX_PYTHON3}" "${PROJECT_SOURCE_DIR}/tools/test_artifact_identity.py")
set_tests_properties(test_artifact_identity PROPERTIES LABELS fast)
```

- [ ] **Step 3: Configure/build and run it red** (`cmake -S . -B build/linux-debug && ctest --test-dir build/linux-debug -R '^test_artifact_identity$' --output-on-failure -j 1`). Expected: FAIL with `assert report.fails` (the current checker ignores artifact bytes).
- [ ] **Step 4: Implement exact identity checking** in `tools/gen_model_manifest.py`:
  - add `import hashlib`;
  - extend `StoreProblem.render()` for kind `artifact_identity`;
  - in `check_store_rows`, for every declared built profile whose directory has `artifact.fb`, compare `artifact.sha256` and `artifact.bytes` to the actual file. On mismatch append `StoreProblem("artifact_identity", f"{org}/{model}/{prof}/{sha}:{bytes}", detail=f"recorded sha256={recorded_sha} bytes={recorded_bytes}")`;
  - allow `artifact_identity` in `load_drift_waivers`, with a four-segment path whose final segment is `<64 lowercase hex>:<positive integer>`;
  - extend `apply_waivers` stale/absent coverage so the first three segments are the declared artifact key. A changed actual digest therefore does not match the old waiver and fails;
  - do not make `built_with_nothing` waivable.

- [ ] **Step 5: Fix the existing synthetic self-test fixture** in `store_check_selftest`: write one shared `selftest artifact.fb` payload, set `m.profiles["nvfp4"]["artifact"]` to its real SHA/size, and have `mk(...)` write those bytes. Add an explicit `artifact_digest_mismatch_fails` case and a waiver/stale case.
- [ ] **Step 6: Run the Python tests green** (`ctest --test-dir build/linux-debug -R '^(test_artifact_identity|test_manifest_generator_selftest|test_manifest_store_guard)$' --output-on-failure -j 1` and `python3 tools/gen_model_manifest.py --store-self-test`). Expected: all pass.
- [ ] **Step 7: Audit this host's store** with `LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact python3 tools/gen_model_manifest.py --check-store --artifact-root /mnt/fast_storage/lsx_artifact --source-root /mnt/fast_storage/lsx_model`. For each pre-existing identity mismatch, add an `artifact_identity` waiver whose path contains the measured actual fingerprint and whose reason names the required re-verification; do not edit any manifest digest without re-running its gates.

### Task 4: G11/O2/O4/O5 — hybrid policy and placement gates

**Files:**
- Create: `libs/lsxcommon/include/lsxcommon/hybrid_policy.h`
- Create: `libs/lsxcommon/src/hybrid_policy.cpp`
- Modify: `libs/lsxcommon/CMakeLists.txt`
- Modify: `libs/lsxcommon/include/lsxcommon/cpu_thread_pool.h`
- Modify: `libs/lsxcommon/src/cpu_thread_pool.cpp`
- Modify: `libs/lsxcommon/src/exec_dispatch.cpp`
- Modify: `libs/lsxcommon/include/lsxcommon/gigachat_moe_inference_pipeline.h`
- Modify: `libs/lsxcommon/src/gigachat_moe_inference_pipeline.cu`
- Modify: `libs/lsxcommon/include/lsxcommon/gigachat_moe_expert_cache.h`
- Modify: `libs/lsxcommon/src/gigachat_moe_expert_cache.cpp`
- Modify: `libs/lsxcommon/src/gigachat_moe_model.cpp`
- Modify: `libs/lsxcommon/src/gigachat_moe_37b_model.cpp`
- Modify: `libs/lsxcommon/src/gigachat_moe_708b_model.cpp`
- Modify: `libs/lsxcommon/src/gigachat_moe_omni_model.cpp`
- Modify: `tests/test_cpu_moe_hybrid_threads.cpp`
- Modify: `tests/test_gigachat_moe_omni_model.cpp`
- Modify: `tests/test_perf_baseline.cpp`
- Modify: `models/ai-sage/GigaChat3.5-Omni-432B-A28B.json`
- Modify: `tests/perf/perf_baselines.json` only through the perf harness
- Modify: `docs/open-tasks/live/instruments-and-guards.md`
- Modify: `docs/open-tasks/live/models/gigachat3.5-omni-432b-a28b.md`

**Interfaces:**
- Produces:

```cpp
namespace lsxcommon::hybrid {
enum class Mode { kAuto, kOff, kAllGpu, kAllCpu };
Mode ParseMode(const char *value);
bool ShouldStartHybrid(Mode mode, bool auto_host_experts, bool host_avx512);
bool ShouldUseHostExpertPath(Mode mode, bool auto_host_experts,
                            bool host_avx512);
const char *ModeName(Mode mode);
}  // namespace lsxcommon::hybrid
```

- `GcPipelineDims` gains `bool auto_host_experts = true`.
- `InitGigaChatExpertCache(..., bool auto_host_experts, ...)` threads the model's auto policy to the store pinning decision.

- [ ] **Step 1: Write the failing policy tests** in `tests/test_cpu_moe_hybrid_threads.cpp`:

```cpp
#include "lsxcommon/hybrid_policy.h"

TEST_CASE("hybrid policy separates auto veto from explicit placements",
          "[cpu][moe][threads][policy]") {
    using lsxcommon::hybrid::Mode;
    using namespace lsxcommon::hybrid;
    CHECK(ParseMode(nullptr) == Mode::kAuto);
    CHECK(ParseMode("") == Mode::kAuto);
    CHECK(ParseMode("off") == Mode::kOff);
    CHECK(ParseMode("all-gpu") == Mode::kAllGpu);
    CHECK(ParseMode("all-cpu") == Mode::kAllCpu);

    CHECK(ShouldStartHybrid(Mode::kAuto, true, true));
    CHECK_FALSE(ShouldStartHybrid(Mode::kAuto, false, true));
    CHECK_FALSE(ShouldStartHybrid(Mode::kAuto, true, false));
    CHECK_FALSE(ShouldStartHybrid(Mode::kOff, true, true));
    CHECK(ShouldStartHybrid(Mode::kAllGpu, false, true));
    CHECK(ShouldStartHybrid(Mode::kAllCpu, false, true));

    CHECK(ShouldUseHostExpertPath(Mode::kAuto, true, true));
    CHECK_FALSE(ShouldUseHostExpertPath(Mode::kAuto, false, true));
    CHECK_FALSE(ShouldUseHostExpertPath(Mode::kAllGpu, true, true));
    CHECK(ShouldUseHostExpertPath(Mode::kAllCpu, false, true));
    CHECK_FALSE(ShouldUseHostExpertPath(Mode::kAllCpu, false, false));
}
```

- [ ] **Step 2: Change the thread-policy expectations** in the same file, keeping the two-argument call shape so the test compiles:

```cpp
TEST_CASE("hybrid pool uses every physical core unless a measurement says otherwise",
          "[cpu][moe][threads]") {
    CHECK(kHybridMaxThreads >= 80);
    CHECK(HybridThreadTarget(80, 210.0) == 80);
    CHECK(HybridThreadTarget(64, 210.0) == 64);
    CHECK(HybridThreadTarget(160, 210.0) == 160);
    CHECK(HybridThreadTarget(0, 210.0) == 1);
    CHECK(HybridThreadTarget(1, 210.0) == 1);
    CHECK(HybridThreadTarget(80, 0.0) == 80);
    CHECK(HybridThreadTarget(80, -1.0) == 80);
}
```

- [ ] **Step 3: Add the Omni dims assertion** to `tests/test_gigachat_moe_omni_model.cpp`:

```cpp
    CHECK(dims.auto_host_experts);
```

The assertion is updated from the original false after the same-binary
measurement below showed the automatic host split is the faster placement.

- [ ] **Step 4: Add the real-weight auto gate to the Omni manifest** before the policy fix. In `stages.selfcheck`, add `test_gigachat_moe_omni_selfcheck_auto`; in `target_overrides`, add:

```json
"test_gigachat_moe_omni_selfcheck_auto": {
  "form": "selfcheck",
  "command": "test_gigachat_moe_omni_selfcheck",
  "env": [
    "LSX_CPU_MOE=",
    "LSX_SELFCHECK_EXPECT_HASH=e8fa6d8fe13eab1e"
  ]
}
```

This target must run while automatic host placement is still enabled.

- [ ] **Step 5: Reconfigure the release tree and run the new auto gate red**:

```bash
cmake -S . -B build/linux-release-znver4-aocc
cmake --build build/linux-release-znver4-aocc --target test_gigachat_moe_omni_selfcheck -j 16
LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact ctest --test-dir build/linux-release-znver4-aocc \
  -R '^test_gigachat_moe_omni_selfcheck_auto$' --output-on-failure -j 1
```

Expected: FAIL because auto currently selects host and produces `e8fa6d8fe13eab1e`.

- [ ] **Step 6: Implement `hybrid_policy.{h,cpp}`** with the interface above and add the `.cpp` to `lsxcommon` in `libs/lsxcommon/CMakeLists.txt`. Explicit `all-cpu` and `all-gpu` must start the hybrid context; only `auto` consults `auto_host_experts`.
- [ ] **Step 7: Replace the 64-thread calibration**:
  - set `kHybridMaxThreads` to the pool's hard safety ceiling (256) and remove the `kHostStreamGbs`/`kPerThreadStreamGbs` policy input from `HybridThreadTarget`;
  - preserve the two-argument signature for ABI/source compatibility, document that an uncalibrated bandwidth argument cannot set a knee, and clamp `physical_cores` to `[1, kHybridMaxThreads]`;
  - update both `exec_dispatch.cpp` call sites to pass `0.0`.

- [ ] **Step 8: Wire the policy into GigaChat**:
  - add `GcPipelineDims::auto_host_experts = true`;
  - leave Omni at the default `true`: the same-binary canonical measurement is
    auto host split **11.6 t/s**, all-cpu **11.0 t/s**, device **9.6 t/s**, so
    the 64-thread cap was the defect and no auto veto is justified;
  - pass `dims.auto_host_experts` from the three model loaders into `InitGigaChatExpertCache`;
  - make `LoadGcExpertStore` use `ShouldUseHostExpertPath`, so an auto-vetoed model does not pin while explicit `all-cpu` still does not pin;
  - make `GcPipeline::Init` use `ShouldStartHybrid`, `ParseMode`, and `ModeName`.

- [ ] **Step 9: Add the explicit host selfcheck gate** to the Omni manifest: add `test_gigachat_moe_omni_selfcheck_hybrid` to `stages.selfcheck`, set `gates.selfcheck.logits_hash_hybrid` first to `0000000000000000`, and add the standard override:

```json
"test_gigachat_moe_omni_selfcheck_hybrid": {
  "form": "selfcheck",
  "command": "test_gigachat_moe_omni_selfcheck"
}
```

Reconfigure and run it once red; then replace the placeholder with the measured host hash and keep the gate only if the real run passes.

- [ ] **Step 10: Keep the host perf row's protocol**. In `tests/test_perf_baseline.cpp`, keep the Omni `cpu-moe` case's `LSX_CPU_MOE=""` (automatic host split), matching the manifest target env. The row is not an all-cpu row; the explicit all-cpu placement has its own SelfCheck gate. Re-running this row after the thread fix must be harness-written, never edited by hand.
- [ ] **Step 11: Run the host/synthetic tests green** (`cmake --build build/linux-debug -j 16`, then `ctest --test-dir build/linux-debug -R '^(test_cpu_moe_hybrid_threads|test_exec_dispatch|test_gigachat_moe_omni_model)$' --output-on-failure -j 1`). Expected: PASS.
- [ ] **Step 12: Verify the real-weight gates serial** on RTX 5090:
  - `test_gigachat_moe_omni_selfcheck_auto`;
  - `test_gigachat_moe_omni_selfcheck` (device hash);
  - `test_gigachat_moe_omni_selfcheck_hybrid` (host hash);
  - `test_gigachat_moe_708b_selfcheck_hybrid` (host path still works, 80 threads);
  - `test_perf_baseline_gigachat_omni_cpu_moe` twice at 2048 tokens; review and keep only harness-written baseline updates.

### Task 5: Final verification and record

**Files:**
- Modify: `docs/OPEN_TASKS.md`
- Modify: `docs/open-tasks/README.md`
- Create: `docs/open-tasks/2026-12-11-a37-a317-i3-hybrid-policy.md`

- [ ] **Step 1: Run the fast suite** with `ctest --preset linux-debug` (parallel, host-only) and fix any regression from the new guard/policy/test registration.
- [ ] **Step 2: Run the scoped model targets** with `ctest --test-dir build/linux-debug -R '^(test_gemma_moe_model|test_gemma_moe_med2_model|test_int8_quant|test_infrastructure_guard|test_artifact_identity|test_cpu_moe_hybrid_threads|test_exec_dispatch|test_gigachat_moe_omni_model)$' --output-on-failure -j 1` plus the release targets named in Task 4.
- [ ] **Step 3: Run `python3 tools/gen_model_manifest.py --check`** and `python3 tools/check_open_tasks.py`; regenerate `docs/MODELS.md` only if the manifest change requires it.
- [ ] **Step 4: Write the session archive** with the red→green evidence, measured hashes, perf numbers, any waivers, and the exact commands that passed. Add it to `docs/open-tasks/README.md`; update the live task rows to their true open/closed state.
- [ ] **Step 5: Final review** of the complete diff for the Review Focus list. No commit or push without an explicit request.
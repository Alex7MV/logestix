# int8-w8a16 Audit Follow-ups Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the three actionable findings of the independent audit of the Ampere `int8-w8a16` branch: refuse an unimplementable codec profile *before* a conversion starts (not after gigabytes are written), stop the CLI from hardcoding a dense pipeline kind, and make the quantizer's stated error bound honest in f32.

**Architecture:** The refusal decision becomes a pure, host-testable function in `apps/lsxforge/src/codec_profiles.cpp` (`ProfileRefusal(Pipeline, CodecProfile)`), keyed on whether the selected pipeline's converter actually consumes a codec profile. `main.cpp` calls it where it currently makes a dead `DeclaredPlanes(..., kDense, ...)` call. The quantizer keeps its exact-arithmetic half-step helper and gains an adversarial tie test plus a corrected header contract.

**Tech Stack:** C++20, Catch2 v3, CMake/Ninja presets (`linux-debug`, `linux-release`), abseil `StrFormat` (printf-style), spdlog via `lsxcommon::log`.

**Spec:** `docs/model-reports/2026-11-30-ampere-int8-w8a16.md` (the audit's findings A1–A4 are the *other* open items; this plan implements the audit findings numbered 1–3 in the review, recorded in the status section of the same report).

## Global Constraints

- **Logging:** spdlog / `lsxcommon::log` only — no `std::cout`, no `printf` in `libs/` or `apps/` (`test_logging_guard`).
- **`absl::StrFormat` is printf-style:** `%s`/`%d`, never `{}` (`test_absl_format_guard`).
- **Host-only C++ prefers `absl::`**; headers reachable from `.cu`/`.cuh` must not include `<absl/container/*>` (NVCC C2794/C2938). `codec_profiles.h` is app-only, but the rule is stated once here.
- **Every test target carries one label** and `SKIP_RETURN_CODE 4` when it can skip (`test_ctest_labels_guard`). Host-only `fast` tests take no `RESOURCE_LOCK`.
- **No new CLI flags, no new speed knobs.** This plan changes refusal order and documentation only.
- **Commit messages:** English, prefix `fix:`/`test:`/`docs:`. Commit only on explicit request at the end (the operator asked for the branch; commits are part of executing it).
- **Verification scope:** host-only `fast` targets plus the two apps' host tests; no GPU-labelled sweep is required by this diff (nothing under `libs/*.cu` changes except one header comment).

## Review Focus

- **A profile flag on a pipeline that cannot honour it** must exit non-zero *before* reading the source — the operator's expectation is "nothing was converted", and a half-written tree is worse than an error.
- **`--codec-profile nvfp4` on an MoE pipeline** must keep working: every converter already writes the NVFP4 layout, so this is the historical default, not an unimplemented request.
- **The four profile-aware pipelines** (`--phi`, `--dory`, `--cosmos`, `--qwen` dense) must not regress: `int8-w8a16` and `bf16` stay accepted for them.
- **The quantizer bound** must describe what the f32 kernel actually does on a tie, not what exact arithmetic would do.
- **The refusal message** must name the profile and the pipeline, because the operator's next action depends on which of the two is wrong.

---

### Task 1: `ProfileRefusal` — the pure early-refusal decision

**Files:**
- Modify: `apps/lsxforge/src/codec_profiles.h:40-61` (declare; include `cli.h` for `Pipeline`)
- Modify: `apps/lsxforge/src/codec_profiles.cpp:63-77` (implement)
- Test: `apps/lsxforge/tests/test_forge_codec_profile.cpp` (append cases)

**Interfaces:**
- Consumes: `lsxforge::Pipeline` and `PipelineKind` (`cli.h`, `codec_profiles.h`), `DeclaredPlanes`, `ResolveCodecProfile` (already in `codec_profiles.h`).
- Produces:
  - `bool lsxforge::PipelineConsumesProfile(Pipeline p)` — true only for `kPhi`, `kDory`, `kCosmos`, `kQwenDense` (the four converters whose signature takes a `lsxcommon::CodecProfile`).
  - `std::string lsxforge::ProfileRefusal(Pipeline pipeline, CodecProfile profile)` — empty string when the profile may be produced, otherwise an operator-facing reason. `kDefault` is resolved first, so a flagless run (`kDefault` → `kNvFp4`) always returns empty.

- [ ] **Step 1: Write the failing test**

Append to `apps/lsxforge/tests/test_forge_codec_profile.cpp`:

```cpp
TEST_CASE("an unimplementable profile is refused for the pipeline that cannot write it",
          "[forge_profile]") {
    // The audit finding: the CLI asked DeclaredPlanes(..., kDense, ...) for every
    // pipeline, so a MoE model + int8-w8a16 passed the early guard and only failed
    // at the emitter — after the whole NVFP4 tree had been written.
    CHECK_FALSE(ProfileRefusal(Pipeline::kQwen35Moe,
                               CodecProfile::kInt8W8A16).empty());
    // Same class of hole for bf16: the MoE converters do not take a profile at
    // all, so they would silently write NVFP4 under a bf16 label.
    CHECK_FALSE(ProfileRefusal(Pipeline::kQwen35Moe, CodecProfile::kBf16).empty());
    // The historical layout every converter writes is always acceptable.
    CHECK(ProfileRefusal(Pipeline::kQwen35Moe, CodecProfile::kNvFp4).empty());
    CHECK(ProfileRefusal(Pipeline::kQwen35Moe, CodecProfile::kDefault).empty());
    CHECK(ProfileRefusal(Pipeline::kGeneric, CodecProfile::kDefault).empty());

    // The four profile-aware pipelines still accept every implemented profile.
    for (auto p : {Pipeline::kPhi, Pipeline::kDory, Pipeline::kCosmos,
                   Pipeline::kQwenDense}) {
        for (auto c : {CodecProfile::kDefault, CodecProfile::kNvFp4,
                       CodecProfile::kBf16, CodecProfile::kInt8W8A16}) {
            INFO("pipeline " << static_cast<int>(p) << " profile "
                             << CodecProfileName(c));
            CHECK(ProfileRefusal(p, c).empty());
        }
    }
}

TEST_CASE("the refusal names the profile and the pipeline", "[forge_profile]") {
    const std::string why =
        ProfileRefusal(Pipeline::kQwen35Moe, CodecProfile::kInt8W8A16);
    CHECK(why.find("int8-w8a16") != std::string::npos);
    CHECK(why.find("qwen35moe") != std::string::npos);
}

TEST_CASE("only the four converters that take a profile consume one",
          "[forge_profile]") {
    for (auto p : {Pipeline::kPhi, Pipeline::kDory, Pipeline::kCosmos,
                   Pipeline::kQwenDense})
        CHECK(PipelineConsumesProfile(p));
    for (auto p : {Pipeline::kQwen35Moe, Pipeline::kQwen36Moe, Pipeline::kGlm,
                   Pipeline::kKimi, Pipeline::kNemotron, Pipeline::kGeneric,
                   Pipeline::kGranite, Pipeline::kMuse})
        CHECK_FALSE(PipelineConsumesProfile(p));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build/linux-debug --target test_forge_codec_profile -j 48 && ./build/linux-debug/apps/lsxforge/tests/test_forge_codec_profile`
Expected: FAIL to compile — `ProfileRefusal` / `PipelineConsumesProfile` not declared.

- [ ] **Step 3: Implement in `codec_profiles.h` / `codec_profiles.cpp`**

Header (`codec_profiles.h`), after `DeclaredPlanes`, and add `#include "cli.h"` next to the existing includes:

```cpp
// True when the selected pipeline's converter takes a codec profile at all.
// Exactly four families do (`ConvertPhiModel`, `ConvertDoryModel`,
// `ConvertCosmosModel`, `ConvertQwenModel`); every other pipeline writes its
// historical NVFP4 layout and IGNORES the flag. That asymmetry is why a profile
// has to be refused for those pipelines before the conversion runs: the
// converter would not fail, it would write a tree that disagrees with its label.
bool PipelineConsumesProfile(Pipeline p);

// Empty when `profile` may be produced by `pipeline`; otherwise the reason to
// print before any work starts. `kDefault` resolves to nvfp4 first, so a
// flagless run is never refused.
std::string ProfileRefusal(Pipeline pipeline, CodecProfile profile);

// `Pipeline` -> the kind its declared-plane table is keyed by.
PipelineKind PipelineKindOf(Pipeline p);
```

Implementation (`codec_profiles.cpp`), before `DeclaredPlanes`:

```cpp
PipelineKind PipelineKindOf(Pipeline p)
{
    switch (p) {
    case Pipeline::kDeepseekNvfp4:
    case Pipeline::kDeepseekV41:
    case Pipeline::kDeepseekPro:
    case Pipeline::kGlm:
    case Pipeline::kGlmFlash:
    case Pipeline::kKimi:
    case Pipeline::kKimiK3:
    case Pipeline::kKimiK31Pro:
    case Pipeline::kQwen35Moe:
    case Pipeline::kQwen36Moe:
    case Pipeline::kOrnith:
    case Pipeline::kQwen38FlashNext:
    case Pipeline::kGemma4:
    case Pipeline::kNemotron:
    case Pipeline::kNemotronNvfp4:
    case Pipeline::kNemotronUltra:
    case Pipeline::kGigachat:
    case Pipeline::kGigachat4:
    case Pipeline::kGigachat4_708B:
    case Pipeline::kMimo:
    case Pipeline::kAlice:
    case Pipeline::kXing:
    case Pipeline::kMistral:
    case Pipeline::kMistralLarge4:
    case Pipeline::kMinimax:
    case Pipeline::kMinimaxFlash:
    case Pipeline::kHy:
    case Pipeline::kHySimulMT:
    case Pipeline::kHy4Flash:
    case Pipeline::kFlint:
    case Pipeline::kMellum:
    case Pipeline::kLing:
    case Pipeline::kBeam:
    case Pipeline::kStep:
    case Pipeline::kInkling:
    case Pipeline::kInklingBase:
    case Pipeline::kInklingLoop:
    case Pipeline::kInklingVarloop:
        return PipelineKind::kMoe;
    default:
        return PipelineKind::kDense;
    }
}

bool PipelineConsumesProfile(Pipeline p)
{
    switch (p) {
    case Pipeline::kPhi:
    case Pipeline::kDory:
    case Pipeline::kCosmos:
    case Pipeline::kQwenDense:
        return true;
    default:
        return false;
    }
}

std::string ProfileRefusal(Pipeline pipeline, CodecProfile profile)
{
    const CodecProfile resolved = ResolveCodecProfile(profile);
    // Every converter in this tree writes the NVFP4 layout unless it was taught
    // otherwise, so asking for it is never a lie about what will land on disk —
    // including a flagless run (kDefault resolves here).
    if (resolved == CodecProfile::kNvFp4) return std::string();
    if (!PipelineConsumesProfile(pipeline)) {
        return absl::StrFormat(
            "--codec-profile %s is not implemented for the %s pipeline: its "
            "converter writes the historical nvfp4 layout and does not read a "
            "codec profile; nothing was converted",
            CodecProfileName(resolved), PipelineLabel(pipeline));
    }
    if (DeclaredPlanes(resolved, PipelineKindOf(pipeline), 1).empty()) {
        return absl::StrFormat(
            "--codec-profile %s is not implemented for the %s pipeline; nothing "
            "was converted",
            CodecProfileName(resolved), PipelineLabel(pipeline));
    }
    return std::string();
}
```

Add `#include <absl/strings/str_format.h>` to `codec_profiles.cpp`. Add a small `PipelineLabel(Pipeline)` helper in the anonymous namespace of `codec_profiles.cpp` returning the CLI spelling for the pipelines a refusal can name (`"qwen35moe"`, `"qwen36moe"`, `"glm"`, `"phi"`, `"dory"`, `"cosmos"`, `"qwen"`, …) and `"this pipeline"` as the default — the test above only pins `qwen35moe`, so the default is free.

- [ ] **Step 4: Run test to verify it passes**

Run: `cmake --build build/linux-debug --target test_forge_codec_profile -j 48 && ./build/linux-debug/apps/lsxforge/tests/test_forge_codec_profile`
Expected: PASS (all cases green).

- [ ] **Step 5: Commit**

```bash
git add apps/lsxforge/src/codec_profiles.h apps/lsxforge/src/codec_profiles.cpp apps/lsxforge/tests/test_forge_codec_profile.cpp
git commit -m "feat: decide codec-profile refusal from the pipeline that will run

ProfileRefusal(pipeline, profile) is empty when the selected pipeline can
produce the profile and otherwise names both. It keys on whether the
converter takes a profile at all — exactly four do — so a pipeline that
ignores the flag is refused instead of writing a tree that disagrees with
its label. PipelineKindOf maps the pipeline to its declared-plane kind."
```

---

### Task 2: Wire the refusal into the CLI, before any conversion work

**Files:**
- Modify: `apps/lsxforge/src/main.cpp:445-479` (replace the dead `DeclaredPlanes(..., kDense, 1)` guard)
- Modify: `apps/lsxforge/src/main.cpp:601-605` (finish cross-check uses the real kind)
- Modify: `apps/lsxforge/src/codec_profiles.h:17-19` (stale "does not exist yet" comment)

**Interfaces:**
- Consumes: `ProfileRefusal`, `PipelineKindOf` (Task 1), `resolution.pipeline` (`cli.h:138`), `codec_profile` (already parsed in the block).
- Produces: no new symbols; `main` returns 2 with the refusal message when the profile cannot be produced.

Note on ordering: the guard must sit **inside the existing `{ … }` block at `main.cpp:457`**, i.e. before identity resolution and `PreflightDisk`, so a bogus `--input` is refused for the *profile* reason rather than the manifest reason. That is what makes the integration check below fast and input-independent.

- [ ] **Step 1: Write the failing integration check (a shell assertion, run by hand)**

This has no unit-test seam — `main()` is the binary. The check is:

```bash
cd /mnt/fast_storage/projects/cuda/logestix
# MoE pipeline + int8: must be refused for the PROFILE reason, before the
# manifest/identity check, because nothing was converted.
./build/linux-debug/apps/lsxforge/lsxforge --qwen35moe --input /nonexistent_dir \
    --output /tmp/lsx_audit_unused --codec-profile int8-w8a16 2>&1 | grep -c "not implemented for the"
```

- [ ] **Step 2: Run it to verify it fails**

Run the command above.
Expected: prints `0` and the log ends with `cannot place artifact: '/nonexistent_dir' is not a model in the manifest` — the identity check ran first, which means the profile guard did not fire.

- [ ] **Step 3: Replace the guard in `main.cpp`**

Replace lines 468–478 (the `DeclaredPlanes(ResolveCodecProfile(codec_profile), PipelineKind::kDense, 1).empty()` block) with:

```cpp
            // The refusal is keyed on the SELECTED pipeline, not on a hardcoded
            // dense one: only four converters read the profile, so asking any
            // other pipeline for bf16 or int8-w8a16 has to fail here, before
            // identity resolution and before a byte is read. (The audit found
            // this guard passing for a MoE model because it always asked about
            // kDense, and the mismatch was only caught at the emitter — after
            // the whole NVFP4 tree had been written.)
            const std::string refusal =
                lsxforge::ProfileRefusal(resolution.pipeline, codec_profile);
            if (!refusal.empty()) {
                lsxcommon::log::error(refusal);
                lsxcommon::Core::Shutdown();
                return 2;
            }
```

And in `finish()` (line 603), change `lsxforge::PipelineKind::kDense` to `lsxforge::PipelineKindOf(resolution.pipeline)` so the promised mask is the kind that actually ran. (`resolution` is in scope.) For today's declarations this is a no-op — expert planes reuse the same codec bits — but it stops the same hardcoding from becoming a second bug once a MoE pipeline learns a profile.

Fix the stale header comment at `codec_profiles.h:17-19`:

```cpp
// `int8-w8a16` is produced by the phi, dory, cosmos and qwen-dense converters
// (int8 codes + one f32 scale per output row, `int8_quant.h`). A pipeline whose
// converter does not read a profile is refused by `ProfileRefusal` before any
// conversion work starts.
```

- [ ] **Step 4: Run it to verify it passes**

```bash
cmake --build build/linux-debug --target lsxforge -j 48
./build/linux-debug/apps/lsxforge/lsxforge --qwen35moe --input /nonexistent_dir \
    --output /tmp/lsx_audit_unused --codec-profile int8-w8a16 2>&1 | tail -2
```
Expected: `[error] --codec-profile int8-w8a16 is not implemented for the qwen35moe pipeline: ...` and `rc=2`.

Then the three regressions that must NOT refuse:

```bash
# nvfp4 on a MoE pipeline reaches the identity check (allowed profile): the log
# still says "cannot place artifact", i.e. the guard let it through.
./build/linux-debug/apps/lsxforge/lsxforge --qwen35moe --input /nonexistent_dir \
    --output /tmp/lsx_audit_unused --codec-profile nvfp4 2>&1 | grep -c "not implemented for the"
# expect 0
# int8 on a profile-aware pipeline likewise reaches the identity check.
./build/linux-debug/apps/lsxforge/lsxforge --phi --input /nonexistent_dir \
    --output /tmp/lsx_audit_unused --codec-profile int8-w8a16 2>&1 | grep -c "not implemented for the"
# expect 0
```

- [ ] **Step 5: Commit**

```bash
git add apps/lsxforge/src/main.cpp apps/lsxforge/src/codec_profiles.h
git commit -m "fix: refuse an unimplementable codec profile before the conversion runs

The early guard asked DeclaredPlanes(..., kDense, ...) for every pipeline, so a
MoE model with --codec-profile int8-w8a16 passed it: the MoE converters take no
profile, wrote the whole NVFP4 tree, and the mismatch surfaced only at the
emitter. The guard now asks ProfileRefusal(resolution.pipeline, ...), which is
empty only when the selected converter can produce the profile, and the finish
cross-check uses the pipeline's own declared-plane kind instead of kDense."
```

---

### Task 3: Make the quantizer's error bound honest in f32

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/int8_quant.h:20-23,66-68` (contract wording)
- Test: `tests/test_int8_quant.cu` (append an adversarial-tie case)

**Interfaces:**
- Consumes: `RunInt8QuantizePerChannel`, `Int8Plane`, `Int8MaxAbsErrorBound` (already declared).
- Produces: no signature change. `Int8MaxAbsErrorBound` keeps returning the exact-arithmetic half-step `max_abs/254`; the header states that the f32 dequant multiply adds at most one ulp, so the realised bound is `max_abs*(1/254 + 2^-23)`.

Verified adversarial case (reproduced independently before writing this plan): `max_abs = 0.2640061676502228f`, the tie element `w = 0.25257283449172974f` (`k = 121`) dequantizes to `0.2536122500896454f`, i.e. `err = 1.0394156e-3` against the exact bound `1.03939436e-3` — **1.00002× over**, which the current header calls impossible.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_int8_quant.cu` (uses the existing `Quantize`/`DeviceBuf` helpers; `kRows` is 4 and `kCols` 64, so build the row explicitly):

```cpp
TEST_CASE("the realised f32 bound holds on an adversarial tie", "[int8][quant]") {
    // The exact-arithmetic contract is half a step; the dequant multiply is f32,
    // so the realised error can exceed max_abs/254 by up to one ulp of the
    // product. This row is a tie found by search: the naive bound is violated by
    // 2e-5 relative, and the corrected bound below must contain it.
    const float mx = 0.2640061676502228f;
    const float tie = 0.25257283449172974f;   // ~ (121.5) * s in f32
    auto w = MakeRows({mx, mx, mx, mx}, kCols);
    w[(size_t)0 * kCols + 5] = mx;            // the row max
    w[(size_t)0 * kCols + 9] = tie;           // the adversarial element
    for (int k = 0; k < kCols; ++k)           // keep every other element small
        if (k != 5 && k != 9) w[(size_t)0 * kCols + k] = 0.0f;

    const Run r = Quantize(w, kRows, kCols, lsxcommon::gemv::LxDtype::kF32);
    REQUIRE(r.scale[0] > 0.0f);
    const float deq = (float)r.q[(size_t)0 * kCols + 9] * r.scale[0];
    const float err = std::fabs(deq - tie);
    const float exact = lsxcommon::int8q::Int8MaxAbsErrorBound(mx);
    const float realised = mx * (1.0f / 254.0f + 0x1p-23f);
    INFO("err=" << err << " exact bound=" << exact << " realised bound=" << realised);
    // The exact half-step alone does NOT cover the f32 dequant rounding ...
    CHECK(err > exact);
    // ... and the corrected bound does.
    CHECK(err <= realised);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build/linux-debug --target test_int8_quant -j 48 && ./build/linux-debug/tests/test_int8_quant`
Expected: FAIL on `CHECK(err <= realised)` — the first `CHECK(err > exact)` passes, which is the point: the exact bound is genuinely exceeded.

If the first check fails instead, the `MakeRows` filler moved the row max; the row must contain exactly one element equal to `mx` at index 5 and the tie at index 9, with every other element `0.0f`, so the reduced max is exactly `mx`.

- [ ] **Step 3: Correct the contract in `int8_quant.h`**

Replace lines 20–23 with:

```cpp
// Symmetric: -128 is never produced, so a row's codes are symmetric around zero
// and dequantising cannot drift. In EXACT arithmetic the per-element error is at
// most half a step — `Int8MaxAbsErrorBound(max_abs)`. The runtime dequantises
// with an f32 multiply (`code * scale`), whose own rounding adds at most one ulp
// of the product, so the REALISED bound is
//
//     |dequant(q) - w| <= max_abs * (1/254 + 2^-23)
//
// i.e. half a step plus ~1.2e-7 relative. `tests/test_int8_quant.cu` pins an
// adversarial tie where the exact bound alone is exceeded by 2e-5 relative.
```

and the function's comment at line 66–68:

```cpp
// Half a quantisation step in EXACT arithmetic: max_abs / 254. Add one ulp of
// relative rounding (`max_abs * 2^-23`) for the f32 dequant multiply to get the
// bound the running kernel actually satisfies — see the header note above.
float Int8MaxAbsErrorBound(float max_abs_per_channel);
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cmake --build build/linux-debug --target test_int8_quant -j 48 && ./build/linux-debug/tests/test_int8_quant`
Expected: PASS (all cases, including the existing bound-equality case at `Int8MaxAbsErrorBound(1.0f) == 1.0f/254.0f`).

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/int8_quant.h tests/test_int8_quant.cu
git commit -m "docs: state the quantizer bound the f32 kernel actually meets

The header promised 'at most half a step', which is the exact-arithmetic
bound; the dequant multiply is f32 and adds one ulp of the product. An
adversarial tie (max 0.2640, k=121) exceeds max_abs/254 by 2e-5 relative
and is now a test: the exact helper keeps its value, and the contract states
the realised bound max_abs*(1/254 + 2^-23)."
```

---

### Task 4: Record the follow-up in the report and the plan

**Files:**
- Modify: `docs/model-reports/2026-11-30-ampere-int8-w8a16.md:183-191` (open-items table)
- Modify: `docs/superpowers/plans/2026-11-24-ampere-hardware-native-codec-plan.md` (revision note, one line)

**Interfaces:** none (documentation).

- [ ] **Step 1: Add the resolved rows**

In the report's §7 table, mark the audit findings resolved and keep A1–A4 untouched:

```markdown
| — | **audit Finding 1** (Important): int8/bf16 on a pipeline whose converter takes no profile was refused only at the emitter, after the full NVFP4 tree was written — fixed by `ProfileRefusal` (`codec_profiles.cpp`) + the guard in `main.cpp` | resolved in `fix/int8-audit-followups` |
| — | **audit Finding 2** (Minor): the early guard hardcoded `kDense`, so it could never refuse a parsed profile; stale "no quantizer" comment | resolved by the same commit |
| — | **audit Finding 3** (Minor): `Int8MaxAbsErrorBound` states the exact half-step, which f32 dequant can exceed by ~2e-5 relative on a tie — 0.5000102 steps measured | resolved: contract corrected, adversarial tie pinned in `test_int8_quant` |
| — | **audit Finding 4** (latent, documented): bf16→f16 staging overflows above 65504 | unchanged — no shipped path produces such a value |
```

- [ ] **Step 2: Verify the docs render and the suite is green**

```bash
grep -n "audit Finding" docs/model-reports/2026-11-30-ampere-int8-w8a16.md
cd /mnt/fast_storage/projects/cuda/logestix
env -u LSX_TEST_PHI_4_ROOT -u LSX_TEST_QWEN3_5_9B_ROOT -u LSX_TEST_COSMOS_EDGE_ROOT \
  bash -c 'export LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact; \
  ctest --preset linux-debug 2>&1 | tail -3'
```
Expected: four rows printed; `100% tests passed` (202/202).

- [ ] **Step 3: Commit**

```bash
git add docs/model-reports/2026-11-30-ampere-int8-w8a16.md docs/superpowers/plans/2026-11-24-ampere-hardware-native-codec-plan.md
git commit -m "docs: record the int8 audit follow-ups and their resolution"
```

---

## Self-Review

**Spec coverage.** Finding 1 (Important) → Tasks 1–2. Finding 2 (stale guard/comment) → Task 2 Step 3. Finding 3 (f32 bound) → Task 3. Finding 4 (bf16 range) → documented only, as the ruling already says. The audit's other open items (A1–A4: goldens, sm_86 perf rows, registry) are out of scope and unchanged.

**Step scan.** Each step names one action with a checkable result. Task 2's seam is an integration check because `main()` has none — stated explicitly rather than pretended. No step says "handle edge cases".

**Type consistency.** `ProfileRefusal(Pipeline, CodecProfile) -> std::string`, `PipelineConsumesProfile(Pipeline) -> bool`, `PipelineKindOf(Pipeline) -> PipelineKind` are used with the same names and types in Task 2. `Pipeline`/`Resolution` come from `cli.h` (already included by `main.cpp`), and `codec_profiles.h` gains `#include "cli.h"` — no cycle: `cli.h` includes only `<string>`.

**Review Focus.** Five lines, each with its test: refusal-before-work (Task 2 Step 1–4), nvfp4-on-MoE still allowed (Task 2 Step 4 second command + Task 1 test), the four profile-aware pipelines (Task 1 loop), the tie bound (Task 3), the message naming both (Task 1 second case).

**Proportion.** Four tasks, ~40 lines of product code, three test cases and one documented contract. No file is transcribed.

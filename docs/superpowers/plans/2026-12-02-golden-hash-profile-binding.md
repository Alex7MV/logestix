# Golden / hash binding to codec profile and placement — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `logits_hash` a gate instead of a document — bound to `(codec profile, placement)` and enforced by a ctest target — and close the three evidence gaps the driver-13.5 verification exposed.

**Architecture:** The manifest becomes the single source of the evidence: a built profile must carry a reference `logits_hash` (device-only placement) or declare debt; the generator emits `LSX_CPU_MOE=off;LSX_SELFCHECK_EXPECT_HASH=<hash>` on the selfcheck target; a second target on the same binary checks the hybrid hash when one is recorded; a guard fails an artifact directory no manifest row describes; and one hand-run tool reports the matrix's hand-written `framed` annotation against the manifest.

**Tech Stack:** C++20 (Catch2 v3.16.1), Python 3 (the manifest generator), CMake 3.25+/CTest, abseil for host strings. No CUDA code changes.

**Spec:** `docs/superpowers/specs/2026-12-02-golden-hash-profile-binding-design.md`

## Global Constraints

- Logging goes through spdlog / `lsxcommon::log` only. No `std::cout`, no `printf` in `libs/` or `apps/` (`test_logging_guard`).
- `absl::StrFormat` is printf-style — `%s`/`%d`, never `{}` (`test_absl_format_guard`).
- Host-only C++ prefers `absl::` (flat/btree containers, `StrCat`). Headers reachable from `.cu`/`.cuh` must NOT include `<absl/container/*>`.
- Every test target carries one label (`fast|convert|inference|perf`); every skip-capable target sets `SKIP_RETURN_CODE 4`; every target whose label implies device work declares `RESOURCE_LOCK "gpu"` (`test_ctest_labels_guard`).
- Dependency include paths live only in `lsx_dep_includes`. Never spell `${CMAKE_BINARY_DIR}/_deps/...`.
- One GPU workload at a time. Check `nvidia-smi --query-compute-apps` before any real-weight run.
- `LSX_CPU_MOE=off` is a **placement** selector, not a speed flag. The CLI speed-flag ban is untouched.
- The parity-golden rule is one function (`lsxcommon::ResolveGoldenPath`). Do not add a second resolver.
- `tests/fixtures/ctest/2026-11-06-baseline.json` is a dated snapshot and must **not** be re-captured.

## Review Focus

Each line names an input or condition the spec implies but no task's tests would otherwise exercise, and the task that pins it.

1. **A model with no hybrid path, run with `LSX_SELFCHECK_EXPECT_HASH` set** — must reproduce its hash, not fail because `LSX_CPU_MOE=off` named a mode the model lacks. Pinned in Task 4 (the 48 no-hybrid rows all get the env).
2. **`LSX_SELFCHECK_EXPECT_HASH` set to a non-hex string** — `std::strtoull` returns 0 and the run fails with a hash mismatch nobody can read. Expect a clear rejection instead. Pinned in Task 4.
3. **An artifact directory without `artifact.fb`** (an aborted write) — the store guard must ignore it, not report it as unregistered. Pinned in Task 2.
4. **A hybrid hash recorded on a host with no AVX-512** — the hybrid target cannot compute the hybrid answer, so it must SKIP (exit 4), never fail, and never pass by measuring all-GPU. Pinned in Task 6 Step 4 (a new `IModel::HybridPlacementActive()` plus the expected hash itself as the discriminator).
5. **A profile whose gate row has `result: pass` but no `date`** — the schema already requires a date; the new hash rule must not become the first rule that lets a dateless measurement through. Pinned in Task 5.

---

### Task 1: One spelling for the golden-fallback note

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/golden_profile.h`
- Modify: `libs/lsxcommon/src/golden_profile.cpp`
- Modify: `libs/lsxcommon/src/model_runtime.cpp:30-45`
- Modify: `tests/test_parity_gate.cpp:76-95`
- Test: `tests/test_golden_profile_resolution.cpp`

**Interfaces:**
- Consumes: `lsxcommon::GoldenChoice{std::string path; bool profile_specific; std::string profile;}` and `lsxcommon::ResolveGoldenPath(const std::string&, const std::string&, const std::string&)`.
- Produces: `std::string lsxcommon::GoldenFallbackNote(const GoldenChoice &choice)` — returns `""` when `choice.profile_specific`, otherwise the sentence `", no profile-specific file: using the historical golden"` (leading comma, no newline).

- [ ] **Step 1: Write the failing test**

In `tests/test_golden_profile_resolution.cpp`, add:

```cpp
TEST_CASE("golden_profile: the fallback note names the file and the profile") {
    const lsxcommon::GoldenChoice specific{
        "/g/qwen3.5-9b@bf16.json", true, "bf16"};
    CHECK(lsxcommon::GoldenFallbackNote(specific).empty());

    const lsxcommon::GoldenChoice shared{"/g/qwen3.5-9b.json", false, "nvfp4"};
    const std::string note = lsxcommon::GoldenFallbackNote(shared);
    CHECK(note.find("historical golden") != std::string::npos);
    CHECK(note.find("no profile-specific file") != std::string::npos);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build/linux-debug --target test_golden_profile_resolution && ./build/linux-debug/tests/test_golden_profile_resolution`
Expected: compile error — `GoldenFallbackNote` is not a member of `lsxcommon`.

- [ ] **Step 3: Implement `GoldenFallbackNote`**

Declare it in `golden_profile.h` directly under `ResolveGoldenPath`, with a comment saying the CLI and the ctest gate must produce the same sentence or a reader cannot compare two logs. Define it in `golden_profile.cpp`:

```cpp
std::string GoldenFallbackNote(const GoldenChoice &choice)
{
    if (choice.profile_specific) return {};
    return ", no profile-specific file: using the historical golden";
}
```

Then in `model_runtime.cpp`, replace the inline ternary in `GoldenPathOrLog` with a call to it (keeping the log line byte-identical), and in `tests/test_parity_gate.cpp` `GoldenPath()` log the resolved path and the note at `lsxcommon::log::info` before returning — the gate is not passed or failed by it.

- [ ] **Step 4: Rebuild and run both readers' tests**

`test_parity_gate.cpp` is compiled once per (model, kind) — there is no target called `test_parity_gate`. Build one such binary plus the host test:

Run: `cmake --build build/linux-debug --target test_golden_profile_resolution test_qwen_moe_fsi_selfcheck`
Then: `./build/linux-debug/tests/test_golden_profile_resolution`
Expected: PASS, including the new `golden_profile: the fallback note names the file and the profile` case.

Then confirm the gate binary still passes with the added log line (it needs the vault; this is a smoke run, not a re-baseline):
`LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact ctest --test-dir build/linux-debug -R "^test_qwen_moe_fsi_selfcheck$" -V`
Expected: PASS, and the log contains `golden: … (profile 'nvfp4', no profile-specific file: using the historical golden)`.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/golden_profile.h libs/lsxcommon/src/golden_profile.cpp libs/lsxcommon/src/model_runtime.cpp tests/test_parity_gate.cpp tests/test_golden_profile_resolution.cpp
git commit -m "refactor: one spelling for the golden-fallback note, so the ctest gate says it too"
```

---

### Task 2: The artifact store gets the reverse check, and the three unregistered trees get rows

**Files:**
- Modify: `tests/test_model_suite_guard.cpp` (append a `TEST_CASE`)
- Modify: `models/Qwen/Qwen3.5-9B.json`, `models/microsoft/phi-4.json`, `models/nvidia/Cosmos3-Edge.json`
- Test: `tests/test_model_suite_guard.cpp`

**Interfaces:**
- Consumes: `lsx::storage::ArtifactRoot()` → `std::optional<std::filesystem::path>`; `lsx::storage::ReadArtifact(const std::filesystem::path&)` → `ReadResult` with `.status == ReadStatus::kOk` and `.info.{profile, org, model_dir, model_type}`; `lsxmanifest::kModels` / `kModelCount` with `vault_org`, `vault_dir`, `vault_profile`.
- Produces: nothing other tasks import. The manifest rows add a `int8-w8a16` profile entry to three files.

- [ ] **Step 1: Write the failing test**

Two cases, so the guard's two rules are both pinned — a real unregistered profile is reported, and an aborted conversion is not:

```cpp
TEST_CASE("suite guard: every artifact directory is described by a manifest row",
          "[suite][guard]") {
    const std::optional<std::filesystem::path> root = lsx::storage::ArtifactRoot();
    if (!root) SKIP("LSX_ARTIFACT_ROOT is unset — there is no artifact store to "
                    "check, and inventing a default is the bug");
    // (org / model_dir / profile) tuples the registry describes.
    std::set<std::string> declared;
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i) {
        const auto &r = lsxmanifest::kModels[i];
        declared.insert(std::string(r.vault_org) + "/" + r.vault_dir + "/" +
                        r.vault_profile);
    }
    std::vector<std::string> undeclared;
    int seen = 0;
    std::error_code ec;
    for (const auto &org : std::filesystem::directory_iterator(*root, ec)) {
        if (!org.is_directory()) continue;
        for (const auto &model : std::filesystem::directory_iterator(org, ec)) {
            if (!model.is_directory()) continue;
            for (const auto &prof : std::filesystem::directory_iterator(model, ec)) {
                if (!prof.is_directory()) continue;
                // An aborted conversion leaves a directory without a readable
                // artifact. That is not an unregistered profile, it is not a
                // profile at all, and the store guard must not report it.
                const auto art = lsx::storage::ReadArtifact(prof.path());
                if (art.status != lsx::storage::ReadStatus::kOk) continue;
                ++seen;
                const std::string key = org.path().filename().string() + "/" +
                                        model.path().filename().string() + "/" +
                                        prof.path().filename().string();
                if (!declared.count(key)) undeclared.push_back(key);
            }
        }
    }
    INFO("artifact directories read: " << seen);
    REQUIRE(seen > 0);
    INFO("not described by any manifest row:\n  "
         << absl::StrJoin(undeclared, "\n  "));
    CHECK(undeclared.empty());
}

TEST_CASE("suite guard: an artifact directory with no readable artifact.fb is "
          "not an unregistered profile", "[suite][guard]") {
    // The guard above skips a directory `ReadArtifact` cannot open. That branch
    // is the difference between "an aborted conversion is invisible to this
    // check" and "every half-written directory fails the suite", so it gets its
    // own case against a synthetic tree rather than a comment.
    const auto dir = std::filesystem::temp_directory_path() /
                     ("lsx-store-guard-" + std::to_string(::getpid())) /
                     "SomeOrg" / "SomeModel" / "nvfp4";
    std::filesystem::create_directories(dir);
    // A directory that exists and holds the wrong thing.
    { std::ofstream(dir / "notes.txt") << "aborted write\n"; }
    const auto art = lsx::storage::ReadArtifact(dir);
    CHECK(art.status != lsx::storage::ReadStatus::kOk);
    std::filesystem::remove_all(dir.parent_path().parent_path().parent_path());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build/linux-debug --target test_model_suite_guard && LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact ./build/linux-debug/tests/test_model_suite_guard "suite guard: every artifact directory is described by a manifest row"`
Expected: the first case FAILS listing exactly three keys — `Qwen/Qwen3.5-9B/int8-w8a16`, `microsoft/phi-4/int8-w8a16`, `nvidia/Cosmos3-Edge/int8-w8a16`; the second PASSES (it pins existing behaviour of `ReadArtifact`, which is why it is written now rather than after).

- [ ] **Step 3: Add the three manifest rows**

In each of the three manifests, add to `profiles`:

```json
"int8-w8a16": {
  "status": "built",
  "artifact": { "sha256": "<from the tree>", "bytes": 0, "tree_bytes": 0,
                "planes": 0, "store": "<org>/<model>/int8-w8a16" },
  "codecs": ["bf16", "int8-w8a16"],
  "target": "nvidia:sm_120",
  "gates": {
    "selfcheck": { "result": "debt", "date": "2026-12-02",
                   "reason": "no golden captured for int8-w8a16; run the selfcheck gate on this profile to record one" }
  }
}
```

Take `sha256`, `tree_bytes` and `planes` from the existing `artifact.fb` and the tree on disk; `"bytes"` is the `artifact.fb` size.

The debt is declared **inside the profile**, not as a model-level `golden_debt` entry: `golden_debt` is keyed by stage for the whole model, so a model-level `selfcheck` debt would also excuse the `nvfp4` profile from carrying a hash — the exact weakening Task 5 exists to prevent. `GATE_RESULTS` already allows a per-profile `"result": "debt"`, and the codec contract's rule is `(model_type, profile)`, so this is the granularity the record needs.

Do **not** add targets for these profiles.

- [ ] **Step 4: Run test to verify it passes**

Run: `LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact ./build/linux-debug/tests/test_model_suite_guard "suite guard: every artifact directory is described by a manifest row"`
Expected: PASS with `artifact directories read: 14`.

- [ ] **Step 5: Run the generator's own check**

Run: `python3 tools/gen_model_manifest.py --root . --check`
Expected: exit 0 (no drift).

- [ ] **Step 6: Commit**

```bash
git add tests/test_model_suite_guard.cpp models/Qwen/Qwen3.5-9B.json models/microsoft/phi-4.json models/nvidia/Cosmos3-Edge.json docs/MODELS.md
git commit -m "test: fail an artifact directory no manifest row describes; register the three int8-w8a16 trees"
```

---

### Task 3: Measure and record the reference hashes

Data, not code. The reference placement is `LSX_CPU_MOE=off`. Values must come from the gate's own probe, so measure by running the gate target, never `lsxbenchmark --selfcheck` (that path frames the prompt and uses a different budget — it produced a different hash for the same model on 2026-12-02).

**Files:**
- Modify: `models/ai-sage/GigaChat4-708B-A41B.json`
- Modify: `models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.json`
- Modify: `models/deepseek-ai/DeepSeek-V4-Pro-0813.json` (declared debt, Step 5)

**Interfaces:**
- Consumes: the gate targets `test_gigachat_moe_708b_selfcheck` and `test_nemotron_ultra_selfcheck`.
- Produces: `profiles.<p>.gates.selfcheck.logits_hash` (16 lowercase hex digits) on every `status: built` profile, plus `logits_hash_hybrid` on the two hybrid models.

- [ ] **Step 1: Confirm the GPU is free**

Run: `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader`
Expected: no rows. Do not proceed otherwise.

- [ ] **Step 2: GigaChat4-708B — take the two values already measured**

Measured 2026-12-02 on this tree and already reported; no re-run needed:

| placement | hash |
|---|---|
| `LSX_CPU_MOE=off` | `4c91393c68d0b3e8` |
| hybrid (automatic) | `aeeb7257e8016256` |

Record both. If either run is re-taken, it must reproduce these exactly; a different value means the tree moved and every other hash in this plan is suspect.

- [ ] **Step 3: Nemotron Ultra — measure the reference hash**

Run: `LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact LSX_CPU_MOE=off ctest --test-dir build/linux-release-znver4-aocc -R "^test_nemotron_ultra_selfcheck$" -V 2>&1 | grep -E "logits_hash|top1_tok|hybrid backend"`
Expected: `hybrid backend off (LSX_CPU_MOE=off)`, `top1_tok=6993`, and a `logits_hash=` value reproduced on all three cycles.

- [ ] **Step 4: Nemotron Ultra — measure the hybrid hash**

Run the same command **without** `LSX_CPU_MOE=off`.
Expected: `[nemotron] hybrid routed-expert backend on: …` in the log (if that line is absent the run measured all-GPU and the value is not a hybrid hash — stop and investigate), `top1_tok=6993`, one reproduced hash.

- [ ] **Step 5: Record DeepSeek-V4-Pro-0813 as declared debt (operator decision, 2026-12-02)**

The row claims `status: built`, `sha256 86daae51…`, `tree_bytes 899169068079`,
23 489 planes and a `selfcheck` **pass** dated 2026-12-01 — and its artifact
directory is **not** in `/mnt/fast_storage/lsx_artifact` (all 14 directories were
enumerated in Task 2 Step 2 and it is not among them). The pass was real when it was
taken; the 899 GB tree is gone from this host, so no hash can be re-measured and
none can be enforced.

The operator decided: **exclude this model from the hash rule, leave it as debt.**
Replace its `gates.selfcheck` with:

```json
"selfcheck": {
  "result": "debt",
  "date": "2026-12-02",
  "reason": "measured pass 2026-12-01 (3 cycles); the 899 GB nvfp4 tree is no longer present on this host, so no logits_hash can be re-measured or enforced. Recorded as declared debt by operator decision 2026-12-02; re-capture the hash when the tree is restored."
}
```

Keep `status: built` and the `artifact` block: they record what was built, which is
a true statement about the registry, and Task 2's guard only reports directories on
disk that no row describes — it does not claim every built row is resident.

Do **not** invent a hash and do not silently leave the pass standing: a `pass`
without a hash is exactly the state the Task 5 rule forbids, so the debt has to be
explicit for the rule to remain honest for every other model.

- [ ] **Step 6: Verify the manifests parse and no built profile lacks a hash**

Run: `python3 tools/gen_model_manifest.py --root . --check`
Expected: exit 0. Also run the Task 5 check by hand once it exists.

- [ ] **Step 7: Commit**

```bash
git add models/ai-sage/GigaChat4-708B-A41B.json models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-BF16.json models/deepseek-ai/DeepSeek-V4-Pro-0813.json docs/MODELS.md
git commit -m "feat: record the reference and hybrid logits hashes the gates will enforce"
```

---

### Task 4: The selfcheck target pins the reference placement and enforces the hash

**Files:**
- Modify: `tools/gen_model_manifest.py` (the `if t.form == "selfcheck"` branch at the emitter, ~line 1155; and the `Target` construction at ~line 253-296)
- Modify: `libs/lsxcommon/src/model_runtime.cpp:191-201` (reject a malformed expected hash)
- Test: `tools/gen_model_manifest.py` `--self-test` (new emission assertions); `tests/test_cuda_toolkit_guard.cu` is the model for a "the env var is real" check, but the behaviour lives in `RunParisSelfCheck`.

**Interfaces:**
- Consumes: `Target.env` (`list[str]`), `Target.command` (`str`, defaults to the target name), `_env_list(env) -> str`.
- Produces: emitted CMake of the shape
  `set_tests_properties(<name> PROPERTIES ENVIRONMENT "LSX_CPU_MOE=off;LSX_SELFCHECK_EXPECT_HASH=<hash>")`
  for every selfcheck target whose profile carries a reference hash.

- [ ] **Step 1: Write the failing test**

In `tools/gen_model_manifest.py`, inside `self_test(root)`, after the schema cases and before the summary, add an emission section with its own counter:

```python
    # ── emission: the selfcheck target must pin the REFERENCE placement and
    # carry the hash. A schema that validates a hash nobody passes to the
    # runtime is the "declared and never consulted" failure this file exists to
    # prevent, so it is asserted on the emitted text, not on the dict.
    emit_cases = []

    def add_emit(name, mutate, needle):
        emit_cases.append((name, mutate, needle))

    def hash_pinned(d):
        prof = d["profiles"]["nvfp4"]
        prof["gates"]["selfcheck"]["logits_hash"] = "0123456789abcdef"

    add_emit("hash_pinned", hash_pinned,
             'ENVIRONMENT "LSX_CPU_MOE=off;LSX_SELFCHECK_EXPECT_HASH=0123456789abcdef"')

    def hybrid_target(d):
        prof = d["profiles"]["nvfp4"]
        prof["gates"]["selfcheck"]["logits_hash"] = "0123456789abcdef"
        prof["gates"]["selfcheck"]["logits_hash_hybrid"] = "fedcba9876543210"

    add_emit("hybrid_target", hybrid_target,
             "add_test(NAME test_gigachat_moe_708b_selfcheck_hybrid "
             "COMMAND test_gigachat_moe_708b_selfcheck)")

    for name, mutate, needle in emit_cases:
        d = copy.deepcopy(base)
        mutate(d)
        try:
            m = load_one(Path("models/RecursiveSI/flint.json"), d, root)
            cmake = emit_cmake([m])
        except ManifestError as e:
            print(f"error: emission case {name}: {e}", file=sys.stderr)
            continue
        if needle in cmake:
            ok += 1
        else:
            print(f"error: emission case {name}: expected {needle!r} in the "
                  f"emitted cmake", file=sys.stderr)
    total += len(emit_cases)
```

Use the model type that actually has a hybrid target for the hybrid case, or assert against whatever name the mutated row produces — adjust the needle to the row used.

- [ ] **Step 2: Run the self-test to verify it fails**

Run: `python3 tools/gen_model_manifest.py --self-test --root .`
Expected: FAIL, `emission case hash_pinned: expected … in the emitted cmake`.

- [ ] **Step 3: Emit `ENVIRONMENT` in the selfcheck branch and honour `command`**

In the `if t.form == "selfcheck":` emitter branch, change the `add_test` line to use `t.command or t.name`, and after the properties block emit the same `ENVIRONMENT` line the perf branch emits when `t.env` is non-empty.

In `Target` construction, populate `env` for a selfcheck target from the profile's gates: `LSX_CPU_MOE=off` plus `LSX_SELFCHECK_EXPECT_HASH=<logits_hash>` when present, and `LSX_SELFCHECK_EXPECT_HASH=<logits_hash_hybrid>` when a `_hybrid` target requests it (see Task 6). The reference target always pins the placement, even with no hash.

- [ ] **Step 4: Write the failing test for a malformed expected hash**

`std::strtoull("deadbeefzz", nullptr, 16)` returns a number and sets no error, so a typo in a manifest would surface as an unreadable "hash mismatch". Put the parser where the other recorded-evidence helpers live, `golden_profile.h`, and test it there:

```cpp
TEST_CASE("golden_profile: an expected hash must be 16 hex digits") {
    uint64_t h = 0;
    std::string why;
    CHECK(lsxcommon::ParseExpectedLogitsHash("4c91393c68d0b3e8", &h, &why));
    CHECK(h == 0x4c91393c68d0b3e8ull);
    CHECK(why.empty());

    for (const char *bad : {"", "4c91393c68d0b3e", "4c91393c68d0b3e8f",
                            "4c91393c68d0b3ez", "4C91393C68D0B3E8 "}) {
        h = 0;
        why.clear();
        INFO("input: '" << bad << "'");
        CHECK_FALSE(lsxcommon::ParseExpectedLogitsHash(bad, &h, &why));
        CHECK_FALSE(why.empty());
    }
}
```

- [ ] **Step 5: Run the test to verify it fails**

Run: `cmake --build build/linux-debug --target test_golden_profile_resolution && ./build/linux-debug/tests/test_golden_profile_resolution`
Expected: compile error — `ParseExpectedLogitsHash` is not a member of `lsxcommon`.

- [ ] **Step 6: Implement it and use it in the runtime**

Signature: `bool lsxcommon::ParseExpectedLogitsHash(const char *value, uint64_t *out, std::string *why)` — returns false unless `value` is exactly 16 lowercase hex digits, writing a sentence naming the offending value into `*why`. Then in `model_runtime.cpp`, replace the `std::strtoull` call: on parse failure log an error with `why` and set `r.selfcheck_passed = false`.

- [ ] **Step 7: Run the tests**

Run: `./build/linux-debug/tests/test_golden_profile_resolution` → PASS.
Run: `python3 tools/gen_model_manifest.py --self-test --root .` → PASS, count includes the emission cases.
Then: `cmake --preset linux-debug && LSX_SOURCE_ROOT=… LSX_ARTIFACT_ROOT=… ctest --test-dir build/linux-debug -R "^test_qwen_dense_selfcheck$" -V`
Expected: the log shows `LSX_CPU_MOE=off` was in effect and the recorded hash reproduced (qwen3.5-9b nvfp4 = `a2af669548e59c73`). This model has **no** hybrid path, so it is also the Review Focus 1 case: the placement pin must be a no-op for it, not a refusal.

- [ ] **Step 8: Commit**

```bash
git add tools/gen_model_manifest.py libs/lsxcommon/include/lsxcommon/golden_profile.h libs/lsxcommon/src/golden_profile.cpp libs/lsxcommon/src/model_runtime.cpp tests/test_golden_profile_resolution.cpp
git commit -m "feat: selfcheck targets pin the reference placement and enforce the recorded hash"
```

---

### Task 5: A built profile must carry a hash, or declare debt

**Files:**
- Modify: `tools/gen_model_manifest.py` (`_profile` validation, near the gates loop at ~line 550-580)
- Test: `tools/gen_model_manifest.py --self-test`

**Interfaces:**
- Consumes: `profiles.<p>.status`, `profiles.<p>.gates.selfcheck.{result,logits_hash,logits_hash_hybrid}`.
- Produces: `ManifestError` with a message containing `"built profile without a logits_hash"` when the rule is violated.

- [ ] **Step 1: Write the failing test**

Add to the `cases` list in `self_test`:

```python
    def built_without_hash(d):
        # A built profile whose verdict names no measurement. The verdict could
        # not be checked by any target, which is exactly what this rule forbids.
        d["profiles"]["nvfp4"]["gates"]["selfcheck"].pop("logits_hash", None)

    add("built_without_hash", built_without_hash,
        "built profile without a logits_hash", base="gigachat4-708b-a41b")

    def hash_but_no_date(d):
        # The verdict has a hash and no date. This rule must not become the
        # first one that lets a dateless measurement through: the existing
        # "a measurement records the date it was taken" rule has to fire first.
        g = d["profiles"]["nvfp4"]["gates"]["selfcheck"]
        g["logits_hash"] = "0123456789abcdef"
        g.pop("date", None)

    add("hash_but_no_date", hash_but_no_date,
        "records the date it was taken", base="gigachat4-708b-a41b")

    def hybrid_hash_without_seam(d):
        # A hybrid hash on a model that never wires the hybrid seam declares
        # evidence no target can reproduce.
        d["profiles"]["nvfp4"]["gates"]["selfcheck"]["logits_hash"] = \
            "0123456789abcdef"
        d["profiles"]["nvfp4"]["gates"]["selfcheck"]["logits_hash_hybrid"] = \
            "fedcba9876543210"

    add("hybrid_hash_without_seam", hybrid_hash_without_seam,
        "no hybrid path", base="qwen3.5-9b")
```

`base=` must name rows that satisfy the surrounding rules: `gigachat4-708b-a41b` for the built-profile cases and `qwen3.5-9b` (a built nvfp4 profile with no hybrid seam) for the last one. Register both in the base lookup the self-test uses.

- [ ] **Step 2: Run the self-test to verify it fails**

Run: `python3 tools/gen_model_manifest.py --self-test --root .`
Expected: FAIL, `1/31 … built_without_hash`.

- [ ] **Step 3: Implement the rule**

In `_profile`, after the gates are validated: when `status == "built"`, the profile must carry a `selfcheck` gate that is either **debt** (`result == "debt"`, which the existing schema already constrains to have a reason and a date) or **measured** (`result == "pass"` with `logits_hash` matching `^[0-9a-f]{16}$`). Raise `ManifestError(where, f"profiles.{name}.gates.selfcheck", "built profile without a logits_hash — record the device-only reference hash, or declare this profile's selfcheck as result 'debt' with the reason")`.

The requirement is per-profile, not per-model: `golden_debt` is keyed by stage for the whole model and must not be accepted as a substitute here, or one profile's gap would excuse another's.

Also validate `logits_hash_hybrid` with the same regex when present, and reject it on a row that does not wire the hybrid seam — the two models are `gigachat4-708b-a41b` and `nemotron-ultra-550b-a55b`, and the rule is that the emitted `_selfcheck_hybrid` target has something to run.

- [ ] **Step 4: Verify the whole registry satisfies it**

Run: `python3 tools/gen_model_manifest.py --self-test --root .` → PASS.
Run: `python3 tools/gen_model_manifest.py --root . --check` → exit 0 (this is the step that fails if Task 3 was skipped).

- [ ] **Step 5: Commit**

```bash
git add tools/gen_model_manifest.py
git commit -m "feat: a built profile without a logits_hash is a configuration error, not a note"
```

---

### Task 6: A hybrid target exists exactly when a hybrid hash does

**Files:**
- Modify: `models/ai-sage/GigaChat4-708B-A41B.json`, `models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.json` (a `_selfcheck_hybrid` target under `stages.selfcheck` plus its `target_overrides` entry)
- Modify: `tools/gen_model_manifest.py` (recognise a `_hybrid` selfcheck target and emit it on the shared binary)
- Test: `tools/gen_model_manifest.py --self-test`; the ctest target itself

**Interfaces:**
- Consumes: Task 4's `command` support and `Target.env`.
- Produces: (1) `test_<model>_selfcheck_hybrid` targets whose `COMMAND` is the reference binary and whose environment is `LSX_SELFCHECK_EXPECT_HASH=<hybrid hash>` with **no** `LSX_CPU_MOE`; (2) `virtual bool lsxcommon::IModel::HybridPlacementActive() const`, default `false`, which the driver consults to tell "this host cannot run the hybrid path" (SKIP) from "the hybrid path regressed to all-GPU" (FAIL).

- [ ] **Step 1: Write the failing test**

Extend the Task 4 emission case `hybrid_target` to assert the two properties that matter:

```python
    add_emit("hybrid_target_no_placement_pin", hybrid_target,
             'set_tests_properties(test_gigachat_moe_708b_selfcheck_hybrid '
             'PROPERTIES ENVIRONMENT "LSX_SELFCHECK_EXPECT_HASH=fedcba9876543210"')
```

- [ ] **Step 2: Run the self-test to verify it fails**

Run: `python3 tools/gen_model_manifest.py --self-test --root .`
Expected: FAIL — the hybrid target is emitted with the reference's env or not at all.

- [ ] **Step 3: Emit the hybrid target**

In the generator, when a selfcheck target's name ends with `_selfcheck_hybrid`, build its env from `logits_hash_hybrid` alone (never `LSX_CPU_MOE`), and set `command` to the reference target name (`<name without _hybrid>`). Add the target to the two manifests' `stages.selfcheck` and:

```json
"test_gigachat_moe_708b_selfcheck_hybrid": {
  "form": "selfcheck",
  "command": "test_gigachat_moe_708b_selfcheck"
}
```

Note `kind_of()` returns `""` for `_selfcheck_hybrid` and the source-resolution rule looks for `test_selfcheck_driver.cpp`, which exists — confirm both by running the generator.

- [ ] **Step 4: Tell "cannot" apart from "did not", and skip only the first**

The expected hybrid hash is itself the discriminator: an all-GPU run of a hybrid
model produces the *reference* hash, so a silent degradation fails rather than
passes. What the hash cannot tell you is whether this host is even capable of the
hybrid path, and on a host without AVX-512 the target must SKIP (exit 4), not fail.

Add to `IModel` in `libs/lsxcommon/include/lsxcommon/model.h`, next to the other
capability accessors:

```cpp
// True when this model's routed-expert FFN is currently split between the device
// and the host. False for every family with one placement, and false on a host
// that cannot run the host path — which is why the hybrid selfcheck target SKIPs
// rather than fails when this answers false.
virtual bool HybridPlacementActive() const { return false; }
```

Override it in the GigaChat4-708B and Nemotron-Ultra model classes to return
whether their pipeline's hybrid context is non-null (`GcPipeline::HybridStats()`
and the Ultra equivalent already answer this). Then in
`tests/test_selfcheck_driver.cpp`, the hybrid case begins with:

```cpp
const char *placement = std::getenv("LSX_SELFCHECK_PLACEMENT");
const bool hybrid_case = placement && std::strcmp(placement, "hybrid") == 0;
if (hybrid_case && !model->HybridPlacementActive())
    SKIP("this host cannot run the hybrid placement for " << kModel
         << "; the reference hash still gates the device path");
```

The case is chosen at **runtime** because both targets run the *same* binary, so a
compile definition could not differ between them.
`LSX_SELFCHECK_PLACEMENT=hybrid` is emitted into the hybrid target's `ENVIRONMENT`
by the generator (a test-harness selector, like `LSX_CPU_MOE=off` on the reference
target — not a product knob). It cannot silently go missing: without it the driver
runs the reference case against the hybrid target's expected hash, which mismatches
and goes red.

- [ ] **Step 5: Run the two hybrid targets on Release**

Run: `LSX_SOURCE_ROOT=… LSX_ARTIFACT_ROOT=… ctest --test-dir build/linux-release-znver4-aocc -R "_selfcheck_hybrid$" -V`
Expected: both PASS; each log shows the hybrid backend engaged and the recorded hybrid hash.

- [ ] **Step 6: Commit**

```bash
git add tools/gen_model_manifest.py models/ai-sage/GigaChat4-708B-A41B.json models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.json tests/test_selfcheck_driver.cpp libs/lsxcommon/include/lsxcommon/model.h libs/lsxcommon/src/gigachat_moe_708b_model.cpp libs/lsxcommon/src/nemotron_moe_ultra_model.cpp
git commit -m "feat: a second selfcheck target checks the hybrid placement's hash on the same binary"
```

---

### Task 7: The matrix's `framed` annotation becomes checkable

**Files:**
- Create: `tools/check_selfcheck_matrix.py`
- Test: the tool's own `--selftest`

**Interfaces:**
- Consumes: `docs/SELFCHECK_MATRIX.md` table rows; `models/*/*.json` `selfcheck_frame_prompt`.
- Produces: a report on stdout, exit 1 when a row annotated `framed` disagrees with the manifest, exit 0 otherwise. Never edits either file.

- [ ] **Step 1: Write the failing self-test**

Inside the new tool, a `--selftest` that writes two temporary trees: a manifest whose `selfcheck_frame_prompt` is `false` and a matrix row annotated `framed`, expecting the tool to report one contradiction; and the converse case expecting zero. Follow `tools/check_open_tasks.py`'s structure (argparse, `--root`, `--selftest`, inline `tempfile`).

- [ ] **Step 2: Run it to verify it fails**

Run: `python3 tools/check_selfcheck_matrix.py --selftest`
Expected: FAIL on the first fixture — the tool reports `0 contradictions` where the fixture has one, i.e. the assertion fails because the comparison is not implemented yet. (Write the self-test and the CLI skeleton first; the report half is Step 3.)

- [ ] **Step 3: Implement the report**

Parse matrix rows of the form `| **<model_type>** | PASS… |`, take the model_type from the first column, compare `'framed' in row` with the manifest's `selfcheck_frame_prompt`, and print both directions:

```
rows annotated 'framed' whose manifest says false (2):
  gigachat4-708b-a41b
  gigachat4-37b-a4b
rows with selfcheck_frame_prompt=true and no annotation (17):
  …
```

Exit 1 only for the first direction (an annotation that claims a probe the manifest denies). The second direction is reported and printed but is not a failure: it is unknown provenance, not a contradiction.

- [ ] **Step 4: Run it on the real tree and record the output**

Run: `python3 tools/check_selfcheck_matrix.py --root .`
Expected: `2` contradictions, `17` unannotated. Quote both lists in the commit message rather than editing the matrix — rewriting the annotation would assert a re-measurement nobody performed.

- [ ] **Step 5: Commit**

```bash
git add tools/check_selfcheck_matrix.py
git commit -m "feat: check the matrix's framed annotation against the manifest instead of trusting both"
```

---

### Task 8: Documentation and the closing sweep

**Files:**
- Modify: `docs/SELFCHECK_MATRIX.md` (one paragraph in the preamble)
- Modify: `docs/MODELS.md` (regenerated)
- Modify: `CHANGELOG.md`
- Modify: `docs/OPEN_TASKS.md` and the three model files whose `§` IDs change

**Interfaces:**
- Consumes: everything above.
- Produces: no code.

- [ ] **Step 1: State the placement in the matrix preamble**

Add, next to the existing explanation of `selfcheck_frame_prompt`/`max_gen`: `logits_hash` is the **device-only** reference placement (`LSX_CPU_MOE=off`); a model with a host-expert backend has a second hash, `logits_hash_hybrid`, recorded in its manifest and checked by `test_<model>_selfcheck_hybrid`. A row's hash is therefore not comparable to a hybrid run.

- [ ] **Step 2: Regenerate the catalogue**

Run: `python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .`
Expected: exit 0, no diff beyond the three `int8-w8a16` rows and the new hashes.

- [ ] **Step 3: Run the full scoped verification**

Run: `ctest --preset linux-debug -j 24` (with both store roots exported) → 100% pass, 0 failed.
Then, one at a time on Release: `test_gigachat_moe_708b_selfcheck`, `…_selfcheck_hybrid`, `test_nemotron_ultra_selfcheck`, `…_selfcheck_hybrid` → all PASS with their recorded hashes in the log.

- [ ] **Step 4: Record what was not run**

Name in the commit message: the label sweeps were not run (this change touches the generator, one guard, two manifests and one tool); the parity gates (FSI/CODE/DET/MCP) were not re-run because no gate changed behaviour — Task 1 only added a log line.

- [ ] **Step 5: Commit**

```bash
git add docs/SELFCHECK_MATRIX.md docs/MODELS.md CHANGELOG.md docs/OPEN_TASKS.md docs/open-tasks/live/models/
git commit -m "docs: logits_hash is the device-only reference; the hybrid hash lives beside it"
```

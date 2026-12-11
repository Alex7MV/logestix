# Instruments and guards closure pass — 2026-12-11

Scope: `docs/open-tasks/live/instruments-and-guards.md`. Everything whose
evidence can be produced on the RTX 5090 host was closed; the remaining rows
name real missing data, an absent artifact or a different GPU.

## Closed

### G1 — cross-process GPU exclusion and the configured-tree blind spot

CTest's `RESOURCE_LOCK` is per ctest process. A new test-support object
(`tests/support/gpu_test_lock.cpp`, linked into every test) takes an exclusive
OS lock for the process lifetime when CTest sets `LSX_GPU_TEST_LOCK=1`:
`flock` on Linux, `LockFileEx` on Windows. The kernel releases it on crash, so
no stale-lock protocol is needed. A CMake post-pass sets the environment from
the configured `RESOURCE_LOCK gpu` property, not from a source-text guess.

Proof:

- `test_gpu_test_lock` launches a real second process; while its parent owns the
  lock, the child writes its pre-lock handshake and cannot enter `main`. After
  release it acquires the lock and exits 0. 9 assertions.
- `tools/test_ctest_build_rules.py` reads `ctest --show-only=json-v1`, so group
  property lists and `foreach` registrations are no longer invisible. It checks
  every configured GPU label for the lock and every GPU lock for the
  cross-process environment, with synthetic missing-lock/missing-env mutations.
- Debug configured graph: **848 build-tree commands, 0 missing; 644 GPU-locked
  tests, 0 lock-contract violations**. The Release/AOCC graph is **820 commands,
  0 missing; 644 GPU-locked tests, 0 violations**.

### G2 / G2a — one passport per target name

The two Kimi passports no longer share a K3-named binary:

- `test_kimi_k3_constants` builds `test_kimi_k3_constants.cpp`: 263 assertions,
  7 cases.
- `test_kimi_pro_constants` builds `test_kimi_pro_constants.cpp`: 352
  assertions, 5 cases.
- Each manifest claims its own target; `test_model_suite_guard` and
  `test_manifest_sync` pass.

### I1 — regex character-class member order

`ExtractRegex` canonicalizes safe PCRE character classes as sets, and the CODE
harness compares canonical regex shapes. Textual near-misses are not accepted.

- RED before the fix: `\b[A-F0-9]{4}\b` extracted `''`.
- GREEN: it extracts `\b[0-9A-F]{4}\b`; `[A-G0-9]` stays a different class.
- `test_code_selfcheck`: 64 assertions / 15 cases.

### I5 (formerly extractor I3) — DET/FSI preamble capture

- DET prefers a clean trailing answer line and recognizes a separator-free
  repeated run, but only when the answer token appeared before the last line.
  This fixes the GigaChat4-708B `DET` preamble shape and the TML-d24
  `CATASTROPHICCATASTROPHIC…` degenerate repeats without changing a one-line
  first-token payload.
- FSI joins a line ending in an arithmetic/comparison operator to its
  continuation, and a continued candidate beats a complete preamble assignment
  such as `Balance_Alpha=100000000`. The existing `prefer_last_answer` contracts
  are unchanged.
- New `test_extractor_corpus` replays every committed non-empty raw through the
  real extractors. Current result: **392 assertions / 3 cases**.
  - CODE: 132 cases, 75 non-empty raws.
  - DET: 132 cases, 63 non-empty raws.
  - FSI: 131 cases, 116 non-empty raws.
  - Four DET-02 goldens whose SOURCE answer is `CRITICAL` against the prompt's
    `CATASTROPHIC` are asserted as explicit source/profile divergences. They are
    not silently rewritten to the template.
- Unit results: `test_det_selfcheck` 51 assertions/11 cases;
  `test_fsi_selfcheck` 66/15; `test_code_selfcheck` 64/15.

The GigaChat4-708B and TML model rows keep their historical gate verdicts until
the real-weight gates are re-run; the extractor mechanism and committed-raw
regression are what this pass closes.

### I2 residual — unlocked indirect allocators

The lock excludes other lock holders, not a `fast` test that allocates through
`lsxcommon`. Every one of the 11 source files calling `cudaMemGetInfo` is now
`RUN_SERIAL`, so CTest runs it alone in that invocation; the cross-process lock
handles another ctest. The guard pairs a source scan with the configured
RUN_SERIAL set, so a new global-VRAM probe cannot be added to neither list.

`test_ctest_labels_guard`: 80 assertions / 22 cases.

### I3 / I4 — identity, tree size and registry gaps

- `gemma-4-12b-it` identity was measured, not papered over. Its five gates were
  rebuilt and re-run on the present tree:
  - SelfCheck ×3 `31d7a1672d89ccdc`, top-1 818 `The capital of France is
    **Paris**.`
  - CODE 3/3, DET 3/3 deterministic, MCP 3/3 exact.
  - FSI 2/3, FSI-02 unchanged (numeric substitution; the recorded source
    near-tie remains the cause).
  - `artifact.fb` refreshed to SHA-256
    `30a65bea7bbfb8152007e3726394b0672dce31d9d4f0c1a454ab173009d7e34d`,
    7024 bytes; tree 12 876 647 718 bytes. Its waiver is removed.
- `--check-store` now stats every regular file of a present built tree and
  compares `tree_bytes` independently of the `artifact.fb` digest. A change is
  an `artifact_tree` contradiction with a fingerprint-scoped waiver path. Qwen's
  actual tree is 11 016 771 929 bytes and gemma's 12 876 647 718 bytes; both
  manifests were measured and refreshed.
- `tools/source_class_baseline.json` makes the undeclared source-class set an
  exact two-direction baseline. A new undeclared row fails on a clean checkout;
  declaring one makes the baseline entry stale. A mounted `config.json` also
  makes an undeclared row a failure under `--verify-source-classes`.
- Ergo now declares its mounted class (`ergo` / `ErgoForCausalLM`), so the
  undeclared set is back to the ten real absent/partial checkpoints.
- New fast targets: `test_manifest_source_class_baseline`,
  `test_source_class_baseline_selftest`, `test_manifest_store_source_guard`.
  The installed store check remains the data check when roots are mounted; a
  clean checkout runs everything decidable there and skips only what it cannot
  see.
- Store self-test: **33/33**; artifact identity tests pass; real `--check-store`
  exits 0 with only the Qwen int8 identity waiver and the two source waivers.

## Not forced

- **`G8a` remains open.** Both affected artifacts are absent, and the Mistral
  source is a 66 GB partial without `config.json`. A reference may not be
  re-seeded from prose, and `expert_cache_slots` is a measurement field: it is
  not backfilled from the report's prose. The closure is a conforming run.
- **Qwen3.5-9B int8 artifact identity** remains target-board blocked. The tree
  byte count was measured, but the sm_87 gate verdicts must not be moved to a
  5090 claim.
- **Ten `source_class` baseline rows + two source waivers** are real absent or
  partial downloads. The guard prevents the set growing silently; inventing a
  declaration without `config.json` would be fabricated evidence.

## Verification

- Targeted Debug set (`-j1`): 19/19, including the extractor units and corpus,
  GPU lock, both Kimi passport targets, both ctest guards,
  manifest/source-class baselines and store-identity self-tests.
- Release/AOCC host set (`-j1`): 14/14, plus a 7/7 re-run of the lock, path
  shape and extractor targets after the cache-path correction below.
- `test_path_shape_guard` caught the first lock implementation because it
  spelled a legacy `~/.cache/logestix` segment. The lock now uses a per-user
  cache file name with no store-shaped path segment; the guard and the lock
  both pass. This is recorded rather than hidden: the red was a real violation
  of the repository's path invariant.
- `test_gpu_test_lock`, `test_ctest_labels_guard`, `test_extractor_corpus`,
  `test_manifest_sync`, `test_artifact_identity`,
  `test_source_class_baseline_selftest`, `--check --strict`,
  `--check-store` and `--store-self-test` 33/33 all pass on the final tree.
- Full `ctest --preset linux-debug`: **exit 0**, 5 SKIP, 0 failed, 300.46 s.
  The final run followed the DET refinement and the path-shape correction, and
  ran with no concurrent build touching the tree.
- Gemma release gates were run one at a time with `RESOURCE_LOCK gpu` and the
  cross-process lock active: selfcheck/code/det/mcp exit 0; fsi exit 1 with the
  same 2/3 verdict recorded in the manifest. A direct final selfcheck printed
  `31d7a1672d89ccdc` on all three cycles (top-1 818,
  `The capital of France is **Paris**.`).

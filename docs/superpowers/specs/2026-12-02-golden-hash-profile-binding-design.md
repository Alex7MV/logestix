# Golden / hash binding to codec profile and placement (design)

Date: 2026-12-02. Status: awaiting operator approval. Follows the driver update to
13.5 (`620.73.04`), whose verification exposed the gaps below.

## 1. What prompted this

While verifying that the CUDA driver update changed nothing, four facts surfaced
that are all the same defect in different clothes: **evidence is recorded against
a model, but is only valid for a `(codec profile, placement)` pair, and nothing
enforces the pair.**

1. **No `@profile` golden exists.** `ResolveGoldenPath` implements
   `<model_type>@<profile>.json` → else `<model_type>.json` correctly, and
   `test_golden_profile_resolution` pins it. But `find tests/fixtures -name
   "*@*.json"` returns **0 of 157**. Every profile therefore reads the historical
   un-suffixed file. The CLI logs this (`no profile-specific file: using the
   historical golden`); `tests/test_parity_gate.cpp` silently discards
   `GoldenChoice::profile_specific`, so the ctest gate never says it.
2. **`logits_hash` is recorded but never checked.** `LSX_SELFCHECK_EXPECT_HASH` is
   read at `model_runtime.cpp:191` and **no ctest target sets it** — not in
   `tests/CMakeLists.txt`, not in either generated `model_targets.cmake`. A change
   that re-baselines every model's logits leaves all gates green and every recorded
   hash stale. `docs/SELFCHECK_MATRIX.md` exists to prevent exactly that.
3. **Three artifacts are outside the registry.** `Qwen/Qwen3.5-9B/int8-w8a16`,
   `microsoft/phi-4/int8-w8a16`, `nvidia/Cosmos3-Edge/int8-w8a16` exist on disk and
   no manifest declares a `int8-w8a16` profile — no selfcheck row, no hash, no
   golden, no target. 3 of 14 artifact directories are outside the registry, which
   is the drift `open-tasks §W` described for checkpoints, now in the artifact store
   where no reverse check exists.
4. **The 708B's recorded hash is placement-dependent, and the matrix does not say
   so.** Measured 2026-12-02:

   | placement | `logits_hash` | top-1 | wall |
   |---|---|---|---|
   | `LSX_CPU_MOE=off` (device only) | `4c91393c68d0b3e8` | `Paris` | 875.85 s |
   | hybrid (host experts, automatic) | `aeeb7257e8016256` | `Paris` | ~349 s |

   `4c91393c68d0b3e8` is the value recorded in the report and the matrix, i.e. the
   historical evidence is **device-only**. On this machine the selfcheck target runs
   hybrid by default, so it currently measures a different placement than the one
   its own documentation recorded. Both answers are correct: `numeric-contract §1.2`
   declares `hybrid-cpu-expert` an **R1** class, not bit-identical to `nvfp4`.

Also observed: `gigachat4-708b-a41b` and `nemotron-ultra-550b-a55b` have
`status: built` and a selfcheck verdict but **no `logits_hash` at all** — the hash
lives only in prose, so no machine can check it.

## 2. Why the naive fix is wrong

Setting `LSX_SELFCHECK_EXPECT_HASH` from the manifest, as recorded, would turn the
708B selfcheck **red on this machine** (`got aeeb7257e8016256 want
4c91393c68d0b3e8`) while the model is correct. That is a false red, and a gate that
is red for a known-good state is worse than no gate: it teaches the operator to
ignore it.

The root cause is not the hash. It is that the hash identifies
`(model_type, profile, placement)` and the record names only `model_type`.

## 3. Goals / non-goals

**Goals**

- Every `status: built` profile carries a machine-checked `logits_hash`, and the
  hash is checked by a ctest target rather than by `docs/SELFCHECK_MATRIX.md` prose.
- The placement a hash was measured under is part of the record, not an accident of
  what the engine chose that day.
- A gate that reads another profile's golden says so in the ctest log, not just in
  the CLI log.
- An artifact directory that no manifest row describes fails a guard.
- The `framed` annotation in the matrix can be checked against the manifest instead
  of being re-typed by hand.

**Non-goals**

- No new goldens are captured. Making `@profile` files exist is a capture job per
  `(model, profile, gate)` and stays declared debt where absent (this design only
  makes the fallback *visible*, which §4 of the codec contract already requires).
- No change to what a parity gate measures, or to its golden format.
- No `int8-w8a16` gate coverage. The three trees get *registry rows*, not gates —
  capturing FSI/CODE/DET for them is a separate decision with GPU cost.
- The `@profile` fallback is not removed. It is what keeps every historical
  nvfp4 golden valid (`golden_profile.h`).

**Anti-goal:** a green suite that means "the hash matched something, somewhere."
A list of acceptable hashes would satisfy the letter of the goal and fail its
purpose — option C was rejected for this reason.

## 4. Approaches considered

**A. Hash bound to `(profile, placement)`; each placement gets its own target.**
(Chosen.) The reference hash stays the one field that already exists and already
means device-only; a second, optional field carries the hybrid hash, and a second
target checks it. Mirrors the existing precedent of a second `cpu-moe` perf row.
Cost: the 708B selfcheck target gets slower (349 s → 876 s) because it now measures
the placement its recorded hash came from, and a hybrid target is added beside it.

**B. Reference hash only; hybrid correctness stays on the parity gate.**
Cheaper (no Ultra backfill of a hybrid hash, no extra target). Rejected: it leaves
the mode the model is actually *served* in on this machine without a hash gate, and
`test_host_moe_parity` covers arithmetic on expert planes, not end-to-end tokens.

**C. A list of acceptable hashes per profile.**
Cheapest and weakest: a wrong-but-listed hash passes, so the binding is decorative.
Rejected.

## 5. The design

### 5.1 One field means one placement

`gates.selfcheck.logits_hash` is **always the reference placement**: device-only,
`LSX_CPU_MOE=off`. This is not a new meaning — all 9 recorded hashes (over 6
models: gemma-4-12b-it, mellum2, cosmos-edge, dory-1.0-4b, phi-4 and qwen3.5-9b,
the last two on both their nvfp4 and bf16 profiles) were measured on or before
2026-11-29, while the hybrid backend landed 2026-12-01 (`35568467`). The existing
values already satisfy the rule; the meaning is stated in the manifest docs and
enforced by the target (§5.3), so it cannot drift.

An optional new field names the other placement:

```json
"selfcheck": {
  "result": "pass",
  "cycles": 3,
  "top1_token": 19904,
  "text": "Paris",
  "date": "2026-12-02",
  "logits_hash": "4c91393c68d0b3e8",
  "logits_hash_hybrid": "aeeb7257e8016256"
}
```

`logits_hash_hybrid` is emitted **only** for models that declare the
`hybrid-cpu-expert` capability. Its absence is the statement "this model has one
placement," which is true of **48 of the 50** registry rows: exactly two models wire
the seam today — `gigachat4-708b-a41b` (`gigachat_moe_inference_pipeline.cu`) and
`nemotron-ultra-550b-a55b` (`nemotron_moe_ultra_inference_pipeline.cu`).

### 5.2 A built profile must carry a hash, or declare debt

`gen_model_manifest.py` gains a check: for every profile with `status: built`,
`gates.selfcheck.logits_hash` must be a 16-hex-digit string, **unless**
`golden_debt.selfcheck` declares why not. This runs at configure time, so a built
profile without evidence cannot reach the generator's output.

**Corrected during planning (2026-12-02).** The debt exception is **per profile**,
recorded as that profile's own `gates.selfcheck = {"result": "debt", …}`, not as a
model-level `golden_debt.selfcheck`. `golden_debt` is keyed by stage for the whole
model, so a model-level `selfcheck` debt would also excuse the `nvfp4` profile from
carrying a hash — one profile's gap excusing another's, which is the weakening this
rule exists to prevent. `GATE_RESULTS` already allows a per-profile `"debt"`, and
the codec contract's unit is `(model_type, profile)`; the record follows the
contract's granularity.

This is where the two missing values must be supplied (§6).

### 5.3 Every built profile gets an enforced reference target

The generated selfcheck target pins the placement and passes the hash through the
env var the runtime already reads:

```cmake
add_test(NAME test_gigachat_moe_708b_selfcheck COMMAND test_gigachat_moe_708b_selfcheck)
set_tests_properties(test_gigachat_moe_708b_selfcheck PROPERTIES
    SKIP_RETURN_CODE 4 RESOURCE_LOCK "gpu" LABELS inference)
set_tests_properties(test_gigachat_moe_708b_selfcheck PROPERTIES
    ENVIRONMENT "LSX_CPU_MOE=off;LSX_SELFCHECK_EXPECT_HASH=4c91393c68d0b3e8")
```

`LSX_CPU_MOE=off` is a *placement* selector, not a speed flag: the engine's
per-GPU policy still chooses every kernel, and the CLI speed-flag ban is untouched.
For the 48 models with no hybrid path it is a no-op.

### 5.4 A hybrid target exists exactly when a hybrid hash does

**Amended 2026-12-02 by measurement — the original rule was wrong.** The plan said
the hybrid target would leave the placement unpinned and thereby "assert that the
default really is hybrid". Measured on the Release tree, that predicate does not
hold for one of the two models:

| Ultra, `LSX_CPU_MOE` | `logits_hash` |
|---|---|
| `off` | `bd82916c6550a2df` |
| unset (automatic) | `bd82916c6550a2df` — **identical to device** |
| `all-cpu` | `83bb4ef566445aa4` |

The automatic policy put every expert on the GPU because Ultra's expert set fits
the device slots, so "hybrid backend on: mode auto" was true while the placement
was all-GPU. Gating the automatic policy would therefore grade whatever the box
happens to have room for — the "passed without engaging" failure `open-tasks §N7`
already records once. The hybrid target pins **`LSX_CPU_MOE=all-cpu`**: "hybrid"
in the record means "the host-expert path definitely ran", and only all-cpu
guarantees that regardless of residency.

When `logits_hash_hybrid` is present the generator emits a second target beside the
first, on the same binary (precedent: `test_perf_baseline_gigachat4_708b_cpu_moe`
against `test_perf_baseline_gigachat4_708b`):

```cmake
add_test(NAME test_gigachat_moe_708b_selfcheck_hybrid COMMAND test_gigachat_moe_708b_selfcheck)
set_tests_properties(test_gigachat_moe_708b_selfcheck_hybrid PROPERTIES
    ENVIRONMENT "LSX_CPU_MOE=all-cpu;LSX_SELFCHECK_PLACEMENT=hybrid;LSX_SELFCHECK_EXPECT_HASH=…")
```

`LSX_SELFCHECK_PLACEMENT=hybrid` lets the shared binary pick the hybrid case at
runtime (both targets run one executable, so a compile definition could not
differ).

### 5.5 The ctest gate reports a golden fallback

`test_parity_gate.cpp` stops discarding `profile_specific`. It logs the same
sentence the CLI logs, at the same level, before loading:

```
golden: tests/fixtures/fsi/gigachat4-708b-a41b.json (profile 'nvfp4',
        no profile-specific file: using the historical golden)
```

No behaviour change; the gate is neither passed nor failed by the fallback. The
point is that a reader of a ctest log can see which file graded the run.

### 5.6 The artifact store gets the reverse check

`test_model_suite_guard` gains: every `<artifact root>/<org>/<model>/<profile>`
directory that contains `artifact.fb` must correspond to a manifest profile row, and
vice versa for `status: built`. SKIPs when `LSX_ARTIFACT_ROOT` is unset, matching
`test_manifest_sync`'s honesty rule.

The three `int8-w8a16` trees must therefore gain rows (§6.3) — the guard is written
first and is expected red until they do.

### 5.7 The matrix's `framed` annotation becomes checkable

New `tools/check_selfcheck_matrix.py`, modelled on `tools/check_open_tasks.py`
(run by hand, deliberately **not** in the fast sweep — the repo's existing rule for
docs guards). It parses the matrix rows, compares the `framed` annotation against
each row's `selfcheck_frame_prompt`, and prints both directions:

- rows annotated `framed` whose manifest says `false` — **2 today** (708B, 37B);
- rows with `selfcheck_frame_prompt: true` and no annotation — **17 today**.

It reports; it does not rewrite. Rewriting means asserting that I re-measured which
probe produced each hash, and I did not: for 19 rows the annotation's provenance is
unknown. The tool prints the diff so the operator can decide whether the annotation
is wrong or the manifest field is.

## 6. Evidence that must be gathered

1. **GigaChat4-708B-A41B** — both hashes. Already measured 2026-12-02:
   `4c91393c68d0b3e8` (device, reproduced 3× bit-identical) and
   `aeeb7257e8016256` (hybrid, reproduced 3× bit-identical). No GPU time needed.
2. **Nemotron-3-Ultra-550B-A55B** — neither hash recorded. Needs two runs
   (device + hybrid), ~5–6 min each. Both already pass Paris; this only records the
   value. **Blocking:** the generator check (§5.2) fails until it exists.
3. **Three `int8-w8a16` trees** — manifest rows with `status: built`, the artifact
   digest from the existing tree, and that **profile's own**
   `gates.selfcheck = {"result": "debt", …}` until a golden is captured. No GPU time.
4. **DeepSeek-V4-Pro-0813** — `status: built`, a `selfcheck` pass dated 2026-12-01
   with no `logits_hash`, and **no artifact on disk** (all 14 artifact directories
   are enumerated in §5.6; it is not among them). **Decided 2026-12-02 by operator:
   exclude it and leave it as declared debt.** Its `gates.selfcheck` becomes
   `{"result": "debt", …}` whose reason preserves the historical pass and states
   that the 899 GB tree is no longer on this host, so no hash can be re-measured or
   enforced; `status: built` and the digest stay, because they record what was
   built. The hash is re-captured when the tree is restored.

## 7. What the builder is free to decide

- Whether the `int8-w8a16` rows reuse one shared profile-description helper or
  repeat three rows.
- Exact wording of the two log lines, provided each names the file, the profile and
  the fallback.
- Whether the matrix checker lives in one file with `--selftest` or delegates to a
  shared parser.
- Field order within the emitted `ENVIRONMENT` property.

## 7a. Where this fights the existing guards (found by reading the generator)

1. **`kind_of()` must not classify the hybrid target as a parity gate.** It answers
   `""` for `test_x_selfcheck_hybrid` (the suffix loop only matches `_fsi_selfcheck`
   / `_code_…` / `_det_…` / `_mcp_…`), which is what we want; the new target must
   therefore be declared under `stages.selfcheck` so `form` resolves to `selfcheck`,
   and the validation at `gen_model_manifest.py:765` will then look for
   `tests/test_selfcheck_driver.cpp` — which exists. No generator change is needed
   for the classification itself, but the plan must confirm it rather than assume it.
2. **`--diff-cmake` will report the new targets as absent from the baseline.** The
   fixture `tests/fixtures/ctest/2026-11-06-baseline.json` is a dated snapshot, and
   `open-tasks` already records that growth makes it exit 1 by design ("expected
   growth, not a regression"). The two new targets per hybrid model are exactly that
   class. The snapshot must **not** be re-captured (it is the only pre-migration
   record); the plan states the expected delta instead.
3. **The generator check in §5.2 fails at configure time**, which is the strongest
   place for it but also means the tree cannot configure until every backfill exists.
   All backfills therefore land in the same change as the check, not before it.
4. **`tests/test_model_suite_guard.cpp` does not currently have an "unclaimed
   target" rule** (`unclaimed` matched nothing in it) — the reverse check in §5.6 is
   new surface there, not a relaxation of an existing one.
5. The selfcheck emission branch (`gen_model_manifest.py:1155`) does **not** emit
   `ENVIRONMENT` today — only the perf and custom-command branches do. Adding it is
   a small change to that branch; `TestRow.env` already exists and is threaded
   through `_env_list`.

## 8. Cost

| item | cost |
|---|---|
| 708B selfcheck target | 349 s → 876 s (it now measures the placement its hash came from) |
| 708B hybrid target | +349 s |
| Ultra backfill | two runs, ~12 min GPU, once |
| fast sweep | unchanged (no docs guard in ctest) |
| GPU targets added | +1 (708B hybrid), +1 (Ultra hybrid) |

The 708B slowdown is the honest price of the hash meaning something. It is also
where the 1.73× win is *not* visible in the gate — the win is measured by the
`cpu-moe` perf row, which is exactly the split of concerns the repo already uses.

## 9. Definition of done

1. `ctest --preset linux-debug` green, including the new generator check and the
   store reverse check.
2. `test_gigachat_moe_708b_selfcheck` green **and** `..._selfcheck_hybrid` green on
   Release, each with the expected hash in its log.
3. `test_nemotron_moe_ultra_selfcheck` and its `_hybrid` twin green with recorded
   hashes.
4. `python3 tools/check_selfcheck_matrix.py --root .` runs and prints the 19-row
   divergence; its output is quoted in the PR/commit message rather than acted on.
5. The three `int8-w8a16` trees are in the registry and the store guard is green.
6. `docs/SELFCHECK_MATRIX.md` gains one paragraph stating that `logits_hash` is the
   device-only reference and where the hybrid hash lives.

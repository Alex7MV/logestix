# Instruments and guards — when a gate reports the wrong thing

### G1. `RESOURCE_LOCK "gpu"` does not serialise two ctest processes (2026-11-07)

**Status: CLOSED 2026-12-11 — a test-support OS lock now covers the cross-process case, and the configured-tree guard closes the parser blind spot. Historical evidence follows.**

Every GPU target carries `RESOURCE_LOCK "gpu"`, and `AGENTS.md` states the rule
"one GPU workload at a time". Both are true *inside one ctest invocation*: CTest
implements a resource lock as a scheduler constraint among the tests of a single
`ctest` run. Two concurrent `ctest` processes do not coordinate at all — there is
no lock file, so both schedules believe they own the GPU.

Measured on 2026-11-07: a background parity sweep (`glm_moe_flash`, `gigachat`,
`deepseek_v41`, `minimax_moe_flash`, `mistral`, `deepseek`) was holding
**30 272 MiB of 32 607** while a second ctest ran `test_granite_switch_*`. The
DET gate then failed on DET-03 with `deterministic=false`, `extracted=''` — an
inference error under allocation pressure, not a numeric divergence. Re-run with
the card otherwise idle, DET-03 passed (`deterministic=true`,
`extracted='BIT_ZERO'`).

The failure mode is worse than a red test: the reporter said
`deterministic=false`, which points at a numerics/instability bug, and the actual
cause was VRAM exhaustion in a *different process*. That half is fixed — the DET
reporter now prints `inference-error error='…'` when `Infer` returns not-ok,
instead of folding it into the determinism verdict
(`libs/lsxcommon/src/det_selfcheck.cpp`; FSI/CODE already carried the per-case
error, and the shared gate driver now attaches per-case verdicts to its assertion
too).

What is **not** fixed, and is a decision rather than a patch:

- A cross-process lock would have to be a file (`flock` on a path in
  `lsx_cache_dir()`), taken by every GPU target before it allocates. That is a
  real mechanism, but it also means a crashed test leaves a stale lock, and every
  target would need to opt in — worth doing only if unattended parallel runs
  become normal.
- The cheap alternative is the one now written into `AGENTS.md`: a GPU-labelled
  run starts only after `nvidia-smi --query-compute-apps` is empty. That needs no
  code and no lock lifecycle, and it is what the human operator already does.

Do not "fix" this by removing `RESOURCE_LOCK`: within one invocation it is
load-bearing (the perf sweep would otherwise run concurrently with the gates in
the same `ctest -j`).

**Fixed on the same day, and the numbers that forced it.** The lock was not
merely per-process, it was also mostly *absent*. `AGENTS.md` claimed "every perf
target takes `RESOURCE_LOCK "gpu"`"; the configured tree said otherwise:

| label | locked before | locked after | total |
|---|---|---|---|
| `inference` | 54 | **289** | 297 |
| `perf` | 8 | **37** | 44 |
| `convert` | 8 | 36 | 38 |
| `fast` | 10 | 10 | 140 |

`STAGE_LOCKS` in `tools/gen_model_manifest.py` was empty for every stage except
where the hand-written CMake happened to set a property, so 263 of 279
GPU-labelled targets ran unprotected. Every model stage allocates on the GPU
(convert quantises there, load uploads, model/kernels/selfcheck/fsi/code/det/perf
decode), so the table is now `"gpu"` for all nine stages, with one exception:
`fast` means host-only by definition and keeps the lock off — otherwise a
140-target fast sweep would serialise on a lock it never needed.

Reproducing the change against the pre-migration oracle:
`--diff-cmake` reports **292 differences, and every one of them is this field**
(284 `resource_lock: null -> "gpu"` plus the 8 new `granite-switch-4.1-8b`
targets that the 2026-11-06 snapshot predates). No label, timeout, skip code or
environment moved. That is the check that this was a targeted change and not a
registration drift.

The 17 hand-written GPU targets that were also unprotected are now locked too
(8 `perf`, 8 `inference`, 1 `convert`), so the configured tree reads:

| label | locked | total |
|---|---|---|
| `inference` | 297 | 297 |
| `perf` | 44 | 44 |
| `convert` | 37 | 38 |
| `fast` | 10 | 140 |

The one unlocked `convert` target is `test_arrow_tree_integrity`, allowlisted as
host-only **with a checkable reason** (0 occurrences of `cuda` in the file: it is
an mmap walk over the Arrow vault). The guard requires a reason for every
allowlist entry rather than a bare name, because "we think it is cheap" is how a
device call gets added later without anyone revisiting the exception.

**What the guard cannot see (open).** `test_ctest_labels_guard` parses literal
`set_tests_properties(<name> ...)` and `lsx_add_*_test(...)` calls. Names that
appear only inside a *group* list — `set_tests_properties(a b c PROPERTIES
LABELS inference)` — or inside a `foreach(qt ...)` registration are invisible to
that scan. That is exactly how the 8 `inference` targets above stayed both
unlabelled-by-the-scan and unlocked: they are registered through
`foreach(qt test_lsx_kernels)` / a group properties call. They are fixed, but the
*detection* still has the hole, and a new target added the same way would be
neither labelled nor locked with the guard's blessing. Closing it means reading
the configured tree (`ctest --show-only=json-v1`) or generating a lock-audit
manifest at configure time — a mechanism decision, not a patch.

### G2. A sibling model can be "covered" by a test that verifies its parent (2026-11-07)

**Status: CLOSED 2026-12-11 — the known G2a instance is split into one target per passport, and the source/env guard covers the mechanical cross-family borrowing class. Historical evidence follows.**

Found while ingesting `granite-switch-4.1-8b`, which is the first family member
added *after* its sibling in the manifest era. A `models/<org>/<model>.json` row claims
targets by name, and `test_model_suite_guard` checks that a claimed target
EXISTS — not that it tests the model that claims it. So a source with a
hard-coded model name can sit under two rows and verify only one of them, while
every guard stays green. That is the shape of the migration's own recurring
defect (a SKIP naming a neighbour), one level up.

Measured: 25 test sources are claimed by more than one manifest. Four contain a
literal `model_type` string:

| source | claimed by | verdict |
|---|---|---|
| `test_granite_switch_adapter_parity.cpp` | 30b, 8b | **was a defect** — fixed: parameterized via `LSX_GSW_MODEL`, with the 30B as the `#ifndef` default and a separate 8B target |
| `test_granite_switch_model.cpp` | 30b, 8b | **was a defect** — same fix (it also `dynamic_cast` to `GraniteSwitch41_30BModel`, which is how the 8B would have failed at runtime instead of at review) |
| `test_granite_switch_tokenizer_parity.cpp` | 30b, 8b | **was a defect** — same fix; the golden cases stay shared because the two tokenizers are md5-identical |
| `test_kimi_k3_constants.cpp` | kimi-k3, kimi-k3.1-pro | **open** — see below |

Also in the capture tools, which is worse because a golden carries the mistake
forward: `granite_switch_adapter_capture.py` and `granite_switch_tool_capture.py`
wrote `"model_type": "granite-switch-4.1-30b"` as a literal. Both now derive it
from the checkpoint directory (the same rule the C++ converter uses), and the
parity test rejects a golden whose `model_type` is not its own — so a
mis-attributed capture fails loudly instead of being compared as if it were
right.

#### G2a. `kimi-k3.1-pro` claims a target named after its sibling — name, not coverage

`kimi-k3.1-pro` lists `test_kimi_k3_constants` in its `model` stage. The name says
`k3`, and `test_kimi_k3_constants.cpp` does assert `kModelType == "kimi-k3"`, so
the first reading — recorded here earlier the same day — was "the Pro is covered by
its parent's test". **That reading was wrong**, and refuting it is cheap:

- `tests/CMakeLists.txt` compiles that binary from **two** sources,
  `test_kimi_k3_constants.cpp` *and* `test_kimi_pro_constants.cpp`;
- `--list-tests` shows 12 cases, six of them `kimi-k3.1-pro passport: …`
  (registry/format identity, text tower geometry, Lightning Indexer, derived
  scales, the DSA table = MLA table);
- all 12 pass (615 assertions), and the Pro cases assert
  `kModelType == "kimi-k3.1-pro"` / `kFormatTag == "logestix-kimi-k31-pro-nvfp4"`
  from `kimi_moe_pro_constants.h`.

So the coverage is real. What is genuinely wrong is the **name**: a target called
`test_kimi_k3_constants` sitting in the Pro's row is exactly the shape that made
three granite tests verify their parent, and the next reader will draw the same
wrong conclusion this entry did — from the name alone, without `--list-tests`.

**Not renamed here on purpose.** The honest split is one target per passport: the
k3 cases belong to `test_kimi_k3_constants.cpp`, the Pro cases to
`test_kimi_pro_constants.cpp`, each registered under its own model. That is a small
refactor touching both manifests, `tests/CMakeLists.txt` and the generated
fragment — mechanical, but it should be done deliberately rather than renamed into
a second false impression.

The lesson kept from this entry: **a target's name is not evidence about what it
asserts.** Check `--list-tests` and the source list before recording a coverage gap.

#### G2b. The guard, written — and why it checks only the vault env

`test_model_suite_guard` gained *"a shared test source cannot name a sibling as
itself"* plus a non-vacuity case (`the sibling-identity rule bites`). It builds
`source -> claiming models` from the generated registry (25 sources are claimed by
more than one manifest) and flags a source that names a sibling's **vault
environment variable**, or hard-codes a sibling as `cfg.model_type` /
`kModelType`. A literal is accepted when it is the default arm of an
`#ifndef`-guarded macro, i.e. the parameterised form a shared source is supposed to
use (`test_granite_switch_model.cpp`).

Two candidate signals were **rejected after measuring them**, and the reasons
matter for whoever extends this:

- **the `model_type` string**: a sibling test legitimately compares two passports —
  `test_granite_switch_prepare.cpp` asserts that the 8B passport *rejects* a 30B
  topology, so it names both on purpose;
- **the vault directory name**: the same string is a natural name for a test
  fixture directory. The first version of this guard flagged its own fixtures
  (`test_granite_switch_convert.cpp` builds `/tmp/…/granite-switch-4.1-8b`), which
  is how the signal was retired — a check that cannot tell identity from data
  produces false positives and gets ignored.

G2a is the case this guard deliberately does **not** catch: the target's *name*
is misleading while the assertions are correct. That is a naming discipline, not a
mechanical rule — the only mechanical check available would be "a source may only
assert its own `kModelType`", which would forbid the two-source binary that is
actually right.

### G8a. `mistral-small-4-119b` reads 95.9% / 96.3% of its recorded throughput (open)

The other half of the same run: re-measuring the committed tree eleven days later
gives 43.89-44.31 t/s (`perf`) and 47.99 t/s (`r3`) against references of 45.77 and
49.82 — stable to under 1% over six runs and across both modes, so a systematic
~4%, not noise. **Thermal and power throttling are ruled out by measurement**: a
cold-card (45 °C start) run and an immediately-following hot-card run give the same
verdict with 46/51 °C, 141-145 W mean against a 600 W cap, and the harness's own
DRAM oracle reads 99.4% (1524 vs 1533 GB/s). Nothing in `mistral_moe_*` or the
shared kernels changed since the reference was written. `granite-4.2-30b` shows the
same shape (96.7%); `phi-4` passes.

**The reference has deliberately NOT been re-seeded.** Two candidate causes, in the
order they should be chased:

1. **The reference is a ratcheted best-of sample.** The harness re-seeds on any
   improvement, so a recorded row is the best observed run, not a median, and the
   pass band is only 3%. This row replaced 45.04, and `r3` replaced 41.57 — a 20%
   jump on the same tree, which is itself evidence that this measurement is
   unstable. If that is the cause, the fix is in the harness's statistics (record a
   median of N, or widen the band for a family whose spread is measured), not in
   the model.
2. **The capacity oracle is disabled for this entry.** `expert_cache_slots` is
   present in 2 of 67 entries; `mistral-small-4-119b` is not one of them, so
   `baseline_slots` is 0 and `AttributeDegrade` cannot return `kCapacity` for the
   family most sensitive to it — 4 608 routed experts streamed through 1 398 device
   slots, with the capacity derived from ambient free VRAM at load time. Backfilling
   the field on a conforming run restores the oracle.

Do not re-seed until one of those is settled; a wrong re-seed would erase the only
evidence if the ~4% is real.

### G9. `test_gpu_perf`'"'"'s bandwidth-probe case is flaky under a PARALLEL fast
sweep (2026-11-10)

**Status: CLOSED 2026-11-29 — same instrument class as `I2`, fixed by the same
lock; the two "attribute the delta" alternatives are refuted by measurement (see
`I2`, section *Resolution* below, and the note at the end of this entry). Pre-existing, not caused
by any model branch** — reproduced with every `dory` target excluded from the run.

`tests/test_gpu_perf.cpp` case *"memory-bandwidth probe releases its device
buffers"* (added in `d56305d3`) asserts

```
free_before >= free_after        // after MeasureMemoryBandwidthGbs()
```

to prove the probe does not leak its 2 × 512 MiB working set. The assertion is a
*cross-process* comparison: `cudaMemGetInfo` reports the whole device, so any
other process that releases memory during the probe window makes `free_after`
larger than `free_before` and the case fails while proving nothing. Measured on
`linux-debug`, `-j 24`, three consecutive sweeps of the 140 non-dory fast
targets: **fail, pass, fail**. Isolated (5 consecutive single-process runs):
5/5 pass, and the underlying probe is fine — the failure message shows
`free before 29543 MiB, after 29843 MiB`, i.e. free memory went UP by 300 MiB.

Two candidate fixes, in order of preference:

1. **Assert the leak, not the delta.** The probe's contract is "no 512 MiB
   buffer survives". Measuring that needs the process's own held bytes, not the
   device's free bytes — e.g. `cudaDeviceGetLimit`/a pool snapshot, or a
   `cudaMemGetInfo` pair taken around alloc/free of a same-sized sentinel buffer
   inside the case. Attribute the slack to the sentinel, not to the world.
2. Give the case `RESOURCE_LOCK "gpu"` so it never shares the card with another
   target of the same ctest. This hides the cross-process window without making
   it measurable — and it costs a lock on a label that deliberately stays
   parallel (`test_ctest_labels_guard` exempts `fast` for exactly that reason),
   so it would just move the problem to whatever runs next.

Do not "fix" it by widening `kSlack`: 300 MiB of foreign churn would still fail,
and a slack large enough to absorb it also hides the 1 GiB leak the case exists
to catch.

#### Closed 2026-11-29

Option 1 (assert the leak, not the delta) is **not implementable** on this tree,
measured rather than assumed: the device default pool reports `reserved=0
used=0` across a 64 MiB `cudaMalloc`/free and a failing 1 PiB `cudaMalloc`, so
there is no process-local byte counter for plain `cudaMalloc`; and a sentinel
alloc/free inside the case does not absorb foreign churn — with a 64 MiB sentinel
held and an unrelated 512 MiB allocation made between samples, the delta reads
`64 MiB, 512 MiB`. Both variants therefore fail at exactly the thing they were
chosen for.

Option 2 (the lock) was rejected above on two grounds, and both are now measured
false for **this** case: the cost is zero (`47.5 s → 47.3 s` on a 199-target
sweep with the lock added), and "it just moves the problem to whatever runs
next" is prevented structurally — `test_ctest_labels_guard` now fails any target
that calls `cudaMemGetInfo` without the lock, so the next such test cannot be
registered unlocked at all. Three consecutive sweeps are 199/199 green.

What the lock does *not* fix is two concurrent ctest invocations sharing the card
(`G1`); that stays an operator rule, as it is for every other GPU gate.

### I1. The CODE gate's regex anchor is order-sensitive (2026-11-22)

**Status: CLOSED 2026-12-11 — extraction and comparison now canonicalize safe character classes as sets, with a full-corpus regression. Historical evidence follows.**

`deepseek-v4.1-flash-1017` CODE-TEST-03 asks for a PCRE pattern and the model
answers `\b[A-F0-9]{4}\b`; the prompt's Expected Template is
`\b[0-9A-F]{4}\b`. Those are the *same expression* — the member order inside a
character class carries no meaning — but `ExtractRegex`
(`libs/lsxcommon/src/code_selfcheck.cpp`) locates its answer by the **literal
anchor** `[0-9A-F]`, finds nothing, and returns an empty string, which the gate
reports as `passed=false extracted=''`. Measured 2026-11-22 on the AOCC Release
tree: CODE 2/3 for that row (01 and 02 pass), while its parent
`deepseek-v4.1-flash` fails CODE-03 differently (the anchor matches and the
model appends a stray `?`), so the two rows look alike for unrelated reasons.

Why it is not fixed here: the anchor is the *shared* extractor for all 43 rows,
and making it canonical (normalize a bracketed class by sorting its members, or
match the anchor as a set rather than a substring) changes what every row is
measured against. That needs its own commit, a re-run of `ctest -L inference -R
"_code_selfcheck"` across the corpus, and a diff of the verdict grid — not a
side effect of ingesting one model, and not something to smuggle in under a
model row. Until then the row records its measured verdict (2/3) with this
mechanism, which is the honest form: a red that names its cause beats a green
that hides one.

The one thing not to do is to loosen the *comparison* (accept any textual
near-miss): the extractor is deliberately a form check, and FSI-02 on the Pro row
— a genuinely wrong symbolic form that a tolerant comparator would accept — is
the case it exists for.

### I2. Global-`cudaMemGetInfo` leak probes are red inside a parallel sweep (2026-11-22)

**Status: CLOSED 2026-11-29 — fixed by the lock, with both "attribute the delta"
alternatives refuted by measurement (see *Resolution* at the end).**

Three `fast` targets assert a leak by comparing the **device-wide** free-VRAM
figures taken around their own alloc/free:

| target | assertion |
|---|---|
| `test_gpu_perf` (bandwidth probe) | free-before minus free-after, bounded |
| `test_deepseek_moe_loader` | "a failed second load leaks nothing": `delta < 64 KiB` |
| `test_deepseek_moe_pro_loader` | the same check |

Measured 2026-11-22 during ingestion verification of
`deepseek-v4.1-flash-1017`: consecutive `ctest --preset linux-debug -j 24` runs
of an unchanged tree reported **green / `test_gpu_perf` only / all three**, and
every one of them passes in isolation (`-j 1` or `-R '^name$'`). The card was
otherwise idle — one process was measured against another's allocator churn,
which is exactly what `G9` describes for the perf probe.

Why it matters more than a flake: a reader sees "loader leak" in a red test
name, and the actual cause is a neighbour process. It also means a real 128 KiB
leak would be indistinguishable from this noise whenever the sweep is busy.

The fix direction is the one `G9` already argues for: attribute the delta to the
process (a pool snapshot, or an alloc/free of a same-sized sentinel *inside* the
case, so the slack belongs to the sentinel). Widening `kSlack` is explicitly not
the answer.

#### Resolution (2026-11-29)

**Root cause, in the generator rather than in any test.** `Target::_target`
(`tools/gen_model_manifest.py`) strips the resource lock whenever a row is
relabelled `fast`:

```python
if label == "fast" and "resource_lock" not in ov:
    lock = ""          # host-only: see the note above
```

The assumption is "`fast` ⇒ host-only". It is false for these three: they are
GPU targets whose *label* was changed to fit the fast sweep, so they lost the
lock and then ran beside the heavyweight locked loaders — whose model uploads are
hundreds of MiB per test. `test_ctest_labels_guard` already states the correct
policy ("a target that allocates on the GPU must hold the lock; the opposite
direction was tried and is wrong — six model loaders are `fast` AND locked").

**Both "attribute the delta" alternatives are not implementable here**, measured
2026-11-29 on this box:

| alternative | measurement | verdict |
|---|---|---|
| pool snapshot (`cudaMemPoolAttrReservedMemCurrent` on the device default pool) | `cudaMalloc` 64 MiB, then free, then a deliberately failing 1 PiB `cudaMalloc`: `reserved=0 used=0` throughout | **refuted** — plain `cudaMalloc` does not draw from the default pool, so there is no process-local byte counter to read |
| a same-sized sentinel alloc/free *inside* the case | sentinel 64 MiB, then an unrelated 512 MiB allocation, then sample again: the delta reads `sentinel 64 MiB, foreign 512 MiB` | **refuted** — a sentinel does not absorb foreign churn; the neighbour's bytes still land in the window |

**Fix.** `RESOURCE_LOCK "gpu"` on the three targets, declared through the manifest
override (the pattern the six loaders already use) and, for `test_gpu_perf`, in
its hand-written registration. Plus a **structural guard** so the class cannot
come back by relabelling: `ctest labels guard: global-VRAM probes declare
RESOURCE_LOCK` (in `test_ctest_labels_guard`) scans every registered target's
source — comments and literals stripped, so the rule does not flag its own prose —
and fails any target that *calls* `cudaMemGetInfo` without the lock. It was red on
exactly the three victims (`test_deepseek_moe_loader`,
`test_deepseek_moe_pro_loader`, `test_gpu_perf`) and green after.

**Measured after.** Three consecutive `ctest --preset linux-debug -j 24` sweeps:
**199/199 green, 0 failed** each (before: red in every sweep run that day, varying
which of the three). Sweep wall time **47.5 s → 47.2–47.4 s**, i.e. the lock costs
nothing — the three targets are short and were never on the critical path, which
is the empirical answer to `G9`'s "it costs a lock on a label that stays parallel"
objection.

**Residual risk, stated rather than hidden.** The lock is per ctest *process*
(`G1`): two concurrent sweeps still share the card, so this class is only closed
for the single-invocation case — which is the one the entry reported, and the one
`AGENTS.md` already forbids running twice.

**Residual class found 2026-12-10: the lock does not exclude unlocked indirect
allocators.** `RESOURCE_LOCK` only serialises tests that also declare it. A `fast`
test can allocate through `lsxcommon` without spelling `cudaMalloc` in its own
TU, so `CheckAllocatorsHoldLock` cannot see it, and it runs concurrently with the
locked probe. `test_deepseek_moe_pro_loader` reproduced this under
`ctest -L fast -j 24` (13 238 272-byte delta against a 65 536-byte bound, twice)
while holding `RESOURCE_LOCK "gpu"`. Its A3.3 case now also carries
`RUN_SERIAL TRUE` in `tests/CMakeLists.txt`, which CTest enforces against every
other test in the invocation — the lock alone does not cover this case. The same
treatment is available to any other global-VRAM probe that shows the symptom.

### I5. The DET/FSI extractors resolve a reasoning model's *preamble*, not its answer (2026-11-27)

**Status: CLOSED 2026-12-11 — DET uses a clean trailing answer line (including degenerate repeated runs), FSI joins continuation lines, and every committed raw golden is re-extracted by `test_extractor_corpus`. This was the first `I3` entry; it was renumbered to remove the duplicate-I3 collision with artifact identity. Historical evidence follows.**

`gigachat4-708b-a41b` DET-TEST-03 asks for the token `BIT_ZERO` and the model's
raw text says `BIT_ZERO` as its final line — but `ExtractToken`
(`libs/lsxcommon/src/det_selfcheck.cpp`) returns the **first** 2+ character
uppercase token that is not part of a word, and the model's own reasoning
preamble paraphrases the prompt ("*Context: **DET**-Validation-Core-03 // …*"),
so the gate extracts `DET` and reports a red. `CutPromptEcho` is supposed to
remove that echo first, but it searches for the prompt body's first 32 bytes
**verbatim**; a model that paraphrases instead of echoing (this one writes
`Context:` bullets) leaves it nothing to cut. Measured 2026-11-27 on the AOCC
Release tree: DET 2/3, and the failing case is `deterministic=true` (3 repeats),
so this is not sampling noise.

The same row's FSI-TEST-01 is red for a sibling reason: `ExtractFsiFormula`
selects **one line** (`SelectAnswerLine`) and the model rendered
`PV=CF*(1-exp(-r*n))/(1-exp(-r))` as two lines. The answer is arithmetically
identical to the golden and passes on the next process run, which is what makes
it flaky rather than wrong.

`R21` (`docs/open-tasks/live/models/tml-d24-varloop-research.md`) filed the same
DET-03 shape on 2026-11-22 and closed it as "the extractor resolves the prompt
echo, identically on the source and the engine". This entry exists because the
class now has a second, independent victim and a *second* mechanism (paraphrase
instead of echo; a wrapped expression instead of a wrong one).

Fix direction, in order of blast radius: (a) `CutPromptEcho` should cut on a
token-level overlap rather than 32 verbatim bytes; (b) `ExtractToken` should
accept a *trailing* answer line when the reasoning preamble is present
(`</think>` / `[COT_END]`, or a `Final …:` label); (c) `ExtractFsiFormula`
should join a trailing `*`, `+`, `/`, `-` or `=` continuation line. None of the
three is safe to land inside a single model ingestion: all three are shared by
every row, so each needs its own before/after sweep over the 43 manifests.

### I3. A manifest's artifact digest can silently stop matching the tree (2026-11-29)

**Mechanism CLOSED 2026-12-11; the gemma-4-12b-it legacy drift is now CLOSED too (its gates were re-run against the present tree and the digest refreshed). Only the target-board-blocked qwen3.5-9b int8 declaration remains.**
`check_store_rows` verifies every present built profile's `artifact.fb`
SHA-256 and byte length. A mismatch is a `FAIL` of kind `artifact_identity`,
whose waiver key contains the measured actual fingerprint, so a new
re-conversion cannot inherit an old waiver and a corrected tree makes the
waiver stale. `tools/test_artifact_identity.py` pins all three directions
(mismatch, changed fingerprint, fixed path); `store_check_selftest` covers the
same contract plus waiver parsing.

The Mellum2 byte count was a pure metadata error (its digest already matched)
and is corrected in the manifest. Two pre-existing mismatches remain declared
in `tools/store_drift.json` rather than hidden by editing digests without
evidence: `Qwen/Qwen3.5-9B/int8-w8a16` and `google/gemma-4-12B-it/nvfp4`.
Their owners must re-run the relevant gates and refresh
`artifact.{sha256,bytes}` before deleting the waiver.

`nvidia/Cosmos3-Edge/bf16` was the third declaration and is **closed
2026-12-11**. Re-running its SelfCheck on the present tree first exposed a real
loader regression: `AppendStoredPlaneJobs` had switched Cosmos BF16 planes from
the family's required BF16→FP16 conversion to a raw `kBF16` upload, so the
model emitted newlines. The loader now uses the shared appender only for int8
and keeps the BF16 path for the 16-bit profile (`test_cosmos_dense_loader`
asserts all four layer dtypes plus the two edges). With that fix the tree passes
SelfCheck ×3 bit-exact on the RTX 5090 at `4ad91a97d085dfd9`; the manifest now
records its measured identity (`98ab03566cdc…`, 4408 bytes, tree 3 916 596 527
bytes) and the waiver is removed. The sm_87 gate remains the original
`5a15463afa4eef20` evidence, not this host's hash.

`--check-store` on this host exits 0 with the two remaining identity
declarations printed as `WAIVED`.

The original investigation follows.

`models/<org>/<model>.json` records
`profiles.<name>.artifact.{sha256,bytes,tree_bytes,planes}` for every `built`
profile, and several gates plus the model report quote it as *the* identity of
the tree those verdicts were measured on.
Nothing checks it against the store, so a re-conversion that leaves the manifest
untouched makes the record describe bytes that no longer exist.

Found while re-converting `mellum2-12b-a2.5b-thinking` twice: the recorded
`sha256` still described the pre-residual-plane tree — **same size (243 704 B),
different content** — which is the shape that makes the failure invisible
(`bytes` matching is not evidence).

A full sweep of the store on 2026-11-29 (`built` profiles across 50 manifests)
finds **one mismatch and one missing artifact**:

| row | profile | on-disk `sha256` | manifest `sha256` | bytes |
|---|---|---|---|---|
| `gemma-4-12b-it` | `nvfp4` | `30a65bea7bbf…` | `304a2760d4bc…` | 7 024 (both) |

| row | profile | declared | store |
|---|---|---|---|
| `cosmos-edge` | `bf16` | `built`, `sha256 abbcdd39…`, `tree_bytes 3 916 604 691`, **`selfcheck: pass` ×3 recorded 2026-11-29** | `nvidia/Cosmos3-Edge/bf16` **does not exist** |

`cosmos-edge` is the sharper form of the same defect: not a stale digest but a
verdict with **no tree behind it on this machine at all**. Confirmed by the
operator (2026-11-29): the model was ingested on a DIFFERENT computer, so the
3.65 GiB artifact lives in that box's store and never travelled here — only code
and docs were pushed. The recorded SelfCheck pass is therefore truthful but
**unreproducible from this tree's default roots**: the matrix cell reads as
measured while nothing on this box can re-derive it. The row is otherwise honest
(FSI/CODE/DET are declared `golden_debt`), so this is an artifact-availability
gap, not a false claim. Closing it means either copying
`nvidia/Cosmos3-Edge/bf16` into this box's store (then re-running the five gates
here), or marking the profile's gates as measured-elsewhere in the row so no
reader assumes they can be replayed locally. It is also the case that makes I3's
guard non-trivial: "artifact absent" must be reported as *unverifiable*, never as
a mismatch, or every machine would red the rows whose trees live elsewhere.

The artifact's mtime and the manifest's last commit are the same day
(2026-11-28, `426f0f9c`), so the tree was re-converted after the manifest was
written. Its gate results are therefore **unverified against the bytes now on
disk** — the gemma row's owner has to re-run its five gates and then refresh the
digest, in that order. Deliberately not "fixed" here: rewriting another family's
digest would hide exactly the signal this entry exists to raise.

Fix direction: make `tools/gen_model_manifest.py` verify a `built` profile
against the store **when the store is reachable** (`LSX_ARTIFACT_ROOT` set and the
`store` directory present; absent store = the row is unverifiable, not wrong) and
fail with both digests. It is not landed as fatal yet because it would go red on
the gemma row above — a row whose verdicts nobody has re-measured — and a guard
that is red on arrival gets disabled rather than obeyed. Sequence: re-verify
gemma's gates, refresh its digest, then land the check.

### G10. A perf target reported `Passed` for a model that was not on disk (2026-12-03)

`RunPerfModel` opened with
```cpp
if (!fs::exists(ModelDir(m) / "model.index.json", ec))
    return;                       // <- the case exits as SUCCEED
CooldownBetweenTargets();
```
whose own comment said "an absent vault SKIPs immediately". It did not skip:
`return` leaves the Catch2 case as a success, so `ctest -R
test_perf_baseline_qwen3_5_9b` printed

```
1/1 Test #586: test_perf_baseline_qwen3_5_9b ....   Passed    0.02 sec
```

for a target that measured nothing. The later `MeasureModel()` does SKIP
(`SKIP_RETURN_CODE 4` + `vault model missing: …`), so the early path was the only
one that could lie — and it is precisely the path taken while an artifact is
being built, i.e. exactly when a reader has no other evidence.

Measured on a Jetson Orin NX (sm_87) on 2026-12-03 while this model's artifact
store was still empty. **Fixed** in the same commit: the early exit SKIPs with
the resolved directory, so the two paths agree and ctest reports "Skipped".
Related class: `G7` (a target SKIPping on a path it never had) and the
`AGENTS.md` rule "a gate that SKIPs is not a pass" — this was worse than a SKIP,
because it reported a PASS.

### I4. The store check's verdicts are honest, but nothing gates the registry's own gaps (2026-12-03)

**Status: the four mechanisms are CLOSED 2026-12-11. The remaining declarations are real missing/partial downloads, not ungated registry behavior; see the closure table below.**

`tools/gen_model_manifest.py --check-store` now separates contradictions (FAIL)
from absences (WARN/EMPTY), so it no longer reports green for a row whose tree is
gone. Measured on this host 2026-12-03 with both roots set:

```
FAIL Amazon-FMR/Ergo/nvfp4
FAIL Amazon-FMR/Ergo (source)
FAIL JetBrains/Mellum2.1-12B-A2.5B-Instruct (source)
FAIL baidu/ERNIE-5.5-Flash-Base-BF16 (source)
WARN deepseek-ai/DeepSeek-V4-Pro-0813/nvfp4 (reclaimed)
EMPTY 9 rows (minimax-m3, flint, mimo-v2.6-flash-rl, ling, mistral-large-4-1t,
      kimi-k3, beam, step-5-preview, glm-5.2)
```

Those four were **declared** in `tools/store_drift.json` at the time (the listing
above is the dated measurement, left as evidence); the ERNIE download was evicted
on 2026-12-05 by operator decision — `§W` closed, its waiver removed, 534 GB
reclaimed — so three remain declared today. The guard is green
while printing them as `WAIVED` on every run; fixing one (landing the Ergo row,
manifesting or deleting a download) makes its declaration **stale**, which is a
FAIL, so the entry is forced out rather than left behind. `built_with_nothing` is
deliberately NOT waivable: that verdict says a row claims a tree that does not
exist, which is a defect in the registry, not an undecided download. A waiver for
a path this host does not hold at all is only a `NOTE` (absence from one store is
not evidence of a fix), which is what keeps a clean CI checkout green.

Four further gaps have no gate at all and are recorded here so they cannot rot
silently:

1. **10 rows declare no `source_class`** (`minimax-m3`, `flint`,
   `mimo-v2.6-flash-rl`, `ling`, `mistral-large-4-1t`, `mistral-small-4-119b`,
   `kimi-k3`, `beam`, `step-5-preview`, `glm-5.2`). For 9 of them the source
   directory holds neither `config.json` nor weights, so there is nothing to
   measure; `mistral-small-4-119b`'s store dir is a **66 GB partial download with
   13 `consolidated-*-of-13` shards and no `config.json` or index**, which no
   converter can ever read. `--verify-source-classes` prints
   `ok=40 undeclared=10` and exits 0, and `test_manifest_source_class_guard`
   SKIPs without a mounted vault, so this count can grow with no signal.
   **Next step:** a `slow`-labelled check that fails when the undeclared set
   grows (a dated baseline), and a decision on the mistral partial.
2. **`--check-store` requires an artifact store to be configured at all**; a CI
   job without one exits 4 and is invisible in the summary. `--check-store-source`
   exists for that case but nothing runs it.
3. **A re-conversion makes `artifact.bytes`/`tree_bytes` stale** and nothing
   re-checks them — that is `I3` (second entry), still open. The preflight now
   prefers the tree sitting at the target over the recorded figure for exactly
   this reason, so the *size* gate degrades gracefully, but the registry number
   itself is still unverified.
4. **`test_manifest_store_guard` needs both roots** and SKIPs when either is
   missing (`SKIP_RETURN_CODE 4`), so on a clean checkout the store rules are
   unproven by ctest — `--store-self-test` covers the logic, not the data.

### G11. The host routed-expert thread count is capped at 64 on a bandwidth argument that was never measured on *these* reads (2026-12-06)

**Status: CLOSED 2026-12-11 — the cap is removed and the shipped policy is
physical cores, with the regression measured on the same binary.**

**Resolution.** The sequential-probe-derived `kHybridMaxThreads = 64` and the
`kHostStreamGbs / kPerThreadStreamGbs` term are gone. `HybridThreadTarget`
now clamps physical cores to the pool's hard safety ceiling (256) and ignores
an uncalibrated bandwidth argument; `test_cpu_moe_hybrid_threads` pins the
core-count policy. `hybrid_policy.{h,cpp}` centralises auto vs explicit
placement (`test_cpu_moe_hybrid_threads` also carries those cases), and the
GigaChat pipeline/cache now share it. The model-level `auto_host_experts` hook
exists for a measured veto and is left `true` here.

The old O2 premise did not survive the same-binary re-measurement. On the
RTX 5090, AOCC release tree, canonical 2048-token protocol, after the change:

| placement | t/s | evidence |
|---|---|---|
| device (`LSX_CPU_MOE=off`) | **9.6** | direct `lsxbenchmark` |
| automatic host split (`LSX_CPU_MOE=`) | **11.6** | direct `lsxbenchmark`; perf row re-seeded to **11.61** twice |
| explicit all-cpu (`LSX_CPU_MOE=all-cpu`) | **11.0** | `test_perf_baseline` protocol |

Thus the 5.69/4.79 t/s host rows belonged to the 64-thread cap; removing it
made the automatic host split the fastest placement, so Omni must not veto it.
The auto gate is `test_gigachat_moe_omni_selfcheck_auto`
(`e8fa6d8fe13eab1e`), and the all-cpu gate is
`test_gigachat_moe_omni_selfcheck_hybrid` (`8e50e5f37497150e`). A future
startup probe for a real gathered-read knee remains an optimization, not a
shipped constant.

`libs/lsxcommon/src/exec_dispatch.cpp` used to size the hybrid pool as
`cpu::PhysicalCoreCount()` — 80 on this workstation. The pool is bandwidth-bound
rather than core-bound (every participant streams NVFP4 expert planes out of host
RAM), so it is now
`cpu::HybridThreadTarget(cores, host_stream_gbs)` =
`min(cores, kHybridMaxThreads=64, host_stream_gbs / kPerThreadStreamGbs)`, with
`kPerThreadStreamGbs = kHostStreamGbs / kHybridMaxThreads` = `210.0 / 64` derived
from the measurement rather than chosen (commit `9be22e83`, pinned by
`tests/test_cpu_moe_hybrid_threads.cpp` and a pin in `test_exec_dispatch`).

**The number the cap rests on.** 210 GB/s at 64 threads, measured by a host-only
probe over a real `layer_10` expert directory of the 708B member
(`models/gigachat4-708b-a41b`, §G6). That probe read the expert files
*sequentially*; the 708B's shipped host layer then reached 108 GB/s effective at
80 threads, i.e. 51 % of that ceiling.

**Why it is open.** The first model to run under the cap lost throughput rather
than gaining it. `GigaChat3.5-Omni-432B-A28B`, host placement, canonical
2048-token protocol, AOCC Release, card idle:

| pool | t/s | note |
|---|---|---|
| 80 threads (pre-`9be22e83` reference) | **5.69** | `perf_baseline` row seeded 2026-12-06 |
| 64 threads (shipped policy) | **4.82** | 84.7 % of the row — `DEGRADED`, not within tolerance |

So on *gathered* expert reads (top-8 of 256 experts per layer, 7168→2048→7168) the
knee is not at 64, or the knee is a property of the probe's access pattern rather
than of the bus. Two readings are still possible and this entry exists because
the tree cannot yet tell them apart:

1. **The cap is a real policy cost on this model** (gathered reads want more
   outstanding requests than 64 threads issue), in which case the cap must be
   per-access-pattern, not a single global constant.
2. **The 5.69 reference was measured under a different thermal/power state**, in
   which case the cap is innocent and the row's re-seed is the whole fix.

**Research plan (the debt).**

1. Sweep the pool at 16 / 32 / 48 / 64 / 80 / 96 threads on this model's host
   placement, canonical protocol, one GPU workload at a time, ≥2 repeats per
   point, recording t/s *and* the `[cpu-moe]` instrument line's `cpu_gbps` /
   `barrier_ms` / `wait_ms`. The bandwidth term is the interesting one: if
   `cpu_gbps` flattens at 64 while t/s drops, the loss is not bandwidth.
2. Repeat the same sweep on the 708B, whose 80-thread effective rate is the
   number 210 GB/s was extrapolated from. A knee that sits at 64 there and above
   64 here means the constant is model-dependent and must move behind the
   placement policy.
3. Replace `kHostStreamGbs = 210.0` with a startup probe (multi-threaded,
   same access pattern as the expert reads — `pread` into a scratch buffer, not
   `memcpy` of one big block) so the formula has a measured input on any host
   instead of a constant calibrated on one. `MeasureMemoryBandwidthGbs` is the
   *device* probe and is not reusable for this.
4. Only then decide whether `kHybridMaxThreads` stays a global constant, becomes a
   per-model value, or disappears in favour of the probe's answer alone.

**Cost if wrong, today.** The tree ships a 15 % host-placement regression on one
model (`O2`/`O5` in `open-tasks/live/models/gigachat3.5-omni-432b-a28b.md`) and an
unverified 64-thread assumption for every other hybrid row. Nothing about
correctness or bit-exactness moves with the thread count on the *device*
placement, which is the canonical row for every model in this tree.


## 2026-12-11 closure pass — mechanisms that are now guarded

The table is the index. Each row names the mechanism that is closed and the
proof that runs on this host. A row whose remaining subject is real data or
hardware (Qwen int8, G8a, absent source checkpoints) is not papered over.

| id | closed mechanism | proof on this host |
|---|---|---|
| `G1` | every GPU-locked ctest now also runs under a process-lifetime OS file lock (`flock` / `LockFileEx`) in `tests/support/gpu_test_lock.cpp`, so a second ctest invocation waits instead of sharing the card. The lock is requested by CTest's own configured `RESOURCE_LOCK` property, not by a CMake source scan. | `test_gpu_test_lock` starts a real second process and proves it cannot enter `main` while the parent holds the lock; `test_ctest_build_rules` reads `ctest --show-only=json-v1` and audits all 644 GPU-locked tests for `LSX_GPU_TEST_LOCK=1` plus every GPU label for its lock. Both are fast targets. |
| `G2`/`G2a` | `test_kimi_k3_constants` and `test_kimi_pro_constants` are now separate targets/sources, each claimed by its own model; the cross-family source/env rule in `test_model_suite_guard` remains the mechanical guard for the borrowable-source class. | `test_kimi_k3_constants` 263 assertions/7 cases and `test_kimi_pro_constants` 352/5, plus `test_model_suite_guard` and `test_manifest_sync`. |
| `I1` | regex extraction canonicalizes safe character-class member order, and the harness compares canonical regex shapes, not textual near-misses. | `test_code_selfcheck` includes `\b[A-F0-9]{4}\b` vs `[0-9A-F]` and a different-class negative; `test_extractor_corpus` re-extracts all 132 CODE goldens (75 non-empty raws) with no verdict drift. |
| `I5` (formerly the extractor `I3`) | DET prefers a trailing clean answer line and understands separator-free repeated runs; FSI joins a line ending in an arithmetic/comparison operator to its continuation; both remain conservative when no trailing candidate is grounded in the earlier text. | `test_det_selfcheck`, `test_fsi_selfcheck`; `test_extractor_corpus` re-extracts 132 DET goldens (63 non-empty raws) and 131 FSI goldens (116 non-empty raws), including the TML-d24 degenerate repeats and the four source-answer CRITICAL/CATASTROPHIC divergences, which are asserted separately rather than hidden. |
| `I2` residual | every source that calls `cudaMemGetInfo` is now `RUN_SERIAL`, so an unlocked `fast` test allocating through `lsxcommon` cannot move its delta; the cross-process lock covers the other ctest invocation. The guard scans the source and the configured RUN_SERIAL set. | `test_ctest_labels_guard` (80 assertions/22 cases) and `ctest --show-only` shows RUN_SERIAL on all 11 global-VRAM probes. |
| `I3` identity (gemma) | the present gemma tree's evidence was re-run before refreshing its identity, not papered over. SelfCheck ×3 `31d7a1672d89ccdc`, CODE 3/3, DET 3/3, MCP 3/3, FSI 2/3 (FSI-02 unchanged); `artifact.fb` is now `30a65bea…`, 7024 bytes. | `test_gemma_dense_12b_*` on the release tree, then `--check-store` reports only the Qwen waiver. |
| `I4` source-class gap | `tools/source_class_baseline.json` is an exact two-direction baseline: a new undeclared row fails on clean CI and declaring a baselined row makes the entry stale. A mounted `config.json` also makes an undeclared row a failure under `--verify-source-classes`. | `test_manifest_source_class_baseline`, `test_source_class_baseline_selftest` (six mutation cases), and `test_manifest_source_class_guard` with the source root mounted: `ok=45 undeclared=10 undeclared_with_config=0 mismatched=0`. |
| `I4` CI/source-only gap | the source half and the baseline now have their own fast targets (`test_manifest_store_source_guard`, `test_manifest_source_class_baseline`), so a store-less CI job runs everything that can be decided there and SKIPs only what it cannot see. | `test_manifest_store_source_guard` exits 0 with the source store mounted; `test_source_class_baseline_selftest`; the configured fast sweep includes both. |
| `I4` tree-size gap | `--check-store` now stats every file in a present built tree and compares `tree_bytes`; a changed size is an `artifact_tree` contradiction with a fingerprint-scoped waiver path, independent of the artifact.fb digest. Qwen and gemma tree sizes were measured, not inferred. | `test_artifact_identity` (tree drift and waiver re-scope), `test_manifest_store_guard_selftest` 33/33, and `--check-store` on the real store: zero unwaived tree mismatches. |
| `I3` Ergo declaration | Ergo's mounted config identifies `ergo` / `ErgoForCausalLM`, so its previously undeclared row is now a verified declaration rather than baseline debt. | source-class baseline says `undeclared=10 baseline=10 new=0 stale=0`. |

### What remains open, and why it was not forced

- `G8a` is a real measurement question and both affected artifacts are absent
  on this host (`mistral-small-4-119b` and `granite-4.2-30b` are `not-built`;
  the Mistral source is a 66 GB partial with no `config.json`). No conforming
  run can be made, so the references were NOT re-seeded and the Mistral
  `expert_cache_slots` field was NOT backfilled from prose. The fix is a
  conforming run, which will also supply the capacity value the oracle needs.
- Qwen3.5-9B int8 artifact identity remains target-board blocked.
  Re-verification on the sm_87 tree is required before its fingerprint-scoped
  waiver can be removed. The tree byte count was measured and refreshed, but
  the gate verdicts must not move to the 5090.
- The ten `source_class` baseline rows and the two source waivers are real
  absent/partial downloads. The guard now prevents the set from growing
  silently; inventing declarations without `config.json` would be exactly the
  fabrication the gate exists to catch.

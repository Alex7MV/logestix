# Ingestion preflight, fail-fast ordering and cheap verification (design)

Date: 2026-12-03. Status: awaiting operator approval.
Branch: `feat/ingest-preflight`.

## 1. What prompted this

An audit of the ingestion path (Model Ingestion Protocol stages 0–9) found that
starting a conversion has **no mandatory precondition**: the operator can begin
a 500 GB run and only then discover that the checkpoint is the wrong class, the
tokenizer is absent, a shard never downloaded, or the artifact directory cannot
hold the output. The same audit found that even a *successful* conversion does
strictly more I/O than it needs: on Amazon-FMR/Ergo (584 GiB source, 586 GB
artifact, 12 m 27 s wall) the tree is read **three times** — once by a
pre-write integrity pass over every tensor, once by the conversion loop that
reads the same bytes again, and once by the post-conversion digest scan.

Everything below is measured on this host, not inferred.

### 1.1 The gate that does not exist

| fact | measurement |
|---|---|
| converters that read `config.json:architectures` | **0 of 47** |
| converters that read `config.json:model_type` as a class check | 8 of 47 |
| `lsxforge` flags for "check only": `--dry-run`, `--check`, `--plan`, `doctor` | none exist |
| the only early protection before dispatch | `ProfileRefusal` (codec profile vs pipeline) and `PreflightDisk` |
| `PreflightDisk`'s estimate | a constant `8 GiB` (`apps/lsxforge/src/main.cpp:453`) |

Real artifacts on the store: Ergo 586 GB, GigaChat4-708B 374 GB,
Nemotron-Ultra 292 GB. A check with an 8 GiB constant cannot refuse any of
them.

### 1.2 Silent no-ops

`ResolvePipeline` builds `any_action` from a hand-written list
(`apps/lsxforge/src/cli.cpp:12-29`) that **omits seven flags** that exist and
are wired to converters: `mellum`, `xing`, `mistral`, `mistral_large4`,
`nemotron_ultra`, `hy4_flash`, `granite_switch`. Measured against
`build/linux-debug/apps/lsxforge/lsxforge` on 2026-12-03 — `gigachat4_708b` is
**not** one of them: it is in the expression already and exits 2:

```
lsxforge --mellum   (no --input)  -> EXIT=0, no output
lsxforge --xing     (no --input)  -> EXIT=0, no output
lsxforge --glm      (no --input)  -> EXIT=2, "--input is required ..."
lsxforge --gigachat4_708b (no --input) -> EXIT=2, "--input is required ..."
```

A missing `--input` therefore reads as success for those seven, and a typo in a
conversion command is invisible. `--gigachat4_708b` is the control case: it is
in `any_action` but spelled `--gigachat4-708b` in one manifest row, which is the
entirely separate defect in the next paragraph.

Two further flag defects, both measured:

- No family flag falls back to `Pipeline::kGeneric` (`cli.cpp:132`), a
  historical converter that no manifest row declares. A conversion that
  forgets its family flag silently takes a different code path instead of
  being refused.
- `models/ai-sage/GigaChat4-708B-A41B.json` declares
  `forge_flag: "--gigachat4-708b"`, but the real flag is
  `--gigachat4_708b`; `lsxforge --gigachat4-708b` exits 1 with
  `ERROR: Unknown command line flag`. **Nothing checks `forge_flag`** — it is
  parsed by `gen_model_manifest.py:429` and emitted into `docs/MODELS.md`, and
  no test reads it back against the binary. Auditing all 50 rows: 49 flags
  resolve, this one does not.

### 1.3 The three passes over the weights

`VerifyAllTensorReads` (`libs/lsxcommon/src/model_integrity.cpp:122`) calls
`ReadTensorDataChecked` for every tensor in every shard, and that function
allocates and `file.read`s the full payload
(`libs/lsxcommon/src/converter.cpp:523-531`). It is called by 26 of 47
converters, before their own loop, which then reads the same shard bytes again.

`ScanArtifactTree` (`libs/lsxstorage/src/verify.cpp:609`) is then run by
`main.cpp`'s `finish` on the freshly written tree; it reads **every output
file** to SHA-256 it and to classify it. Its own comment records why the two
consumers were merged into one pass — that pass is still a second full read of
the artifact relative to the write.

The Ergo plan records the consequence in its own words: "a second full scan
followed, which is why the total wall time is ~2× the conversion itself".

### 1.4 Documented commands that do not work

The ingestion skill tells the operator to verify a model with
`ctest -R "<model_type>" -j 1` (`ingesting-a-model/SKILL.md:679,743,757`;
also `running-a-model/SKILL.md:173,448`, `test-lifecycle/SKILL.md:107`).
Measured against the configured tree:

```
ctest -R "qwen3.5-9b" -> No tests were found!!!
```

Targets are named after the *code* (`test_qwen_dense_convert`), not the model
row. `-R "<model_type>"` matches something for **4 of 50** rows
(`flint`, `ling`, `beam`, `inkling`) and for the other 46 returns zero tests —
which reads as "nothing to run", not as "the command is wrong". A green
`-R` on those four is also not the model's whole suite: it matches by
substring, so `-R inkling` sweeps four families at once.

### 1.5 The store check cannot see either direction of drift

`store_drift` (`tools/gen_model_manifest.py:1966`) walks the *artifact* root
and skips any directory without `artifact.fb`; it never looks at the source
root at all. Measured on this host:

| drift | today's verdict |
|---|---|
| `Amazon-FMR/Ergo/nvfp4` — 586 GB, no manifest row on `main` | **FAIL** (`--check-store` is red) |
| `deepseek-v4-pro-0813` — row says `built`, no artifact in store | invisible |
| 9 rows whose source dir holds **0 `*.safetensors`** | invisible |
| source dirs with no row: `Amazon-FMR/Ergo`, `JetBrains/Mellum2.1-…`, `baidu/ERNIE-5.5-Flash-Base-BF16` | invisible |

So the one check that exists is red for the wrong reason (an unmerged branch's
tree) and green for nine empty models plus a remarkable `built` claim with no
artifact.

### 1.6 Shard inventory is not cross-checked

`scan_directory` (`converter.cpp:578`) reads `model.safetensors.index.json`,
tries each shard, logs `Cannot open file: <shard>` on failure, and then
continues with whatever it did open. Measured with a synthetic 3-shard index
whose middle shard is absent:

```
Reading: a.safetensors
Reading: b.safetensors
[error] Cannot open file: src3/b.safetensors
Reading: c.safetensors
[1/2] Scanning a.safetensors ...
[2/2] Scanning c.safetensors ...
[error] Conversion failed: Invalid: geometry mismatch: num_layers: config=4 ...
```

The missing shard surfaces later as a *geometry* error, so the operator is told
the model is the wrong shape when the truth is that a download is incomplete.
With `num_layers` agreeing, an incomplete download would convert.

## 2. Goals

1. A conversion cannot start unless a cheap, complete preflight passes.
2. The preflight is the *same code* that runs on every conversion, not a second
   implementation that drifts.
3. A conversion reads the weights once for conversion and once for nothing
   else: the redundant full pass and the post-write re-read go away.
4. The documented per-model test command works for all 50 rows.
5. Every mutable fact in a manifest row is checked against the binary that
   consumes it (`forge_flag`), and no flag can silently select the generic path.
6. The store check fails on contradictions and stays honest about absences.

## 3. Non-goals

- Semantics of `--verify` (an explicit full-tree verification command) do not
  change. Its cost is its purpose; §1.3 is about the *conversion* path.
- No change to what a codec profile means, what is written where, or any
  numerical behaviour. This design touches ordering, gating and evidence.
- No new manifest *schema* field for reclaimed artifacts (§6.4 keeps the
  existing vocabulary).
- No restructuring of the 47 converters into a shared pipeline.

## 4. Anti-goals

- A preflight that duplicates geometry knowledge and then disagrees with the
  converter. It must call the converter's own constants.
- A `--plan` that reads weights. If it reads payload bytes, it is a conversion
  with an early exit and nobody will use it.
- A label scheme that makes two models share a selection (`-L model-kimi-k3`
  must not select `kimi-k3.1-pro`).
- A faster scan that weakens what the scan proves without saying so.

## 5. Approaches considered

### A. `lsxforge --plan` — preflight inside the binary (chosen)

A new pipeline value and flag; it performs every cheap check the conversion
already knows how to do, stops before the first write, and prints the plan
(source, artifact estimate, target dir state, resolved pipeline) plus a
refusal reason on failure. Turned into a mandatory gate by running the *same
function* unconditionally at the top of a conversion.

Trades off: it grows `apps/lsxforge`. But that binary already owns
`ResolvePipeline`, `ProfileRefusal`, `ModelIdentityFor` and the manifest table,
so it is where the facts already are.

### B. `tools/ingest_preflight.py` — an offline checker (rejected)

Cheap to write and CI-friendly, but it needs a second copy of the geometry and
the pipeline↔`model_type` mapping. Two copies of that truth will diverge, and
the divergence will be discovered exactly when it matters. Rejected as the
primary gate; acceptable later as a thin wrapper over `--plan` if CI wants a
Python entry point.

### C. Fail-fast ordering inside each converter only (chosen, as a complement)

Move the tokenizer build and the name classification before the first write in
each converter, and replace the payload-reading integrity pass with a
descriptor pass. Correct, but 47 hand-edited orders are 47 chances to regress —
so it is backed by the shared gate (§6.1) and by a static guard (§6.2.2).

**Decision (operator, 2026-12-03): A + C.** A single preflight shared by plan
and conversion, plus the ordering work inside the shared helpers.

### D. Four additions, decided in the same conversation

1. `ctest` selection per model row — **a `model-<id>` label** added by the
   generator, not a renamed target (§7.1).
2. `forge_flag` validated against the binary, the seven `any_action` omissions
   fixed, `kGeneric` made explicit-only (§7.2).
3. Digests computed **on the write path** (§7.4).
4. `--check-store` fails on contradictions, warns on reclaimed artifacts
   (§7.5).

## 6. The design

### 6.1 `lsxforge --plan`: one function, two callers

New public surface in `apps/lsxforge/src/preflight.{h,cpp}`:

```cpp
enum class PreflightVerdict { kOk, kRefused };

struct PreflightIssue {
    enum class Severity { kRefusal, kWarning } severity;
    std::string code;      // stable, for tests: "no-manifest-row", "shard-missing", ...
    std::string detail;
};

struct PreflightPlan {
    PreflightVerdict verdict;
    std::vector<PreflightIssue> issues;
    // Filled on success; printed by --plan.
    std::string pipeline;              // PipelineLabel(resolution.pipeline)
    std::string model_type, family;
    std::string source_dir, target_dir;
    std::string profile;
    uint64_t source_bytes = 0;         // sum of shard sizes from headers
    uint64_t artifact_estimate = 0;    // see 6.1.5
    uint64_t free_bytes = 0;
    bool target_exists = false;
    bool target_holds_artifact = false;
};

// `mode` decides what is fatal; the CHECKS are identical.
PreflightPlan RunPreflight(const PreflightRequest &req);
```

Checks, in cost order, each aborting before the next costs more:

1. **Dispatch is unambiguous.** A family flag was passed (or `--generic` was),
   exactly one was selected, and the flag-to-pipeline resolution did not error.
   Reuses `ResolvePipeline`.
2. **Manifest row exists** for the checkpoint. Reuses `ModelIdentityFor`. An
   explicit `--codec-profile` already refuses without one; `--plan` refuses
   for the scratch path too unless `--allow-unregistered` is passed.
3. **Profile is implementable** for this pipeline. Reuses `ProfileRefusal`.
4. **`config.json` exists, parses, and its class matches what the row
   declares.** See §6.1.1.
5. **Tokenizer is present and parses** (`tokenizer.json` or a SentencePiece
   model, depending on `tokenizer_kind`). Uses the same builder the converter
   uses, in a parse-only mode.
7. **Shard inventory matches the index.** Every `weight_map` shard file exists
   and has a readable header; every `*.safetensors` on disk is named by the
   index (a stray extra shard is a warning, a declared-but-absent one is a
   refusal). Closes §1.6.
8. **Target directory state.** Absent or empty → ok. Holds an `artifact.fb` →
   refusal without `--force` (overwriting a published artifact must be
   explicit). Holds only other files → warning naming them, because a
   half-written tree from a killed run is the normal case and re-running over
   it is expected.
9. **Space.** `artifact_estimate` from headers, not a constant (§6.1.5),
   compared with `fs::space` on the nearest existing ancestor (the check
   `PreflightDisk` already performs).

Headers only, through step 9: `scan_directory` already reads just the 8-byte
length and the JSON header per shard.

**Geometry is not a preflight check** (this replaces an earlier draft step). No
runtime accessor maps a `model_type` to passport numbers: `ModelRow` carries the
passport's *header path*, and the numbers are `constexpr` in per-family
namespaces or anonymous-namespace functions in `libs/lsxcommon/src/`. A table in
`lsxforge` would be exactly the second copy of geometry §4 forbids. The
converter keeps the gate. `--plan` therefore answers "is this the right class?"
(step 4) and the converter answers "is this the right size?" — the split §6.1.1
already describes for tensors, extended to dimensions.

Task 6 shrinks the cost of the converter's answer: with the descriptor-only
pre-write pass, the 26 converters that already refuse before their first payload
read do so after one header parse per shard. It does **not** move the 9 that
read first (7 then check: `cosmos_dense`, `gemma_dense`, `gemma_moe`,
`glm_moe`, `granite_dense`, `phi_dense`, `qwen_dense`; 2 never check in the
entry: `granite_dense_switch`, `kimi_moe`). That is a separate ordering fix, and
`--plan` must not be documented as covering it: for those nine a right-class,
wrong-size source still reads payload before refusing, so `--plan` returns `kOk`
and the refusal arrives from the converter.

#### 6.1.1 The source class is declared per row and checked against the checkpoint

The check that was missing entirely. Its first draft was a hand-written table
"pipeline → one source class", and measuring the real checkpoints killed that
design before it was built: **one pipeline serves several source classes.**

```
--gemma4dense -> gemma4_unified / Gemma4UnifiedForConditionalGeneration
                 gemma4         / Gemma4ForConditionalGeneration
--qwen        -> qwen3_5       / Qwen3_5ForConditionalGeneration
--nemotron*   -> nemotron_h    / NemotronHForCausalLM   (three pipelines, four rows)
--deepseek_v41-> deepseek_v41  / DeepseekV41ForCausalLM (two rows)
```

A single-valued table would refuse a legitimate conversion the first time a
sibling was ingested under the same flag. So the expected class is declared
where the rest of the row's facts live — **in the manifest row**:

```json
"source_class": {
  "model_type": "gemma4_unified",
  "architectures": "Gemma4UnifiedForConditionalGeneration"
}
```

- Optional field; a row that omits it makes the preflight skip this check and
  print `source-class: undeclared`, which is honest rather than a silent pass.
- The generator parses it (a new key in `MODEL_FIELDS`, which is an error on
  unknown keys — so a typo cannot silently disable the check) and emits it into
  `model_manifest.h` beside `forge_flag`, so `--plan` reads it without touching
  the store.
- A row's declaration is **machine-checked against the real checkpoint** by a
  guard wherever the source exists (41 of 50 rows today; the 9 empty ones are
  reported as unverifiable, not as passing). This is what keeps the field from
  rotting into prose: it is a claim, and claims with an oracle get checked.
- All 50 declarations are filled in from the checkpoints already on this host,
  so the first configure has a complete table rather than a backlog.

A mismatch is a **refusal**, before any payload is read. This is the check whose
absence let a Llama-shaped checkpoint be handed to `--xing` (caught there only by
geometry, and only because Xing asserts its whole passport).

`--plan` asks *is this the class the row declares* (this section, one
`config.json` read). *Is it the right size sibling* is answered by the
converter's own frozen-geometry gate, not by the preflight, for the reason
§6.1 gives: the numbers live in per-family constants and a second copy in
`lsxforge` is exactly the duplication §4 forbids. That gate is cheap after
Task 6 — one header parse per shard, no payload read — so handing
`qwen3.8-27b` weights to a `qwen3.5-9b` run is refused in the converter at
descriptor cost, while handing a Llama to `--qwen` is refused by `--plan` before
`scan_directory` at all. No single check covers both, and neither needs a second
statement of the geometry.

#### 6.1.2 One call site, two modes

`main()` runs `RunPreflight` once, immediately after `ResolvePipeline` and the
codec-profile resolution, with the mode chosen by the flag:

- `--plan`: print the plan (source, target, estimate vs free, pipeline, row),
  exit 0; on refusal print every issue, exit 2.
- every other conversion: same call, refusals are fatal (exit 2), warnings are
  logged and execution continues.

There is no "preflight is only for plan" path. That is what makes the gate real
rather than advisory.

#### 6.1.3 Estimate from headers, not a constant

```
artifact_estimate = Σ over shards of Σ over tensors of tensor.byte_size()
                    × ratio(profile, keeps_fp8)
```

`ratio` is a small table from measured artifacts already recorded in manifests
(`artifact.tree_bytes / source bytes`). Measured on this host, 2026-12-03, over
all 12 rows that have both a source tree and a built profile:

| profile | ratio | model |
|---|---|---|
| nvfp4 | 0.262 | qwen3.5-9b |
| nvfp4 | 0.279 | nemotron-ultra (MoE, 225 shards) |
| nvfp4 | 0.538 | gemma-4-12b-it |
| nvfp4 | 0.557 | gigachat4-708b-a41b (MoE, 45 shards) |
| nvfp4 | 0.579 | mellum2-12b-a2.5b (MoE, 5 shards) |
| nvfp4 | 0.593 | phi-4 |
| nvfp4, keeps fp8 | 1.007 | deepseek-v4-pro-0813 |
| int8-w8a16 | 0.536 | phi-4 |
| int8-w8a16 | 0.570 | qwen3.5-9b |
| bf16 | 0.928 | qwen3.5-9b |
| bf16 | 1.000 | phi-4 |
| bf16 | 1.001 | dory-1.0-4b |

**The estimate is keyed by profile only, not by dense/MoE.** An earlier draft
keyed it by `PipelineKind`, and the table above is why that is wrong: the spread
is *within* each class (nvfp4 dense is 0.262–0.593; nvfp4 MoE is 0.279–0.579), so
a dense/MoE split would have to pick one number per class and would
under-estimate the other member of the same class by up to 2.3×. A small MoE
(mellum, 5 shards) behaves like a dense model; a 225-shard MoE does not.

The estimator takes the **maximum** measured ratio for the profile, multiplies by
1.05, and names the model that supplied it. That makes it conservative on every
one of the 12 rows above (checked: each estimate ≥ its measured `tree_bytes`),
which is what a space gate needs. The cost is over-estimation on a sparse
quantizer — qwen3.5-9b is 0.262, so its estimate is ~2.4× its real artifact.

That cost is why the space check is not a bare refusal: when the plan's row is
`built` and has a measured `tree_bytes`, the plan prints both numbers, and a
shortfall against the conservative estimate but **not** against the last measured
tree is a **warning**, not a refusal. Only a shortfall that the row's own history
also cannot explain blocks the run. The estimate is a guard rail, not an oracle.

`phi-4` at 0.593 is the case that kills a flat "NVFP4 is a quarter of the
source" rule in the safe direction: its converter leaves most weights in bf16, so
a 0.25 estimate would under-estimate it by 2.4× and let a conversion start that
cannot finish.

`deepseek-v4-pro-0813` at 1.007 is the other direction: it keeps fp8 planes and
is slightly *larger* than its source. `PipelineKeepsFp8` already answers that
question, so it is a second key rather than a profile of its own.

#### 6.1.4 `--generic` becomes explicit

`ResolvePipeline` returns `kGeneric` only when `flags.generic` is true; with no
family flag and no `--generic` it returns `kError` ("no family flag: pass the
model's `forge_flag` — see docs/MODELS.md — or --generic for an unregistered
checkpoint"). `--generic` requires `--allow-unregistered` or a manifest row,
mirroring the explicit-profile rule.

This is a documented behaviour change: any script that relied on a flagless run
now fails loudly instead of taking a different converter. Measured today: a
flagless run on a synthetic Llama config fails with
`geometry mismatch: num_layers: config=2 tensor=0`, i.e. it was already
broken — just confusingly.

#### 6.1.5 What `--plan` deliberately does not do

It does not classify tensor *names*. The classifiers are per-family functions
in 47 TUs (`xing_classify`, `classify_gemma_tensor`, `classify_flash_tensor`,
…), and calling all of them from a preflight would either need a registry or a
second copy of each rule. Instead the class check is on `config.json`
(§6.1.1), which is exactly the signal that distinguishes a wrong checkpoint
from a wrong shard, and the survivors are caught by each converter's own
classifier on its first shard.

The design accepts this gap explicitly: a checkpoint with the right class and
the right geometry but unfamiliar tensor names will pass `--plan` and fail in
the converter — with a hard error naming the tensor (§6.2.3), after reading one
shard, not after writing a tree.

The shard-inventory check (§6.1, step 7) covers the other half of the same
question. It is a deliberate exception to "headers only", because
`model.safetensors.index.json` *is* the shard list: the check costs one
`stat` per declared shard and cannot be answered from headers of files it does
not know are supposed to exist.

#### 6.1.6 The new flags, and what each one admits

Four flags, each of which exists to make a *specific* silence explicit. All four
are `ABSL_FLAG(bool, …)`, default `false`, and none is a speed knob.

| flag | admits | used by |
|---|---|---|
| `--plan` | nothing — it is the read-only mode of the same preflight | operator, CI |
| `--generic` | the historical generic converter, which no manifest row declares | unregistered fixtures |
| `--allow-unregistered` | a checkpoint with no `models/<org>/<model>.json` row, writing a scratch artifact to `--output` | fixtures, spike conversions |
| `--force` | overwriting a target directory that already holds a published `artifact.fb` | re-conversion after a converter fix |

The last three are refusals that already existed in code or in spirit and were
only logged: today a missing row prints "no other tool will find it" and
proceeds, and a target that already holds an artifact is silently overwritten.
Both become explicit admissions, so a normal run cannot do either by accident.

`--force` deliberately does not and cannot waive checks 1–7: it governs only the
target directory's state. There is no flag that turns off the class or geometry
checks; `LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY` already does that for synthetic
test fixtures, and §6.1.5's sibling concern applies — it stays confined to test
binaries rather than becoming a conversion escape hatch.

### 6.2 Fail-fast ordering (C)

Three changes, all in shared code so no converter can get it wrong privately.

#### 6.2.1 The redundant full pass becomes a descriptor pass

`VerifyAllTensorReads` gains a sibling:

```cpp
// Validates every tensor description and its byte range against the file's
// real size. Reads the header only — no payload bytes.
arrow::Status VerifyTensorDescriptors(const fs::path &input_path,
                                      const SafetensorsModel &model);
```

The logic already exists inside `ReadTensorDataChecked` before it allocates:
`ValidateTensorInfo`, file size, `data_end <= payload_size` (lines 472–522).
The new function is that prefix, called in a loop.

The 26 call sites switch to it. `VerifyAllTensorReads` stays, used by the tests
that exercise it (`tests/test_safetensors.cpp:565,573`) and available for
callers that genuinely cannot read the payload later.

**Trade recorded, not hidden:** a truncated payload in a *skipped* tensor is no
longer detected before conversion starts; it is detected when a tensor that is
actually used is read. The alternative is reading every byte twice. The
conversion loop already fails on a short read with the file and tensor named
(`converter.cpp:527`), so the failure is equally loud, only later.

#### 6.2.2 The tokenizer is built before the first write

31 of 47 converters call `BuildAndVerifyTokenizer` **after** their last write;
0 call it before. Every one of those 31 can write a complete weight tree and
then fail on a missing or malformed `tokenizer.json`.

**No static guard.** The first draft pinned this with a text scan ("the
`BuildAndVerifyTokenizer` offset must precede the first write marker") and the
measurements killed it: helpers are *defined* above each converter, so
`WriteBatchOr`/`WriteExpertArrow` match as writes before any write happens (29
false positives), while `glm_moe_convert` writes through
`SaveGlmPinnedTensors`/`SaveSharedExpertsToArrow` and spells no marker in its own
body (1 false negative — the guard would report the file with the worst defect as
clean). A correct scan is a hand-written C++ parser in a test, which is a larger
liability than the bug it catches.

Instead the failure class is removed at the shared path: one helper,
`PrepareTokenizerBeforeWrite`, builds and verifies the tokenizer (HF JSON or
SentencePiece, chosen from what the checkpoint carries) and is called by every
converter **before** it creates the output tree. A refusal then costs nothing,
because nothing exists yet. The per-family `TokenizerSpecialIds`/policy do not
change — only the call site moves.

The ordering is proved end to end instead of by parsing: break the tokenizer on a
copy of a real checkpoint and assert the output directory was never created
(plan Task 7 step 6). That is a property of behaviour, which is what the guard
was trying to approximate.

`--plan` step 6 makes the common case free: a missing tokenizer is refused
before the run, so the ordering matters only for the malformed-but-present case.

#### 6.2.3 An unknown tensor is a refusal, not a warning

`glm_moe_convert.cpp:683` logs `Unclassified tensor: <name> (skipped)` and
continues. In a family whose converter was written against one checkpoint,
an unclassifiable name means the input is not that checkpoint — which is the
exact failure `--plan` cannot see (§6.1.5). It becomes a hard error naming the
tensor, as 23 other converters already do (`unrecognized tensor in ...`).

Ballast remains explicit: `skip_prefixes` (deepseek's `mtp.*`), the visual
tower in `glm_moe_flash`, and the `allow_audio_ballast` flag in
`hy_moe_simulmt` keep their current, named, counted behaviour. "Skipped because
a rule says so" and "skipped because nobody wrote a rule" must not share a log
line.

### 6.3 Per-model ctest selection (§7.1 of the request)

The generator emits, for every target a row claims, a **second label**:

```
set_tests_properties(test_qwen_dense_convert PROPERTIES
    LABELS "convert;model-qwen3_5-9b")
```

Rules:

- The id is sanitised: every character that is not `[A-Za-z0-9_-]` becomes `_`
  (`.` → `_`), because `-L` is a regex and **23 of 50** ids contain a dot.
- Docs use anchors: `ctest -L "^model-qwen3_5-9b$"`. Without them
  `model-kimi-k3` selects `kimi-k3.1-pro` too, and `model-minimax-m3` selects
  `minimax-m3.1-flash`. Measured 2026-12-03: exactly **6** prefix pairs
  (`deepseek-v4.1-flash`→`-1017`, `inkling`→`inkling-2-mini`,
  `inkling`→`inkling-2-small`, `kimi-k3`→`kimi-k3.1-pro`,
  `minimax-m3`→`minimax-m3.1-flash`,
  `nemotron-3.5-lightning-30b-a3b`→`…-a3b-nvfp4`). For `kimi-k3` the
  difference is 13 tests anchored vs 23 unanchored — per-test, not per-row,
  because 3 targets carry both labels and `-L` lists a test once.
- A target claimed by several rows gets several `model-*` labels. 34 of the 635
  unique targets are shared (673 `(model, target)` pairs), e.g.
  `test_deepseek_tool_framing` belongs to all four deepseek rows. This is why a
  label works and a rename does not: one target cannot carry two names, but it
  can carry four labels.
- The category label (`fast|convert|inference|perf`) is unchanged and stays
  exactly one per target.

`test_ctest_labels_guard` currently requires exactly one label per target; it
learns the shape "one category label + zero or more `model-*` labels" and keeps
failing on anything else. Two things about that sentence are load-bearing and
measured:

- The parser has **two** regexes, not one. `set_tests_properties` spells the
  property `LABELS`; the registration helpers spell their argument `LABEL`.
  They are different keywords, and 23 hand-written calls in
  `tests/CMakeLists.txt` use the singular. Folding them into one `\bLABELS`
  pattern unlabels every one of them (measured: `\bLABELS` matches `LABEL fast`
  zero times).
- The generated fragment writes a target's lock/timeout in one
  `set_tests_properties` call and its label in another (55 of 633 `LABELS` lines
  are on a multi-property call, the other 578 are a call of their own), so a
  reader that looks for `LABELS` in the *first* call for a target finds
  nothing. Measured against the fragment this task produces: a first-call
  reader reports all 635 targets as unlabelled, none as labelled.

The new cases prove the generator emits a label for every row and that every
emitted `model-*` value belongs to a row, both read from the compiled
`kTargets` table rather than from the emitter's own comments.

`gen_model_manifest.py --print-model-targets <id>` prints the exact target list,
for scripts that need the names rather than a filter.

Docs updated: `ingesting-a-model` (6 places: lines 679, 743, 747, 757, 770,
783), `running-a-model` (4: 173, 176, 445, 448), `test-lifecycle` (2: 107, 202).
`docs/MODELS.md` is **not** changed: it is a generated catalogue of geometry,
gates and debt, and a per-model ctest command there would be a second place that
must track the label rule. The one canonical statement lives in
`ingesting-a-model`, with a pointer from the other two files.

### 6.4 Digests on the write path (§6 of the request)

Every artifact byte is written by one function: `WriteRecordBatchToFile`
(`libs/lsxcommon/src/schema.cpp:1054`, the only caller of
`arrow::ipc::MakeFileWriter` in the tree). It already writes a sibling temp file
and renames on success.

- A `HashingFileStream` wrapper (an `arrow::io::OutputStream` decorator) hashes
  the bytes as they pass. No extra I/O.
- On the successful rename it records
  `(absolute path, bytes, sha256, FileFacts)` in a process-wide
  `WriteLedger` living in `lsxstorage` (the existing dependency direction:
  `lsxcommon` already links `lsxstorage` and includes `lsxstorage/artifact.h`).
- `ScanArtifactTree` gains a ledger-aware entry point. For each file it stats
  once and, when the ledger has a matching `(size, mtime)`, takes the digest
  and facts from it; otherwise it reads the file exactly as today. The report
  says how many files were served from the ledger, so a scan that silently
  read nothing is visible (`threads_used` already sets this precedent).
- `EmitArtifact`'s plane list is then built from data the write path already
  had, instead of from a re-read.

Files the ledger never sees (`tokenizer.json`, `chat_template.jinja`, the
`artifact.fb` itself) keep today's behaviour: they are small and stay on the
read path.

**What this does not weaken.** The ledger is keyed by `(path, size, mtime)` and
a mismatch falls back to a real read, so a file modified between write and scan
is still hashed from disk. What it removes is re-reading bytes that *this
process* just wrote, which is the definition of a redundant read.

**Where the ledger cannot help, stated plainly.** `WriteRecordBatchToFile` is
the only `arrow::ipc` writer, but the 47 converters do not all use the shared
`SavePinnedTensors`/`SaveExpertToArrow` helpers — several write their own
record batches through `WriteBatchOr` wrappers or call
`WriteRecordBatchToFile` directly. That is fine: the ledger lives *below* both
paths, so every file committed through the single writer is recorded no matter
which converter produced the batch. The one thing the ledger cannot see is a
file written by a path that bypasses `schema.cpp` entirely; there is no such
path in the tree today (verified: `arrow::ipc::MakeFileWriter` has exactly one
call site), and the phase-9 test asserts the ledger accounts for every file the
scan would otherwise have read, so a future bypass shows up as a falling
`files_from_ledger` count rather than as a silent regression.

**`--verify` is untouched.** It runs in a separate process with an empty
ledger, so it reads and hashes everything. That is what an explicit
verification command is for.

### 6.5 The store check (§7.5 of the request)

`--check-store` becomes a three-way report with one rule: **fail on
contradictions, warn on absences, always name what was seen.**

| condition | verdict |
|---|---|
| artifact dir on disk, no manifest row describes it | **FAIL** |
| source dir on disk (with `*.safetensors`), no manifest row | **FAIL** |
| row says `built` + gates passed, but no source **and** no artifact exist | **FAIL** — an unfalsifiable claim |
| row says `built`, artifact absent from the store (reclaimed) | **WARN**, counted, printed with the row name |
| row's source dir exists but holds no `*.safetensors` | printed as **EMPTY**; WARN if the row claims `built`, otherwise informational |
| declared profile with no directory on disk | **WARN**, counted per direction |

Today's state under these rules, measured on this host: **one FAIL**
(`Amazon-FMR/Ergo/nvfp4`, fixed by landing the manifest row that already exists
on `feat/ergo-1-0-ingest`), **one WARN** (`deepseek-v4-pro-0813` — of the 15
`built` profile entries, it is the only one whose artifact directory is absent),
**nine EMPTY** (named explicitly), and **three source directories with no row**
(`Amazon-FMR/Ergo`, `JetBrains/Mellum2.1-12B-A2.5B-Instruct`,
`baidu/ERNIE-5.5-Flash-Base-BF16` — each either needs a row or is a download
nobody should have kept). The suite therefore goes red on real, actionable
contradictions instead of on a missing row.

A `--check-store-source` flag reports only the source half, for a CI job that
has no artifact store mounted.

The empty-directory case is reported **before** the verdict so an operator sees
"9 rows have no weights on this host" without having to infer it from a green
exit code.

### 6.6 `forge_flag` is checked against the binary (§7.2 of the request)

Three parts:

1. **The generator refuses an unbuildable flag at configure time.** It already
   parses `forge_flag`; it now requires it to match a name declared by
   `ABSL_FLAG(bool, <name>, ...)` in `apps/lsxforge/src/`, read as text
   (the generator already reads the source tree for `tests/` inventory). A
   mismatch is a configure-time error naming both spellings. This alone catches
   the `--gigachat4-708b` defect.
2. **A guard test proves the binary accepts every row's flag.** `forge_flag`
   values are emitted into `model_manifest.h` (a new `const char *forge_flag`
   column) and `test_lsxforge_cli` asserts, for all 50 rows, that
   `ResolvePipeline` accepts the flag and selects a non-`kGeneric` pipeline.
   Text-parsing alone would pass a flag that exists but is not wired to
   `any_action` — which is exactly the seven-flag defect.
3. **The seven omissions are fixed** by deriving `any_action` from the same
   `kFamilies` table `ResolvePipeline` already uses, instead of a second
   hand-written list. One list cannot disagree with itself.

## 7. Test strategy (TDD, one test per phase, same commit)

Every phase starts with a test that fails for the reason the phase exists.

| phase | test | fails before because |
|---|---|---|
| 1. flag resolution | `test_lsxforge_cli`: seven flags with no `--input` return `kError`; `--generic` required for the generic path; every `forge_flag` row selects its pipeline | `any_action` omits them; flagless = `kGeneric` |
| 2. source class | `test_forge_preflight`: a row's declared `source_class` rejects a foreign `config.json`; a row with no declaration reports `undeclared` instead of passing; `test_manifest_sync`: every declaration matches the checkpoint named by the row (41 rows), the other 9 report unverifiable | no such field |
| 3. `--plan` checks | `test_forge_preflight`: a synthetic tree missing a shard / a tokenizer / with a foreign `model_type` / with an existing `artifact.fb` yields the named refusal codes | no preflight exists |
| 4. estimate | `test_forge_preflight`: estimate for a 27.3 GiB source at `nvfp4` is within 2× of the manifest's measured `tree_bytes`; a `bf16` profile is not estimated below source size | constant 8 GiB |
| 5. descriptor pass | `test_safetensors`: `VerifyTensorDescriptors` accepts a good tree, rejects an out-of-range `data_end`, and does **not** open the payload (proved by a file whose header is valid and whose body is unreadable) | the only function reads bytes |
| 6. tokenizer ordering | `test_converter_order_guard` (static): no `BuildAndVerifyTokenizer` call after the last write in any `*_convert.cpp` | 31 converters do |
| 7. unclassified tensors | `test_glm_moe_convert`: an unknown tensor name is a returned error, not a warning | logged and skipped |
| 8. `model-*` labels | `test_ctest_labels_guard`: every generated target carries `model-<sanitised id>` for each claiming row; sanitisation of `.`; the label of `kimi-k3` does not select `kimi-k3.1-pro` | no such label |
| 9. ledger | `test_storage_verify`: a tree scanned with a populated ledger reports `files_from_ledger == files`; a file touched after the write falls back to a real read; a corrupted same-size file is still caught after the mtime change | every file is read |
| 10. store check | `test_manifest_store_guard_selftest`: each of the six conditions above produces its verdict, in both directions | only one direction exists |

Each phase also keeps its own suite green: phases 1–4 run
`test_lsxforge_cli`, `test_forge_preflight`, `test_forge_codec_profile`,
`test_model_identity`; 5 runs `test_safetensors`; 6–7 run the affected model's
`test_*_convert`; 8 runs the guard; 9 runs `test_storage_verify`; 10 runs the
generator's two self-tests.

Scoped verification per `AGENTS.md`: `ctest --preset linux-debug` (fast guards)
plus the phase's own targets. No label sweep — this is not shared-kernel work.

## 8. What is left to the builder

- The exact wording of each refusal code (the `PreflightIssue::code` values) and
  the plan's printed format.
- Whether `--plan` should also print a per-shard table (it should if the source
  has more than 8 shards; a 65-shard model needs the list).
- The `ratio` table's precise per-family classification: the five measured
  buckets in §6.1.3 are the floor, and a new family is `unknown` until a
  conversion measures it (which is honest and gives the preflight a reason to
  print "unmeasured, using worst observed").
- Whether the ledger lives behind an `#ifdef` for tests or is always on (it
  should always be on: a disabled ledger is a silent second read).
- How `--plan` reports the case where the source is on a different filesystem
  than the target, so `fs::space` is measured on the right volume.

## 9. Risks

| risk | mitigation |
|---|---|
| Reordering 31 converters breaks one | its own `test_*_convert` asserts the artifact, and phase 6's guard fails the build, not the runtime |
| Descriptor-only validation lets a truncated *unused* tensor through | recorded in §6.2.1; the failure is still loud, just later |
| Ledger trusted after external modification | `(size, mtime)` mismatch forces a real read; phase 9 tests it |
| `model-*` labels break the existing label guard | the guard's shape rule is extended in the same commit, with a case proving it still rejects two category labels |
| `--generic`-only change breaks an unrecorded workflow | it makes a silent path loud; measured today, the silent path already failed |
| Estimate table is wrong for an unmeasured family | worst-observed ratio per profile, printed as "unmeasured" |

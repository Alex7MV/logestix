# 2026-12-03 — the ingestion preflight, and the store guard's declared debt

Operator request: an audit of the model-ingestion process that removes slow or
unnecessary work and adds a mandatory cheap preflight gate before the expensive
adaptation, plus four specific requirements. Implemented on `feat/ingest-preflight`
(15 commits) via a design + 11-task plan, then two review passes.

## What closed

**The gate.** `lsxforge --plan` runs `RunPreflight` and prints the verdict; every
conversion runs the same call and treats a refusal as fatal — there is no advisory
mode. Checks in cost order: dispatch, manifest row, profile implementability, one
`config.json` read (missing / unparseable / wrong source **class**), tokenizer
present and parseable, shard inventory against the index, target state, space.
Measured: `Qwen3.5-9B --qwen --plan` exits 0 in 0.9 s without touching 18 GiB;
all 50 rows planned by their own `model_type` and `forge_flag`.

**A1 (this file).** `A3.11` — the `convert` label sweep is 49/49 for the first
time. The fixture cut the `added_tokens` object at the first comma *inside* it, so
the "bos-less tokenizer" it built was invalid JSON and the converter reported
"no model object"; brace-counting replaced the cut and the case now tests what it
says.

Also closed on the way, each measured before and after: the 500 GB double read
(pre-write pass validates descriptors only, 26 call sites; the post-write scan
takes digests from a write ledger instead of re-reading), the tokenizer built
after the last write in 31 converters, an unclassifiable tensor skipped in the GLM
converter, `forge_flag` never checked against the binary, `ctest -R "<model_type>"`
selecting targets for 4 of 50 rows, and a hard-coded 8 GiB disk estimate that could
not refuse a real artifact.

## What the store guard became (I4)

`--check-store` now separates contradictions from absences, and the four known
contradictions on this host are DECLARED in `tools/store_drift.json` with a reason
and an owner rather than silenced: the check prints them `WAIVED` on every run, a
waiver whose path the registry now describes FAILS as stale, and
`built_with_nothing` cannot be waived at all. Before this, `test_manifest_store_guard`
was red on every host holding drift nobody had decided, so an unrelated ingestion
inherited four failures.

Still open under `I4` (no gate exists for them):
- 10 rows declare no `source_class`, and the count can grow with no signal;
- `mistralai/Mistral-Small-4-119B-2603-NVFP4` is a 66 GB partial download with 13
  `consolidated-*-of-13` shards and **no `config.json` or index** — no converter
  can read it. Manifest-and-refetch or delete.

## Dead ends recorded, not buried

- A static "tokenizer built before the first write" scan was **rejected by
  measurement**: helpers are defined above the converters, `hy_moe_flash_convert`
  reads as writing at offset 6 because its first statement is a namespace alias,
  and `glm_moe_convert` writes through `Save*` helpers with no marker at all. The
  helper that removes the failure class replaced it.
- A dense/MoE-keyed size table was refuted by the ratios themselves (nvfp4 dense
  0.262..0.593 vs MoE 0.279..0.579 — overlapping), so the table is keyed by
  profile plus `keeps_fp8`.
- Two steps in the plan were NOT run and say so inline: Task 7 Step 6 and Task 10
  Step 8 both wanted a run against real weights, and the operator directed that no
  model be converted on this host. What they would have proved is proved by
  host-only tests on the same code path.

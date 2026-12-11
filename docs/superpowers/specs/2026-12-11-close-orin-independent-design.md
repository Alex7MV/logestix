# Close Orin-independent open work — design

Date: 2026-12-11. Branch: `fix/orin-independent-closures`.

## Intent

Close every open item that can be decided on the RTX 5090 host without
claiming evidence that only the Jetson Orin NX can produce. The operator's
request is the approval for the scope previously laid out: full closures for
A3.14, the partial-source-store guard, the missing-build-rule guard and the
Cosmos bf16 artifact-identity waiver; a measured implementation of the Granite
converter staging fix; and verification/reconciliation of the already-landed
MedGemma streaming work.

## Goals

- Turn the measured A3.14 red into a green synthetic test by fixing the fixture,
  not by weakening the kernel guard.
- Make `test_manifest_sync` treat an absent source directory as an unmounted
  slice, while still failing an empty or placeholder-only store and proving
  that at least one real checkpoint was checked.
- Add a fast guard that every ctest command naming an executable inside the
  build tree has that executable after a build; prove the guard detects a
  synthetic missing command.
- Port the Qwen/Gemma bounded staging pattern to the Granite-Switch converter,
  with a synthetic test that observes layer flushes and a staging ceiling.
- Verify the MedGemma converter's current streaming tests and a real int8
  conversion on this host. Record exactly what remains Orin-only.
- Verify the current Cosmos bf16 tree on this host, then refresh its artifact
  identity and remove the drift waiver if the gate passes.

## Non-goals

- Do not claim Orin-only memory-pressure, power, performance or `sm_87` hash
  evidence from the RTX 5090.
- Do not refresh the Qwen3.5-9B int8 artifact identity without its target
  board.
- Do not rewrite source-limited goldens or parsers for Cosmos R23/R24/R25.
- No commit, merge or push: the operator did not request one.

## Constraints

- TDD for every code change: the new assertion or guard must be observed red
  before the fix, and each guard must have a non-vacuity/mutation check.
- One GPU workload at a time (`RESOURCE_LOCK gpu` is per ctest process).
- Host code logs through spdlog; generated model registries are regenerated,
  never hand-edited.
- Partial store policy: an absent directory is a slice; a directory that exists
  but has no checkpoint is a placeholder; both are reported separately from
  checked checkpoints. This is the least-assumptive policy: the tree cannot
  distinguish "not downloaded here" from "wrong path" without a store
  inventory, and the existing store checker already owns contradictions.

## Approaches considered

1. **Test current semantics, then fix the smallest unit (chosen).** The A3.14
   fixture, source-presence policy and build-command audit are all local and
   can be non-vacuously tested on this host. It avoids broad runtime changes.
2. For Granite, a full format redesign was rejected. Keep the artifact layout
   unchanged and move writing to completed layer groups, matching the proven
   Qwen/Gemma design.
3. For MedGemma's residual output peak, a new chunked Arrow column/writer was
   rejected for this pass: it changes a shared storage format and needs an
   Orin-side memory verdict. The already-landed source streaming is verified;
   the residual peak stays explicitly recorded unless a real conversion on
   this host demonstrates otherwise.

## Verification

- Scoped Debug tests for each changed target, then `ctest --preset
  linux-debug`.
- Real-store `gen_model_manifest.py --check-store` and `--check --strict`.
- Cosmos release SelfCheck, then manifest/docs regeneration and a store check
  with the waiver removed.
- A real MedGemma int8 conversion into a temporary artifact root on the 5090,
  with peak RSS recorded; optional load/verify, no Orin claims.
- `git diff --check`; no commit.

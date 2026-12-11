# Orin-independent closures: A3.14, partial store, build-rule guard, R27, E3, R30

Date: 2026-12-11. Branch: `fix/orin-independent-closures`.
No commit, merge or push: the operator did not request one.

## Scope

The operator asked for everything that can be closed without the Jetson Orin.
This session closed the items whose decisive evidence is available on the
RTX 5090 host, implemented the Granite converter fix, and measured the current
MedGemma conversion. Orin-only claims are explicitly not made.

## A3.14 — the qwen fused-linear fixture never set `hidden_size`

RED, reproduced on the RTX 5090 before the change:

```
test_qwen_dense_fused_linear_attn
  Fused linear-attn full layer matches split reference (seq=1,2)
  REQUIRE( RunAttnLinearAttention(...) == cudaSuccess )
with expansion: 1 == 0
with message: geom nk=2 kd=8
```

The other two cases passed (37 469 / 37 470 assertions). Root cause:
`RunAttnLinearAttention` reads `geo.hidden_size`, but the fixture set only the
four head fields. The guard `H <= 0` correctly refused the call. The fixture
now sets `geo.hidden_size = H`; no production code changed.

GREEN: Debug 3/3 cases, Release 3/3 cases.

## Partial source store — a slice is not a manifest contradiction

The live case still required every registry directory to exist even though its
comment said only locally available checkpoints can be checked. That is why an
Orin holding 5 of 54 sources could not run the fast guard green.

`SourceStoreAudit` now counts:

- `present`: directory exists and contains a checkpoint;
- `placeholders`: directory exists but has no checkpoint payload;
- `absent`: directory is not part of this store slice.

Only `present == 0` fails. A synthetic one-row store proves the other rows are
counted `absent`; the real store passes. `test_manifest_sync` passes in Debug
and Release.

This deliberately does not prove completeness: a typo pointing at a directory
absent from the local slice is indistinguishable from a checkpoint the operator
did not download. That audit belongs to a full-store inventory, not an edge
board.

## Build-rule guard — advertised tests must have executables

New `test_ctest_build_rules` (Python, `fast`) reads
`ctest --show-only=json-v1` and fails for every absolute command inside the
build tree whose executable does not exist. External commands and relative
commands are ignored. A synthetic self-test covers present, missing,
outside-tree and no-command entries; a mutation removes the present file and
requires the verdict to change; a 500-command floor prevents an empty parse
from passing.

Measured: **845 Debug commands, 814 Release commands, zero missing**. The old
"98 of 673 / 88 remaining" state no longer reproduces. The guard is the durable
part.

## R27 — Granite-Switch converter staging

### RED → GREEN

The new synthetic test references `GraniteSwitchConversionStats` and a fourth
converter argument, so it failed to compile before the implementation. After
the rewrite:

- pre-pass counts expected source tensors per layer and for globals;
- `note_progress()` / `maybe_flush()` write a layer as soon as its last tensor
  arrives;
- adapter trimming moved into the per-layer flush;
- raw records use `PinnedSchema::MakeBatchDraining`;
- NVFP4/int8 planes are written one layer at a time.

Synthetic evidence: **533 632 B peak** vs **747 712 B** source payload, **2
layers flushed**. Converter/loader/model tests pass in Debug and Release.

### Real conversion on the 5090

Release `lsxforge`, source `ibm-granite/granite-switch-4.1-8b`,
`--codec-profile int8-w8a16`, temporary artifact root:

| quantity | value |
|---|---|
| wall / user / sys | 3:33 / 201.70 s / 7.91 s |
| peak RSS | **1 897 004 KiB (1.81 GiB)** |
| output | 9 239 717 539 B, 83 arrow planes |
| load/selfcheck | PASS ×3 bit-exact, `7f32a5a49be7f42c`, top-1 12366 `Paris` |

The structural whole-model staging defect is closed. The only unproduced
evidence is Orin-specific: re-run the conversion there and confirm the original
`NvMapMemAllocInternalTagged error 12` is gone.

## E3 — MedGemma source streaming is fixed; output peak remains

The source-streaming work had landed after the live note was written
(`6a3ce7b7`, `c025cae2`, `960b0dd0`). Verified on the 5090:

- `test_gemma_dense_e4b_convert` — PASS (includes staging bound);
- `test_int8_quant_blocked` — PASS (blocked output bit-identical to one-shot);
- real int8 conversion — success, **10 283 116 KiB (9.81 GiB)** peak RSS,
  7 517 314 491 B, 45 planes, mask 10;
- temporary tree SelfCheck — PASS ×3 bit-exact, `7bd57ff61db4e55e`, top-1 818.

This confirms the residual output-column peak on a second machine. It does not
close the Orin question: a block-wise writer/chunked codes column and an Orin
re-run are still required.

## R30 — Cosmos BF16 loader was handing BF16 bits to an FP16 GEMV

Trying to close the Cosmos identity waiver exposed a real regression. The
shared `AppendStoredPlaneJobs` had been adopted for every stored encoding;
for Cosmos that changed the required BF16→FP16 conversion into a raw `kBF16`
upload. The model emitted newlines on the RTX 5090
(`selfcheck_passed=false`, `fd0c328012642bfb`).

RED: `test_cosmos_dense_loader` failed 11 dtype assertions (embed, head and
four projections × two layers).

Fix: Cosmos uses `AppendStoredPlaneJobs` only for `I8` records and keeps the
BF16→FP16 path for the 16-bit profile. The int8 pair still goes through the
shared appender, including its row scales. GREEN: loader 5/5 cases.

Real-weight verification on the tree already in the store: SelfCheck ×3
bit-exact, `The capital of France is Paris.`, top-1 1784,
`logits_hash=4ad91a97d085dfd9` — the hash recorded by the 2026-11-29 report on
the 5090. The sm_87 gate remains `5a15463afa4eef20`.

### Identity closure

- `artifact.fb`: `98ab03566cdcd44deb130a3a32cd13992fa787afa5b797ea7e1dd483b6b48a38`,
  4408 bytes.
- tree: 3 916 596 527 bytes, 31 planes.
- `models/nvidia/Cosmos3-Edge.json` refreshed with a note separating the 5090
  identity verification from the Orin gate.
- `tools/store_drift.json` waiver removed.
- `--check-store` now exits 0 with only the two remaining identity waivers
  (Qwen int8 and Gemma nvfp4), the two declared source waivers, and the
  reclaimed/empty warnings.
- `--store-self-test` 31/31; `tools/test_artifact_identity.py` passes;
  `gen_model_manifest --check --strict` passes.

## Verification

- Debug scoped set: **12/12** pass.
- Release scoped set: **11/11** pass.
- Cosmos real-weight SelfCheck with expected 5090 hash: **PASS**, 16 assertions,
  ×3 bit-exact.
- Real `--check-store` with both stores: exit 0, Cosmos no longer WAIVED.
- `gen_model_manifest --check --strict`: pass.
- Full `ctest --preset linux-debug`: **exit 0**, 5 skips, 0 failures,
  298.56 s.
- No Orin-only performance, power, memory-pressure or `sm_87` hash claim is
  made.

## Still open, with the reason

- Qwen3.5-9B int8 artifact identity: target-board re-verification required.
- MedGemma `E3`: block-wise output writer + Orin re-run.
- Granite `R27`: Orin re-run remains as hardware confirmation; implementation
  is complete.
- Cosmos `R23`/`R24`/`R25`: source-checkpoint quality, not an engine fix.
- DET-02 source/profile near-ties on Qwen, Granite and MedGemma: not Orin
  defects.

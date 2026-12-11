# granite-switch-4.1-8b — open items

Model: `ibm-granite/granite-switch-4.1-8b` (40 decoder layers + 2 switch-cache slots,
dense + two embedded aLoRA adapters). Report:
`docs/model-reports/2026-12-04-Granite-Switch-4.1-8B-orin-int8-w8a16.md`.

## R27 — the granite-switch converter staged the whole checkpoint in host RAM (implementation CLOSED 2026-12-11; Orin validation open)

**Measured 2026-12-04** on a Jetson Orin NX 16 GB, converting the 16.3 GiB source to
`int8-w8a16`: **peak RSS 8.86 GiB**, with 5.0 GiB still available, and
`NvMapMemAllocInternalTagged: 1075072515 error 12` printed during quantization (the
unified-memory allocator refusing a request while host pressure is high).

`ConvertGraniteSwitchModel` accumulates every layer's records in
`nv_by_layer` / `raw_by_layer` / `adapter_by_layer` and only writes Arrow after the last
shard has been read, so its footprint is "whole model + one Arrow copy of it". This is
the exact shape that SIGKILLed the Qwen3.5-9B conversion on the same board on 2026-12-02
(exit 137 while building `global.arrow`, Arrow pool at 4.07 GiB), which was fixed there
by a pre-pass inventory plus a per-layer flush and `PinnedSchema::MakeBatchDraining`.

**Implementation CLOSED 2026-12-11; Orin validation remains.** The converter
now has the Qwen/Gemma shape:

- a pre-pass counts the expected source tensors per layer and for globals;
- `note_progress()` runs after every tensor and `maybe_flush()` writes a layer
  the moment its last tensor has arrived;
- adapter trimming moved inside that per-layer flush, so it no longer forces a
  whole-model staging pass;
- raw records use `PinnedSchema::MakeBatchDraining`, and the large NVFP4/int8
  planes are written one layer at a time;
- `GraniteSwitchConversionStats` reports the measured staging peak and flush
  count, so the memory behaviour is testable without a 16 GB board.

TDD evidence: the new synthetic test failed to compile before the stats API
existed, then passed after the rewrite. It observes **533 632 B peak** against
**747 712 B** of source payload and **2 layer flushes**. The converter, loader
and model binaries all pass on the RTX 5090.

A real 8B int8 conversion was then run on the 5090 with the release `lsxforge`:

| measurement | value |
|---|---|
| wall / user / sys | 3:33 / 201.70 s / 7.91 s |
| peak RSS | **1 897 004 KiB (1.81 GiB)** |
| output | 9 239 717 539 B, 83 arrow planes |
| load/selfcheck on the 5090 | PASS ×3 bit-exact, `7f32a5a49be7f42c`, top-1 12366 `Paris` |

That 5090 number is not a substitute for the Orin measurement (different memory
architecture and page-cache behaviour). What remains is to re-run the
conversion on the Orin NX and confirm the original `NvMapMemAllocInternalTagged
error 12` no longer appears; the structural whole-model staging defect is gone.

## Not open, recorded here for the reader

- **DET-02 red (2/3).** Family behaviour, not a profile or board defect: both
  granite-switch members answer `CRITICAL` where the prompt template says
  `CATASTROPHIC`, on every measured profile. `docs/SELFCHECK_MATRIX.md` §1 records it as
  the *source's* own answer.
- **No `bf16` profile.** Deliberate: a bf16 tree of this checkpoint is ~17 GB, larger
  than the 10.55 GiB allocatable pool of the board the profile would exist for, so
  `lsxforge` refuses the request before reading a byte
  (`PipelineImplementsProfile`).

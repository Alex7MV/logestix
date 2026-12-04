# granite-switch-4.1-8b — open items

Model: `ibm-granite/granite-switch-4.1-8b` (40 decoder layers + 2 switch-cache slots,
dense + two embedded aLoRA adapters). Report:
`docs/model-reports/2026-12-04-Granite-Switch-4.1-8B-orin-int8-w8a16.md`.

## R27 — the granite-switch converter stages the whole checkpoint in host RAM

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

**Why it is not fixed here**: this run survived (8.86 GiB peak, the tree is 8.7 GB on
disk), so the defect did not block this ingestion. It is a real ceiling on this class of
host, not a theoretical one: an 8B model that needs 8.86 GiB to convert has no headroom on
a 16 GB board, and the 30B sibling certainly cannot be converted here at all.

**Fix shape**: port the qwen fix to this converter — a pre-pass over
`scan_directory()` to count the tensors per group, `maybe_flush(layer)` called as each
group completes (order-independent, so it does not depend on tensor or shard order), and a
draining batch builder. `QwenConversionStats{peak_staged_host_bytes, layers_flushed}` is
the reporting pattern, and two `convert`-labelled tests there pin the peak at
"globals + 2 layers".

**Owner decision needed**: whether to port it now, or leave it recorded until the 30B
sibling is next touched.

## Not open, recorded here for the reader

- **DET-02 red (2/3).** Family behaviour, not a profile or board defect: both
  granite-switch members answer `CRITICAL` where the prompt template says
  `CATASTROPHIC`, on every measured profile. `docs/SELFCHECK_MATRIX.md` §1 records it as
  the *source's* own answer.
- **No `bf16` profile.** Deliberate: a bf16 tree of this checkpoint is ~17 GB, larger
  than the 10.55 GiB allocatable pool of the board the profile would exist for, so
  `lsxforge` refuses the request before reading a byte
  (`PipelineImplementsProfile`).

# Nibbling — open items

Branch `feat/baselabs-nibbling-nvfp4`. Design:
`docs/superpowers/specs/2026-12-26-nibbling-nvfp4-design.md`. Report:
`docs/model-reports/2026-12-26-Nibbling.md` (written after the real-weight
gates).

### NIB1. Nibbling NVFP4 ingestion — residual evidence limitations

The 594B per-expert source cannot be executed on this 32 GiB card, so the
FSI/CODE/DET goldens are **template-derived** (`--template-only` /
`--template-golden`), not source parity. MCP is protocol-defined and TOOL is
contract-defined; both are tokenizer-only captures. The converted artifact is
what the gates measure.

Other explicit non-goals of this ingestion: vision execution, MTP/speculative
decoding, contexts beyond the canonical 2048-token protocol, and any non-NVFP4
profile. Layers 40–47 are deliberately requantized from MXFP8 to NVFP4; the
quality consequence is measured only through the engine gates, not against a
full source forward pass.

Measured results are recorded in the report and in
`docs/SELFCHECK_MATRIX.md`; this file keeps only the limitations that remain
open after the ingestion.

Measured on the `nvfp4` artifact, RTX 5090,
`linux-release-znver4-aocc`:

- SelfCheck Paris x3 bit-exact, `6134d5a7c9941f9d`, top-1 `200001`, `Paris`
  inside the 32-token answer window.
- FSI/CODE/DET/MCP/TOOL 3/3. TOOL is deterministic and exact; MCP is exact at
  the JSON-document level.
- Canonical perf at 2048 tokens: **2.36 t/s** (`perf`, auto policy) and
  **2.33 t/s** (`r3`, `kOff`), TTFT 9008.72/9073.94 ms, average power
  128.51/130.34 W; written by `test_perf_baseline_nibbling` on 2026-12-26.

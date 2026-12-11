# ZAYA1.5-8B-Diffusion — residual NVFP4 expert plane (design)

Date: 2026-12-11
Status: approved by the operator in-session ("делай" after the residual-path
proposal and its measured simulation)

## Intent

Close the FSI-TEST-02 parity failure without leaving the NVFP4-only family
contract and without rewriting the source golden. The measured cause is
accumulated expert-quantization drift across layers 1–39, which flips the first
divergent token after `Balance_Alpha=(((100000000*` from `Rate` (id 21796) to
`1` (id 236770). A source-side simulation of a second NVFP4 plane restored the
exact golden string.

## Goals

- Keep routed experts represented by two NVFP4 planes per projection:
  `base` and `residual = BF16_source - dequant(base)`.
- Decode the residual with the model-neutral NVFP4 GEMV path using
  `acc=true`, so both planes stay in the NVFP4 codec family.
- Keep the artifact loadable when only the base planes are present (legacy
  4-bit-only tree), while requiring all-or-none residual consistency.
- Measure the case on the real artifact in the FSI/CODE/DET/SelfCheck/MCP
  lifecycle, plus a re-seeded perf row and full artifact/verify/report evidence.

## Non-goals

- No higher-precision (BF16/INT8) expert profile and no new codec bit.
- No changes to dense planes, router, tokenizer, CCA geometry, goldens or the
  FSI extraction/canonicalization logic.
- No change to other models.

## Constraints

- Base planes must stay byte-identical to the existing per-expert records.
- Every residual matrix must use the shared `QuantizeSliceBf16Residual` /
  `quantize_residual_tensor_gpu` contract and the existing `ExpertSchema`
  (`NVFP4` dtype), stored under `experts/` so the verifier's reachability rule
  accepts them.
- Residual paths must not collide with layer/expert index recovery and must be
  explicitly loaded; a file the load path cannot reach is forbidden.
- Residual tables must be optional at load time and fully released by `Free()`.

## Approaches considered

1. **Residual NVFP4 planes for all three expert projections (chosen).**
   Measured in simulation at 10.8x lower expert-weight error; restores the
   source answer exactly; remains NVFP4-only; costs +4.53 GB of planes.
2. **Residual only on selected projections/layers.** Cheaper, but the measured
   drift is distributed across layers 1–39; a partial placement would need its
   own calibration and is not justified before measuring the full plane.
3. **Higher-precision expert profile.** Simpler conceptually but violates the
   NVFP4-only profile requirement.
4. **Accept FSI-02 red as profile debt.** Costs a permanent lifecycle failure
   now that a measured NVFP4-only path exists.

## Composition and contracts

- `ZayaExpertWeights`: base (`gate/down/up`) plus `gate_res/down_res/up_res`;
  `Free()` releases all six. `LsxNvfp4Weight` values are uploaded exactly as
  today, one base and one residual record per projection.
- `ZayaLayerWeights`: separate residual `LsxExpertPtrRow` device tables;
  null when absent.
- Converter: writes `experts/layer_<L>/exp_<E>.arrow` (base, unchanged) and
  `experts/layer_<L>/exp_<E>_res.arrow` (residual) with the same ExpertSchema.
  `nvfp4_tensor_count` becomes base+residual matrices; `total_pinned_tensors`
  remains the represented source-tensor count.
- VRAM: `has_residual` returns true exactly for routed expert tensors, so the
  planner adds one additional plane per quantized expert tensor.
- Loader: reads both files; if no residual files exist it loads the legacy
  base-only tree, but a mixture of present/absent residual files is an error.
  `ZayaPinnedWeights::Free()` releases both planes and their tables.
- Inference: for a residual-bearing layer, each base expert GEMV is followed
  by the corresponding residual GEMV with `acc=true` into the same output.

## What is left to the builder

- Exact test matrices for converter residual records, loader compatibility and
  the residual GEMV accumulation.
- Documentation updates: manifest artifact facts, model index, catalogue,
  SelfCheck/FSI rows, R29, model report and perf rows.
- Re-validating the full model label plus the new FSI evidence on real weights.

## Builder check (self-review, no subagent allowed)

The implementation surface is the existing ZAYA converter/loader/inference
plus the shared expert schema and NVFP4 API. No nested subagents are permitted
by `AGENTS.md`. The builder questions that matter are the all-or-none residual
rule, the `nvfp4_tensor_count` accounting change, and whether `artifact.fb`
can declare each residual file as a normal `expert.routed` plane; all three are
covered by the verifier's `experts/` reachability rule and by tests in this
change.

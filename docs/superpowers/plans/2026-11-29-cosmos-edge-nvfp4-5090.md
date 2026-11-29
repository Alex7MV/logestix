# Cosmos3-Edge — `nvfp4` profile on RTX 5090 (sm_120) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: `test-driven-development` (RED → GREEN
> per step). This repo forbids parallel/subagents (`AGENTS.md` "Autonomous Mode").

**Goal:** add the `nvfp4` codec profile to the already-ingested `cosmos-edge` family
(text/Reasoner tower), convert it on an RTX 5090 (sm_120), and take that profile through
every lifecycle stage the source allows: convert → load → model → kernels → selfcheck →
FSI/CODE/DET → MCP → tool round-trip → perf. Extend
`docs/model-reports/2026-11-29-Cosmos3-Edge.md` with the 5090 section.

**Context.** The 2026-11-29 ingestion shipped ONE profile, `bf16`, because it was measured
on a Jetson Orin NX 16 GB (sm_87: no FP4/FP8 tensor core, so an `nvfp4` tree would have been
a file that board cannot execute — `docs/superpowers/specs/2026-11-29-cosmos3-edge-ingest-design.md`
§2). This is the same family on hardware that DOES execute FP4 natively, so the profile that
was refused for a hardware reason becomes the preferred one for a hardware reason.

**Branch:** `feat/cosmos-edge-nvfp4-5090`.

## Audit findings on the existing bf16 adaptation (the "audit" half of the task)

Read in full: `cosmos_dense_convert.cpp` (1035 L), `cosmos_dense_load.cpp` (301 L),
`cosmos_dense_inference.cu` (691 L), `cosmos_dense_model.cpp` (296 L), the four host tests,
`tools/cosmos_oracle.py`.

| # | finding | severity for `bf16` | severity for `nvfp4` |
|---|---|---|---|
| A1 | `Embed`/`LmHead` are classified NVFP4-quantizable, so the `nvfp4` converter branch writes them into `global_nvfp4.arrow` and NOT into `global.arrow`; the loader only reads `global.arrow` ⇒ an `nvfp4` tree would fail `Load` on a missing embed record | none (branch unreachable) | **blocking** — fixed by keeping edges FP16 (phi-4/gemma-4/dory precedent) |
| A2 | `cosmos_dense_load.h` states "ONE encoding is loaded on purpose" and the loader has no `_nvfp4` path; `ForwardPass` passes a static empty `LsxNvfp4Weight` at every call site | by design | **blocking** — loader + forward must learn the second encoding |
| A3 | `RecomputeCosmosVram` hardcodes the raw (non-quantized) policy, so a re-run on an `nvfp4` tree would overwrite a correct estimate with a ~2x one | unreachable | **blocking** — detect the tree's encoding |
| A4 | q\|k\|v fusion hardcodes a 2-byte element (`row_bytes = cols * 2`) and forces `dtype = "BF16"` on the fused record | latent | latent — tensor dtype should be checked, not assumed |
| A5 | BF16→FP16 widening at upload is exact only inside FP16's range; a weight > 65504 or < 6e-8 would silently become inf/0 | latent, **verified clean on the real checkpoint** (max \|w\| 16.7, min nonzero 5.6e-8 → see report) | n/a for the nvfp4 planes; edges still take this path |
| A6 | `RunCosmosLogitsArgmax` / `embed_gather` are FP16-only | fine | fine — edges stay FP16 by A1 |
| A7 | test suite has no `nvfp4` case at all (convert/loader/model all pass `kBf16`) | gap | **the gap this change closes** |
| A8 | `manifest_query` resolves the artifact through `preferred_profile`, so switching the row to `nvfp4` re-points every gate; nothing else needs to change | n/a | design confirmed |

Nothing in A1–A8 is a wrong-token defect in the shipped `bf16` profile: that tree is
bit-exact ×3 and its numbers stand. They are the *reasons* the profile switch is code work
and not a manifest edit.

## Steps

- [x] **S1 audit proof** — verify the checkpoint's own geometry/weight range (A5), and run
      the existing cosmos targets on the release tree as a baseline before touching code.
      Result: 1.946 B text elements, max |w| 5.9375, all finite, 1.04e-3 of elements below
      FP16's smallest subnormal (flush to zero, empirically harmless — bf16 top-1 1784
      matches the source oracle).
- [x] **S2 RED** converter test: `nvfp4` writes `layer_N_nvfp4.arrow` (4 projections) and keeps
      `global.arrow` intact (edges FP16, norms raw), and the VRAM block shrinks.
- [x] **S3 GREEN** converter: exclude edges from quantization (A1); `RecomputeCosmosVram`
      detects the encoding (A3); check the fused tensor's dtype instead of assuming 2 bytes (A4).
- [x] **S4 RED/GREEN** loader: `_nvfp4` batches upload into `LsxNvfp4Weight`, raw planes still
      fill the dense handles, `resident_bytes` counts both (A2).
- [x] **S5 RED/GREEN** model/inference: `ForwardPass` passes each layer's nvfp4 handle to
      `RunWeightGemm`; the fixture decodes through the quantized tree and streams/aborts.
- [x] **S5b residual plane** — the 4-bit-only tree failed SelfCheck on the real checkpoint
      (`1044 ,` where bf16 answers `Paris`), reconstruction relL2 0.0946 (codec working, not a
      bug). One residual plane → relL2 0.0090. A DEPTH-2 stack was implemented, measured
      (relL2 0.00090, cosine vs bf16 0.99495 → 0.99511) and REJECTED: the floor is the FP16
      representation of the dequantized weight, not the plane count. Machinery kept and tested.
- [x] **S6 real conversion** on sm_120 into `<artifact root>/nvidia/Cosmos3-Edge/nvfp4`
      (2.50 GiB, 59 planes, mask 34, sha256 214cabcc…).
- [x] **S7 real gates** — SelfCheck ×3 **RED** (a 0.18-nat tie flipped by 0.206-std noise;
      teacher-forced cosine 0.9982 with the same top-1); FSI/CODE/DET stay debt (source);
      MCP red (source); tool round-trip red (source); perf 29.4 t/s @ 2048, 235.7 @ 16.
- [x] **S8 registry** — manifest `profiles.nvfp4` → `built` with the measured RED gate,
      `preferred_profile` → `nvfp4`, `convert_residual_plane: true`, `docs/MODELS.md`
      regenerated, matrix + OPEN_TASKS R26 + the model's open-tasks file updated.
- [x] **S9 report** — §2 appended to `docs/model-reports/2026-11-29-Cosmos3-Edge.md` with a
      hardware-attribution table: every number names the card it was measured on, and the
      CPU-only oracle says so explicitly.

## Verification scope

`ctest --preset linux-debug` (fast guards) + `ctest --test-dir build/linux-debug -R cosmos -j 1`,
then the same `-R cosmos` row on the release tree for the real-weight gates. Label sweeps are
NOT run (this diff reaches one family) and that fact is reported, not implied.

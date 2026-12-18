# Phase 3 closed: AttnRes depth mixer + conversion kernels + dedup_scan tool

Date: 2026-11-20
Branch: `refactor/dedup-audit-2026-11`
Plan: `docs/superpowers/plans/2026-11-20-dedup-full-audit.md` (Task 1–3),
replaces `2026-11-03-dedup-phase3-kernel-primitives.md`.
Design: `docs/superpowers/specs/2026-11-20-dedup-full-audit-design.md`.

## What was done

### Task 1 — the `tools/dedup_scan.py` tool

The reference meter for the duplication residue (read-only, always exit 0):
normalised bodies of `__global__` kernels (174→180 `.cu/.cuh`) and host
functions, grouping byte-identical bodies **ignoring the name** (the old scan
grouped only same-named bodies and therefore missed renamed copies).
Unit test `tools/test_dedup_scan.py` (6 cases, ctest `test_dedup_scan`,
label fast) pins the grouping rules on synthetic fixtures.

Baseline (main @ 911ba823): **52 kernel groups / 929 extra lines,
26 host groups / 1271 lines**.

### Task 2 — `depth_mix_kernel` → `lsx_kernels_attnres.cuh`

- Neutral kernel `kernels::AttnResDepthMixKernel<MaxSrc>`; the `<64>` (alice)
  and `<16>` (kimi-k3) instantiations keep the shared-memory layout
  byte-for-byte.
- **Deviation from the old plan (recorded in the design):** the move into
  `lsx_attn_inference.cu` cannot be verbatim — alice/kimi-k3 live in
  `-fmad=false` TUs while `lsxcommon_qwen_cu` has contraction enabled.
  Therefore the header is included by the family TUs, and every `+`/`*`/`/`
  is replaced with `__fadd_rn/__fmul_rn/__fdiv_rn` (flag-independent,
  `lsx_kernels_*.cuh` pattern). `_block_sum` is taken from kimi's variant with
  the trailing `__syncthreads()` (adds a barrier, not a value).
- Family guards (`n_sources > 64`, `n_src <= 0 || n_src > 16`) stay in the
  family launchers; error codes unchanged.
- Provenance: line-by-line diff of the source body against the neutral one —
  `/mnt/fast_storage/tmp/dedup-audit/depthmix-provenance-diff.txt`
  (only the sanctioned deltas: `*_rn`, `MaxSrc`, `scratch[256]`=kBlock,
  trailing barrier, name/formatting).
- Test `tests/test_attnres_kernels.cu` (FMAD_OFF, label inference):
  double-precision CPU reference, `n_src ∈ {1,3,5,cap}`, `hidden ∈ {8,32,64,2048}`.

### Task 3 — conversion kernels → `lsx_kernels_common.cuh`

One grid-stride `int64_t` kernel per direction (template `SrcT/DstT` with
defaults — weak linkage, otherwise multiple definition of the host stub at
link time):
`F32ToF16Kernel`, `F16ToF32Kernel`, `F32ToBf16Kernel` (`_rn`),
`Bf16ToF16Kernel`, `Bf16ToF32Kernel`, `F16ToBf16Kernel`.

Removed 29 family copies in 12 files: gigachat×2, glm-flash, mistral,
mistral-large4, xing, nemotron×2 (argument order `(src,n,dst)` preserved at
the call sites), qwen-exp, deepseek `load.cuh` pair (static kernels in the
header), deepseek pipeline pair (`half_to_float_f2h_kernel`).

**Deliberately kept:** glm-flash `bf16_to_f16` (uint8 input — different
signature), `flash_f16_to_f32` (scale argument), `scale_f32_to_f16`
(multiplication — not a cast), deepseek `clamp_*` (clamp — not a cast),
deepseek `silu_mul` (asymmetric clamp, recorded in `lsx_kernels_act.cuh:14`).

Test `tests/test_kernels_common.cu` (label inference): all 6 directions ×
`n ∈ {1,255,1024,100000}` with capped grid 1024 (grid-stride coverage),
bitwise comparison against host intrinsics; a separate `n=0` contract case
(launchers guard `n<=0 → cudaSuccess` without launching).

## Verification

- Level 0: provenance diffs attached (see above); `dedup_provenance.py` for
  point moves reports "missing 0" on the source kernels.
- Level 1: debug build 0 new warnings; `test_attnres_kernels`,
  `test_kernels_common`, `test_alice_moe_kernels`, `test_kimi_k3_kernels`
  PASS; fast sweep 155/156 (the only failure — `test_gpu_perf`, a VRAM probe
  sensitive to parallel GPU tests; passes alone, a pre-existing
  flake-sensitivity, files untouched).
- Level 2: see the final audit report
  (`2026-11-20-dedup-full-audit-closed.md`) — the shared bitwise barrier
  release-znver4-aocc for all phases.

## Numbers (dedup_scan tool, before/after the whole cycle)

| metric | baseline | after |
|---|---|---|
| kernel groups | 52 | 21 |
| extra kernel lines | 929 | 578 |
| host groups | 26 | 8 |
| extra host lines | 1271 | 239 |

The remainder is explained in the final report (deepseek flash/pro pairs —
phase 2 blocker; gemma-dense↔muse — different `-fmad` flags and different
combine/split bodies; passport checks and delegates — deliberately family-side).

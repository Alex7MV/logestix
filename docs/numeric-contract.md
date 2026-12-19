# Numeric & Reproducibility Contract

Status: accepted (2026-09-15)
Owner: operator (FSI product requirements); engineering enforces

This document defines, once, what numerical guarantees the engine makes,
which techniques each guarantee allows, and how each is verified. Any
kernel/feature decision is taken against this contract instead of being
re-litigated per task.

## 1. Reproducibility levels

| Level | Guarantee | Not guaranteed |
|---|---|---|
| **R3 — golden** | Same build + same input + fixed PRNG seed ⇒ bit-identical `final_logits` across ≥3 runs **and across the supported GPU-model set of one `HardwareTarget` group** (e.g. RTX 5090 and RTX 5060 Ti, both `nvidia:sm_120`), and the generated token sequence equals the model's expected golden sequence. | Cross-toolchain bit-identity; bit-identity on hardware outside the supported set; bit-identity **across target groups** (see §1.1 item 4). |
| **R2 — deterministic** | Same build + any supported GPU model + same input ⇒ bit-identical output across runs. No golden-token requirement. | Equality with the R3 reference; cross-toolchain. |
| **R1 — tolerance** | Output deterministic per run; numeric deviation from the R3 reference bounded by a declared tolerance and quality-validated on an eval set. | Bit-identity; cheap regression detection. |

R3 is the FSI default. R2/R1 are opt-in and must never be a silent default.

### 1.1 R3 GPU-model independence — mandatory engineering requirements

R3 spans GPU models **within one supported target group** (different SM counts,
clocks, board SKUs — e.g. a 5090 and a 5060 Ti, both `nvidia:sm_120`), so the
numeric result must not depend on device properties. Mandatory for any C-exact
kernel:

1. **No heuristic/library algorithm selection.** cuBLAS/cuBLASLt heuristics may
   pick a different algorithm per device (SM count, clocks, workspace). C-exact
   paths must use our own kernels with fixed geometry, or a pinned deterministic
   algorithm verified bit-identical across every model of the target group.
2. **Device-independent reduction trees.** Reduction/split-K geometry must not
   depend on `#SMs` / `multiProcessorCount` / clocks / occupancy APIs.
3. **No atomics in the reduce path** (or a fixed serialization order).
4. **No device-conditional numeric path *within a target group*.** TC-vs-scalar,
   arch-specific kernels, or capability probes must not select differently across
   the models of ONE `HardwareTarget` group (a probe may gate *perf*, never
   *numerics*).

   **Amended 2026-11-28 (codec contract, design §4).** A *target capability* —
   the hardware codec set, `SupportedCodecs(HardwareTarget)` — may select a kernel
   *family*, and therefore the arithmetic a model runs on. That is not a licence
   for device-property dependence; it is the recognition that two devices in
   different target groups are not asked to produce the same bits:

   | pair | R3 relationship |
   |---|---|
   | `sm_120` ↔ `sm_121` (5090, 5060 Ti) | **one group** — R3 holds across it, unchanged by this amendment |
   | `sm_86` ↔ `sm_87` (3090, Orin NX/Nano) | **one group** — R3 holds across it |
   | `sm_86` ↔ `sm_120` | **not an R3 relationship** — unless both run the same codec profile. Both executing the `bf16` profile (f16/bf16 `mma.m16n8k16` with f32 accumulate, reduction geometry fixed by problem shape) IS one group; an NVFP4 artifact on one and a bf16 sibling on the other is not |
   | `cpu:*` ↔ any GPU | not an R3 relationship (no CPU inference kernels exist) |
   | `hybrid-cpu-expert` ↔ `nvfp4` of the SAME model | **not R3** — a declared **R1** class, §1.2 below |

   The rule the table encodes: **a target capability may select a kernel family;
   within a family, no device property may select numerics.** Everything else in
   §1.1 is unchanged — within a group, items 1, 2, 3 and 5 still bind exactly as
   written.

   Consequence for the gates: a codec profile's goldens are captured **on that
   profile** (design §4), so an artifact's FSI/CODE/DET goldens belong to
   `(model_type, profile)`. A profile that no golden was captured for is
   *declared debt* (`docs/OPEN_TASKS.md`, item `K`), never an implicit pass.

   **`int8-w8a16` (declared 2026-11-30, plan Tasks 17–20).** W8A16 is weight-only
   quantization: activations stay f16/bf16, the int8 weight is dequantized with
   one f32 scale per output row, and the accumulator is f32. Both kernels are
   deterministic by construction — the decode GEMV keeps `RunLxGemmVec`'s fixed
   warp-per-row geometry and the prefill GEMM uses ONE tile (M64/N64/K32,
   cp.async-staged, `mma.sync.aligned.m16n8k16`) shared by every target the build
   can emit, so no device property selects an accumulation order. It is therefore
   **C-exact within its target group** for §2's bit-reproducibility clause (≥3
   runs, and across `{sm_86, sm_87}`). Against a differently-tiled path (the fp32
   GEMV) the difference is the f16 weight tile the MMA requires: measured 3.2e-4
   relative L2 on random scales, bounded at 1e-3 by
   `tests/test_gemm_w8a16.cu`, and 0 when the weights are f16-exact. Its goldens
   are `<model_type>@int8-w8a16.json` per the rule above; until one is captured
   the gate reads the historical file and its log line says so.
5. **Deterministic launch shapes.** Grid/block sizes fixed by problem shape, not
   by device properties.

### 1.2 `hybrid-cpu-expert` — the declared R1 class (2026-12-01)

When the routed-expert FFN is split between the device and the host
(`lsxcommon::cpu::moe::RunRoutedMoeHybrid`, design
`docs/superpowers/specs/2026-11-30-host-cpu-moe-backend-design.md`), a layer's
experts are computed in two places, so the run can no longer be bit-identical to
the GPU-only `nvfp4` path. That is stated here as a class instead of being left
undefined by the `cpu:* ↔ any GPU` row above.

| property | guarantee |
|---|---|
| class | **R1** — deterministic per run, not bit-identical to the `nvfp4` reference |
| determinism | bit-identical across repeats **and across pool sizes**: a row is owned by one thread and the reduction order inside it is fixed (`test_cpu_moe_expert`, pools 1/2/8/24/64/80) |
| accuracy | `rel-L2(final_logits)` vs the `nvfp4` reference **≤ 5e-3** |
| **gate parity (mandatory)** | **top-1 and top-5 identical** to the `nvfp4` reference on every gate prompt; FSI/CODE/DET/MCP verdicts unchanged |

**Why 5e-3 and not 1e-4 — the measured history.** The bound was set to what the
two implementations actually achieve, and the measurement is the argument:

| build | rel-L2 on GigaChat4-708B | top-1 | top-5 |
|---|---|---|---|
| first working hybrid | 2.78e-02 | match | **mismatch** |
| `silu` written as `v * (1/(1+exp(-v)))`, the device's exact form | 4.77e-03 | match | match |
| the same, with the device's 32-lane chunk/warp reduction | **4.70e-03** | match | match |

The two remaining differences are legitimate implementation choices, not defects:
the host kernel walks 32-element chunks with a balanced shuffle-down tree in
AVX-512 lanes, the GPU one uses warp shuffles, and each accumulates its two
per-element chains in its own order. Replicating the GPU's instruction-level
order on the host was tried and is what the 1.48e-02 row cost. A tighter bound
would therefore be a promise that the host path can only keep by not being a host
path.

**The gate parity is what makes this class usable.** 4.7e-03 of rel-L2 on logits
that span ±25 is a 0.19 % perturbation; top-1 and top-5 agreeing means the model
answers what the reference answers. A future change that widens the bound must
re-measure and re-state it here — a bound nobody re-measures is a bound nobody
enforces.

**Mistral 5 Flash (`mistral-5-flash-422b`, 2026-12-18) — re-measured and
re-stated.** The second family wired to the seam carries a latent shortcut MoE
(latent 1536 → 7168 → 1536, top-10, clamped relu2 at clamp 16, F32 down rows)
and the seam was extended for it without changing the class: `MoeShape` gained
`relu2_clamp`, `down_f32_rows` and `fast_dot`; the seam gained a `WeightedSumF32Fn`
for the f32 device hit rows, a prepared `RoutedMoeHandoff` (the caller stages
ids/coeffs/f16 activation on its own stream and the seam skips its D2H
rendezvous), and a batched CPU dispatch (one pool run for all top-k up rows and
one for all output rows); `RowDotFast` is the tolerance-class vector-accumulate
dot (deterministic per host and across pool sizes, 1.9e-7 rel-L2 from the
device-order `RowDot`, 3.7× faster).

The 5e-3 figure above is the **GigaChat4-708B probe's** value (an unframed
`The capital of France is` prompt, a handful of decode steps). Measured on
Flash, RTX 5090, same build, device placement vs `LSX_CPU_MOE=all-cpu`:

| measurement | value |
|---|---|
| single-expert up/down output rel-L2 vs the device expert batch | 4.5e-08 |
| per-layer routed output rel-L2 (first decode step, 36 MoE layers) | 3.7e-07 … 7.6e-02, median ~5e-04 |
| final-logits rel-L2, framed Paris probe, 2-token window | 6.4e-02 |
| final-logits rel-L2, framed Paris probe, 128-token SelfCheck window | 2.6e-02 |
| top-1 and top-5 at both windows | **identical** |
| generated text over the 128-token window | identical |
| FSI / CODE / DET / MCP verdicts under the host placement | 3/3 each, unchanged |

The drift is a chain of f16 rounding boundaries (the up output → activation →
f16 cast of the latent input): one flipped half bit in a 7168-wide mid row is
~1e-4 on that layer's routed sum, and over a framed prompt plus decode steps
the residual stream compounds it. It is the same mechanism the 708B row
describes; the 708B probe simply ran fewer steps. The declared bound for the
class is therefore stated per probe depth: **≤ 5e-3 at the canonical short gate
probe, and at the Flash framed SelfCheck window 2.6e-2 with top-1/top-5 and the
generated text identical**. The mandatory criterion — top-k parity and unchanged
gate verdicts — holds for both.

**Feynman-0-Flash (`feynman-0-flash`, 2026-12-19) — the bit-exact instance.**
The GLM-5.3-Flash sibling reproduces the device batched GEMV on the host instead
of approximating it: `RowDotShuffle` walks `nvfp4_gemv_math.cuh::GemvDotRow` in
the device's own order (one accumulator per lane, even-then-odd elements, plain
non-contracted multiplies, the shuffle-down tree, then the ascending KP sum), and
the host SwiGLU indexes a 65 536-entry `g/(1+expf(-g))` table computed once by
the device `expf` (hardware MUFU.EX2, which `std::exp` cannot reproduce
bit-for-bit). With the ordered device join, the host placement is therefore
**bit-identical** to the `nvfp4` chain, not merely R1: the 2-token device-vs-
`all-cpu` and device-vs-auto probes are `relL2 = 0`, `maxabs = 0`, and the
`all-cpu` SelfCheck hash equals the device hash `489da843260a38aa` across three
cycles. FSI/CODE/DET/MCP are 3/3 under automatic placement and all 11 model
targets pass on the 2026-12-19 tree. The tolerance-class `RowDotFast` is
explicitly rejected for this family: at 2048 tokens it reaches 40.5 t/s but its
all-cpu final-logits rel-L2 is 0.166 and FSI fails under automatic placement
(the fast path is the R1 class above; the exact path is the production one).
The measured exact throughput is 28.81 t/s (28.794 on the repeat) at the
canonical 2048-token protocol.

Any kernel that cannot meet the rules of §1.1 is C-fast by definition.

## 2. Numeric classes

Two implementation classes, named in code and in every kernel's header:

- **C-exact** — every kernel preserves the R3 token output, and its logits are
  **bit-reproducible for the declared reference path** (identical across ≥3 runs
  and across the models of one target group) — not necessarily bit-equal to the
  optional `kOff` scalar path. Allowed: bf16/fp16 activations, weight-only
  quantization, fused kernels with a strictly fixed and invariant accumulation
  order, exact-verify speculative decoding, CUDA graphs / PDL / multi-stream that
  do not reorder numerics, TMA staging. Explicitly required: deterministic GEMM
  execution paths (e.g. forced deterministic cuBLAS tiling, static workspace size
  allocation, and banned dynamic autotuning/heuristics across execution
  environments).
- **C-fast** — tolerance-class. Allowed (in addition): activation quantization
  (NVFP4/FP8/two-term), tensor-core W4A4/W8A8, arbitrary split-K / reordered
  accumulation, batch-shape-dependent kernels.

Forbidden in both unless the class explicitly changes: non-deterministic
atomics in the reduce path, unseeded stochastic ops.

## 3. Decision rule (the point of this document)

1. A proposed optimization is classified **before** implementation:
   - If it preserves the golden tokens and exact bit-wise logits ⇒ **C-exact**,
     may be default.
   - If it changes numerics in a way that can alter tokens **or drift bits due
     to accumulation reordering** ⇒ **C-fast**, must be opt-in and
     quality-validated.
2. "Preserves golden tokens" is not argued analytically — it is proven by the
   model's R3 selfcheck (golden set) and the regression guards.
3. **Toolchain clause:** any update to the compiler, CUDA Toolkit, or core build
   toolchain is treated as a code change and requires a full re-validation of
   the R3/C-exact status.
4. FSI-facing default paths are **R3**: the production path (default `kAuto`,
   including its tensor-core fast-math kernels) must be deterministic,
   device-independent (§1.1) and golden-token-correct; its own logits are the R3
   reference. `--bit-exact` (`FastMathMode::kOff`) is an **optional strict
   scalar mode** for verification/audit, not a required default, and it is not
   bit-equal to the production path.
5. Enabling any C-fast path requires: (a) explicit operator opt-in, (b) a
   quality harness result, (c) a tolerance bound recorded.
6. **Workspace & Allocation Invariance:** to guarantee R3 across the supported
   GPU-model set, kernels must not alter execution paths based on runtime
   host/device memory availability. All GEMM operations must use explicit,
   fixed-size workspace bounds.

## 4. Verification obligations

- **C-exact**: the existing SelfCheck harness — golden token sequence and
  bit-identical `final_logits` across ≥3 cycles (per model, `SKIP_RETURN_CODE 4`
  without vault). Any C-exact kernel change must keep it green. **Cross-model:**
  the harness must run on every GPU model of the target group it claims, with a
  recorded cross-model diff; a kernel is C-exact only if it holds across that
  whole group. A claim over a SECOND group (e.g. `{sm_86, sm_87}`) is a separate
  obligation, discharged with that group's own goldens — see §1.1 item 4.
  Exception: for speculative decoding, `final_logits` bit-identity is enforced
  only for the accepted (actually generated) tokens.
- **C-fast**: (a) device-parity vs the C-exact path within the declared
  tolerance; (b) the quality harness (A/B eval, e.g. GSM8K/MMLU subset) within
  the declared delta; (c) a perf baseline entry.
- A quality harness does not yet exist; building it is the precondition for
  promoting any C-fast path (see §7).

## 5. Worked example (why this document exists)

- Kimi W4A4/A8/two-term TC paths: **C-fast**. They are deterministic but change
  the greedy token sequence (golden flipped), so they cannot be R3/default.
  Correct classification: opt-in C-fast, blocked from default by the contract —
  not a bug to keep chasing.
- Spec-decode with exact verify: **C-exact** (accepted tokens equal greedy
  bit-for-bit). Allowed as default.
- Default `kAuto` (tensor-core fast-math) vs `--bit-exact` (`kOff`): **both
  C-exact** — each is deterministic, device-independent and golden-token-correct.
  They are distinct numeric paths (different bits); the production (`kAuto`) path
  is the R3 reference, and `kOff` is the optional strict scalar mode.
- Fused FP4→bf16 dequant with bf16 activations: **C-exact** if it is
  deterministic, device-independent and golden-token-correct (its own path then
  is the reference); **C-fast** otherwise.

## 6. Conversion parity vs the source artifact (offline quantization)

Runtime reproducibility (§1) is about *the same artifact* producing the same
output. A separate question is whether the converted artifact reproduces the
**source** model's output — the question the FSI/CODE/DET gates probe. This
section fixes how to classify the answer so it is not re-litigated per model.

**Two guarantees, not one.**

- **Artifact determinism** — same converted model + same prompt ⇒ byte-identical
  output. Holds by construction (fixed offline conversion, R3 runtime); DET
  verifies it. A divergence here is a bug.
- **Source parity** — converted model's greedy token equals the source model's.
  **Not guaranteed by quantization; bounded only by the format's error.** The
  gates go red where that bound is exceeded at the decision margin.

**Mechanism.** Converting a BF16/FP8 source to NVFP4 re-rounds every weight by up
to half an E2M1 ulp and re-encodes the block scales to E4M3. At a token where the
source's top-2 logits sit within the per-block error, the quantization noise
decides the argmax. This is not a codec defect: the E4M3FN codec is verified
bit-identical to `cuda_fp8` / `torch.float8_e4m3fn`.

**Correction taxonomy — by cause, not by symptom:**

1. **Codec / encoder bug** ⇒ fix the codec. (Granite's tool round-trip recovered
   exactly this way after the E4M3FN subnormal alignment.)
2. **Near-tie below the format noise floor** ⇒ no codec change recovers it. The
   only levers are *precision allocation*, not corrections: (a) take the
   responsible tensor out of NVFP4 (router / embed / lm_head / norms / small
   projections — the pattern already used by `alice` and `xing`), or (b) finer
   block-scale granularity. Both change the artifact and cost size/speed.
3. **Biasing the quantizer to reproduce the source's argmax** ⇒ overfitting to a
   test set; forbidden as a general policy.

**Decision rule.** Measure the source logit margin at the deciding token. If the
margin ≲ the block error ⇒ inherent, document the deviation (live cases: gemma
FSI/CODE §J, phi-4 DET §O, GLM-5.3-Flash FSI §P of `OPEN_TASKS.md`). If the
margin is large and a flip is present ⇒ treat it as a bug/precision defect and
fix it. Never tune per prompt.

**Non-monotonic caveat.** Lower noise does not monotonically restore parity — a
near-tie can land either way — so parity itself is never *guaranteed*; the only
guarantee is that more precision puts the noise floor below more margins.

**Consequence.** Once real encoder bugs are fixed and precision has not been
deliberately raised for a tensor, the residual flips are a stable, deterministic
property of *that specific converted artifact*. The resolution is either a
documented deviation or a re-conversion with raised precision for the
responsible tensor — decided by the margin rule above.

## 7. Open operator decisions

- Confirm the R3 supported GPU-model sets. Current groups: `nvidia:sm_120`
  {RTX 5090, RTX 5060 Ti} — measured; `nvidia:sm_86` {RTX 3090} and
  `nvidia:sm_87` {Orin NX 16 GB, Orin Nano 8 GB} — **open**: the artifact exists
  for neither, so the cross-model claim for that group is not yet discharged
  (Branch 2, plan Task 16). Adding a model to a group requires cross-model
  selfcheck evidence and a §1.1 audit before the claim extends to it.
- Is a C-fast mode ever exposed to FSI customers, or is C-exact the only
  shippable class?
- Approve building the quality harness (precondition for any C-fast promotion).

## 8. Non-goals

- Bit-identity on hardware **outside** the supported GPU-model sets, and
  bit-identity **between** two groups whose hardware executes different codecs.
- Batch-invariance (single-stream engine; no batch composition to be invariant
  to).

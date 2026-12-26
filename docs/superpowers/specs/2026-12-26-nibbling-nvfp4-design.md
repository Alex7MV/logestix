# Nibbling NVFP4 ingestion — design (2026-12-26)

Approach **A** was selected by the operator on 2026-12-26. This document is the
implementation design for `baselabs/nibbling` on the RTX 5090 workstation.

## Intent

Adapt `baselabs/nibbling` into logestix as a text-only member of the existing
`inkling` family, with the `nvfp4` codec profile only. Reuse the verified
Inkling-2 attention/MoE semantics and kernels, add a Nibbling-specific identity
and converter for its per-expert checkpoint layout, and carry a **second
resident NVFP4 plane** (the residual `w - dequant(base)`) on every quantized
resident dense projection.

The lifecycle target is complete: convert → load → model → kernels → SelfCheck
(Paris, ≥3 bit-exact cycles) → FSI/CODE/DET/MCP/TOOL gates → native tool
round-trip → seeded perf row at the canonical 2048-token protocol → model
report. A gate that cannot be captured from the 594B source must be declared as
debt, never rewritten as a pass.

## Stage 0 findings

### Classification

**Sibling variant of Inkling-2-Small, not a new architecture.**
`baselabs/nibbling` is a post-train of `thinkingmachines/Inkling-2-Small` with
the same text geometry and tensor semantics. It gets its own model row,
frozen passport and class because its identity and one semantic constant
differ, but it reuses the Inkling-2 loader/kernel machinery.

Source identity:

| field | value |
|---|---|
| `architectures[0]` | `Inkling2ForConditionalGeneration` |
| `model_type` | `inkling2_mm_model` |
| proposed registry key | `nibbling` |
| family / variant | `inkling` / `nibbling` |
| source store | `baselabs/nibbling` |

The unusual source `model_type` is declared in `source_class`; it must not be
"corrected" to Inkling-2-Small's `inkling2`.

### Geometry and semantics

| field | Nibbling value | Inkling-2-Small |
|---|---|---|
| hidden / layers | 4608 / 48 | same |
| heads / KV heads / head_dim | 48 / 8 / 128 | same |
| vocab / unpadded | 201024 / 200058 | same |
| routed experts / top-k / shared | 384 / 8 / 0 | same |
| MoE intermediate | 2304 | same |
| sliding window / full layers | 1024 / `{5,11,17,23,29,35,41,47}` | same |
| AttnRes | block 6, full layers use 3 queries | same |
| relative bank | `d_rel=16`, `rel_extent=1024`, no RoPE | same |
| expert activation | softcapped SwiGLU 4.0 / 25.0 | same |
| final logit softcap | 30.0 | same |
| `log_scaling_n_floor` | **8192** | **128000** |
| `log_scaling_alpha` | 0.1 | same |
| EOS / alternate stop / BOS / pad | 200006 / 199999 / none / none | same |

The log-scaling floor is a frozen constant, not a runtime config read. It is
the semantic reason this row cannot be an alias of `inkling-2-small`.

### Source layout differences

The Nibbling release stores routed experts **per expert**, not as fused
`w13_weight`/`w2_weight` slabs:

- NVFP4 layers 0–39, for each expert:
  - `w1.weight` U8 `[2304,2304]`, `w1.scale` F8_E4M3 `[2304,288]`,
    `w1.amax` F32 `[1]`;
  - `w3.weight` U8 `[2304,2304]`, `w3.scale` F8_E4M3 `[2304,288]`;
  - `w2.weight` U8 `[4608,1152]`, `w2.scale` F8_E4M3 `[4608,144]`,
    `w2.amax` F32 `[1]`;
  - `w13.outer_scale_denominator` and `w2.outer_scale_denominator` F32 `[1]`.
- MXFP8 layers 40–47, for each expert:
  - `w1`/`w3` F8_E4M3 `[2304,4608]`, `w2` F8_E4M3 `[4608,2304]`;
  - U8 UE8M0 scales per 32 values;
  - `w1.amax` and `w2.amax`.

There is no `w3.amax` in the release. `w3` uses the `w1` global scale, matching
the fused `w13` scale shared by gate and up in the parent checkpoint. The
converter must verify the scale invariant on real tensors instead of assuming
it.

The non-expert tensors keep the Inkling-2 names and shapes. `hf_quant_config.json`
still describes the fused `w13`/`w2` names, so the converter must reconcile the
config's codec split with the observed per-expert names.

### Ballast and tokenizer

- Vision: 422 tensors, stripped and counted, never applied.
- MTP: separate `mtp.safetensors`, 5 layers, stripped and counted, never
  applied.
- Tokenizer: tiktoken BPE, `tokenizer_kind = 2`, same family path as
  Inkling-2-Small. The chat template is Nibbling's own and must be used for
  framing/tool tests; tool-call rendering follows the template's native
  `<|content_invoke_tool_json|>` form with the tool name in the header.

### Feasibility (RTX 5090, 32 GiB; host 768 GiB)

The source is 367 GB. The expected artifact is smaller than the parent because
the eight MXFP8 expert layers become NVFP4. Routed experts remain host-mmap
views through the neutral `ExpertStore`; only the dense plane and the active
expert working set consume VRAM.

The resident dense plane is deliberately **NVFP4 base + NVFP4 residual** on the
attention projections, not BF16. Embed/unembed stay FP16, and all norms,
routers, AttnRes queries, relative banks, clip scales and convolution taps stay
in their source precision. This is the "second resident NVFP4 layer" required
by the operator.

The 594B source cannot be executed from a single 32 GiB card with the normal
HF path. Source-derived FSI/CODE/DET goldens require an offload/fused-reference
path; if that is not practical, the gap is recorded as `golden_debt` and the
report states it explicitly. MCP/TOOL goldens are tokenizer/contract-defined
and must be captured.

## Approaches considered

1. **Sibling variant with shared Inkling-2 engine and a Nibbling converter
   (chosen).** New registry row, passport, model class, converter options and
   loader path. Reuse the existing attention/MoE kernels and generation
   pipeline by extending their weight structures with optional NVFP4
   base/residual dense planes. Lowest risk to Inkling-2-Small: its artifacts
   keep the existing FP16 dense path because the new members stay null.
2. **Reuse Inkling-2-Small unchanged and only repack experts.** Rejected:
   leaves dense weights BF16 and has no second resident NVFP4 plane; also
   cannot represent the 8192 log-scaling floor under a distinct identity.
3. **New standalone family with copied loader/kernels.** Rejected: duplicates
   a verified 48-layer engine for a model whose only semantic delta is one
   constant and whose source layout is a converter concern.

## Design

### Identity and registration

- `models/baselabs/nibbling.json`, key `nibbling`, display `Nibbling`, family
  `inkling`, variant `nibbling`.
- `model_class`: `InklingMoeNibblingModel`, header
  `inkling_moe_nibbling_model.h`.
- Frozen passport `libs/lsxcommon/src/inkling_moe_nibbling_constants.h`,
  namespace `lsxcommon::inkling::nibbling::frozen`. The geometry constants
  match Inkling-2-Small; `kLogScaleFloor = 8192`, `kModelType = "nibbling"`,
  `kSourceModelType = "inkling2_mm_model"`.
- Format tag `logestix-nibbling-nvfp4`, forge flag `--nibbling`, vault
  `baselabs/nibbling`, env `LSX_TEST_NIBBLING_ROOT`.
- `lifecycle_tu`: the Nibbling model TU and the shared Inkling inference
  pipeline TU. The fast-math consumer list names the Nibbling model TU.

### Converter

Extend the Inkling converter with an options-driven Nibbling entry point rather
than forking a second 1000-line converter:

- `ConvertInklingModel(input, output)` keeps its current defaults and behavior.
- `ConvertNibblingModel(input, output)` selects:
  - per-expert source layout (`experts.<e>.w1/w2/w3`);
  - all routed experts emitted as NVFP4;
  - dense resident projection quantization to NVFP4 base + residual;
  - Nibbling model/card identity.

Per-expert source handling:

- NVFP4 layers: de-interleave gate/up rows exactly as the parent converter
  does for fused `w13`; `w1` and `w3` are already separate in Nibbling, so the
  converter must preserve their row order and pair each with its own scales.
  `w3_global_scale = w1.amax / denominator`; `w2` uses its own amax.
- MXFP8 layers: dequantize E4M3 with the UE8M0 per-32 scale and requantize to
  NVFP4 through `gpu::quantize_tensor_gpu`. This is a deliberate profile
  decision (approved approach A), not a claim that 4-bit is free: the report
  must measure/record the quality consequence.
- Dense resident projections (`wq`, `wk`, `wv`, `wo`, `wr`, `attn_gate`, and
  full-layer `k_sconv.weight_proj` / `v_sconv.weight_proj`): quantize to
  NVFP4 base via `quantize_tensor_gpu`, then emit `<name>.res.{packed,scales,
  global_scale}` via `quantize_residual_tensor_gpu`. Norms, routers, sinks,
  relative banks, clip scales, conv taps, AttnRes queries, embeddings and the
  LM head are never quantized.
- Write `residual: true` (or the repo's equivalent field) into the index and
  set the VRAM policy's `has_residual` for exactly those dense projections.
- Synthetic converter tests use a Nibbling-layout fixture (per-expert names,
  both source codecs, raw side tensors, globals, vision ballast) and assert:
  base+residual records exist, residual improves reconstruction by ≥2×,
  no residual appears on excluded tensors, and MXFP8 layers become NVFP4.

### Loader and resident weights

Extend `InklingLayerWeights` with optional NVFP4 base and residual members for
the dense projections. The existing FP16 members remain for Inkling-2-Small;
exactly one encoding is populated per artifact.

`LoadInklingPinnedWeights` gains a Nibbling path selected by the presence of
`layer_<l>_nvfp4.arrow`:

- load `<name>` and `<name>.res` through `LoadDenseNvfp4BatchViews` and the
  shared `UploadNvfp4Weight` helper;
- leave the corresponding FP16 member null;
- account both planes in `resident_bytes`;
- free both planes in `FreeInklingPinnedWeights` (the residual must not leak
  into the next model load).

`InklingTopologyMatchesFrozen` is parameterized by passport (or gains a
Nibbling sibling) so a Nibbling artifact must match `kLogScaleFloor = 8192`
and the Nibbling identity. A frozen mismatch fails `Load`.

### Inference

`Proj` in `inkling_moe_inference_pipeline.cu` dispatches per projection:

- NVFP4 base present: `RunLsxNvfp4Gemm(..., acc=false)`;
- residual present: a second `RunLsxNvfp4Gemm(..., acc=true)` into the same
  output buffer;
- otherwise the existing FP16 GEMV.

There is one stream, no per-token `cudaDeviceSynchronize`, and the existing
AttnRes/KV/conv/MoE arithmetic is unchanged. The residual is applied to the
resident dense projections only; streamed routed experts use their single
NVFP4 plane, so expert read volume is not doubled.

### Model class and lifecycle

`InklingMoeNibblingModel` mirrors the Inkling-2-Small model contract:

- `LsxFastMathScope(EffectiveFastMathMode(cfg_))` in its own `Infer`;
- `RunUnderResidencyLock` around the whole decode;
- `GenerationStream` with one `Emit` per token and `req.abort_flag`;
- `AcquirePermanentWeights` in `Load`, `TeardownContext()` in
  `TeardownWeights`, complete `InferenceResult` including
  `weight_resident_bytes`;
- native `BuildConversationInputIds` / `ParseToolCalls` verified against the
  Nibbling chat template, with a synthetic-tokenizer `fast` test.

### Tests and lifecycle gates

TDD is mandatory: every production change starts with a failing test.

- Converter: synthetic per-expert Nibbling fixture, label `convert`, bounded
  timeout, `LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1`; base/residual reconstruction
  and MXFP8→NVFP4 assertions.
- Loader: synthetic converted fixture; both NVFP4 planes uploaded with the
  base shape, residual null where absent, `Free()` releases both.
- Kernels: accumulate-pass arithmetic against a host reference that rounds
  between base and residual dots; existing Inkling kernel tests stay green.
- Constants/model/tool-framing: labels and manifest wiring per protocol.
- SelfCheck: shared driver, `selfcheck_frame_prompt=true`, measured
  `selfcheck_max_gen`, bit-exact, Paris ≥3 cycles.
- FSI/CODE/DET/MCP/TOOL: shared parity-gate drivers, goldens captured where a
  source/contract path exists; otherwise declared `golden_debt` with the
  reason. A SKIP is not a pass.
- Perf: `test_perf_baseline_nibbling` and a harness-seeded row at 2048 tokens.
- Report: canonical `docs/model-reports/YYYY-MM-DD-Nibbling.md` after
  real-weight gates, with measured numbers and explicit "not measured" items.

## Goals / non-goals / anti-goals

- Goals: a loadable `nvfp4` Nibbling artifact on one RTX 5090; resident
  NVFP4 base+residual dense projections; all lifecycle stages executed and
  honestly recorded; native tool calling; publishable report.
- Non-goals: vision execution, MTP/speculative decoding, multi-GPU, contexts
  beyond the 2048-token validation protocol, and any change to other models.
- Anti-goals: silently keeping MXFP8 expert layers; dropping the residual
  plane; runtime geometry reads; a family-private expert store; hand-edited
  goldens or perf rows; claiming a source-derived gate from template goldens.

## Constraints

- Branch `feat/baselabs-nibbling-nvfp4`; no work on other models.
- Temp/scratch: `/mnt/fast_storage/tmp`; CUDA docs:
  `/home/alexmv2025/projects/cuda/docs` (operator-approved local mirror).
- Blackwell/RTX 5090, CUDA 13.5 family; one GPU workload at a time.
- spdlog-only logging; `absl::StrFormat` printf style; no absl containers in
  `.cu`-reachable headers; NVFP4 only through `lsx_nvfp4`; GEMM through
  `lsx_gemv`.
- TDD red→green→refactor for every stage; converter tests are synthetic only.
- No subagents (AGENTS.md); the builder check of this document is performed by
  the main agent.
- Commits only on explicit operator request.

## Left to the builder

- Exact factoring of the converter options and loader helpers, provided the
  Inkling-2-Small path stays byte-identical.
- Kernel launch shapes for the resident NVFP4 projections, within
  `nvfp4-blackwell-conventions`.
- Whether source-derived goldens are practical through a temporary fused
  reference checkpoint/offload path; the decision and its evidence must be
  recorded, and failure becomes declared debt.
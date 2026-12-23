# ZONOS3-Small NVFP4 adaptation — design

Date: 2026-12-23
Branch: `feat/zonos3-small-nvfp4`
Source: `/mnt/fast_storage/lsx_model/Zyphra/ZONOS3-Small`
Artifact: `/mnt/fast_storage/lsx_artifact/Zyphra/ZONOS3-Small/nvfp4`
Scratch: `/mnt/fast_storage/tmp` (`TMPDIR=/mnt/fast_storage/tmp`)

## Intent

Ingest `Zyphra/ZONOS3-Small` as an independent `zonos` family with one
`nvfp4` profile on the RTX 5090 and prove the repository lifecycle: convert,
load, model, kernels, SelfCheck, FSI, CODE, DET, MCP, TOOL and perf.

The checkpoint is an any-to-any audio-language model. The lifecycle gates are
text-generation gates, so this change implements the **text path** of the
unified backbone. Audio embeddings/heads, the reference compressor, wave
encoder and codec are preserved in the artifact and counted as deferred; they
are not executed and are not claimed as audio support.

## Source facts (Stage 0)

- 48 layers, hidden 2560, 32 attention heads, 4 KV heads, head dim 128.
- Hybrid `gdn3_global1`: layers 3, 7, …, 47 are global attention (12);
  the other 36 are Gated DeltaNet.
- GDN: 12 Q/K heads, 24 V heads, head dim 128, conv dim 6144, kernel 4,
  value dim 3072, split a/b projections, QK L2 norm, `A_log`/`dt_bias`.
- Global attention: Q/K RMSNorm (eps 1e-6), per-head `temp_abs`, interleaved
  RoPE (theta 10000), per-head scalar sigmoid gate.
- Block AttnRes: 97 queries, 12 blocks of 4 layers, block size 8 sublayers.
- MoE on layers 1..47: latent dim 640, 256 experts, top-8, expert hidden
  2560. Router selects on `logit - balancing_bias` and softmaxes the
  unbiased selected logits. Layer 0 is a dense SwiGLU MLP (hidden 5120).
- Text: SuperBPE, BPE ids offset by 4, `text_vocab=41088`, text pad 41088,
  BOS 2, EOS 3, chat `end` 40967. Chat format v1 uses ids 40964..41087.
- Experts are already NVFP4: packed E2M1 nibbles, E4M3 per-16 scales and
  one F32 global scale per expert matrix. Dense matrices are BF16.
- Audio: 10 codebooks, audio vocab 4098, audio pad 4097, audio head
  40980 rows; refcomp transformer and codec are outside the text lifecycle.

## Approaches considered

1. **Reuse neutral layers + ZONOS-specific kernels (chosen).** Fuse/permute
   weights at conversion so the existing GDN, full-attention, dense-MLP and
   routed-expert implementations execute the ZONOS math. Add only the
   family-specific AttnRes, embedding, router and head kernels.
2. Port the vendor CuTe DSL kernels verbatim. Rejected: they target Hopper
   (`sm_90a`) and would duplicate the repository's NVFP4/expert-store
   infrastructure.
3. Implement a new standalone ZONOS runtime. Rejected: violates the shared
   GEMM/NVFP4/expert-store invariants and duplicates lifecycle machinery.

## Conversion design

`lsxforge --zonos --codec-profile nvfp4` writes the profile directory:

- `pinned/global.raw.arrow`: text/audio embeddings, text/audio heads,
  AttnRes queries, final norm (BF16/F32).
- `pinned/layer_N.nvfp4.arrow`: all linear projections as
  `DenseNvfp4Schema` records.
- `pinned/layer_N.raw.arrow`: norms, GDN constants, router bias (F32/BF16).
- `experts/layer_N/exp_E.arrow`: `w1=gate`, `w3=up`, `w2=down` NVFP4
  records with the source global scales.
- `pinned/tokenizer_{vocab,merges}.arrow`: SuperBPE with id offset 4 and
  chat control tokens.
- `model.index.json`: geometry and deferred-audio accounting.
- Audio/refcomp/codec payloads are copied under `pinned/audio/` and counted
  in `model.index.json`; no source tensor is silently discarded.

Weight transforms that let neutral kernels execute ZONOS semantics:

- GDN `in_proj` splits into qkv/z; `ab_proj` splits into a/b.
- Full-attention q/k rows are permuted from interleaved RoPE pairs to
  half-split pairs. `q_gate` fuses q with the per-head scalar gate repeated
  across the head dim; `q_norm = temp_abs - 1`, `k_norm = 0`, so the neutral
  offset-RMSNorm path reproduces `rmsnorm(q)*temp_abs` and `rmsnorm(k)`.
- Dense layer 0 splits `w_in[0]=up`, `w_in[1]=gate`.
- Router gain `rmsnorm_eda` is folded into the router columns.
- Expert rows are de-interleaved into gate/up; source row order is verified
  empirically against the vendor reference before the real conversion.

## Runtime design

- FP16 activations; NVFP4 weights through `lsx_nvfp4::RunLsxNvfp4Gemm`.
- Residual/branch scale `2^-14`. The vendor residual stream exceeds FP16's
  65504 ceiling at layer 3, but the initial `2^-16` scaling pushed the small
  post-block activations into FP16's subnormal range; the accumulated
  precision loss changed router choices and flipped the FSI-02 near-tie
  (`R` vs `1`). `2^-14` keeps the observed maximum (75264 unscaled) safely
  normal while preserving the same AttnRes-invariant math. The TOOL prompt
  carries one system-level few-shot call so the contract's exact-argument
  case omits unrequested optional parameters.
- GDN through `attn::RunAttnLinearAttention`; full attention through
  `attn::RunAttnFullAttention`; dense MLP through `RunAttnFusedMLP`.
- Routed experts through the neutral `MoEExpertStore` + `ExpertDeviceCache`
  + `RunMoERoutedFFN`, with a ZONOS router producing `MoERoutedSlot`s.
- New `zonos` kernels: embedding sum + non-affine RMSNorm, AttnRes bank
  store/mix + RMSNorm/gain/rstd, latent router, text head + softcap,
  residual add.
- `AttnGeometry` gains opt-in fields (default preserving every existing
  family): separate QK-norm eps, GDN RMSNorm eps, and GDN output scaling.
- One stream, per-call session state created inside the residency lock,
  `GenerationStream` emit per token, abort polling, canonical teardown.
- Raw prompt framing: BOS + SuperBPE. Chat framing: chat-format v1.
  No native tool template exists in the checkpoint; the tool bridge uses
  the generic JSON tool contract and is measured, not assumed.

## Verification design

TDD for every stage:

- SuperBPE pre-tokenizer/offset/special-token tests.
- Frozen-geometry and synthetic converter E2E tests.
- Loader/model tests on synthetic converted fixtures only.
- Host-reference parity tests for AttnRes, router, embedding and head.
- Real-weight SelfCheck (3 bit-exact cycles), FSI/CODE/DET/MCP/TOOL gates.
- Perf baseline at the canonical 2048-token protocol.
- `ctest --preset linux-debug` plus the model-label run; no full
  inference sweep for this model-local change.

## Risks / rulings

- Source expert row order is not documented in the task checkpoint; both
  plausible orders are tested against the vendor `reference.py` oracle.
- The source model cannot run in the vendor Hopper engine on this 32 GB
  RTX 5090. An independent PyTorch oracle built from the vendor
  `reference.py` is used for source-side parity/golden capture.
- Audio generation is out of scope for the text lifecycle and is recorded
  as deferred, not as a pass.

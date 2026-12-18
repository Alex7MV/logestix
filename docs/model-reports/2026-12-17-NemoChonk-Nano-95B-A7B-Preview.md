# NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) — NVFP4 ingestion report (2026‑12‑17)

Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`kType = "mistral-5-nano-95b"`,
Mistral Large 5 / Mistral 5 Nano architecture), 95B total / ~7B active, 40 decoder
blocks over 72 sublayers: 32 Gated DeltaProduct (GDP) linear-attention blocks and
8 NoPE DSA sparse-MQA blocks (indexer 4×128, top-2048, FP8 indexer + FP8 KV cache),
3-stream wide residual (`write = 2·σ`, `retention = 1 − 0.1·σ(−x)`, read `σ`),
28 latent shortcut MoE blocks (512 routed experts top-10, latent 768, intermediate
4096, shared 1×4096, clamped squared-ReLU `tanh` scale 16, score-space bias,
`routed_scale 3.16`), 4 dense FFN blocks (intermediate 12288) and 8 no-FFN blocks.
Converted on 2026‑12‑17 on an RTX 5090 (32 GB, sm_120, CUDA 13.5,
`linux-release-znver4-aocc`) into the NVFP4 profile.

**Verdict at a glance:** a new hybrid architecture with two linear-attention
delights to port — GDP (Householder-product delta rule) and the DSA sparse MQA
indexer — plus a latent-shortcut MoE whose experts are MXFP4 in the source. The
converted tree is coherent and deterministic on real weights: Paris ×3 bit-exact,
FSI/CODE/DET/MCP 3/3, and the native tool round-trip returns
`get_weather {"city": "Paris"}`. One real bug found on the way was in the expert
staging path (see "what the checkpoint forced"), not in the architecture.

---

## What was converted

| | |
|---|---|
| Source | 63.3 GB, 4 consolidated safetensors shards, 60 861 tensors, `params.json` + `tekken.json` v15 (no `config.json`, no `chat_template.jinja`) |
| Converted layout | `logestix-mistral5-nano-nvfp4` |
| Converted tree | **59.0 GB** (`59 007 598 083` B on disk), 14 411 files, `artifact.fb` 1 901 736 B, mask 35 (f32/bf16/nvfp4) |
| Pinned tensors | 1 056 (globals + per-layer BF16/F32 edges and NVFP4 projections) |
| Routed experts | 14 336 (28 MoE blocks × 512), each `experts/layer_<b>/exp_<e>.arrow` in the neutral `ExpertSchema` — non-gated: `w3 = up [4096, 768]`, `w2 = down [768, 4096]`, `w1` empty, NVFP4 per-16 E4M3 |
| Stripped ballast | **276** vision tensors (`vision_encoder.*`, `vision_language_adapter.*`, `patch_merger.*`, `pre_mm_projector_norm.weight`) and **2 081** MTP tensors (`mtp_layers.*`, `mtp_linear.*`, `mtp_norm*`) — counted in `model.index.json` |
| Tokenizer | tekken v15: 1 000 special tokens (ids 0..999) + 261 144 base BPE ranks; new `tokenizer_kind = 15` (grouped-number pre-tokenizer, explicit merge table, rank = id) |
| Conversion cost | 2 min 10 s wall, 10 min 11 s user on 16 threads (expert MXFP4→NVFP4 requant dominates) |

**Per-plane precision.** The source keeps GDP projections, norms, routers, latent
projections, embeddings and the head in BF16 and quantizes the full-attention
block, indexer `wq_b`, shared experts and dense FFN to MXFP8, with routed experts
in MXFP4. The nvfp4 profile follows that split: BF16 edges stay BF16 (the
exponential decay of the delta rule amplifies quantisation error), the MXFP8
linears become NVFP4, and the MXFP4 experts are repacked/re-quantized to per-16
E4M3 NVFP4 (exact repack where the E8M0 spread allows, GPU requant otherwise).
`A_log`, `dt_bias`, the three `*_logit` vectors and `router_biases` stay F32;
`router_biases` is BF16 in the checkpoint and widened on conversion.

## Checkpoint-level notes for the authors

1. **Consolidated layout, no HF config.** The checkpoint ships `params.json` and
   `tekken.json` only. The preflight now accepts that shape (and `tekken.json` as
   a tokenizer) for the `--mistral_nano` pipeline; `source_class` stays
   undeclared (recorded in `tools/source_class_baseline.json`).
2. **`routed_scale` is the only scalar the frozen passport compares in float32** —
   `3.16` parses to `3.1600000004177094`, so exact equality against the frozen
   `float` constant was a false mismatch on first conversion. Fixed to compare at
   the passport's own precision.
3. **The DSA indexer has no weights sharing** (`sharing: "off"` per full block):
   all 8 full-attention blocks carry their own indexer.
4. **`w_decay` / `w_beta` are separate checkpoint tensors** that the reference
   stacks into `w_decay_beta`; the converter keeps them separate and the kernel
   runs two GEMVs, which is the same arithmetic.

## What the checkpoint forced into the engine

- **Tekken v15 bridge** (`tokenizer_kind = 15`, `BuildTokenizerArrowFilesTekken`):
  1 000 special tokens occupying ids 0..999, then base ranks; the pre-tokenizer
  splits number runs by right-grouped `\p{N}{1,3}`, and special tokens are read
  from the explicit table rather than matched literally. Encode parity against
  `mistral-common 1.13.0` is pinned on the real `tekken.json`
  (`tests/test_mistral_moe_nano_tokenizer.cpp`: `"The capital of France is"` →
  `[2599, 9056, 1398, 10188, 1460]`).
- **v15 tool/chat codec** (`MistralFormat::kMistral5` in `mistral_moe_tool_format`):
  always emits `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]`
  after `<s>`; tools are rendered as a Python-style JSON list, calls as
  `[TOOL_CALLS]name[ARGS]{json}`, tool results as `[TOOL_RESULTS]content[/TOOL_RESULTS]`
  with no call id. Host round-trip pinned by `test_mistral_moe_nano_tool_framing`.
- **GDP linear attention** (`gdp.py` + `fused_recurrent`): causal conv width 4
  with SiLU, FP32 BF16-edges projections, Householder-product delta rule with 3
  updates per token, decay `−exp(A_log)·softplus(x + dt_bias)` applied on the
  first update only, L2-normalised q/k with ε=1e-6, `o_norm` is RMSNormGated
  (`silu(gate)` before the RMS norm) with per-head group size 64. Pinned
  bit-against-host in `test_mistral_moe_nano_kernels`.
- **DSA sparse MQA + indexer**: 16 heads, 1 KV head, head_dim 256, NoPE; KV cache
  is FP8 per-128 power-of-two scales (`fp8_ds_mla`), the indexer stores
  LayerNorm'd, FP8-quantised keys and computes `Σ_h w_h · relu(q_h·k)` over the
  cached keys; at ≤2048 tokens every key is selected, so SelfCheck exercises the
  dense-equivalent path plus the top-k machinery beyond that.
- **Latent shortcut MoE**: router reads the *pre-attention* wide-residual read
  (`shortcut_moe_pre_norm`), routed experts run in the 768-wide latent space
  (down-projection, expert up/down, latent RMSNorm, up-projection), shared expert
  and routed output are summed as the FFN update. The MoE router on the
  score-space bias is `σ(logit) + bias`, top-10 renormalised × 3.16.
- **Determinism bug found and fixed (expert cache)**: the first SelfCheck run
  was coherent but not bit-exact across cycles (three different hashes). Root
  cause: the pipeline read the per-expert NVFP4 global scales from the host
  `MoEExpertDb` parsed entries, which the host LRU evicts (zeroes) once the layer
  working set exceeds `max_open`; a device-cache hit then paired a resident slot
  with zero scales. The loader now keeps host `expert_w3_gs` / `expert_w2_gs`
  arrays sized to `layers × experts` and fills them at stage time. After the fix
  the three cycles are bit-identical.

**Measured results** (RTX 5090, `linux-release-znver4-aocc`, 2026‑12‑17):

| gate | result |
|---|---|
| SelfCheck ("Paris") | **PASS** — bit-exact over 3 cycles, `logits_hash 6e6db8fda3af19e9`, top-1 `34`, framed; text ends `…The capital of France is **Paris**.` |
| tool-call round-trip | **PASS** — native `get_weather {"city": "Paris"}` rendered and parsed on real weights (`tests/test_mistral_moe_nano_selfcheck`) |
| FSI parity | **3/3** (template-derived golden; `tools/nemochonk_nano_capture.py`) |
| CODE parity | **3/3** (template-derived golden) |
| DET parity (3 runs each) | **3/3**, deterministic |
| MCP payload parity (JSON-RPC 2.0) | **3/3**, byte-exact (`exact=true`) on all three payloads including `-32602` |
| artifact verify | **PASS** — 14 411/14 411 files, `declared_mask == actual_mask = 35`, deep 56 272 MiB audit, 0 problems |
| decode throughput | **14.81 t/s** auto / **14.80 t/s** r3 (bit-exact) at the canonical 2048-token protocol, TTFT 3 583.2 / 3 522.3 ms, 146.5 W avg / 162.1 W peak, 4 555 / 4 513 expert cache slots |

**Provenance of the parity goldens.** The 63 GB MXFP4 source has no HF /
transformers class and the vendor's runner needs multiple GPUs; the goldens are
therefore **template-derived** (`expected` is each prompt set's own Expected
Template). Their `input_ids` are not invented: `tools/nemochonk_nano_capture.py`
frames every prompt with the checkpoint's own `tekken.json` through
`mistral-common 1.13.0` (`InstructTokenizerV15`), which is byte-identical to the
engine's `Mistral5NanoMoeModel::BuildPromptInputIds`. `answer_start_token_id = 35`
(`[/THINK]`) lets the verifier read only the final answer after the inline
reasoning block.

**What was not measured and why.** No `bf16` profile (the card cannot hold the
source tree; nvfp4 is the only profile the manifest declares). No long-context
run (the checkpoint declares 1 048 576 positions; 2048 is the canonical perf
protocol, and the indexer top-k path beyond 2048 tokens is covered by kernel
parity, not by a real-weight generation test). No source-faithful golden: the
goldens are template-derived, as recorded per case in `tests/fixtures/{fsi,code,det,mcp}/mistral-5-nano-95b.json`.
The `vision_encoder`/`patch_merger`/MTP ballast is stripped, so the checkpoint's
multimodal surface is not served (text-only artifact, same policy as the other
text towers).

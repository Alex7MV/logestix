# Ingest Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview) — plan

Branch: `feat/ingest-nemochonk-flash-422b`
Model: `mistralai/NemoChonk-Flash-422B-A24B-Preview`
Profile: nvfp4 only (RTX 5090, sm_120)

## Stage 0 triage (done)

- New variant of the Mistral 5 / NemoChonk family: family `mistral`, variant
  `flash`, `kType` `mistral-5-flash-422b`, class `Mistral5FlashMoeModel`.
  Same architecture as Mistral 5 Nano (GDP linear attention + DSA sparse MQA +
  latent shortcut MoE + 3-stream wide residual + clamped squared ReLU + tekken
  v15) but different geometry and two semantic deltas:
  - `moe.router_bias_space = "logit"` (Nano: `"score"`): top-k keys are
    `logit + bias`, selected weights are `sigmoid(logit)` renormalised * 3.16;
  - `gdp.decay.lower_bound = -20.0` (Nano: none): `log_decay = max(-exp(A_log) *
    softplus(dt_bias + decay), -20.0)`.
- Geometry (`params.json`): hidden 5632, vocab 262144, 92 sublayers / 52 blocks
  (`hybrid_layer_pattern` 92 chars: 40 GDP `M`, 12 DSA `*`, 36 MoE `E`, 4 dense
  `-`), full-attention blocks `[3,7,11,15,19,23,27,32,36,40,44,48]`, dense
  blocks `[0,1,50,51]`, no-FFN blocks `[2,6,10,14,18,22,26,31,35,39,43,47]`;
  full attention 32 heads / 1 KV head / head_dim 256 (NoPE); indexer 8 heads x
  128 top-2048 (FP8 indexer + FP8 KV), weights scale 0.03125; GDP 40 heads,
  qk_head 128, v_head 64, 3 Householder steps, conv 4 -> qdim 5120, kdim 15360,
  vdim 7680, odim 2560, conv_dim 28160; MoE 512 experts top-10,
  expert_hidden_dim 7168, expert_latent_dim 1536, 1 shared expert (7168),
  routed_scale 3.16, NORMALIZED_SIGMOID, load-balancing bias (logit space),
  clamped squared ReLU scale 16; dense intermediate 22528; wide residual 3
  streams, max_forget 0.1.
- Tokenizer: `tekken.json` v15, byte-identical to the Nano release
  (md5 `186a5af2a4099cb38f0baef043cc42aa`): 1000 specials at ids 0..999 +
  261144 BPE ranks; no `config.json` / `chat_template.jinja`.
- Ballast stripped and counted: 276 vision tensors + 2072 MTP tensors.
- Source: 13 consolidated shards, 77432 tensors, 258.26 GB.
- Feasibility (estimated from the tensor inventory): pinned dense graph
  25.3 GB (BF16 GDP/edge tensors 22.5 GB + NVFP4 full-attn/shared/dense
  2.9 GB); routed experts NVFP4 36 x 512 x 12 386 304 B = 228.3 GB host store
  (768 GB RAM, pin with chunked `cudaHostRegister`); artifact ~254 GB (1.1 TB
  free). Device slot cache sized from free VRAM after the 25.3 GB dense graph
  (~4-6 GB free -> ~350-500 slots of 11.8 MiB). Fits the 32 GB card.

## Stages / TDD order

1. Passport (`mistral_moe_flash_constants.h`) + converter (+ synthetic E2E test).
2. Loader (pinned dense + neutral ExpertStore + device cache) + test.
3. Tokenizer bridge (shared tekken v15) + tool-calling bridge (shared v15 codec)
   + tests.
4. Kernels (wide residual, GDP conv+recurrence with lower_bound, clamped relu2,
   indexer+sparse MQA, router logit-space bias) + tests.
5. Pipeline + model class (lifecycle contract, streaming/abort, SelfCheck) +
   synthetic model test.
6. Manifest row + lsxforge `--mistral_flash` + CMake wiring + docs.
7. Real conversion to
   `/mnt/fast_storage/lsx_artifact/mistralai/NemoChonk-Flash-422B-A24B-Preview/nvfp4`.
8. Real-weight gates: SelfCheck Paris x3, FSI/CODE/DET/MCP, tool round-trip,
   perf baseline.
9. Report `docs/model-reports/2026-12-18-NemoChonk-Flash-422B-A24B-Preview.md`.

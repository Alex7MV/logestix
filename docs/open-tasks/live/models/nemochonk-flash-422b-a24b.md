# NemoChonk-Flash-422B-A24B-Preview (`mistral-5-flash-422b`) — open items

### F1. Mistral 5 Flash (422B-A24B) — 52-block sibling of Mistral 5 Nano

Branch `feat/ingest-nemochonk-flash-422b`. Second member of the Mistral 5 /
NemoChonk family: same architecture as `mistral-5-nano-95b` (GDP linear
attention + DSA sparse MQA + 3-stream wide residual + latent shortcut MoE +
clamped squared ReLU + tekken v15) with a different geometry and two semantic
deltas read from `params.json` and the reference:

- `moe.router_bias_space = "logit"` (Nano: `"score"`): top-k keys are
  `logit + bias`, the selected weights stay `sigmoid(logit)` renormalized and
  scaled by `routed_scale = 3.16`;
- `gdp.decay.lower_bound = -20.0` (Nano: none): `log_decay` is clamped from
  below at `-20.0`.

Geometry: hidden 5632, 92 sublayers / 52 blocks (40 GDP + 12 full DSA, 36 MoE
+ 4 dense FFN, 12 no-FFN), full attention 32 heads / 1 KV head / 256 (NoPE),
indexer 8×128 top-2048, GDP 40 heads (qk 128, v 64, 3 Householder, conv 4),
MoE 512 experts top-10, latent 1536, intermediate 7168, shared 7168,
`routed_scale 3.16`, dense intermediate 22528, wide residual 3 streams
(`max_forget 0.1`).

Source: 258.26 GB consolidated release, 13 shards, 77 432 tensors; 276 vision
+ 2 072 MTP tensors stripped. Converted tree 253.7 GB (`nvfp4`): 25.4 GB pinned
dense graph (1 356 tensors: 4 globals, BF16/F32 layer edges, NVFP4 full-attn /
indexer / shared / dense FFN planes) + 36×512 = 18 432 routed-expert arrows
(12 386 304 B each). Artifact `sha256 bfb6d663e50b3d6cc0750808d14f049b6820dd5d40fc453a4146b350a160eb4f`,
`artifact.fb` 2 444 904 B, 18 527 planes, mask 35.

Measured on real weights (RTX 5090, Release/AOCC):

| gate | verdict |
|---|---|
| SelfCheck | PASS ×3, bit-exact (`logits_hash=500927802e8c4401`, top-1 `34`, framed) |
| tool round-trip | PASS — native `get_weather {"city": "Paris"}` |
| FSI / CODE / DET / MCP | 3/3 each on template-derived goldens (`mistral-common` v15 ids, same tokenizer as Nano) |

**Open, explicitly.**

- F2. Decode throughput at ingestion is host-store bound: the 25.4 GB dense
  graph leaves ~2 GB of VRAM for the expert slot cache (480 slots of 26 624),
  so each token streams 36 × 10 × 12.4 MB ≈ 4.3 GB over PCIe into the card.
  The canonical 2048-token perf row is seeded by the harness; a throughput pass
  (dense-graph footprint is the limiter: the 22.5 GB BF16 GDP/edge tensors are
  the candidate — BF16 retained at ingestion per the Nano numeric contract) is
  the follow-up.
- F3. Goldens are template-derived: the 258 GB MXFP4 consolidated source needs
  the vendor's multi-GPU runner and has no `transformers` class, so no source
  forward pass exists on this card. `input_ids` are framed with the
  checkpoint's own `tekken.json` through `mistral-common` v15 (byte-identical to
  the engine frame); `expected` is each prompt set's canonical answer.
- F4. Context beyond `index_topk = 2048` (the indexer top-k cut) and the
  declared 1 048 576-token window are covered by kernel parity only: no
  real-weight generation longer than the canonical 2048-token protocol was run.
- F5. Vision tower and MTP head are stripped; the artifact is text-only.

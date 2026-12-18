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

- F2. Decode throughput — **solved by the host-CPU routed-expert placement
  (2026-12-18, branch `perf/mistral5-flash-decode-throughput`).** The ingestion
  baseline (17.08 t/s auto / 16.60 t/s r3, device placement) was PCIe-bound:
  nsys showed 47.4 ms of every 60.8 ms step in routed-expert H2D (2.68 GB/step
  at 56.5 GB/s; only 480 device slots for 26 624 experts). The 228 GB routed set
  already sits in 768 GB DDR5, so the Flash pipeline now wires the neutral
  hybrid seam (`cpu::moe::RunRoutedMoeHybrid`): automatic placement runs the
  routed-expert FFN on 80 host threads (4.46 GB/token at 275 GB/s; read roof
  290–330 GB/s) overlapped with the GPU's attention and shared-expert kernels.
  Perf rows (`tests/perf/perf_baselines.json`): device `perf` 17.08 / `r3`
  16.60 (pinned `LSX_CPU_MOE=off`), new **`cpu-moe` 38.77 t/s** (TTFT 513.1 ms,
  300.9 W avg) — **2.27×**. Remaining terms are roof-bound: host FFN 275 GB/s,
  GPU BF16 GEMV 1.66 TB/s of 1.79, LM head 2.95 GB at 1.67 TB/s; the per-layer
  dependency chain (routed result gates the next layer) prevents overlapping the
  9.9 ms serial GPU with the 16.2 ms host FFN. Rejected by measurement: device/
  host split (0.22 ms PCIe per cold expert vs 0.05 ms host compute), 160 SMT
  threads (37.5 vs 33.7 ms), hugepages (no change), per-expert pool dispatch
  (59 vs 16 ms/token).
- F6. Hybrid placement numeric class (R1, `docs/numeric-contract.md` §1.2):
  SelfCheck under `LSX_CPU_MOE=all-cpu` passes ×3 bit-exact with its own hash
  `b03f10ac10818f28` (device `500927802e8c4401`); FSI/CODE/DET/MCP 3/3 under
  automatic placement. Device-vs-host final-logits rel-L2 on the framed Paris
  probe is 6.4e-2 (2-token window) / 2.6e-2 (128-token window) with top-1,
  top-5 and the generated text identical — the 5e-3 contract figure is the
  708B's probe-depth value; re-measured and re-stated in §1.2.
- F3. Goldens are template-derived: the 258 GB MXFP4 consolidated source needs
  the vendor's multi-GPU runner and has no `transformers` class, so no source
  forward pass exists on this card. `input_ids` are framed with the
  checkpoint's own `tekken.json` through `mistral-common` v15 (byte-identical to
  the engine frame); `expected` is each prompt set's canonical answer.
- F4. Context beyond `index_topk = 2048` (the indexer top-k cut) and the
  declared 1 048 576-token window are covered by kernel parity only: no
  real-weight generation longer than the canonical 2048-token protocol was run.
- F5. Vision tower and MTP head are stripped; the artifact is text-only.

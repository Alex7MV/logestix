# Kimi-K2.6 — open items

### R1. Kimi-K2.6 ingestion (2026-12-27)

Sibling of Kimi-K2.7-Code on the same KimiK25 / `kimi_k2` tower (61 layers,
hidden 7168, MLA + 384 routed experts top-8, one shared expert, layer 0
dense). The family converter, loader, expert store, kernels and native tool
codec are reused; the row owns its passport, identity and its conversion
choice: the resident MLA projections carry an NVFP4 base plane plus a second
NVFP4 residual plane (`w - dequant(base)`), while routed experts stay 4-bit.

Open items:

- **Status — COMPLETE (2026-12-28).** SelfCheck Paris ×3
  `0c6903b3735af9ca`, FSI/CODE/DET/MCP/TOOL 3/3, real-weight
  stream/cancel/repeat inference green, canonical perf **4.60 t/s** (`perf`)
  / **4.88 t/s** (`r3`) at 2048 tokens. The long-context gates use a
  12288-slot KV cache (dynamic-shared-memory attention scores) and a
  512-slot expert cache; FSI-02 needs a 5120-token budget to close
  `</think>`.
- **K1 — golden provenance.** The source is ~2.0 TB once `compressed-tensors`
  decompresses the INT4 experts (measured on the K2.7 sibling: 187 GB at 8 % of
  the module count against 750 GB RAM), so FSI/CODE/DET are **template-derived**,
  not source parity. MCP is protocol-defined and TOOL contract-defined, both
  tokenizer-only. A source-forward capture needs the vendor multi-GPU stack.
  Do not derive a golden from the engine.
- **K2 — KV capacity.** `kKimiMaxSlots = 12288` against the 262 144-token
  window; the attention score buffer is dynamic shared memory sized from the
  same constant. The canonical 2048-token protocol and the 8192-token
  reasoning gates fit with their framed prompts; longer contexts are not
  measured on the 5090.
- **K3 — resident residual placement.** The second NVFP4 plane is on the five
  MLA projections only. Routed experts (the streamed read volume), the shared
  experts, the dense layer-0 MLP and the embeddings/head are not given a
  residual plane; widening the placement is a measured decision, not a default.
- **K4 — vision/MTP.** The vision tower and multimodal projector are counted
  and stripped at conversion; no vision path is measured.
- **K5 — hybrid CPU AVX-512.** Not wired for Kimi-K2.6. The neutral CPU MoE
  seam (`cpu_moe_hybrid`) serves other families, but Kimi has no placement
  resolver / activation adapter, and the hybrid numeric class is R1 rather
  than the bit-exact GPU path. Not measured; a separate integration and gate
  set would be required.

### R2. Decode throughput (2026-12-28)

Branch `perf/kimi-k2.6-nvfp4`. The canonical 2048-token protocol was
re-measured after three K2.6-only changes:

- a bit-exact fused NVFP4→BF16 expert GEMV (`nvfp4_gemv_math.cuh` /
  `lsx_inference_nvfp4.cu`) that removes the per-expert BF16 weight scratch;
  the K2.6 wrapper batches all-resident experts and walks router order on
  misses so compute overlaps H2D;
- a stream-pinned routed store (`[w1|w3|w2][s1|s3|s2]`) so a slot upload is
  two contiguous copies instead of the split-fence four;
- persistent LFU with frequency halving every 1536 batch decisions
  (`LSX_KIMI_LFU_AGING`), replacing the family LRU for K2.6 only.

The exact path is gated to `KimiK26Model`; K2.7 keeps its previous path and
policy. `LSX_KIMI_EXACT_BATCH=0` restores the old per-expert chain for A/B.
SelfCheck remains bit-exact at `0c6903b3735af9ca` (Paris ×3), and the synthetic
9-expert differential proves the fused batch is bit-identical to the cached
dequant→BF16 chain.

Perf: **4.60 t/s** (`perf`) / **4.88 t/s** (`r3`) at 2048 tokens, TTFT
1029.60 ms / 1133.57 ms, 239.4 W / 247.6 W average. The route-trace replay
measured 17.56 % hits for the old LRU and 21.84 % for the LFU policy; a
64-token `nsys` capture is H2D-bound (99.9 % of GPU memory time is
host-to-device copies). Final `perf`/`r3` rows are recorded in
`tests/perf/perf_baselines.json` by `test_perf_baseline_kimi_k2_6`.
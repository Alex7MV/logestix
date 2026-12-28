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
  stream/cancel/repeat inference green, canonical perf **4.16 t/s** (`perf`)
  / **3.64 t/s** (`r3`) at 2048 tokens. The long-context gates use a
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
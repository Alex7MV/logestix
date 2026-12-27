# Ling-3.3-flash — open items

Branch `feat/ingest-ling-3.3-flash`. Design:
`docs/superpowers/specs/2026-12-26-ling-3.3-flash-nvfp4-design.md`. Report:
`docs/model-reports/2026-12-26-Ling-3.3-flash.md` (written after the
real-weight gates).

### LFLASH1. Sparse-MLA / CSA-indexer semantics

Ling-3.3-flash is the sparse-attention sibling of Ling-3.1-flash:
`modeling_bailing_moe_v3_3.py` replaces `kv_b_proj` at the 9 MLA layers
{7,15,23,31,39,47,55,63,71} with absorbed `w_kc`/`w_vc` projections plus a
`BailingCSAIndexer` (ratio 4, 32 heads, head_dim 128, topk 2048 -> 512 block
budget, 4-token gated pooling with `wk_gate_ape`, LayerNorm `k_norm`, leading
64-dim interleaved RoPE). The canonical 2048-token protocol stays dense causal
(`total < (budget+1)*ratio = 2052`); the sparse cut and the indexer selection
run from position 2052 and are exercised by the synthetic model stage
(cut at 20 tokens on the toy geometry) and the kernel parity tests (pooling,
LayerNorm, rotate, score, deterministic top-budget with ties, keep-mask
attention).

Other semantic deltas pinned in the frozen passport: `rope_theta = 20 000 000`,
SwiGLU clamp 10.0 on layers 64..71 for routed AND shared experts, no MTP layer,
VL wrapper (`bailing_moe_v3_vl` root / `bailing_hybrid` text_config) whose
`model.visual.*` + `linear_proj.*` tensors are counted and stripped.

### LFLASH2. Residual evidence limitations

The 528 GB FP8 source cannot be executed on this 32 GiB card (FP8 weights plus
GPU-only FLA KDA kernels), so the FSI/CODE/DET goldens are **template-derived**
(`--template-only` / `--template-golden`, `enable_thinking=True`,
`add_special_tokens=False`), not source parity. MCP is protocol-defined and
TOOL is contract-defined; both are tokenizer-only captures. The converted
artifact is what the gates measure.

Measured on the `nvfp4` artifact, RTX 5090, `linux-release-znver4-aocc`:

- SelfCheck Paris x3 bit-exact `d1dded64a56d6872`, top-1 `1672`, `Paris` in
  the 96-token answer window.
- FSI/CODE/DET/MCP/TOOL 3/3. TOOL deterministic and exact; MCP exact at the
  JSON-document level.
- Canonical perf at 2048 tokens: **1.91 t/s** (`perf`, auto policy) and
  **2.09 t/s** (`r3`, `kOff`), TTFT 15244.14/13896.32 ms, average power
  129.63/127.11 W; written by `test_perf_baseline_ling_flash` on 2026-12-27.
- Engine-reported resident weight set: 28.8 GiB (18,936 MiB pinned + 9,947 MiB
  expert cache, 1,179 slots).

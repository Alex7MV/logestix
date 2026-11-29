# Mellum2-12B-A2.5B-Thinking — open items

### R1. FSI-01 red: the model inlines the numeric constants (2026-11-29)

Ingestion landed end to end on the RTX 5090 (convert → load → model → kernels →
selfcheck → fsi → code → det → mcp → perf). **SelfCheck PASS x3** bit-exact
(`af4d81e4f78a0229`), **CODE 3/3**, **DET 3/3**, **MCP 3/3**, FSI **2/3**.

FSI-01 is red for a REAL behaviour difference, not an extraction artifact: the
prompt supplies both the variable names and their values and carries
`Expected Template: PV=CF*((1-exp(-r*n))/(1-exp(-r)))`. The source checkpoint
answers the symbolic form; the engine answers
`PV=2500000*((1-exp(-0.0835*7))/(1-exp(-0.0835)))` — same structure, constants
inlined. FSI-02 and FSI-03 match the source exactly.

Measured evidence (2026-11-29):

- The gate replays the golden's own `input_ids` (`libs/lsxcommon/src/fsi_selfcheck.cpp`
  → `RunFsiCase` sets `req.input_ids = c.input_ids`), so this is NOT a framing
  difference.
- Teacher-forced probe on those exact ids, source on the host
  (`tools/mellum_fork_probe.py`): the fork is at generated token 2 —
  `CF` (id 8080, logit −28.1) vs `PF` (−30.75), a **2.6-logit margin**; the
  source's full greedy continuation is
  `PV=CF*((1-exp(-r*n))/(1-exp(-r)))<|im_end|>`, i.e. the golden byte for byte.
- A residual NVFP4 plane on the **attention projections** (the cheap placement,
  +0.4 GiB) did **not** move the answer: the engine still inlines. So the error
  is in the 11.09 B routed-expert body, not the attention path.
- The remaining lever is a residual plane on the **routed experts**, which
  doubles the 6.24 GiB the decode streams for every token (→ ~13.5 GiB resident,
  still inside the 32 GiB card) and needs a `.res` column triplet in the SHARED
  `ExpertSchema` — a schema change that touches every family's expert store, not
  this family's wiring. Not taken inside an ingestion commit.

Same failure class as DeepSeek-V4-Pro-0813 `R3` (FSI-02 there): the checkpoint
is known to substitute instead of echoing the template, and the gate compares
against the source's own choice.

**Do not rewrite the golden.** Re-run `test_mellum_moe_fsi_selfcheck` after an
expert-plane change; if it clears, update `docs/SELFCHECK_MATRIX.md` and close
this item.

### R2. Sliding layers keep full-length KV rows (2026-11-29)

The 21 sliding-attention layers store every position and bound the attention
range with `WindowStart(pos, 1024)` (`is_full_attn == false` → `window = 1024`).
At the canonical 2048-token protocol that is 117 MiB and irrelevant; a
131 072-token session would want a 1024-row ring buffer per sliding layer
(~25x less KV). A memory optimisation with its own follow-up, recorded rather
than silently deferred. KV is addressed through `KvCacheGeometry` (pos-major),
so a ring is a stride change plus a wrap predicate, not a re-architecture.

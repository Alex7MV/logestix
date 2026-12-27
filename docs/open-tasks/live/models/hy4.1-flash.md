# Hy4.1-flash — open items

Branch `feat/ingest-hy4.1-flash`. Design:
`docs/superpowers/specs/2026-12-27-hy4.1-flash-nvfp4-design.md`.
Report: `docs/model-reports/2026-12-27-Hy4.1-flash.md`.

### HY41-1. Sibling relationship (measured)

Stage 0 proved `tencent/Hy4.1-flash` is a sibling variant of `hy4-flash`:
identical frozen geometry (42 layers, hidden 3072, vocab 120832, 1 dense FFN
13824 + 41 LatentMoE layers 512 experts top-16, latent/shared 1536, MLA
q_lora 1024 / kv_lora 512 / nope 192 + rope 64 / v_head 256, 12 DSA + 30 SWA,
iHC 4 streams, eps 1e-5/1e-6, route scale 3.998, SwiGLU clamp 10.0), identical
34-case tokenizer ids, and every one of the 1968 tensor names classifies under
`ParseHy4Tensor` (441 vision, 164 engram, 91 dfly — DFly2.1 grew the cut drafter
from 87 to 91 — 82 packed experts, 496 dense, 688 raw, 6 global). The chat
template adds consecutive tool-response clustering with call-id ordering, puts
`reasoning_mode` only on the leading system turn and always emits the empty
think block in assistant history; `RenderHy4ConversationText` was updated to
match, and single-turn FSI/CODE/DET/MCP/TOOL `input_ids` remain byte-identical
to the parent's goldens.

### HY41-2. Second resident NVFP4 plane

Operator-directed (`convert_residual_plane: true`): every resident dense matrix
is NVFP4 base + `<name>.res` residual (`w - dequant(base)`, decode = base GEMV
then residual GEMV `acc=true`). Split `kv_b` (`nope` / `value`) carries both
planes; MLA qk / value projection kernels accumulate in-register. Routed experts
remain single-plane NVFP4; norms, biases, router, iHC params, indexer scalars,
embed and lm_head stay at source precision.

### HY41-3. Golden provenance

FSI/CODE/DET are template-derived (canonical answers from `tools/*_prompts.json`
with ids from the checkpoint's own `chat_template.jinja`, `reasoning_effort=no_think`);
the source runs (`tools/hy4_flash_reference.py`) but a 512-token generation is
O(n²) full-prefix decoding (~6 min/step). MCP is protocol-defined and TOOL is
contract-defined, both tokenizer-only.

### HY41-4. Cut ballast

Engram (4 layers, 164 tensors, ~126.7 GB), ViT (441 tensors) and the DFly2.1
drafter (91 tensors) are stored-not-applied and counted in `deferred`.

### HY41-5. Defects found and fixed by the gates

- **EOS termination flag never assigned.** `RunHy4Inference` broke out of the
  decode loop on an EOS id but left `result.eos_terminated = false`, so the
  TOOLSelfCheck loop-closure case (TOOL-TEST-03) read "final turn did not
  terminate on EOS" for a turn that did. Fixed by the `Hy4StopsOnEos` predicate
  (assigns `result.eos_terminated = true` before the break); pinned by
  `tests/test_hy_moe_flash_41_eos.cpp`.
- **`ParseHy4ToolCalls` reported plain text as a parse failure.** Returning
  `false` when no call markers are present violated the `model.h` default
  contract ("parsed, no call"); now returns `true` with empty `out_calls`,
  pinned in `tests/test_hy_moe_flash_41_tool_framing.cpp` on a synthetic
  tokenizer fixture.

### HY41-6. Measured (RTX 5090, `linux-release-znver4-aocc`, 2026-12-27)

- Artifact: 92,142,186,525 B (~85.8 GiB), 21,083 files, 21,079 planes, 538
  residual records; `artifact.fb` sha256 `7d025c547d9c9157…`; `--verify` 0
  problems.
- SelfCheck Paris x3 bit-exact `3fafcae3edfb0393`, top-1 802
  (`The capital of France is **Paris**.`).
- FSI/CODE/DET/MCP/TOOL 3/3; constants / tokenizer parity (34/34) / tool
  framing / eos / loader / kernels / convert all pass.
- Canonical 2048-token perf: **6.58 t/s** (`perf`, auto) and **6.61 t/s**
  (`r3`, bit-exact), TTFT 5204/5090 ms, avg power 153.7/149.2 W; 8,105 MiB
  pinned + 5,670 expert slots.

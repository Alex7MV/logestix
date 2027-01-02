# Inkling-2-Mini on an RTX 3090 — `int8-w8a16` profile design

Status: **approved by the operator request** (2027-01-02)
Date: 2027-01-02
Target box: RTX 3090 (24 136 MiB free), Ampere **sm_86**, CUDA 13.5, 12 host
cores, **31 GiB host RAM**, 2.8 TiB free on `/`.
Source store: `~/lsx_store/models/thinkingmachines/Inkling-2-Mini` (single
18.2 GiB BF16 shard + 0.59 GiB unindexed `mtp.safetensors`).
Artifact root: `~/lsx_store/artifacts`.
Engine: the existing `inkling_moe_loop_*` body (looped `inkling2_loop`).

## Intent

Give `thinkingmachines/Inkling-2-Mini` a second, measurable artifact profile —
`int8-w8a16` — that executes on GA10x, and run every lifecycle stage against it
on the 3090. Today the only declared profile is the historical mixed
NVFP4/MXFP8 tree (`nvfp4`, status `not-built` in this store); GA10x has no FP4
or FP8 tensor core, so the codec gate refuses it there by design.

The profile is the ONLY one this adaptation produces: no BF16 tree, no NVFP4
rebuild, no residual plane, no change to the checkpoint geometry, tokenizer,
chat/tool wire or frozen passport.

## Stage 0 facts (re-verified 2027-01-02)

| item | value |
|---|---|
| model class | new family `inkling` / variant `mini`, `model_type: inkling2_loop` |
| geometry | hidden 2304, 24 physical layers, loop `[6,18)` × 3 passes → 48 applications |
| attention | 24 heads / 8 kv heads / head_dim 128 (GQA 3); 20 sliding (window 1024) + full `{5,11,17,23}`; no RoPE; rel bank d_rel 16 × 1024; q/k L2 clip 22.627417, rel clip 8.0; log-scale floor 8192 |
| AttnRes | block 6, max sources 5; full layers 3 queries; `attn_queries.i` → layer i+1 |
| MoE | 128 experts, top-8, intermediate 1152, no shared expert; sigmoid + selection-only bias, renorm ×8.0; softcapped SwiGLU gate 4.0 / up 25.0; logit softcap 30.0 |
| loop | gate_rank 64, fixed 3 passes, 48 KV/conv cache slots |
| source precision | dense BF16 (F32 queries/bias/taps); routed experts layers 0–19 NVFP4 (E2M1 + per-16 E4M3 + amax/2688), layers 20–23 MXFP8 (signed E4M3 + ue8m0 per 32) |
| tokenizer | tiktoken BPE (`tiktoken/tokenizer.model`, kind 2), byte-identical to Inkling-2-Small; bos −1, eos 200006, pad 199999; chat_template.jinja + stage-4b loop tool codec already implemented and verified |
| ballast | vision tower 422 tensors (stripped, counted); `mtp.safetensors` 54 tensors, not in index (never read) |
| params | routed experts 24.46 B; dense projections ≈ 0.65 B; embed+unembed 0.93 B each |
| int8 estimate | experts 24.46 GB + scales 0.06 GB + dense projections 0.65 GB + embed/unembed BF16 1.85 GB + side tensors ≈ **27 GB** |
| VRAM budget | embed/unembed FP16 1.85 GB + dense I8 0.65 GB + KV (48 slots × ctx) 0.8 GB @ 2048 + scratch ≈ 3.5 GB → ~20 GB free for routed experts out of 24.5 GB |
| host budget | 31 GiB RAM: expert tree is mmap-backed through the neutral `ExpertStore` (no private pinned arena, no pinning of the whole tree) |

## Design

### D1 — What is quantized (per-output-row symmetric INT8, `int8q` contract)

Quantized to I8 codes + one F32 scale per output row (`<name>.scale`):
- dense attention projections `wq`, `wk`, `wv`, `wo`, `wr`, `attn_gate`;
- full layers' dynamic conv projections `k_sconv.weight_proj`,
  `v_sconv.weight_proj`;
- every routed expert of every layer: gate/up (de-interleaved from the
  row-interleaved `w13`) and down, decoded from the source NVFP4/MXFP8 values
  and re-encoded at 8 bits.

Kept in source precision (never quantized): embed/unembed BF16, all norms
(BF16), router weight/bias (BF16/F32), AttnRes/cross-pass queries (F32), rel
bank, L2 clip scales, conv taps, sink projection, loop controllers
(`down` BF16, `forget`/`gain` F32).

### D2 — Converter

`ConvertInklingLoopModel(input, output, CodecProfile)`; `kDefault` → nvfp4,
only `nvfp4` and `int8-w8a16` accepted (`bf16` refused before any work). The
int8 arm:
- dense quantized kinds use the host twin of the `int8_quant.h` contract
  (`scale = max_abs/127`, `q = clamp(rint(w/scale), -127, 127)`, division not
  reciprocal, all-zero row → scale 0 / zero codes);
- experts are decoded element-wise (NVFP4: E2M1 × E4M3 × per-expert global
  scale; MXFP8: signed E4M3 × 2^(ue8m0−127)), de-interleaved, then same-row
  quantized; records carry `dtype="I8"`, `w{1,3}_packed` = I·H bytes,
  `w2_packed` = H·I bytes, scales = 4·I / 4·H bytes, global scale 1.0;
- `model.index.json` records `"profile": "int8-w8a16"` and
  `int8_tensor_count`;
- the nvfp4 output is byte-unchanged (the fields are written only for int8).

### D3 — Forge profile router

`PipelineConsumesProfile(kInklingLoop)` = true, `PipelineImplementsProfile`
accepts nvfp4 + int8-w8a16 and refuses bf16; kind stays `kZayaMoe` (the int8
routed-expert GEMV kind). `DeclaredPlanes(int8, kZayaMoe)` already declares
I8 + BF16 + F32 dense, F32 norms, I8 routed experts.

### D4 — Loader / model

`InklingLoopTopology` reads `profile` + `int8_tensor_count`, projects the per
layer I8 bit into `expert_int8`, and exposes `IsInt8Profile()`,
`ExpertIsInt8(l)`, `ExpertCodec(l)` (`kNvfp4 | kMxfp8 | kInt8`).
`InklingLoopPinnedWeights` gains `is_int8` and each layer eight
`gemv::DenseWeight` companions (`*_i8`) — default-invalid in a BF16 tree, so
one encoding per projection is visible. Load rules:
- an I8 plane without a readable F32 `.scale` companion is a Load error;
- a non-int8 topology pointed at an I8 plane fails instead of reading codes as
  BF16 halves;
- expert offsets carry the int8 layout (per-row F32 scales: I for gate/up, H for
  down); `Free()` releases every plane and resets `is_int8`;
- the int8 model does not pin the 24.5 GiB expert tree into host memory; the
  store stays bounded mmap views through the neutral `ExpertStore`.

### D5 — Kernels / pipeline

- dense projections dispatch through the neutral `RunWeightGemm` (int8 arm =
  `gemv::RunLxGemmVecInt8` at seq 1); BF16 tree keeps its FP16 matvec.
- routed experts: stage each top-k expert's I8 codes + F32 row scales into the
  existing 256-byte-aligned block slab (or read the device slab), run gate/up
  with `gemv::RunLxGemmVecInt8`, the family's softcapped SwiGLU, down with the
  same GEMV, then the existing `RunInklingExpertAccumulate` (same f32 order as
  the other profiles).
- no new stream, no per-token `cudaDeviceSynchronize`, ids stay in router order.

### D6 — Lifecycle verification

Synthetic TDD tests: converter, loader (including refusals), pipeline trace +
determinism, model decode/stream/abort. Real-weight conversion on the 3090,
`--verify` clean, manifest `int8-w8a16` profile built with digest, gates
(SelfCheck framed ×3 bit-exact, FSI, CODE, DET, MCP, TOOL) run on the card, perf
measured through the harness at the canonical 2048-token protocol, model report
in `docs/model-reports/YYYY-MM-DD-<name>.md` (new dated report, the 2026-11-21
nvfp4 report stays as history).

## Non-goals

- No nvfp4/bf16 tree built here, no residual planes, no change to nvfp4
  payloads, goldens, hashes or perf rows on sm_120.
- No other model touched (`inkling-2-mini` kernel/loader/converter only; shared
  neutral layer tests stay green).
- No golden rewritten and no perf row hand-edited; a red gate is recorded as
  measured debt.

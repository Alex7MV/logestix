# Neutrino-2 on an RTX 3090 — `int8-w8a16` adaptation design

Status: **approved by the operator request** (2027-01-02)
Date: 2027-01-02
Target box: RTX 3090 (24 GiB, `sm_86`), CUDA 13.5, 12 host cores, 31 GiB host RAM
Source store: `~/lsx_store/models/FermionResearch/Neutrino-2` (moved from the
download typo path `~/lsx_model/FermionResearch/Neutrino-2`)
Artifact root: `~/lsx_store/artifacts`
Profile: `int8-w8a16` only (no bf16, no nvfp4, no residual plane).

## Stage 0 triage

| item | value |
|---|---|
| checkpoint | Fermion Research QAD release of `Inkling2LoopForConditionalGeneration`; container `neutrino-2-server.weights` (magic `FERMV510`) + `neutrino-2-mac.weights` (plaintext JSON header `FV51MAC1`) |
| model class | sibling variant of the `inkling` family (looped `inkling2_loop`), own card `neutrino-2`, own passport namespace `lsxcommon::inkling::neutrino::frozen` |
| geometry | identical to Inkling-2-Mini by measurement: hidden 2304, 24 physical layers, loop `[6,18)` × 3 passes → 48 applications, 24/8 heads, head_dim 128, 128 experts top-8, intermediate 1152, full layers {5,11,17,23}, vocab 201024 / unpadded 200058 |
| weights | custom FERM v5.1 QAD codec (dense attention LUT + per-128 scale + signs/9x9 matrix/WHT rotation; routed experts context-LUT bitstream w=4..7 bits/4 weights + per-row fp16 alpha + same rotation; embed/head tiered codebooks). Decoded offline to a canonical BF16 safetensors source tree matching the Inkling-2-Mini schema. |
| tokenizer | byte-identical `tokenizer.json` to Inkling-2-Mini; tiktoken kind 2; bos −1, eos 200006, pad 199999 |
| chat/tool template | Neutrino-2's own `chat_template.jinja`: default identity `You are Neutrino-2, a model by Fermion Research.`, developer role, default thinking effort `0.45`, tool_declare + invoke-JSON tool wire (same markers as Inkling) |
| ballast | mac header/vision absent from the BF16 source; MTP draft head not downloaded/applied |
| int8 estimate | same tree shape as Inkling-2-Mini int8-w8a16: ~27 GB, 3099 planes |

## Design

### D1 — Source extraction (offline, documented)
`tools/neutrino_ferm_extract.py` decodes the official server weights through the
vendor CPU runtime's own container layout and the reverse-engineered FERM v5.1
math into a canonical BF16 source tree (embed/head/side from the same runtime
state; dense attention from its decoded q8g128 planes; routed experts from the
hyb codec + signs/9x9/WHT transform; embed via the engine's embed-row lookup).
The decoded tree lives in the vault alongside the original Fermion files; the
C++ converter consumes the standard safetensors schema.

### D2 — Converter
`ConvertNeutrinoModel` (`inkling_moe_loop_convert.cpp`) accepts only
`int8-w8a16` (nvfp4/bf16 refused) and adds a BF16 routed-expert path: the
row-interleaved gate/up slab and down matrix are decoded row-wise and
re-encoded as per-output-row symmetric INT8 (`scale = max_abs/127`,
`q = clamp(rint(w/scale), -127, 127)`) with F32 row scales. Dense attention
projections use the same host quantizer; embed/unembed/norms/queries/router/
controllers stay BF16/F32.

### D3 — Model row and wire
New manifest row `models/FermionResearch/Neutrino-2.json`, passport
`inkling_moe_neutrino_constants.h`, class `InklingMoeNeutrinoModel` (own
`kType = "neutrino-2"`), `--neutrino` forge pipeline, and a dedicated
`inkling_moe_neutrino_tool_format` rendering the Neutrino template (identity
injection/prepending, developer role, effort 0.45, newest-call-id tool-result
name).

### D4 — Lifecycle verification
Synthetic TDD suites: constants, tool framing, model/factory identity, BF16
expert converter E2E; shared sibling loader/pipeline/kernels targets. Real
weights converted on the 3090 (`--verify` clean); SelfCheck Paris ×3 bit-exact,
FSI/CODE/DET/MCP/TOOL parity gates, 2048-token perf rows seeded through the
harness, model report in `docs/model-reports/`.

## Non-goals
- No nvfp4/bf16 artifact, no residual plane.
- No other model touched; shared Inkling targets stay green (the only shared
  code fix is the streaming contract: the callback no longer emits the trailing
  EOS token).

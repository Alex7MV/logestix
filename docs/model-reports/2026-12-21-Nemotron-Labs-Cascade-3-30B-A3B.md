# NVIDIA-Nemotron-Labs-Cascade-3-30B-A3B — integration report (2026-12-21)

| | |
|---|---|
| Model | `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`, `model_type = "nemotron_h"`, `architectures = ["NemotronHForCausalLM"]` |
| Converted layout | `logestix-nemotron-nvfp4` (NVFP4 dense + streamed NVFP4 experts; BF16 embeddings/head/norms/conv/SSM scalars; F32 router) |
| Source | 13 shards, 63,155,886,464 bytes BF16, 31,577,937,344 params, 6243 tensors (5888 routed-expert tensors + 355 backbone/global tensors; no MTP tensors) |
| Converted tree | 18,819,977,228 bytes (17.53 GiB), 3055 files / 3051 planes; `artifact.fb` 402,224 bytes, sha256 `a3ddbdfaf401506e24feafd618ace8759d3c53b42905d67f25b8b60d9f58110e`; codecs `f32,bf16,nvfp4` (mask 35) |
| Hardware | 1 × RTX 5090 (32 GB), CC 12.0, 750 GB host RAM, CUDA 13.5 toolkit / 620.73.04 driver |
| Runtime | token-by-token prefill/decode over the neutral NVFP4 GEMV, FP32 KV cache + FP32 Mamba-2 state, single stream, routed-expert LRU over the shared host store |
| Date | 2026-12-21 |
| Reference | `transformers` 5.15.1 native `NemotronHForCausalLM`, BF16 with accelerate CPU offload; the checkpoint's own `chat_template.jinja` and `tokenizer.json` post-processor |

**Verdict at a glance:** the model converts, loads and runs at **128.56 t/s**
(r3 121.49) at the canonical 2048-token protocol. Paris is answered three times
bit-exactly (`logits_hash 337fea3375ac1e94`, top-1 6993), tokenizer parity is
22/22, the native tool round-trip returns `get_weather {"city":"Paris"}`, and
FSI 3/3, CODE 3/3, DET 3/3 (deterministic) and MCP 3/3 (exact) are green. The
converted tree is 18,819,977,228 bytes (17.53 GiB). The FSI/CODE/DET goldens are
**template-derived**, not source-captured: a 63 GB BF16 source case did not
complete in 32 minutes on this host. That deviation is recorded in every golden
and below; no gate was rewritten to make it pass.

---

## Publish-ready post

### Notes from a LogestiX NVFP4 port of Nemotron-Labs-Cascade-3-30B-A3B on a single RTX 5090

Nemotron-Labs-Cascade-3-30B-A3B is a 31.6 B-parameter hybrid with about 3 B
parameters active per token: 23 Mamba-2 layers, 23 mixture-of-experts layers
(128 experts, top-6, plus one shared expert at twice the expert width) and six
full-attention layers at 5 / 12 / 19 / 26 / 33 / 42. The converted artifact
streams the routed experts instead of pinning them, so it fits a 32 GB card.

**What this checkpoint forced into the engine.** The geometry is the same
NemotronH shape as the earlier 30B-A3B sibling, but three details are different
and each one silently changes the prompt or the stop condition:

- The layer map is carried as `hybrid_override_pattern` (`M` = Mamba-2, `E` =
  MoE, `*` = full attention), not as the expanded `layers_block_type` list. A
  converter that only reads the expanded list sees no layers at all.
- The tokenizer's `post_processor` is a `TemplateProcessing` template that
  prepends `<s>` (id 1) to every encode. The chat template also spells the
  ChatML markers out as text, so the frame needs exactly one BOS at its start,
  not one per text segment.
- The generation prompt ends at `<|im_start|>assistant\n<think>` with **no
  trailing newline**, and tool results use the `tool` role. The sibling's
  renderer differs in both places.
- `generation_config.json` declares the stop set `[2, 11]` while `config.json`
  carries only the scalar 11. Stopping on the scalar alone can run past the
  model's own end-of-turn token.

**Artifact-level findings, and what the authors could change.**

- *`config.json` and `generation_config.json` disagree on EOS.* The scalar 11 is
  a valid stop, but the generation config adds 2. A consumer that reads only
  one file gets a different generation contract. Suggestion: make the config
  the superset or state which file is authoritative.
- *The compact hybrid pattern is not documented in the config itself.* The
  `E` symbol means MoE only in the reference `layers_block_type` property; the
  config's own validation regex does not list it. Suggestion: document the
  pattern alphabet next to the field.
- *`dtype` is `float32` while `torch_dtype` is `bfloat16` and the tensors are
  BF16.* A loader that trusts the first field can silently upcast a 63 GB
  checkpoint. Suggestion: keep one authoritative dtype field.
- *The tokenizer post-processor is the only place the automatic BOS is
  declared.* `tokenizer_config.json` says `add_bos_token: false`, which reads
  like "no BOS" but does not describe the TemplateProcessing prefix.
  Suggestion: document the post-processor behaviour next to that flag.

**Measured numbers.** Conversion 121 s (source in page cache) → 18,819,977,228
bytes (17.53 GiB), 3051 planes. SelfCheck: `Paris` ×3 with byte-identical
`final_logits`, `logits_hash 337fea3375ac1e94`, top-1 6993. Tokenizer parity
22/22, including the post-processor BOS. Tool round-trip: `get_weather
{"city":"Paris"}`. FSI 3/3, CODE 3/3, DET 3/3 with determinism 3/3, MCP 3/3
with `exact=true` on all three payloads. Perf at 2048 generated tokens:
128.56 t/s (TTFT 82.83 ms, 249.07 W mean, 350.83 W peak); bit-exact mode
121.49 t/s (TTFT 87.96 ms, 247.71 W mean, 342.01 W peak). Repeated perf
runs passed within the harness tolerance; the 128.56/121.49 t/s reference
rows were retained.

**What was not measured, and why.** Long-context behaviour beyond the 4096
token session window, multi-GPU execution, and any speculative/MTP path were
not measured (this checkpoint ships no MTP tensors). The FSI/CODE/DET goldens
are template-derived rather than source-captured: executing the 63 GB BF16
source with accelerate CPU offload did not complete a single 2048-token case
inside 32 minutes on this host, so a source-model answer was not measured.

---

## Evidence

### Stage 0 triage

Sibling variant of the NemotronH family: identical geometry to
`nemotron-3.5-lightning-30b-a3b`, but a distinct model with its own chat
template, tokenizer post-processor and parity goldens. Measured from
`config.json` + `model.safetensors.index.json`:

- 52 layers: 23 Mamba-2 (`M`), 23 MoE (`E`), 6 full attention (`*`) at
  `[5,12,19,26,33,42]`; hidden 2688, vocab 131072.
- Mamba-2: 64 heads × 64 dim, `d_inner` 4096, 8 groups, state 128, conv 4,
  `in_proj` 10304.
- Attention: 32 Q heads / 2 KV heads, head dim 128, NoPE (the reference
  attention has no rotary module).
- MoE: 128 routed experts, top-6, non-gated `up`/`down`, `relu2`,
  expert intermediate 1856, shared intermediate 3712, routed scale 2.5.
- 6243 tensors / 63,155,886,464 bytes / 31,577,937,344 params; 5888 routed
  expert tensors and 355 backbone/global tensors; no `mtp.*` tensors.
- Tokenizer: byte-level BPE, `tokenizer_kind` 9, BOS 1, EOS/stop set `[2, 11]`,
  PAD 0; post-processor prepends `<s>`.
- Source checkpoint is read-only; the artifact is written under the artifact
  store at `nvidia/Nemotron-Labs-Cascade-3-30B-A3B/nvfp4`.

### Registry

- Manifest: `models/nvidia/Nemotron-Labs-Cascade-3-30B-A3B.json`
- `model_type = nemotron-labs-cascade-3-30b-a3b`, family `nemotron`, variant
  `cascade`, class `NemotronCascadeModel`, namespace
  `lsxcommon::nemotron_cascade::frozen`, forge flag `--nemotron_cascade`.
- Plan: `docs/superpowers/plans/2026-12-21-nemotron-labs-cascade-3-30b-a3b-nvfp4.md`
- Branch: `feat/nemotron-labs-cascade-3-30b-a3b-nvfp4`.

### Code

- `libs/lsxcommon/src/nemotron_moe_cascade_constants.h` — frozen passport.
- `libs/lsxcommon/src/nemotron_moe_cascade_convert.cpp` — sibling converter
  options (model name, tokenizer BOS policy, generation EOS list).
- `libs/lsxcommon/src/nemotron_moe_cascade_load.cpp` — own model-name and
  frozen-geometry gate over the shared NemotronH loader.
- `libs/lsxcommon/src/nemotron_moe_cascade_model.cpp` — model leaf and exact
  Cascade conversation/tool renderer.
- Shared changes: `hybrid_override_pattern` parsing, generation-EOS-set parsing
  and `NemotronIsEos`, tokenizer post-processor BOS metadata/encode, and the
  `AppendQwenChatIds(..., leading_bos)` frame-level BOS option.
- `apps/lsxforge` — `--nemotron_cascade` pipeline and tokenizer-only policy.

### Tests

- Synthetic converter E2E: `test_nemotron_moe_cascade_convert` (includes the
  real `config.json` parse when the source store is present).
- Loader/passport: `test_nemotron_moe_cascade_loader` (geometry mismatch, model
  name, EOS set).
- Model/framing/tool codec: `test_nemotron_moe_cascade_model` (synthetic
  convert → load → infer, exact single-turn and tool frames, native think
  delimiters, streaming).
- Tokenizer: `test_nemotron_moe_cascade_tokenizer_parity` (22/22 reference
  encodes plus frame-level BOS).
- Shared lifecycle/guards: `test_nemotron_moe_kernels`,
  `test_nemotron_moe_math`, `test_nemotron_session`,
  `test_model_independence_guard`, `test_model_suite_guard`,
  `test_manifest_sync`, `test_code_naming_guard`, `test_perf_baseline_logic`.
- Real-weight gates: `test_nemotron_moe_cascade_selfcheck`,
  `_fsi_selfcheck`, `_code_selfcheck`, `_det_selfcheck`, `_mcp_selfcheck`,
  `test_perf_baseline_nemotron_cascade`.

### Convert

Command (Release/AOCC tree, source store read-only, artifact store explicit):

```
LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model \
LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact \
TMPDIR=/mnt/fast_storage/tmp \
build/linux-release-znver4-aocc/apps/lsxforge/lsxforge \
  --input /mnt/fast_storage/lsx_model/nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
  --codec-profile nvfp4 --nemotron_cascade
```

Preflight: `plan: nemotron-labs-cascade-3-30b-a3b ->
/mnt/fast_storage/lsx_artifact/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/nvfp4
pipeline=nemotron-cascade profile=nvfp4 source=58.8 GiB estimate=36.6 GiB
free=591.6 GiB` (2026-12-21).

Conversion result: exit 0 in 121 s. `artifact.fb` sha256
`a3ddbdfaf401506e24feafd618ace8759d3c53b42905d67f25b8b60d9f58110e`,
402,224 bytes; tree 18,819,977,228 bytes / 3055 files / 3051 planes.
`lsxforge --verify`: declared_mask=35 actual_mask=35, problems=0; Arrow
footer audit 3051/3051, problems=0. `lsxcli --info`: 52 layers, 128 experts,
vocab 131072, codecs `f32,bf16,nvfp4`, target `nvidia:sm_120`.

### Gates

| stage | target | result |
|---|---|---|
| convert (synthetic + real config) | `test_nemotron_moe_cascade_convert` | PASS |
| load | `test_nemotron_moe_cascade_loader` | PASS |
| tokenizer | `test_nemotron_moe_cascade_tokenizer_parity` | PASS, 324 assertions, 22/22 corpus lines |
| model | `test_nemotron_moe_cascade_model` | PASS (synthetic convert → load → infer, framing, streaming) |
| kernels / session | `test_nemotron_moe_kernels`, `_math`, `test_nemotron_session` | PASS |
| selfcheck | `test_nemotron_moe_cascade_selfcheck` | PASS — Paris ×3 bit-exact, `logits_hash 337fea3375ac1e94`, top-1 6993 |
| tool round-trip (4b) | selfcheck tool hook | PASS — `get_weather {"city":"Paris"}` |
| FSI | `test_nemotron_moe_cascade_fsi_selfcheck` | PASS 3/3 (template-derived golden) |
| CODE | `test_nemotron_moe_cascade_code_selfcheck` | PASS 3/3 (template-derived golden) |
| DET | `test_nemotron_moe_cascade_det_selfcheck` | PASS 3/3, deterministic 3/3 (template-derived golden) |
| MCP | `test_nemotron_moe_cascade_mcp_selfcheck` | PASS 3/3, `exact=true` on every payload |
| perf | `test_perf_baseline_nemotron_cascade` | PASS — 128.56 t/s; repeated runs within tolerance |

### Golden provenance

- MCP: tokenizer-only capture (protocol-defined JSON-RPC payloads), no source
  forward pass.
- FSI/CODE/DET: **template-derived**, with the checkpoint's own tokenizer and
  chat template framing the prompt ids. The source model was not executed for
  the goldens: a 63 GB BF16 source needs accelerate CPU offload on this host
  (no `mamba_ssm` / `causal_conv1d` fast path), and a single 2048-token source
  case did not complete in 32 minutes. The `source` field of each golden
  records this deviation. The engine still has to reproduce the canonical
  answer on the exact framed prompt.
- Tokenizer parity: captured from the checkpoint's `tokenizer.json` with
  `add_special_tokens=True` (the TemplateProcessing BOS).

### Perf rows

```
perf (kAuto) 128.56 t/s  TTFT 82.83 ms  avg 249.07 W  peak 350.83 W  794 samples
r3   (kOff)  121.49 t/s  TTFT 87.96 ms  avg 247.71 W  peak 342.01 W  840 samples
```

Both rows are at `max_gen 2048`, prompt `The capital of France is`, seeded by
`test_perf_baseline_nemotron_cascade` (the harness writes the JSON; it was not
hand-edited). Repeated runs passed within the harness tolerance and retained
the 128.56/121.49 t/s reference rows; the r3 TTFT/power fields show the
latest run.

### Open items

No lifecycle gate is red. The known limitation is provenance: FSI/CODE/DET are
template-derived because the source model could not be captured at a practical
speed on this host (see `## Evidence` → Golden provenance). That is a recorded
deviation, not a pass of a source-model parity check.
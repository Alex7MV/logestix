# ZONOS3-Small — NVFP4 ingestion report (2026-12-23)

| | |
|---|---|
| Model | `Zyphra/ZONOS3-Small`, `model_type = "zonos3-small"`, 48-layer hybrid GDN/global-attention latent-MoE with block AttnRes; text-generation path |
| Converted layout | `logestix-zonos3-nvfp4` (NVFP4 linear projections and routed experts; BF16/F32 embeddings, norms, router edges and heads; audio payloads preserved as deferred sidecars) |
| Source | 51,501,074,333 B, 25 files, 1,100 tensors; `lm/zonos3/params.json`, one `model.safetensors`, SuperBPE tokenizer and chat-format v1 |
| Converted tree | 49,241,120,268 B, 12,150 files: 12,132 Arrow files (12,032 routed-expert arrows, 96 per-layer plane pairs, global/refcomp/tokenizer arrows) plus 18 non-Arrow files including `artifact.fb`, tokenizer JSON and deferred audio sidecars |
| Hardware | 1 × RTX 5090 (32 GB), 768 GB host RAM, CUDA 13.5 / driver 620.73.04, `linux-release-znver4-aocc` |
| Runtime | Token-by-token decode; FP16 activations with a `2^-14` residual/branch scale; block AttnRes; GDN and full-attention layers; latent MoE through the neutral expert store/cache; greedy deterministic decode at `kOff` |
| Date | 2026-12-23 |
| Reference | Vendor `zonos3.reference` from the task checkpoint, exercised through an independent PyTorch source oracle and an artifact-plane oracle that dequantizes the exact converted NVFP4 records |

**Verdict at a glance:** the text path of ZONOS3-Small is ingested as an
independent `zonos` family with one `nvfp4` profile. The converter, SuperBPE
bridge, loader, AttnRes/GDN/full-attention/MoE runtime, chat frame and native
tool-call parser are implemented and covered by synthetic tests. On the final
artifact the lifecycle is green: SelfCheck Paris is bit-exact over three cycles
(`71586f94a1589895`), FSI/CODE/DET/MCP are 3/3, TOOLSelfCheck is 3/3 with
exact arguments, and the canonical 2048-token perf rows are seeded at
24.49 t/s (auto) and 25.08 t/s (`r3`). Audio codec, reference-compressor,
wave-encoder and autoencoder payloads are preserved and counted as deferred;
no audio execution path is claimed.

---

## Publish-ready post

### Notes from a LogestiX NVFP4 port of ZONOS3-Small on a single RTX 5090

We integrated the text path of ZONOS3-Small into our C++/CUDA inference engine
(no PyTorch at runtime) and converted the checkpoint into an NVFP4 artifact.
Thank you for publishing the reference modeling code — the hybrid is readable,
but several details silently change answers if a port guesses instead of
reading.

**Architecture facts that matter.** ZONOS3-Small is a 48-layer unified
any-to-any backbone. Thirty-six layers are Gated DeltaNet and every fourth layer
is global attention (`gdn3_global1`). The residual is not a plain add: block
AttnRes keeps 12 completed block entries and mixes them with the current
partial stream through 97 learned queries (two per layer plus the final mix).
Each block spans four transformer layers, i.e. eight attention/FFN sublayers.
The global-attention layers use interleaved-pair RoPE, per-head query
temperatures (`abs(temp)`), Q/K RMSNorm at epsilon 1e-6 and a per-head scalar
sigmoid gate. GDN uses split a/b projections, a width-4 causal convolution,
L2-normalised q/k, an exponential decay, and a per-head output norm before the
output projection.

The feed-forward path is dense only at layer 0. Layers 1–47 are latent MoE:
the router and a 640-wide latent down-projection read the FFN-normalized
stream, 256 routed experts run at hidden width 2560 with top-8 selection, and a
latent up-projection returns to the 2560-wide residual. Expert selection uses
`logit - balancing_bias`, while the mixture weights softmax the *unbiased*
selected logits. Expert rows are stored as `[gate; up]` halves; the engine
consumes them as `w1 = gate`, `w3 = up` and computes `up * silu(gate)`.

**Conversion.** The source already stores routed experts as NVFP4. We preserve
their E2M1 nibbles, per-16 E4M3 scales and per-expert global scales, repack the
half rows into the engine's gate/up layout, and quantize the BF16 linear
projections to NVFP4. Embeddings, text/audio heads, AttnRes queries, final norm,
per-layer norms, GDN constants and router bias stay BF16/F32. Full-attention
q/k rows are permuted from interleaved RoPE pairs to the engine's rotate-half
layout at conversion and marked `rope_permuted`; the loader retains a
compatibility path for older artifacts. The router's RMSNorm gain is folded
into the router columns, and the per-head temperature is folded into the
offset-form Q norm. The text head keeps the 15.0 softcap.

**Tokenizer and chat frame.** The text tokenizer is SuperBPE with a BPE-id
offset of 4 and chat-format-v1 control ids (`system=40964`, `user=40965`,
`assistant=40966`, `end=40967`, `chat=40973`). The bridge reproduces the
checkpoint's Split pre-tokenizer, byte-level BPE and literal special-token
handling; the chat frame is the vendor `[system][chat] … [user] … [assistant]`
layout. The native tool surface is an OpenAI-style object or array inside
`<tool_call>` tags, so the family has a local parser rather than changing the
shared Hermes parsers. The tool prompt includes one system-level example so
the exact-argument contract omits unrequested optional parameters.

**Checkpoint-level notes for the authors.** (1) The model is described by
`params.json`, not a `config.json`; a reader must honor
`attention_pattern="gdn3_global1"`, `residual_type="block_attnres"`,
`embedding_norm=true` and `gdn_split_ab=true` or it will silently build the
wrong graph. (2) `block_attnres_block_size=8` counts *sublayers*, so there are
four transformer layers per AttnRes block, not eight. (3) The expert tensor is
named `gate_up_proj_*` and its row order is load-bearing; we verified the
`[gate; up]` halves against the vendor reference before conversion.
(4) `router.ent_denom` and `moe_router_dim=128` are present but unused by the
reference path; the router is the 2560→256 linear with the RMSNorm gain folded
in. (5) `attention.temp` is a per-head signed temperature whose absolute value
is the Q-norm gain; treating it as a scalar or dropping the absolute value
changes global-attention outputs. (6) The audio codec, reference compressor,
wave encoder and autoencoder are substantial parts of the checkpoint; they are
preserved in the artifact but are not exercised by the text lifecycle.

**Two engine defects found and fixed on the way.** First, the shared
full-attention path applied one head's Q/K norm to every head; ZONOS is the
first family with a distinct per-head temperature, so the neutral kernel now
has an opt-in per-head norm mode with a regression test. Second, the initial
`2^-16` residual scale avoided FP16 overflow but pushed the small post-block
activations into FP16's subnormal range. The accumulated precision loss changed
router choices and flipped the FSI-02 near-tie (`R` versus `1`). A `2^-14`
scale keeps the observed 75264 unscaled maximum safely inside FP16 while
preserving the same AttnRes-invariant math; FSI-02 now emits the exact symbolic
formula.

**Measured results** (RTX 5090, `linux-release-znver4-aocc`, 2026-12-23, final
artifact `2766999e707d…`, 49.24 GB tree, 10,581 expert-cache slots):

| gate | result |
|---|---|
| SelfCheck ("Paris") | **PASS** — 3/3 bit-exact cycles, top-1 `11570`, `logits_hash 71586f94a1589895`, framed |
| FSI parity | **3/3** — includes the symbolic `Rate_A/Slip_A` formula |
| CODE parity | **3/3** |
| DET parity (3 runs each) | **3/3**, deterministic |
| MCP payload parity (JSON-RPC 2.0) | **3/3**, exact JSON documents |
| TOOLSelfCheck (tool contract) | **3/3** — schema disambiguation, exact argument types, closed tool-result loop; deterministic over 3 runs per case |
| artifact verify | **PASS** — `declared_mask == actual_mask = 35`, 12,132/12,132 Arrow footers, 144 deep payloads / 254 MiB, 0 problems |
| decode throughput | **24.49 t/s** auto / **25.08 t/s** `r3` at the canonical 2048-token protocol (TTFT 1539.08 / 1486.30 ms, 146.05 / 148.80 W average) |

**What we did not measure, and why.** The vendor serving engine targets Hopper
and cannot run this checkpoint on the 32 GB RTX 5090, so there is no vendor
end-to-end serving run. The independent PyTorch reference is the source oracle
for FSI/CODE/DET, and a second oracle dequantizes the exact artifact planes to
separate codec drift from engine defects. MCP and TOOL goldens are
protocol/contract-defined and tokenizer-only. No `bf16` or `int8-w8a16` profile
is declared, and no audio generation, ASR, TTS, reference-compressor,
wave-encoder or autoencoder execution was measured: those payloads are
preserved and counted as deferred, not claimed as working audio support. No
long-context run beyond the canonical 2048-token protocol was made.

---

## Evidence

### Stage 0 triage

Geometry read from `lm/zonos3/params.json` and the vendor reference:

| field | value |
|---|---|
| layers / hidden / heads | 48 / 2560 / 32 query, 4 KV, head dim 128 |
| layer pattern | `gdn3_global1`: 36 GDN + 12 global-attention layers (3, 7, …, 47) |
| GDN | 12 Q/K heads, 24 V heads, head dim 128, conv dim 6144, kernel 4, value dim 3072, split a/b |
| AttnRes | 97 queries, 12 blocks, 4 layers per block, block size 8 sublayers |
| MoE | layers 1–47, latent dim 640, 256 experts, top-8, expert hidden 2560 |
| dense FFN | layer 0, hidden 5120 |
| text | SuperBPE, BPE offset 4, `text_vocab=41088`, BOS 2, EOS 3, chat `end=40967` |
| audio (deferred) | 10 codebooks, audio vocab 4098, audio pad 4097, audio head 40980 rows |
| source tensors | 1,100 total; 372 NVFP4 dense tensors; 12,032 expert tensors; 437 pinned tensors; 119 refcomp tensors |

### Registry

- `models/Zyphra/ZONOS3-Small.json` — `model_type zonos3-small`, family
  `zonos`, class `ZonosMoeModel`, passport
  `libs/lsxcommon/include/lsxcommon/zonos_moe_constants.h`, namespace
  `lsxcommon::zonos::frozen`, forge flag `--zonos`, `tokenizer_kind 16`, one
  `nvfp4` profile, stages `convert/load/model/kernels/selfcheck/fsi/code/det/mcp/tool/perf`.
- `docs/MODELS.md` and `docs/SELFCHECK_MATRIX.md` are regenerated from the
  manifest; `docs/OPEN_TASKS.md` carries the deferred-audio item.

### Code

- Converter: `libs/lsxcommon/src/zonos_moe_convert.cpp` (expert row order,
  RoPE permutation, router-gain fold, deferred audio copy, tokenizer arrows).
- Loader/model: `libs/lsxcommon/src/zonos_moe_load.cpp`,
  `zonos_moe_model.cpp`, `zonos_moe_inference_pipeline.cu`.
- ZONOS kernels: `libs/lsxcommon/src/zonos_moe_kernels.cu` (embedding norm,
  AttnRes store/mix, router, text head, residual add).
- Shared fix: `libs/lsxcommon/src/lsx_attn_inference.cu` (opt-in per-head
  Q/K norm for the full-attention path).
- Tool frame/parser: `libs/lsxcommon/src/zonos_moe_tool_format.cpp`.
- Oracles: `tools/zonos3_oracle.py` (source), `tools/zonos3_artifact_oracle.py`
  (exact artifact planes), `tools/zonos3_capture_goldens.py`.

### Tests

- `test_zonos_tokenizer` — SuperBPE offset, Split regex, chat markers.
- `test_zonos_moe_convert` — synthetic conversion, frozen geometry, deferred
  accounting, expert/tokenizer/Arrow records.
- `test_zonos_moe_loader`, `test_zonos_moe_model` — synthetic load/decode,
  determinism, streaming and cooperative cancel.
- `test_zonos_moe_kernels` — AttnRes, router, per-head temperature, embedding
  and head parity.
- `test_zonos_tool_framing` — raw/chat framing and native tool-call parsing.
- Real-weight gates: `test_zonos_moe_selfcheck`,
  `test_zonos_moe_{fsi,code,det,mcp,tool}_selfcheck`.
- Perf: `test_perf_baseline_zonos3_small` (generic `test_perf_baseline`
  binary, canonical 2048-token protocol).

### Convert

```bash
lsxforge --zonos \
  --input /mnt/fast_storage/lsx_model/Zyphra/ZONOS3-Small \
  --output /mnt/fast_storage/lsx_artifact/Zyphra/ZONOS3-Small/nvfp4 \
  --codec_profile nvfp4
```

- `artifact.fb`: 1,602,440 B,
  `sha256 2766999e707d0a5ff5e33dc76cf7821c7aaadaba95f192d68123cb623796dd46`.
- Tree: 49,241,120,268 B, 12,150 files, 12,132 Arrow planes.
- `model.index.json`: `rope_permuted=true`, `attnres_blocks=12`,
  `attnres_layers_per_block=4`, 48 layers, deferred audio sidecars.
- Verify: `declared_mask=35 actual_mask=35`, 12,132/12,132 Arrow footers,
  144 deep payloads / 254 MiB, 0 problems.

### Gates (final artifact)

| gate | time | result |
|---|---|---|
| SelfCheck | 47.56 s | pass, 3 bit-exact cycles, `71586f94a1589895`, top-1 `11570` = `Paris` |
| FSI | 40.04 s | 3/3 |
| CODE | 35.61 s | 3/3 |
| DET | 61.03 s | 3/3, deterministic |
| MCP | 44.03 s | 3/3 exact JSON documents |
| TOOL | 322.15 s | 3/3, deterministic, exact arguments |

### Golden provenance

- FSI/CODE/DET: source-oracle-defined. `tools/zonos3_oracle.py` maps the
  native checkpoint names onto the vendor `zonos3.reference` and generates the
  answers; the artifact-plane oracle was used to discriminate codec drift from
  engine defects (it proved FSI-02 was engine-side).
- MCP: protocol-defined JSON-RPC 2.0 payloads, tokenizer-only capture.
- TOOL: contract-defined schema disambiguation, parameter/type isolation and
  tool-result loop closure, tokenizer-only capture; the system prompt carries
  one few-shot call so unrequested optional arguments are omitted.

### Perf rows

`tests/perf/perf_baselines.json` (seeded through the baseline harness, not
hand-edited):

| mode | t/s | gen tokens | TTFT ms | avg W | peak W | expert slots |
|---|---|---|---|---|---|---|
| perf | 24.49 | 2048 | 1539.08 | 146.05 | 155.05 | 10581 |
| r3 | 25.08 | 2048 | 1486.30 | 148.80 | 156.49 | 10538 |

### Open items

- Audio codec, reference compressor, wave encoder and autoencoder payloads
  are preserved under `pinned/audio/` and counted in `model.index.json`
  (`deferred`), but no audio execution path is implemented or claimed.
- No long-context real-weight run beyond the canonical 2048-token protocol.
- No non-NVFP4 profile is declared.

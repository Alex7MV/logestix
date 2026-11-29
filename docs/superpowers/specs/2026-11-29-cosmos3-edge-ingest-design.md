# Cosmos3-Edge — bf16 ingestion of the text (Reasoner) tower — Design

Date: 2026-11-29
Stage: 0 (triage + design; no product code yet)
Status: **awaiting operator approval**
Machine: real NVIDIA Jetson Orin NX 16 GB, sm_87, aarch64, JetPack 6.2.1
(CUDA 12.6 / V12.6.68, driver 540.4.0), штатный профиль **15 W**, 171 GB free
disk, 16 GB unified RAM, `ulimit -l` = 2 GB.
Source checkpoint: `~/lsx_store/models/nvidia/Cosmos3-Edge` (8.6 GB on disk).
Artifact store: `~/lsx_store/artifacts` (currently **empty**).

---

## 0. Intent and the why

The operator wants `nvidia/Cosmos3-Edge` adapted to this board and wants the
whole model-lifecycle protocol exercised on it: converter → manifest → loader →
kernels → tokenizer → tool bridge → SelfCheck/FSI/CODE/DET/MCP → perf → report.
The point is not "a token comes out"; it is a model that runs **natively** on
sm_87 and whose every gate is either green with evidence or declared debt.

Two operator decisions are already fixed and are not open in this document:

1. **FSI/CODE/DET goldens come from a numpy oracle** written against the source
   safetensors (precedent: `tools/gigachat4_oracle.py`,
   `tools/hy4_flash_oracle.py`). `torch`/`transformers` are not installed on the
   board and are not going to be.
2. **The only codec profile is `bf16`.** No `nvfp4` profile is declared at all
   (see §2: sm_87 does not execute FP4 in hardware, so an nvfp4 row would be a
   row nothing on this board can load).

## 1. What the checkpoint actually is (measured, not assumed)

`model_index.json` declares `Cosmos3OmniPipeline` (diffusers 0.40.0.dev0,
`architectures: ["Cosmos3EdgeForConditionalGeneration"]`, `model_type:
cosmos3_edge`). It is **not** a plain causal LM checkpoint: it is a unified
omni-modal model with two transformer towers and four weight groups.

| group | bytes on disk | params | verdict |
|---|---|---|---|
| `transformer/` — text **und** pathway (`layers.N.input_layernorm`, `self_attn.to_{q,k,v,out}`, `post_attention_layernorm`, `mlp.{up,down}_proj`, `embed_tokens`, `norm`, `lm_head`) | 3.63 GiB bf16 | **1.946 B** | **ingested** |
| `transformer/` — **gen** pathway (`add_{q,k,v}_proj`, `to_add_out`, `norm_added_{q,k}`, `k_norm_und_for_gen`, `mlp_moe_gen.*`, `*_moe_gen` norms, `norm_moe_gen`, `proj_in/out`, `time_embedder.*`, `action_*`, `action_modality_embed`) | 2.65 GiB bf16 | 1.423 B | ballast, **counted** |
| `vision_encoder/model.safetensors` (27 layers, hidden 1152) | 0.91 GiB | 0.489 B | ballast, counted |
| `vae/diffusion_pytorch_model.safetensors` (Wan 2.2 `AutoencoderKLWan`) | 1.31 GiB | 0.705 B | ballast, counted |
| `scheduler/` (UniPC), `processor_config.json`, `video_preprocessor_config.json` | — | — | not weights |

All 549 transformer tensors are BF16; no FP8, no pre-quantized planes, no
sharding tricks. `transformer/diffusion_pytorch_model.safetensors.index.json`
carries the name map; the und/gen split is by tensor name, exactly as the
reference model splits it.

### 1.1 Text geometry (from `config.json` `text_config` ⊂ `transformer/config.json`)

| field | value |
|---|---|
| hidden_size | **2048** |
| num_hidden_layers | **28** |
| num_attention_heads / num_key_value_heads | **16 / 8** (GQA, group 2) |
| head_dim | **128** (`hidden_size != heads*head_dim`; Q rows 2048, K/V rows 1024) |
| intermediate_size | **9216** |
| hidden_act | **relu2** (`down(relu(up(x)).square())`) |
| vocab_size | **131072** |
| rope_theta | **1e8**, `rope_type: default`, `mrope_section [24, 20, 20]` |
| max_position_embeddings | 131072 |
| rms_norm_eps | **1e-5** |
| attention_bias / mlp_bias | **false / false** |
| qk_norm_for_text | **false** → `norm_q`/`norm_k` are `Identity` (no qk-norm tensors exist for text) |
| use_und_k_norm_for_gen | true → `k_norm_und_for_gen` exists, is **gen-only**, hence ballast |
| tie_word_embeddings | **false** (separate `lm_head.weight`) |
| backbone_type | `cosmos3_edge_nemotron_dense` |

No hybrid layers, no MoE, no sliding window, no attention sink: 28 identical
dense decoder layers. The only exotic item is the mRoPE axes `[24,20,20]` — and
for a text-only sequence all three position axes are equal, which makes the
interleaved mRoPE **numerically identical to 1-D RoPE at θ=1e8**
(`apply_interleaved_mrope` overwrites with the same values). This is verified
per §3, not assumed.

### 1.2 Tokenizer verdict

`text_tokenizer/tokenizer.json` (17 MB, `tokenizers` format): **byte-level BPE**,
131072 vocab, 269443 merges, no normalizer, decoder `ByteLevel`,
`add_prefix_space: false`, 1000 `added_tokens`.

Pre-tokenizer is a two-stage Sequence — `Split` with the regex

```
[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
| [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
| \p{N} | ' '?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
```

then `ByteLevel`. That is exactly `tokenizer_kind = 9` (`MistralWordStream`:
Llama-3 case-runs **without** the contraction alternative, **one** digit per
number word, `[\r\n/]*` after a punctuation run) — a shipped, tested stream, so
no new pre-tokenizer is written.

Special ids: `unk 0`, `bos 1` (`<s>`), `eos 11` (`<|im_end|>`), `pad 11`.
`add_bos_token: false` in `tokenizer_config.json` and in
`text_tokenizer/tokenizer_config.json`, so the **reference tokenizer emits no
BOS**: `bos_id = -1` per the converter contract
(`libs/lsxcommon/include/lsxcommon/converter.h`). Multimodal sentinels exist and
are unused by a text-only run: `image_token_id 19`, `video_token_id 18`,
`vision_start 20`, `vision_end 21`.

`chat_template.jinja` (12 KB) is ChatML-framed with Nemotron-XML tool calling:
`<|im_start|>{role}\n…<|im_end|>`, thinking channel `<think>…</think>`
(`enable_thinking` default **True**, `truncate_history_thinking` default True),
tools rendered as `<tools><function><name>…</name><parameters>…</parameters>
</function></tools>` and calls as
`<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`.
Markers `<think>`, `</think>`, `<tool_call>`, `</tool_call>` are
**`special: false`** (they survive decode); `<|im_start|>`/`<|im_end|>` are
`special: true`. This decides the stage-4b parser shape in §6.5.

### 1.3 Feasibility on THIS board (the number that decides everything)

NVFP4 dense would have been ~1.0 GiB, but sm_87 has **no FP4 and no FP8 tensor
core** and the repo's capability table says so (`SupportedCodecs(nvidia:sm_86,
sm_87) = {F32,BF16,F16,I8}`), and invariant I1 of the hardware-native codec
contract forbids a profile that is merely software-decodable. So:

* artifact on disk ≈ **3.63 GiB** of bf16 pinned plates + 17 MB tokenizer;
* device footprint ≈ **3.63 GiB** (uploaded as fp16; sm_87 executes fp16/bf16
  mma) + KV at the run context;
* 16 GB unified RAM, ~10 GB available with the desktop up, `ulimit -l` 2 GB;
* decode roofline at 15 W: 3.63 GiB/token over ~102 GB/s LPDDR5 ⇒ **≈28 tok/s**
  ceiling, so a realistic 8–12 tok/s and a per-token wall time of 0.1 s.

That fits with room for the 2048-token perf protocol and for a multi-thousand
token SelfCheck. This is the reason a text-only bf16 ingest is the only shape of
this checkpoint that can run here at all.

### 1.4 What "the model" means after ingestion (scope statement)

**The artifact is the Reasoner's text tower.** Text in, text out. Image, video,
audio and action generation — the gen pathway, the diffusion head, the VAE and
the vision encoder — are **not** ingested and will not be. This is a scope
decision, not an accident: the 15 W Orin cannot denoise video at any useful
rate, and the engine has no diffusion sampler. It is stated in the manifest
`notes`, in `docs/MODELS.md`, and in the stage-9 report, so no reader can mistake
the artifact for "Cosmos3-Edge, full".

## 2. Invariants that shape this design

1. **Hardware-native codec (I1/I3).** `used_codecs ⊆ SupportedCodecs(active)`.
   `bf16` is native on sm_87. `nvfp4` is not, so it is not declared. This also
   re-scopes `AGENTS.md`'s "Forbidden architectures: Hopper/Ada/Ampere" line: the
   tree already ships `sm_86`/`sm_87` presets and
   `SupportedCodecs(sm_86|sm_87) ≠ 0`, per
   `docs/superpowers/specs/2026-11-24-ampere-hardware-native-codec-design.md`,
   which supersedes the blanket prohibition. The registry wins over prose.
2. **Frozen geometry.** Every number in §1.1 becomes a compile-time constant with
   `static_assert`, cross-checked against the loaded passport; a mismatch fails
   `Load`. No runtime config reads.
3. **bf16 body, fp32 reductions.** Weights stay bf16 on disk and upload as fp16;
   RMSNorm/softmax/residual reductions stay fp32 — this is what the reference
   does (§3), so it is also the cheapest way to stay in parity.
4. **Host storage.** Dense model: `pinned/*.arrow` read as mmap views
   (`LoadTensorBatchViews` family), no owning `std::vector<uint8_t>` retained,
   no `ExpertStore` (no routed experts). `test_expert_store_guard` therefore has
   nothing to add.
5. **Naming.** `corpus_dense_*` scheme: family token `cosmos`, type `dense`, so
   `cosmos_dense_{constants.h,convert.cpp,load.cpp,model.h,model.cpp,
   inference.cu}`. `cosmos` must be added to `SchemeRegex()` **and**
   `FamilyStems()` in `tests/test_code_naming_guard.cpp` in the same commit.
6. **Manifest is the only hand-written registry.** `models/nvidia/Cosmos3-Edge.json`;
   `model_targets.cmake`, `model_manifest.h`, `model_registry.inc` are generated;
   `docs/MODELS.md` regenerated.

## 3. Semantics, verified against NVIDIA's own published code (not guessed)

Two published references agree tensor-for-tensor with this checkpoint's names:

* `diffusers/models/transformers/transformer_cosmos3.py` (`Cosmos3OmniTransformer`,
  `Cosmos3VLTextMoTDecoderLayer`, `Cosmos3PackedMoTAttention`,
  `Cosmos3AttnProcessor`) — the forward the checkpoint itself runs;
* `cosmos-framework/cosmos_framework/model/generator/reasoner/nemotron_3_dense_vl/
  nemotron_3_dense_vl.py` (`Nemotron3DenseVLRMSNorm`, `Nemotron3DenseVLMLP`,
  `MultiModalRotaryEmbedding`) — the same tower on the reasoner side.

The und path, quoted:

```
und_norm  = RMSNorm_fp32(und_seq)                       # weight in fp32, cast back
q,k,v     = to_q/to_k/to_v(und_norm)                    # no qk-norm (qk_norm_for_text=false)
q,k       = rope(q), rope(k)                            # cos/sin computed fp32, cast to body dtype
attn      = softmax(q·kᵀ/√head_dim, causal, GQA 16/8)·v
residual  = und_seq + to_out(attn)
mlp_out   = down_proj(relu(up_proj(RMSNorm_fp32(residual))).square())
out       = residual + mlp_out
…×28, then norm(out) → lm_head
```

Numbered consequences the kernels must honour:

1. **RMSNorm** is `x·rsqrt(mean(x²)+1e-5)` computed in **float32** with the
   gain applied in float32, then cast back to the body dtype — not the fp16
   accumulation some other families use.
2. **relu²** = `relu(x)²` on the *up* output, then `down`; there is no gate
   projection. `nemotron_moe_kernels.h`'s `relu2` helpers are the reuse target.
3. **RoPE** uses `inv_freq = 1/θ^(2i/d)` over even indices with d = **head_dim =
   128** (not `hidden_size/heads` by accident — here they coincide, but the
   constant is pinned as `head_dim`), rotation over the **full** 128 dims
   (`rot_dim == head_dim`, so `q_pass`/`k_pass` are empty), cos/sin rounded to
   the body dtype before use.
4. **mRoPE `[24,20,20]` is identity for text.** `apply_interleaved_mrope`
   overwrites frequency slots with axis values that are equal when all three
   position ids are equal; text-only sequences are exactly that case. The engine
   therefore implements 1-D RoPE and the *converter* verifies the claim by
   checking `rope_axes_dim` sums to `head_dim/2` and `rope_type == "default"`
   (anything else is a hard error, not a silent fallback).
5. **No biases** anywhere on the text path (`attention_bias=false`,
   `mlp_bias=false`), so `load` must fail on a checkpoint that grows one.
6. **Attention scale** is `1/√head_dim`; no learned sink, no window.
7. **Output head**: final `norm` then `lm_head` (**untied**). Parity with the
   source is falsifiable by the Paris probe: a wrong final norm, a wrong rope
   theta or a wrong relu² yields a non-`Paris` top-1.

## 4. Approaches considered

| # | approach | what it costs | verdict |
|---|---|---|---|
| A | Ingest the whole omni pipeline (und + gen + VAE + vision) | new diffusion sampler, VAE decoder, timestep conditioning, action heads; ≥9 GiB of weights on a 15 W 16 GB board; every existing engine layer (KV cache, selfcheck, perf protocol) is LLM-shaped | rejected: nothing on this board could run it, and none of it is a language model |
| **B** | **Text (Reasoner) tower only, bf16 profile, 9 stages green** | the artifact answers text, not images; the und/gen split must be proven against the published reference | **chosen** |
| C | Wait for `transformers` to ship `Cosmos3EdgeForConditionalGeneration`, then capture goldens from HF | `packages/transformers-cosmos3` exists but needs torch on the board; the goldens would still be a re-implementation of the same math | rejected by operator decision (numpy oracle), and it would not remove the need for our own forward |

## 5. Architecture of the change

### 5.1 Files

```
libs/lsxcommon/include/lsxcommon/cosmos_dense_constants.h   frozen geometry + asserts
libs/lsxcommon/src/cosmos_dense_convert.cpp                lsxforge --cosmos
libs/lsxcommon/src/cosmos_dense_load.cpp                   bf16 pinned plates → fp16 VRAM
libs/lsxcommon/src/cosmos_dense_model.h                    CosmosDenseModel (final IModel)
libs/lsxcommon/src/cosmos_dense_model.cpp                  Load/Infer/Unload/Inspect/SelfCheck/Tokenizer + 4b virtuals
libs/lsxcommon/src/cosmos_dense_inference.cu               attn + rope + relu2 + rmsnorm + lm_head
apps/lsxforge/src/…                                        the --cosmos flag
tests/test_cosmos_dense_convert.cpp                        label convert, TIMEOUT 120
tests/test_cosmos_dense_loader.cpp                         label load
tests/test_cosmos_dense_model.cpp                          label model, + pre-set abort case
tests/test_cosmos_dense_kernels.cu                         label kernels
tests/test_cosmos_tool_framing.cpp                         label fast, synthetic tokenizer
tools/cosmos_oracle.py                                     numpy source reference
models/nvidia/Cosmos3-Edge.json                            the manifest
docs/model-reports/2026-11-29-Cosmos3-Edge.md              stage 9
```

`kType = "cosmos-edge"`, class `CosmosDenseModel`, namespace
`lsxcommon::cosmos::frozen`, `forge_flag --cosmos`, vault
`{org: nvidia, dir: Cosmos3-Edge, env: LSX_TEST_COSMOS3_EDGE_ROOT}`, alias
`cosmos3-edge` (lower-cased vault dir). No geometry collision with any existing
passport (2048/28/9216/131072/relu2 is unique; dory's 131072 vocab sits on
2560/72).

### 5.2 Artifact layout (`<artifact root>/nvidia/Cosmos3-Edge/bf16/`)

`artifact.fb` (codec mask `bf16`, target `nvidia:sm_87`, no residual), one
`pinned/` record batch (`PinnedSchema`, raw bf16 rows: `embed_tokens`,
`lm_head`, `final_norm`, and the 28 layers' `q|k|v` fused + `o` + `up` + `down`),
plus `tokenizer/*.arrow`, `chat_template.jinja`, `model.index.json` with the
`deferred` block counting **every** stripped tensor by name family
(`gen_pathway`, `vision_encoder`, `vae`, `time_embedder`, `action_head`) — a
strip that is not counted is a defect.

### 5.3 Converter contract

Reuse the dense-family shape (`dory_dense_convert.cpp`, `phi_dense_convert.cpp`):
scan **`<ckpt>/transformer/`** (not the checkpoint root — a new wrinkle worth a
test), parse `transformer/config.json` + `config.json`, classify every tensor
(`text_und` / ballast-by-name), hard-error on an unknown name, then write raw
bf16 records when `ProfileUsesNvfp4Weights(profile) == false` and NVFP4 records
otherwise — so the same converter can emit an nvfp4 profile on a Blackwell host
later without a rewrite, while **this** row declares only `bf16`.

### 5.4 Loader/inference contract

`gemv::DenseWeight` plates + `RunWeightGemm` (the shared dense path Task 15a
wired for phi/qwen/dory), `fastload::RunUploadJobs` with
`CvKind::kBf16ToHalf`, a dense bf16 arena freed in `Free()`. Frozen-geometry
cross-check against the passport. One stream, no per-token
`cudaDeviceSynchronize`, `RunUnderResidencyLock` around decode, one
`GenerationStream::Emit` per token, `req.abort_flag` honoured between steps,
`TeardownContext()` in `TeardownWeights`, filled `InferenceResult`
(`output_text` + `weight_resident_bytes`). Paris SelfCheck is incremental (1→2
tokens) like `QwenV5Model::SelfCheck`.

### 5.5 Stage 4b — tool bridge

Format = **Nemotron-XML** (verified in §1.2, not guessed): tools in `<tools>`,
calls in `<tool_call><function=…><parameter=…>…</parameter></function></tool_call>`,
markers non-special so parsing works from decoded text. The repo already owns
this codec in `nemotron_ultra_tool_format.cpp`; if a byte-level diff against the
template is clean, `cosmos_dense_model.cpp` delegates to `tools::` and **no new
renderer is written** (the skill's "do not add a native renderer without
re-verifying the round-trip" rule). Verdict goes into `test_model_suite_guard`'s
tool-verdict table.

### 5.6 Gates and their sources

| gate | source of truth | note |
|---|---|---|
| SelfCheck (Paris ×3, bit-exact) | engine, `FastMathMode::kOff` | `selfcheck_max_gen` and `selfcheck_bit_exact` are declared **from measurement**, never copied from a sibling |
| FSI / CODE / DET | `tools/cosmos_oracle.py` on the source shards, greedy/fp32 | answer-level, so fp16 body vs bf16 source is inside tolerance |
| MCP | `tools/mcp_capture.py`, tokenizer-only (protocol-defined JSON-RPC 2.0), no forward pass | cheap even on this board |
| perf | harness (real weights, canonical 2048-token protocol) | row seeded by running the target, never by hand |
| tool round-trip | synthetic tokenizer fixture | `fast` |

### 5.7 The oracle (`tools/cosmos_oracle.py`)

mmap the two `transformer/` shards, decode BF16 as `uint16 << 16` → float32
(exact), implement §3 in float32 numpy, greedy decode. 1.95 B params ⇒ ~4 GFLOP
and ~3.6 GiB of reads per token: expect ~1–2 s/token, i.e. minutes per prompt
set, which is acceptable for a one-off capture. Determinism: greedy only, no
sampling, no fp16, fixed context.

## 6. Risks, each with a falsifier

| risk | how we find out | response |
|---|---|---|
| our und/gen split is wrong (a gen tensor is needed by the text path) | Paris probe + FSI: garbage logits, not a near miss | re-read the reference, extend the classifier deliberately |
| reference applies something we dropped (modality embed, extra scale, a final norm variant) | Paris probe; per-layer cosine against the oracle at layer 0/13/27 | add it, or record the difference |
| fp16 body flips an FSI/CODE/DET answer vs the bf16 source | the gates themselves | residual/precision is *not* available on this board (`bf16` is the ceiling of the storage profile); the honest outcome is a declared-debt row with the measured margin |
| 15 W throughput makes a gate time out | ctest run | raise the target TIMEOUT with the measured number, never lower the protocol |
| unified RAM: weights + KV + page cache over 16 GB | `nvidia-smi`/`tegrastats` during SelfCheck | keep context modest for gates, 2048 for perf |

## 7. Left to the builder (implementation order = the plan)

1. constants header + naming guard (failing test first);
2. converter + synthetic E2E convert test;
3. manifest + generated registries + `docs/MODELS.md`;
4. loader + model stage with synthetic fixtures;
5. kernels/inference;
6. tokenizer bridge + 4b tool bridge + framing test;
7. real-weight SelfCheck, then MCP, then FSI/CODE/DET via the oracle;
8. perf row through the harness;
9. report + `docs/SELFCHECK_MATRIX.md` + `docs/OPEN_TASKS.md` row.

Verification is scoped, per the protocol: `ctest --preset jetson-orin-release-fast`
(the guards) plus `-R cosmos` for this row's targets; the label sweeps are for
infrastructure work and are **not** part of an ingestion. Anything not run is
named in the report.

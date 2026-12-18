# NemoChonk-Nano-95B-A7B-Preview — NVFP4 ingestion report (2026‑12‑17)

| | |
|---|---|
| Model | `mistralai/NemoChonk-Nano-95B-A7B-Preview` ("Mistral 5 Nano — NemoChonk 95B Preview"), `model_type = "mistral-5-nano-95b"`, architecture Mistral Large 5 (`MistralLarge5ForCausalLM`), text tower only |
| Converted layout | `logestix-mistral5-nano-nvfp4` (NVFP4 full-attention + indexer `wq_b` + shared/dense FFN and routed experts; GDP projections, norms, routers, latent projections, embeddings and head stay BF16/F32) |
| Source | 63.3 GB (`63 283 851 710` B of tensors), 4 `consolidated-*` shards, 60 861 tensors, `params.json` + `tekken.json` v15 (no `config.json`) |
| Converted tree | 59 007 598 083 B, 14 411 Arrow files: 1 056 pinned tensors (4 globals + 948 BF16/F32 layer edges + 104 NVFP4 planes across 32 layers) and 14 336 routed-expert arrows (`experts/layer_<b>/exp_<e>.arrow`, uniform) |
| Hardware | 1 × RTX 5090 (32 GB), 768 GB host RAM, CUDA 13.5 / driver 620.73.04, `linux-release-znver4-aocc` |
| Runtime | token-by-token decode; 3-stream wide residual; GDP linear attention (conv width 4 + Householder delta rule) + DSA sparse MQA (NoPE, indexer 4×128 top-2048, FP8 indexer + FP8 KV cache); streamed mmap `ExpertStore` + device slot LRU (4 555 slots of 20 480) |
| Date | 2026-12-17 |
| Reference | `mistral/Mistral5-NemoChonk-Preview` (`vllm/models/mistral/mistral_large5/nvidia/{model,moe,mlp,gdp,gdp_log_decay,gdp_decode_prep,indexer,sparse_mqa,sparse_mqa_fp8_cache,wide_residual}.py`) and `mistral-common` 1.13.0 tekken v15 |

**Verdict at a glance:** a 95B-total / 7B-active hybrid that ports cleanly once
six non-obvious components are read from the reference rather than guessed — the
GDP Householder delta rule, the wide 3-stream residual gates, the latent shortcut
MoE (experts live in a 768-wide latent space, router reads the pre-attention
stream), the clamped squared-ReLU, the DSA indexer with FP8 keys and a
power-of-two KV cache, and the tekken v15 frame. On the real weights the
converted model is coherent and deterministic: Paris ×3 with bit-identical
logits (`6e6db8fda3af19e9`), FSI/CODE/DET/MCP 3/3, native tool round-trip
`get_weather {"city": "Paris"}`, and **14.81 t/s** at the canonical 2048-token
protocol on one RTX 5090.

---

## Publish-ready post

### Notes from an independent NVFP4 port of Mistral 5 Nano

We integrated Mistral 5 Nano (NemoChonk 95B, preview) into our own C++/CUDA
inference engine (no PyTorch at runtime) and converted the consolidated MXFP4
release into an NVFP4 artifact. Thank you for publishing the reference modeling
code — the architecture is a readable hybrid, and the details below are the ones
that silently change answers if a port guesses instead of reading.

**Architecture facts that matter.** The checkpoint is 72 sublayer slots collapsed
into 40 decoder blocks by `hybrid_layer_pattern = "M-M-M*EMEMEM*EMEMEMEM*…"`:
there are 32 **Gated DeltaProduct (GDP)** linear-attention blocks (`M`), 8
**DSA sparse-MQA** blocks (`*`, at blocks 3, 7, 12, 17, 22, 27, 32, 36), 4 dense
FFN blocks (`-`, blocks 0, 1, 38, 39), 28 MoE blocks (`E`) and 8 blocks with no
FFN. Every block is wrapped in a **3-stream wide residual**: each sublayer reads
a learned mixture `mix = Σ_s σ(read_logit[s])·stream[s]`, applies its RMSNorm
and branch, and writes back with `stream[s] ← stream[s]·(1 − 0.1·σ(−retention_logit[s])) + update·2·σ(write_logit[s])`.
The model starts from the embedding repeated into all three streams and ends
with a learned readout of the three streams plus a final RMSNorm.

GDP is a Householder-product delta rule: a width-4 causal convolution with SiLU
over the q/k/v projections, then per token 3 consecutive rank-1 state updates
only the first of which applies the exponential decay
`log_decay = −exp(A_log)·softplus(decay + dt_bias)` (the other two are the
native `-inf → softplus(0)` identity), L2-normalised q/k with ε = 1e-6, an
output gate `silu(gate)` applied *before* the per-head RMSNorm (group size 64),
and the `o_norm` per-head group RMSNorm. The DSA block is 16 query heads over
one KV head at 256 with no position embedding; its indexer (4 heads × 128,
top-2048) stores LayerNorm'd, FP8-quantised keys and scores cached keys as
`Σ_h w_h·relu(q_h·k)`. At ≤ 2048 tokens every key is selected, so short prompts
never exercise the top-k cut, which is why we test the indexer kernels against a
host reference separately.

The MoE blocks are **latent shortcut MoE**: the router and the down-projection
read a second wide-residual read of the *pre-attention* stream
(`shortcut_moe_pre_norm`), each of the 10 selected experts runs in the 768-wide
latent space (4096-wide intermediate), the summed latent output passes a
RMSNorm and the up-projection before being added to the shared expert and the
dense write. The router is sigmoid with a score-space load-balancing bias
(`σ(logit) + bias`), top-10 renormalised by `routed_scale = 3.16`. Both the
dense FFN and the experts use the clamped squared-ReLU
`relu(16·tanh(x/16))²`.

**Conversion.** The source splits precision already: GDP projections, norms,
router, latent projections, embeddings and head are BF16; full-attention
`wq/wk/wv/wo`, indexer `wq_b`, shared experts and dense FFN are MXFP8; routed
experts are MXFP4 (E2M1 nibbles + one E8M0 exponent per 32). We keep the BF16
edges at BF16 (the exponential decay of the delta rule amplifies weight error),
turn the MXFP8 linears into NVFP4, and repack/re-quantize the MXFP4 experts to
per-16 E4M3 NVFP4 into the engine's non-gated expert layout (`w3 = up`,
`w2 = down`, `w1` empty). `A_log`, `dt_bias`, the three gate logit vectors and
`router_biases` stay FP32 (the router bias is BF16 in the checkpoint and is
widened on conversion). Vision tower (`vision_encoder.*`, adapter, patch merger,
pre-projector norm) and the MTP head (`mtp_layers.*`, `mtp_linear.*`, `mtp_norm*`)
are stripped and counted: 276 + 2 081 tensors.

**Tokenizer and chat frame.** The release ships only `tekken.json` (v15): 1 000
special tokens at ids 0..999 followed by 261 144 byte-level BPE ranks, with the
right-grouped `\p{N}{1,3}` number pre-tokenizer. Special tokens are resolved from
the explicit table, not matched literally — the v15 encoder's behaviour. The
chat frame is the v15 `InstructTokenizerV15` one: `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]body[/INST]`,
tools as a Python-style JSON list after `[AVAILABLE_TOOLS]`, calls as
`[TOOL_CALLS]name[ARGS]{json}`, tool results as `[TOOL_RESULTS]content[/TOOL_RESULTS]`
with no call id. We verified the encoder and frame id-for-id against
`mistral-common` 1.13.0 on the checkpoint's own `tekken.json`.

**Checkpoint-level notes for the authors.** (1) The release is a consolidated
layout (`params.json` + `consolidated-*.safetensors` + `tekken.json`) with no
`config.json` and no `chat_template.jinja`, so generic `transformers` /
`AutoTokenizer` tooling cannot even identify the class; the model card is the
only place `MistralLarge5ForCausalLM` is named. (2) `params.json` carries the
hybrid layout as a 72-character pattern where the mixer symbol of a sublayer
also owns the following FFN slots; parsing it as one-character-per-block would
misassign 32 blocks. (3) `moe.routed_scale = 3.16` is a JSON double, so tests
that compare it against a `float32` constant must compare at float precision —
an exact `double` comparison rejects the checkpoint. (4) `dsa.sharing` is a
72-entry comma list that is `"full"` at every full-attention sublayer here (no
cross-layer indexer sharing), but the key exists and a reader that ignores it
will be wrong on a checkpoint that does share. (5) The GDP decay projection is
split into `attention.w_decay` and `attention.w_beta`; the reference stacks
them into a fused `w_decay_beta` GEMM. Their output ordering is decay-then-beta,
and `w_beta` is `heads × num_householder` columns, not `heads`.

**One engine defect found and fixed on the way.** The first SelfCheck run was
coherent but *not* bit-identical across its three cycles (three different logits
hashes). The cause was in our expert staging path, not the model: the decode
loop read each expert's NVFP4 global scale from the host `MoEExpertDb` parsed
entries, which the host LRU evicts (zero-filling the entry) once the working set
exceeds its `max_open` bound; a device-cache hit then paired a resident slot with
a zero scale, so the same token could take a different path depending on which
entries happened to be parsed. The loader now keeps host per-expert scale arrays
sized to `layers × experts`, filled when an expert is first staged. After that
the three cycles are bit-identical (`6e6db8fda3af19e9`).

**Measured results** (RTX 5090, `linux-release-znver4-aocc`, 2026‑12‑17,
7 842 MiB pinned dense graph + 4 555 / 20 480 expert slots, converted tree
59.0 GB):

| gate | result |
|---|---|
| SelfCheck ("Paris") | **PASS** — bit-exact over 3 cycles, `logits_hash 6e6db8fda3af19e9`, top-1 `34`, framed; the answer window closes with "…The capital of France is **Paris**." |
| tool-call round-trip | **PASS** — native `get_weather {"city": "Paris"}` rendered and parsed on real weights |
| FSI parity | **3/3** (template-derived golden; answer read after `[/THINK]`, id 35) |
| CODE parity | **3/3** (template-derived golden) |
| DET parity (3 runs each) | **3/3**, deterministic |
| MCP payload parity (JSON-RPC 2.0) | **3/3**, byte-exact (`exact=true`) on all three payloads including `-32602` |
| artifact verify | **PASS** — 14 411/14 411 files, `declared_mask == actual_mask = 35` (f32/bf16/nvfp4), deep 56 272 MiB payload audit, 0 problems |
| decode throughput | **14.81 t/s** auto / **14.80 t/s** r3 (bit-exact) at the canonical 2048-token protocol (TTFT 3 583.2 / 3 522.3 ms, 146.5 / 146.4 W avg, 162.1 / 165.6 W peak, 6 891 / 6 895 power samples) |

**What we did not measure, and why.** The 63 GB MXFP4 source is a consolidated
release whose reference runner targets multiple GPUs and has no `transformers`
model class, so no source forward pass exists on this card. The parity goldens
committed here are therefore **template-derived**: `expected` is each prompt
set's canonical answer, while `input_ids` are framed with the checkpoint's own
`tekken.json` through `mistral-common` v15 (byte-identical to the engine's frame).
The `source` field of every golden says `prompt-template`. No `bf16` profile —
nvfp4 is the only profile declared, and the card cannot hold a 63 GB source tree
resident anyway. No long-context run: the checkpoint declares 1 048 576
positions, but the canonical perf protocol is 2048 tokens and the indexer's
top-k cut beyond 2048 is covered by kernel parity tests, not by a real-weight
generation. The vision tower and MTP head are stripped, so the artifact is a
text-only model.

---

## Evidence

### Stage 0 triage

`/mnt/fast_storage/tmp/nemochonk_plan.md` (session notes; geometry, hybrid
pattern, tokenizer verdict, ballast count). Geometry summary:

| field | value |
|---|---|
| hidden / vocab | 3 072 / 262 144 (1 000 special + 261 144 base) |
| blocks / sublayers | 40 / 72 |
| mixers | 32 GDP (`linear_num_key_heads = linear_num_value_heads = 24`, `key_dim 128`, `value_dim 64`, `num_householder 3`, `conv_kernel 4`) + 8 DSA sparse MQA (`16` q heads / `1` KV head, `head_dim 256`, NoPE; indexer `4×128`, top-2048, FP8 indexer + FP8 KV) |
| FFN | 28 MoE (`512` experts, top-10, `expert_hidden_dim 4096`, `expert_latent_dim 768`, `num_shared_experts 1`, `routed_scale 3.16`, `router_bias_space "score"`, `renorm_strategy NORMALIZED_SIGMOID`), 4 dense (`intermediate 12 288`), 8 none |
| wide residual | `num_residuals 3`, `max_forget 0.1` |
| activation | `squared_relu` with `squared_relu_tanh_clamp_scale 16` |
| tokenizer | tekken v15 (1 000 special tokens, grouped-number pre-tokenizer) |
| ballast | 276 vision tensors + 2 081 MTP tensors |

### Registry

- `models/mistralai/NemoChonk-Nano-95B-A7B-Preview.json` — `model_type
  mistral-5-nano-95b`, family `mistral`, variant `nano`, class
  `Mistral5NanoMoeModel`, passport
  `libs/lsxcommon/src/mistral_moe_nano_constants.h`, namespace
  `lsxcommon::mistral_nano::frozen`, forge flag `--mistral_nano`,
  `tokenizer_kind 15`, vault `mistralai/NemoChonk-Nano-95B-A7B-Preview`, env
  `LSX_TEST_MISTRAL_5_NANO_95B_ROOT`, `selfcheck_frame_prompt true`,
  `selfcheck_max_gen 128`, `selfcheck_bit_exact true`, `tool_roundtrip true`.
  The `nvfp4` profile is `built` and pins the artifact below, the five gate
  verdicts and the two perf rows.
- `python3 tools/gen_model_manifest.py --check --strict --root .` → clean;
  `docs/MODELS.md` and `docs/SELFCHECK_MATRIX.md` regenerated in the same commit.
- `tools/source_class_baseline.json` carries the new row: the consolidated
  layout has no `config.json`, so `source_class` stays undeclared by design.

### Code

| file | role |
|---|---|
| `libs/lsxcommon/src/mistral_moe_nano_constants.h` | frozen passport + verification class |
| `libs/lsxcommon/include/lsxcommon/mistral_moe_nano_convert.h` | `NanoTopology`, tensor classifier, converter entry |
| `libs/lsxcommon/src/mistral_moe_nano_convert.cpp` | `params.json` parse, classifier, per-plane quantization, expert repack/requant, index writer |
| `libs/lsxcommon/include/lsxcommon/mistral_moe_nano_load.h` | pinned weights, layer weights, expert store handles |
| `libs/lsxcommon/src/mistral_moe_nano_load.cpp` | upload, neutral `MoEExpertDb` + `ExpertDeviceCache`, host expert-scale arrays |
| `libs/lsxcommon/include/lsxcommon/mistral_moe_nano_kernels.h` | kernel launcher contract |
| `libs/lsxcommon/src/mistral_moe_nano_kernels.cu` | wide residual, router, clamped relu2, GDP conv + recurrence + gated o_norm, indexer, FP8 KV write, sparse MQA |
| `libs/lsxcommon/include/lsxcommon/mistral_moe_nano_inference_pipeline.h` | session + generation contract |
| `libs/lsxcommon/src/mistral_moe_nano_inference_pipeline.cu` | `NanoSession` allocation, token-by-token decode, sampling/streaming/abort |
| `libs/lsxcommon/src/mistral_moe_nano_model.{h,cpp}` | `Mistral5NanoMoeModel` (`kType "mistral-5-nano-95b"`), geometry gate, Paris SelfCheck, v15 tool bridge |
| `libs/lsxcommon/src/mistral_moe_tool_format.{h,cpp}` | `MistralFormat::kMistral5` v15 render/parse codec |
| `libs/lsxcommon/src/tokenizer_convert.cpp`, `tokenizer.cpp`, `model_integrity.cpp` | `BuildTokenizerArrowFilesTekken`, `tokenizer_kind 15`, `BuildAndVerifyTokenizerTekken` |
| `apps/lsxforge/src/{cli.h,cli.cpp,main.cpp,codec_profiles.cpp,preflight.cpp}` | `--mistral_nano` pipeline; preflight accepts `params.json` + `tekken.json` |
| `tools/nemochonk_nano_capture.py` | template-derived golden capture (mistral-common v15 framing) |

### Tests

| test | what it pins |
|---|---|
| `tests/test_mistral_moe_nano_tokenizer.cpp` | synthetic tekken bridge + real `tekken.json` encode parity against mistral-common 1.13.0 (17 assertions) |
| `tests/test_mistral_moe_nano_convert.cpp` | synthetic checkpoint (`test_mistral_moe_nano_fixture.h`): classification, raw/F32/NVFP4 records, expert layout, index counts (328 assertions) |
| `tests/test_mistral_moe_nano_loader.cpp` | synthetic converted tree: upload, expert cache slot staging/LRU, missing-tensor refusals (181 assertions) |
| `tests/test_mistral_moe_nano_kernels.cu` | every family kernel vs a host reference (300 assertions): wide residual read/write, router sigmoid+bias top-k with tie order, clamped relu2, GDP conv + Householder recurrence, FP8 KV cache, indexer K/Q/scores, sparse MQA |
| `tests/test_mistral_moe_nano_tool_framing.cpp` | v15 render text vs mistral-common transcripts (plain, effort validation, tools + call + result) and token-bridge render/parse round-trip |
| `tests/test_mistral_moe_nano_model.cpp` | synthetic end-to-end Load/Infer: determinism, final-logits bit equality, streaming callback, pre-set abort, unload |
| `tests/test_selfcheck_driver.cpp` (`test_mistral_moe_nano_selfcheck`) | Paris ×3 bit-exact + real-weight tool round-trip |

### Convert

```
LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact \
LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model \
build/linux-release-znver4-aocc/apps/lsxforge/lsxforge --mistral_nano \
    --input /mnt/fast_storage/lsx_model/mistralai/NemoChonk-Nano-95B-A7B-Preview \
    --codec-profile nvfp4
```

Preflight: `plan: mistral-5-nano-95b -> …/nvfp4 pipeline=mistral-nano
profile=nvfp4 source=58.9 GiB estimate=36.7 GiB free=1388.3 GiB` (warning
`source-class-undeclared`, expected). Conversion:
`Mistral 5 Nano conversion: 40 blocks (8 full, 28 MoE), 14336 experts, 1056
pinned tensors, 276 vision tensors stripped, 2081 MTP tensors deferred,
tokenizer=tekken` → `artifact.fb written: profile=nvfp4 mask=35 planes=14411
(scan: 14411 files, 14411 from the write ledger, 8 threads)`, 2 min 10 s wall /
10 min 11 s user on 16 threads.

`--verify` with `LSX_ARROW_AUDIT_FULL=1`:

```
artifact verify: declared_mask=35 actual_mask=35 deep=1 problems=0
arrow verify: files=14411 footer_ok=14411 deep=14411 deep_MiB=56272 problems=0
```

Digest and sizes: `sha256(artifact.fb) = 43ef82f1e0a1df0400b570655bc9583709bcba019fea85ee68db6413abbb161d`,
`artifact.fb` 1 901 736 B, tree 59 007 598 083 B.

### Artifact structure (measured on the 59.0 GB tree)

| fact | value |
|---|---|
| `pinned/` | `global.arrow` (4 tensors: embed/head BF16, final norm BF16, readout logit F32), 40 `layer_N.arrow` (948 records total: BF16 edges, F32 gate logits and router biases), 32 `layer_N_nvfp4.arrow` (104 planes: 8 full blocks × 5 incl. indexer `wq_b`, 4 dense × 2, 28 MoE shared × 2), tokenizer vocab/merges arrows |
| `experts/` | 28 layer dirs × 512 experts = 14 336 files, 3 538 944 B each (uniform): `up [4096,768]` + `down [768,4096]` NVFP4 per-16 E4M3, `w1` empty |
| `model.index.json` | `layout 2`, `model "Mistral-5-Nano-95B"` (normalizes to `mistral-5-nano-95b`), `num_layers 40`, `num_sublayers 72`, full-attention blocks `[3,7,12,17,22,27,32,36]`, `ffn_layer_types` 4 dense / 28 moe / 8 none, `indexer_layers` = full blocks, `total_pinned_tensors 1056`, `total_experts 14336`, `skipped_visual_tensors 276`, `deferred.mtp_tensors 2081`, `tokenizer "tekken"`, `tokenizer_kind 15` |
| `artifact.fb` | profile `nvfp4`, `codec_mask 35 = {F32, BF16, NVFP4}`, 14 411 planes |

### Gates (real weights, Release/AOCC tree)

Serial runs on `build/linux-release-znver4-aocc`, `-j 1`, `LSX_ARTIFACT_ROOT`
and `LSX_SOURCE_ROOT` exported:

| target | verdict |
|---|---|
| `test_mistral_moe_nano_convert` | pass (0.51 s, Debug) |
| `test_mistral_moe_nano_loader` | pass (0.43 s, Debug) |
| `test_mistral_moe_nano_tokenizer` | pass — synthetic + real `tekken.json` parity (Debug) |
| `test_mistral_moe_nano_model` | pass (0.47 s, Debug) |
| `test_mistral_moe_nano_tool_framing` | pass (0.10 s, Debug) |
| `test_mistral_moe_nano_kernels` | pass (0.34 s, Debug; 300 assertions) |
| `test_mistral_moe_nano_selfcheck` | **pass** — Paris ×3 bit-exact `6e6db8fda3af19e9`, top-1 34, tool round-trip green (35.33 s) |
| `test_mistral_moe_nano_fsi_selfcheck` | **3/3** (82.67 s), template-derived golden |
| `test_mistral_moe_nano_code_selfcheck` | **3/3** (66.43 s), template-derived golden |
| `test_mistral_moe_nano_det_selfcheck` | **3/3** deterministic (214.72 s), template-derived golden |
| `test_mistral_moe_nano_mcp_selfcheck` | **3/3** `exact=true` (79.14 s), protocol-defined golden |
| `test_perf_baseline_mistral_nano` | **seeded** — 14.81 t/s `perf`, 14.80 t/s `r3` at 2048 tokens (recorded by the passing test) |

Debug-scoped run: `ctest --test-dir build/linux-debug -R
"test_mistral_moe_nano_(convert|loader|tokenizer|model|tool_framing|kernels)"
-j1` → 6/6 pass; the five real-weight gates SKIP in Debug by design (no artifact
loaded there). Fast-guard sweep `ctest --test-dir build/linux-debug -L fast -j24`
→ 241/241 pass (15 SKIP are store-dependent guards).

### Golden provenance

`tools/nemochonk_nano_capture.py` writes the four goldens to
`tests/fixtures/{fsi,code,det,mcp}/mistral-5-nano-95b.json`. Each case's
`input_ids` come from the checkpoint's own `tekken.json` through
`mistral-common` 1.13.0 `EncodeChatCompletion` (the same frame the engine's
`BuildPromptInputIds` renders); `expected` is the prompt set's canonical answer
(`source: "prompt-template (source not runnable locally: …)"`). Every case
carries `answer_start_token_id = 35` (`[/THINK]`), so the verifier reads the
final answer after the inline reasoning block. `mcp` is protocol-defined and
tokenizer-only, as for every other model.

### Determinism defect found and fixed (expert cache)

The first SelfCheck run produced three different logits hashes across its three
cycles while each cycle was coherent. Root cause: the decode loop fetched each
expert's NVFP4 global scales from `pw.experts.entries[flat]`, but the host
`MoEExpertDb` LRU is bounded by `max_open = 1024` and evicts parsed entries
(zeroing them) while the device slot cache still holds the expert; a hit then
multiplied by a zero global scale. The loader now keeps host arrays
`expert_w3_gs` / `expert_w2_gs` (sized `layers × experts`), populated when an
expert is first staged (`EnsureMistralNanoExpertResident`), and the pipeline
reads them. After the fix the three cycles are bit-identical.

### Throughput: what the seeded baseline measures on this card

Measured by `test_perf_baseline_mistral_nano` on the real artifact (canonical
protocol: prompt `"The capital of France is"`, 2048 generated tokens):

| mode | t/s | TTFT | avg W | peak W | slots |
|---|---|---|---|---|---|
| `perf` (auto fast-math) | **14.81** | 3 583.20 ms | 146.51 | 162.10 | 4 555 |
| `r3` (bit-exact, `FastMathMode::kOff`) | **14.80** | 3 522.26 ms | 146.41 | 165.60 | 4 513 |

The decode is bound by the expert store: 28 MoE blocks × 10 experts = 280 expert
records of 3.37 MiB each (~990 MB) are read per token, and the working set fits
the 4 555 device slots (≈15.0 GiB of the card); the 7 842 MiB dense graph
(embedding + head alone are 2 × 1.61 GB BF16) leaves the rest of the 32 GB card
to the slot cache. The near-zero `perf`/`r3` gap (0.01 t/s) is expected: the
NVFP4 lane is the same on both, the bit-exact mode only pins the fast-math
class.

### Open items

- None blocking. The `nvfp4` profile is `built`, all five lifecycle gates pass
  on the real tree, both perf rows are seeded and the manifest carries no
  `golden_debt`.
- Source-class declaration stays in `tools/source_class_baseline.json` (no
  `config.json` in the consolidated release).
- The indexer's top-k selection beyond 2048 tokens (when the context exceeds
  `index_topk`) is covered by `LaunchNanoIndexerScores`/host-side selection and
  by kernel parity, but no real-weight generation at > 2048 tokens was run here;
  the canonical 2048-token perf protocol is the longest measured context.

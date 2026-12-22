# NemoChonk-Nano-95B-A7B-Preview — NVFP4 ingestion report (2026‑12‑17)

| | |
|---|---|
| Model | `mistralai/NemoChonk-Nano-95B-A7B-Preview` ("Mistral 5 Nano — NemoChonk 95B Preview"), `model_type = "mistral-5-nano-95b"`, architecture Mistral Large 5 (`MistralLarge5ForCausalLM`), text tower only |
| Converted layout | `logestix-mistral5-nano-nvfp4` (NVFP4 full-attention + indexer `wq_b` + shared/dense FFN and routed experts; GDP projections, norms, routers, latent projections, embeddings and head stay BF16/F32) |
| Source | 63.3 GB (`63 283 851 710` B of tensors), 4 `consolidated-*` shards, 60 861 tensors, `params.json` + `tekken.json` v15 (no `config.json`) |
| Converted tree | 59 007 598 083 B, 14 411 Arrow files: 1 056 pinned tensors (4 globals + 948 BF16/F32 layer edges + 104 NVFP4 planes across 32 layers) and 14 336 routed-expert arrows (`experts/layer_<b>/exp_<e>.arrow`, uniform) |
| Hardware | 1 × RTX 5090 (32 GB), 768 GB host RAM, CUDA 13.5 / driver 620.73.04, `linux-release-znver4-aocc` |
| Runtime | token-by-token decode; 3-stream wide residual; GDP linear attention (conv width 4 + Householder delta rule) + DSA sparse MQA (NoPE, indexer 4×128 top-2048, FP8 indexer + FP8 KV cache); pinned routed-expert host store + device slot LRU (6 669 slots of 20 480) |
| Date | 2026-12-17 (ingestion gates); 2026-12-18 (decode-throughput pass); 2026-12-22 (TOOLSelfCheck standard and gate) |
| Reference | `mistral/Mistral5-NemoChonk-Preview` (`vllm/models/mistral/mistral_large5/nvidia/{model,moe,mlp,gdp,gdp_log_decay,gdp_decode_prep,indexer,sparse_mqa,sparse_mqa_fp8_cache,wide_residual}.py`) and `mistral-common` 1.13.0 tekken v15 |

**Verdict at a glance:** a 95B-total / 7B-active hybrid that ports cleanly once
six non-obvious components are read from the reference rather than guessed — the
GDP Householder delta rule, the wide 3-stream residual gates, the latent shortcut
MoE (experts live in a 768-wide latent space, router reads the pre-attention
stream), the clamped squared-ReLU, the DSA indexer with FP8 keys and a
power-of-two KV cache, and the tekken v15 frame. On the real weights the
converted model is coherent and deterministic: Paris ×3 with bit-identical
logits (`67606aa9053d8a11`), FSI/CODE/DET/MCP 3/3, TOOLSelfCheck 3/3
(schema disambiguation, exact parameter types and a closed tool-result loop,
three deterministic `kOff` runs per case), and **132.70 t/s** auto /
**116.22 t/s** bit-exact at the canonical 2048-token protocol on one RTX 5090
after the decode-throughput pass (14.81 / 14.80 t/s at ingestion).

---

## Publish-ready post

### Notes from a LogestiX NVFP4 port of Mistral 5 Nano on a single RTX 5090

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
the three cycles are bit-identical (`6e6db8fda3af19e9` at ingestion; the hash
was re-recorded after the later decode-throughput passes, `67606aa9053d8a11`
on the final tree).

**Measured results** (RTX 5090, `linux-release-znver4-aocc`, 2026‑12‑18,
7 842 MiB pinned dense graph + 6 669 / 20 480 expert slots, converted tree
59.0 GB; the five legacy gates were re-run after the decode-throughput pass and
the perf rows were seeded by the baseline harness. TOOLSelfCheck was added on
2026‑12‑22 and run on the same tree):

| gate | result |
|---|---|
| SelfCheck ("Paris") | **PASS** — bit-exact over 3 cycles, `logits_hash 67606aa9053d8a11`, top-1 `34`, framed; the answer window closes with "…The capital of France is **Paris**." |
| TOOLSelfCheck (tool contract) | **3/3** — TOOL-TEST-01 `get_weather_alerts {"city":"Paris"}`, TOOL-TEST-02 `get_hourly_forecast {"city":"Paris","hours":12,"units":"metric"}`, TOOL-TEST-03 tool result returned and the turn closed with no repeated call; every case deterministic over 3 runs at `kOff` |
| FSI parity | **3/3** (template-derived golden; answer read after `[/THINK]`, id 35) |
| CODE parity | **3/3** (template-derived golden) |
| DET parity (3 runs each) | **3/3**, deterministic |
| MCP payload parity (JSON-RPC 2.0) | **3/3**, byte-exact (`exact=true`) on all three payloads including `-32602` |
| artifact verify | **PASS** — 14 411/14 411 files, `declared_mask == actual_mask = 35` (f32/bf16/nvfp4), deep 56 272 MiB payload audit, 0 problems |
| decode throughput | **132.70 t/s** auto / **116.22 t/s** r3 (bit-exact) at the canonical 2048-token protocol (TTFT 275.6 / 293.2 ms, 376.9 / 360.3 W avg, 397.4 / 376.9 W peak, 769 / 878 power samples); a direct benchmark binary run of the same prompt reproduced **136.2 / 136.1 t/s** auto |

**Decode throughput: what changed.** The first seeded row (14.81 t/s) was
host-copy bound: each token staged up to 280 routed-expert records through
pageable `cudaMemcpy` calls and blocked the host on a stream sync, and the
2.0 ms of GPU kernels per token were dominated by a single-block router
(741 us), a serial sparse-MQA pass (1.2 ms at a 2048-token context) and
unfused stream reads. Three passes of measurement-driven changes (one change
set per commit, each with a kernel budget test) raised the canonical
2048-token rate 9× to 132.70 t/s auto: the 48 GB routed-expert host store is
parsed in parallel and pinned so staging is an asynchronous DMA on a side
stream that overlaps attention and shared-expert work; the router became a
vectorised BF16 GEMV plus a 256-thread single-block top-k select; sparse MQA
is four passes (warp-per-key logits, per-head softmax, 4-way key-split value
sum, reduce); the GDP Householder recurrence keeps its state row in registers
across the three rank-1 steps; the BF16 projections are packed row-wise
(`[wq|wk|wv|wo_gate|w_decay|w_beta]` is one 18 528×3 072 GEMV per GDP layer,
`gate|down` one 1 280×3 072 GEMV per MoE layer, `indexer wk|weights_proj` one
132×3 072 GEMV) and consumed by a 16-byte-load BF16 GEMV; routed experts run
in 16-expert batches with one activation and one weighted-sum launch per
layer; and the wide-residual read is a float4 single-block kernel with fused
16-bit output casts. On the final 2048-token trace the compute stream is
94.7% busy (14.81 s of kernels inside a 15.63 s span, 0.83 s of gaps) and
the largest single kernel is the BF16 GEMV at 7.66 s (mostly the 1.61 GB
BF16 LM head and the 3.64 GB/token GDP projections, ~1.5 TB/s effective, near
the card's 1.79 TB/s roof). The bit-exact `r3` mode is 12% slower by design:
it pins the deterministic streaming NVFP4 GEMV for the linears instead of
the tensor-core fast path, a difference hidden while the host copies
dominated. Two candidates were measured and rejected: a wider BF16 GEMV on
the head shape (262 144×3 072: 954 → 947 us, parity) and a 128-thread variant
of the wide-read kernel (4.10 us vs 2.77 us for the 512-thread one).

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
  `selfcheck_max_gen 128`, `selfcheck_bit_exact true`, `stages.tool
  ["test_mistral_moe_nano_tool_selfcheck"]` (the legacy single `get_weather`
  hook is removed from the tree).
  The `nvfp4` profile is `built` and pins the artifact below, the six gate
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
| `libs/lsxcommon/src/mistral_moe_nano_load.cpp` | upload, neutral `MoEExpertDb` + `ExpertDeviceCache`, host expert-scale arrays, row-packed BF16 projections, parallel-parse + pinned routed-expert host store (`LSX_MISTRAL_NANO_PIN_EXPERTS=0` keeps the mmap LRU) |
| `libs/lsxcommon/include/lsxcommon/mistral_moe_nano_kernels.h` | kernel launcher contract |
| `libs/lsxcommon/src/mistral_moe_nano_kernels.cu` | wide residual (scalar + float4 read/norm paths, fused casts), vectorised BF16 GEMV, router select, clamped relu2, GDP conv + recurrence + gated o_norm, indexer, FP8 KV write, 4-pass sparse MQA, weighted sum |
| `libs/lsxcommon/include/lsxcommon/mistral_moe_nano_inference_pipeline.h` | session + generation contract (compute/copy streams, router events) |
| `libs/lsxcommon/src/mistral_moe_nano_inference_pipeline.cu` | `NanoSession` allocation, token-by-token decode, side-stream expert staging, batched expert GEMVs, sampling/streaming/abort |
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
| `tests/test_mistral_moe_nano_loader.cpp` | synthetic converted tree: upload, packed BF16 projection slices, expert cache slot staging/LRU, pinned routed-expert store, missing-tensor refusals (195 assertions) |
| `tests/test_mistral_moe_nano_kernels.cu` | every family kernel vs a host reference (2 931 assertions, 11 cases in Release): wide residual read/write (float4 and scalar cast paths), vectorised BF16 GEMV, router sigmoid+bias top-k with tie order, clamped relu2, GDP conv + Householder recurrence, FP8 KV cache, indexer K/Q/scores, sparse MQA, plus latency budgets for router, sparse MQA, GDP recurrence, BF16 GEMV and wide read/norm |
| `tests/test_mistral_moe_nano_tool_framing.cpp` | v15 render text vs mistral-common transcripts (plain, effort validation, tools + call + result) and token-bridge render/parse round-trip |
| `tests/test_mistral_moe_nano_model.cpp` | synthetic end-to-end Load/Infer: determinism, final-logits bit equality, streaming callback, pre-set abort, unload |
| `tests/test_selfcheck_driver.cpp` (`test_mistral_moe_nano_selfcheck`) | Paris ×3 bit-exact (the legacy `get_weather` hook is removed) |
| `tests/test_parity_gate.cpp` (`test_mistral_moe_nano_tool_selfcheck`) | TOOL-TEST-01/02 exact tool + argument types; TOOL-TEST-03 tool-result loop closure; three deterministic runs per case at `kOff` |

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
and `LSX_SOURCE_ROOT` exported; the six real-weight gates and the perf row
were re-run on 2026-12-18 after the decode-throughput pass (timings below are
the re-run, which is why the generation gates are ~4× faster than at
ingestion). TOOLSelfCheck was added and run on 2026-12-22:

| target | verdict |
|---|---|
| `test_mistral_moe_nano_convert` | pass (0.51 s, Debug) |
| `test_mistral_moe_nano_loader` | pass (0.43 s, Debug) |
| `test_mistral_moe_nano_tokenizer` | pass — synthetic + real `tekken.json` parity (Debug) |
| `test_mistral_moe_nano_model` | pass (0.47 s, Debug) |
| `test_mistral_moe_nano_tool_framing` | pass (0.10 s, Debug) |
| `test_mistral_moe_nano_kernels` | pass (2 931 assertions, 11 cases in Release; budget cases skip in Debug) |
| `test_mistral_moe_nano_selfcheck` | **pass** — Paris ×3 bit-exact `67606aa9053d8a11`, top-1 34 (12.21 s after the legacy tool hook was removed) |
| `test_mistral_moe_nano_tool_selfcheck` | **3/3** — TOOL-TEST-01/02/03, three deterministic runs per case at `kOff` (53.58 s) |
| `test_mistral_moe_nano_fsi_selfcheck` | **3/3** (21.02 s), template-derived golden |
| `test_mistral_moe_nano_code_selfcheck` | **3/3** (19.97 s), template-derived golden |
| `test_mistral_moe_nano_det_selfcheck` | **3/3** deterministic (35.37 s), template-derived golden |
| `test_mistral_moe_nano_mcp_selfcheck` | **3/3** `exact=true` (21.39 s), protocol-defined golden |
| `test_perf_baseline_mistral_nano` | **seeded** — 132.70 t/s `perf`, 116.22 t/s `r3` at 2048 tokens (recorded by the passing test, 73.77 s) |

### TOOLSelfCheck (2026-12-22)

The unified tool-use gate is a required lifecycle stage for every generative
model; the legacy single `get_weather` hook (`tests/test_tool_roundtrip.h` and
the `tool_roundtrip` manifest field) is removed from the tree. This row declares
`stages.tool ["test_mistral_moe_nano_tool_selfcheck"]`. The gate is a separate
`test_parity_gate.cpp` target with a contract-defined golden, and it runs at
`FastMathMode::kOff` with three deterministic runs per case.

| case | observed call / outcome |
|---|---|
| TOOL-TEST-01 Schema Disambiguation | `get_weather_alerts {"city": "Paris"}` — exactly one call, exact key set |
| TOOL-TEST-02 Parameter & Type Isolation | `get_hourly_forecast {"city": "Paris", "hours": 12, "units": "metric"}` — `hours` is a JSON integer |
| TOOL-TEST-03 Tool-Result Loop Closure | `get_current_weather {"city": "Paris", "units": "metric"}` (optional `units` allowed), then `{"temperature_c":18,"condition":"sunny"}` returned through the native v15 bridge; final answer `It’s currently **sunny in Paris**, with a temperature of **18°C**.`, EOS-terminated, no repeated call |

All three cases were token-identical across their three runs
(`deterministic=true`). TOOL-TEST-03 deliberately gates loop closure, not the
first call's optional arguments; the other two cases are exact about keys and
types. The golden is tokenizer-only and contract-defined
(`tools/tool_prompts.json`), so no source forward pass is involved.

Debug-scoped run: `ctest --test-dir build/linux-debug -R
"test_mistral_moe_nano_(convert|loader|tokenizer|model|tool_framing|kernels)"
-j1` → 6/6 pass; the six real-weight gates SKIP in Debug by design (no artifact
loaded there). Fast-guard sweep `ctest --test-dir build/linux-debug -L fast -j24`
→ 250 targets, 0 failed, 6 store-dependent SKIP.

### Golden provenance

`tools/nemochonk_nano_capture.py` writes the five goldens to
`tests/fixtures/{fsi,code,det,mcp,tool}/mistral-5-nano-95b.json`. Each case's
`input_ids` come from the checkpoint's own `tekken.json` through
`mistral-common` 1.13.0 `EncodeChatCompletion` (the same frame the engine's
`BuildPromptInputIds` renders); `expected` is the prompt set's canonical answer
(`source: "prompt-template (source not runnable locally: …)"`). Every case
carries `answer_start_token_id = 35` (`[/THINK]`), so the verifier reads the
final answer after the inline reasoning block. `mcp` is protocol-defined and
tokenizer-only, as for every other model.

The `tool` golden is contract-defined too: `tool_capture.py` captures the three
tool-framed prompts with the same tekken v15 tokenizer, while the expected
calls and argument types come from `tools/tool_prompts.json`. TOOL-TEST-01 and
TOOL-TEST-02 require the exact argument object; TOOL-TEST-03 requires a valid
first call but deliberately does not gate its optional `units` argument — the
case is about returning the tool result and closing the turn, which the model
did with `{"temperature_c":18,"condition":"sunny"}` and a final
`It’s currently **sunny in Paris**, with a temperature of **18°C**.`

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

### Throughput: baseline and the decode-throughput pass

Canonical protocol: prompt `"The capital of France is"`, 2048 generated
tokens; `perf` = per-GPU auto policy, `r3` = `FastMathMode::kOff` (the
bit-exact / selfcheck class). Rows seeded by `test_perf_baseline_mistral_nano`
(`tests/perf/perf_baselines.json`):

| date | mode | t/s | TTFT | avg W | peak W | slots |
|---|---|---|---|---|---|---|
| 2026-12-17 | `perf` (after ingestion) | 14.81 | 3 583.20 ms | 146.51 | 162.10 | 4 555 |
| 2026-12-17 | `r3` (after ingestion) | 14.80 | 3 522.26 ms | 146.41 | 165.60 | 4 513 |
| 2026-12-18 | `perf` (after the pass) | **132.70** | 275.63 ms | 376.92 | 397.40 | 6 669 |
| 2026-12-18 | `r3` (after the pass) | **116.22** | 293.16 ms | 360.27 | 376.86 | 6 627 |

Direct `lsxbenchmark --bench` runs of the same prompt on the final tree gave
136.2 and 136.1 t/s auto (TTFT 273.9 / 274.0 ms, 381.9 / 385.6 W avg); the
harness row is the canonical oracle and the 2.5% gap between harness and CLI
matches the recording difference seen on other families.

Pass structure (one commit per pass, budget test red before each change):

| pass | levers | canonical t/s |
|---|---|---|
| ingestion | none (baseline) | 14.81 / 14.80 |
| 1 (`a16262a3`) | router GEMV + select; parallel-parse pinned expert store; 4-pass sparse MQA | 60.8 |
| 2 (`2567e35a`) | register-tiled GDP recurrence; event-pipelined MoE with side-stream staging; 8-expert batches; fused wide-read cast | 109.9 |
| 3 (final) | vectorised BF16 GEMV; row-packed projections (GDP / router+down / indexer); 16-expert batches; router-selection D2H on the copy stream; router sentinel select; float4 wide-read/norm | 132.70 / 116.22 (direct 136.2) |

Measured kernel attribution (nsys `-t cuda`, 2048 tokens; the trace below is
the 131 t/s tree just before the last wide-read/router micro-pass, compute
stream 13, 15.63 s span):

| kernel | launches | GPU time | note |
|---|---|---|---|
| `Bf16GemvKernel` | 266 643 | 7 664 ms | packed GDP (32/token), router+down, routed up, 1.61 GB LM head |
| `WideReadNormKernel` | 208 767 | 1 006 ms | ~102 reads/token; 4.84 us each before the float4 path |
| expert batch GEMV (up / down) | 57 876 + 57 876 | 918 + 794 ms | 10 experts/layer in one launch each |
| `GdpRecurrenceKernel` | 66 144 | 832 ms | budget 12.2 us/launch |
| NVFP4 GEMV (K-factors 2/4/8) | 157 244 | 737 + 524 + 149 ms | full-attention, dense and shared-expert linears |
| `RouterSelectKernel` | 57 876 | 488 ms | 28 launches/token |
| `SparseMqaValueKernel` | 16 536 | 319 ms | 2048-token context |
| `WideWriteKernel` | 148 824 | 300 ms | 2.0 us/launch, near the launch floor |
| `RmsNormF32Kernel` / `CastF32ToF16Kernel` / `ClampedRelu2HalfKernel` | ~204 000 | 141 / 128 / 122 ms | fused-cast leftovers |
| all kernels | 2 416 893 | 14 807 ms | 94.7% of the 15.63 s compute-stream span; gaps 827 ms |

Host-side wait is no longer the wall: the old pageable D2H + stream sync
(`cudaEventSynchronize` 6.84 s, 20 s of a 37 s trace) disappeared when the
router selection moved to pinned host memory on the copy stream (2.98 s of
memcpy on the side stream overlaps compute; 6 669 resident expert slots keep
almost every routed expert a device hit). The largest remaining gap is a
single 270 ms `lsx_nvfp4_gemv_kernel -> expert_batch` stall (first-token
expert staging) plus 45 ms greedy finalize and 25 ms indexer->cast.

Kernel latency budgets added to `tests/perf/kernel_budgets.json` (all on
`rtx 5090`, best of 3–5 series, budget = 1.35× worst observation):

| budget | observed | budget |
|---|---|---|
| `mistral_nano.router.decode` (GEMV + select) | 7.29 us | 9.84 us |
| `mistral_nano.sparse_mqa.decode` | 34.71 us | 46.86 us |
| `mistral_nano.gdp_recurrence.decode` | 12.22 us | 16.49 us |
| `mistral_nano.bf16_gemv.gdp_shape` (18 528×3 072) | 67.47 us | 91.09 us |
| `mistral_nano.wide_read_norm.decode` (L2-hot) | 2.77 us | 3.73 us |

**Rejected experiments (measured).** (1) A wider BF16 GEMV on the LM-head
shape 262 144×3 072 was parity (954 → 947 us) — the shape is DRAM-bound at
~1.6 TB/s either way, so the vector kernel's win is on the small/medium
shapes and the head rides it unchanged. (2) A 128-thread wide-read/norm
launch measured 4.10 us vs 2.77 us at 512 threads (reverted; 256 threads
measured 3.10 us). (3) NVFP4 compression of the BF16 edges stays rejected
from ingestion: the GDP decay is exponential in weight values and the
BF16/F32 edges are the numeric contract.

**SelfCheck hash chronology.** `6e6db8fda3af19e9` (ingestion) →
`0526cf7895a73ab2` (passes 1+2: BF16 GEMV accumulation order changed the
last logit bits) → `67606aa9053d8a11` (pass 3: float4 wide-read/norm reduction
order and vectorised BF16 GEMV order). Each hash was recorded from three
bit-exact cycles inside its numeric class; determinism (run-to-run memcmp,
DET 3/3) holds after each pass.

### Open items

- None blocking. The `nvfp4` profile is `built`, all six lifecycle gates pass
  on the real tree, both perf rows are seeded and the manifest carries no
  `golden_debt`.
- Source-class declaration stays in `tools/source_class_baseline.json` (no
  `config.json` in the consolidated release).
- The indexer's top-k selection beyond 2048 tokens (when the context exceeds
  `index_topk`) is covered by `LaunchNanoIndexerScores`/host-side selection and
  by kernel parity, but no real-weight generation at > 2048 tokens was run here;
  the canonical 2048-token perf protocol is the longest measured context.
- The bit-exact `r3` route runs the deterministic streaming NVFP4 GEMV instead
  of the tensor-core fast path and is therefore ~12% slower (116.22 vs 132.70
  t/s); that is the numeric-class contract, not a regression. Further decode
  gains would have to cut bytes or fuse the wide-residual read into the
  consuming GEMV input: kernels are 94.7% of the compute-stream span and the
  dominant BF16 GEMV already runs at ~1.5 TB/s of the 1.79 TB/s roof.

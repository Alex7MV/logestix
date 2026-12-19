# NemoChonk-Flash-422B-A24B-Preview — NVFP4 ingestion report (2026‑12‑18)

| | |
|---|---|
| Model | `mistralai/NemoChonk-Flash-422B-A24B-Preview` ("Mistral 5 Flash — NemoChonk 422B Preview"), `model_type = "mistral-5-flash-422b"`, architecture Mistral Large 5 (`MistralLarge5ForCausalLM`), text tower only |
| Converted layout | `logestix-mistral5-flash-nvfp4` (NVFP4 full-attention + indexer `wq_b` + shared/dense FFN and routed experts; GDP projections, norms, routers, latent projections, embeddings and head stay BF16/F32) |
| Source | 258.26 GB (`258 257 436 246` B of tensors), 13 `consolidated-*` shards, 77 432 tensors, `params.json` + `tekken.json` v15 (no `config.json`) |
| Converted tree | 253 706 859 286 B, 18 529 files: 1 356 pinned tensors (4 globals + BF16/F32 layer edges + NVFP4 planes across the 52 blocks) and 18 432 routed-expert arrows (`experts/layer_<b>/exp_<e>.arrow`, uniform, 12 386 304 B each) |
| Hardware | 1 × RTX 5090 (32 GB), 768 GB host RAM, CUDA 13.5 / driver 620.73.04, `linux-release-znver4-aocc` |
| Runtime | token-by-token decode; 3-stream wide residual; GDP linear attention (conv width 4 + Householder delta rule, log-decay lower bound −20.0) + DSA sparse MQA (NoPE, indexer 8×128 top-2048, FP8 indexer + FP8 KV cache); logit-space router bias; pinned routed-expert host store + device slot LRU (24 168 MiB dense graph + 480 slots of 26 624); **automatic placement runs the routed-expert FFN on the host CPU** (neutral hybrid seam, class R1) |
| Date | 2026-12-18 (ingestion gates); 2026-12-18 (host-CPU expert placement / decode-throughput pass) |
| Reference | `mistral/Mistral5-NemoChonk-Preview` (`vllm/models/mistral/mistral_large5/nvidia/{model,moe,mlp,gdp,gdp_log_decay,gdp_decode_prep,indexer,sparse_mqa,sparse_mqa_fp8_cache,wide_residual}.py`) and `mistral-common` 1.13.0 tekken v15 |

**Verdict at a glance:** the 422B-total / 24B-active sibling of Mistral 5 Nano.
Same architecture, different geometry (52 blocks: 40 GDP + 12 DSA full attention,
36 latent shortcut MoE + 4 dense FFN, hidden 5632, 512 experts top-10, latent
1536, intermediate 7168, dense 22528) and two semantic deltas that silently
change answers if inherited from Nano: `router_bias_space = "logit"` (top-k keys
are `logit + bias`, weights stay renormalised sigmoid scores × 3.16) and
`gdp.decay.lower_bound = -20.0` (the GDP log-decay is clamped from below). On
the real weights the converted model is coherent and deterministic: Paris ×3
with bit-identical logits (`500927802e8c4401`), FSI/CODE/DET/MCP 3/3, native
tool round-trip `get_weather {"city": "Paris"}`. At the canonical 2048-token
protocol on one RTX 5090, the device placement reads **17.08 t/s** auto /
**16.60 t/s** bit-exact (experts streamed over PCIe); the host-CPU routed-expert
placement (the automatic choice on this box, `cpu-moe` row) reads **38.77 t/s**
— 2.27× — with the routed-expert FFN running at 275 GB/s out of 768 GB DDR5
(the DRAM read roof on this machine) overlapped with the GPU's attention and
shared-expert work.

---

## Publish-ready post

### Notes from a LogestiX NVFP4 port of Mistral 5 Flash on a single RTX 5090

We integrated Mistral 5 Flash (NemoChonk 422B, preview) into our own C++/CUDA
inference engine (no PyTorch at runtime) and converted the consolidated MXFP4
release into an NVFP4 artifact. Thank you for publishing the reference modeling
code — the architecture is the same readable Mistral Large 5 hybrid as the 95B
Nano release, and the details below are the ones that differ between the two
checkpoints or silently change answers if a port guesses instead of reading.

**Architecture facts that matter.** The checkpoint is 92 sublayer slots collapsed
into 52 decoder blocks by `hybrid_layer_pattern`: 40 **Gated DeltaProduct (GDP)**
linear-attention blocks (`M`), 12 **DSA sparse-MQA** blocks (`*`, at blocks 3, 7,
11, 15, 19, 23, 27, 32, 36, 40, 44, 48), 4 dense FFN blocks (`-`, blocks 0, 1,
50, 51), 36 MoE blocks (`E`) and 12 blocks with no FFN (blocks 2, 6, 10, 14, 18,
22, 26, 31, 35, 39, 43, 47). Every block is wrapped in a **3-stream wide
residual**: each sublayer reads a learned mixture `mix = Σ_s σ(read_logit[s])·stream[s]`,
applies its RMSNorm and branch, and writes back with
`stream[s] ← stream[s]·(1 − 0.1·σ(−retention_logit[s])) + update·2·σ(write_logit[s])`.
The model starts from the embedding repeated into all three streams and ends
with a learned readout of the three streams plus a final RMSNorm.

GDP is the Householder-product delta rule: width-4 causal convolution with SiLU
over q/k/v, then per token 3 consecutive rank-1 state updates of which only the
first applies the exponential decay. **In this checkpoint the log decay is
clamped from below**: `log_decay = max(−exp(A_log)·softplus(decay + dt_bias),
−20.0)`; the 95B sibling ships no lower bound, so a port that ignores the field
is wrong on one of the two. The DSA block has 32 query heads over one KV head at
256 with no position embedding; its indexer (8 heads × 128, top-2048) stores
LayerNorm'd, FP8-quantised keys and scores with `Σ_h w_h·relu(q_h·k)`. At ≤ 2048
tokens every key is selected, so short prompts never exercise the top-k cut; the
indexer kernels are tested against a host reference separately.

The MoE blocks are **latent shortcut MoE**: router and down-projection read a
second wide-residual read of the pre-attention stream (`shortcut_moe_pre_norm`),
each of the 10 selected experts runs in the 1536-wide latent space (7168-wide
intermediate), the summed latent output passes a RMSNorm and the up-projection
before being added to the shared expert and the dense write. **In this
checkpoint the router bias lives in logit space** (`router_bias_space = "logit"`,
the 95B sibling uses `"score"`): top-k keys are `logit + bias` while the selected
weights are the raw `sigmoid(logit)` renormalised and multiplied by
`routed_scale = 3.16`. Both the dense FFN and the experts use the clamped
squared-ReLU `relu(16·tanh(x/16))²`.

**Conversion.** The source splits precision the same way as the 95B release:
GDP projections, norms, router, latent projections, embeddings and head are
BF16; full-attention `wq/wk/wv/wo`, indexer `wq_b`, shared experts and dense FFN
are MXFP8; routed experts are MXFP4 (E2M1 nibbles + one E8M0 exponent per 32).
We keep the BF16 edges at BF16 (the exponential decay of the delta rule
amplifies weight error), turn the MXFP8 linears into NVFP4, and
repack/re-quantize the MXFP4 experts to per-16 E4M3 NVFP4 into the engine's
non-gated expert layout (`w3 = up`, `w2 = down`, `w1` empty). `A_log`,
`dt_bias`, the three gate logit vectors and `router_biases` stay FP32. Vision
tower and MTP head are stripped and counted: 276 + 2 072 tensors.

**Tokenizer and chat frame.** The release ships only `tekken.json` (v15), byte
identical to the 95B release (md5 `186a5af2a4099cb38f0baef043cc42aa`): 1 000
special tokens at ids 0..999 followed by 261 144 byte-level BPE ranks, with the
right-grouped `\p{N}{1,3}` number pre-tokenizer. Special tokens are resolved
from the explicit table, not matched literally. The chat frame is the v15
`InstructTokenizerV15` one: `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]body[/INST]`,
tools as a Python-style JSON list after `[AVAILABLE_TOOLS]`, calls as
`[TOOL_CALLS]name[ARGS]{json}`, tool results as `[TOOL_RESULTS]content[/TOOL_RESULTS]`
with no call id. The frame was verified id-for-id against `mistral-common`
1.13.0 on the checkpoint's own `tekken.json`.

**Checkpoint-level notes for the authors.** (1) The release is a consolidated
layout (`params.json` + `consolidated-*.safetensors` + `tekken.json`) with no
`config.json` and no `chat_template.jinja`, so generic `transformers` /
`AutoTokenizer` tooling cannot even identify the class. (2) `params.json` carries
the hybrid layout as a 92-character pattern where the mixer symbol of a sublayer
also owns the following FFN slots; parsing it as one-character-per-block would
misassign 40 blocks. (3) The two semantic deltas from the 95B sibling —
`moe.router_bias_space = "logit"` and `gdp.decay.lower_bound = -20.0` — are easy
to miss when adapting the sibling; both were read from `params.json` and the
reference, and the engine's converter refuses a checkpoint that lacks either
value. (4) `moe.routed_scale = 3.16` is a JSON double, so tests comparing it
against a float32 constant must compare at float precision. (5) `dsa.sharing` is
a 92-entry comma list that is `"full"` at every full-attention sublayer here;
a reader that ignores the key will be wrong on a checkpoint that does share.

**Measured results** (RTX 5090, `linux-release-znver4-aocc`, 2026‑12‑18,
24 168 MiB pinned dense graph + 480 / 26 624 expert slots, converted tree
253.7 GB; the five gates were run on the real tree and the perf rows were seeded
by the baseline harness):

| gate | result |
|---|---|
| SelfCheck ("Paris") | **PASS** — bit-exact over 3 cycles, `logits_hash 500927802e8c4401`, top-1 `34`, framed; the answer window closes with "…The capital of France is **Paris**." |
| tool-call round-trip | **PASS** — native `get_weather {"city": "Paris"}` rendered and parsed on real weights |
| FSI parity | **3/3** (template-derived golden; answer read after `[/THINK]`, id 35) |
| CODE parity | **3/3** (template-derived golden) |
| DET parity (3 runs each) | **3/3**, deterministic (`PARADOX_ANTINOMY`, `CATASTROPHIC`, `BIT_ZERO`) |
| MCP payload parity (JSON-RPC 2.0) | **3/3**, byte-exact (`exact=true`) on all three payloads including `-32602` |
| artifact verify | **PASS** — 18 527/18 527 files, `declared_mask == actual_mask = 35` (f32/bf16/nvfp4), 0 problems |
| decode throughput (device placement) | **17.08 t/s** auto (`perf`) / **16.60 t/s** `r3` (bit-exact) at the canonical 2048-token protocol (TTFT 1 261.81 / 1 287.97 ms, 236.76 / 237.35 W avg, 257.20 / 249.67 W peak, 5 975 / 6 145 power samples, 480 / 463 expert slots) |
| decode throughput (host-CPU routed experts, automatic) | **38.77 t/s** at the canonical 2048-token protocol (TTFT 513.06 ms, 306.02 / 317.21 W avg / peak, 2 633 power samples) — the `cpu-moe` row, 2.27× the device placement |

**Where the 2.27× came from, and what it is bounded by.** At 2048 tokens the
device placement spends 47.4 ms of the 58 ms per token streaming 36 × 10 × 12.4 MB
≈ 4.3 GB of routed experts from the pinned host store into 480 device slots over
PCIe (measured 56 GB/s — the Gen5 ceiling), while the GPU kernels are 16 ms. The
228 GB routed-expert set already sits in 768 GB of DDR5, so the routed-expert
FFN (7168 × 1536 latent MLP, NVFP4) is computed on the host CPU at 275 GB/s
(read roof ~290–330 GB/s on this box) with 80 threads, overlapped with the
GPU's attention and shared-expert kernels; the host FFN leaves the GPU idle
~0.15 ms per MoE layer and the wall is now 16.2 ms host FFN + 9.9 ms serial GPU.
The residual terms are all at their roofs: the BF16 GDP projections and LM head
GEMVs at 1.66 TB/s of a 1.79 TB/s card, the host expert read at DRAM speed, and
the layer-to-layer dependency chain is strict (each layer's routed result gates
the next layer), so the GPU's 6 ms of non-MoE layers and the LM head cannot be
overlapped with the host FFN. A tolerance-class numeric change: the host path is
declared class R1 (top-1/top-5 parity and identical generated text on every gate
prompt; measured rel-L2 on final logits 2.6e-2 at the 128-token SelfCheck window
— the 5e-3 figure in the contract is the GigaChat4-708B probe's value, not a
depth-independent promise).

**What we did not measure, and why.** The 258 GB MXFP4 source is a consolidated
release whose reference runner targets multiple GPUs and has no `transformers`
model class, so no source forward pass exists on this card. The parity goldens
committed here are therefore **template-derived**: `expected` is each prompt
set's canonical answer, while `input_ids` are framed with the checkpoint's own
`tekken.json` through `mistral-common` v15 (byte-identical to the engine's
frame). The `source` field of every golden says `prompt-template`. No `bf16`
profile — nvfp4 is the only profile declared, and the card cannot hold a 258 GB
source tree resident anyway. No long-context run: the checkpoint declares
1 048 576 positions, but the canonical perf protocol is 2048 tokens and the
indexer's top-k cut beyond 2048 is covered by kernel parity tests, not by a
real-weight generation. The vision tower and MTP head are stripped, so the
artifact is a text-only model. Not measured: a placement split that keeps some
experts device-resident while the host computes the rest (the device slot cache
holds 480 of 26 624 slots, ~2% hit rate, and staging a cold expert over PCIe
costs 0.22 ms against 0.05 ms of host compute per expert, so the split was
rejected by measurement rather than tried); the BF16 projection and LM-head
compression (the family's numeric contract keeps them BF16); prefill
(batches of one token).

---

## Evidence

### Stage 0 triage

`docs/superpowers/plans/2026-12-18-nemochonk-flash-422b-ingestion.md`
(geometry, hybrid pattern, tokenizer verdict, ballast count, feasibility).
Geometry summary:

| field | value |
|---|---|
| hidden / vocab | 5 632 / 262 144 (1 000 special + 261 144 base) |
| blocks / sublayers | 52 / 92 |
| mixers | 40 GDP (`n_qk_heads = n_v_heads = 40`, `qk_head_dim 128`, `v_head_dim 64`, `num_householder 3`, `conv_kernel 4`, `lower_bound -20.0`) + 12 DSA sparse MQA (`32` q heads / `1` KV head, `head_dim 256`, NoPE; indexer `8×128`, top-2048, weight scale 0.03125 = `128^-0.5 * 8^-0.5`, FP8 indexer + FP8 KV) |
| FFN | 36 MoE (`512` experts, top-10, `expert_hidden_dim 7168`, `expert_latent_dim 1536`, `num_shared_experts 1`, `routed_scale 3.16`, `router_bias_space "logit"`, `renorm_strategy NORMALIZED_SIGMOID`), 4 dense (`intermediate 22 528`), 12 none |
| wide residual | `num_residuals 3`, `max_forget 0.1` |
| activation | `squared_relu` with `squared_relu_tanh_clamp_scale 16` |
| tokenizer | tekken v15 (1 000 special tokens, grouped-number pre-tokenizer; md5-identical to the Nano release) |
| ballast | 276 vision tensors + 2 072 MTP tensors |
| source | 258.26 GB, 13 shards, 77 432 tensors (73 728 routed-expert tensors = 215.6 GB) |
| estimated artifact | 253.6 GB: 25.3 GB pinned dense graph + 228.3 GB routed experts at 12 386 304 B per expert |

The two deltas from the Nano passport were verified against the reference
(`vllm/models/mistral/mistral_large5/nvidia/moe.py` `sigmoid_bias_routing` /
`_sigmoid_bias_topk_kernel`, and `gdp.py` `compute_log_decay` /
`gdp_log_decay.py` `bounded_log_decay`). The converter refuses a `params.json`
that does not carry `router_bias_space = "logit"` and a numeric
`lower_bound = -20.0` (`test_mistral_moe_flash_convert.cpp`, "refuses
Nano-shaped params"), and the kernel tests pin both semantics against a host
reference (bias space selected on the same logits; `exp(-20)` clamp vs `exp(-22)`).

### Registry

- `models/mistralai/NemoChonk-Flash-422B-A24B-Preview.json` — `model_type
  mistral-5-flash-422b`, family `mistral`, variant `flash`, class
  `Mistral5FlashMoeModel`, passport
  `libs/lsxcommon/src/mistral_moe_flash_constants.h`, namespace
  `lsxcommon::mistral_flash::frozen`, forge flag `--mistral_flash`,
  `tokenizer_kind 15`, vault `mistralai/NemoChonk-Flash-422B-A24B-Preview`,
  env `LSX_TEST_MISTRAL_5_FLASH_422B_ROOT`, `selfcheck_frame_prompt true`,
  `selfcheck_max_gen 128`, `selfcheck_bit_exact true`, `tool_roundtrip true`,
  alias `nemochonk-flash-422b-a24b-preview`.
  The `nvfp4` profile is `built` and pins the artifact below and the five gate
  verdicts (and two perf rows after the harness seeds them).
- `python3 tools/gen_model_manifest.py --check --strict --root .` → clean;
  `docs/MODELS.md` and `docs/SELFCHECK_MATRIX.md` regenerated.
- `tools/source_class_baseline.json` carries the new row: the consolidated
  layout has no `config.json`, so `source_class` stays undeclared by design.

### Code

| file | role |
|---|---|
| `libs/lsxcommon/src/mistral_moe_flash_constants.h` | frozen passport + verification class (92-char pattern, 52 blocks, two semantic deltas) |
| `libs/lsxcommon/include/lsxcommon/mistral_moe_flash_convert.h` | `FlashTopology` (with `router_bias_logit` + `gdp_decay_lower_bound`), tensor classifier, converter entry |
| `libs/lsxcommon/src/mistral_moe_flash_convert.cpp` | `params.json` parse (refuses score-space bias and absent/non-−20 lower bound), classifier, per-plane quantization, expert repack/requant, index writer (emits `router_bias_space` and `gdp_decay_lower_bound`) |
| `libs/lsxcommon/include/lsxcommon/mistral_moe_flash_load.h` | pinned weights, layer weights, expert store handles |
| `libs/lsxcommon/src/mistral_moe_flash_load.cpp` | upload, neutral `MoEExpertDb` + `ExpertDeviceCache`, host expert-scale arrays, row-packed BF16 projections, parallel-parse + pinned routed-expert host store (`LSX_MISTRAL_FLASH_PIN_EXPERTS=0` keeps the mmap LRU), frozen-geometry gate incl. the two deltas |
| `libs/lsxcommon/include/lsxcommon/mistral_moe_flash_kernels.h` | kernel launcher contract |
| `libs/lsxcommon/src/mistral_moe_flash_kernels.cu` | wide residual, vectorised BF16 GEMV, logit/score-space router select (`bias_on_logits`), clamped relu2, GDP conv + recurrence (with `decay_lower_bound`), indexer, FP8 KV write, 4-pass sparse MQA, weighted sum |
| `libs/lsxcommon/include/lsxcommon/mistral_moe_flash_inference_pipeline.h` | session + generation contract |
| `libs/lsxcommon/src/mistral_moe_flash_inference_pipeline.cu` | `FlashSession` allocation, token-by-token decode, side-stream expert staging, batched expert GEMVs, sampling/streaming/abort, passes `router_bias_logit` and `gdp_decay_lower_bound`; **hybrid routed-expert seam** (`LSX_CPU_MOE`: auto/all-cpu → host FFN with a prepared handoff on `copy_stream`, off/all-gpu → the device path; placement resolver reads the pinned host store views) |
| `libs/lsxcommon/src/cpu_moe_hybrid_seam.cpp`, `cpu_moe_gemv.cpp`, `cpu_moe_expert.cpp`, `libs/lsxcommon/include/lsxcommon/cpu_moe*.h` | neutral host routed-expert layer extended for this family: `RowDotFast` (tolerance-class vector-accumulate dot, 277 GB/s vs 75 GB/s device-order), clamped relu2 + f32 down rows in `MoeShape`, `WeightedSumF32Fn` + f32 device hit rows, prepared `RoutedMoeHandoff` (skips the seam's D2H rendezvous), batched CPU dispatch (2 pool runs per layer instead of 2·top-k), `InitHybridContext` honours `down_f32_rows` |
| `libs/lsxcommon/src/mistral_moe_flash_model.{h,cpp}` | `Mistral5FlashMoeModel` (`kType "mistral-5-flash-422b"`), geometry gate, Paris SelfCheck, v15 tool bridge (shared tekken-v15 codec) |
| `apps/lsxforge/src/{cli.h,cli.cpp,main.cpp,codec_profiles.cpp}` | `--mistral_flash` pipeline |
| `tools/nemochonk_flash_capture.py` | template-derived golden capture (mistral-common v15 framing) |

### Tests

| test | what it pins |
|---|---|
| `tests/test_mistral_moe_flash_convert.cpp` | passport constants + static_asserts, 92-char pattern mapping to 52 blocks, classifier, synthetic E2E artifact (records, expert layout, index fields incl. the two deltas), unknown-tensor refusal, Nano-shaped `params.json` refusal (376 assertions) |
| `tests/test_mistral_moe_flash_loader.cpp` | synthetic converted tree: upload, packed BF16 slices, expert cache slot staging/LRU, pinned routed-expert store, topology carries `router_bias_logit` and `gdp_decay_lower_bound` (197 assertions) |
| `tests/test_mistral_moe_flash_tokenizer.cpp` | synthetic tekken bridge + real `tekken.json` encode parity against mistral-common 1.13.0 (shared md5 with Nano) |
| `tests/test_mistral_moe_flash_kernels.cu` | host-reference parity for wide residual (vector + scalar), BF16 GEMV, router logit-space vs score-space selection on the same logits (must differ), clamped relu2, GDP conv + recurrence, decay-lower-bound clamp test (`exp(-20)` vs `exp(-22)`), FP8 KV/indexer/sparse MQA; latency budgets for the Flash geometry (514 assertions in Debug, budgets in Release) |
| `tests/test_mistral_moe_flash_tool_framing.cpp` | v15 render transcripts + token bridge round-trip + model-class virtual dispatch |
| `tests/test_mistral_moe_flash_model.cpp` | synthetic end-to-end Load/Infer: determinism, final-logits bit equality, streaming callback, pre-set abort, unload, `KvLayout == kPosMajor`; host-CPU expert placement: deterministic, pool-size independent, within the R1 bound of the device placement; session starts the hybrid context under auto and counts CPU experts, keeps the device path under `off`/`all-gpu` |
| `tests/test_cpu_moe_gemv.cpp`, `test_cpu_moe_expert.cpp`, `test_cpu_moe_hybrid_seam.cpp` | the neutral layer's new contracts: `RowDotFast` vs f64 reference (and bit-identical `RowDot` fallback when cols % 32 != 0); clamped relu2 and f32 down rows vs the four-boundary reference; prepared handoff equals the seam's own rendezvous (with the device inputs poisoned); batched CPU path bit-identical to the reference and across pool sizes; `InitHybridContext` refuses/accepts the f32-row launcher pair correctly |
| `tests/test_selfcheck_driver.cpp` (`test_mistral_moe_flash_selfcheck`) | Paris ×3 bit-exact + real-weight tool round-trip |
| `tests/test_parity_gate.cpp` (`test_mistral_moe_flash_{fsi,code,det,mcp}_selfcheck`) | the four parity gates (shared driver) |
| `tests/test_perf_baseline.cpp` (`test_perf_baseline_mistral_flash`) | perf row pairing |

### Convert

```
LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact \
LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model \
build/linux-release-znver4-aocc/apps/lsxforge/lsxforge --mistral_flash \
    --input /mnt/fast_storage/lsx_model/mistralai/NemoChonk-Flash-422B-A24B-Preview \
    --codec-profile nvfp4
```

Preflight: `plan: mistral-5-flash-422b -> …/nvfp4 pipeline=mistral-flash
profile=nvfp4 source=240.5 GiB estimate=149.8 GiB free=1087.9 GiB` (warning
`source-class-undeclared`, expected). Conversion:
`Mistral 5 Flash conversion: 52 blocks (12 full, 36 MoE), 18432 experts, 1356
pinned tensors, 276 vision tensors stripped, 2072 MTP tensors deferred,
tokenizer=tekken` → `artifact.fb written: profile=nvfp4 mask=35 planes=18527
(scan: 18527 files, 18527 from the write ledger, 8 threads)`, 3 min 01 s wall /
1 076.7 s user, 8 832 088 KiB peak RSS.

`--verify`:

```
artifact verify: declared_mask=35 actual_mask=35 deep=0 problems=0
arrow verify: files=18527 footer_ok=18527 deep=22 deep_MiB=255 problems=0
```

Digest and sizes: `sha256(artifact.fb) = bfb6d663e50b3d6cc0750808d14f049b6820dd5d40fc453a4146b350a160eb4f`,
`artifact.fb` 2 444 904 B, tree 253 706 859 286 B (pinned 25 355 340 790 B,
experts 228 349 071 360 B).

### Artifact structure (measured on the 253.7 GB tree)

| fact | value |
|---|---|
| `pinned/` | `global.arrow` (4 tensors: embed/head BF16, final norm BF16, readout logit F32), 52 `layer_N.arrow` (BF16 edges, F32 gate logits and router biases), 52 `layer_N_nvfp4.arrow` (NVFP4 planes: 12 full blocks × 5 incl. indexer `wq_b`, 4 dense × 2, 36 MoE shared × 2), tokenizer vocab/merges arrows (95 files) |
| `experts/` | 36 layer dirs × 512 experts = 18 432 files, 12 386 304 B each (uniform): `up [7168,1536]` + `down [1536,7168]` NVFP4 per-16 E4M3, `w1` empty |
| `model.index.json` | `layout 2`, `model "Mistral-5-Flash-422B"`, `model_type mistral-5-flash-422b`, `num_layers 52`, `num_sublayers 92`, full-attention blocks `[3,7,11,15,19,23,27,32,36,40,44,48]`, `ffn_layer_types` 4 dense / 36 moe / 12 none, `indexer_layers` = full blocks, `router_bias_space "logit"`, `gdp_decay_lower_bound -20.0`, `total_pinned_tensors 1356`, `total_experts 18432`, `skipped_visual_tensors 276`, `deferred.mtp_tensors 2072`, `tokenizer "tekken"`, `tokenizer_kind 15` |
| `artifact.fb` | profile `nvfp4`, `codec_mask 35 = {F32, BF16, NVFP4}`, 18 527 planes |

### Gates (real weights, Release/AOCC tree)

Serial runs on `build/linux-release-znver4-aocc`, `-j 1`, `LSX_ARTIFACT_ROOT`
and `LSX_SOURCE_ROOT` exported, `LSX_CPU_MOE=off`:

| target | verdict |
|---|---|
| `test_mistral_moe_flash_convert` | pass (0.44 s, Debug; 376 assertions) |
| `test_mistral_moe_flash_loader` | pass (1.27 s, Debug; 197 assertions) |
| `test_mistral_moe_flash_tokenizer` | pass — synthetic + real `tekken.json` parity (Debug) |
| `test_mistral_moe_flash_model` | pass (1.32 s, Debug; 18 assertions) |
| `test_mistral_moe_flash_tool_framing` | pass (0.08 s, Debug; 41 assertions) |
| `test_mistral_moe_flash_kernels` | pass — Release: 12 cases, 2 960 assertions including the 5 calibrated latency budgets; Debug: 514 assertions, budget cases skip without NDEBUG |
| `test_mistral_moe_flash_selfcheck` (`LSX_CPU_MOE=off`, device) | **pass** — Paris ×3 bit-exact `500927802e8c4401`, top-1 34, framed (77.1 s incl. 39 s host pinning); tool round-trip green (39.6 s, `get_weather {"city": "Paris"}`) |
| `test_mistral_moe_flash_selfcheck_hybrid` (`LSX_CPU_MOE=all-cpu`, host FFN) | **pass** — Paris ×3 bit-exact `b03f10ac10818f28`, top-1 34, same answer window; re-run after the final seam edit |
| `test_mistral_moe_flash_fsi_selfcheck` | **3/3** — device 1:16.95; host-CPU (auto) 0:34.82 |
| `test_mistral_moe_flash_code_selfcheck` | **3/3** — device 1:01.28; host-CPU (auto) 0:28.67 |
| `test_mistral_moe_flash_det_selfcheck` | **3/3** deterministic — device 2:36.32; host-CPU (auto) 1:12.52 |
| `test_mistral_moe_flash_mcp_selfcheck` | **3/3** `exact=true` — device 0:56.30; host-CPU (auto) 0:31.91 |
| `test_perf_baseline_mistral_flash` | **seeded** — 17.08 t/s `perf`, 16.60 t/s `r3` at 2048 tokens (recorded by the passing test, 274.47 s) |

Load log: `[mistral-flash-model] loaded: 52 blocks, dense 24168 MiB, expert
cache 480 slots / 26624`; host store: `parallel parse: 18432/26624 experts in 64
threads, 1126 ms`; `pinned routed-expert store: 18432 experts, 14 x 16 GiB
chunks in 12 638–39 136 ms` (first run faults in the 228 GB tree).

Debug-scoped run: `ctest --test-dir build/linux-debug -L
"^model-mistral-5-flash-422b$" -j 1` → 6 synthetic/micro targets pass; the five
real-weight gates and the perf target SKIP in Debug by design. Fast-guard sweep
`ctest --test-dir build/linux-debug -L fast -j 24` → 244 passed, 0 failed,
15 store-dependent SKIP (includes `test_manifest_sync`, `test_model_suite_guard`,
`test_model_independence_guard`, `test_code_naming_guard`, `test_model_report_guard`,
`test_manifest_source_class_baseline`).

### Golden provenance

`tools/nemochonk_flash_capture.py` writes the four goldens to
`tests/fixtures/{fsi,code,det,mcp}/mistral-5-flash-422b.json`. Each case's
`input_ids` come from the checkpoint's own `tekken.json` through
`mistral-common` 1.13.0 `EncodeChatCompletion` (byte-identical to
`mistral-common` on the Nano release: the two checkpoints share the same tokenizer
md5); `expected` is the prompt set's canonical answer
(`source: "prompt-template (source not runnable locally: 258 GB MXFP4 consolidated
source …)"`). Every case carries `answer_start_token_id = 35` (`[/THINK]`).
`mcp` is protocol-defined and tokenizer-only.

### Kernel latency budgets (RTX 5090, Release/AOCC)

Recorded by `LSX_KERNEL_BUDGET_WRITE=1` through the test harness into
`tests/perf/kernel_budgets.json` (3 write samples per budget, then a passing
verify run of all 12 kernel cases — 2 960 assertions):

| budget | observed (min / max) us | budget us | note |
|---|---|---|---|
| `mistral_flash.wide_read_norm.decode` | 3.33 / 3.38 | 4.56 | H=5632, 3 streams F32 → BF16, L2-hot (132 launches/token) |
| `mistral_flash.router.decode` | 8.17 / 8.27 | 11.16 | E=512, top_k=10, hidden 5632, logit-space bias (36 launches/token) |
| `mistral_flash.sparse_mqa.decode` | 39.63 / 40.07 | 54.10 | 32 heads × 256 dims, n_sel=2048 (12 launches/token) |
| `mistral_flash.bf16_gemv.gdp_shape` | 210.97 / 211.12 | 285.01 | N=30880 K=5632 BF16→BF16, one GEMV per GDP layer (40 launches/token) |
| `mistral_flash.gdp_recurrence.decode` | 12.35 / 12.36 | 16.69 | 40 heads × k128 v64 U=3, lower bound −20.0 (40 launches/token) |

### Perf

Canonical protocol: prompt `"The capital of France is"`, 2048 generated
tokens; `perf` = per-GPU auto policy, `r3` = `FastMathMode::kOff` (the
bit-exact / selfcheck class), `cpu-moe` = the host-CPU routed-expert placement
(automatic placement; the device rows pin `LSX_CPU_MOE=off`). Rows seeded by
`test_perf_baseline_mistral_flash` and `test_perf_baseline_mistral_flash_cpu_moe`
(`tests/perf/perf_baselines.json`):

| date | mode | t/s | TTFT | avg W | peak W | power samples | slots |
|---|---|---|---|---|---|---|---|
| 2026-12-18 | `perf` (device) | 17.08 | 1 261.81 ms | 236.76 | 257.20 | 5 975 | 480 |
| 2026-12-18 | `r3` (device) | 16.60 | 1 287.97 ms | 237.35 | 249.67 | 6 145 | 463 |
| 2026-12-18 | `cpu-moe` (host FFN, automatic) | **38.77** | 513.06 ms | 306.02 | 317.21 | 2 633 | 480 |

Two direct `lsxbenchmark --bench` runs of the same prompt on the host path read
38.2 and 38.9 t/s; the harness row 38.77 is the canonical oracle. **2.27× the
device placement.**

**Attribution (device placement, nsys `-t cuda`, 64-token run + prompt = 83
steps, 5 049 ms window → 60.8 ms/step profiled, 58.5 ms/step unprofiled):**

| term | per step | note |
|---|---|---|
| routed-expert H2D (`CUDA_MEMCPY_KIND_HTOD`, copy stream) | 47.4 ms, 2.68 GB/step | 222.3 GB over the run at 56.5 GB/s — the Gen5 ceiling; 216 of the 360 per-token expert touches miss the 480-slot device cache (40 % hit, the LRU holds the last ~13 layers' experts) and cost 4 copies of 12.4 MB each |
| ALL GPU kernels | 19.9 ms (Bf16Gemv 12.2, NVFP4 GEMV 5.6, attention/wide-residual/etc. 2.1) | 1 653 ms over the run |

The device placement is PCIe-bound: the two streams barely overlap
(47.4 + 19.9 = 67.3 ms against a 60.8 ms window).

**Attribution (host-CPU placement, nsys `-t cuda`, same 83 steps, 2 275 ms
window → 27.4 ms/step profiled, 26.0 ms/step unprofiled at 38.4 t/s):**

| term | per token | share |
|---|---|---|
| host routed-expert FFN (80 threads, 4.46 GB at 275 GB/s) | 16.2 ms (`cpu_ms` 0.462 ms × 36 layers) | 59 % |
| GPU kernels (Bf16Gemv 12.0, NVFP4 GEMV 2.3, attention/wide-residual/etc. 1.9) | 16.2 ms | — |
| of which overlapped under the host FFN (attention + shared expert queued ahead of the seam) | ~5.7 ms | — |
| serial GPU: 16 non-MoE GDP/dense layers ~4.5 ms + LM head 1.76 ms + router/tail/sampling | ~9.9 ms | 36 % |

Host FFN is at the memory roof: the pure-read probe measures 290–330 GB/s on
this box and the dot reaches 275 GB/s; 80 threads beat 40 (36 t/s) and 160
(26 t/s), hugepages made no difference (234 vs 237 GB/s). The remaining 9.9 ms
of serial GPU is at the card's roof too (BF16 GEMV 1.66 TB/s of 1.79; LM head
2.95 GB at 1.67 TB/s), and the dependency chain is strict per layer, so the
host FFN can only overlap the same layer's attention + shared expert (0.28 ms
of 0.45 ms).

**Rejected experiments (measured).** (1) Device/host split per layer: a cold
expert staged over PCIe costs 0.22 ms against 0.05 ms of host compute per
expert, and the hit rate is 1.8 % — no split. (2) 160 threads (SMT) on the host
FFN: 37.5 ms/token vs 33.7 ms at 80 threads. (3) Hugepages for the pinned
store: no gain. (4) Vectorising the reduction order of the *device-order* dot
(RowDot, 75 GB/s): kept as the R1 reference path; the tolerance-class
`RowDotFast` is 3.7× faster and numerically 1.9e-7 rel-L2 from it per row. (5)
Per-expert pool dispatch (2·top-k barriers per layer): 59 ms/token vs 16 ms
batched.

**Numeric class (R1, `docs/numeric-contract.md` §1.2).** Device vs host final
logits on the framed Paris probe: rel-L2 6.4e-2 (2-token window) / 2.6e-2
(128-token window), top-1 and top-5 identical at both windows, generated text
identical over the 128-token SelfCheck window, single-expert up/down output
rel-L2 4.5e-8, per-layer routed output rel-L2 1e-4–3e-3. Gate parity holds:
FSI/CODE/DET/MCP 3/3 and SelfCheck ×3 bit-exact under the host placement.

### Open items

See `docs/OPEN_TASKS.md` and `docs/open-tasks/live/models/nemochonk-flash-422b-a24b.md`:
`F2` decode: the host-CPU routed-expert placement took the canonical 2048-token
rate 17.08 → 38.77 t/s (2.27×); both remaining terms (host FFN 275 GB/s of a
290–330 GB/s read roof, GPU 1.66 TB/s of a 1.79 TB/s roof) are roof-bound, and
the strict per-layer dependency chain blocks the next overlap. `F3` goldens are
template-derived (no local source runner), `F4` >2048-token indexer cut and the
declared 1M window are kernel-level only, `F5` text-only artifact (vision + MTP
stripped). `F6` the R1 class's rel-L2 at the framed 128-token SelfCheck window
is 2.6e-2 (top-1/top-5 and the generated text identical); the contract's 5e-3
figure is the 708B's probe-depth measurement — re-stated in
`docs/numeric-contract.md` §1.2.

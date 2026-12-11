# medgemma-2-e4b-it — stage-0 triage and ingestion plan

Source: `google/medgemma-2-E4B-it` (single `model.safetensors`, 15.99 GB BF16,
2130 stored tensors / 7.94 B parameters, `architectures:
["Gemma4ForConditionalGeneration"]`, `model_type: gemma4`,
`transformers_version: 5.16.1`). Branch `feat/medgemma-2-e4b-ingest`,
2026-12-06. Reference host: RTX 5090 32 GB, sm_120, CUDA 13.5.

## Stage 0 — triage

### 0.1 Classification

**New VARIANT of the `gemma` dense family, not a data-only sibling.**

The token names are the `gemma4` text tower the 31B/12B already serve
(`model.language_model.layers.N.*`), and six of the seven layer mechanisms are
identical (5:1 sliding/global, per-head QK-norm, GeGLU with `gelu_pytorch_tanh`,
sandwich norms, `layer_scalar` on the residual stream, softcapped tied head).
What is NOT shared is *structure*:

| | gemma-4-31B / 12B | medgemma-2-E4B |
|---|---|---|
| `attention_k_eq_v` | true (global layers ship no `v_proj`) | **false** (every layer has `v_proj`) |
| `self_attn.v_norm` | present | present, parameter-free (plain RMS) — same |
| per-layer embeddings (PLE) | none (`hidden_size_per_layer_input` 0) | **256-wide PLE + a packed `[vocab, L*256]` table** |
| KV sharing | none (`num_kv_shared_layers` 0) | **18 of 42 layers** ship no `k_proj`/`v_proj`/`k_norm` |
| full-attention KV heads | 4 / 1 | **2** (`num_global_key_value_heads` is null; derived from `k_proj` rows) |
| sliding window | 1024 | **512** |

It therefore follows the `gemma-4-12b-it` precedent exactly: ONE converter, ONE
loader, ONE kernel set and ONE lifecycle body; the numbers *and* the two optional
mechanisms travel as topology data, and this checkpoint gets its own frozen
passport (`gemma_dense_e4b_constants.h`, namespace
`lsxcommon::gemma_dense_e4b::frozen`) plus its own `kType`.

### 0.2 Geometry (`config.json` → `text_config`)

| field | value |
|---|---|
| hidden_size | 2560 |
| num_hidden_layers | 42 |
| num_attention_heads | 8 |
| num_key_value_heads | 2 (sliding) |
| num_global_key_value_heads | **absent (null)** → derived 2 from `k_proj` rows 1024 / `global_head_dim` 512 |
| head_dim | 256 (sliding) |
| global_head_dim | 512 (full) |
| intermediate_size | 10240 |
| vocab_size | 262144 |
| hidden_size_per_layer_input | 256 |
| vocab_size_per_layer_input | 262144 |
| num_kv_shared_layers | 18 → layers **24..41 are KV-shared** |
| sliding_window | 512 |
| rms_norm_eps | 1e-6 |
| final_logit_softcapping | 30.0 |
| tie_word_embeddings | true |
| attention_k_eq_v | false |
| use_double_wide_mlp / enable_moe_block | false / false |
| rope (sliding) | θ=1e4, full-width, `head_dim` 256 |
| rope (full) | θ=1e6, `rope_type: proportional`, `partial_rotary_factor` 0.25 over the 512 head |
| max_position_embeddings | 131072 |

**Hybrid pattern:** `layer_types` is a uniform 5:1 list — layer *l* is full iff
`(l+1) % 6 == 0` → **7 full (5,11,17,23,29,35,41) / 35 sliding**. This is NOT the
31B's 6-periodicity at depth 60 nor the 12B's at 48; the passport carries
`kFullLayerPeriod = 6`, `kNumLayers = 42`.

**KV-sharing is the most-missed item.** `first_kv_shared = 42 - 18 = 24`. Of the
24 non-shared layers, the *last of each type* stores the full-length K/V that
every later layer of that type reuses (`Gemma4TextAttention.store_full_length_kv`):

| produced by | reused by |
|---|---|
| layer **22** (sliding) | layers 24-28, 30-34, 36-40 (15 layers) |
| layer **23** (full) | layers 29, 35, 41 (3 layers) |

A shared layer computes only `q_proj`/`q_norm`/`o_proj` + MLP + PLE; it has no
`k_proj`, `v_proj` or `k_norm` tensor at all. Attending with its own (empty)
cache, or re-projecting K/V from a shared layer's hidden state, both decode
plausible-but-wrong text — this is the failure class the row's kernels test
pins.

**Per-layer head geometry** is spelled by `per_layer_config` at the FULL layer
indices only (`{05,11,17,23,29,35,41: head_dim 512}`); all other fields resolve
from the global values. Tensor shapes were checked against it (layer 5 `q_proj`
`[4096,2560]` = 8×512, layer 0 `[2048,2560]` = 8×256).

### 0.3 Tokenizer

`GemmaTokenizer` (`tokenizer.json`, 262144 entries) — **raw-text BPE, kind 11**,
the same bridge the 31B/12B use (`--gemma4dense`, `pretokenizer = 9`). Specials
resolve from `tokenizer_config.json` strings: `bos 2`, `eos 1`, `pad 0`; the
turn/channel markers (`<|turn>` 105, `<turn|>` 106, `<|channel>` 100,
`<channel|>` 101, `<|tool>` 113, `<tool|>` …) are `added_tokens` and are injected
by id, not by BPE. `generation_config.json` adds `eos [1, 106, 50]`.

`chat_template.jinja` is the Gemma-4 canonical template (byte-identical to the
12B's except that it does NOT append the empty thinking channel). Verified
against the real tokenizer with transformers 5.15.1:

```
<bos><|turn>user\nThe capital of France is<turn|>\n<|turn>model\n
= [2, 105, 2364, 107, 818, 5279, 529, 7001, 563, 106, 107, 105, 4368, 107]
```

Greedy continuation of that frame is `The capital of France is **Paris**.` and the
top-1 is `The` (26.5), with `**`/`Paris` tied at 10.75 — i.e. the Paris probe is
reached at the second decoded token, which is what `selfcheck_max_gen = 2` is
for. Appending the 12B's empty thinking channel is a **regression**: measured
greedy output becomes `The capital of France.\nFrance.\nIdentify`. That is why
`selfcheck_frame_prompt` must be true with THIS template, not the sibling's.

### 0.4 Ballast to strip — counted, never applied

2130 stored tensors, 2076 loaded: the difference is the two multimodal towers and
their two projection adapters, all under `model.` and none inside
`model.language_model.`:

| prefix | tensors | note |
|---|---|---|
| `model.vision_tower.*` | 658 | full ViT encoder + patch embedder (16 layers, 768 wide) |
| `model.audio_tower.*` | 751 | Conformer tower incl. per-tensor `input_max/input_min/output_max/output_min` clip scalars |
| `model.embed_vision.embedding_projection` | 1 | |
| `model.embed_audio.embedding_projection` | 1 | |

All four families are classified `Visual` (stored-and-counted, never uploaded);
a leftover language-model tensor is a hard converter error. **The clip-scalar
tensors are the trap**: 744 of the 751 audio tensors carry `input_max`,
`input_min`, `output_max`, `output_min` siblings, and 2 more live on
`output_proj`; a name-prefix rule must claim the prefix, not the `.weight`
suffix, or the strict-coverage check rejects the checkpoint.

### 0.5 Feasibility on this machine (RTX 5090, 32 GB, sm_120)

Dense, no routed experts, no host expert store.

| plane | arithmetic | bytes |
|---|---|---|
| text decoder, all projections + the two embed tables at NVFP4 | `7.46 B / 2` + `/16` scales | **≈ 4.2 GB** |
| + residual planes on the projections (not the tables) | `3.97 B / 2` | +≈ 2.2 GB → ≈ 6.4 GB |
| KV at 2048 tokens (24 cached layers; shared layers reuse) | 35 sliding + 7 full | ≈ 0.20 GB |
| KV at 32768 tokens | | ≈ 3.3 GB |

The largest single tensor is the PLE table `[262144, 10752]` = 2.82 B params
(5.6 GB BF16) → 1.48 GB NVFP4. **The whole model fits twice over**; even a
residual plane on every projection leaves >20 GB for KV, so feasibility is not
the constraint here — precision is (§0.6).

### 0.6 Semantics to verify before trusting any output

1. **PLE is a per-layer residual, not an embedding trick.** Per token:
   `ple_in[l] = (embed_tokens_per_layer(ids)[l] * 16.0)` and
   `ctx = rms256(per_layer_model_projection(x_embed) * 1/sqrt(2560))`, combined as
   `(ctx + ple_in[l]) * 2^-0.5`. Inside the layer, AFTER the FFN residual and
   BEFORE `layer_scalar`:
   `x += post_norm(per_layer_projection(gelu_tanh(per_layer_input_gate(x)) * ple[l]))`.
   Dropping the `*2^-0.5`, applying `layer_scalar` before the PLE block, or
   reading the PLE table with the main embed's 50.5 scale are three distinct ways
   to get a model that answers but is not this model.
2. **Two embedding scales, both bf16-rounded.** `sqrt(2560) = 50.5964…` casts to
   **50.5** in bf16, not 50.596; `sqrt(256)` is exactly 16.0.
3. **`per_layer_model_projection_scale` = `hidden_size**-0.5` = 0.0197642** —
   computed in fp32 in the engine, applied before the 256-wide RMSNorm.
4. **Attention scale is 1.0** (`Gemma4TextAttention.scaling = 1.0`), not
   `1/sqrt(head_dim)`.
5. **`v_norm` is parameter-free** (`with_scale=False`), so no `v_norm.weight`
   exists in the checkpoint and the plain RMS path must be used — a loader that
   looks for the tensor and skips the norm is silently wrong.
6. **V is `v_proj`, not K** — this checkpoint has `attention_k_eq_v = false`, so
   the 31B's "V is the raw k_proj output" branch must NOT fire.
7. **Shared layers reuse the producer's full-length K/V**, and they apply their
   OWN layer type's window (sliding for 24-28/30-34/36-40, full for 29/35/41).
8. **Softcapped logits** `tanh(l/30)*30`, tied head, no bias anywhere.
9. **No MTP, no router, no shared-expert renormalisation.**

**Gate:** this table is complete; the only open measurement is whether a 4-bit
plane is precise enough for the FSI/CODE/DET goldens, which is decided by the
decision procedure in the `ingesting-a-model` skill (measure, then place a
residual plane if and only if the fork demands it).

## Plan (TDD, in lifecycle order)

Every step lands with its failing test in the same commit.

1. **Topology + converter.** `GemmaDenseTopology` gains
   `hidden_size_per_layer_input`, `vocab_size_per_layer_input`,
   `num_kv_shared_layers`, `attention_k_eq_v`; new `TensorKind`s
   `PleEmbed`/`PleModelProj`/`PleProjNorm`/`PleGate`/`PleProj`/`PlePostNorm`;
   the classifier learns `model.audio_tower.*`; `generate_expected_names`
   drops `k_proj`/`v_proj`/`k_norm` on shared layers and requires the PLE tensors
   only when `hidden_size_per_layer_input > 0`.
   RED: `tests/test_gemma_dense_e4b_convert.cpp` on a synthetic E4B checkpoint —
   today it fails with `unclassified tensor(s)` and a coverage mismatch.
2. **Passport.** `gemma_dense_e4b_constants.h` + `Gemma4_E4BDenseModel`
   (`kType "medgemma-2-e4b-it"`). RED: the class accepts the E4B tree and
   refuses the 31B/12B trees (and the reverse).
3. **Loader.** global PLE table + per-layer PLE triples and norms; shared layers
   leave `attn_k`/`attn_v`/`d_k_norm` null; `Free()` releases every arena.
   RED: loader test on a synthetic converted tree.
4. **Kernels.** PLE projection path (packed-table gather, 256-wide RMSNorm,
   combine), the per-layer PLE residual, and the KV-share routing (shared layer
   borrows the producer's cache and geometry).
   RED: kernel test against a host reference for each of the three.
5. **Manifest + generated targets** (`--strict`, `--docs` clean).
6. **Real weights**: `lsxforge --gemma4dense --input
   /mnt/fast_storage/lsx_model/google/medgemma-2-E4B-it --codec-profile nvfp4`
   into `LSX_ARTIFACT_ROOT/google/medgemma-2-E4B-it/nvfp4`, on the
   release/AOCC tree.
7. **Gates**: SelfCheck (Paris, ≥3 bit-exact cycles), FSI / CODE / DET / MCP
   goldens captured from the source checkpoint, tool round-trip.
8. **Perf** row at the canonical 2048-token protocol through the harness.
9. **Report**: `docs/model-reports/2026-12-06-MedGemma-2-E4B-IT.md`.

## Status log

- 2026-12-06 stage 0 complete (this file); branch
  `feat/medgemma-2-e4b-ingest`.
- 2026-12-06 source-side ground truth captured on CPU (bf16, transformers
  5.15.1): framed ids, greedy continuation, top-10 logits for
  `The capital of France is`.

## Ingestion log

### Stage 1/2 — converter (2026-12-06)

The converter is the SHARED `GemmaDenseConvertModel`, extended rather than
copied. What the checkpoint forced, each pinned by a RED test first
(`tests/test_gemma_dense_e4b_convert.cpp`, label `convert`, 120 s TIMEOUT):

- **The audio tower is a fourth ballast naming.** The 12B's `gemma4_unified`
  export ships `vision_embedder.*`; this `gemma4` export ships the FULL
  `model.audio_tower.*` Conformer (751 tensors, 744 of them
  `input_max`/`input_min`/`output_max`/`output_min` clip scalars plus
  `per_dim_scale`). The classifier now claims the audio prefix, and it must
  claim the PREFIX rather than `.weight` — a suffix rule leaves 744 names
  unclassified and the strict-coverage check rejects the whole checkpoint.
- **PLE introduces six tensor kinds.** `PleEmbed` (the packed
  `[vocab, layers*256]` table), `PleModelProj`, `PleProjNorm`, and the
  per-layer `PleGate`/`PleProj`/`PlePostNorm`. `PleEmbed` must NOT fold into
  `Embed`: the tied-head kernel looks the head table up by name and would read
  10752-wide rows out of a 2560-wide table. The two PLE RMSNorms stay FP16 like
  every other norm; the four PLE linears take the same NVFP4 plane.
- **The KV-shared layers change `generate_expected_names`.** Layers 24..41 ship
  no `k_proj`/`v_proj`/`k_norm` at all, so a tree that requires them converts
  to "missing tensors"; a tree that ships them anyway is refused rather than
  silently ignored.
- **`attention_k_eq_v` moves from "full layer ⇒ no v_proj" to data.** The 31B
  and 12B tie V to K on the global layers; this checkpoint does not, and every
  layer ships its own `v_proj`. The tie is now `top.attention_k_eq_v && full`.
- **`num_global_key_value_heads` is `null` in config.json** and the converter
  derives it from a full-attention layer's `k_proj` row count (1024 / 512 = 2),
  cross-checking that every full layer agrees and that every sliding layer
  matches `num_key_value_heads`. The strict gate re-runs afterwards, so a
  checkpoint where the shapes do not settle it still fails at parse time.

### Stage 3 — passport + model class

`gemma_dense_e4b_constants.h` (`lsxcommon::gemma_dense_e4b::frozen`) and
`Gemma4_E4BDenseModel` (`kType "medgemma-2-e4b-it"`). `GemmaDenseFrozen` gained
the three optional-mechanism fields, so the geometry gate now refuses a tree
whose PLE width, KV-sharing count or K/V tie disagree with the passport —
pinned by `tests/test_gemma_dense_e4b_model.cpp` in both directions (this
class accepts this tree and refuses the 31B/12B geometry, and the reverse).

### Stage 4/4b — framing and tool bridge

The turn frame and the `<|tool_call>` codec are the family's. The GENERATION
PROMPT is not: medgemma-2's template omits the empty thinking channel the
12B/26B/31B templates append. Measured on the real tokenizer, greedy
continuation of "The capital of France is":

| generation prompt | greedy output |
|---|---|
| `<|turn>model\n` (this checkpoint, `gemma::kFramingE4B`) | `The capital of France is **Paris**.` |
| `+ <\|channel>thought\n<channel\|>` (the family's) | `The capital of France.\nFrance.\nIdentify` |

So the descriptor is per checkpoint (`GemmaDenseModel::framing_`) and the FSI
golden carries the difference in its ids: no token 100/101 anywhere in the
three prompts, and the tail is `[\n=107, <|turn>=105, model=4368, \n=107]`.
Pinned by `tests/test_gemma_prompt_framing.cpp` ("medgemma-2 framing omits the
default thinking channel" + the encode case).

### Stage 5/6 — kernels

Three additions to the shared `.cu`, each with a CPU FP64 reference test
(`tests/test_gemma_dense_e4b_kernels.cpp`):

- `RunGemmaDensePleGatherNvfp4`: the token-identity table with its OWN scale
  (bf16(sqrt(256)) = 16 exactly, not the main table's 50.5). The test uses a
  non-unit `global_scale` and re-runs at scale 1.0 so a dropped multiplier is
  visible.
- `RunGemmaDensePleCombine`: `(ctx + token) * 2^-0.5`, one rounding.
- `RunGemmaDensePleGate`: `gelu_tanh(gate) * ple[l]`. The layer STRIDE is the
  bug class — a contiguous read takes another layer's signal on every layer
  but the first — so the kernel takes the layer index and the test checks three
  layers plus an out-of-range refusal.

`ForwardLayer` gained the PLE residual (after the FFN residual, before
`layer_scalar`, matching upstream order) and the KV-share branch: a shared
layer projects only q, imports the producer's cache pointers, and keeps its own
window/RoPE/head geometry. The context projection's `hidden_size**-0.5` is
applied before the per-slice RMSNorm (upstream multiplies first; the two agree
only to within rounding, and the parity probe is where that shows).

### Stage 8 — gates

Goldens captured from the source checkpoint on a 5090 (bf16, transformers
5.15.1 / torch 2.13.0+cu130) through the new `tools/medgemma2_oracle.py`, which
also ASSERTS the generation prompt is the channel-free one before writing
anything:

| gate | golden | note |
|---|---|---|
| FSI | `tests/fixtures/fsi/medgemma-2-e4b-it.json` | 3 cases |
| CODE | `tests/fixtures/code/medgemma-2-e4b-it.json` | 3 cases |
| DET | `tests/fixtures/det/medgemma-2-e4b-it.json` | 3 cases; DET-02's SOURCE answers `CRITICAL` where the prompt template says `CATASTROPHIC` (the capture warns; the golden records the source) |
| MCP | `tests/fixtures/mcp/medgemma-2-e4b-it.json` | tokenizer-only, no forward pass |

**Not run at capture time:** the label sweeps (`convert`/`inference`), per the
ingestion protocol — this is a model-local change.

## `int8-w8a16` on the Orin NX (2026-12-08)

The sm_120 row above is unchanged. This section is the SECOND product of the same
checkpoint: the profile GA10x executes, because `SupportedCodecs(sm_87)` is
`f32|bf16|f16|i8` — no FP4 and no FP8 tensor core, so the nvfp4 artifact is
refused here by the codec gate and that is the gate working, not a gap.

Branch `feat/medgemma-2-e4b-int8-orin`. Design
`docs/superpowers/specs/2026-12-07-medgemma-2-e4b-int8-orin-design.md`, plan
`docs/superpowers/plans/2026-12-07-medgemma-2-e4b-int8-orin.md`.

### What the board forced, before any gate ran

**`int8q::QuantizeWeightToPlane` uploaded the whole tensor.**
Measured on the first real conversion (exit 1, 11 s, host peak 6.09 GiB — well
inside the design's 9.5 GiB ceiling, so the host budget was NOT the wall):

```
NvMapMemAllocInternalTagged: 1075072515 error 12          (ENOMEM)
[error] IOError: int8 quantisation failed for
        model.language_model.embed_tokens_per_layer.weight
```

The gemma-4 PLE table is `[262144, 10752]` BF16 = 5.62 GiB of source plus 2.81 GiB
of codes plus scales in ONE `cudaMalloc` set, against a 15.29 GiB unified pool the
page cache already shares ~6 GiB of. The tied head (1.25 GiB) would have gone
through, so the failure would have looked like "the PLE table is special" instead
of "the wrapper is one-shot".

Fixed by `int8q::QuantizeWeightToPlaneBlocked` (256 MiB ceiling, `Int8BlockPlan`
carrying the block count and the REALISED peak). The quantizer's arithmetic is per
row (`scale[r] = max_abs(row r)/127`), so blocking is a memory knob and changes no
bit — pinned by `test_int8_quant_blocked`: blocked output is bit-identical to
one-shot, every scale included, at a one-row window.

### Two more sites (found by auditing the class, not by a failing run)

| site | asked | consequence |
|---|---|---|
| `post_per_layer_input_norm` lookup | `complete(ple_gate)` — the NVFP4 triple | the norm was never uploaded on an int8 tree, so the decode refused the FIRST layer with a bare `invalid argument` |
| `VramTensorInfo.rows` (converter) | left 0 | an int8 plane bills one F32 scale per output row; the estimate under-billed by 1 879 040 x 4 = 7.2 MiB |

The second one is small against 7.0 GiB and is recorded anyway, because it is the
failure mode the struct's own comment names ("leave it 0 and the estimate cannot
bill the scales"): a number the artifact never had. Both were found by grepping
the defect class, after five rounds of finding them one at a time through failing
runs.

### Stage log

| stage | state |
|---|---|
| 1 converter `--codec-profile` | `5d706f4d`, `test_forge_codec_profile` 122 assertions |
| 2 converter int8 records | `bed3fcc2`, `test_gemma_dense_e4b_convert` 319 |
| 3 bounded host staging | `6a3ce7b7`, 324 |
| 2b blocked quantiser + build watchdog | `c025cae2`, `test_int8_quant_blocked` 539 |
| 4 loader | `a6a33445`, `test_gemma_dense_e4b_loader` 383 / 7 cases |
| 5 kernels | `a6a33445`, `test_gemma_dense_e4b_kernels` 1296 / 8 cases |
| 6 dispatcher + model stage | `1ee5f9e7`, `test_gemma_dense_e4b_model` 146 assertions / 6 cases |
| 7 REAL conversion on the board | artifact written (see below) |

### One defect class, four sites

Every defect found so far answers the WRONG question: "is there an NVFP4 handle"
where the question was "are the weights resident". None of them fails to
compile, and none is visible on an nvfp4 artifact — they only exist on a tree of
another encoding.

| site | asked | found by |
|---|---|---|
| `LoadGlobal` | required `global_nvfp4.arrow`, which an int8 tree never has | loader test |
| layer completeness | "is the NVFP4 triple there" instead of "is either encoding resident" | loader test |
| `RunGemmaDenseGeneration` entry | `pw.embed.d_packed` — so a fully loaded int8 tree was refused at startup with `embed/head/final-norm missing` | model-stage test |
| `compute_ple` | `ple.embed.d_packed` / `ple.model_proj.d_packed` — the packed PLE table is the tensor this profile exists for (5.25 GiB in BF16) | model-stage test |

The third and fourth are the ones that matter as evidence: the GATHERS
(`GatherEmbed`, `SampleNext`, the PLE gather) already dispatched on
`embed_dense.valid()`, so the gate disagreed with the code it was guarding. That
is invisible to a unit test of either half.

A fifth, structural: the stored planes needed their own arena, since
`RunUploadJobs` allocates one per call and two planes cannot share an owner
without the second `Free()` releasing the first.

### Task 7: the real conversion (2026-12-08)

```
tree      7 517 314 491 bytes  = 7.00 GiB   (arithmetic from the checkpoint
                                             header predicted 7.00 GiB)
planes    45 files, footer_ok=45, deep audit 191 MiB, problems=0
mask      declared 10, actual 10
sha256    d77918784cc400e724f2ae3a28002f9b6ea371dfa5c472bfb37d471b21a43244
artifact.fb 6184 bytes
layers    42, pinned records 1010, vision 1411 stripped, dead KV-shared 54
```

**mask is 10 (bf16|int8), not 11.** `DeclaredPlanes(int8-w8a16, kDense)` publishes
`f32|bf16|int8` because that table serves every dense family, but THIS family
stores its norms and `layer_scalar` as BF16 and its `.scale` companions are
companions (a `.scale` suffix establishes no codec bit — `IsCompanionName`), so no
F32 record exists in the tree. The emitter's check is one-directional
(`scan ⊆ promised`), which is why it passed; the manifest records the MEASURED
mask, and `--verify` reports `declared_mask=10 actual_mask=10`.

### The conversion is MEMORY-PRESSURE FLAKY, and the probes say why

The first six attempts failed with `int8 quantisation failed for
embed_tokens_per_layer.weight`; the seventh succeeded. Same binary, same input.
Evidence gathered before touching code (three standalone nvcc probes):

* The failing request was 170.6 MiB with **7 675 MiB of device memory free**, from
  block 0 of a 256 MiB-ceiling block plan. `CmaFree` was 13.9 MiB of a 256 MiB
  `CmaTotal`, which looked like the answer — and is NOT: a probe allocated 8 MiB
  through 1 GiB successfully, including 170 MiB while holding 5.25 GiB of host
  memory. `cudaMalloc` here does not come out of CMA.
* A second probe reproduced the converter's exact order (host buffer first, then
  the same three `cudaMalloc` sizes) and **succeeded cold, warm, with and without
  the host buffer**. So the allocation sizes and the order are both innocent.
* What differs between a run that fails and one that succeeds is the state of the
  PAGE CACHE: the checkpoint is 15.99 GB, the board has 15.29 GiB of unified
  memory, and every tensor read pulls file pages in. With the cache warm from a
  previous attempt, the 5.25 GiB host copy of the PLE table plus its 2.62 GiB of
  accumulated codes sit beside ~10 GiB of cached file pages.

At the time this was written, the defect was NOT yet fixed: the run depended on
ambient cache state, so "it worked" was not a reproducible claim. The
row-block source read landed in `960b0dd0` (after this section was written),
together with per-layer source-page release in the Gemma converter. That removed
the 5.25 GiB source copy and the first six failures did not recur in the
following two Orin runs, but it did not remove the OUTPUT peak.

### E3 — reconcile the current state (2026-12-11)

The remaining term is the codes/output column, not the source. A real int8
conversion of the same checkpoint on the RTX 5090 host (release `lsxforge`,
temporary artifact root) measured:

| quantity | value |
|---|---|
| wall / user / sys | 2:53 / 165.88 s / 7.42 s |
| peak RSS | **10 283 116 KiB (9.81 GiB)** |
| output | 7 517 314 491 B, 45 planes, mask 10 |
| SelfCheck on the 5090 | PASS ×3 bit-exact, `7bd57ff61db4e55e`, top-1 818 |

So the 5090 independently confirms the residual peak described in the Orin
report. This item stays open: the next implementation step is a block-wise
writer/chunked codes column, and only an Orin re-run can prove that the
conversion is no longer ambient-cache dependent. The source-streaming part IS
landed and verified; the output-writer part is not:

- `test_gemma_dense_e4b_convert` passes, including the staging-bound case;
- `test_int8_quant_blocked` passes (blocked output bit-identical to one-shot);
- the converted temporary tree loads and passes SelfCheck on the 5090.

### Task 8: the gates on real weights (2026-12-08)

All on the Orin NX, artifact `int8-w8a16`, goldens read through the historical
un-suffixed file (logged by every gate as `profile 'int8-w8a16', no
profile-specific file: using the historical golden`):

| gate | result |
|---|---|
| SelfCheck | **PASS**, `The capital of France is **Paris**.`, top-1 818, 3 cycles bit-exact, `logits_hash=34e0ac94296b2fdb` |
| tool round-trip | **PASS**, `get_weather{"city":"Paris"}` |
| FSI | **3/3** |
| CODE | **3/3** |
| MCP | **3/3**, `exact=true` on all three payloads |
| DET | **2/3**, DET-02 `expected='CATASTROPHIC' extracted='CRITICAL'`, `deterministic=true` |

The int8 hash is NOT the nvfp4 one (`64ba77f179be0934`), and must not be: another
profile and another device. DET-02 is the same cell the nvfp4 row records — the
SOURCE prefers `CRITICAL` where the prompt template says `CATASTROPHIC` (+0.750
logits at the fork), both words satisfy the stated C..C constraint, and the engine
reproduces the source. Source parity, recorded debt, golden never rewritten.

### The load defect this stage exposed (fixed here, not papered over)

`LoadGemmaDensePinnedWeights` never called `ReleaseFilePages`, which the three
int8 profiles that already ship on this hardware (granite-switch, qwen, phi) all
do. On a Jetson the device pool and the page cache are the SAME physical memory,
so a loader that mmaps a 7.00 GiB artifact and then cudaMallocs its weights asks
for the tree twice. Measured failure, with the diagnostic that made it findable:

    arena alloc failed: out of memory requesting 90561536 B with 7577350144 B free

90.5 MiB refused against 7.06 GiB "free" is not a size problem — it is the pool
the allocator can actually reach. Two fixes, both mirroring granite-switch:

* `ReleaseFilePages(pinned_dir / "global.arrow")` after the three global tables
  are uploaded (that file is 2.63 GiB of codes plus its source).
* per layer, the Arrow views are SCOPED so the mapping dies before
  `ReleaseFilePages(path)` — releasing pages a live view still reads would simply
  fault them back in, which is why granite-switch writes the scope and says so.

Why four green synthetic stages missed it: the fixture tree is 281 KB. "Asking
for the artifact twice" is free at that size and fatal at 7.00 GiB against a
15.29 GiB pool.

Also fixed: both `RunUploadJobs` call sites passed `nullptr` for the error sink,
discarding the message the helper already builds ("requesting N B with M B free
of T"). The information existed and the log did not show it — that cost a probe
cycle.

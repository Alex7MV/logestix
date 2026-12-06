# MedGemma 2 E4B IT — NVFP4 ingestion report (2026‑12‑06)

Model: `google/medgemma-2-E4B-it` (`architectures: Gemma4ForConditionalGeneration`,
`model_type: gemma4`), 42 layers, 2560 hidden, Per‑Layer Embeddings + KV sharing,
tied embed/lm_head. Converted on 2026‑12‑06 to the vendor‑neutral NVFP4 profile on
an RTX 5090 (32 GB, sm_120, CUDA 13.5).

---

## Publish‑ready post

**What was converted.** The 14.9 GiB BF16 checkpoint was ingested into a
**4.0 GB** NVFP4 text artifact: 42 decoder layers (Q/K/V/O + GeGLU MLP + the
per‑layer PLE triple), the tied embedding / output table, the packed Per‑Layer
Embedding table and its context projection, five RMSNorm groups per layer, one
per‑layer scalar per layer, the tokenizer and the chat template. **1 411
multimodal tensors** — a 16‑layer vision transformer (658) and a full audio
Conformer tower (751, mostly per‑tensor clip scalars) plus their two projection
adapters — were identified, counted and stripped; this engine is text‑only.

**What the checkpoint forced into the engine** (each of these is a way to get
plausible‑but‑wrong tokens):

- **Per‑Layer Embeddings are a second, packed embedding table with its own
  scale.** `embed_tokens_per_layer` is `[262144, 42×256]` and is multiplied by
  `bf16(sqrt(256)) = 16.0`, **not** the main table's `bf16(sqrt(2560)) = 50.5`.
  Each layer then injects `proj(act(gate(x)) · ple[l])` into its residual stream
  **after** the FFN residual and **before** `layer_scalar`. Getting the order,
  the scale or the slice wrong all produce fluent, wrong text.
- **The context projection is normalised per 256‑wide slice, not per flat row.**
  `per_layer_model_projection` emits `42×256` values per token and upstream
  reshapes to `[.., layers, 256]` before the RMSNorm. Normalising the flat 10752
  row instead still yields a vector-shaped result and a plausible model.
- **V is its own projection — unlike the larger siblings.** `attention_k_eq_v`
  is **false** here, so every layer (the 7 full‑attention ones included) ships a
  `v_proj`. The 31B/12B rule "on a global layer V is the raw k_proj output" must
  not fire, or those seven layers attend with the wrong tensor.
- **18 of 42 layers share K/V and ship no usable projection.** Layers 24‑41
  reuse the full‑length K/V of the last non‑shared layer of their own type
  (layer **22** for sliding, layer **23** for full). A shared layer computes only
  Q + its own window/RoPE and reads the producer's cache.
- **The sliding window is 512, not 1024.** Half the siblings' window; an
  inherited 1024 attends twice as far on 35 of 42 layers.
- **Two RoPE encodings in one model.** The 35 sliding layers use full‑width
  rotary with θ=10⁴; the 7 full layers use *proportional* partial rotary
  (θ=10⁶, a quarter of the frequency pairs active) over a 512‑wide head.
- **The generation prompt differs from the rest of the family.** The canonical
  Gemma‑4 template appends an empty `<|channel>thought\n<channel|>` when
  thinking is off; MedGemma 2's does not. Measured on the real tokenizer with
  bf16 weights, greedy continuation of "The capital of France is":

  | generation prompt | greedy output |
  |---|---|
  | `<|turn>model\n` (this checkpoint) | `The capital of France is **Paris**.` |
  | `+ <\|channel>thought\n<channel\|>` (the family's) | `The capital of France.\nFrance.\nIdentify` |

  Framing is therefore per checkpoint, not per family — a shared descriptor makes
  this model fail its own SelfCheck while every sibling keeps passing.
- **`num_global_key_value_heads` is `null` in `config.json`.** It is derivable
  from a full layer's `k_proj` row count (1024 / 512 = 2); the converter derives
  it and cross‑checks every full and sliding layer against it.
- **Soft‑capped logits**, `logits = tanh(l/30)·30`, tied head, no bias anywhere.
- **Two embedding scales, both bf16‑rounded** (50.5 and 16.0), and the
  context‑projection scale `hidden^-0.5` is applied *before* the norm.

**Artifact‑level defects found in the checkpoint, with suggestions to the
authors** — three, and two of them would silently corrupt a naive converter:

1. **54 dead tensors are shipped and never applied.** All 18 KV‑shared layers
   carry `self_attn.k_proj`, `self_attn.v_proj` and `self_attn.k_norm`, and the
   model's own module graph declares **no** `k_proj` on those layers at all
   (transformers lists all 54 in `_keys_to_ignore_on_load_unexpected`). Measured:
   `has_k_proj == False` on layers 24/29/41 while
   `layers.24.self_attn.k_proj.weight` `[512,2560]` exists, and layer 24's copy
   is **not** byte‑equal to the producer's. *Observed failure mode:* a strict
   converter either rejects the checkpoint ("unexpected tensor") or spends 4‑bit
   planes on weights nothing reads; a loader that trusts the tensor inventory
   makes the shared layers project their own K/V and attend with a cache the
   producer never wrote. *Suggestion:* do not ship the tensors a layer does not
   consume, or state the sharing contract in `config.json` explicitly enough
   that a consumer need not diff the module graph against the file.
2. **`eos_token_id` is declared in three places at three nesting levels**:
   `text_config` (`1`), the top level (`[1, 106]`) and `generation_config.json`
   (`[1, 106, 50]`). *Observed failure mode:* reading only `config.json` lets the
   model run past the end of a turn instead of stopping on `<end_of_turn>` (106)
   or the tool turn (50). *Suggestion:* one array, one place.
3. **The chat template is a family member's minus one line, with no version
   marker.** It is byte‑identical to the Gemma‑4 canonical template except that
   `add_generation_prompt` omits the default thinking channel — a one‑line
   difference that changes the model's answers. *Suggestion:* name the variant in
   the template comment (or in `config.json`) so a consumer can detect it without
   a byte diff against a sibling's file.

**Measured results** (RTX 5090, `linux-release-znver4-aocc`, 2026‑12‑06,
4 198 750 376 B resident):

| gate | result |
|---|---|
| SelfCheck ("Paris") | **PASS** — bit‑exact over 3 cycles, `logits_hash 64ba77f179be0934`, top‑1 `818` ("The"), text `The capital of France is **Paris**.` |
| tool‑call round‑trip | **PASS** — native `call:get_weather{city:Paris}` rendered and parsed to `{"city":"Paris"}` |
| FSI parity | **3/3** |
| CODE parity | **3/3** |
| MCP payload parity (JSON‑RPC 2.0) | **3/3**, byte‑exact to the protocol template (incl. a `-32602` error response) |
| DET parity (3 runs each) | **2/3**, deterministic — DET‑02 is the **source's own answer** (below) |
| decode throughput | **127.21 t/s** at the canonical 2048‑token protocol (TTFT 69 ms, 4 198 750 376 B read per step = **≈534 GB/s effective**, 300 W avg / 319 W peak); bit‑exact route **97.14 t/s** (TTFT 61 ms, ≈408 GB/s, 355 W avg) |

**The one open gate, stated honestly.** DET‑02 asks for the single word in
`[CATASTROPHIC, CRITICAL, FATAL, TERMINAL]` that begins *and* ends with `C` —
which describes **two** of them. The prompt's expected answer is
`CATASTROPHIC`; the source model answers `CRITICAL`. Teacher‑forced on the
source (bf16, transformers 5.15.1) at the fork, the source prefers `CRITICAL`
by **+0.750 logits** and its whole‑word log‑probability is 0.194 vs 0.228 per
token. The engine reproduces the source token‑for‑token, which is exactly what a
parity gate is for; the gate is red on the template's expectation, not on the
engine. This is the same class the Granite‑Switch rows record as `R10`, and it is
carried as recorded debt rather than fixed by rewriting a golden.

**What was not measured and why.** No long‑context run (the artifact declares a
128 k window; 2048 tokens is the canonical perf protocol and the longest context
measured here). No batched or multi‑turn serving. No bf16 or `int8-w8a16`
profile: the request was NVFP4 only, and a second profile is a separate artifact
with its own measured gates. The multimodal towers are not converted at all — the
engine has no image or audio input — so image/audio quality is out of scope by
construction, not by omission.

---

## Evidence

### Stage‑0 triage and plan
`docs/open-tasks/live/models/medgemma-2-e4b-it.md` — geometry table, the
hybrid/parameter‑symmetric checks, the tokenizer verdict, the ballast inventory,
the feasibility arithmetic, and the ingestion log with every defect and its RED
test.

### Classification (`models/google/medgemma-2-E4B-it.json`)
`family: gemma`, `variant: e4b` — a **variant** of the existing dense family, not
a new architecture. Six of seven layer mechanisms are the 31B/12B's; what differs
is structural (`attention_k_eq_v` false, PLE present, 18 KV‑shared layers,
window 512), so it follows the `gemma-4-12b-it` precedent: **one converter, one
loader, one kernel set, one lifecycle body**, with the numbers *and* the two
optional mechanisms travelling as topology data.

### Code (one converter/loader/kernel set, three passports)
- Family types + geometry gate: `libs/lsxcommon/include/lsxcommon/gemma_dense_constants.h`
  (`GemmaDenseTopology` gained `hidden_size_per_layer_input`,
  `vocab_size_per_layer_input`, `num_kv_shared_layers`, `attention_k_eq_v`, plus
  `HasPle()` / `IsKvShared()` / `KvProducerLayer()` / `StoresSharedKv()`).
- Passports: `gemma_dense_31b_constants.h`, `gemma_dense_12b_constants.h`,
  **`gemma_dense_e4b_constants.h`** (`lsxcommon::gemma_dense_e4b::frozen`).
- Converter: `gemma_dense_convert.cpp` — audio‑tower ballast, the six PLE tensor
  kinds, the topology‑aware `classify_gemma_dense_tensor_for` (strip‑and‑count of
  the 54 dead K/V tensors), the `num_global_key_value_heads` derivation, and the
  four new index fields.
- Model: `gemma_dense_e4b_model.{h,cpp}` (`Gemma4_E4BDenseModel`,
  `kType "medgemma-2-e4b-it"`, framing `gemma::kFramingE4B`).
- Kernels: `gemma_dense_inference.cu` — `RunGemmaDensePleGatherNvfp4`,
  `RunGemmaDensePleCombine`, `RunGemmaDensePleGate`, the PLE residual inside
  `ForwardLayer`, and the KV‑share routing (a shared layer imports the producer's
  cache pointers, geometry and window).

### Tests (TDD: each was RED before the code that satisfies it)
| test | pins |
|---|---|
| `tests/test_gemma_dense_e4b_convert.cpp` "classifier: per‑layer embeddings" | the six PLE kinds, and that `PleEmbed` does not fold into `Embed` |
| … "the multimodal towers of the gemma4 wrapper" | `model.audio_tower.*` incl. the 744 clip‑scalar names a `.weight` rule misses |
| … "dead K/V on a KV‑shared layer is ballast" | the strip decision, both directions (producer's K/V stay live) |
| … "topology parse" | the four variant fields; `num_kv_shared_layers` producers |
| … "dead shared‑layer K/V is stripped and counted" | index counter + absence from the written layer file |
| … "a PLE tree with no packed table is an error" | the failure NAMES the missing table |
| … "classifier covers every tensor of the real checkpoint" | all **2130** real names: 1411 ballast + 54 dead K/V + live tower, **0 Unknown** |
| … "synthetic E2E" | the whole pipeline on the E4B wrapper |
| `tests/test_gemma_dense_e4b_loader.cpp` (4 cases, 227 asserts) | PLE planes with their own dimensions and scales; a KV‑shared layer has no k/v/k_norm; the cache skips shared layers; residual planes reach the PLE projections and `Free()` releases them |
| `tests/test_gemma_dense_e4b_kernels.cpp` (5 cases, 737 asserts) | PLE gather at `gs != 1` **and** at scale 1.0 (a dropped multiplier is visible); per‑slice vs flat normalisation; the layer‑strided PLE gate against three layers + an out‑of‑range refusal; a shared layer attending the producer's rows |
| `tests/test_gemma_dense_e4b_model.cpp` | passport invariants, the geometry gate in both directions (accepts this tree, refuses 31B/12B and the reverse), PLE/KV‑share/K‑V‑tie as gates, factory registration, the real `config.json` |
| `tests/test_gemma_prompt_framing.cpp` "medgemma‑2 framing omits the default thinking channel" | the per‑checkpoint descriptor, and that the two descriptors never converge |
| `tests/test_selfcheck_driver.cpp` (E4B target) | Paris ×3 bit‑exact + tool round‑trip |
| `tests/test_parity_gate.cpp` (FSI/CODE/DET/MCP targets) | the four goldens |

Run scoped, per the ingestion protocol:
`ctest --test-dir build/linux-debug -L "^model-medgemma-2-e4b-it$" -j 1` plus
`ctest --preset linux-debug -j 24` for the guards. **The label sweeps
(`linux-debug-convert`, `linux-debug-inference`) were not run:** this is a
model‑local change, and the sweeps are 350 device targets the diff cannot reach.

### Goldens (captured from the source with transformers 5.15.1 / torch 2.13.0+cu130)
`tests/fixtures/{fsi,code,det,mcp}/medgemma-2-e4b-it.json`, produced by the
existing capture tools through a new `tools/medgemma2_oracle.py`. That oracle
refuses to capture unless the checkpoint's own template still renders the
channel‑free generation prompt, so a re‑shipped template fails loudly instead of
producing goldens for a frame the engine no longer serves. The captured ids carry
the difference: no token 100/101 anywhere, and the tail is
`[… <turn|>=106, \n, <|turn>=105, model=4368, \n=107]`. The MCP golden is
tokenizer‑only by design (a JSON‑RPC 2.0 payload is protocol‑defined).

### Perf
`tests/perf/perf_baselines.json` rows `medgemma-2-e4b-it` perf/r3, seeded by
running `test_perf_baseline` (never hand‑edited): **127.21 / 97.14 t/s**, 2048
tokens, TTFT 69.39 / 60.88 ms, 4 198 750 376 B resident, 300 / 355 W avg.

The gap between the two routes is smaller than the 12B's (127→97 is −24 %, vs
59.9→48.8 = −18 % at a 12B of 3× the width): this model's widest rows are 2560,
so its head's K also misses the shared `gemv_large` floor (K ≥ 4096) in the
bit‑exact route. Recorded here as an observation, not a lever taken — raising
that floor is a change to a model‑neutral dispatcher shared by ~45 models.

### Artifact
`/mnt/fast_storage/lsx_artifact/google/medgemma-2-E4B-it/nvfp4` — 4 245 096 565
bytes on disk, `artifact.fb` `6ef3f9c46…`, mask 34 (`bf16|nvfp4`), 46 planes,
1349 pinned records. `lsxforge --verify` reports `declared_mask=34
actual_mask=34 problems=0` and 46/46 Arrow footers OK.

### Bookkeeping touched
`models/google/medgemma-2-E4B-it.json` (the only hand‑written registry row),
`docs/MODELS.md` (regenerated), `docs/SELFCHECK_MATRIX.md` (new row),
`docs/OPEN_TASKS.md` + `docs/open-tasks/live/models/medgemma-2-e4b-it.md`,
`tests/test_model_suite_guard.cpp` (tool verdict + prompt‑framing target),
`tests/test_model_independence_guard.cpp` (third dense passport),
`tests/test_code_naming_guard.cpp` (`e4b` variant token),
`tests/test_perf_baseline.cpp` (+ its ctest target, generated from the manifest).

### Not measured / declared
- DET‑02 stays red as recorded debt (the source's own near‑tie, measured above).
- No long‑context, batched or multi‑turn measurement.
- No image/audio evaluation: those towers are stripped, so the artifact cannot
  answer about them.
- The **A4B MoE sibling** (`google/medgemma-2-26B-A4B-it`) is downloaded and not
  ingested. It is not a data‑only sibling: 30 layers / 2816 wide / 128 routed
  experts is the existing `gemma-4-26B-A4B-it` geometry, so it needs its own
  passport and its own row — declared in `tools/store_drift.json` so the store
  guard names it instead of failing silently.

## Verification actually run

```
ctest --preset linux-debug -j 24                     # the fast guards
ctest --test-dir build/linux-debug \
      -L "^model-medgemma-2-e4b-it$" -j 1            # this row's lifecycle
```

The four real‑weight gates and the perf rows were run from the
`linux-release-znver4-aocc` tree (a Debug real‑weight gate is 5‑20× slower for
the same verdict). **The label sweeps were not run** — this is a model‑local
change, and `linux-debug-inference` is 350 device targets across 43 models.

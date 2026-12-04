# Granite-Switch 4.1 8B in `int8-w8a16` on a Jetson Orin NX 16 GB

Date: 2026-12-04
Model: `ibm-granite/granite-switch-4.1-8b` (Granite-Switch 4.1, 8B dense decoder + two embedded aLoRA adapters)
Profile: `int8-w8a16` (per-channel symmetric INT8 weights, one FP32 scale per output row, BF16 activations)
Hardware: NVIDIA Jetson Orin NX 16 GB — `sm_87`, aarch64, JetPack 6.2.1 (L4T R36.4.7), CUDA 12.6, driver 540.4.0, stock **15 W** profile

---

## Publish-ready post

**What was converted, and where.** `ibm-granite/granite-switch-4.1-8b` is an 8B decoder:
40 transformer layers (the checkpoint's `num_hidden_layers` says 42 — two of those are
switch-cache slots and carry no weights), hidden 4096, 32 query / 8 KV heads of 128,
a 12 800-wide SwiGLU MLP, and a 100 355-token vocabulary whose embedding is **tied** to
the LM head. What makes the model unusual is not its size but its wiring: it carries two
LoRA adapters embedded in the base weights (`guardian-core`, rank 16, and `decision`,
rank 64), and a control-token switch that routes a request to an adapter by rewriting a
token id (`100352 → 27`, `100353 → 14711`) at embed time. There is no multimodal ballast
to strip: the checkpoint is text-only.

It was converted **on the board itself** to the `int8-w8a16` profile — per-channel
symmetric INT8 weights with an FP32 scale companion per output row, activations left in
BF16 — in **2 m 35 s**, producing a **8.7 GB** artifact (83 planes, codec mask
`f32|bf16|int8`, target `nvidia:sm_87`). `lsxforge --verify` reports
`declared_mask=11 actual_mask=11 problems=0` and `footer_ok=83/83`. GA10x silicon has no
FP4 and no FP8 tensor core, so W8A16 is the densest encoding this GPU executes natively;
the profile exists because the 16.3 GiB source cannot be resident at all.

**What the checkpoint forced into the engine.** Four semantics are load-bearing and each
one is a way to get plausible-but-wrong tokens:

- **Every projection is stored in a composed form.** The attention and MLP matrices live
  as `qkv_proj.base_layer.weight`, `o_proj.base_layer.weight`,
  `shared_mlp.input_linear.base_layer.weight`, `shared_mlp.output_linear.base_layer.weight`,
  with the adapters as stacked `lora_A_slices`/`lora_B_slices` tensors. The converter
  classifies all of them and refuses an unrecognised name rather than skipping it.
- **The residual and embedding scales are not 1.** `residual_multiplier = 0.22` scales
  every residual add and `embedding_multiplier = 12.0` scales the embedding gather;
  applying either one in the wrong place produces a model that still emits fluent text.
- **Attention uses a fixed multiplier, not `1/sqrt(head_dim)`.** `attention_multiplier =
  1/128` replaces the conventional score scale.
- **The LM head is the embedding matrix divided by `logits_scaling = 16`.** With NVFP4
  that division folds exactly into the per-tensor global scale (a power of two). A
  profile whose weights carry no global scale — this one — must apply it to the logits
  row instead, and dividing an FP16 value by a power of two is still exact, so the two
  profiles agree bit-for-bit on that arithmetic.

**What this board forced into the engine.** Three defects, all invisible on a large
workstation and all of them the same physical problem: on a Jetson the page cache and the
GPU allocations are one pool of memory.

1. **A dead 822 MB buffer in the decode workspace.** Every decode step reserved an FP16
   copy of the embedding table (`V × H × 2` = 822 MB) for the NVFP4 dequantization path.
   An `int8-w8a16` tree keeps the embedding as the checkpoint's own BF16 plane and
   gathers from it directly, so the buffer was **written never and read never**. It is
   now allocated only when it will be used.
2. **The loader went silent where it failed.** `RunUploadJobs` was called with a null
   error sink, so a load that died at layer 0 printed nothing at all — an out-of-memory
   was indistinguishable from a truncated artifact. Every stage now names itself and
   reports the CUDA error, and the arena allocator reports both the size it asked for
   and the pool it met (`requesting 199389184 B with ... B free`), which is what
   separated "too large" from "pool exhausted".
3. **Pages were released while still mapped.** `ReleaseFilePages` (`madvise` +
   `POSIX_FADV_DONTNEED`) was called on a layer's file before the Arrow views into it
   were destroyed, and a still-mapped page cannot be handed back — so the artifact's
   ~8.7 GB of cache kept competing with the device allocations the loader was making.
   Scoping the views first moved the load from failing at layer 12 to completing. This is
   the same defect that was found and fixed for Qwen3.5-9B on 2026-12-02, and the same
   rule is now violated in one fewer place.

**A fourth finding, recorded rather than fixed.** This family's converter accumulates
every layer's records in host memory and writes only after the whole checkpoint has been
read; measured peak resident memory was **8.86 GiB** against a 16.3 GiB source, with
5.0 GiB still available. It survived here, but it is the same shape that SIGKILLed a 9B
conversion on this board on 2026-12-02, and `NvMapMemAllocInternalTagged ... error 12`
appeared during quantization. The qwen and phi converters were reworked to flush per
layer; this one has not been, and it is filed as debt rather than presented as a pass.

**Measured numbers** (Jetson Orin NX 16 GB, 15 W; 2026-12-04):

| quantity | value |
|---|---|
| artifact | 8.7 GB (9 239 725 731 B), 83 planes, mask `f32\|bf16\|int8`, target `nvidia:sm_87` |
| `lsxforge --verify` | `declared_mask=11 actual_mask=11 problems=0`; `footer_ok=83/83` |
| conversion | 2 m 35 s, host peak 8.86 GiB |
| load | completes; per-layer page release required (see defect 3) |
| SelfCheck ("Paris") | **PASS × 3, bit-exact**, `logits_hash 91791741df6796cf`, top-1 12 366, text `Paris` |
| FSI | **3/3 pass** |
| CODE | **3/3 pass** |
| DET | **2/3** — DET-02 answered `CRITICAL`, golden expects `CATASTROPHIC`, deterministic ×3 |
| MCP | **3/3 pass, exact** (JSON documents, key order free) |
| throughput, canonical 2048-token protocol | **2.47 t/s**, TTFT 2688 ms (r3 2.47 t/s, TTFT 2676 ms — identical) |
| power | not reported: this board's NVML exposes no power sample |

**What was not measured, and why.**

- **The `nvfp4` profile of this checkpoint is not re-measured here.** Its numbers belong
  to an RTX 5090 (sm_120); an nvfp4 tree cannot even be admitted on this silicon, because
  GA10x has no FP4 tensor core — the codec gate working as designed. Its row keeps its
  own dated sm_120 history.
- **DET-02 is red, and it is not a profile or small-board defect.** Both granite-switch
  members answer `CRITICAL` where the prompt template says `CATASTROPHIC`, on every
  profile that has been measured; `docs/SELFCHECK_MATRIX.md` already records this cell as
  the *source's own* answer rather than an engine behaviour. The golden was captured on
  nvfp4 and is read here through the historical un-suffixed file. Re-capturing a golden
  per profile would bless the current answer, not change the model — an operator
  decision, not an engineering fix.
- **No `bf16` profile exists for this family, deliberately.** A bf16 tree of this
  checkpoint is ~17 GB — larger than the 10.55 GiB allocatable pool of the board the
  profile would exist for — so `lsxforge` refuses the request **before reading a byte**
  instead of publishing an artifact nobody could gate.
- **Power, and therefore energy per token, cannot be sampled on this board**
  (`power_samples: 0`; the perf rows record `0.0` W, meaning "not measured", not "zero
  watts").
- **2.47 t/s is a memory-bound number, and the arithmetic says so.** A decode step
  streams every INT8 weight byte exactly once: ~8.6 GB per token through a 128-bit
  LPDDR5 interface on a 612 MHz-clocked GPU. That is the ceiling this part sets, and it
  is why the same checkpoint is 151 t/s on a 5090 in nvfp4.
- **The native tool round-trip is not re-run here.** The family's tool verdict is
  `generic`: its template declares the `<tools>` … `<tool_call>{"name": …,
  "arguments": …}</tool_call>` form itself, and the shared parser already handles it, so
  there is no native renderer to verify. The manifest declares `tool_roundtrip: false`,
  which is the honest state rather than a silent pass.

---

## Evidence

### Stage 0 — triage

`config.json`: `hidden_size 4096`, `num_hidden_layers 42` (= 40 decoder + 2
`switch_cache_layers`, which the converter asserts arithmetically),
`num_attention_heads 32`, `num_key_value_heads 8`, `head_dim 128`,
`intermediate_size 12800`, `vocab_size 100355`, `tie_word_embeddings true`,
`rope_theta 1e7`, `attention_multiplier 0.0078125`, `embedding_multiplier 12.0`,
`residual_multiplier 0.22`, `logits_scaling 16.0`, `rms_norm_eps 1e-5`,
`num_experts_per_tok 2` with `num_local_experts 0` (the reference switch, not routed MoE).

Tokenizer: byte-level BPE (`tokenizer_kind 0`), `bos = eos = 100257`, `pad = 100256`,
`chat_template.jinja` present. Adapter control tokens `100352`/`100353` with substitutes
`27`/`14711`, cross-checked against `adapter_index.json`.

Ballast: none. The switch codebook and control-to-substitute LUT are verified and the
LUT is not stored (it is re-derived from the adapter metadata at load).

Classification: **sibling already registered** — `models/ibm-granite/granite-switch-4.1-8b.json`,
passport `granite_dense_switch_8b_constants.h`, class `GraniteSwitch41_8BModel`. The work
is a codec-profile port on an existing family, not a new family.

Feasibility: int8 payload ≈ 7.97 GB of codes plus one FP32 per output row, plus the tied
embedding at BF16 (0.77 GiB) — 8.7 GB measured, against a **measured 10.55 GiB
allocatable pool** on this board.

### The gap that had to be closed

The granite-switch pipeline was NVFP4-only end to end. The converter wrote only E2M1
nibbles, the loader read only `*_nvfp4.arrow`, the decode called `RunLsxNvfp4Gemm`
directly, and `lsxforge` **refused** `--codec-profile int8-w8a16` for the pipeline
(`PipelineConsumesProfile` was false). `PipelineImplementsProfile` was added so a family
can consume profiles and still refuse the subset it does not implement — granite-switch
writes nvfp4 and int8-w8a16 and has no bf16 contract.

### Defect evidence

**Dead 822 MB embed copy.** `SwitchWorkspace::Alloc` unconditionally allocated
`V * H * 2`; the dense path gathers from the resident BF16 plane through
`EmbedGatherMixedKernel`, so the buffer was never written on an int8 tree.
`Alloc` now takes `dense_embedding` and skips it. Measured effect on the load path is
visible in the pool trace (`pool at dense embed uploaded: 12309 MiB free`).

**Silent loader failure.** Before:
```
[error] [granite-switch-model] LoadGraniteSwitchPinnedWeights failed
```
with no stage. After:
```
[error] [granite_switch_load] stored planes upload failed: out of memory -
        arena alloc failed: out of memory requesting 199389184 B with
        7264468992 B free of 16416145408 (dense arena 0 MiB)
```
That line is what proved the failure was not exhaustion (199 MB requested, 7.2 GB free)
and pointed at the page-cache interaction.

**Page release ordering.** `ReleaseFilePages` called with the layer's `TensorBatchViews`
still alive. Fixed by scoping the batches so the mapping dies before the release; the
load then completed and SelfCheck produced `Paris`. The rule and its precedent are
documented in `libs/lsxcommon/include/lsxcommon/schema.h` (`ReleaseFilePages`) and pinned
by `tests/test_schema_views.cpp`.

### Tests added (TDD, red first)

| target | what it pins |
|---|---|
| `test_granite_switch_convert` | int8 tree: `I8` codes + `<name>.scale` F32 per output row on all four projections, **no** `.res` plane, embed stays BF16, adapters unchanged; reconstruction within `Int8MaxAbsErrorBound`; no `-128` codes; and the flagless conversion still writes nvfp4 *with* its residual plane |
| `test_granite_switch_loader` | int8 tree loads with `dense.valid()` + scales, NVFP4 handles null, layers `loaded`; legacy nvfp4 tree still loads with the residual on attention only |
| `test_granite_switch_kernels` | int8 projection against a host `code*scale·x` reference at seq 1 and seq 3; a plane with codes but no scales is **refused** (not multiplied by a garbage scale); no encoding at all returns `NotSupported` |
| `test_granite_switch_8b_model` | full lifecycle on an int8 tree: load, decode, two independent instances bit-identical, streaming contract |
| `test_vram_estimate` | the int8 plane is `numel + 4 B/row`, cheaper than bf16, and never doubled by a residual |
| `test_forge_codec_profile` | granite-switch accepts int8+nvfp4, refuses bf16 before any work, and declares itself a profile consumer |

### Gates (real weights, this board)

```
$ ctest -R "^test_granite_switch_8b_selfcheck$"    -> Passed   (Paris x3, 91791741df6796cf)
$ ctest -R "^test_granite_switch_8b_fsi_selfcheck$"  -> Passed 50.47 sec  (3/3)
$ ctest -R "^test_granite_switch_8b_code_selfcheck$" -> Passed 42.00 sec  (3/3)
$ ctest -R "^test_granite_switch_8b_det_selfcheck$"  -> Failed 68.72 sec  (2/3, DET-02)
$ ctest -R "^test_granite_switch_8b_mcp_selfcheck$"  -> Passed 64.83 sec  (3/3 exact)
$ ctest -R "^test_perf_baseline_granite_switch_4_1_8b$" -> Passed 1686.46 sec
```

DET-02 raw: `expected='CATASTROPHIC' extracted='CRITICAL' passed=false`,
`deterministic=true` over three runs. Family-level, not profile-level: the 30B row and
this model's nvfp4 row record the same cell.

### Guards (fast label, this board)

`ctest -L "^fast$" -j4`: **209 of 212 pass**. The three that do not are pre-existing and
none is reachable from this diff:

- `test_cpu_moe_gemv` — one case, `cpu moe: the AVX-512 path is the one selected here`,
  `REQUIRE(HostHasAvx512())`. This is an **aarch64** board: there is no AVX-512 to select.
  Verified identical on `main` (8 494 of 8 495 assertions, same case), and the test file
  carries no architecture guard. This is the first ARM host the `fast` suite has been run
  on, which is why it had not been seen.
- `test_forge_preflight` — `Not Run`: the target has an `add_executable` rule in
  `apps/lsxforge/tests/CMakeLists.txt` but is absent from the configure-time target set
  the router emits. Same on `main`.
- `test_deepseek_moe_pro_loader` — passes when run directly (70 assertions, 8 cases); its
  ctest failure is environmental (a temporary-directory collision under `-j4`), not a
  verdict about its model.

The eight structural guards that this diff could actually break are all green, run
individually: `test_ctest_labels_guard` (71), `test_manifest_sync` (2 900),
`test_model_suite_guard` (355), `test_model_independence_guard` (2 835),
`test_code_naming_guard` (135), `test_expert_store_guard` (11),
`test_absl_format_guard` (38), `test_logging_guard` (39).

`python3 tools/check_open_tasks.py` reports 4 FAILs — identical on `main` (measured both
ways), so they are the pre-existing G5/G6/V retired-ID duplicates plus the `A4` citation
in `lsx_gemm_w8a16.cu`.

### Registry and documentation

- `models/ibm-granite/granite-switch-4.1-8b.json`: the `int8-w8a16` profile carries the
  artifact digest (`d0a00714…`), `tree_bytes`, 83 planes, mask 11, target
  `nvidia:sm_87`, the measured `logits_hash`, and per-gate results with DET recorded as a
  **red with a measured reason**. `preferred_profile` names `int8-w8a16` — that is what
  makes the generated gates read *this* tree instead of the (absent) nvfp4 one.
- `docs/SELFCHECK_MATRIX.md` §1: a second-row entry for this profile so the two profiles
  of one checkpoint, measured on two devices, are visible side by side.
- `docs/MODELS.md` regenerated from the manifests.
- Plan and staging notes: `docs/superpowers/plans/2026-12-03-granite-switch-8b-orin-int8-w8a16.md`.

### Reproduce

```bash
export LSX_SOURCE_ROOT=~/lsx_store/models
export LSX_ARTIFACT_ROOT=~/lsx_store/artifacts
cmake --preset jetson-orin-release && cmake --build build/jetson-orin-release -j4

build/jetson-orin-release/apps/lsxforge/lsxforge --granite_switch \
    --codec_profile int8-w8a16 \
    --input  $LSX_SOURCE_ROOT/ibm-granite/granite-switch-4.1-8b \
    --output $LSX_ARTIFACT_ROOT/ibm-granite/granite-switch-4.1-8b/int8-w8a16
build/jetson-orin-release/apps/lsxforge/lsxforge --verify \
    --input $LSX_ARTIFACT_ROOT/ibm-granite/granite-switch-4.1-8b/int8-w8a16

ctest --test-dir build/jetson-orin-release -j1 -L "^model-granite-switch-4_1-8b$"
```

# Cosmos3-Edge (bf16, text tower) Ingestion — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (this repo
> forbids parallel/subagents — `AGENTS.md` "Autonomous Mode"). Steps use checkbox (`- [ ]`)
> syntax for tracking.

**Goal:** Ingest `nvidia/Cosmos3-Edge`'s text (Reasoner) tower as a logestix dense family —
`kType = cosmos-edge`, single `bf16` codec profile — and take it through all nine lifecycle
stages on a real Jetson Orin NX 16 GB (sm_87, CUDA 12.6, 15 W profile).

**Architecture:** A new dense family (`cosmos_dense_*`) built on the shared dense layer
(`PinnedSchema` bf16 plates → `gemv::DenseWeight` + `RunWeightGemm`), because the checkpoint's
und pathway is a plain 28-layer GQA decoder with relu² MLP and fp32 RMSNorm. The converter reads
only `<ckpt>/transformer/` and strips+counts the gen pathway, vision encoder and VAE. Goldens for
FSI/CODE/DET come from a numpy source oracle (`tools/cosmos_oracle.py`) that implements NVIDIA's
published reference forward; MCP's golden is tokenizer-only.

**Tech Stack:** C++20/CUDA (CUDA 12.6, sm_87), CMake presets (`jetson-orin-release`), Apache Arrow
26, FlatBuffers, Catch2; Python 3.10 + `tokenizers` + `transformers` (tokenizer/template only) +
numpy 1.21.5 for the oracle. **No torch.**

**Spec:** `docs/superpowers/specs/2026-11-29-cosmos3-edge-ingest-design.md`

## Global Constraints

- **Profile is `bf16` only.** sm_87 executes `{F32,BF16,F16,I8}`; `nvfp4`/`mxfp8` are not declared
  for this model (invariant I1/I3 — no software-emulated codec).
- **Frozen geometry** (compile-time constants + `static_assert`, cross-checked on `Load`):
  hidden `2048`, layers `28`, heads `16`, kv heads `8`, head_dim `128`, intermediate `9216`,
  vocab `131072`, rope theta `1e8`, `rms_norm_eps 1e-5`, activation **relu2**, no biases,
  `qk_norm_for_text = false`, untied `lm_head`, `mrope_section [24,20,20]` ≡ 1-D RoPE for text.
- **Model type / naming:** `kType = "cosmos-edge"`, class `CosmosDenseModel`, namespace
  `lsxcommon::cosmos::frozen`, forge flag `--cosmos`, family stem token `cosmos` (`type` = `dense`),
  vault `{org: nvidia, dir: Cosmos3-Edge, env: LSX_TEST_COSMOS3_EDGE_ROOT}`, alias `cosmos3-edge`.
- **Numerics:** weights BF16 on disk, uploaded as FP16 (`CvKind::kBf16ToHalf`); RMSNorm variance,
  its gain multiply, residual adds and softmax in **fp32**; cos/sin rounded to body dtype before
  the rotation; attention scale `1/sqrt(128)`.
- **No absl containers** in headers reachable from `.cu`/`.cuh` (`std::` there). Logging via
  `lsxcommon::log` only, never `std::cout`/`printf`.
- **One label per ctest target**, `SKIP_RETURN_CODE 4` on every skip-capable target,
  `RESOURCE_LOCK "gpu"` on every device target, `convert` targets carry `TIMEOUT 120`.
- **The manifest is the only hand-written registry.** Model targets are generated from
  `models/nvidia/Cosmos3-Edge.json` by `tools/gen_model_manifest.py`; never hand-write an
  `add_test` for a model target.
- **Verification is scoped:** `ctest --preset jetson-orin-release-fast` (guards) +
  `ctest --test-dir build/jetson-orin-release -R "cosmos" -j 1`. Label sweeps are for
  infrastructure work, not for this diff.
- **Report every scope cut out loud**: name any gate that skipped, any sweep not run, and any red
  seen outside the scope.

## Review Focus

Input classes the spec implies but no single task's happy-path test covers; each gets a test in
the task that owns the code.

1. **A `transformer/` subdirectory that is missing or carries a `text_config` disagreeing with the
   top-level numbers** → the converter must fail naming the file, never silently fall back to
   `config.json`'s root fields (task 2).
2. **An unrecognised tensor name in `transformer/`** (a new gen/sound head) → hard error; a strip
   that is not counted is a defect (task 2).
3. **`lm_head` aliased to `embed_tokens`** → plausible-looking but wrong logits with no crash; the
   converter must keep them separate and the loader must upload both (tasks 2, 4).
4. **BOS handling**: the reference tokenizer emits no BOS (`add_bos_token: false`), so
   `bos_id = -1`; a ChatML frame must not gain a second `<|im_start|>` (task 6).
5. **Cancel and accounting during decode**: a pre-set `abort_flag` must stop the loop before the
   first step, and `weight_resident_bytes` must count every uploaded plate (tasks 4, 5).

---

### Task 0: Branch and tool environment (one-time setup)

**Files:** none changed in the tree.

- [ ] **Step 1: Create the branch**

```bash
cd /home/alexmv2025/projects/cuda/logestix
git switch -c feat/cosmos-edge-ingest
```

- [ ] **Step 2: Install the capture stack WITHOUT torch**

```bash
python3 -m pip install --user tokenizers transformers jinja2
python3 -c "import tokenizers, transformers, jinja2, numpy; print(tokenizers.__version__, transformers.__version__, numpy.__version__)"
python3 -c "import torch" ; echo "expected: ModuleNotFoundError (torch must stay absent)"
```

Expected: versions print; the `torch` import fails. If pip tries to pull `torch`, stop and
install with `--no-deps` per package.

- [ ] **Step 3: Confirm the toolchain baseline still builds**

```bash
cmake --preset jetson-orin-release
cmake --build --preset jetson-orin-release
```

Expected: `build/jetson-orin-release/` up to date (this is the incremental baseline; a full
rebuild on this board is hours, do not trigger one).

---

### Task 1: Frozen passport + the `cosmos` naming token

**Files:**
- Create: `libs/lsxcommon/include/lsxcommon/cosmos_dense_constants.h`
- Modify: `tests/test_code_naming_guard.cpp` (the `fam` alternation, `FamilyStems()`)
- Test: `tests/test_code_naming_guard.cpp`

**Interfaces:**
- Produces: `namespace lsxcommon::cosmos::frozen` with `kHiddenSize`, `kNumLayers`, `kNumHeads`,
  `kNumKVHeads`, `kHeadDim`, `kIntermediateSize`, `kVocabSize`, `kRopeTheta` (`float`, `1e8f`),
  `kRmsNormEps` (`1e-5f`), `kQSize = kNumHeads * kHeadDim` (2048), `kKvSize = kNumKVHeads * kHeadDim`
  (1024), `kTokenizerKind = 9`.

- [ ] **Step 1: Write the failing test**

In `tests/test_code_naming_guard.cpp`, extend the existing scheme test with the family's file set:

```cpp
TEST_CASE("naming guard accepts the cosmos dense stems", "[naming][guard]")
{
    const auto scheme = SchemeRegex();
    for (const char *name : {"cosmos_dense_constants.h", "cosmos_dense_convert.cpp",
                             "cosmos_dense_load.cpp", "cosmos_dense_model.h",
                             "cosmos_dense_model.cpp", "cosmos_dense_inference.cu"})
        CHECK(std::regex_match(name, scheme));
    CHECK(std::find(FamilyStems().begin(), FamilyStems().end(), "cosmos") !=
          FamilyStems().end());
}
```

- [ ] **Step 2: Run it and confirm it fails**

```bash
cmake --build --preset jetson-orin-release --target test_code_naming_guard
ctest --test-dir build/jetson-orin-release -R test_code_naming_guard --output-on-failure
```

Expected: FAIL — `cosmos_dense_*` does not match.

- [ ] **Step 3: Add the token, then the header**

Add `cosmos` to the `fam` alternation and to `FamilyStems()`. Then create
`cosmos_dense_constants.h` with the geometry from Global Constraints, `static_assert`s that pin
the relationships (`kQSize == kHiddenSize`, `kKvSize * (kNumHeads / kNumKVHeads) == kQSize`,
`kHeadDim % 2 == 0`, `(24 + 20 + 20) * 2 == kHeadDim`), and one comment block recording that
`hidden_size == heads*head_dim` here **by coincidence** and that the RoPE dimension is `kHeadDim`.

- [ ] **Step 4: Run the guards**

```bash
cmake --build --preset jetson-orin-release --target test_code_naming_guard test_absl_container_guard
ctest --test-dir build/jetson-orin-release -R "test_code_naming_guard|test_absl_container_guard" --output-on-failure
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/cosmos_dense_constants.h tests/test_code_naming_guard.cpp
git commit -m "feat: freeze the Cosmos3-Edge text geometry and admit the cosmos naming stem"
```

---

### Task 2: Converter (`lsxforge --cosmos`) — und pathway only, ballast counted

**Files:**
- Create: `libs/lsxcommon/include/lsxcommon/cosmos_dense_convert.h`
- Create: `libs/lsxcommon/src/cosmos_dense_convert.cpp`
- Modify: `apps/lsxforge/src/main.cpp`, `apps/lsxforge/src/cli.{h,cpp}`
- Modify: `libs/lsxcommon/CMakeLists.txt` (the new .cpp belongs to `lsxcommon`)
- Test: `tests/test_cosmos_dense_convert.cpp` (+ `tests/CMakeLists.txt` executable block)

**Interfaces:**
- Consumes: `synthtest::FakeTensor`/`WriteSafetensors` (`tests/test_synth_checkpoint.h`),
  `lsxcommon::CodecProfile`/`ProfileUsesNvfp4Weights`, `PinnedSchema::MakeBatch`,
  `BuildTokenizerArrowFiles(..., TokenizerSpecialPolicy)`, `EmitArtifact`.
- Produces:
  ```cpp
  namespace lsxcommon::cosmos {
  arrow::Status ConvertCosmosModel(const std::string &input_path,      // checkpoint root
                                   const std::string &output_root,     // <root>/nvidia/Cosmos3-Edge/bf16
                                   CodecProfile profile);
  }
  ```
  plus `model.index.json` keys the loader reads: `layout`, `model_type: "cosmos-edge"`,
  `num_layers`, `hidden_size`, `intermediate_size`, `vocab_size`, `num_attention_heads`,
  `num_key_value_heads`, `head_dim`, `rope_theta`, `rms_norm_eps`, `hidden_act: "relu2"`,
  `bos_id: -1`, `eos_id: 11`, `pad_id: 11`, and a `deferred` block with one count per stripped
  group (`gen_pathway`, `vision_encoder`, `vae`, `time_embedder`, `action_head`, `sound`).

**Accepted tensor names** (anything else in `transformer/` is a hard error):
`embed_tokens.weight`, `lm_head.weight`, `norm.weight`, and per layer `l` in `[0,28)`:
`input_layernorm.weight`, `post_attention_layernorm.weight`, `self_attn.to_q.weight`,
`self_attn.to_k.weight`, `self_attn.to_v.weight`, `self_attn.to_out.weight`,
`mlp.up_proj.weight`, `mlp.down_proj.weight`.

- [ ] **Step 1: Write the failing test** — synthetic checkpoint E2E

`tests/test_cosmos_dense_convert.cpp` builds a temp checkpoint whose weights live under
`transformer/` (this is the wrinkle worth testing): `transformer/config.json` with a `text_config`
block, `transformer/diffusion_pytorch_model-00001-of-00002.safetensors` with 2 layers of the
accepted names **plus** three ballast tensors (`layers.0.self_attn.add_q_proj.weight`,
`layers.0.mlp_moe_gen.up_proj.weight`, `time_embedder.linear_1.weight`), plus a
`vision_encoder/model.safetensors` and a `vae/diffusion_pytorch_model.safetensors`, plus a
minimal `tokenizer.json` fixture.

```cpp
TEST_CASE("cosmos converter emits the und pathway and counts the ballast", "[convert]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = synthtest::MakeCosmosCheckpoint(/*layers=*/2);   // local helper in this file
    const auto out  = std::filesystem::temp_directory_path() / "cosmos_conv";
    REQUIRE(lsxcommon::cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                                  lsxcommon::CodecProfile::kBf16).ok());

    const auto idx = ReadJson(out / "model.index.json");
    CHECK(idx["model_type"] == "cosmos-edge");
    CHECK(idx["hidden_act"] == "relu2");
    CHECK(idx["bos_id"].get<int>() == -1);
    CHECK(idx["num_layers"].get<int>() == 2);           // parsed from transformer/config.json
    CHECK(idx["deferred"]["gen_pathway"].get<int>() == 2);
    CHECK(idx["deferred"]["vision_encoder"].get<int>() == 1);
    CHECK(idx["deferred"]["vae"].get<int>() == 1);
    CHECK(idx["deferred"]["time_embedder"].get<int>() == 1);

    const auto names = synthtest::TensorNamesIn(out / "pinned" / "globals.arrow");
    CHECK(std::find(names.begin(), names.end(), "embed_tokens.weight") != names.end());
    CHECK(std::find(names.begin(), names.end(), "lm_head.weight") != names.end());   // NOT aliased
    CHECK(std::count(names.begin(), names.end(), "embed_tokens.weight") == 1);
    CHECK(std::find(names.begin(), names.end(), "add_q_proj") == names.end());       // gen stripped
}

TEST_CASE("cosmos converter refuses an unknown transformer tensor", "[convert]")
{
    const auto ckpt = synthtest::MakeCosmosCheckpoint(/*layers=*/1, /*extra=*/"layers.0.sound_fc.weight");
    const auto st = lsxcommon::cosmos::ConvertCosmosModel(ckpt.string(), (out()).string(),
                                                          lsxcommon::CodecProfile::kBf16);
    REQUIRE_FALSE(st.ok());
    CHECK(st.ToString().find("layers.0.sound_fc.weight") != std::string::npos);
}

TEST_CASE("cosmos converter refuses a text_config that disagrees with the root", "[convert]")
{
    // text_config.hidden_size = 2048 but root hidden_size = 1024 in the fixture
    REQUIRE_FALSE(ConvertFailsOnDisagreement());
    // error names transformer/config.json
}
```

- [ ] **Step 2: Run and confirm failure**

```bash
cmake --build --preset jetson-orin-release --target test_cosmos_dense_convert
ctest --test-dir build/jetson-orin-release -R test_cosmos_dense_convert --output-on-failure
```

Expected: build error (`ConvertCosmosModel` undeclared) — add the executable block to
`tests/CMakeLists.txt` first (mirror `test_dory_dense_convert`, lines ~1392-1399), including a
`convert`-labelled manifest stage so the generated fragment supplies `TIMEOUT 120` and
`LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1`.

- [ ] **Step 3: Implement the converter**

Follow `libs/lsxcommon/src/dory_dense_convert.cpp` structurally: scan `<ckpt>/transformer/` for
`*.safetensors` shards (never the checkpoint root), parse `transformer/config.json`, prefer its
`text_config` block and **fail** when it disagrees with the top-level fields; classify every tensor
with the accepted-name table above, counting each rejected tensor into its `deferred` group;
quantize-or-passthrough on `ProfileUsesNvfp4Weights(profile)`; write one `pinned/globals.arrow`
(`embed_tokens`, `lm_head`, `norm`) and one `pinned/layers.arrow` (per layer: fused `q|k|v`, `o`,
`up`, `down`, and the two norms); build the tokenizer arrows with
`TokenizerSpecialPolicy{bos_id = -1, eos_id = 11, pad_id = 11, pretokenizer = 7}` (kind 9, i.e.
the Mistral case-run stream — the enum value `pretokenizer = 7` is what writes
`tokenizer_kind = 9`; confirm against `converter.h` §"Pre-tokenizer family"); copy
`chat_template.jinja` from the SOURCE checkpoint; emit `artifact.fb` through `EmitArtifact` with
the profile's codec mask and `nvidia:sm_87`. Wire `--cosmos` in `cli.cpp`/`main.cpp` next to
`--dory` (flag, `Pipeline::kCosmos`, the `ConvertCosmosModel` dispatch, and the `Recompute…Vram`
name match).

- [ ] **Step 4: Run the task's tests**

```bash
cmake --build --preset jetson-orin-release
ctest --test-dir build/jetson-orin-release -R test_cosmos_dense_convert --output-on-failure
ctest --preset jetson-orin-release -R "test_ctest_labels_guard|test_infrastructure_guard" --output-on-failure
```

Expected: PASS (converter cases green; the labels/infrastructure guards accept the new target).

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/cosmos_dense_convert.h libs/lsxcommon/src/cosmos_dense_convert.cpp \
        libs/lsxcommon/CMakeLists.txt apps/lsxforge/src tests/test_cosmos_dense_convert.cpp tests/CMakeLists.txt
git commit -m "feat: convert the Cosmos3-Edge und pathway and count the multimodal ballast"
```

---

### Task 3: Manifest, generated registries and the catalogue

**Files:**
- Create: `models/nvidia/Cosmos3-Edge.json`
- Modify/regenerate: `${CMAKE_BINARY_DIR}/generated/*` (never by hand), `docs/MODELS.md`
- Modify: `tests/test_model_suite_guard.cpp` (tool verdict table row — verdict is decided in task 6;
  add the row in task 6 if the verdict is still open here)

**Interfaces:**
- Produces: `manifest_query::FindModel("cosmos-edge")`, generated `add_test` targets for every
  declared stage, the `docs/MODELS.md` row.

- [ ] **Step 1: Write the manifest** (fields per the `ingesting-a-model` skill's schema)

```jsonc
{
  "model_type": "cosmos-edge",
  "display_name": "Cosmos3-Edge (text tower)",
  "family": "cosmos",
  "variant": null,
  "model_class": "CosmosDenseModel",
  "model_header": "cosmos_dense_model.h",
  "passport": "libs/lsxcommon/include/lsxcommon/cosmos_dense_constants.h",
  "namespace": "lsxcommon::cosmos::frozen",
  "format_tag": "",
  "forge_flag": "--cosmos",
  "tokenizer_kind": 9,
  "vault": { "org": "nvidia", "dir": "Cosmos3-Edge", "env": "LSX_TEST_COSMOS3_EDGE_ROOT" },
  "preferred_profile": "bf16",
  "profiles": { "bf16": { "status": "not-built" } },
  "lifecycle_tu": ["cosmos_dense_model.cpp", "cosmos_dense_inference.cu"],
  "stages": {
    "convert": ["test_cosmos_dense_convert"],
    "load":    ["test_cosmos_dense_loader"],
    "model":   ["test_cosmos_dense_model", "test_cosmos_tool_framing"],
    "kernels": ["test_cosmos_dense_kernels"],
    "selfcheck": ["test_cosmos_dense_selfcheck"],
    "fsi":  ["test_cosmos_dense_fsi_selfcheck"],
    "code": ["test_cosmos_dense_code_selfcheck"],
    "det":  ["test_cosmos_dense_det_selfcheck"],
    "mcp":  ["test_cosmos_dense_mcp_selfcheck"],
    "perf": ["test_perf_baseline_cosmos_edge"]
  },
  "perf": { "timeout": 3000, "resource_lock": "gpu" },
  "target_overrides": {
    "test_cosmos_tool_framing": { "label": "fast", "env": [] },
    "test_cosmos_dense_selfcheck": { "form": "selfcheck" },
    "test_cosmos_dense_fsi_selfcheck":  { "form": "parity", "kind": "fsi" },
    "test_cosmos_dense_code_selfcheck": { "form": "parity", "kind": "code" },
    "test_cosmos_dense_det_selfcheck":  { "form": "parity", "kind": "det" },
    "test_cosmos_dense_mcp_selfcheck":  { "form": "parity", "kind": "mcp" }
  },
  "tool_roundtrip": true,
  "auto_path_determinism": true,
  "cooperative_cancel": true,
  "selfcheck_max_gen": 2,
  "selfcheck_bit_exact": true,
  "selfcheck_frame_prompt": false,
  "golden_debt": {},
  "aliases": ["cosmos3-edge"],
  "notes": "text (Reasoner) tower only; gen pathway + vision encoder + VAE stripped and counted; bf16 profile (sm_87 has no FP4)"
}
```

- [ ] **Step 2: Regenerate and prove the registry**

```bash
python3 tools/gen_model_manifest.py --strict --root .
python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .
cmake --preset jetson-orin-release && cmake --build --preset jetson-orin-release --target test_manifest_sync
ctest --test-dir build/jetson-orin-release -R test_manifest_sync --output-on-failure
```

Expected: `--strict` clean, catalogue regenerated, `test_manifest_sync` PASS. A failure here means
a stage names a target with no source or a test file is unclaimed — fix the tree, not the guard.

- [ ] **Step 3: Commit**

```bash
git add models/nvidia/Cosmos3-Edge.json docs/MODELS.md
git commit -m "feat: register cosmos-edge in the model manifest and regenerate the catalogue"
```

---

### Task 4: Loader + model shell (Load / Inspect / resident accounting / cancel)

**Files:**
- Create: `libs/lsxcommon/src/cosmos_dense_load.cpp`, `libs/lsxcommon/src/cosmos_dense_model.h`
- Create: `libs/lsxcommon/src/cosmos_dense_model.cpp` (Load/Unload/Inspect/Type; `Infer` lands in task 5)
- Modify: `libs/lsxcommon/src/model_registry.cpp` **only if** the generated
  `model_registry.inc` requires an explicit include (it should not — verify, do not edit)
- Tests: `tests/test_cosmos_dense_loader.cpp`, `tests/test_cosmos_dense_model.cpp`

**Interfaces:**
- Consumes: `gemv::DenseWeight`, `fastload::RunUploadJobs` + `CvKind::kBf16ToHalf`,
  `lsxcommon::hw::CheckCodecs` (via `ModelBase::BeginLoad`), `manifest_query::ConvertedDirFor`.
- Produces: `CosmosDenseModel final : public ModelBase` with a `LayerWeights` struct holding
  `gemv::DenseWeight qkv, o, up, down;` + `const __half *q_norm, *k_norm`-free layout (norms are
  plain `__half*` gains), a single-layer `LoadTensorBatchViews` upload path, `Free()` that releases
  the bf16 arena and every plate, and `weight_resident_bytes_` accumulated at the allocation sites.

- [ ] **Step 1: Write the failing loader test**

Synthetic tree (the converter from task 2 run on `synthtest::MakeCosmosCheckpoint`), then:

```cpp
TEST_CASE("cosmos loader uploads every bf16 plate and rejects a geometry mismatch", "[loader]")
{
    // 1. loads the synthetic tree, CHECK(model->Load());
    // 2. CHECK(resident bytes == sum of the 6 per-layer plates + 3 globals, computed
    //    from shapes in the fixture — not from a formula in the model);
    // 3. a tree whose model.index.json says num_layers = 27 must FAIL Load with a message
    //    naming the frozen passport ("kNumLayers = 28");
    // 4. a tree with a codec mask of nvfp4 must be refused by the admission gate
    //    (CheckCodecs on nvidia:sm_87), message naming "nvfp4".
}
```

- [ ] **Step 2: Write the failing model-stage test**

```cpp
TEST_CASE("cosmos model stage streams nothing before the first token and honours a pre-set abort",
          "[model]")
{
    // synthetic tree, Infer with abort_flag already true -> zero chunks emitted,
    // result.output_text empty, no CUDA error;
    // Infer with a callback -> exactly one Emit per decoded token;
    // Inspect() reports the layers/heads/vocab from the passport.
    // NO VAULT LOADING in this test (suite guard).
}
```

- [ ] **Step 3: Run both and confirm failure**

```bash
cmake --build --preset jetson-orin-release
ctest --test-dir build/jetson-orin-release -R "test_cosmos_dense_loader|test_cosmos_dense_model" --output-on-failure
```

Expected: build/link failure (no `CosmosDenseModel`), then a red test.

- [ ] **Step 4: Implement** the loader and the model shell, including
`LsxFastMathScope(EffectiveFastMathMode(cfg_))` inside `Infer`, `RunUnderResidencyLock` around the
decode, `TeardownContext()` in `TeardownWeights`, `AcquirePermanentWeights`/
`AcquireExpertCacheLease` in `Load` (dense: permanent only), and `GenerationStream` emission.

- [ ] **Step 5: Run and confirm pass, then the lifecycle guard**

```bash
ctest --test-dir build/jetson-orin-release -R "test_cosmos_dense_loader|test_cosmos_dense_model" --output-on-failure
ctest --test-dir build/jetson-orin-release -R "test_model_independence_guard|test_model_suite_guard" --output-on-failure
```

Expected: PASS. `test_model_independence_guard` checks the shared lifecycle contract against the
generated `kLifecycle` projection — a `(void)gs;` or a missing lock is a hard failure here.

- [ ] **Step 6: Commit**

```bash
git add libs/lsxcommon/src/cosmos_dense_load.cpp libs/lsxcommon/src/cosmos_dense_model.{h,cpp} \
        tests/test_cosmos_dense_loader.cpp tests/test_cosmos_dense_model.cpp tests/CMakeLists.txt
git commit -m "feat: load the Cosmos3-Edge bf16 plates and wire the dense lifecycle contract"
```

---

### Task 5: Kernels and the forward pass (rope, GQA, relu², fp32 RMSNorm, lm_head)

**Files:**
- Create: `libs/lsxcommon/src/cosmos_dense_inference.cu`
- Modify: `libs/lsxcommon/src/cosmos_dense_model.cpp` (`Infer`, `SelfCheck`)
- Test: `tests/test_cosmos_dense_kernels.cu` (+ `tests/CMakeLists.txt` CUDA object block,
  mirroring `test_dory_cu` ~1418-1438)

**Interfaces:**
- Consumes: `lsxcommon::gemv::RunWeightGemm`, the shared attention/softmax helpers used by the
  other dense families, `nemotron` `relu2` in-place half helper if the linkage allows (else a local
  `relu2` kernel — see the note below).
- Produces: device entry points `CosmosRmsNormF32`, `CosmosRopeInplace`, `CosmosRelu2`,
  `CosmosAttnDecode`, `CosmosLmHead`, and `CosmosDenseModel::Infer` returning a filled
  `gpu::InferenceResult`.

- [ ] **Step 1: Write the failing kernel test** — host-reference arithmetic, not just "runs"

```cpp
TEST_CASE("cosmos rmsnorm matches the reference fp32 formula", "[kernels]")
// x = [1,-2,3,-4,5,-6,7,-8]; weight = 0.5; eps = 1e-5
// expected[i] = 0.5f * x[i] * rsqrtf(mean(x^2) + 1e-5f), rounded once to half.

TEST_CASE("cosmos rope matches the 1-D form of the mRoPE at theta 1e8", "[kernels]")
// for pos p and dim pair (2i, 2i+1): cos/sin from inv_freq[i] = 1/theta^(2i/128),
// rounded to half BEFORE use; compare against a host double computation within 2 ulp of half.
// Also asserts the equality claim: interleaving [24,20,20] with three equal position axes
// reproduces the same cos/sin table (this is the design's §3 consequence, pinned in code).

TEST_CASE("cosmos relu2 is relu-then-square on the up output", "[kernels]")
// up = [-1, 0, 2, -3] -> [0,0,4,9] -> down applied.

TEST_CASE("cosmos attention is causal with 2 kv groups and 1/sqrt(128) scale", "[kernels]")
// 4 positions, 16 heads, 8 kv heads: position 0 attends to itself only; a token
// cannot see the future; the scale is 1/sqrtf(128.f).
```

- [ ] **Step 2: Run and confirm failure**

```bash
cmake --build --preset jetson-orin-release --target test_cosmos_dense_kernels
ctest --test-dir build/jetson-orin-release -R test_cosmos_dense_kernels --output-on-failure
```

Expected: link failure (no entry points).

- [ ] **Step 3: Implement** the kernels: one stream, no per-token `cudaDeviceSynchronize`, KV cache
addressed through `KvCacheGeometry` (pos-major default; `KvLayout()` must report it), softmax and
residual reductions deterministic (thread-0 RMW behind `__syncthreads()`, no `atomicAdd` feeding
`final_logits`). `relu2`: prefer reusing the Nemotron kernel if it is reachable from
`lsxcommon`'s public surface; otherwise write the local one and say why in a comment.

- [ ] **Step 4: Implement `Infer` + `SelfCheck`** on top of them (greedy, one `Emit` per token,
filled `InferenceResult`).

- [ ] **Step 5: Run the task's tests**

```bash
cmake --build --preset jetson-orin-release
ctest --test-dir build/jetson-orin-release -R "cosmos_dense" --output-on-failure
```

Expected: PASS on the synthetic fixtures.

- [ ] **Step 6: Commit**

```bash
git add libs/lsxcommon/src/cosmos_dense_inference.cu libs/lsxcommon/src/cosmos_dense_model.cpp \
        tests/test_cosmos_dense_kernels.cu tests/CMakeLists.txt
git commit -m "feat: Cosmos3-Edge rope, GQA attention, relu2 MLP and fp32 RMSNorm kernels"
```

---

### Task 6: Tokenizer bridge + stage 4b tool bridge

**Files:**
- Modify: `libs/lsxcommon/src/cosmos_dense_model.cpp`
  (`BuildConversationInputIds`, `ParseToolCalls`)
- Test: `tests/test_cosmos_tool_framing.cpp` (+ `tests/data/` synthetic tokenizer sentinels)

**Interfaces:**
- Consumes: `arrow_tokenizer_encode`/`arrow_tokenizer_lookup`, `tools::` Nemotron-XML helpers
  (`nemotron_ultra_tool_format.cpp`) — verify byte-for-byte against the checkpoint template before
  delegating.
- Produces: a framed ChatML renderer (system/user/assistant turns, `<think>` handling) and a
  parser for `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`.

- [ ] **Step 1: Diff the template against the Nemotron-XML renderer** (before writing code)

```bash
sed -n '60,200p' ~/lsx_store/models/nvidia/Cosmos3-Edge/chat_template.jinja
# compare with the renderer's output for one tool in nemotron_ultra_tool_format.cpp
```

If identical → delegate; if not → write the differences into the plan's commit message and
implement them locally. Do not "improve" the vendor format.

- [ ] **Step 2: Write the failing framing test**

```cpp
TEST_CASE("cosmos framing renders ChatML turns without a second BOS", "[framing]")
// BuildConversationInputIds on a 2-turn conversation: the id stream starts with the
// <|im_start|> id (10) and contains NO bos id (no id 1 prepended), and the render
// equals the reference concatenation built from the fixture's added_tokens.

TEST_CASE("cosmos parses a native tool call", "[framing]")
// ParseToolCalls over the model's own emission -> one call, name "get_weather",
// arguments {"city":"Paris"}; a bare-JSON emission still parses (generic fallback).
```

- [ ] **Step 3: Run and confirm failure**, then implement, then re-run:

```bash
cmake --build --preset jetson-orin-release --target test_cosmos_tool_framing
ctest --test-dir build/jetson-orin-release -R test_cosmos_tool_framing --output-on-failure
```

- [ ] **Step 4: Record the verdict** in `tests/test_model_suite_guard.cpp`'s tool-verdict table
(`{"cosmos-edge", "test_cosmos_tool_framing"}` or `"generic"` — whichever is true), in the same
commit.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/src/cosmos_dense_model.cpp tests/test_cosmos_tool_framing.cpp \
        tests/test_model_suite_guard.cpp tests/data
git commit -m "feat: Cosmos3-Edge ChatML framing and Nemotron-XML tool bridge"
```

---

### Task 7: The numpy source oracle

**Files:**
- Create: `tools/cosmos_oracle.py`
- Create: `tools/test_cosmos_oracle.py`
- Modify: `tests/CMakeLists.txt` (a `fast`-labelled `add_test` running the oracle's self-test —
  this is an instrument, not a model target, so hand-registration is correct here)

**Interfaces:**
- Produces: `load(model_dir) -> Oracle`, `Oracle.generate(ids: list[int], max_new_tokens: int,
  ignore_eos: bool) -> (generated_ids, text)`, and `capture_opts() -> dict` for the capture script.

- [ ] **Step 1: Write the failing self-test** (`tools/test_cosmos_oracle.py`, stdlib `unittest`)

It builds a 1-layer synthetic checkpoint in a temp dir with weights chosen so the answer is
computable by hand: identity-ish attention (`to_q/to_k/to_v` = row-selectors), `up` = identity padded,
`down` = identity, gains = 1; then asserts the oracle's per-layer output reproduces a numpy
re-implementation written independently inside the test for 2 positions, plus:
RMSNorm against the closed form, `relu2` on a sign-changing vector, and that the RoPE table for
three equal position axes equals the 1-D table.

- [ ] **Step 2: Run and confirm failure**

```bash
python3 tools/test_cosmos_oracle.py
```

Expected: `ModuleNotFoundError: cosmos_oracle`.

- [ ] **Step 3: Implement** the oracle exactly as the spec §3 formula: mmap the two
`transformer/` shards, decode BF16 as `uint16 << 16` viewed as float32, fp32 math throughout,
greedy decode, `tokenizers`-free (ids come from the caller), and a `--selftest` mode that validates
the geometry it finds against the frozen constants and **fails loudly** on any tensor it does not
classify.

- [ ] **Step 4: Run the self-test and a real-weights smoke**

```bash
python3 tools/test_cosmos_oracle.py
python3 tools/cosmos_oracle.py --model ~/lsx_store/models/nvidia/Cosmos3-Edge \
    --prompt "The capital of France is" --max-new-tokens 4
```

Expected: self-test PASS; the smoke prints a continuation containing `Paris` (this is the first
semantic falsifier of the design — if it does not, stop and re-read §3 before touching the engine).

- [ ] **Step 5: Commit**

```bash
git add tools/cosmos_oracle.py tools/test_cosmos_oracle.py tests/CMakeLists.txt
git commit -m "feat: numpy source oracle for the Cosmos3-Edge text tower"
```

---

### Task 8: Real-weight SelfCheck (Paris ×3, bit-exact) — and the probe numbers

**Files:**
- Modify: `models/nvidia/Cosmos3-Edge.json` (measured `selfcheck_max_gen`, `selfcheck_bit_exact`,
  `selfcheck_frame_prompt`, `profiles.bf16` block once `built`)
- Regenerate `docs/MODELS.md`

- [ ] **Step 1: Convert the real checkpoint into the artifact store**

```bash
# artifact root layout: <root>/nvidia/Cosmos3-Edge/bf16/
python3 -c "import shutil,os; print(os.environ.get('LSX_ARTIFACT_ROOT','~/lsx_store/artifacts'))"
cmake --build --preset jetson-orin-release --target lsxforge
./build/jetson-orin-release/apps/lsxforge/bin/lsxforge --cosmos --codec-profile bf16 \
    --input ~/lsx_store/models/nvidia/Cosmos3-Edge \
    --output ~/lsx_store/artifacts/nvidia/Cosmos3-Edge/bf16
./build/jetson-orin-release/apps/lsxforge/bin/lsxforge --verify \
    --input ~/lsx_store/artifacts/nvidia/Cosmos3-Edge/bf16
```

Expected: `deferred` counts printed (gen_pathway 231, vision_encoder 479+, vae ~700+),
`--verify` clean, artifact tree ≈ 3.63 GiB + tokenizer.

- [ ] **Step 2: Run the SelfCheck target and read the probe**

```bash
ctest --test-dir build/jetson-orin-release -R test_cosmos_dense_selfcheck --output-on-failure
```

Expected: Paris top-1, 3 cycles, identical `logits_hash`. Record `top1_token`, `text`,
`logits_hash` and the cycle count; if the probe needs framing or a longer budget, change the
manifest hook **only** on that evidence and re-run to confirm the same verdict.

- [ ] **Step 3: Fill the profile block** with the artifact digest + bytes + codecs + gate results,
then regenerate:

```bash
python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .
```

Status `built` requires the digest (`sha256` of `artifact.fb`) — a row without one must stay
`not-built`.

- [ ] **Step 4: Commit**

```bash
git add models/nvidia/Cosmos3-Edge.json docs/MODELS.md
git commit -m "feat: cosmos-edge passes the Paris selfcheck on real bf16 weights"
```

---

### Task 9: MCP gate (tokenizer-only golden)

**Files:**
- Create: `tests/fixtures/mcp/cosmos-edge.json`
- Modify: `tests/CMakeLists.txt` (`lsx_add_parity_gate(NAME test_cosmos_dense_mcp_selfcheck
  MODEL cosmos-edge KIND mcp)`)

- [ ] **Step 1: Capture**

```bash
python3 tools/mcp_capture.py --model ~/lsx_store/models/nvidia/Cosmos3-Edge \
    --type cosmos-edge --out tests/fixtures/mcp/cosmos-edge.json
```

Expected: three framed prompts (tool_call / resource_read / error_response), each with `input_ids`;
no forward pass. If the template's `enable_thinking` default leaks a thought block into the framed
prompt, record the template kwarg in the golden's `framing` block rather than editing prompts.

- [ ] **Step 2: Run the gate**

```bash
cmake --preset jetson-orin-release --build --preset jetson-orin-release
ctest --test-dir build/jetson-orin-release -R test_cosmos_dense_mcp_selfcheck --output-on-failure
```

Expected: PASS (3/3).

- [ ] **Step 3: Commit**

```bash
git add tests/fixtures/mcp/cosmos-edge.json tests/CMakeLists.txt
git commit -m "feat: wire the MCP payload gate on cosmos-edge"
```

---

### Task 10: FSI / CODE / DET goldens from the oracle

**Files:**
- Create: `tools/cosmos_golden_capture.py`
- Create: `tests/fixtures/fsi/cosmos-edge.json`, `tests/fixtures/code/cosmos-edge.json`,
  `tests/fixtures/det/cosmos-edge.json`
- Modify: `tests/CMakeLists.txt` (three `lsx_add_parity_gate(NAME … MODEL cosmos-edge KIND …)`)

**Interfaces:**
- Consumes: `fsi_capture.load_prompts()`, `fsi_capture._frame_prompt`,
  `fsi_capture.extract`, `fsi_capture._select_channel` (shared framing/extraction, so this family
  cannot drift from the other 48), `cosmos_oracle.load/generate`.
- Produces: goldens with the same schema as every other family
  (`format: "logestix-<kind>-golden"`, `version: 1`, `model_type`, `source`, `runtime`, `prompts[]`
  with `id/kind/anchor/input_ids/max_new_tokens/expected/raw`).

- [ ] **Step 1: Write the capture script** — import the shared helpers, encode with
`transformers.AutoTokenizer` on the checkpoint's `text_tokenizer/`, run the oracle greedily, decode,
extract, and write the golden. A `--selftest` validates the prompt sets and the schema without
weights.

- [ ] **Step 2: Selftest, then capture**

```bash
python3 tools/cosmos_golden_capture.py --selftest
python3 tools/cosmos_golden_capture.py --model ~/lsx_store/models/nvidia/Cosmos3-Edge \
    --type cosmos-edge --kind fsi  --out tests/fixtures/fsi/cosmos-edge.json
python3 tools/cosmos_golden_capture.py --model ~/lsx_store/models/nvidia/Cosmos3-Edge \
    --type cosmos-edge --kind code --out tests/fixtures/code/cosmos-edge.json
python3 tools/cosmos_golden_capture.py --model ~/lsx_store/models/nvidia/Cosmos3-Edge \
    --type cosmos-edge --kind det  --out tests/fixtures/det/cosmos-edge.json
```

Expected: 3 prompts per gate, non-empty `expected` in every case. An empty extraction or a
parenthesis-imbalance is a capture defect: dump the raw stream (`--dump-raw`) and fix the framing or
the budget before committing the golden. **Never** hand-edit an `expected`.

- [ ] **Step 3: Run the three gates**

```bash
ctest --test-dir build/jetson-orin-release -R "test_cosmos_dense_(fsi|code|det)_selfcheck" --output-on-failure
```

Expected: 3/3 each. A borderline miss is not automatically a quantization problem on a bf16 body —
follow the parity-fix decision procedure and record the measured margin. If a gate cannot be green
here, it becomes `golden_debt` in the manifest **with the reason**, never a rewritten golden.

- [ ] **Step 4: Commit**

```bash
git add tools/cosmos_golden_capture.py tests/fixtures/{fsi,code,det}/cosmos-edge.json tests/CMakeLists.txt
git commit -m "feat: capture cosmos-edge FSI/CODE/DET goldens from the source oracle and wire the gates"
```

---

### Task 11: Perf row through the harness

**Files:**
- Modify: `tests/perf/perf_baselines.json`
- Modify: `tests/test_perf_baseline.cpp` (`TEST_CASE("perf baseline: cosmos-edge")`)
- Modify: `models/nvidia/Cosmos3-Edge.json` minimal (the perf stage target already exists)

- [ ] **Step 1: Add the `TEST_CASE` first** (three things are required, and
`test_perf_baseline_logic` machine-enforces the pairing), run it red, then seed the JSON **by
running the target**:

```bash
cmake --build --preset jetson-orin-release --target test_perf_baseline_cosmos_edge
ctest --test-dir build/jetson-orin-release -R test_perf_baseline_cosmos_edge --output-on-failure
```

Expected: the run prints the canonical 2048-token protocol numbers (t/s, `ttft_ms`, power samples)
on the 15 W profile; the row written is the one the harness captured, not a hand-computed value.

- [ ] **Step 2: Prove the pairing**

```bash
ctest --test-dir build/jetson-orin-release -R "test_perf_baseline_logic|test_perf_baseline_cosmos_edge" --output-on-failure
```

- [ ] **Step 3: Commit**

```bash
git add tests/perf/perf_baselines.json tests/test_perf_baseline.cpp
git commit -m "test: seed the cosmos-edge perf baseline on the Orin NX at 15 W"
```

---

### Task 12: Stage 9 report, matrix and open tasks

**Files:**
- Create: `docs/model-reports/2026-11-29-Cosmos3-Edge.md`
- Modify: `docs/model-reports/README.md`, `docs/SELFCHECK_MATRIX.md`, `docs/OPEN_TASKS.md`
  (+ `docs/open-tasks/live/models/cosmos3-edge.md` if an item is genuinely open)

- [ ] **Step 1: Run the whole scoped verification and record the exact output**

```bash
ctest --preset jetson-orin-release-fast
ctest --test-dir build/jetson-orin-release -R "cosmos" -j 1 --output-on-failure
```

Expected: guards green; this row's targets green (or SKIP/debt named). Record the ctest summary
verbatim in the report's evidence section, including what was **not** run.

- [ ] **Step 2: Write the report** — two parts, per the protocol: a publish-ready English post
(what was converted, on what hardware, what the checkpoint forced into the engine, checkpoint-level
traps found, measured numbers, what was not measured and why) and an evidence section (manifest row,
gate results, perf row, matrix row, open-task IDs). Every number must point at a gate file.

- [ ] **Step 3: Update the matrix and open tasks**, then regenerate the catalogue if the manifest
changed.

- [ ] **Step 4: Commit**

```bash
git add docs/model-reports docs/SELFCHECK_MATRIX.md docs/OPEN_TASKS.md docs/MODELS.md \
        docs/open-tasks models/nvidia/Cosmos3-Edge.json
git commit -m "docs: Cosmos3-Edge ingestion report, matrix row and open items"
```

---

## Self-Review Notes (already applied)

- **Spec coverage:** §1 towers → task 2 (`deferred`) + task 12 (scope statement); §1.1 geometry →
  task 1; §1.2 tokenizer → tasks 2, 6, 9; §1.3 feasibility → tasks 8, 11; §3 semantics → tasks 5, 7;
  §5.5 tool bridge → task 6; §5.6 gates → tasks 8-11; §5.7 oracle → task 7; §7 order → task order.
- **Type consistency:** `ConvertCosmosModel`, `CosmosDenseModel`, `cosmos_oracle.load/generate`,
  `LSX_SELFCHECK_MODEL="cosmos-edge"`, `lsx_add_parity_gate(MODEL cosmos-edge)` are spelled
  identically wherever they appear.
- **Review Focus** items 1-2 land in task 2, item 3 in tasks 2 and 4, item 4 in task 6, item 5 in
  tasks 4 and 5.

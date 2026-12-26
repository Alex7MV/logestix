# Nibbling NVFP4 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Subagent-driven development is forbidden by this repository's AGENTS.md.

**Goal:** Adapt `baselabs/nibbling` as a text-only `inkling`-family model with an `nvfp4` artifact whose routed experts are all NVFP4 and whose resident dense projections carry NVFP4 base + residual planes.

**Architecture:** Reuse the verified Inkling-2-Small loader/kernels/generation pipeline. Add a Nibbling identity, an options-driven converter path for the per-expert checkpoint layout, optional resident NVFP4 base/residual members in the shared Inkling weight structures, and a Nibbling model/tool codec. The existing Inkling-2-Small path must stay behaviorally unchanged.

**Tech Stack:** C++20, CUDA 13.5, CMake presets, Catch2, Arrow 27, simdjson, `lsx_nvfp4`, neutral `ExpertStore`.

**Spec:** `docs/superpowers/specs/2026-12-26-nibbling-nvfp4-design.md`

## Global Constraints

- Work only on branch `feat/baselabs-nibbling-nvfp4`; do not touch other models.
- Temp/scratch is `/mnt/fast_storage/tmp` (`TMPDIR=/mnt/fast_storage/tmp` for every test/conversion command).
- CUDA docs are `/home/alexmv2025/projects/cuda/docs`; do not change NVFP4 codec semantics.
- Profile is `nvfp4` only. Routed expert layers 40–47 are converted from MXFP8 to NVFP4.
- Resident dense projections (`wq`, `wk`, `wv`, `wo`, `wr`, `attn_gate`, full-layer `k_sconv.weight_proj`, `v_sconv.weight_proj`) get NVFP4 base + residual; embed/unembed/norms/router/AttnRes/rel/clip/conv tensors stay unquantized.
- TDD: write the failing test, run it red, implement the minimum, run it green. No production code before its test.
- Converter tests use synthetic checkpoints only, label `convert`, bounded TIMEOUT ≤600 s, `LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1`.
- Logging is spdlog/`lsxcommon::log`; `absl::StrFormat` is printf-style; no absl containers in `.cu`-reachable headers.
- One GPU workload at a time. Build with `-j 160`; tests that need the GPU run `-j 1`.
- Commits only on explicit operator request; otherwise leave the branch changes uncommitted.

## Review Focus

1. **`w3` has no `amax`:** Nibbling's `w3` must use `w1.amax / 2688`; a zero/default scale silently destroys the up projection. Pinned in Task 3.
2. **Residual must be a real second plane, not a copy:** every selected dense projection needs `<name>` and `<name>.res` with the same shape, and excluded tensors need neither. Pinned in Tasks 3 and 5.
3. **MXFP8→NVFP4 must apply UE8M0 per-32 scales:** layers 40–47 must not pass E4M3 bytes off as NVFP4 or use exponent 1.0. Pinned in Tasks 3 and 5.
4. **Identity/log-scaling is not Inkling-2-Small:** `model_type=nibbling`, `source_model_type=inkling2_mm_model`, `log_scaling_n_floor=8192` must survive convert → index → Load. Pinned in Tasks 1, 3, 5 and 7.
5. **Nibbling's chat template differs from Inkling-2-Small:** tool-call header names, tool-result name resolution, tool-choice instructions and JSON float spelling must match Nibbling's own `chat_template.jinja`. Pinned in Task 6.

---

### Task 0: Scratch and baseline verification

**Files:**
- Create: `/mnt/fast_storage/tmp/nibbling/` (scratch only, not in git)

**Interfaces:**
- Produces: a known-good baseline build and a scratch directory for synthetic fixtures.

- [ ] **Step 1: Confirm branch, source and artifact roots**

Run:
```bash
git status --short --branch
test -f /mnt/fast_storage/lsx_model/baselabs/nibbling/config.json
test -d /mnt/fast_storage/lsx_artifact
mkdir -p /mnt/fast_storage/tmp/nibbling
```
Expected: branch `feat/baselabs-nibbling-nvfp4`; both `test` commands exit 0.

- [ ] **Step 2: Configure and build the existing tree**

Run:
```bash
cmake --preset linux-debug
cmake --build --preset linux-debug -j 160
```
Expected: configure and build succeed.

- [ ] **Step 3: Run the fast baseline**

Run:
```bash
TMPDIR=/mnt/fast_storage/tmp ctest --preset linux-debug -j 24
```
Expected: all fast tests pass. Record any pre-existing failure by name before changing code.

### Task 1: Nibbling frozen passport and naming vocabulary

**Files:**
- Create: `libs/lsxcommon/src/inkling_moe_nibbling_constants.h`
- Create: `tests/test_inkling_moe_nibbling_constants.cpp`
- Modify: `tests/test_code_naming_guard.cpp` (add `nibbling` to `var` and a naming case)
- Modify: `tests/CMakeLists.txt` (build the constants test)

**Interfaces:**
- Produces: `lsxcommon::inkling::nibbling::frozen::{kModelType, kFormatTag, kSourceModelType, kLogScaleFloor, ...}` used by Tasks 3, 5 and 7.

- [ ] **Step 1: Write the failing constants test**

```cpp
#include <catch2/catch_test_macros.hpp>
#include <string>
#include "../libs/lsxcommon/src/inkling_moe_nibbling_constants.h"

using namespace lsxcommon::inkling::nibbling::frozen;

TEST_CASE("nibbling passport identity and semantic delta", "[nibbling][constants]") {
    CHECK(std::string(kModelType) == "nibbling");
    CHECK(std::string(kFormatTag) == "logestix-nibbling-nvfp4");
    CHECK(std::string(kSourceModelType) == "inkling2_mm_model");
    CHECK(kTokenizerKind == 2);
    CHECK(kLogScaleFloor == 8192);
    CHECK(kLogScaleAlpha == 0.1);
}

TEST_CASE("nibbling passport keeps the Inkling-2 tower geometry", "[nibbling][constants]") {
    CHECK(kHidden == 4608);
    CHECK(kLayers == 48);
    CHECK(kHeads == 48);
    CHECK(kKvHeads == 8);
    CHECK(kHeadDim == 128);
    CHECK(kExperts == 384);
    CHECK(kTopK == 8);
    CHECK(kMoeIntermediate == 2304);
    CHECK(kFullLayers == std::array<int, 8>{5, 11, 17, 23, 29, 35, 41, 47});
    CHECK(kEosId == 200006);
    CHECK(kStopIdAlt == 199999);
    CHECK(kMarkerInvokeJson == 200049);
}
```

- [ ] **Step 2: Add the test target and run it red**

Add to `tests/CMakeLists.txt` near the Inkling targets:
```cmake
add_executable(test_inkling_moe_nibbling_constants test_inkling_moe_nibbling_constants.cpp)
target_link_libraries(test_inkling_moe_nibbling_constants PRIVATE lsxcommon Catch2::Catch2WithMain)
```

Run:
```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_constants -j 160
```
Expected: compile fails because `inkling_moe_nibbling_constants.h` does not exist.

- [ ] **Step 3: Create the passport**

Create `libs/lsxcommon/src/inkling_moe_nibbling_constants.h` in namespace `lsxcommon::inkling::nibbling::frozen`. Copy the Inkling-2 geometry values, with exactly these identity/semantic values:

```cpp
inline constexpr char kModelType[] = "nibbling";
inline constexpr char kFormatTag[] = "logestix-nibbling-nvfp4";
inline constexpr char kSourceModelType[] = "inkling2_mm_model";
inline constexpr int kTokenizerKind = 2;
inline constexpr int kLogScaleFloor = 8192;
```

Keep `kNovfp4ExpertLayerCount = 40` and `kMxfp8ExpertLayerCount = 8` as **source** codec facts, even though the Nibbling artifact is all NVFP4. Add `kVerificationKind = VerificationKind::kGenerativeLlm` like the parent passport.

- [ ] **Step 4: Add the naming vocabulary and run green**

In `tests/test_code_naming_guard.cpp`, add `nibbling` to `var` and add:
```cpp
TEST_CASE("naming guard accepts inkling_moe_nibbling_* stems", "[naming][guard]") {
    auto m = [](const std::string &s) { return std::regex_match(s, SchemeRegex()); };
    CHECK(m("inkling_moe_nibbling_constants"));
    CHECK(m("inkling_moe_nibbling_convert"));
    CHECK(m("inkling_moe_nibbling_load"));
    CHECK(m("inkling_moe_nibbling_model"));
    CHECK(m("inkling_moe_nibbling_tool_format"));
}
```

Run:
```bash
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_constants test_code_naming_guard -j 160
TMPDIR=/mnt/fast_storage/tmp build/linux-debug/tests/test_inkling_moe_nibbling_constants
TMPDIR=/mnt/fast_storage/tmp build/linux-debug/tests/test_code_naming_guard
```
Expected: both pass.

### Task 2: Nibbling synthetic fixture and converter test

**Files:**
- Create: `tests/test_inkling_moe_nibbling_fixture.h`
- Create: `tests/test_inkling_moe_nibbling_convert.cpp`
- Modify: `tests/CMakeLists.txt` (converter test target)

**Interfaces:**
- Consumes: `inklingtest` synthetic geometry primitives and `test_synth_checkpoint.h`.
- Produces: `nibblingtest::WriteCheckpoint(dir)` and the converter expectations used by Tasks 3 and 5.

- [ ] **Step 1: Write the Nibbling synthetic fixture**

Create `tests/test_inkling_moe_nibbling_fixture.h` with the same small geometry as `inklingtest` (6 layers, 4 experts, hidden 64, one full layer at 5, 4 NVFP4 source layers + 2 MXFP8 source layers), but write Nibbling's **per-expert** names:

- NVFP4 source layers 0–3:
  - `model.llm.layers.L.mlp.experts.E.w1.weight` U8 `[I,H/2]`
  - `...w1.scale` F8_E4M3 `[I,H/16]`, `...w1.amax` F32 `[1]`
  - `...w3.weight` U8 `[I,H/2]`, `...w3.scale` F8_E4M3 `[I,H/16]` (no `w3.amax`)
  - `...w2.weight` U8 `[H,I/2]`, `...w2.scale` F8_E4M3 `[H,I/16]`, `...w2.amax` F32 `[1]`
  - `model.llm.layers.L.mlp.experts.w13.outer_scale_denominator` F32 `[1]` = 2688
  - `model.llm.layers.L.mlp.experts.w2.outer_scale_denominator` F32 `[1]` = 2688
- MXFP8 source layers 4–5:
  - `...w1.weight` / `...w3.weight` F8_E4M3 `[I,H]`, scales U8 `[I,H/32]`
  - `...w2.weight` F8_E4M3 `[H,I]`, scales U8 `[H,I/32]`
  - `...w1.amax`, `...w2.amax` F32 `[1]`
- All non-expert tensors exactly as `inklingtest::MakeLayerTensors`, plus globals, AttnRes queries and two vision tensors.
- `config.json` must contain `"model_type": "inkling2_mm_model"`, `log_scaling_n_floor: 8192`, `n_layers_per_attnres_block` (Nibbling's spelling, without the underscore in `attnres`) and the full geometry.
- `hf_quant_config.json` must list fused `w13_weight`/`w2_weight` names for layers 0–3 as `nvfp4` and 4–5 as `mxfp8`, matching the real release's config/disk mismatch.
- `tiktoken/tokenizer.model` may be absent under `LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1`; the converter records `tokenizer: "fixture"`.

- [ ] **Step 2: Write the failing converter test**

```cpp
TEST_CASE("nibbling synthetic convert emits nvfp4 base+residual and all-nvfp4 experts",
          "[nibbling][convert]") {
    REQUIRE(std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY") != nullptr);
    const fs::path in = fs::temp_directory_path() / "nibbling_synth_in";
    const fs::path out = fs::temp_directory_path() / "nibbling_synth_out";
    fs::remove_all(in); fs::remove_all(out); fs::create_directories(in);
    nibblingtest::WriteCheckpoint(in);

    auto st = lsxcommon::inkling::ConvertNibblingModel(in.string(), out.string());
    if (!st.ok()) FAIL(st.ToString());

    // Identity and the semantic delta survive into the index.
    auto doc = ReadJson(out / "model.index.json");
    CHECK(String(doc, "model") == "Nibbling");
    CHECK(String(doc, "source_model_type") == "inkling2_mm_model");
    CHECK(Int(doc, "log_scaling_n_floor") == 8192);
    CHECK(Bool(doc, "residual"));

    // Every dense projection has base + residual; excluded tensors have neither.
    auto nv = LoadDenseNvfp4BatchViews(out / "pinned" / "layer_0_nvfp4.arrow");
    REQUIRE(nv.ok());
    for (const char *base : {"attn.wq_du.weight", "attn.wk_dv.weight",
                             "attn.wv_dv.weight", "attn.wo_ud.weight",
                             "attn.wr_du.weight", "attn.gate_attn.weight"}) {
        CHECK(FindNvfp4(nv, base) != nullptr);
        CHECK(FindNvfp4(nv, std::string(base) + ".res") != nullptr);
    }
    CHECK(FindNvfp4(nv, "mlp.gate.weight") == nullptr);
    CHECK(FindNvfp4(nv, "mlp.gate.weight.res") == nullptr);
    CHECK(FindNvfp4(nv, "attn.q_l2_clip.scale") == nullptr);

    // The residual is a real second plane, not a copy: decode base and
    // base+residual and require the latter to reconstruct the BF16 source
    // at least 2x better on wq.
    auto raw = ReadTensor(...);
    auto base = FindNvfp4(nv, "model.llm.layers.0.attn.wq_du.weight");
    auto res  = FindNvfp4(nv, "model.llm.layers.0.attn.wq_du.weight.res");
    REQUIRE(base != nullptr); REQUIRE(res != nullptr);
    CHECK(base->packed != res->packed);
    CHECK(ReconstructionRelL2(raw, *base, *res) * 2.0 <
          ReconstructionRelL2(raw, *base));

    // w3 has no amax: it inherits w1's global scale, and it is not zero.
    auto expert = ReadExpert(out / "experts" / "layer_0" / "exp_0.arrow");
    CHECK(expert.w3_global_scale == expert.w1_global_scale);
    CHECK(expert.w3_global_scale > 0.0f);

    // Layers 4–5 were MXFP8 in the source but are NVFP4 in the artifact.
    for (int layer : {4, 5}) {
        auto pe = ReadExpert(out / "experts" / ("layer_" + std::to_string(layer)) / "exp_0.arrow");
        CHECK(pe.dtype == "NVFP4");
        CHECK(pe.w1_packed.size() == size_t(kMoeInter) * kHidden / 2);
        CHECK(pe.w1_scales.size() == size_t(kMoeInter) * (kHidden / 16));
    }
}
```

Use the canonical `nvfp4_scale.h` decode helpers in the test, not a local E4M3 table. The fixture's source values must be non-degenerate so base-only and base+residual differ.

- [ ] **Step 3: Add the test target and run red**

```cmake
add_executable(test_inkling_moe_nibbling_convert test_inkling_moe_nibbling_convert.cpp)
target_include_directories(test_inkling_moe_nibbling_convert PRIVATE
    ${PROJECT_SOURCE_DIR}/libs/lsxcommon/src)
target_link_libraries(test_inkling_moe_nibbling_convert PRIVATE lsxcommon
    simdjson::simdjson Catch2::Catch2WithMain)
```

Run:
```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_convert -j 160
```
Expected: compile fails because `ConvertNibblingModel` and the fixture do not exist.

### Task 3: Converter implementation — per-expert source, all-NVFP4 experts, residual dense

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/inkling_moe_convert.h`
- Modify: `libs/lsxcommon/src/inkling_moe_convert.cpp`

**Interfaces:**
- Consumes: `nibblingtest::WriteCheckpoint`, `gpu::quantize_tensor_gpu`, `gpu::quantize_residual_tensor_gpu`, `gpu::DequantMxfp8ToBf16Gpu` (or direct E8M0-scaled `quantize_tensor_gpu`).
- Produces:
  - `arrow::Status ConvertNibblingModel(const std::string &, const std::string &)`
  - `bool NibblingDenseTensorIsNvfp4(InklingTensorKind)`
  - `ParsedInklingTensor::{kind, layer, expert, component}` for per-expert names.

- [ ] **Step 1: Extend the public converter interface**

Add:
```cpp
struct InklingConvertOptions {
    bool per_expert_source = false;
    bool dense_nvfp4 = false;
    bool dense_residual = false;
    bool requantize_mxfp8_experts = false;
    std::string model_card = "Inkling-2-Small";
    bool residual_index = false;
};
arrow::Status ConvertInklingModelImpl(const std::string &input_dir,
                                      const std::string &output_root,
                                      const InklingConvertOptions &opts);
arrow::Status ConvertNibblingModel(const std::string &input_dir,
                                  const std::string &output_root);
bool NibblingDenseTensorIsNvfp4(InklingTensorKind kind);
```

`ConvertInklingModel` delegates to `ConvertInklingModelImpl(input, output, {})`, preserving current behavior. `ConvertNibblingModel` uses:
```cpp
{.per_expert_source = true, .dense_nvfp4 = true, .dense_residual = true,
 .requantize_mxfp8_experts = true, .model_card = "Nibbling",
 .residual_index = true}
```

- [ ] **Step 2: Implement classification and inventory for per-expert names**

Add `expert` and `component` to `ParsedInklingTensor` (default `-1`). Parse `mlp.experts.<E>.<leaf>`:

| leaf | kind | component |
|---|---|---|
| `w1.weight`, `w3.weight` | `ExpertW13` | 0, 1 |
| `w2.weight` | `ExpertW2` | 2 |
| `w1.scale`, `w3.scale` | `ExpertW13Scale` | 0, 1 |
| `w2.scale` | `ExpertW2Scale` | 2 |
| `w1.amax` | `ExpertW13Amax` | 0 |
| `w2.amax` | `ExpertW2Amax` | 2 |
| `w13.outer_scale_denominator` | `ExpertW13Denom` | -1 |
| `w2.outer_scale_denominator` | `ExpertW2Denom` | -1 |

Also add exact table entries for `mlp.experts.w13.outer_scale_denominator` and `mlp.experts.w2.outer_scale_denominator` (the non-fused Nibbling spellings). `ParseInklingConfig` must accept both `n_layers_per_attn_res_block` (Inkling-2-Small) and `n_layers_per_attnres_block` (Nibbling); otherwise the Nibbling frozen geometry check sees a zero AttnRes block.

For `opts.per_expert_source`, the codec cross-check must require all three projections for every expert and compare each observed dtype against `top.expert_nvfp4[l]`. For the default path, keep the existing fused checks unchanged.

- [ ] **Step 3: Implement dense base+residual emission**

`NibblingDenseTensorIsNvfp4` returns true only for `Wq`, `Wk`, `Wv`, `Wo`, `Wr`, `AttnGate`, `KSConvProj`, `VSConvProj`.

In the dense/raw loop:
- if `opts.dense_nvfp4 && NibblingDenseTensorIsNvfp4(p.kind)`, quantize the source to `DenseNvfp4Record base` with `QuantizeSlice`, then, when `opts.dense_residual`, create `DenseNvfp4Record res` named `out_name + ".res"` with `gpu::quantize_residual_tensor_gpu(data, numel, dtype, shape, base.packed, base.scales, base.global_scale, ...)`;
- push both into `nvfp4_by_layer[p.layer]`;
- otherwise keep the existing raw path.

- [ ] **Step 4: Implement per-expert NVFP4 and MXFP8→NVFP4 expert emission**

For `opts.per_expert_source`:
- read `w1`, `w3`, `w2` for each expert;
- NVFP4 source layers: copy packed bytes/scales, set `w1_global_scale = w1.amax/denom`, `w3_global_scale = w1.amax/denom`, `w2_global_scale = w2.amax/denom`, and `pe.dtype = "NVFP4"`;
- MXFP8 source layers with `opts.requantize_mxfp8_experts`: call `quantize_tensor_gpu` on each E4M3 tensor with its UE8M0 scale tensor (`dtype="F8_E4M3"`, `e8m0_scale_shape = {rows, cols/32}`), producing packed/scales/global scale; set `pe.dtype = "NVFP4"`;
- keep the fused-source path for `ConvertInklingModel` unchanged.

- [ ] **Step 5: Write Nibbling index and VRAM policy**

Use `opts.model_card` for the `model` key. When `opts.residual_index`, write `"residual": true`. Set `policy.is_nvfp4` and `policy.has_residual` from `NibblingDenseTensorIsNvfp4` for the Nibbling options; leave the default policy unchanged for Inkling-2-Small.

- [ ] **Step 6: Run the converter test green**

Run:
```bash
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_convert -j 160
TMPDIR=/mnt/fast_storage/tmp build/linux-debug/tests/test_inkling_moe_nibbling_convert
```
Expected: PASS, including base+residual reconstruction and all-NVFP4 expert assertions.

- [ ] **Step 7: Re-run the existing Inkling converter test**

Run:
```bash
cmake --build --preset linux-debug --target test_inkling_moe_convert -j 160
TMPDIR=/mnt/fast_storage/tmp build/linux-debug/tests/test_inkling_moe_convert
```
Expected: PASS (the default path is unchanged).

### Task 4: Loader test for resident NVFP4 base+residual

**Files:**
- Create: `tests/test_inkling_moe_nibbling_loader.cpp`
- Modify: `tests/CMakeLists.txt` (loader test target)

**Interfaces:**
- Consumes: `ConvertNibblingModel`, `LoadInklingTopology`, `LoadInklingPinnedWeights`, `NibblingTopologyMatchesFrozen` (Task 5).
- Produces: the loader assertions used by Task 5.

- [ ] **Step 1: Write the failing loader test**

```cpp
TEST_CASE("nibbling loader uploads both resident NVFP4 planes", "[nibbling][load]") {
    REQUIRE(std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY") != nullptr);
    const fs::path in = fs::temp_directory_path() / "nibbling_load_in";
    const fs::path out = fs::temp_directory_path() / "nibbling_load_out";
    fs::remove_all(in); fs::remove_all(out); fs::create_directories(in);
    nibblingtest::WriteCheckpoint(in);
    REQUIRE(lsxcommon::inkling::ConvertNibblingModel(in.string(), out.string()).ok());

    InklingTopology top;
    REQUIRE(LoadInklingTopology(out.string(), top).ok());
    CHECK(top.source_model_type == "inkling2_mm_model");
    CHECK(top.log_scaling_n_floor == 8192);
    CHECK(NibblingTopologyMatchesFrozen(top));

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    InklingPinnedWeights pw;
    pw.top = top;
    REQUIRE(LoadInklingPinnedWeights(out.string(), pw, stream));
    REQUIRE(pw.layers.size() == size_t(kLayers));
    for (int l = 0; l < kLayers; ++l) {
        const auto &lw = pw.layers[size_t(l)];
        CHECK(lw.wq_nvfp4.d_packed != nullptr);
        CHECK(lw.wq_res.d_packed != nullptr);
        CHECK(lw.wq.d == nullptr);
        CHECK(lw.wq_nvfp4.rows == kQDim);
        CHECK(lw.wq_nvfp4.cols == kHidden);
        CHECK(lw.wq_res.rows == lw.wq_nvfp4.rows);
        CHECK(lw.wq_res.cols == lw.wq_nvfp4.cols);
        CHECK(lw.wo_nvfp4.d_packed != nullptr);
        CHECK(lw.wo_res.d_packed != nullptr);
        CHECK(lw.attn_gate_nvfp4.d_packed != nullptr);
        CHECK(lw.attn_gate_res.d_packed != nullptr);
        if (lw.full) {
            CHECK(lw.ksconv_proj_nvfp4.d_packed != nullptr);
            CHECK(lw.ksconv_proj_res.d_packed != nullptr);
            CHECK(lw.vsconv_proj_nvfp4.d_packed != nullptr);
            CHECK(lw.vsconv_proj_res.d_packed != nullptr);
        }
    }
    const void *base_ptr = pw.layers[0].wq_nvfp4.d_packed;
    const void *res_ptr = pw.layers[0].wq_res.d_packed;
    FreeInklingPinnedWeights(pw);
    CHECK(pw.layers.empty());
    CHECK(pw.resident_bytes == 0);
    cudaPointerAttributes attr{};
    CHECK(cudaPointerGetAttributes(&attr, base_ptr) == cudaErrorInvalidValue);
    CHECK(cudaPointerGetAttributes(&attr, res_ptr) == cudaErrorInvalidValue);
    (void)cudaGetLastError();  // clear the expected invalid-pointer error
    cudaStreamDestroy(stream);
}

TEST_CASE("nibbling loader rejects a small-log-floor passport mismatch", "[nibbling][load]") {
    InklingTopology top;
    // Fill a legal synthetic Nibbling topology, then change the one semantic
    // constant that distinguishes it from Inkling-2-Small.
    top = NibblingSyntheticTopology();
    top.log_scaling_n_floor = 128000;
    CHECK_FALSE(NibblingTopologyMatchesFrozen(top));
}
```

Define `NibblingSyntheticTopology()` in the loader test to fill every geometry field from `nibbling::frozen`, with `source_model_type = "inkling2_mm_model"` and `log_scaling_n_floor = 8192`, so the only reason the mismatch case can fail is the changed floor.

- [ ] **Step 2: Add the target and run red**

```cmake
add_executable(test_inkling_moe_nibbling_loader test_inkling_moe_nibbling_loader.cpp)
target_include_directories(test_inkling_moe_nibbling_loader PRIVATE
    ${PROJECT_SOURCE_DIR}/libs/lsxcommon/src)
target_link_libraries(test_inkling_moe_nibbling_loader PRIVATE lsxcommon
    simdjson::simdjson Catch2::Catch2WithMain)
```

Run:
```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_loader -j 160
```
Expected: compile fails because the NVFP4 members and `NibblingTopologyMatchesFrozen` do not exist.

### Task 5: Loader implementation and NVFP4 expert verification

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/inkling_moe_load.h`
- Modify: `libs/lsxcommon/src/inkling_moe_load.cpp`

**Interfaces:**
- Consumes: `LoadDenseNvfp4BatchViews`, `fastload::UploadNvfp4Weight`, `PinnedStagingRing`.
- Produces:
  - `bool NibblingTopologyMatchesFrozen(const InklingTopology &top)`
  - `InklingLayerWeights::{wq,wk,wv,wo,wr,attn_gate,ksconv_proj,vsconv_proj}_nvfp4`
  - matching `..._res` members.

- [ ] **Step 1: Add optional NVFP4 members**

In `InklingLayerWeights`, add:
```cpp
lsx_nvfp4::LsxNvfp4Weight wq_nvfp4, wk_nvfp4, wv_nvfp4, wo_nvfp4;
lsx_nvfp4::LsxNvfp4Weight wr_nvfp4, attn_gate_nvfp4;
lsx_nvfp4::LsxNvfp4Weight ksconv_proj_nvfp4, vsconv_proj_nvfp4;
lsx_nvfp4::LsxNvfp4Weight wq_res, wk_res, wv_res, wo_res, wr_res, attn_gate_res;
lsx_nvfp4::LsxNvfp4Weight ksconv_proj_res, vsconv_proj_res;
```

- [ ] **Step 2: Add the Nibbling passport check**

Implement in `inkling_moe_load.cpp`:
```cpp
bool NibblingTopologyMatchesFrozen(const InklingTopology &top)
{
    // Semantic identity is checked even under the synthetic-geometry escape:
    // the synthetic fixture must still be a Nibbling fixture.
    if (top.source_model_type != nibbling::frozen::kSourceModelType) return false;
    if (top.log_scaling_n_floor != nibbling::frozen::kLogScaleFloor) return false;
    if (SyntheticGeometryAllowed()) return true;
    return InklingTopologyMatchesFrozen(top);
}
```

- [ ] **Step 3: Load the dense NVFP4 plane when present**

In `LoadInklingPinnedWeights`, for each layer:
- if `pinned/layer_<l>_nvfp4.arrow` exists, load `DenseNvfp4BatchViews nv`;
- for each of the eight projections, if `FindNvfp4Suffix(nv, "<name>")` exists, upload it into `<name>_nvfp4`; if `<name>.res` exists, upload it into `<name>_res`; do not populate the FP16 member;
- otherwise keep the existing `RequireDenseF16` path;
- use `fastload::UploadNvfp4Weight` with a `PinnedStagingRing` and the `resident` byte counter;
- ensure `FreeInklingPinnedWeights` calls `.Free()` on every base and residual member and resets them.

- [ ] **Step 4: Run loader tests green**

Run:
```bash
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_loader test_inkling_moe_loader -j 160
TMPDIR=/mnt/fast_storage/tmp build/linux-debug/tests/test_inkling_moe_nibbling_loader
TMPDIR=/mnt/fast_storage/tmp build/linux-debug/tests/test_inkling_moe_loader
```
Expected: both pass; the old Inkling loader still uses FP16 dense.

### Task 6: Nibbling native tool/chat codec

**Files:**
- Create: `libs/lsxcommon/include/lsxcommon/inkling_moe_nibbling_tool_format.h`
- Create: `libs/lsxcommon/src/inkling_moe_nibbling_tool_format.cpp`
- Create: `tests/test_inkling_moe_nibbling_tool_framing.cpp`
- Create: `tests/data/synthetic_nibbling_tok.json` (copy of the Inkling synthetic tokenizer with the same added markers)
- Modify: `tests/test_code_naming_guard.cpp` (`AllowedCommon("inkling_moe_nibbling_tool_format")`)
- Modify: `tests/CMakeLists.txt` (tool framing target)

**Interfaces:**
- Consumes: `InklingSegment`, `AppendSegmentIds`, `tools::` JSON helpers, the Nibbling `chat_template.jinja`.
- Produces:
  - `bool RenderNibblingConversation(const ChatConversation &, std::vector<InklingSegment> &)`
  - `std::string NibblingSegmentsText(...)`
  - `std::size_t ParseNibblingToolCalls(std::string_view, std::vector<ToolCall> &)`
  - `bool AppendNibblingIds(...)`, `int32_t NibblingMarkerId(...)`

- [ ] **Step 1: Write the failing framing tests**

Use literal expected strings from Nibbling's template. Cover:

1. tool declaration first, with keys sorted (`description`, `name`, `parameters`, `type`) and compact JSON;
2. effort line before the first non-system message;
3. user/assistant text frames;
4. assistant tool call: `<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>` then `<|content_model_end_sampling|>`;
5. tool result with `tool_call_id` resolves the prior call's name into `<|message_tool|>get_weather<|content_text|>...`;
6. `tool_choice="required"` appends `Call at least one of the provided functions in your next response.` to the first system/effort block;
7. JSON floats: `0.00001` stays decimal, `1e-6` has no leading zero, and argument object keys are top-level sorted while nested order is preserved;
8. marker text inside user content stays a text segment, not a control id;
9. parse native payloads and round-trip marker ids through `synthetic_nibbling_tok.json`.

- [ ] **Step 2: Add the target and run red**

```cmake
add_executable(test_inkling_moe_nibbling_tool_framing test_inkling_moe_nibbling_tool_framing.cpp)
target_include_directories(test_inkling_moe_nibbling_tool_framing PRIVATE
    "${PROJECT_SOURCE_DIR}/libs/lsxcommon/src")
target_compile_definitions(test_inkling_moe_nibbling_tool_framing PRIVATE
    TOKENIZER_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
target_link_libraries(test_inkling_moe_nibbling_tool_framing PRIVATE lsxcommon
    arrow_shared Catch2::Catch2WithMain)
```

Run:
```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_tool_framing -j 160
```
Expected: compile fails because the Nibbling codec does not exist.

- [ ] **Step 3: Implement the Nibbling codec**

Transcribe `chat_template.jinja` semantics:
- `developer` maps to `system`;
- tool declarations use a sorted-key compact serializer (sort all object keys recursively for declarations; sort only top-level keys for call arguments);
- implement Jinja's float spelling (`1e-05` → `0.00001`, exponent leading zeros removed, declaration vs argument exponent-sign rule);
- resolve a nameless tool result's header name from the latest earlier call id;
- emit `Thinking effort level: 0.9` before the first non-system turn;
- support `tool_choice` `none`/`required`/named and `parallel_tool_calls=false` instructions;
- inject control markers as ids via `arrow_tokenizer_lookup`, BPE-encode free text only;
- parse native invoke payloads from decoded text, with generic `tools::ParseToolCallsText` fallback when markers are absent.

- [ ] **Step 4: Run green**

Run:
```bash
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_tool_framing test_code_naming_guard -j 160
TMPDIR=/mnt/fast_storage/tmp build/linux-debug/tests/test_inkling_moe_nibbling_tool_framing
TMPDIR=/mnt/fast_storage/tmp build/linux-debug/tests/test_code_naming_guard
```
Expected: PASS.

### Task 7: Nibbling model class and lifecycle contract

**Files:**
- Create: `libs/lsxcommon/src/inkling_moe_nibbling_model.h`
- Create: `libs/lsxcommon/src/inkling_moe_nibbling_model.cpp`
- Modify: `libs/lsxcommon/CMakeLists.txt` (add the model TU)
- Create: `tests/test_inkling_moe_nibbling_model.cpp`
- Modify: `tests/CMakeLists.txt` (model test target)
- Modify: `tests/test_model_independence_guard.cpp` (fast-math consumer)

**Interfaces:**
- Consumes: `InklingMoeNibblingModel`, `ConvertNibblingModel`, `NibblingTopologyMatchesFrozen`, `RunInklingGeneration`, Nibbling tool codec.
- Produces: `InklingMoeNibblingModel::kType == "nibbling"` and a synthetic end-to-end model test.

- [ ] **Step 1: Write the failing model test**

Adapt `test_inkling_moe_model.cpp` to Nibbling:
- register `InklingMoeNibblingModel` once;
- `EnsureSyntheticModel()` calls `ConvertNibblingModel`;
- `cfg.model_type = InklingMoeNibblingModel::kType`;
- assert `model->Type() == "nibbling"`, `Load()`, `ResidentWeightBytes() > 0`, `top.log_scaling_n_floor == 8192`;
- keep determinism, different-prompt, streaming and pre-set-abort cases;
- assert `weight_resident_bytes > 0` and that the resident plane includes both NVFP4 planes (the loader test already proves the exact members).

- [ ] **Step 2: Add the model TU to the build and run red**

Add `src/inkling_moe_nibbling_model.cpp` to `libs/lsxcommon/CMakeLists.txt` next to `inkling_moe_model.cpp`. Add the test target with `TOKENIZER_TEST_DATA_DIR` and the synthetic env.

Run:
```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_model -j 160
```
Expected: compile fails because the model class does not exist.

- [ ] **Step 3: Implement the model class**

Mirror `InklingMoeModel` with these differences:
- `static const std::string kType = "nibbling"`;
- `Load()` uses `NibblingTopologyMatchesFrozen(top_)` and logs `[nibbling]`;
- `SelfCheckGenerative` sets `opts.frame_prompt = false` (the shared driver already framed the probe via `selfcheck_frame_prompt=true`; framing again would double-frame it), `min_tokens = 2`, `answer_window = 8`;
- `BuildPromptInputIds` / `BuildConversationInputIds` use `RenderNibblingConversation` and `AppendNibblingIds`;
- `ParseToolCalls` uses the Nibbling marker scan and `ParseNibblingToolCalls`;
- keep `LsxFastMathScope(EffectiveFastMathMode(cfg_))`, `RunUnderResidencyLock`, `GenerationStream` with per-token `Emit`, `req.abort_flag`, `AcquirePermanentWeights`, `TeardownContext()`, `output_text`, `weight_resident_bytes`;
- error strings identify `nibbling`, not `inkling-2-small`.

Add `"inkling_moe_nibbling_model.cpp"` to the fast-math `consumers` list in `test_model_independence_guard.cpp`.

- [ ] **Step 4: Run model and independence tests green**

Run:
```bash
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_model test_model_independence_guard -j 160
TMPDIR=/mnt/fast_storage/tmp LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1 build/linux-debug/tests/test_inkling_moe_nibbling_model
TMPDIR=/mnt/fast_storage/tmp build/linux-debug/tests/test_model_independence_guard
```
Expected: PASS.

### Task 8: Projection dispatch with residual accumulation

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/inkling_moe_inference_pipeline.h`
- Modify: `libs/lsxcommon/src/inkling_moe_inference_pipeline.cu`
- Create: `tests/test_inkling_moe_nibbling_kernels.cu`
- Modify: `tests/CMakeLists.txt` (CUDA object + kernel test target)

**Interfaces:**
- Consumes: `LsxNvfp4Weight`, `RunLsxNvfp4Gemm`, `quantize_tensor_gpu`, `quantize_residual_tensor_gpu`.
- Produces:
  - `cudaError_t RunInklingDenseProjection(cudaStream_t, const InklingDenseF16 &, const LsxNvfp4Weight &base, const LsxNvfp4Weight &res, const __half *x, __half *y)`
  - all `Proj` call sites pass the matching base/residual members.

- [ ] **Step 1: Write the failing kernel test**

Create a small K=64, N=32 BF16 weight, quantize base and residual, upload them, and test:

```cpp
TEST_CASE("nibbling resident projection accumulates base then residual", "[nibbling][kernels]") {
    // x is a deterministic FP16 vector.
    // base-only = FP16(dot(x, dequant(base)))
    // expected  = FP16(float(base_only) + dot(x, dequant(res)))
    // actual    = RunInklingDenseProjection(...)
    // Compare bit-exactly (or <= 1 ulp if the GEMV's documented accumulation
    // order differs); also assert actual != base-only so the residual path
    // cannot be silently skipped.
}
```

Use non-unit global scales for both planes.

- [ ] **Step 2: Add the target and run red**

Add a CUDA object library `test_inkling_nibbling_cu` with `test_inkling_moe_nibbling_kernels.cu`, `CUDA_ARCHITECTURES OFF`, `${LSX_CUDA_GENCODE_FLAGS}`, `--extended-lambda;-fmad=false`, include dirs, and an executable `test_inkling_moe_nibbling_kernels`.

Run:
```bash
cmake --preset linux-debug
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_kernels -j 160
```
Expected: link/compile fails because `RunInklingDenseProjection` is not declared.

- [ ] **Step 3: Implement the projection dispatcher**

Move `Proj` out of the anonymous namespace as `RunInklingDenseProjection`:

```cpp
cudaError_t RunInklingDenseProjection(
    cudaStream_t stream, const InklingDenseF16 &f16,
    const lsx_nvfp4::LsxNvfp4Weight &base,
    const lsx_nvfp4::LsxNvfp4Weight &res,
    const __half *x, __half *y)
{
    if (base.d_packed) {
        auto e = lsx_nvfp4::RunLsxNvfp4Gemm(
            stream, x, base.d_packed, base.d_scales, base.global_scale,
            y, 1, base.cols, base.rows, false);
        if (e != cudaSuccess || !res.d_packed) return e;
        return lsx_nvfp4::RunLsxNvfp4Gemm(
            stream, x, res.d_packed, res.d_scales, res.global_scale,
            y, 1, res.cols, res.rows, true);
    }
    if (!f16.d) return cudaErrorInvalidValue;
    return RunInklingMatVecF16ToHalf(stream, f16.d, x, y, f16.rows, f16.cols);
}
```

Update every `Proj` call to pass `lw.<name>_nvfp4` and `lw.<name>_res` (including full-layer dynamic conv projections and `wo`). Leave `sink_proj` on the FP16 path.

- [ ] **Step 4: Run kernel and existing Inkling kernel tests green**

Run:
```bash
cmake --build --preset linux-debug --target test_inkling_moe_nibbling_kernels test_inkling_moe_kernels -j 160
TMPDIR=/mnt/fast_storage/tmp build/linux-debug/tests/test_inkling_moe_nibbling_kernels
TMPDIR=/mnt/fast_storage/tmp build/linux-debug/tests/test_inkling_moe_kernels
```
Expected: PASS; existing Inkling kernels unaffected.

### Task 9: Manifest, lsxforge pipeline, and lifecycle registration

**Files:**
- Create: `models/baselabs/nibbling.json`
- Modify: `apps/lsxforge/src/cli.h`, `cli.cpp`, `codec_profiles.cpp`, `main.cpp` (new `--nibbling` pipeline)
- Modify: `tests/CMakeLists.txt` (selfcheck, FSI/CODE/DET, MCP/TOOL wiring)
- Modify: `tests/test_model_suite_guard.cpp` (tool verdict row)
- Modify: `docs/MODELS.md` (generated), `docs/SELFCHECK_MATRIX.md` (row)
- Modify: `tests/test_model_independence_guard.cpp` if not already done

**Interfaces:**
- Consumes: all previous targets.
- Produces: generated `model_registry.inc`, `model_manifest.h`, `model_targets.cmake` entries for `nibbling`.

- [ ] **Step 1: Add the lsxforge pipeline**

Add `Pipeline::kNibbling`, `flags.nibbling`, CLI entry `--nibbling`, codec-profile name `"nibbling"`, and a `main.cpp` case calling `ConvertNibblingModel`. Follow the existing `kInkling` case exactly.

- [ ] **Step 2: Write the manifest**

Create `models/baselabs/nibbling.json`:

```json
{
  "model_type": "nibbling",
  "display_name": "Nibbling",
  "family": "inkling",
  "variant": "nibbling",
  "model_class": "InklingMoeNibblingModel",
  "verification_class": "generative_llm",
  "model_header": "inkling_moe_nibbling_model.h",
  "passport": "libs/lsxcommon/src/inkling_moe_nibbling_constants.h",
  "namespace": "lsxcommon::inkling::nibbling::frozen",
  "format_tag": "logestix-nibbling-nvfp4",
  "forge_flag": "--nibbling",
  "tokenizer_kind": 2,
  "vault": {"org": "baselabs", "dir": "nibbling", "env": "LSX_TEST_NIBBLING_ROOT"},
  "preferred_profile": "nvfp4",
  "profiles": {"nvfp4": {"status": "not-built"}},
  "lifecycle_tu": ["inkling_moe_nibbling_model.cpp", "inkling_moe_inference_pipeline.cu"],
  "stages": {
    "convert": ["test_inkling_moe_nibbling_convert"],
    "load": ["test_inkling_moe_nibbling_loader"],
    "model": ["test_inkling_moe_nibbling_constants", "test_inkling_moe_nibbling_model", "test_inkling_moe_nibbling_tool_framing"],
    "kernels": ["test_inkling_moe_nibbling_kernels"],
    "selfcheck": ["test_inkling_moe_nibbling_selfcheck"],
    "fsi": ["test_inkling_moe_nibbling_fsi_selfcheck"],
    "code": ["test_inkling_moe_nibbling_code_selfcheck"],
    "det": ["test_inkling_moe_nibbling_det_selfcheck"],
    "mcp": ["test_inkling_moe_nibbling_mcp_selfcheck"],
    "tool": ["test_inkling_moe_nibbling_tool_selfcheck"],
    "perf": ["test_perf_baseline_nibbling"]
  },
  "perf": {"target": "test_perf_baseline_nibbling", "timeout": 7200},
  "target_overrides": {
    "test_inkling_moe_nibbling_convert": {"timeout": 300, "env": ["LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1"]},
    "test_inkling_moe_nibbling_loader": {"env": ["LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1"]},
    "test_inkling_moe_nibbling_model": {"env": ["LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1"]},
    "test_inkling_moe_nibbling_tool_framing": {"label": "fast", "env": []},
    "test_inkling_moe_nibbling_constants": {"label": "fast", "env": []},
    "test_inkling_moe_nibbling_kernels": {"resource_lock": "gpu"},
    "test_inkling_moe_nibbling_selfcheck": {"form": "selfcheck", "timeout": 3600},
    "test_inkling_moe_nibbling_fsi_selfcheck": {"form": "parity", "kind": "fsi", "timeout": 3600},
    "test_inkling_moe_nibbling_code_selfcheck": {"form": "parity", "kind": "code", "timeout": 3600},
    "test_inkling_moe_nibbling_det_selfcheck": {"form": "parity", "kind": "det", "timeout": 3600},
    "test_inkling_moe_nibbling_mcp_selfcheck": {"form": "parity", "kind": "mcp"},
    "test_inkling_moe_nibbling_tool_selfcheck": {"form": "parity", "kind": "tool", "timeout": 3600}
  },
  "auto_path_determinism": false,
  "golden_debt": {
    "fsi": "capture pending: 594B source needs an offload/fused-reference path; see Task 11",
    "code": "capture pending: 594B source needs an offload/fused-reference path; see Task 11",
    "det": "capture pending: 594B source needs an offload/fused-reference path; see Task 11",
    "mcp": "capture pending: tokenizer/contract golden is captured in Task 11",
    "tool": "capture pending: tokenizer/contract golden is captured in Task 11"
  },
  "cooperative_cancel": true,
  "selfcheck_max_gen": 32,
  "selfcheck_bit_exact": true,
  "selfcheck_frame_prompt": true,
  "convert_residual_plane": true,
  "source_class": {
    "model_type": "inkling2_mm_model",
    "architectures": "Inkling2ForConditionalGeneration"
  },
  "notes": "Nibbling (Inkling-2-Small post-train): per-expert source layout, all-NVFP4 experts, resident dense NVFP4 base+residual, log-scaling floor 8192."
}
```

If a golden cannot be captured, keep an explicit reason in `golden_debt` and keep the target; do not mark the gate as passing. A declared debt entry whose golden file exists is also a guard failure, so remove the entry when the golden lands.

- [ ] **Step 3: Add build wiring for shared gates**

In `tests/CMakeLists.txt`, add:
- `test_inkling_moe_nibbling_selfcheck` from `test_selfcheck_driver.cpp` with `LSX_SELFCHECK_MODEL="nibbling"`;
- `test_inkling_moe_nibbling_{fsi,code,det}_selfcheck` from `test_parity_gate.cpp` with the matching `LSX_GATE_MODEL`/`LSX_GATE_KIND`/golden dir;
- `lsx_add_parity_gate(NAME test_inkling_moe_nibbling_mcp_selfcheck MODEL nibbling KIND mcp)`;
- `lsx_add_parity_gate(NAME test_inkling_moe_nibbling_tool_selfcheck MODEL nibbling KIND tool)`;
- the perf baseline case in `tests/test_perf_baseline.cpp` and its CMake registration following the Inkling-2-Small row.

- [ ] **Step 4: Add the tool verdict**

In `test_model_suite_guard.cpp`, add:
```cpp
{"nibbling", {"test_inkling_moe_nibbling_tool_framing"}},
```

- [ ] **Step 5: Regenerate and run the guards**

Run:
```bash
python3 tools/gen_model_manifest.py --strict
python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .
cmake --preset linux-debug
cmake --build --preset linux-debug -j 160
TMPDIR=/mnt/fast_storage/tmp ctest --preset linux-debug -j 24
```
Expected: `test_manifest_sync`, `test_model_suite_guard`, `test_model_independence_guard`, `test_code_naming_guard`, `test_ctest_labels_guard` all pass with the declared golden debt. Add the `docs/SELFCHECK_MATRIX.md` row if the guard reports it missing.

### Task 10: Convert the real checkpoint and validate the artifact

**Files:**
- Create: `/mnt/fast_storage/lsx_artifact/baselabs/nibbling/nvfp4/` (artifact, not git)
- Create: `/mnt/fast_storage/tmp/nibbling/convert.log`

**Interfaces:**
- Consumes: `lsxforge --nibbling`, the manifest identity, `LSX_SOURCE_ROOT`, `LSX_ARTIFACT_ROOT`.

- [ ] **Step 1: Check no other GPU workload is running**

Run:
```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```
Expected: no compute process (or only an explicitly approved one).

- [ ] **Step 2: Convert**

Run:
```bash
export TMPDIR=/mnt/fast_storage/tmp
export LSX_SOURCE_ROOT=/mnt/fast_storage/lsx_model
export LSX_ARTIFACT_ROOT=/mnt/fast_storage/lsx_artifact
build/linux-release-znver4-aocc/apps/lsxforge/lsxforge \
  --nibbling --input /mnt/fast_storage/lsx_model/baselabs/nibbling \
  --output /mnt/fast_storage/lsx_artifact/baselabs/nibbling/nvfp4 \
  2>&1 | tee /mnt/fast_storage/tmp/nibbling/convert.log
```
Expected: exit 0; artifact at `/mnt/fast_storage/lsx_artifact/baselabs/nibbling/nvfp4` (the explicit `--output` is required; the default is `./converted_model`); `model.index.json` has `model: "Nibbling"`, `source_model_type: "inkling2_mm_model"`, `log_scaling_n_floor: 8192`, `residual: true`.

If the AOCC binary is stale, build it first with `cmake --build --preset linux-release-znver4-aocc -j 160`.

- [ ] **Step 3: Verify artifact structure**

Run:
```bash
python3 - <<'PY'
import json, os
root='/mnt/fast_storage/lsx_artifact/baselabs/nibbling/nvfp4'
idx=json.load(open(root+'/model.index.json'))
assert idx['model']=='Nibbling'
assert idx['source_model_type']=='inkling2_mm_model'
assert idx['log_scaling_n_floor']==8192
assert idx.get('residual') is True
assert os.path.exists(root+'/pinned/global.arrow')
for l in (0, 40, 47):
    assert os.path.exists(f'{root}/pinned/layer_{l}_nvfp4.arrow')
    assert os.path.exists(f'{root}/experts/layer_{l}/exp_0.arrow')
print('artifact structure OK')
PY
```

- [ ] **Step 4: Run the model-label tests that do not need goldens**

Run:
```bash
export TMPDIR=/mnt/fast_storage/tmp
ctest --test-dir build/linux-debug -L "^model-nibbling$" -j 1
```
Expected: convert/load/model/kernels pass; selfcheck may fail until Task 11; parity gates SKIP (exit 4) only if declared debt, otherwise fail until goldens exist.

### Task 11: SelfCheck and parity goldens

**Files:**
- Create: `tests/fixtures/mcp/nibbling.json`
- Create: `tests/fixtures/tool/nibbling.json`
- Create: `tests/fixtures/fsi/nibbling.json`, `tests/fixtures/code/nibbling.json`, `tests/fixtures/det/nibbling.json` (or declare `golden_debt` with the measured reason)
- Modify: `models/baselabs/nibbling.json` (golden debt if needed), `docs/SELFCHECK_MATRIX.md`

**Interfaces:**
- Consumes: `tools/{fsi,code,det,mcp,tool}_capture.py`, the real converted artifact, the source checkpoint.

- [ ] **Step 1: Capture MCP and TOOL goldens**

MCP and TOOL are protocol/contract-defined and tokenizer-only. Use `tools/mcp_capture.py` and `tools/tool_capture.py` against the converted Nibbling artifact and its tokenizer. Verify the JSON files are non-empty and match the schema. Remove `golden_debt.mcp` and `golden_debt.tool` from the manifest once the files exist.

- [ ] **Step 2: Attempt source-derived FSI/CODE/DET capture**

Capture the template/contract-defined goldens (the 594B source cannot be executed on this 32 GiB card):
- FSI: `python3 tools/fsi_capture.py --model <checkpoint> --type nibbling --out tests/fixtures/fsi/nibbling.json --template-only` (records `source: prompt-template`);
- CODE: `python3 tools/code_capture.py --model <checkpoint> --type nibbling --out tests/fixtures/code/nibbling.json --template-golden`;
- DET: `python3 tools/det_capture.py --model <checkpoint> --type nibbling --out tests/fixtures/det/nibbling.json --template-golden` (DET's canonical answer is template-defined by contract);
- MCP: `python3 tools/mcp_capture.py --model <checkpoint> --type nibbling --out tests/fixtures/mcp/nibbling.json`;
- TOOL: `python3 tools/tool_capture.py --model <checkpoint> --type nibbling --out tests/fixtures/tool/nibbling.json`.

These are tokenizer/template-defined goldens, not source-model parity. Record that explicitly in the report and in `docs/FSI_SELFCHECK_FINDINGS.md` / `docs/CODE_SELFCHECK_FINDINGS.md`; remove the corresponding `golden_debt` entries once the files exist.

- [ ] **Step 3: Run SelfCheck and gates on the Release tree**

Run:
```bash
export TMPDIR=/mnt/fast_storage/tmp
cmake --build --preset linux-release-znver4-aocc -j 160
ctest --test-dir build/linux-release-znver4-aocc -L "^model-nibbling$" -j 1
```
Expected: SelfCheck Paris ≥3 bit-exact cycles; MCP/TOOL pass; FSI/CODE/DET pass if captured, otherwise SKIP with declared debt (not a pass). Record exact hashes and outputs.

### Task 12: Perf baseline and report

**Files:**
- Modify: `tests/perf/perf_baselines.json` (via the harness, not by hand)
- Create: `docs/model-reports/2026-12-26-Nibbling.md`
- Modify: `docs/model-reports/README.md` (index), `docs/OPEN_TASKS.md`, `docs/SELFCHECK_MATRIX.md`, `docs/MODELS.md`

**Interfaces:**
- Consumes: `test_perf_baseline_nibbling`, `perf-tuning-a-model`, `test_model_report_guard`.

- [ ] **Step 1: Seed the perf row through the harness**

Run the perf target on the Release/AOCC tree:
```bash
export TMPDIR=/mnt/fast_storage/tmp
ctest --test-dir build/linux-release-znver4-aocc -R "^test_perf_baseline_nibbling$" -j 1 --output-on-failure
```
Expected: the harness writes the 2048-token row with TTFT and NVML power evidence. Do not hand-edit the JSON.

- [ ] **Step 2: Write the canonical report**

Create `docs/model-reports/2026-12-26-Nibbling.md` in the canonical shape: H1, metadata table, `**Verdict at a glance:**`, `## Publish-ready post`, `## Evidence`. Include measured gate results, artifact size, resident bytes, conversion time, perf, and an explicit "not measured" section. Name any golden debt as debt.

- [ ] **Step 3: Regenerate docs and run final guards**

Run:
```bash
python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .
python3 tools/gen_model_manifest.py --strict
cmake --build --preset linux-debug -j 160
TMPDIR=/mnt/fast_storage/tmp ctest --preset linux-debug -j 24
TMPDIR=/mnt/fast_storage/tmp ctest --test-dir build/linux-debug -L "^model-nibbling$" -j 1
```
Expected: fast guards and the Nibbling row pass (or declared golden debt SKIPs are explicitly reported as gaps, not passes). `test_model_report_guard` passes.

- [ ] **Step 4: Report scope and omissions**

State exactly which commands ran, which gates passed, which were SKIP/debt, and that the full `linux-debug-inference` sweep was not run because this is a model-local change.
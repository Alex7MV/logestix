# medgemma-2-E4B-it `int8-w8a16` on the Orin NX Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. `AGENTS.md` forbids subagents, so execution is **native**, in this session.

**Goal:** Produce and gate a second codec profile — `int8-w8a16` — of `google/medgemma-2-E4B-it` on a Jetson Orin NX 16 GB (`sm_87`, CUDA 12.6, 15 W), so the model runs on this board through the same lifecycle every other model passes.

**Architecture:** One new profile inside the existing gemma-dense family. The converter gains a `CodecProfile` and writes I8 codes with one F32 scale per output row (the granite-switch record shape) while keeping bounded host staging; the loader uploads those planes through the shared `AppendStoredPlaneJobs`/`RunUploadJobs` path into their own arena; the decode swaps `RunLsxNvfp4Gemm` for `RunWeightGemm` (which already dispatches int8 at `seq == 1` and W8A16 above it) and adds two int8 gather kernels. The NVFP4 path stays byte-identical.

**Tech Stack:** C++20, CUDA 12.6 (`sm_87`), CMake presets (`jetson-orin-release`, `linux-debug`), Apache Arrow (mmap views), Catch2, `lsxcommon::int8q` + `lsxcommon::gemv`, `lsxforge` codec-profile plumbing.

**Spec:** `docs/superpowers/specs/2026-12-07-medgemma-2-e4b-int8-orin-design.md`

## Global Constraints

- Logging: spdlog / `lsxcommon::log` only. No `std::cout`, no `printf` in `libs/` or `apps/`.
- `absl::StrFormat` / `absl::StrCat` are printf-style: `%s`, `%d`, never `{}`.
- Host-only C++ prefers `absl::` containers; anything reachable from `.cu`/`.cuh` stays `std::` and must not include `<absl/container/*>`.
- Arrow reads are mmap-only (`MemoryMappedFile`) and retained payloads come from view readers (`LoadTensorBatchViews`, `LoadDenseNvfp4BatchViews`), never `UnpackBatch`.
- Norms and biases are never quantized: they stay BF16/F16, `layer_scalar` stays F32.
- One stream, no per-token `cudaDeviceSynchronize`, no atomics feeding `final_logits`; `seq == 1` decode goes through the fixed-geometry GEMV.
- No CLI speed flags. No hardcoded store paths: the checkpoint comes from `FindSourceModel`, the artifact from `lsxforge::ArtifactProfileDir`.
- One GPU workload at a time: every device-labelled ctest target holds `RESOURCE_LOCK "gpu"`. Check `nvidia-smi --query-compute-apps` before starting a run.
- Every target this plan touches keeps exactly one label and `SKIP_RETURN_CODE 4` where it can skip (`test_ctest_labels_guard`).
- TDD: every production change lands with the test that was RED first, in the same commit.
- `TEST_CASE` names below are exact. Do not rename them.
- Profile spellings are exact: `"int8-w8a16"`, `"nvfp4"`, record dtypes `"I8"` and `"F32"`.

## Review Focus

1. **A tree that holds one encoding but is read as the other.** A missed call site silently reads a null NVFP4 handle (segfault) or, worse, an un-uploaded plane (fluent garbage). Pinned by: model-stage int8 e2e case (Task 6) and the loader's `resident` predicate (Task 4).
2. **An int8 plane uploaded without its scale.** `code * garbage_scale` is finite and wrong. Pinned by: `AppendStoredPlaneJobs` refusal + the loader case that rewrites a layer file without `<name>.scale` (Task 4).
3. **The conversion dying on the board's unified pool.** Peak staged bytes growing with model size. Pinned by: the peak-staged assertion (Task 3), plus a measured RSS ceiling on the real run (Task 7).
4. **A shared vs distinct embedding multiplier.** The PLE table uses `bf16(sqrt(256)) = 16.0` and the main table `bf16(sqrt(2560)) = 50.5`; a shared literal decodes plausible wrong text. Pinned by: int8 PLE gather case at both scales (Task 5).
5. **A KV-shared layer gaining a projection.** Its dead K/V weights are stripped; an int8 tree must not resurrect them. Pinned by: the loader's KV-share case on the int8 tree (Task 4).

---

## File Structure

| file | responsibility |
|---|---|
| `apps/lsxforge/src/codec_profiles.cpp` | which pipelines accept a profile; which profiles each implements |
| `apps/lsxforge/tests/test_forge_codec_profile.cpp` | the CLI contract for those two answers |
| `libs/lsxcommon/include/lsxcommon/gemma_dense_convert.h` | `GemmaDenseConvertOptions` (profile), `GemmaDenseConversionStats` |
| `libs/lsxcommon/src/gemma_dense_convert.cpp` | per-profile record writing; bounded staging |
| `libs/lsxcommon/include/lsxcommon/gemma_dense_load.h` | per-projection stored-plane handles, arenas |
| `libs/lsxcommon/src/gemma_dense_load.cpp` | stored-plane upload, fail-loud, `Free()` |
| `libs/lsxcommon/include/lsxcommon/gemma_dense_inference.h` | the two int8 gathers + int8 logits entry |
| `libs/lsxcommon/src/gemma_dense_inference.cu` | the gathers, the shared softcap/argmax tail, `RunWeightGemm` sites |
| `models/google/medgemma-2-E4B-it.json` | the int8 profile block and its measured gates |
| `tests/test_gemma_dense_e4b_{convert,loader,kernels,model}.cpp` | the four stage tests |
| `docs/model-reports/2026-12-07-MedGemma-2-E4B-IT-Orin-int8-w8a16.md` | the publishable report |

---

### Task 1: `--codec-profile` reaches the gemma-dense converter

**Files:**
- Modify: `apps/lsxforge/src/codec_profiles.cpp:149-177`
- Test: `apps/lsxforge/tests/test_forge_codec_profile.cpp`

**Interfaces:**
- Consumes: `PipelineConsumesProfile(Pipeline)`, `PipelineImplementsProfile(Pipeline, CodecProfile)`, `ProfileRefusal(Pipeline, CodecProfile)` — all already exist.
- Produces: `Pipeline::kGemma4Dense` consumes a profile and implements `nvfp4` + `int8-w8a16` only.

- [ ] **Step 1: Write the failing test**

```cpp
TEST_CASE("gemma4-dense consumes --codec-profile and implements both "
          "encodings it can produce", "[forge_profile]") {
    // The row is DUAL-PROFILE: nvfp4 stays a product (the 5090 artifact) and
    // int8-w8a16 joins it (this board). The pipeline must accept both and
    // refuse only the profile that has no artifact contract at all.
    CHECK(PipelineConsumesProfile(Pipeline::kGemma4Dense));
    CHECK(PipelineImplementsProfile(Pipeline::kGemma4Dense,
                                    CodecProfile::kNvFp4));
    CHECK(PipelineImplementsProfile(Pipeline::kGemma4Dense,
                                    CodecProfile::kInt8W8A16));
    CHECK(ProfileRefusal(Pipeline::kGemma4Dense,
                         CodecProfile::kNvFp4).empty());
    CHECK(ProfileRefusal(Pipeline::kGemma4Dense,
                         CodecProfile::kInt8W8A16).empty());
    // A bf16 tree of the smallest dense member is 14.89 GiB against a measured
    // 10.55 GiB allocatable pool: not a product this converter can measure.
    const std::string why =
        ProfileRefusal(Pipeline::kGemma4Dense, CodecProfile::kBf16);
    REQUIRE_FALSE(why.empty());
    CHECK(why.find("gemma4-dense") != std::string::npos);
    CHECK(why.find("int8-w8a16") != std::string::npos);
}
```

- [ ] **Step 2: Run it and confirm RED**

Run: `ctest --test-dir build/linux-debug -R test_forge_codec_profile --output-on-failure`
(older trees spell the binary `apps/lsxforge/tests/test_forge_codec_profile`; run it directly if ctest has no target)
Expected: FAIL — `PipelineConsumesProfile(kGemma4Dense)` is false.

- [ ] **Step 3: Implement**

Add `case Pipeline::kGemma4Dense:` to the `true` arm of `PipelineConsumesProfile()`.
Add to `PipelineImplementsProfile()`:

```cpp
    if (p == Pipeline::kGemma4Dense) return resolved != CodecProfile::kBf16;
```

with a comment stating the measured reason: the smallest dense member is 14.89 GiB
of BF16 text weights against a measured 10.55 GiB allocatable pool on the only
board that needs a non-NVFP4 profile, and neither store holds a bf16 Gemma
artifact.

- [ ] **Step 4: Confirm GREEN**

Run the same command. Expected: PASS, both cases.

- [ ] **Step 5: Commit**

```bash
git add apps/lsxforge/src/codec_profiles.cpp apps/lsxforge/tests/test_forge_codec_profile.cpp
git commit -m "feat: let the gemma-dense pipeline take --codec-profile int8-w8a16"
```

---

### Task 2: The converter writes I8 planes with per-row F32 scales

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/gemma_dense_convert.h` (options struct)
- Modify: `libs/lsxcommon/src/gemma_dense_convert.cpp` (the record-writing loop)
- Modify: `apps/lsxforge/src/main.cpp:1528-1548` (pass the resolved profile into the options)
- Test: `tests/test_gemma_dense_e4b_convert.cpp`

**Interfaces:**
- Consumes: `lsxcommon::int8q::QuantizeWeightToPlane(const uint8_t *raw, int64_t numel, const std::string &dtype, const std::vector<int64_t> &shape, std::vector<uint8_t> &q, std::vector<uint8_t> &scale_f32)`, `lsxcommon::CodecProfile`, `lsxcommon::ScanArtifactTree` (already used by the profile emitters).
- Produces: `GemmaDenseConvertOptions{ bool residual_plane; CodecProfile profile; }` — default `CodecProfile::kDefault`. On an int8 conversion the tree holds, for every quantized 2-D weight, a record named `<tensor>` with dtype `"I8"` (rows×cols bytes) and a sibling `<tensor>.scale` with dtype `"F32"` (`rows×4` bytes) in the same `PinnedSchema` file as today; `global.arrow` carries `embed_tokens.weight`, `embed_tokens_per_layer.weight` and `per_layer_model_projection.weight` in that shape; `global_nvfp4.arrow` is not written.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_gemma_dense_e4b_convert.cpp` (helpers `FindInt8Pair`, `WorstErrorInHalfSteps`, `SourceValues` already exist in `tests/test_codec_profile_convert.cpp:262-330`; copy them into this file's anonymous namespace, do not import that TU):

```cpp
TEST_CASE("gemma e4b int8-w8a16: I8 codes with per-row F32 scales, verified",
          "[gemma_e4b][convert][profile]") {
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "gemma4e4b_conv_int8";
    remove_all(tmp); create_directories(tmp);
    auto tensors = gemma_e4b_test::BuildSyntheticGemmaE4BModel();
    synthtest::WriteSafetensors(tmp, "model.safetensors", tensors);
    gemma_e4b_test::WriteConfig(tmp);
    copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json",
              tmp / "tokenizer.json");
    const auto out = tmp / "out";

    lsxcommon::gemma_dense::GemmaDenseConvertOptions opts;
    opts.profile = lsxcommon::CodecProfile::kInt8W8A16;
    auto st = lsxcommon::gemma_dense::ConvertGemmaDenseModel(
        tmp.string(), out.string(), opts);
    REQUIRE(st.ok());

    // No NVFP4 layout at all.
    CHECK_FALSE(exists(out / "pinned" / "global_nvfp4.arrow"));

    // A layer: every projection is an I8 plane with an F32 companion, and the
    // reconstruction is inside the quantizer's documented bound.
    auto lb = lsxcommon::LoadTensorBatchViews(out / "pinned" / "layer_0.arrow");
    REQUIRE(lb.ok());
    for (const char *base : {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
                             "self_attn.o_proj.weight", "mlp.gate_proj.weight",
                             "mlp.up_proj.weight", "mlp.down_proj.weight",
                             "per_layer_input_gate.weight",
                             "per_layer_projection.weight"}) {
        const std::string name =
            "model.language_model.layers.0." + std::string(base);
        const lsxcommon::TensorView *w = nullptr;
        const lsxcommon::TensorView *s = nullptr;
        for (const auto &t : lb->tensors) {
            if (t.name == name) w = &t;
            if (t.name == name + ".scale") s = &t;
        }
        REQUIRE(w != nullptr);
        REQUIRE(s != nullptr);
        CHECK(w->dtype == "I8");
        CHECK(s->dtype == "F32");
        CHECK(w->bytes == (size_t)(w->shape[0] * w->shape[1]));
        CHECK(s->shape[0] == w->shape[0]);
        CHECK(s->bytes == (size_t)(w->shape[0] * 4));
    }
    {
        // relL2 of the decoded plane against the source tensor.
        ... // (see Step 3 note: use WorstErrorInHalfSteps <= 1.0 per plane)
    }

    // The globals are I8 too: the tied head AND the PLE table.
    auto gb = lsxcommon::LoadTensorBatchViews(out / "pinned" / "global.arrow");
    REQUIRE(gb.ok());
    auto has_i8 = [&](std::string_view n) {
        for (const auto &t : gb->tensors)
            if (t.name == n) return t.dtype == "I8";
        return false;
    };
    CHECK(has_i8("model.language_model.embed_tokens.weight"));
    CHECK(has_i8("model.language_model.embed_tokens_per_layer.weight"));
    CHECK(has_i8("model.language_model.per_layer_model_projection.weight"));

    // The mask the verifier computes is i8 + bf16 + f32 and NEVER nvfp4.
    auto scan = lsxcommon::ScanArtifactTree(out.string());
    REQUIRE(scan.ok);
    CHECK((scan.mask & (1ull << 5)) == 0);   // nvfp4
    CHECK((scan.mask & (1ull << 3)) != 0);   // i8

    // The index records "no residual": an int8 tree has no second plane.
    std::ifstream f(out / "model.index.json");
    std::string js((std::istreambuf_iterator<char>(f)), {});
    CHECK(js.find("\"residual\": \"none\"") != std::string::npos);

    remove_all(tmp);
}
```

- [ ] **Step 2: Run it and confirm RED**

Run: `ctest --test-dir build/linux-debug -R test_gemma_dense_e4b_convert --output-on-failure`
Expected: FAIL — `global_nvfp4.arrow` exists / records are `NVFP4`, because `opts.profile` does not exist yet (compile error is the RED state here; that is acceptable for the first run).

- [ ] **Step 3: Implement**

1. `gemma_dense_convert.h`: add to `GemmaDenseConvertOptions`

```cpp
    // Which storage encoding the tree is written in. `kDefault` resolves to
    // nvfp4, so every existing caller is unchanged.
    lsxcommon::CodecProfile profile = lsxcommon::CodecProfile::kDefault;
```

2. In `ConvertGemmaDenseModel`, resolve once at the top:

```cpp
    const lsxcommon::CodecProfile profile =
        opts.profile == lsxcommon::CodecProfile::kDefault
            ? lsxcommon::CodecProfile::kNvFp4 : opts.profile;
    const bool int8_weights = profile == lsxcommon::CodecProfile::kInt8W8A16;
```

3. For the `global_nvfp4_plane` branch: when `int8_weights`, quantize with
   `int8q::QuantizeWeightToPlane`, push an `I8` `TensorRecord` plus its
   `.scale` `F32` record into `global_raw`, and `data.clear(); data.shrink_to_fit();`
   immediately after (the BF16 copy must not outlive the int8 codes — 5.25 GiB of
   PLE table is the board's largest transient).
4. For the per-layer `gemma_dense_tensor_is_nvfp4(p.kind)` branch: when
   `int8_weights`, do the same pair into `raw_by_layer[p.layer]`, count two pinned
   records, and skip the residual block entirely (an int8 tree carries none).
5. `main.cpp`: pass the resolved profile —

```cpp
        gd_opts.profile = codec_profile;   // resolved above; kDefault == nvfp4
```

6. Keep the emitted index's `"residual": ...` string as `"none"` for int8 (it is
   keyed off `opts.residual_plane`, which stays false for this row).

- [ ] **Step 4: Add the paired regression case — the nvfp4 tree is untouched**

The profile branch must not have narrowed the converter. Same fixture, two
conversions, both asserted in one case:

```cpp
TEST_CASE("gemma e4b convert: the nvfp4 tree is still the nvfp4 tree",
          "[gemma_e4b][convert][profile]") {
    // Same checkpoint, two artifact trees. The nvfp4 one keeps the triple
    // records and global_nvfp4.arrow (the 5090 artifact's layout); the int8 one
    // keeps the I8/F32 pair and no global_nvfp4.arrow. A converter that "now
    // does int8" by replacing the nvfp4 path is the regression this pins.
    ... // fixture as in Step 1, converted twice into out_nv / out_int8

    auto g = lsxcommon::LoadDenseNvfp4BatchViews(
        out_nv / "pinned" / "global_nvfp4.arrow");
    REQUIRE(g.ok());
    CHECK_FALSE(exists(out_int8 / "pinned" / "global_nvfp4.arrow"));
    {
        auto lb = lsxcommon::LoadTensorBatchViews(out_nv / "pinned" / "layer_0.arrow");
        REQUIRE(lb.ok());
        auto has = [&](std::string_view n, std::string_view dt) {
            for (const auto &t : lb->tensors)
                if (t.name == n) return t.dtype == dt;
            return false;
        };
        const std::string lp = "model.language_model.layers.0.self_attn.";
        CHECK(has(lp + "q_proj.weight.packed", "NVFP4"));
        CHECK(has(lp + "q_proj.weight.scales", "F8_E4M3"));
        CHECK(has(lp + "q_proj.weight.global_scale", "F32"));
    }
    // The mask the verifier computes is the sm_120 one, and it is NOT the int8
    // mask: the two trees are different products.
    auto scan_nv = lsxcommon::ScanArtifactTree(out_nv.string());
    auto scan_i8 = lsxcommon::ScanArtifactTree(out_int8.string());
    REQUIRE(scan_nv.ok);
    REQUIRE(scan_i8.ok);
    CHECK((scan_nv.mask & (1ull << 5)) != 0);   // nvfp4
    CHECK((scan_i8.mask & (1ull << 5)) == 0);
    CHECK(scan_nv.mask != scan_i8.mask);
}
```

Run it before the earlier green run; it must pass with the Step 3 code and fail
if the nvfp4 arm was altered.

- [ ] **Step 5: Confirm GREEN**

Run the same command, plus `ctest --test-dir build/linux-debug -R "test_gemma_dense_(e4b_)?convert" --output-on-failure` so the nvfp4 sibling rows stay green.

- [ ] **Step 6: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/gemma_dense_convert.h libs/lsxcommon/src/gemma_dense_convert.cpp apps/lsxforge/src/main.cpp tests/test_gemma_dense_e4b_convert.cpp
git commit -m "feat: convert gemma-4 dense to int8-w8a16 (I8 codes + per-row scales)"
```

---

### Task 3: Conversion staging is bounded by the globals plus one layer

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/gemma_dense_convert.h` (`GemmaDenseConversionStats`)
- Modify: `libs/lsxcommon/src/gemma_dense_convert.cpp` (pre-pass, `maybe_flush`, draining writes)
- Test: `tests/test_gemma_dense_e4b_convert.cpp`

**Interfaces:**
- Produces: `struct GemmaDenseConversionStats { int64_t peak_staged_host_bytes = 0; int layers_flushed = 0; };` and the extended signature

```cpp
arrow::Status ConvertGemmaDenseModel(const std::string &input_path,
                                     const std::string &output_root,
                                     const GemmaDenseConvertOptions &opts = {},
                                     GemmaDenseConversionStats *stats = nullptr);
```

- [ ] **Step 1: Write the failing test**

```cpp
TEST_CASE("gemma e4b int8 conversion stages one layer at a time, not the "
          "whole model", "[gemma_e4b][convert][profile]") {
    // Measured 2026-12-02 on this board: the qwen converter was SIGKILLed (137)
    // because the peak was "whole model + one Arrow copy". The property: bytes
    // held between reading a tensor and writing it are bounded by the globals
    // plus a CONSTANT number of layers, never by the layer count.
    ... // fixture exactly as in Task 2 Step 1
    const auto top = lsxcommon::gemma_dense::load_gemma_dense_topology(
        (tmp / "config.json").string());
    int64_t global_bytes = 0, largest_layer = 0;
    std::map<int, int64_t> per_layer;
    for (const auto &t : tensors) {
        const auto p = lsxcommon::gemma_dense::classify_gemma_dense_tensor_for(
            t.name, top);
        if (p.kind == K::Unknown || p.kind == K::Visual ||
            p.kind == K::SharedKvBallast)
            continue;
        // What the converter HOLDS for this tensor in int8 terms: codes (one
        // byte per element) plus one f32 scale per output row for a 2-D
        // weight, and the checkpoint's own bytes for a 1-D norm/scalar.
        const int64_t staged = t.shape.size() == 2
            ? (int64_t)t.shape[0] * t.shape[1] + 4 * (int64_t)t.shape[0]
            : (int64_t)t.data.size();
        if (p.layer < 0) global_bytes += staged;
        else per_layer[p.layer] += staged;
    }
    for (const auto &kv : per_layer)
        largest_layer = std::max(largest_layer, kv.second);

    lsxcommon::gemma_dense::GemmaDenseConversionStats stats;
    lsxcommon::gemma_dense::GemmaDenseConvertOptions opts;
    opts.profile = lsxcommon::CodecProfile::kInt8W8A16;
    auto st = lsxcommon::gemma_dense::ConvertGemmaDenseModel(
        tmp.string(), out.string(), opts, &stats);
    REQUIRE(st.ok());
    INFO("peak staged " << stats.peak_staged_host_bytes << " B");
    CHECK(stats.peak_staged_host_bytes <= global_bytes + 2 * largest_layer);
    CHECK(stats.layers_flushed == gemma_e4b_test::TestCfg().num_layers);
}
```

The account is "bytes still held per group at the peak, in int8 terms", so the
int8 conversion of a BF16 tensor counts `numel` bytes for the codes plus
`rows*4` for the scale; compute those two numbers from the fixture rather than
dividing by two.

- [ ] **Step 2: Run it and confirm RED**

Expected: FAIL to compile (`GemmaDenseConversionStats` absent), then FAIL the bound
once the struct exists — the current code holds every layer to the end.

- [ ] **Step 3: Implement**

Mirror `qwen_dense_convert.cpp:640-730`:
1. Pre-pass: count expected tensors per layer and in the globals (the existing
   classification loop already walks them; add the counters there).
2. `flush_layer(int)`: write `layer_<l>.arrow` via
   `PinnedSchema::MakeBatchDraining(&raw_by_layer[l])` and erase the entry.
3. `maybe_flush(int)`: flush when `seen_per_layer[l] == expected_per_layer[l]`
   (no gate/up fusion in this family, so no pending-partner condition is needed).
4. Track `staged_now` after every push and every flush; record the maximum into
   `stats->peak_staged_host_bytes`; count `stats->layers_flushed`.
5. The globals are still written last, in ONE `global.arrow`, but built with
   `MakeBatchDraining` and with each record's BF16 bytes released right after
   quantisation (Task 2 step 3).

- [ ] **Step 4: Confirm GREEN**

Run `ctest --test-dir build/linux-debug -R test_gemma_dense_e4b_convert --output-on-failure`.
Expected: PASS, and the log prints a peak well under the model size.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/gemma_dense_convert.h libs/lsxcommon/src/gemma_dense_convert.cpp tests/test_gemma_dense_e4b_convert.cpp
git commit -m "fix: bound the gemma-dense converter's host staging to one layer"
```

---

### Task 4: The loader reads stored planes, in their own arena

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/gemma_dense_load.h`
- Modify: `libs/lsxcommon/src/gemma_dense_load.cpp`
- Test: `tests/test_gemma_dense_e4b_loader.cpp`

**Interfaces:**
- Consumes: `fastload::AppendStoredPlaneJobs(const TensorBatchViews &raw, const char *suffix, gemv::DenseWeight *out, std::vector<UploadJob> &jobs)` → bool; `fastload::RunUploadJobs(...)`; `gemv::DenseWeight{d_data, rows, cols, dtype, d_scale}`.
- Produces:
  - `GemmaDenseLayerWeights` gains `gemv::DenseWeight attn_q_dense, attn_k_dense, attn_v_dense, attn_o_dense, mlp_gate_dense, mlp_up_dense, mlp_down_dense, ple_gate_dense, ple_proj_dense;` and `void *d_arena_dense = nullptr; size_t arena_bytes_dense = 0;`
  - `GemmaDensePleWeights` gains `gemv::DenseWeight embed_dense, model_proj_dense;`
  - `GemmaDensePinnedWeights` gains `gemv::DenseWeight embed_dense;`
  - `HasV()` becomes `attn_v.d_packed || attn_v_dense.valid()`; `HasPle()` becomes `ple_gate.d_packed || ple_gate_dense.valid()`.
  - `LoadLayer` takes `const lsxcommon::TensorBatchViews &raw` (its caller already owns one) instead of `const std::vector<TensorView> &`.

- [ ] **Step 1: Write the failing tests**

```cpp
namespace { std::filesystem::path MakeConvertedSynthetic(
    bool residual_plane = false,
    lsxcommon::CodecProfile profile = lsxcommon::CodecProfile::kDefault); }
// extend the existing helper with the profile parameter (default keeps every
// current caller unchanged) and pass `opts.profile = profile`.

TEST_CASE("e4b loader: an int8-w8a16 tree uploads stored planes, not nvfp4 "
          "triples", "[gemma_e4b][loader]") {
    const auto out = MakeConvertedSynthetic(false,
                                           lsxcommon::CodecProfile::kInt8W8A16);
    lsxcommon::gemma_dense::GemmaDensePinnedWeights pw;
    REQUIRE(lsxcommon::gemma_dense::LoadGemmaDensePinnedWeights(
                out.string(), pw, nullptr) == cudaSuccess);
    // Every projection of a NON-shared layer is an int8 plane with its scale.
    for (int l = 0; l < gemma_e4b_test::FirstKvSharedLayer(); ++l) {
        const auto &lw = pw.layers[(size_t)l];
        REQUIRE(lw.attn_q_dense.is_int8());
        CHECK(lw.attn_q_dense.rows == gemma_e4b_test::SlidingQRows());
        CHECK(lw.attn_q_dense.cols == gemma_e4b_test::TestCfg().hidden);
        CHECK(lw.attn_q_dense.d_scale != nullptr);
        CHECK(lw.attn_q.d_packed == nullptr);      // one encoding per tree
        CHECK(lw.mlp_down_dense.is_int8());
    }
    CHECK(pw.embed_dense.is_int8());
    CHECK(pw.embed_dense.rows == gemma_e4b_test::TestCfg().vocab);
    CHECK(pw.ple.embed_dense.is_int8());
    CHECK(pw.ple.embed_dense.cols ==
          gemma_e4b_test::TestCfg().num_layers * gemma_e4b_test::PleWidth());
    CHECK(pw.has_ple);
    CHECK(pw.resident_bytes > 0);
    pw.Free();
    CHECK(pw.embed_dense.d_data == nullptr);
}

TEST_CASE("e4b loader: a KV-shared layer stays projection-free on an int8 tree",
          "[gemma_e4b][loader]") {
    ... // same first two checks as the existing nvfp4 case, on the int8 tree:
    // k_proj_dense / v_proj_dense / d_k_norm all null, q/o present
}

TEST_CASE("e4b loader: an int8 tree whose scale companion is missing fails "
          "loudly", "[gemma_e4b][loader]") {
    const auto out = MakeConvertedSynthetic(false, CodecProfile::kInt8W8A16);
    // Rewrite layer_0.arrow without the o_proj scale record: codes without a
    // scale must not reach a kernel.
    {
        auto lb = lsxcommon::LoadTensorBatchViews(out / "pinned" / "layer_0.arrow");
        REQUIRE(lb.ok());
        auto recs = lsxcommon::PinnedSchema::UnpackBatch(
            lsxcommon::LoadArrowFile(...));   // exact call shape: read the file
        // drop `...layers.0.self_attn.o_proj.weight.scale`, then
        auto b = lsxcommon::PinnedSchema::MakeBatch(recs);
        ARROW_REQUIRE_OK(lsxcommon::WriteRecordBatchToFile(*b,
            out / "pinned" / "layer_0.arrow"));
    }
    lsxcommon::gemma_dense::GemmaDensePinnedWeights pw;
    CHECK(lsxcommon::gemma_dense::LoadGemmaDensePinnedWeights(
              out.string(), pw, nullptr) != cudaSuccess);
}
```

(`UnpackBatch` is legitimate here: the record is transient — read, edited,
rewritten and freed in the same scope.)

- [ ] **Step 2: Run and confirm RED**

Run: `ctest --test-dir build/linux-debug -R test_gemma_dense_e4b_loader --output-on-failure`
Expected: compile error on `attn_q_dense`, then (after members exist) a failure
because nothing uploads the stored planes.

- [ ] **Step 3: Implement**

1. Add the members and free them in `GemmaDenseLayerWeights::Free()`,
   `GemmaDensePleWeights::Free()` and `GemmaDensePinnedWeights::Free()` —
   `d_arena_dense` is released as a whole (`cudaFree`), the `DenseWeight` handles
   are reset by `*this = GemmaDenseLayerWeights{}` / explicit nulling.
2. `LoadLayer`: after the NVFP4 triples, run one stored-plane pass:

```cpp
    struct Plane { const char *suffix; gemv::DenseWeight *out; };
    const Plane planes[] = {
        {"self_attn.q_proj.weight", &lw.attn_q_dense},
        {"self_attn.k_proj.weight", &lw.attn_k_dense},
        {"self_attn.v_proj.weight", &lw.attn_v_dense},
        {"self_attn.o_proj.weight", &lw.attn_o_dense},
        {"mlp.gate_proj.weight", &lw.mlp_gate_dense},
        {"mlp.up_proj.weight", &lw.mlp_up_dense},
        {"mlp.down_proj.weight", &lw.mlp_down_dense},
        {"per_layer_input_gate.weight", &lw.ple_gate_dense},
        {"per_layer_projection.weight", &lw.ple_proj_dense},
    };
```

   `AppendStoredPlaneJobs` for each; **k_proj on a KV-shared layer is skipped**
   (the loader already refuses it, and the suffix lookup would find nothing).
   One `RunUploadJobs(..., &arena, &arena_bytes, ...)` for the whole vector, then
   `lw.d_arena_dense = arena; lw.arena_bytes_dense = arena_bytes;`.
3. The completeness predicate becomes encoding-agnostic:

```cpp
    const auto resident = [](const lsx_nvfp4::LsxNvfp4Weight &nv,
                             const gemv::DenseWeight &d) {
        return nv.d_packed != nullptr || d.valid();
    };
```

   Apply it to q/o/gate/up/down (+k when not shared) and to the PLE pair, and
   keep the existing errors. A half-uploaded pair is already refused by
   `AppendStoredPlaneJobs` (it returns false when the `.scale` companion is
   missing or not `F32`), so a missing scale leaves the handle invalid and the
   `resident` predicate fails the layer — **log which suffix** in that message.
4. `LoadGlobal`: when `global_nvfp4.arrow` is absent, read `global.arrow` and use
   `AppendStoredPlaneJobs` for `embed_tokens.weight`,
   `embed_tokens_per_layer.weight` and `per_layer_model_projection.weight`, one
   `RunUploadJobs` for all three into `pw.d_arena_dense`-equivalent storage
   (add `void *d_arena_dense; size_t arena_bytes_dense;` to
   `GemmaDensePinnedWeights` and release in `Free()`), setting `pw.vocab_size` /
   `pw.hidden` from `embed_dense.rows/cols`. `have_embed` must be satisfied by
   EITHER encoding, and the error message names both.
5. Keep every stage's log line naming the tensor suffix and the CUDA error.

- [ ] **Step 4: Confirm GREEN**

Run both loader targets: `ctest --test-dir build/linux-debug -R "test_gemma_dense_(e4b_)?loader" --output-on-failure`.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/gemma_dense_load.h libs/lsxcommon/src/gemma_dense_load.cpp tests/test_gemma_dense_e4b_loader.cpp
git commit -m "feat: load the int8-w8a16 stored planes in the gemma-dense loader"
```

---

### Task 5: Int8 gathers and the int8 logits path

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/gemma_dense_inference.h`
- Modify: `libs/lsxcommon/src/gemma_dense_inference.cu`
- Test: `tests/test_gemma_dense_e4b_kernels.cpp`

**Interfaces:**
- Produces:

```cpp
cudaError_t RunGemmaDenseEmbedGatherInt8(cudaStream_t stream,
                                         const std::int8_t *codes,
                                         const float *row_scale,
                                         const std::int32_t *ids, __half *out,
                                         int seq, int vocab, int hidden,
                                         float embed_scale);
cudaError_t RunGemmaDensePleGatherInt8(cudaStream_t stream,
                                       const std::int8_t *codes,
                                       const float *row_scale,
                                       const std::int32_t *ids, __half *out,
                                       int seq, int total, float embed_scale);
cudaError_t RunGemmaDenseLogitsArgmaxInt8(cudaStream_t stream,
                                          const std::int8_t *codes,
                                          const float *row_scale, const __half *x,
                                          int vocab, int hidden, float cap,
                                          std::int32_t *d_argmax,
                                          float *d_maxlogit, float *d_logits,
                                          __half *d_logits_h);
```

- [ ] **Step 1: Write the failing tests**

Copy the *shape* of the existing `"e4b kernel: PLE gather is a second embedding
with its own scale"` case (host-built tables, compare against a host reference):

```cpp
TEST_CASE("e4b kernel: the int8 embed gather applies the row scale and the "
          "table multiplier", "[gemma_e4b][kernels]") {
    // 128 x 64 table, codes drawn from [-127,127] and a DISTINCT scale per row
    // (row r scale = 0.001f * (r % 7 + 1)), so a dropped scale is visible.
    // Expected: out[t][k] = __half(float(codes[id_t][k]) * scale[id_t] * 50.5f)
    ... // assert bit-equal to the host reference for every element
    // and at embed_scale == 1.0f (a multiplier that is never 1 in production
    // still has to be applied, so both cases are pinned)
}

TEST_CASE("e4b kernel: the int8 PLE gather keeps its own 16.0 multiplier",
          "[gemma_e4b][kernels]") {
    // Same table shape over `total = layers*ple`, embed_scale = 16.0f.
    // Two assertions: bit-equal at 16.0f, and NOT equal to the same call with
    // 50.5f (the main table's multiplier) — the two must never converge.
}

TEST_CASE("e4b kernel: int8 logits go through the same softcap and argmax",
          "[gemma_e4b][kernels]") {
    // vocab 512, hidden 64, cap 30.0f, hand-built codes/scales and a f16 x row.
    // Reference: y[n] = sum_k code[n][k]*scale[n]*x[k] in f64, then
    //   tanh(y/30)*30, argmax with the smaller index winning a tie.
    // Assert: d_argmax matches, d_maxlogit is within 1e-6 of the reference max,
    // and (over a 3-run loop) the same index and the same bits every run.
}
```

- [ ] **Step 2: Run and confirm RED**

Run: `ctest --test-dir build/linux-debug -R test_gemma_dense_e4b_kernels --output-on-failure`
Expected: compile error (functions absent).

- [ ] **Step 3: Implement**

1. Both gathers: one thread per output element, `out[i] = __float2half(codes[row*hidden + i] * row_scale[row] * embed_scale)` with `ids` read per row-block. Fixed grid, no workspace, no reduction.
2. Split `RunGemmaDenseLogitsArgmax` into (a) the GEMV and (b) a file-local
   `FinishLogits(stream, d_logits_h, vocab, cap, d_argmax, d_maxlogit, d_logits)`
   holding the softcap + two-pass argmax, so the two encodings share ONE tail.
   The nvfp4 entry keeps its signature; the int8 entry calls
   `gemv::RunLxGemmVecInt8(stream, codes, row_scale, x, 1, vocab, hidden,
   gemv::LxDtype::kF16, 1.0f, d_logits_h, gemv::LxDtype::kF16, 0.0f)` then the
   same tail.
3. Reject null codes/scales with `cudaErrorInvalidValue`, like the nvfp4 entry.

- [ ] **Step 4: Confirm GREEN** — same command.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/gemma_dense_inference.h libs/lsxcommon/src/gemma_dense_inference.cu tests/test_gemma_dense_e4b_kernels.cpp
git commit -m "feat: int8 gathers and the int8 logits path for gemma-4 dense"
```

---

### Task 6: Wire the decode to one dispatcher and prove it end to end

**Files:**
- Modify: `libs/lsxcommon/src/gemma_dense_inference.cu` (`project`, `SampleNext`, the two gather call sites, `compute_ple`)
- Test: `tests/test_gemma_dense_e4b_model.cpp`

**Interfaces:**
- Consumes: everything from Tasks 4 and 5; `RunWeightGemm(stream, x, nv, dense, y, {seq, k, n}, acc)`.
- Produces: no new public API.

- [ ] **Step 1: Write the failing test**

```cpp
TEST_CASE("e4b model stage: an int8-w8a16 tree generates and stays "
          "deterministic", "[gemma_e4b][model]") {
    // Same body as the granite-switch int8 case: the profile is a STORAGE
    // change, so the lifecycle contract is unchanged — but every call site that
    // assumed nibbles now takes the dispatcher, and a missed one is a wrong
    // token, not a compile error.
    ... // convert the synthetic E4B tree with CodecProfile::kInt8W8A16
    ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.synthetic = true;
    cfg.model_type = "medgemma-2-e4b-it";
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());
    ModelRequest req;
    req.input_ids = {10, 11, 12, 13, 14};
    req.max_gen_tokens = 3;
    const auto r1 = model->Infer(req);
    REQUIRE(r1.ok);
    CHECK(!r1.gen_tokens.empty());
    // A second instance must produce the same bits.
    ... r2, CHECK(r1.gen_tokens == r2.gen_tokens) elementwise on final_logits
    // Streaming + cancellation: one Emit per decoded token, and an already
    // aborted run stops before generating.
    ... // use tests/test_streaming_assert.h exactly as the sibling rows do
}
```

- [ ] **Step 2: Run and confirm RED**

Expected: `r1.ok` false (the decode reads null nvfp4 planes) or a crash — record
which, in the commit message.

- [ ] **Step 3: Implement**

1. `project` gains the dense handle and dispatches:

```cpp
    auto project = [&](const lsx_nvfp4::LsxNvfp4Weight &base,
                       const lsx_nvfp4::LsxNvfp4Weight &res,
                       const gemv::DenseWeight &dense, const __half *in,
                       __half *out, int rows, int cols) -> cudaError_t {
        cudaError_t pe = RunWeightGemm(stream, in, base, dense, out,
                                       {seq, cols, rows});
        if (pe != cudaSuccess) return pe;
        if (base.d_packed == nullptr || res.d_packed == nullptr)
            return cudaSuccess;   // int8 tree: one encoding, no residual
        return RunLsxNvfp4Gemm(stream, in, res.d_packed, res.d_scales,
                               res.global_scale, out, seq, rows, cols, true);
    };
```

   Update all ten call sites (q/k/v/o, gate/up/down ×2 including the PLE pair).
2. `lw.HasV()` already becomes encoding-agnostic in Task 4 — the `attention_k_eq_v`
   branch is unchanged.
3. Embed gather call sites (two: prefill and decode) and the PLE gather call site
   branch on `pw.embed_dense.valid()` / `pw.ple.embed_dense.valid()`, calling the
   int8 kernels with `embed_scale = pw.embed_scale` and
   `pw.ple_embed_scale` respectively.
4. `compute_ple`'s context projection goes through the same `project` lambda (it
   is a `GlobalProject`/`PleModelProj`, [N,K] with `dense` from Task 4).
5. `SampleNext` branches on `pw.embed.d_packed != nullptr` → int8 logits entry.
6. Leave `Free()` and `resident_bytes` untouched beyond Task 4.

- [ ] **Step 4: Confirm GREEN**

Run: `ctest --test-dir build/linux-debug -R "test_gemma_dense_e4b_(model|kernels|loader|convert)" -j 1 --output-on-failure`
and the nvfp4 siblings `-R "test_gemma_dense_(12b_model|model|kernels|loader)" -j 1`.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/src/gemma_dense_inference.cu tests/test_gemma_dense_e4b_model.cpp
git commit -m "feat: decode an int8-w8a16 gemma-4 dense tree through one dispatcher"
```

---

### Task 7: Convert the real checkpoint on the board

**Files:** none (produces the artifact under `~/lsx_store/artifacts/google/medgemma-2-E4B-it/int8-w8a16/`)

- [ ] **Step 1: Configure and build the board tree**

```bash
cmake --preset jetson-orin-release && cmake --build --preset jetson-orin-release -j 6
```

(Do this before every board task; the tree predates this row.)

- [ ] **Step 2: Confirm the GPU is idle**

```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```
Expected: no rows.

- [ ] **Step 3: Convert, measuring peak RSS**

```bash
export LSX_SOURCE_ROOT=$HOME/lsx_store/models
export LSX_ARTIFACT_ROOT=$HOME/lsx_store/artifacts
/usr/bin/time -v ./build/jetson-orin-release/apps/lsxforge/lsxforge \
  --gemma4dense --codec-profile int8-w8a16 \
  --input $HOME/lsx_store/models/google/medgemma-2-E4B-it 2>&1 | tail -40
```

Expected: exit 0; `Maximum resident set size` recorded; a `staged` log line whose
peak is ≤ 9.5 GiB. **If the peak exceeds 9.5 GiB or the process is killed (137),**
stop and add a sliced global read (`ReadTensorRows` over the shard offset, one
row block at a time, feeding `QuantizeWeightToPlane` per block) before continuing —
that is a real board defect, not a tuning knob, and it gets its own RED test.

- [ ] **Step 4: Verify the artifact**

```bash
./build/jetson-orin-release/apps/lsxforge/lsxforge --verify \
  --input $HOME/lsx_store/artifacts/google/medgemma-2-E4B-it/int8-w8a16
du -sb $HOME/lsx_store/artifacts/google/medgemma-2-E4B-it/int8-w8a16
sha256sum $HOME/lsx_store/artifacts/google/medgemma-2-E4B-it/int8-w8a16/artifact.fb
```
Expected: `declared_mask=11 actual_mask=11 problems=0`, every Arrow footer OK,
tree ≈ 7.0 GiB, and the digest + byte size recorded for Task 10.

- [ ] **Step 5: Commit** — nothing to commit unless Step 3 produced code. Record the numbers in the task log (`docs/open-tasks/live/models/medgemma-2-e4b-it.md`).

---

### Task 8: Run the gates on the board (pre-pin)

**Files:** none yet (results feed Task 10)

- [ ] **Step 1: Fast guards, in parallel**

```bash
cmake --preset linux-debug && cmake --build --preset linux-debug -j 6
ctest --preset linux-debug -j 24
```
Expected: green, including `test_manifest_sync`, `test_model_suite_guard`,
`test_ctest_labels_guard`, `test_gemma_dense_e4b_*`.

- [ ] **Step 2: This row's lifecycle targets, one at a time**

```bash
ctest --test-dir build/jetson-orin-release -L "^model-medgemma-2-e4b-it$" -j 1 \
      --output-on-failure
```
Expected: SelfCheck → `The capital of France is **Paris**`, ≥3 bit-exact cycles,
a `logits_hash` **recorded from this run**; FSI 3/3; CODE 3/3; MCP 3/3; DET 2/3
with DET-02 red on the source's own near-tie. Any SKIP is a failure of this task.

- [ ] **Step 3: Tool round-trip on the int8 tree**

The SelfCheck driver's `tool_roundtrip` hook runs inside Step 2's target; confirm
its log line reports the native `call:get_weather{city:Paris}` round-trip on this
tree, and paste it into the report later.

- [ ] **Step 4: Record everything**

Copy the exact hash, cycle count, per-gate result lines and the artifact digest
into `docs/open-tasks/live/models/medgemma-2-e4b-it.md`.

- [ ] **Step 5: Commit** the task log.

```bash
git add docs/open-tasks/live/models/medgemma-2-e4b-it.md
git commit -m "docs: record the int8-w8a16 gate run on the Orin board"
```

---

### Task 9: Seed the perf rows through the harness

**Files:**
- Modify: `tests/perf/perf_baselines.json` **only** by running the target
- Modify: `tests/test_perf_baseline.cpp` (only if the case needs `gpu_key` awareness)

- [ ] **Step 1: Run the perf target twice (perf and r3 routes)**

```bash
ctest --test-dir build/jetson-orin-release -R "^test_perf_baseline_medgemma_2_e4b_it$" \
      -j 1 --output-on-failure
ctest --test-dir build/jetson-orin-release -R "^test_perf_baseline_medgemma_2_e4b_it$" \
      -j 1 -E "^$" -V 2>&1 | grep -E "tokens_per_sec|ttft|resident"
```
Expected: rows for `gpu_key: "orin"`, `mode: "perf"` and `mode: "r3"`, 2048
generated tokens, `ttft_ms` and power samples present (0 W on this board is
expected and correct — NVML reports nothing on Orin).

- [ ] **Step 2: Sanity-check against the neighbours**

`qwen3.5-9b` (9B, 11 GB) is 2.86 t/s and `granite-switch-4.1-8b` (8.7 GB) is
2.47 t/s on this board. A number more than ~30 % off the bandwidth-scaled
expectation for a 7.0 GiB tree is a defect to investigate, not a baseline to
record.

- [ ] **Step 3: Commit**

```bash
git add tests/perf/perf_baselines.json tests/test_perf_baseline.cpp
git commit -m "test: seed the medgemma-2-e4b-it int8-w8a16 perf rows on the Orin"
```

---

### Task 10: Register the profile and its measured gates

**Files:**
- Modify: `models/google/medgemma-2-E4B-it.json`
- Modify: `docs/MODELS.md` (generated), `docs/SELFCHECK_MATRIX.md` (row text)

**Interfaces:**
- Consumes: the numbers from Tasks 7–9.
- Produces: `profiles["int8-w8a16"]` with `status: "built"`, `artifact {sha256, bytes, tree_bytes, planes, store, target: "nvidia:sm_87"}`, `codecs: ["f32","bf16","int8"]`, `codec_mask: 11`, and `gates` for selfcheck/fsi/code/det/mcp.

- [ ] **Step 1: Add the profile block** (nvfp4 block untouched, byte for byte —
  the diff of this commit must show zero changed lines inside `profiles.nvfp4`)

```jsonc
    "int8-w8a16": {
      "status": "built",
      "artifact": { "sha256": "<from Task 7>", "bytes": <artifact.fb size>,
                    "tree_bytes": <du -sb>, "planes": <n>,
                    "store": "google/medgemma-2-E4B-it/int8-w8a16",
                    "target": "nvidia:sm_87" },
      "codecs": ["f32", "bf16", "int8"],
      "codec_mask": 11,
      "target": "nvidia:sm_87",
      "gates": { "selfcheck": {...}, "fsi": {...}, "code": {...},
                 "det": {...}, "mcp": {...} },
      "notes": "Jetson Orin NX 16 GB (sm_87), converted and gated ON the board. ..."
    }
```

- [ ] **Step 2: Flip `preferred_profile` to `int8-w8a16`** with the consequence
  written down in `notes`: the generated selfcheck target pins
  `LSX_SELFCHECK_EXPECT_HASH` from the preferred profile, one target per row, so
  the pinned hash becomes the int8 one; the nvfp4 profile keeps its own recorded
  `sm_120` gates as evidence and its selfcheck is no longer hash-enforced on the
  5090. This is the `qwen3.5-9b` shape (`preferred_profile: "int8-w8a16"` with an
  `nvfp4` block beside it) and the alternative — leaving the pin on nvfp4 — makes
  this board's own gate unpassable.

  `preferred_profile` is a PIN selector, not a statement about which profiles are
  supported: both blocks stay `built`, each with its own `target` and gates.

- [ ] **Step 2b: Add the row-level "both profiles, one gate" test**

In `tests/test_storage_select_profile.cpp` (label `fast`, the file that already
owns profile selection over synthetic stores), pin this row's two real masks on
the two real targets:

```cpp
TEST_CASE("medgemma-2-e4b-it: nvfp4 is refused on sm_87, int8-w8a16 runs, and "
          "both run on sm_120", "[select][profile]") {
    // Needs `#include "lsxcommon/hardware_target.h"` in this file (the masks and
    // MakeProfile are already here; the target/gate vocabulary is not).
    // The row's declared masks (models/google/medgemma-2-E4B-it.json):
    //   nvfp4       -> f32|bf16|nvfp4            = 34
    //   int8-w8a16  -> f32|bf16|int8             = 11
    // GA10x has no FP4 tensor core, so the nvfp4 artifact is refused HERE and
    // admitted on Blackwell: that is the codec gate working, not a defect.
    const uint64_t kNvfp4Mask = kF32 | kBF16 | kNvFp4;
    const uint64_t kInt8Mask = kF32 | kBF16 | kI8Sym;
    TempDir root;
    ScopedEnv env("LSX_ARTIFACT_ROOT", root.path().c_str());
    MakeProfile(root.path(), "google", "medgemma-2-E4B-it", "nvfp4", kNvfp4Mask);
    MakeProfile(root.path(), "google", "medgemma-2-E4B-it", "int8-w8a16",
                kInt8Mask);

    const auto sm87 = lsxcommon::hw::TargetFromComputeCapability(8, 7);
    const auto refused = lsxcommon::hw::CheckCodecs(kNvfp4Mask, sm87);
    CHECK_FALSE(refused.allowed);
    CHECK(refused.missing == kNvFp4);
    CHECK(lsxcommon::hw::CheckCodecs(kInt8Mask, sm87).allowed);

    // Selection never offers the tree this device cannot execute.
    const auto on_orin = SelectProfile(
        "google", "medgemma-2-E4B-it", lsxcommon::hw::SupportedCodecs(sm87),
        lsxcommon::hw::CodecProfilePreference());
    REQUIRE(on_orin.has_value());
    CHECK(on_orin->profile == "int8-w8a16");

    // Blackwell runs both; the rank decides, and nvfp4 leads it: it is the
    // profile the sm_120 tree's gates and perf rows were measured on and it
    // executes on the FP4 tensor cores. int8-w8a16 is the GA10x fallback.
    const auto sm120 = TargetFromComputeCapability(12, 0);
    CHECK(CheckCodecs(kNvfp4Mask, sm120).allowed);
    CHECK(CheckCodecs(kInt8Mask, sm120).allowed);
    const auto on_5090 = SelectProfile(
        "google", "medgemma-2-E4B-it", SupportedCodecs(sm120),
        lsxcommon::hw::CodecProfilePreference());
    REQUIRE(on_5090.has_value());
    CHECK(on_5090->profile == "nvfp4");   // rank, not capability
}
```

**Note:** this case needs the rank table itself to lead with `nvfp4`, which is
its own change in `libs/lsxcommon/include/lsxcommon/hardware_target.h` (one
vector + its comment) with this test as its RED. If the ledger shows that change
already landed, this step only confirms it; if not, make it here, before running
this case.

Run: `ctest --test-dir build/linux-debug -R test_storage_select_profile --output-on-failure`.
Expected: PASS. If the artifact store is later consolidated onto one box, this
test is the record of what that consolidation changes.

- [ ] **Step 3: Regenerate and prove**

```bash
python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root . --strict
ctest --test-dir build/linux-debug -R "test_manifest_sync|test_model_suite_guard|test_model_independence_guard" --output-on-failure
```
Expected: clean; `docs/MODELS.md` diff shows only this row.

- [ ] **Step 4: Re-run the pinned selfcheck on the board**

```bash
cmake --build --preset jetson-orin-release -j 6
ctest --test-dir build/jetson-orin-release -R "test_gemma_dense_e4b_selfcheck" -j 1 --output-on-failure
```
Expected: PASS with the pinned hash in the environment — the pin and the tree now
agree.

- [ ] **Step 5: Commit**

```bash
git add models/google/medgemma-2-E4B-it.json docs/MODELS.md docs/SELFCHECK_MATRIX.md
git commit -m "feat: register the medgemma-2-e4b-it int8-w8a16 profile on sm_87"
```

---

### Task 11: Report and open-tasks

**Files:**
- Create: `docs/model-reports/2026-12-07-MedGemma-2-E4B-IT-Orin-int8-w8a16.md`
- Modify: `docs/open-tasks/live/models/medgemma-2-e4b-it.md`, `docs/OPEN_TASKS.md`
- Modify: `docs/model-reports/README.md` (index)

- [ ] **Step 1: Write the report** with a publish-ready English post (what was
  converted and on what hardware; what the checkpoint forced into the engine —
  PLE, KV sharing, `attention_k_eq_v = false`, window 512, two RoPEs, the
  channel-free generation prompt — and what the *board* forced: bounded staging,
  the int8 gathers, one dispatcher; the artifact-level defects already recorded
  for this checkpoint, restated only where the int8 profile hits them; measured
  gates, determinism, tool round-trip, perf; what was not measured) and an
  Evidence section (artifact digest, gate logs, perf rows, the design + this plan,
  the open-tasks row, the `ctest` commands actually run **and the sweeps not run**).

- [ ] **Step 2: Update `docs/OPEN_TASKS.md`** with the row that points at the
  live file: `int8-w8a16` on `sm_87`, the gate results in one line, and DET-02 as
  recorded debt.

- [ ] **Step 3: Final verification, scoped**

```bash
ctest --preset linux-debug -j 24
ctest --test-dir build/jetson-orin-release -L "^model-medgemma-2-e4b-it$" -j 1
```
Expected: both green. The label sweeps (`linux-debug-convert`,
`linux-debug-inference`) are **not** run — this is a model-local change — and the
report says so.

- [ ] **Step 4: Commit**

```bash
git add docs/model-reports/2026-12-07-MedGemma-2-E4B-IT-Orin-int8-w8a16.md docs/model-reports/README.md docs/OPEN_TASKS.md docs/open-tasks/live/models/medgemma-2-e4b-it.md
git commit -m "docs: publish the medgemma-2-e4b-it int8-w8a16 Orin ingestion report"
```

---

## Self-Review

**Spec coverage.** D0 (two profiles, nvfp4 refused here) → Tasks 1, 2 Step 4, 10
Step 2b. D1 (what is int8) → Task 2. D2 (profile plumbing, streaming) → Tasks
1–3. D3 (loader) → Task 4. D4 (kernels + dispatcher) → Tasks 5–6. D5 (probe as
data, goldens) → Tasks 8, 10. D6 (what the board forces) → Tasks 3, 7, and the
9.5 GiB ceiling in Task 7 Step 3. Acceptance set → Tasks 8–11. Artifact placement
by `ArtifactProfileDir` → Task 7 Step 3 (no hardcoded path). Report → Task 11.

**Type consistency.** `GemmaDenseConvertOptions.profile`,
`GemmaDenseConversionStats.peak_staged_host_bytes/layers_flushed`,
`ConvertGemmaDenseModel(input, out, opts, stats)`, `*_dense` handles,
`d_arena_dense/arena_bytes_dense`, the three int8 kernel names — used with the
same spelling in every task that mentions them.

**Review Focus pinned.** (1) Task 6 int8 e2e; (2) Task 4 scale-companion case;
(3) Task 3 peak assertion + Task 7 measured RSS; (4) Task 5 PLE-vs-main
multiplier case; (5) Task 4 KV-share case.

**Proportion.** The plan names signatures, test names and assertions; it writes
bodies only where the shape is not derivable (the `project` dispatcher, the
stored-plane table).

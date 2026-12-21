# Nemotron Decision NVFP4 source-value parity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the NVFP4 artifact of `nemotron-3.5-decision-8b` reproduce the BF16 source's DECSelfCheck confidence and option probabilities, not merely its verdicts.

**Architecture:** Add the repository's established residual-NVFP4 plane to all seven quantized projections per layer (`W ≈ NVFP4(W) + NVFP4(W - dequant(NVFP4(W)))`). Keep the loader backward-compatible with the existing 4-bit-only tree, accumulate the residual in the decision forward pass, then re-convert the real checkpoint and make DECSelfCheck compare source probabilities/confidence with a measured tolerance.

**Tech Stack:** C++20, CUDA 13.5, Arrow, simdjson, Catch2, existing `quantize_residual_tensor_gpu` and `RunLsxNvfp4Gemm`.

**Spec:** This conversation's clarified acceptance criterion: NVFP4 DECSelfCheck must match the source BF16 confidence and probabilities; `logits_hash` remains codec-specific and only needs to be deterministic.

## Global Constraints

- Reuse the neutral NVFP4 codec and GEMM paths; no family-specific quantizer or dispatcher.
- Norms, embeddings and `lm_head` remain FP16; routed/shared expert rules are irrelevant to this dense model.
- Arrow reads stay mmap-backed; loader residuals are optional so legacy trees still load.
- One GPU workload at a time; run real-weight gates in `build/linux-release-znver4-aocc`.
- Do not hand-edit generated registries or perf data. Manifest changes are regenerated with `tools/gen_model_manifest.py`.
- Do not commit or push unless the operator asks.

## Review Focus

- A legacy 4-bit-only artifact must still load and run (residual handles stay null).
- INT8 conversion/load/decode must remain unchanged and residual-free.
- `Free()` must release every residual allocation; repeated model loads must not leak VRAM.
- DECSelfCheck must compare all source probability entries (including zero-probability options), not just the selected verdict.
- A residual plane must be written for every quantized projection and must be uploaded/accumulated exactly once per projection.

---

### Task 1: Pin the source-value contract in DECSelfCheck

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/dec_selfcheck.h`
- Modify: `libs/lsxcommon/src/dec_selfcheck.cpp`
- Modify: `tests/test_dec_selfcheck.cpp`

**Interfaces:**
- Produces: `DecGoldenCase::source_confidence`, `DecGoldenCase::source_probabilities`, `DecGoldenCase::max_source_delta`, `DecCaseResult::source_delta`, `DecCaseResult::source_ok`.
- Consumes: existing `AnswerView` parsed by `ParseAnswerView`.

- [ ] **Step 1: Write the failing test** in `tests/test_dec_selfcheck.cpp`:

```cpp
TEST_CASE("dec: source confidence and probabilities are part of the contract",
          "[dec][unit]")
{
    dec::DecGoldenCase c;
    c.id = "DEC-TEST-02";
    c.kind = "score";
    c.question = "risk_severity";
    c.request_json = kScoreRequest;
    c.expected = "1";
    c.forbid_options = {"2"};
    c.max_forbid_probability = 0.01;
    c.source_confidence = 0.9145297267264979;
    c.source_probabilities = {{"0", 0.056632741977733686},
                              {"1", 0.9430198178176652},
                              {"2", 0.0003474402046010576}};
    c.max_source_delta = 0.02;

    auto model = std::make_unique<FakeDecisionModel>();
    model->responder = [](const std::string &, const std::string &, int) {
        FakeDecisionModel::Reply r;
        r.answers_json =
            R"({"risk_severity": {"type": "score", "score": 0.94, "confidence": 0.90, "probabilities": {"0": 0.06, "1": 0.9396, "2": 0.0004}}})";
        r.logits = {0.1f};
        return r;
    };
    auto res = dec::RunDecSelfCheck(*model, Wrap(c));
    INFO(res.cases[0].detail);
    CHECK(res.cases[0].source_ok);
    CHECK(res.cases[0].source_delta <= c.max_source_delta);

    model->responder = [](const std::string &, const std::string &, int) {
        FakeDecisionModel::Reply r;
        r.answers_json =
            R"({"risk_severity": {"type": "score", "score": 0.86, "confidence": 0.79, "probabilities": {"0": 0.137, "1": 0.8626, "2": 0.0004}}})";
        r.logits = {0.1f};
        return r;
    };
    res = dec::RunDecSelfCheck(*model, Wrap(c));
    CHECK_FALSE(res.all_passed);
    CHECK_FALSE(res.cases[0].source_ok);
    CHECK(res.cases[0].detail.find("source") != std::string::npos);
}
```

- [ ] **Step 2: Run red** `cmake --build --preset linux-debug --target test_dec_selfcheck -j 160 && build/linux-debug/tests/test_dec_selfcheck`; expected: compile failure because the new fields do not exist yet.
- [ ] **Step 3: Implement minimally:** add fields to `DecGoldenCase`/`DecCaseResult`, parse `source_confidence`, `source_probabilities`, `max_source_delta`; compute `max(abs(actual - source))` over confidence and every source probability; set `source_ok`; fail the case when `source_delta > max_source_delta`. Keep the check disabled when no source values are present.
- [ ] **Step 4: Run green** the same command; expected all tests pass.

### Task 2: Residual plane in the converter

**Files:**
- Modify: `libs/lsxcommon/src/nemotron_dense_convert.cpp`
- Modify: `tests/test_nemotron_dense_convert.cpp`

**Interfaces:**
- Consumes: `gpu::quantize_tensor_gpu(...)`, `gpu::quantize_residual_tensor_gpu(...)`.
- Produces: two `DenseNvfp4Record`s per projection, named `<tensor>` and `<tensor>.res`; index records `"residual": "attn+mlp"`.

- [ ] **Step 1: Update the converter test** so `names.size() == 14`, require `<base>.res`, and reconstruct `base + res` to at least 2x lower relL2 than base alone. Add an index assertion for `"residual": "attn+mlp"`.
- [ ] **Step 2: Run red** the converter target; expected failure on the residual names.
- [ ] **Step 3: Implement:** in the NVFP4 branch, after the base record, call `quantize_residual_tensor_gpu` on the same source bytes/base triple and append `<name>.res`; add `residual` to the index; extend `EstimateDecisionVram` with `has_residual` for `is_linear` when not int8.
- [ ] **Step 4: Run green** `test_nemotron_dense_convert`.

### Task 3: Optional residual planes in the loader

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/nemotron_dense_load.h`
- Modify: `libs/lsxcommon/src/nemotron_dense_load.cpp`
- Modify: `tests/test_nemotron_dense_loader.cpp`

**Interfaces:**
- Produces: `NemotronDecisionLayerWeights::{q,k,v,o,gate,up,down}_res`, all `LsxNvfp4Weight`.
- Consumes: `fastload::FindNvfp4Suffix`, `fastload::UploadNvfp4Weight`, `LsxNvfp4Weight::Free`.

- [ ] **Step 1: Write the failing test** asserting every `*_res.d_packed` is non-null after loading the new synthetic tree and that `resident_bytes` includes both planes. Add a legacy-tree case: remove `.res` records from a converted tree and verify it still loads with null residuals.
- [ ] **Step 2: Run red** `test_nemotron_dense_loader`.
- [ ] **Step 3: Implement:** add seven residual handles, free them in `Free()`, upload `<suffix>.res` when present, leave null when absent, and ensure `lw.loaded` still depends only on base weights.
- [ ] **Step 4: Run green** `test_nemotron_dense_loader`.

### Task 4: Accumulate residual projections in the decision forward

**Files:**
- Modify: `libs/lsxcommon/src/nemotron_dense_inference.cu`
- Modify: `tests/test_nemotron_dense_model.cpp`

**Interfaces:**
- Consumes: `RunWeightGemm(...)` and `RunLsxNvfp4Gemm(..., acc=true)`.
- Produces: `ProjectWithResidual(stream, x, base, res, dense, y, shape)` used at all seven projection sites.

- [ ] **Step 1: Write the failing test** in the model test asserting the synthetic NVFP4 tree's decision output is bit-identical across runs and that a legacy tree with residual records removed still loads/decodes. The real numerical proof is the DEC gate in Task 5.
- [ ] **Step 2: Run red** the model target (it will fail to see residual-dependent behaviour only if the test compares against a CPU reference; otherwise implement a kernel-level accumulation test in `test_nemotron_dense_kernels.cu`).
- [ ] **Step 3: Implement:** call the base GEMM then, when `base.d_packed && res.d_packed`, call `RunLsxNvfp4Gemm` with `acc=true` for q, k, v, o, gate, up, down. INT8 passes null residuals and skips the extra pass.
- [ ] **Step 4: Run green** model and kernel targets.

### Task 5: Re-convert the real artifact and calibrate the DEC gate

**Files:**
- Modify: `tests/fixtures/dec/nemotron-3.5-decision-8b.json` only to add measured `max_source_delta` values (source values are already present).
- Modify: `models/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16.json` (generated docs/registry afterward).

- [ ] **Step 1: Build Release/AOCC** `cmake --build --preset linux-release-znver4-aocc --target lsxforge test_nemotron_dense_dec_selfcheck test_nemotron_dense_convert test_nemotron_dense_loader -j 160`.
- [ ] **Step 2: Convert** the BF16 checkpoint with `lsxforge --nemotron_decision --codec-profile nvfp4` into `/mnt/fast_storage/tmp/nemotron_decision_nvfp4_res`, then `--verify` the tree.
- [ ] **Step 3: Swap** the old NVFP4 artifact only after verification succeeds; keep the old tree until the new one passes the gate. The tree is the source of the artifact digest, so this is a deliberate re-baseline of the same model version.
- [ ] **Step 4: Run** `test_nemotron_dense_dec_selfcheck` with the NVFP4 root; record confidence/probabilities and calibrate `max_source_delta` to the measured residual-vs-source delta (target: `<= 0.005`; if not met, evaluate a second residual plane before settling).
- [ ] **Step 5: Verify INT8 is unchanged** by running its DEC gate; its values and hashes must remain `f2a5de2244942263`, `3073ad58f0fd2ba8`, `3e0e0919b25bb362`.

### Task 6: Registry, report, and scoped verification

**Files:**
- Modify: `models/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16.json` (NVFP4 artifact digest/tree bytes/planes/gates/date/notes).
- Modify: `docs/model-reports/2026-12-17-NVIDIA-Nemotron-3.5-Decision-8B-BF16.md` and `docs/model-reports/2026-12-17-NVIDIA-Nemotron-3.5-Decision-8B-BF16-int8-w8a16.md` only where the new DEC source-value contract is described.
- Regenerate: `docs/MODELS.md`.

- [ ] **Step 1:** Run `python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .` and `--strict`.
- [ ] **Step 2:** Run `test_dec_selfcheck`, `test_nemotron_dense_convert`, `test_nemotron_dense_loader`, `test_nemotron_dense_model`, `test_nemotron_dense_kernels`, `test_model_report_guard`, `test_manifest_sync`, `test_model_suite_guard`, `test_model_independence_guard`.
- [ ] **Step 3:** Run the model label in Release/AOCC excluding perf, then the real NVFP4 and INT8 DEC gates.
- [ ] **Step 4:** Report the measured source deltas and explicitly state that `logits_hash` differs by codec and is not expected to match BF16.
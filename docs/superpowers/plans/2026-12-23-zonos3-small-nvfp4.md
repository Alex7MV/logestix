# ZONOS3-Small NVFP4 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Ingest `Zyphra/ZONOS3-Small` as a `zonos` family with a single `nvfp4` profile and prove the full text lifecycle on the RTX 5090.

**Architecture:** Convert the source into the standard Arrow artifact layout, reuse neutral GDN/attention/MLP/NVFP4/expert-store layers, and add only ZONOS-specific AttnRes, embedding, router and head kernels. Audio payloads are preserved and counted as deferred.

**Tech Stack:** C++20, CUDA 13.5, CMake presets, Arrow IPC, NVFP4 E2M1/E4M3, Catch2, Python 3.12 for the independent source oracle.

**Spec:** `docs/superpowers/specs/2026-12-23-zonos3-small-nvfp4-design.md`

## Global Constraints

- Work only on `Zyphra/ZONOS3-Small`; do not run or edit another model.
- Branch `feat/zonos3-small-nvfp4`; no subagents; all work in this session.
- `TMPDIR=/mnt/fast_storage/tmp` on every build/test/conversion command.
- Source `/mnt/fast_storage/lsx_model/Zyphra/ZONOS3-Small`; artifact
  `/mnt/fast_storage/lsx_artifact/Zyphra/ZONOS3-Small/nvfp4`.
- Only the `nvfp4` profile is declared. Norms/biases stay BF16/F32.
- All NVFP4 GEMM goes through `lsx_nvfp4`; routed experts use the neutral
  `ExpertStore`; no family-private expert container.
- One stream, no per-token `cudaDeviceSynchronize` in the production loop;
  deterministic reductions; shared-memory RMW only on thread 0.
- Every new test is watched RED before implementation and GREEN after.
- No commits unless explicitly requested.

## Review Focus

- Expert row order (gate/up) in the task checkpoint — verify against the
  vendor `reference.py`, not against the filename.
- Full-attention RoPE permutation and `temp_abs` folding — a wrong permutation
  produces fluent but incorrect text.
- AttnRes bank indexing at block boundaries and the final 12-block mix.
- Router selection bias vs softmax weights — selection uses bias, weights do not.
- Tokenizer id offset 4 and chat-control ids — a missing offset shifts every
  text token and invalidates all goldens.

---

### Task 1: Workspace, design and plan

**Files:**
- Create: `docs/superpowers/specs/2026-12-23-zonos3-small-nvfp4-design.md`
- Create: `docs/superpowers/plans/2026-12-23-zonos3-small-nvfp4.md`

- [x] **Step 1:** Create the isolated worktree/branch and the design/plan docs.
- [x] **Step 2:** Verify `git branch --show-current` prints `feat/zonos3-small-nvfp4`.
- [x] **Step 3:** Create the execution ledger under `.superpowers/sdd/`.

### Task 2: SuperBPE tokenizer bridge

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/converter.h`
- Modify: `libs/lsxcommon/include/lsxcommon/pretokenizer.h`
- Modify: `libs/lsxcommon/src/pretokenizer.cpp`
- Modify: `libs/lsxcommon/src/tokenizer_convert.cpp`
- Modify: `libs/lsxcommon/src/tokenizer.cpp`
- Create: `tests/test_zonos_tokenizer.cpp`
- Modify: `tests/CMakeLists.txt`

**Interfaces:**
- Produces: `TokenizerSpecialPolicy::vocab_id_offset`,
  `TokenizerSpecialPolicy::extra_tokens`, `SuperBpeWordStream`,
  `tokenizer_kind = 16`.
- `SuperBpeWordStream` implements the checkpoint Split regex:
  `\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)`, including gap spans.

- [x] **Step 1: Write the failing test.** `test_zonos_tokenizer.cpp` loads the
  source tokenizer through `manifest_query::SourceDirFor("zonos3-small")`,
  builds arrows with offset 4 and chat tokens, and checks:
  - `db.tokenizer_kind == 16`, `db.bos_id == 2`, `db.eos_id == 3`;
  - `"The capital of France is"` encodes to the ids captured from the vendor
    `SuperBPE.text_ids` (fixture `tests/fixtures/zonos/tokenizer_cases.json`);
  - `"  hello, world! 12345"` and a Unicode/CJK case match the same oracle;
  - chat marker lookup resolves `<|user|>` to 40965 and `<|end|>` to 40967.
- [x] **Step 2: Run RED.**
  `cmake --build build/linux-debug --target test_zonos_tokenizer -j 160 && \
  ./build/linux-debug/tests/test_zonos_tokenizer`
  Expected: compile failure (`SuperBpeWordStream`/`vocab_id_offset` absent).
- [x] **Step 3: Implement the minimal bridge.** Add offset/extra-token policy,
  the streaming matcher, kind-16 dispatch and literal-aware encoding.
- [x] **Step 4: Run GREEN.** Same command; expected all assertions pass.
- [x] **Step 5: Register the test** in `tests/CMakeLists.txt` with label `fast`.

### Task 3: Frozen passport, manifest and converter skeleton

**Files:**
- Create: `libs/lsxcommon/include/lsxcommon/zonos_moe_constants.h`
- Create: `libs/lsxcommon/include/lsxcommon/zonos_moe_convert.h`
- Create: `libs/lsxcommon/src/zonos_moe_convert.cpp`
- Create: `models/Zyphra/ZONOS3-Small.json`
- Create: `tests/test_zonos_moe_convert.cpp`
- Modify: `tests/CMakeLists.txt`, `apps/lsxforge/src/cli.h`,
  `apps/lsxforge/src/cli.cpp`, `apps/lsxforge/src/main.cpp`,
  `libs/lsxcommon/CMakeLists.txt`, `tests/test_code_naming_guard.cpp`

**Interfaces:**
- `zonos::frozen` constants for every geometry value in the design.
- `arrow::Status ConvertZonosMoeModel(const std::string &input,
  const std::filesystem::path &output)`.
- Manifest `model_type = "zonos3-small"`, `family = "zonos"`,
  `forge_flag = "--zonos"`, `tokenizer_kind = 16`, only `nvfp4`.

- [x] **Step 1: Write the failing test.** `test_zonos_moe_convert.cpp`:
  - asserts the frozen passport against the real `params.json` when present;
  - builds a synthetic 4-layer checkpoint (GDN, full attention, dense layer 0,
    MoE layers 1-3, tiny experts) under `LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1`;
  - runs `ConvertZonosMoeModel` and checks `model.index.json`, NVFP4 records,
    expert records, tokenizer arrows and deferred-audio accounting.
- [x] **Step 2: Run RED.** Build/run `test_zonos_moe_convert`; expected
  missing converter symbols.
- [x] **Step 3: Implement** the passport, CLI pipeline and converter:
  parse `params.json`, read the single safetensors shard, fuse/split/permute
  weights, quantize BF16 matrices with `QuantizeSliceBf16`, write expert and
  pinned Arrow files, build tokenizer arrows, write the index.
- [x] **Step 4: Run GREEN.** Converter test passes; `test_code_naming_guard`
  accepts `zonos_moe_*`.
- [x] **Step 5: Regenerate** `docs/MODELS.md` with
  `python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .`.

### Task 4: Neutral geometry hooks for ZONOS GDN/attention

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/lsx_inference_load.h`
- Modify: `libs/lsxcommon/src/lsx_attn_inference.cu`
- Create: `tests/test_zonos_moe_kernels.cpp` (first cases)
- Modify: `tests/CMakeLists.txt`

**Interfaces:**
- `AttnGeometry` gains:
  `double qk_rms_norm_eps = 0.0; double linear_rms_norm_eps = 0.0;
   double linear_output_scale = 0.0;`
  Zero means the existing behavior; ZONOS sets 1e-6, 1e-5 and
  `1/sqrt(128)` respectively.

- [x] **Step 1: Write the failing test.** A host-reference case checks that
  default-constructed `AttnGeometry` keeps the old values and that the new
  fields are independent; a CUDA case runs the ZONOS GDN geometry through
  `RunAttnLinearAttention` against a small host recurrence.
- [x] **Step 2: Run RED.** Expected missing fields / wrong output scale.
- [x] **Step 3: Implement** the opt-in fields. Existing callers pass the
  default and must remain bit-identical.
- [x] **Step 4: Run GREEN.** New test passes; existing `test_qwen_dense_*`
  kernel targets still pass.

### Task 5: ZONOS-specific CUDA kernels

**Files:**
- Create: `libs/lsxcommon/src/zonos_moe_kernels.h`
- Create: `libs/lsxcommon/src/zonos_moe_kernels.cu`
- Modify: `tests/test_zonos_moe_kernels.cpp`
- Modify: `libs/lsxcommon/CMakeLists.txt` (new `lsxcommon_zonos_cu`)

**Interfaces (host launchers):**
- `ZonosEmbedNorm(stream, ids, audio0, audio1, text, out, rows)`.
- `ZonosAttnResStore(stream, x, bank, block, rows)`.
- `ZonosAttnResMix(stream, partial, bank, queries, q_index, n_completed,
  gain, out, rstd_or_null, rows, eps)`.
- `ZonosRouter(stream, f_in, rstd, router_w, bias, slots, rows)`.
- `ZonosTextHead(stream, hidden, head, logits, softcap, rows)`.
- `ZonosAddResidual(stream, x, residual, rows)`.

- [x] **Step 1: Write failing host-reference tests** for each launcher:
  AttnRes against the vendor `attnres_mix` formula (including rstd on the
  rounded output), router selection/weights, embedding norm, head softcap.
- [x] **Step 2: Run RED.** Expected missing launchers.
- [x] **Step 3: Implement** deterministic kernels (fixed block reductions,
  thread-0-only shared RMW, no atomics in the logits path).
- [x] **Step 4: Run GREEN.** All kernel parity cases pass.

### Task 6: Loader and model runtime

**Files:**
- Create: `libs/lsxcommon/src/zonos_moe_load.h`
- Create: `libs/lsxcommon/src/zonos_moe_load.cpp`
- Create: `libs/lsxcommon/src/zonos_moe_model.h`
- Create: `libs/lsxcommon/src/zonos_moe_model.cpp`
- Create: `libs/lsxcommon/src/zonos_moe_inference_pipeline.h`
- Create: `libs/lsxcommon/src/zonos_moe_inference_pipeline.cu`
- Create: `tests/test_zonos_moe_loader.cpp`
- Create: `tests/test_zonos_moe_model.cpp`
- Modify: `libs/lsxcommon/CMakeLists.txt`, `tests/CMakeLists.txt`

**Interfaces:**
- `ZonosMoeModel : ModelBase`, `kType = "zonos3-small"`.
- `LoadZonosMoeWeights(...)`, `RunZonosGeneration(...)`.
- Loader reads NVFP4/raw views, builds `attn::LayerWeights`, loads the
  neutral expert store, allocates the expert cache and KV state.

- [x] **Step 1: Write failing loader/model tests** on the synthetic
  converted fixture: geometry gate, tensor presence, `Load`/`Unload`,
  deterministic `Infer`, streaming callback order, pre-set abort.
- [x] **Step 2: Run RED.** Expected missing model/loader.
- [x] **Step 3: Implement** loader and generation:
  embedding → 48 layers (AttnRes + GDN/full/dense/MoE) → final AttnRes →
  text head → greedy decode. Wire `RunUnderResidencyLock`,
  `GenerationStream`, `TeardownContext`, governor leases, `output_text`,
  `weight_resident_bytes`.
- [x] **Step 4: Run GREEN.** Synthetic loader/model tests pass.
- [x] **Step 5: Register** `lifecycle_tu` and stages in the manifest.

### Task 7: Chat and tool framing

**Files:**
- Create: `libs/lsxcommon/src/zonos_moe_tool_format.h`
- Create: `libs/lsxcommon/src/zonos_moe_tool_format.cpp`
- Create: `tests/test_zonos_tool_framing.cpp`
- Modify: `libs/lsxcommon/CMakeLists.txt`, `tests/CMakeLists.txt`,
  `tests/test_code_naming_guard.cpp`

**Interfaces:**
- `BuildConversationInputIds` renders chat-format v1.
- `ParseToolCalls` accepts the generic bare-JSON tool contract.
- `BuildPromptInputIds` emits BOS + SuperBPE ids.

- [x] **Step 1: Write failing tests** for raw BOS framing, chat turn
  boundaries, marker ids, and a bare-JSON tool call round-trip on a
  synthetic tokenizer fixture.
- [x] **Step 2: Run RED.**
- [x] **Step 3: Implement** framing/parsing.
- [x] **Step 4: Run GREEN.**

### Task 8: Real conversion and SelfCheck

**Files:**
- Modify: `models/Zyphra/ZONOS3-Small.json` (artifact digest/gates)
- Modify: `docs/MODELS.md`, `docs/SELFCHECK_MATRIX.md`

- [x] **Step 1:** Run `lsxforge --zonos --input <source> --codec-profile nvfp4`.
- [x] **Step 2:** Run `lsxforge --verify --input <artifact>`; expected
  `problems=0` and codec mask `bf16|f32|nvfp4`.
- [x] **Step 3:** Run the model-label targets on Debug for convert/load/
  model/kernels, then the Release/AOCC selfcheck target. Expected Paris,
  3 bit-exact cycles.
- [x] **Step 4:** If the answer is wrong, compare a short prefix against the
  vendor `reference.py` oracle (expert order, RoPE, AttnRes, router) and fix
  with a failing regression test first.

### Task 9: Parity goldens and gates

**Files:**
- Create: `tests/fixtures/{fsi,code,det,mcp,tool}/zonos3-small.json`
- Modify: `models/Zyphra/ZONOS3-Small.json`, `docs/SELFCHECK_MATRIX.md`,
  `docs/OPEN_TASKS.md`
- Create: `tools/zonos3_oracle.py` (independent source oracle)

- [x] **Step 1:** Build the vendor-reference oracle and validate it against
  `reference.forward` on a short text sequence.
- [x] **Step 2:** Capture FSI/CODE/DET goldens from the source oracle; MCP
  and TOOL are contract/protocol-defined and captured tokenizer-only.
- [x] **Step 3:** Run `test_zonos_moe_{fsi,code,det,mcp,tool}_selfcheck` at
  `kOff`. Record measured results or explicit debt; never rewrite a golden
  to match the converted model.

### Task 10: Perf, report and final guards

**Files:**
- Modify: `tests/test_perf_baseline.cpp`, `tests/perf/perf_baselines.json`
- Create: `docs/model-reports/2026-12-23-ZONOS3-Small-nvfp4.md`
- Modify: `docs/model-reports/README.md`, `models/Zyphra/ZONOS3-Small.json`

- [x] **Step 1:** Add the perf case and seed it through the harness at the
  canonical 2048-token protocol on Release/AOCC.
- [x] **Step 2:** Write the canonical model report with measured gates,
  artifact digest, deferred audio scope and "not measured" items.
- [x] **Step 3:** Run `ctest --preset linux-debug -j 24` and
  `ctest --test-dir build/linux-debug -L "^model-zonos3-small$" -j 1`.
- [x] **Step 4:** Run `test_manifest_sync`, `test_model_suite_guard`,
  `test_model_independence_guard`, `test_code_naming_guard`,
  `test_model_report_guard`, `test_logging_guard`, `test_absl_format_guard`,
  `test_expert_store_guard`.
- [x] **Step 5:** Final self-review (no subagent per `AGENTS.md`), record
  rulings/deferred minors, and use `finishing-a-development-branch`.

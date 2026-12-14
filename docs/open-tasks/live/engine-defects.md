# Engine defects — runtime faults any family can hit

### A1. `test_qwen_moe_kernels` + `test_ornith_moe_kernels`: `cudaErrorIllegalAddress`
- **Status: open, needs the 5060 Ti box.** Not reproducible on the Linux
  RTX 5090 host: both tests pass (865 assertions / 13 cases each) and
  `compute-sanitizer --tool memcheck` reports 0 errors for each. Either a
  Windows/5060 Ti-specific fault or one already removed by the Windows build
  repair. **Do not change a kernel until it reproduces on that box.**
- `cudaErrorIllegalAddress` (700). It is **not** the first thing that goes
  wrong: once a kernel faults, the context is poisoned and every later CUDA
  call in the process returns 700, so the bulk of the failure list is cascade.
  Triage from the *first* failing `REQUIRE`, not the last.
- Also carries a latency budget failure at `tests/test_qwen_moe_kernels.cu:388`
  (`us < 20.0`, measured 31.24) — that part is the GPU-keyed-budget question
  settled in the 2026-10-23 archive (`open-tasks/2026-10-23-doc-hygiene-and-non-defect-records.md`
  § B): the number is machine-specific, so it needs that card, not a patch.
- **Next step:** same workflow that resolved the GigaChat router.
  ```
  compute-sanitizer --tool memcheck --launch-timeout 120 <test>.exe
  ```
  Add `-lineinfo` to the owning object library to get `file:line`, otherwise
  the report only gives `kernel+0xNNN`. Note `TcGemmDispatch`
  (`libs/lsxcommon/src/lsx_tc_gemm.cu:891`) already rejects non-CC-12, and this
  GPU *is* CC 12, so the `major != 12` guard is not what is firing here.

## Memory-leak audit (2026-11-20, branch `audit/memory-leaks`)

Planned-hygiene audit of the raw-ownership surfaces; design
`docs/superpowers/specs/2026-11-20-memory-leak-audit-design.md`. Every fix
landed red-test-first. Stage 1 (expert caches & loaders) closed; stages
2–4 (inference error/cancel paths, pinned-host parity, network/apps) in
progress on the branch.

### A3.1. Inkling `attn_query_offset` never freed — **fixed on the branch**
- `libs/lsxcommon/src/inkling_moe_load.cpp` allocated
  `pw.attn_query_offset = new int[num_layers]` but
  `FreeInklingPinnedWeights` had no `delete[]` — 192 B leaked per
  Load/Unload cycle on the real 48-layer model, process-lifetime
  accumulation on reload.
- Red: `test_inkling_moe_loader` "inkling pinned load releases the
  query-offset array (A3.1)" — array-new/delete interposition counts live
  `int[6]` allocations; delta 1 per cycle before the fix, 0 after.
- Fix: `delete[] pw.attn_query_offset; pw.attn_query_offset = nullptr;`
  in `FreeInklingPinnedWeights`.

### A3.2. Kimi `LoadGlobal` error paths leak uploaded globals — **fixed on the branch**
- `libs/lsxcommon/src/kimi_moe_load.cpp` `LoadGlobal`: every error return
  after `cudaMalloc(d_embed)` (head/norm alloc+upload failures, missing
  norm) returned without `pw.Free()`; `LoadKimiPinnedWeights` propagated
  the error without freeing either. The model path was covered by
  `AbortLoad`, but the loader's own contract (partial allocation released
  on error) was violated for direct callers.
- Red: `test_kimi_moe_loader` "LoadKimiPinnedWeights releases partial
  globals on failure (A3.2)" — norm.weight removed from global.arrow;
  second failed cycle on a fresh struct left `d_embed`/`d_head` live.
- Fix: `pw.Free()` on every post-allocation error return in `LoadGlobal`
  and on its failure in `LoadKimiPinnedWeights`.

### A3.3. DeepSeek V4-Flash / V4-Pro `load_pinned_weights` same defect — **fixed on the branch**
- `deepseek_moe_load.cu` / `deepseek_moe_pro_load.cu`: embed/head/norm
  alloc+upload failures and the hc-head presence/upload loop returned
  without `pw.Free()` (first release was at the layer-file loop). The
  `LayerWeights::Free` comment states the contract these paths broke.
- Red: "DeepSeek loader releases partial globals on a failed load (A3.3)"
  and "deepseek-v4-pro loader releases partial globals on failure (A3.3)"
  — hc_head_scale removed from global.arrow (batch stays valid, so five
  globals are allocated before the strict check fails); second failed
  cycle left `d_embed` live (e.g. `0x7a4a7a000000`).
- Fix: `pw.Free()` on every post-allocation error return in the globals
  section of both loaders.

### Stage 1 dismissed suspicions (documented, not fixed)
- `glm_moe_flash_load.cpp:868` pinned slab and `qwen_moe_exp_load.cpp:995`
  pinned arena: both register ownership in the store immediately after
  allocation; every later failure return leaves them owned, and the
  store `Free()` releases them. Clean.
- Expert-cache `new int32_t[]` sequences (mimo/nemotron/nemotron-ultra/
  gigachat/minimax/qwen4exp/`AllocateMoEExpertCache`): throwing `new`
  leaks earlier arrays + `d_base` only if host `operator new` throws
  mid-sequence (host OOM). Theoretical; no test can drive it without
  interposition; left as-is.
- minimax loader error paths, qwen4exp hc-cache builders, deepseek infer
  arena (`goto fail` → `Free()`), expert_store chunked pinning (failure
  munmaps all chunks): checked, clean.

## Memory-leak audit — stage 2 (inference error/cancel paths)

### A3.4. `RunKimiGeneration` leaked its per-call scratch on EVERY exit — **fixed on the branch**
- `libs/lsxcommon/src/kimi_moe_inference.cu`: `d_states`
  (61 × `sizeof(KimiMlaState)` ≈ 70 MiB), `d_bias_all`, `d_staging`,
  `d_ids`, nine workspace buffers and the pinned router pair were allocated
  per call and never freed — not even on success, because generation stages
  write into them (`d_states` carries the MLA KV). ~180 MiB leaked per
  `RunKimiGeneration` call, i.e. per prefill.
- Red: `test_kimi_moe_experts` "RunKimiGeneration error path releases its
  scratch (A3.4)" — 3 failed generations left **564,133,888 B** (538 MiB)
  of free VRAM missing; after the fix < 8 MiB.
- Fix: an RAII `KimiGenScratch` guard owns every per-call pointer
  (stream-drain then free on destruction); the hand-written frees at the
  two error tails removed.

### A3.5. `XingSession` had `Free()` but no destructor — **fixed on the branch**
- `libs/lsxcommon/include/lsxcommon/xing_moe_inference.h`: the model owns
  the session as `std::unique_ptr<XingSession>` and drops it with
  `session_.reset()` (TeardownWeights, and every non-continuation Infer),
  so the whole session — KV caches, ~30 scratch planes, the lazy FP16
  embed table (≈ 900 MiB on the real geometry) — leaked per reset.
  `MistralSession` (`~MistralSession() { Free(); }`) was the existing
  pattern; Xing was the only session struct missing it.
- Red: `test_xing_moe_model` "XingSession destructor releases the session
  (A3.5)" — 6,291,456 B over 3 unique_ptr cycles at capacity 8; after the
  fix < 1 MiB.
- Fix: `~XingSession() { Free(); }` **plus** replacing
  `FreeXingSession`'s terminal `s = XingSession{}` with in-place nulling —
  the temporary's destructor re-entered `Free` (infinite recursion; the
  first cut segfaulted every xing test, 16k-frame backtrace). Same
  recursion note MistralSession documents.

### A3.6. `EnsureWorkspace` left the partial workspace live on a failed chain — **fixed on the branch**
- `libs/lsxcommon/src/gemma_moe_inference.cu:1445`: the 47-buffer
  allocation chain short-circuits on the first failure and returned
  without `ws.Free()`, while `ws_ready` stayed false. The caller holds the
  context across Infers and has no handle on the individual pointers.
- Red: `test_gemma_moe_model` "gemma failed generation leaves no workspace
  behind (A3.6)" — after a failed generation `ctx->ws.d_x` was non-null
  (0x7e6ada022000). The VRAM-delta probe alone read 0 because
  `~GenWorkspace` frees at context destruction, which is exactly why the
  contract has to be checked at pointer level.
- Fix: `ws.Free()` on the chain's error return.
- Observed while writing the probe (not fixed, not a leak):
  `EnsureGemmaExpertCache` leaves `ctx.ec.slots > 0` with `ec.d_base ==
  nullptr` when its shrink-retry exhausts, and its entry guard is
  `if (ctx.ec.slots > 0) return cudaSuccess;` — a later call would report
  success with no cache. State defect, not an ownership defect; needs its
  own item if it ever bites.

### A3.7. Gemma NVFP4 embed gather reads out of bounds (pre-existing) — **CLOSED 2026-12-11**
- Found while collecting A3.6 evidence, reproduced **on a clean tree**
  (all audit changes stashed, full rebuild): `test_gemma_moe_model`
  "factory creates registered gemma model on synthetic fixture" fails with
  `an illegal memory access was encountered` and poisons the context, so
  the later cases in the same binary cascade.
  `compute-sanitizer --tool memcheck`: **446 errors**, all
  `Invalid __global__ read of size 1` in
  `gemma_embed_nvfp4_kernel` — access 32 B before the nearest allocation
  (2,048 B = the V=64/H=64 packed embed plane), i.e. the gather indexes
  just outside the NVFP4 embed planes on the synthetic vocabulary.
- Root cause: the synthetic fixture's raw pseudo-random BF16 patterns drove
  the logits to NaN, so argmax returned its `-1` sentinel and the gather read
  one row before the plane. The real checkpoints use vocab 262144
  (tile-aligned), which is why no real-weight gate caught it.
- **Fix already landed in `ea34fbaf`** (the medgemma-2 ingestion): the shared
  fixture now emits finite bounded values (`MakeBf16`), and
  `RunGemmaGeneration` validates every prompt id before prefill and every
  sampled token before decode. Invalid ids fail with the vocabulary range in
  the error instead of reaching the gather.
- **Regression pinned in `tests/test_gemma_moe_model.cpp`:** four invalid ids
  (`INT32_MIN`, `-1`, `64`, `1<<20`) must fail cleanly and a subsequent valid
  request through the same model must succeed. Mutation-checked 2026-12-11:
  with the prefill guard temporarily removed, the new case fails and the
  valid request reports `kv alloc failed` after the illegal access; restored
  the guard and the test passes. The production `.cu` is byte-identical after
  the mutation run.

### Stage 2 dismissed suspicions (documented, not fixed)
- `InklingScratch::Allocate` partial failure: caller `AbortLoad` →
  `TeardownWeights` → `scratch_.Free()` covers every field. Clean.
- `hy`/`qwen`/`ornith`/`alice` pipelines: teardown is a `fail()` lambda or
  a `WorkspaceGuard` that frees the full set on every return. Clean.
- `mistral_moe`: `~MistralSession` releases partial `AllocateMistralSession`
  state through the owning `unique_ptr` on the error path. Clean.
- `FlashKdaStateAlloc` (frees d_state when the second alloc fails),
  `FlashIndexerStateAlloc` (single block, `Free` on failure): clean.

### A3.8. GLM-5.3-Flash loader/model suites red on `main` (pre-existing) — **CLOSED 2026-12-14**
- `test_glm_moe_flash_loader` and `test_glm_moe_flash_model` used to fail on
  a clean tree (`c4c4cd17`, audit changes stashed, full rebuild):
  `LoadGlmFlashDenseWeights: strict roundtrip (synthetic)` →
  `load error: layer_003 missing router bias`. The loader test's own
  synthetic fixture — which the converter still wrote as `OK` — no longer
  satisfied the loader's strict tensor set, so the family's loader/model
  gates were red regardless of any branch.
- Not touched by the audit (no glm-flash file was in the diff) and not an
  ownership defect. Filed because a red inference label on `main` makes
  every later "the suite is green" claim false unless it is named.
- **Cause (measured 2026-12-14 while ingesting Feynman-0-Flash, the GLM-5.3-
  Flash sibling that inherits this fixture and these two targets):** the
  fixture wrote `mlp.gate.e_score_correction_bias` with shape `{kSynthE}` (2)
  but only 4 bytes of data (`detail::F32Scale(0.25f)` is a 1-element blob).
  `synthtest::WriteSafetensors` drops a tensor whose byte count disagrees with
  its shape (`1 malformed tensor description(s) dropped`), so the record never
  reached `pinned/layer_003.arrow` and the loader's strict router-bias lookup
  failed. The converter was right; the fixture was malformed.
- **Fix:** `tests/test_glm_moe_flash_fixture.h` writes `kSynthE` finite F32
  values. With the record present, `test_glm_moe_flash_loader` is 5/5 (72
  assertions); `test_glm_moe_flash_model` then reached the load gate and was
  found to omit `cfg.synthetic = true` (the fixture writes no `artifact.fb`, so
  the production resolve/identity gate refused the synthetic tree) — set the
  same flag every other synthetic model-stage test uses. Both targets are green
  on `linux-debug` and on the Release/AOCC tree; `Feynman-0-Flash`'s converter
  test pins the surviving record's byte count.

### A3.9. `GlmRealCtx::Free` double-`cudaFreeHost`s the pinned staging block — **open, no leak**
- `libs/lsxcommon/src/glm_moe_inference.cu:1183` allocates one pinned block
  and carves it into `c.h_routing = hbase` and
  `c.h_argmax = hbase + h_route`. `Free()` (:1076-1077) calls
  `cudaFreeHost` on **both**: the second call runs on an offset pointer
  inside a block that is already released, returns `cudaErrorInvalidValue`
  and leaves it sticky, so the caller's next `cudaGetLastError()` reports a
  failure that belongs to the teardown.
- Same class of defect the `FreeMistralSession` comment documents
  ("`h_slots` is page-locked, so it must not go through `cudaFree`").
- Not a leak (the block is released once) and not fixed here: `GlmRealCtx`
  lives in an anonymous namespace and the public entry point
  (`RunGlmGeneration`) needs the real GLM-5.2 vault, so no red-first test
  exists for it.
- **Next step / fix:** keep `if (h_routing) cudaFreeHost(h_routing);`, drop
  the `h_argmax` free (set it to null only), and add a generation-teardown
  case to `test_glm_moe_full_compute` asserting a clean `cudaGetLastError()`
  afterwards. Full pinned-host parity table:
  `docs/superpowers/...` — see the audit session record (stage 3).

## Memory-leak audit — stage 4 (network & apps)

**Result: no leaks found (documented, nothing to fix).** Two regression
pins added to `tests/test_http_server.cpp` (label `fast`, host-only), both
green on first run — they pin the contract rather than fixing a defect:

- "start/stop cycles leak no descriptors (A3.10)" — five
  build→serve→`Stop()` cycles must leave `/proc/self/fd` at the warm-up
  level (a leaked listener, detached worker or unclosed connection ratchets
  it by ≥1 per cycle).
- "the concrete port is reusable after Stop (A3.10)" — the same concrete
  port must bind again after `Stop()`, which proves the listening socket was
  actually released rather than left open.

Checked and clean by inspection:
- `ZmqContext` / `ZmqSocket` (`libs/lsxnetwork/src/zmq_context.cpp`): both
  close in their destructors, and every move-assignment closes the previous
  handle before taking the new one (the classic leak in this pattern). The
  zero-copy `SendZeroCopy` token is freed on all three failure paths and by
  `FrameReleaseCb` on the success path.
- `IoWorker`: `Start()` refuses a second start instead of reassigning a
  joinable thread; `Stop()` (and the destructor) joins. `std::promise`
  handoff cannot strand a thread.
- `lsxfabric --serve`: the cancel listener owns its PULL socket **inside the
  thread** (ZMQ sockets must not migrate threads), loops on a 200 ms
  `ZMQ_RCVTIMEO`, and is joined before `Serve()` returns; message payloads
  are closed on every branch (`zmq_msg_close` before `continue`/`break`).
- `taskmosaic` chat watcher: joined at the end of the scope that spawns it.

### A3.12. `test_kimi_moe_loader` red on `main` (pre-existing)

- `test_kimi_moe_loader` fails at its own fixture conversion:
  `REQUIRE(lsxcommon::kimi::ConvertKimiModel(in.string(), out).ok())` →
  `false`, immediately after `Reading: model-00001-of-00001.safetensors`. The
  synthetic checkpoint the case builds is no longer accepted by the converter it
  is meant to exercise, so two cases in that target are red.
- Reproduced 2026-11-28 by stashing an unrelated branch's changes and rebuilding
  at `207cac43`: identical failures, same two lines. So it is not caused by that
  branch — filed for the same reason as `A3.7`/`A3.8`,
  a red `inference` label on `main` makes a later "the sweep is green" claim
  false unless it is named.
- **Next step:** the converter rejects the fixture without a message that names
  the tensor or the key, so first give `ConvertKimiModel` a reason for this path
  (it currently returns a bare failure status), then decide whether the fixture
  or the converter is wrong.

### A3.11. `test_qwen_dense_converter_integrity` red on `main` (pre-existing) — **CLOSED 2026-12-03**
- **Symptom:** `Qwen: tokenizer without bos special still converts` failed with
  `ConvertQwenModel error: Invalid: tokenizer: no model object`. Reproduced
  2026-11-22 in the untouched checkout at `3bdff5f6`, and again on 2026-12-03 with
  the branch's tree stashed, so it was never caused by a branch under review.
- **Which side was wrong: the FIXTURE.** The case meant to delete one
  `added_tokens` entry, but it cut from the object's `{` to the next comma — and
  that comma sits *inside* the object (after `"content":"<|bos|>"`). The edit
  therefore produced `"added_tokens":["content":"<|bos|>",...`: invalid JSON, so
  the parser rejected the document and reported the first thing it looked for,
  `model`. Measured directly: `json.loads` of the edited text fails at char 75
  with `Expecting ',' delimiter`, while the converter's own message named a
  missing field.
- **Fix:** brace-count to the matching `}`, consume a trailing comma, erase the
  whole object — the edit now produces a document that is merely bos-less, which
  is what the case is about. The test's other nine cases (including "broken
  tokenizer json aborts" and "truncated safetensors aborts") were already biting,
  so the fix does not blunt the file: 10 cases, 129 assertions, green.
- **Consequence:** the `convert` label sweep is **49/49** for the first time
  (measured 2026-12-03, `-j 1`, synthetic trees only). Every later claim that the
  converter sweep is green no longer has to name a red.

### A3.13. A `bf16`-profile artifact passes the codec gate and then loads empty
- **Status: closed 2026-11-28** on the phi, qwen and dory loaders + pipelines
  (plan Task 15a). Found 2026-11-28 by running the first bf16 artifact end to end
  (branch `build/ampere-aot-sm86-sm87`, plan Task 15). Not a pre-existing red:
  nothing could produce a bf16 artifact before that task, so nothing could reach
  this path.
- **Measured:**
  ```
  lsxbenchmark --model <store>/microsoft/phi-4/bf16 --selfcheck
  [load] phi-4 profile=bf16 codecs=bf16 target=nvidia:sm_120      <- gate admits
  [phi_load] layer weights incomplete; layer marked not loaded    <- x32 (every layer)
  exit 1
  ```
- **Cause:** the dense loaders are NVFP4-only. `PhiDenseLoader::LoadLayer`
  (`libs/lsxcommon/src/phi_dense_load.cpp:89-197`) resolves every projection
  through `fastload::FindNvfp4Suffix(nv, …)` and sets
  `lw.loaded = attn_ok && mlp_ok && lw.d_input_norm && lw.d_post_norm`, where
  `attn_ok`/`mlp_ok` are `LsxNvfp4Weight::d_packed` non-null. A bf16 tree has no
  nvfp4 records — its weights are the `raw` BF16 planes — so every layer is
  marked not loaded. `QwenDenseLoader` is the same shape; 21 loaders in the tree
  hold `LsxNvfp4Weight` and nothing else.
- **Not a kernel gap:** `gemv::RunLxGemmVec` already accepts `LxDtype::kBF16`
  (`lsx_gemv.h:19,26`), so the arithmetic exists. What is missing is the dispatch
  that connects a bf16-resident layer to it.
- **Consequence:** Branch 2's acceptance ("loads, gates, SelfCheck correct" on a
  3090) cannot be met for the `bf16` profile — and the reason is the loader, not
  the absent hardware. The two bf16 artifacts in the store are therefore
  *gateable but not runnable*; they must not be recorded as usable in any report.
- **Fix shape (plan Task 15a, test-first steps written):** the layer-weight
  structs gain a dense variant (device pointer + shape + `LxDtype`) beside
  `LsxNvfp4Weight`; the loaders resolve the same suffix in `raw` when `nv` has no
  record and accept EITHER encoding as "loaded"; the inference pipelines dispatch
  per projection — NVFP4 → `RunLxNvfp4Gemm`, bf16 → `gemv::RunLxGemmVec`. Fixed
  geometry either way, so R3 holds within the target group. The NVFP4 path must
  stay byte-identical (its gates are the proof).
- **Scope:** phi-4 and Qwen3.5-9B first (the Branch-2 slice); the other families
  need the same change before a bf16 profile of them is loadable.
- **Closed by (2026-11-28, branch `build/ampere-aot-sm86-sm87`):** one shared
  dispatch, `lsxcommon::RunWeightGemm` (`lsx_weight_gemm.{h,cu}`), takes the
  NVFP4 handle and the dense handle of one projection and answers with the
  encoding the tree holds — NVFP4 keeps the identical `RunLsxNvfp4Gemm` call,
  dense goes to `gemv::RunLxGemmVec`. `gemv::DenseWeight`
  (`{d_data, rows, cols, LxDtype}`) is the handle the layer structs carry beside
  `LsxNvfp4Weight`. Every `loaded` test now accepts EITHER encoding, and every
  loader uploads the raw planes as BF16 (`CvKind::kBf16Raw`, a passthrough) when
  the tree has no `*_nvfp4.arrow`. Three families wired: phi (`qkv/o/gate_up/
  down`), qwen (both block types + the MLP split + the dense embed/head edges)
  and dory (`qkv/g/o` and `gate_up/down` mixers; `ConvertDoryModel` gained the
  `CodecProfile` parameter lsxforge now passes).
- **Also fixed on the way:** `RunLxGemmVec` supported only MATCHING operand
  pairs, so `kBF16` weights over the pipelines' FP16 activations fell through to
  `cudaErrorNotSupported` (the first live bf16 run failed with
  `SelfCheck failed: operation not supported / prefill`). The mixed pair
  `kBF16 × kF16` is now instantiated in both `RunLxGemmVec` and
  `RunLxGemmVecWT`, and `test_lsx_gemv` pins it as BIT-IDENTICAL to the
  `kF16 × kF16` call on the same values — a numeric-mode change would show there.
- **Measured (canonical gate, real weights, RTX 5090, `linux-debug`):**
  ```
  phi-4   bf16  top1_tok=12366 'Paris'  x3  logits_hash=50215d8d9e52acda
  qwen3.5 bf16  top1_tok=11751 'Paris'  x3  logits_hash=3c377d3739150430
  dory 4b bf16  top1_tok= 6993 'Paris'  x3  logits_hash=90c751f26da60c9f
  ```
  Each hash is identical across its three cycles (the driver asserts it), and
  each tree's top-1 token equals the NVFP4 profile's — the storage encoding moves
  the hash, the answer does not (numeric-contract §1.1 item 4 as amended). The
  NVFP4 goldens are unchanged by the same build (phi-4 `cf51b9bbd5c913dd`,
  qwen `a2af669548e59c73`), which is what keeps the dual dispatch honest.
  Recorded in `models/*/*.json` (`profiles.<name>.gates.selfcheck`). The dory
  bf16 tree is 7 584 MiB resident — the reason the profile exists.
- **Not a defect, for the record:** `lsxbenchmark --model <path> --selfcheck`
  frames the prompt through `BuildPromptInputIds` (ChatML), and phi-4 *echoes*
  the fragment in that frame — the torch reference does the same (top-1 `The`,
  logit 44, continuation `The capital of France is Paris`). That is why the
  canonical probe is raw BPE (`selfcheck_frame_prompt: false`), and why the CLI
  path is not the gate.

### A3.14. `test_qwen_dense_fused_linear_attn` fails with `cudaErrorInvalidValue` (2026-12-03) — **CLOSED 2026-12-11**

The full-layer synthetic fixture set `linear_num_key_heads`,
`linear_key_head_dim`, `linear_num_value_heads` and
`linear_value_head_dim`, but not `AttnGeometry::hidden_size`.
`RunAttnLinearAttention` reads `H = geo.hidden_size`; the default value is zero,
so its `H <= 0` guard correctly returned `cudaErrorInvalidValue` before any
kernel ran. The production guard was right and was not changed.

- RED reproduced on the RTX 5090: the full-layer case failed `1 == 0` at
  `geom nk=2 kd=8`; the other two cases passed (37 469 / 37 470 assertions).
- Fix: the fixture sets `geo.hidden_size = H`, matching the buffers it
  allocates and the `H = nk * kd` documented in the same lambda.
- GREEN: 3/3 cases pass. This is a fixture repair, not a kernel change; the
  real-weight row was already green.

The target's missing build rule is the separate infrastructure item, now
covered by `test_ctest_build_rules`.

## `A3.15` test_gemma_moe_model — synthetic fixture vs the frozen geometry

Measured 2026-12-05, and confirmed identical with the CUDA 13.5 branch stashed, so it
is not a regression from that work.

```
[gemma4-26b-a4b] geometry mismatch: hidden_size: expected 2816, got 64
[gemma-model] geometry validation failed for /tmp/gemma4_model_test/out
```

Three of the four cases fail at `model->Load()`. The test builds a synthetic
converted tree at `hidden 64` and the class now validates against its frozen passport
(2816), which is the `test_model_independence_guard` geometry freeze doing its job —
so the fix belongs in the fixture (use the passport's geometry, or declare the row a
geometry probe), not in the validator.

## `A3.16` the batched-copy facade did not compile at the CUDA 12.6 floor

Measured 2026-12-08 on the Jetson Orin NX 16 GB (CUDA 12.6, nvcc V12.6.68). Every
build died in `libs/lsxcommon/src/batch_copy.cpp`:

```
libs/lsxcommon/include/lsxcommon/batch_copy.h:90:27: error:
    'cudaMemcpySrcAccessOrder' has not been declared
```

**Root cause.** `d7bd6f37` (2026-12-05, authored on CUDA 13.5) guarded the *body* of
`RunBatchCopy` with `#if CUDART_VERSION >= 13010` and left the comment "Anything
older — the Orin's 12.6 — takes the loop below", i.e. the fallback was designed. But
the CUDA-13-only type stayed in the facade's **interface** (`batch_copy.h:90,109`,
`batch_copy.cpp:39`), and `batch_copy.cpp` is plain host code compiled
unconditionally, so the whole `lsxcommon` library went red. Measured:
`cudaMemcpySrcAccessOrder` is absent from `/usr/local/cuda-12.6/include`, present
from the 12.8 driver API and the 13.1 runtime.

**Why nothing caught it.** `test_cuda_toolkit_guard` never included
`batch_copy.h`, and the tree had not been built on this board since 2026-12-04. The
second layer was the same class: that guard drove `cudaMemcpyBatchAsync` behind a
*runtime* `SKIP`, and a runtime skip cannot protect a body that does not compile.

**CLOSED** in the same session (`9219d8c5`): the facade owns its vocabulary
(`enum class BatchCopyOrder {kStream, kDuringApiCall, kAny, kInvalid}`), the CUDA
type appears only inside the versioned arm, mapped by a total `ToCudaOrder`, and the
guard includes `batch_copy.h` **unguarded** — that include is the regression test.
`RunBatchCopy` has no production call site, so the blast radius was the facade and
its two tests.

## `A3.17` `test_int8_quant.cu` hangs nvcc on aarch64 — a device-free TU given to the device compiler

Measured 2026-12-08: `cudafe++` at 99 % CPU on `tests/test_int8_quant.cu` for
**8 h 40 min** with no output, on a 4-core board. `ninja` prints a progress line only
when a step FINISHES, so a hung build and a slow build are indistinguishable from the
outside; the session that hit it had no way to tell which target was stuck. Confirmed
pre-existing: the file at `HEAD` reproduces it (`timeout 180 nvcc … orig_int8_quant.cu`
→ Terminated).

**Root cause.** The file contains **zero** device code (`grep -c
'__global__\|<<<\|__device__'` → 0); it exercises `cudaMalloc`/`cudaMemcpy` and calls
the launch wrapper `RunInt8QuantizePerChannel`. It is a `.cu`, so nvcc runs its device
front end on it — once per architecture in `LSX_CUDA_ARCH` (`86;87` = twice).

**This rule is already written down.** The comment above `test_muse_kernels_cu` in
`tests/CMakeLists.txt` records the identical failure (>900 s per `--generate-code`
pass, against 6 s through the host compiler) and ends with the rule: *"a device-free
test TU belongs to the host compiler."* `tests/test_muse_dense_kernels.cpp` proves it
works — it uses `__float2half`/`__float2bfloat16` from a `.cpp`.

**Closed 2026-12-11.** `tests/test_int8_quant.cu` is now
`tests/test_int8_quant.cpp`, registered through `lsx_add_test(NAME
test_int8_quant LINK lsxcommon)`; it remains in the inference label group and
holds the GPU lock because the quantizer under test is CUDA code inside
`lsxcommon`. `test_infrastructure_guard` now fails if the `.cu` returns or the
target re-enters a `foreach(qt ...)` CUDA loop (RED on the old wiring, GREEN
after the rename). The compile command is `/usr/bin/c++` on
`test_int8_quant.cpp`; there is no nvcc/`cudafe++` step for this target. The
other wrapper-only `.cu` candidates remain a build-audit question, not a reason
to keep this known-stalling TU on the device compiler.

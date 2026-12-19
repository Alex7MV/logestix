# feynman-0-flash — GLM-5.3-Flash sibling (BF16 merged LoRA)

Source: `benchflow/Feynman-0-Flash` (613 GB BF16, 62 shards + 14.6 GB rank-32
LoRA `adapter/`, `architectures: ["Glm5NextForConditionalGeneration"]`,
`model_type: glm5_next`). Family `glm`, variant `feynman`, class
`Glm5NextFeynmanModel`, row `models/benchflow/Feynman-0-Flash.json`. The **same
text tower** as `zai-org/GLM-5.3-Flash` (45 layers: 34 KDA + 11 DSA, 288 experts
top-8, MTP layer 45 stored-not-applied), with its own passport namespace because
one namespace per registered model is the invariant (`glm_moe_feynman_constants.h`,
pinned against the parent in `glm_moe_flash_model.h`).

Artifact: `<artifact root>/benchflow/Feynman-0-Flash/nvfp4`, 183.07 GB on disk,
12 479 planes, `mask=35` (f32|bf16|nvfp4), `artifact.fb` sha256
`12913ba896b02577ed5a89bfbd708fad042d08e900e9de4389ad772b27dd6ae4`, verified
`declared_mask == actual_mask`.

The root shards are the **already-fused** model: 18 sampled tensors across every
class equal `bf16(dequant(GLM-5.3-Flash FP8) + LoRA_B @ LoRA_A)` at relL2 ≈ 1e-5
(99.999 % bit-exact BF16). `adapter/` sits outside the safetensors index and is
never read.

## Verified (2026-12-14, RTX 5090, linux-release-znver4-aocc)

| stage | result |
|---|---|
| convert | **pass** — BF16 routed/shared/DSA/dense sources quantize through the GPU NVFP4 codec; index records `model: "Feynman-0-Flash"`; 347 visual tensors skipped/counted |
| artifact verify | **pass** — 12 479/12 479 files, `problems=0`, deep 254 MiB |
| load / model | **pass** — synthetic convert→load; card-name refusal both directions (Feynman vs GLM-5.3-Flash) |
| kernels | **pass** (inherited `test_glm_moe_flash_kernels`) |
| SelfCheck | **PASS** — Paris ×3 bit-exact, `logits_hash 489da843260a38aa`, top-1 `785` |
| tool round-trip | **PASS** — native `get_weather {"city":"Paris"}` |
| MCP (JSON-RPC 2.0) | **3/3 byte-exact** (`exact=true` on all three) |
| CODE | **3/3** (after the `F2` echo-cut fix) |
| DET | **3/3** deterministic (3 runs each) |
| FSI | **3/3** |
| perf | **13.15 t/s** auto / **12.65 t/s** bit-exact, TTFT 1068.7/1099.81 ms, 190.2/187.79 W avg — seeded through the harness |

## Decode throughput pass (2026-12-18, branch `perf/feynman-flash-decode-throughput`)

**Result: 13.15 -> 28.81 t/s at the canonical 2048-token protocol (2.19x)** on
the RTX 5090, `LSX_CPU_MOE=` (automatic placement; two runs 28.81 / 28.794 t/s,
0.06 % apart, through `test_perf_baseline_feynman_0_flash_cpu_moe`). The device
rows are `test_perf_baseline_feynman_0_flash` with `LSX_CPU_MOE=off` (16.19 t/s
perf, 15.42 t/s r3). This is the **bit-exact** host path, not the faster
tolerance-class one: the 40.5 t/s `RowDotFast` variant was re-measured and
rejected because it fails FSI under automatic placement (see F4).

**Where the wall was (device placement, nsys `-t cuda`, 64 tokens + prompt = 83
steps, 4 661 ms window -> 58.3 ms/step profiled, 13.7 t/s):**

| term | per step | note |
|---|---|---|
| routed-expert H2D (all misses, copy stream) | 41.1 ms, 2.28 GB/step | 183.9 GB over the run at 56.6 GB/s (the Gen5 ceiling); 480 misses/step average on the 1 547-slot cache (42 MoE layers x 8 experts; 51.7 % hit rate over the run, first token 1 008 misses) |
| ALL GPU kernels | 15.3 ms (device routed GEMV 5.3, non-routed NVFP4 3.5, attention 2.1, hc 1.6, BF16 1.1, f16 GEMV 0.9, router 0.5, rest 0.3) | 1 224 ms over the run |

**What was done (each with a test first, tests in `tests/test_glm_moe_flash_kernels.cu`,
`tests/test_cpu_moe_hybrid_seam.cpp`, `tests/test_cpu_thread_pool.cpp`,
`tests/test_glm_moe_feynman_model.cpp`):**

1. **Host-CPU routed experts over the neutral hybrid seam** (`RunRoutedMoeHybrid`,
   bit-identical to the device chain on this family). The 164 GB routed set
   already lives in the pinned host slabs; the automatic placement computes the
   top-8 FFN (gated SwiGLU, 4096 -> 2048 -> 4096, no clamp as in the production
   batched chain) on the 80-thread host pool out of DDR5 while the GPU runs the
   shared expert. `LSX_CPU_MOE=off` keeps the canonical device path bit-exact
   (hash `489da843260a38aa` unchanged); `all-cpu` and the automatic placement
   both reproduce that hash. The exact host dot streams at ~155 GB/s at 2048
   tokens (the tolerance-class `RowDotFast` reached 261 GB/s but is not
   token-safe on this family).
2. **Fill-once device cache + staging policy.** The 1 547-slot device cache is
   filled with the most-routed repeat-miss experts (one per MoE layer, staged
   asynchronously on a side stream under the host FFN) and then frozen: the
   cache reaches 1 539 experts in ~40 tokens and holds ~28 % of placements on
   the GPU for the rest of the run, with zero further PCIe traffic. The device
   cache gained an O(1) linked-list LRU and a full `Reset()` (per-call
   deterministic residency + route counters, which is what keeps the R1
   class reproducible across repeats).
3. **Seam join stream-ordered.** The GPU half's weighted sum, the CPU row's
   H2D and a device f32 add are enqueued on the compute stream: no D2H, no
   `cudaStreamSynchronize`, no host-side add per layer (was ~55 us of serial
   off-GPU latency per layer). Verified bit-identical against the host add.
4. **Dense MLA attention kernel rewritten** (bit-identical to the reference
   schedule): the score pass reduced one position at a time with a block-wide
   shared-memory tree (9 `__syncthreads` per position); now one warp per
   position, the same reduction tree in registers + warp shuffles, the same
   `__fadd_rn`/`__fmul_rn` order (test: bit-exact vs the reference schedule for
   totals 1..512); the softmax exp/normalize runs on all 256 threads (the
   sequential `mx`/`psum` in thread 0 kept, since f32 sums are not associative).
   A separate warm 512-token window in the trace showed the dense MLA kernel
   cost ~6.94 ms/step at positions 448-512 (extrapolated ~28 ms/token at 2048);
   the kernel now measures 462 -> 33 us at 512 positions (test budget
   `glm_flash.mla_dense.decode`, 14x).
5. **`hc_pre_finalize_kernel` rewritten** (GLM-5.3-Flash / Feynman / DeepSeek V4
   shared kernel, bit-identical values): the 20-iteration Sinkhorn ran on 256
   threads with 40 block barriers while 4 threads worked (13.4 us of a 15.5 us
   call); now warp 0 only, one matrix element per lane, row/column sums by
   `__shfl_sync`, no barrier inside the loop, batched tile loads for the mixes.
   Kernel 12.4 -> 4.9 us; test budget `glm_flash.hc_pre.decode`.
6. **Thread pool pins one worker per PHYSICAL core from sysfs topology.**
   `CPU_SET(w * 2)` put half the 80 workers on SMT siblings of the first 40
   cores on this EPYC (41 distinct physical cores for 80 workers); the pinning
   now reads `thread_siblings_list` (one representative per sibling group) and
   pins the calling thread to core 0 for the duration of a `Run` (saved and
   restored). Pinned by a topology test.
7. MoE routing handoff uses the seam's prepared `RoutedMoeHandoff` (router
   ids/coeffs + f16 activation staged on a side stream) and the GPU's routed
   half runs through the existing expert-batch GEMV kernels.

**Remaining wall (2048 tokens, ~34.7 ms/token):** the exact host FFN is
~20.6 ms/token at ~155 GB/s (5.34 of the 8 routed experts per MoE layer on the
host at 33.2 % device-cache hits), GPU attention/hc/router kernels plus the
stream-ordered handoff/join make up the rest. The layer-to-layer dependency
chain (`attn_l -> FFN_l -> attn_{l+1}`) is strict, so the GPU's
attention/hc/router work and the host FFN cannot overlap. The tolerance-class
dot would halve the host term but changes logits enough to flip a gate answer,
so the remaining lever is a faster *exact* dot, not a looser numeric class.

**Rejected by measurement:**

- staging every MoE layer with the 1 547-slot cache (all layers, evicting): 34.3
  t/s at 2048 vs 40.2 with fill-once — evicting churns 40 copies x 14 MB per
  token over PCIe, and each copy reads the same DDR5 the CPU threads stream;
  staging every 2nd/3rd/4th layer: 37.0 / 37.1 / 37.3 t/s (intermediate,
  superseded by fill-once);
- running 160 SMT threads for the host pool: slower than 80 physical
  (probe 294 vs 330 GB/s; the bench `LSX_CPU_MOE_THREADS=160` 34.4 vs 64: 30.4
  t/s at 256 tokens — noisy, but no gain);
- four `dot_fast` variants and two dispatch shapes in a host probe (2-block
  unroll, software prefetch, gate/up split passes, per-expert down partials,
  streaming loads): all within +/-3 % of the production dot (291 GB/s);
- per-layer host timings showed phase A (gate/up) 0.25 ms and phase B (down)
  0.14 ms for 8 experts, both at the same ~290 GB/s as the probe — no single
  phase is pathological;
- **`RowDotFast` as the production host dot (re-tested 2026-12-19):** 40.5 t/s
  at 2048 tokens, but it is tolerance-class — all-cpu final-logits rel-L2 is
  0.166 and the automatic placement fails FSI. Rejected; the exact
  `RowDotShuffle` path stays, with the 28.81 t/s row;
- exact-dot micro-variants (8-lane scalar-chain accumulation, 16-lane
  gather-from-L1, 16x16 transpose, 16-row block): the 8-lane scalar chain was
  the fastest exact form on this host; the vector-transpose forms lost to
  gather/transpose overhead.

## Open

### `F4` Host-placement numeric class — **CLOSED 2026-12-19 (bit-exact)**

- **Status: closed. This family's host placement is bit-identical to the device
  chain, not an R1 approximation.** `RowDotShuffle` reproduces
  `nvfp4_gemv_math.cuh::GemvDotRow` at the device's KP split (one accumulator
  per lane, even-then-odd elements, plain non-contracted multiplies, the
  shuffle-down tree and the ascending KP sum), and `GlmFlashHostSwiGLU` indexes
  a 65 536-entry table of `g/(1+expf(-g))` computed once by the device expf
  (MUFU.EX2), so no host `std::exp` rounding is left.
- SelfCheck under `LSX_CPU_MOE=all-cpu` is bit-exact across 3 cycles with the
  **device** hash `489da843260a38aa`; the automatic placement's 2-token
  final-logits probe is `relL2=0`, `maxabs=0`, and FSI/CODE/DET/MCP are 3/3
  under automatic placement (all 11 model targets green, 2026-12-19).
- The tolerance-class `RowDotFast` variant was measured at 40.5 t/s at 2048
  tokens and rejected: all-cpu final-logits rel-L2 0.166 and FSI fails under
  automatic placement. The 28.81 t/s exact row is the production result.
- The generic `hybrid-cpu-expert` R1 class in `docs/numeric-contract.md` §1.2
  remains as declared for the other families; Feynman-0-Flash is its bit-exact
  instance.

### `F5` Kernel changes on the shared GLM-Flash / DeepSeek V4 path

- **Status: landed, gated by the real-weight SelfCheck hash `489da843260a38aa`
  (device) and the new kernel budgets.**
- `flash_mla_attn_kernel` (dense MLA decode): reference-schedule bit-exact
  rewrite (warp-per-position score tree, parallel softmax exp), 462 -> 33 us at
  512 positions. The sparse (indexer-selected) MLA kernel is untouched.
- `hc_pre_finalize_kernel` (DeepSeek V4 shared HC block): warp-0
  shuffle-Sinkhorn, 12.4 -> 4.9 us; values unchanged (tolerance test against
  the reference schedule in `test_glm_moe_flash_kernels`, plus the real-weight
  SelfCheck hash).
- `RunGlmFlashGeneration` gained the `GlmFlashHybrid*` session handle; the
  hybrid context is owned by the model (`Load` creates / `Unload` frees; a
  thread-pool leak test lives in `test_glm_moe_feynman_model`).

### `F1` Goldens are template-derived (source arch unregistered in transformers 5.15.1)

- **Status: open, no local fix.**
- `glm5_next` has no model class in transformers 5.15.1 (`AutoConfig.for_model`
  refuses it), exactly as for the parent `glm-5.3-flash`, so the BF16 source
  cannot be executed for a golden capture. `tests/fixtures/{fsi,code,det,mcp}/feynman-0-flash.json`
  are captured with `tools/{fsi,code,det,mcp}_capture.py` (`--template-only` /
  `--template-golden` / tokenizer-only) from the checkpoint's own tokenizer and
  chat template; `expected` is each prompt set's canonical answer and `source`
  records the deviation. All four `input_ids` arrays are byte-identical to the
  parent's goldens because the tokenizer files are md5-identical and the
  template renders the same frames on the served conversation surface.
- A source-faithful golden needs a `glm5_next` implementation (or the vendor
  stack) on this host; re-capture with the same command when that exists.

### `F2` Shared CODE prompt-echo cut kept a hallucinated second `</think>` (2026-12-14) — **CLOSED**

- **Status: closed in the same session.** The first CODE run read 2/3:
  CODE-TEST-01 had the model emit the correct JSON right after its reasoning
  close, then echo the prompt and degenerate into a loop that emitted a second,
  hallucinated `</think>` with a mutated key (`fragments` for `leaf`).
  `CutPromptEcho` resolved "after the last reasoning close" before cutting the
  echo, so the mutated tail shadowed the real answer; the CODE harness also
  carried a private stale copy of the cut instead of the shared
  `selfcheck::CutPromptEcho`.
- **Fix (test-first):** the shared cut truncates at an echo occurrence that
  follows a reasoning close *before* selecting the answer; `code_selfcheck.cpp`
  now uses the shared implementation; the case is pinned in
  `test_code_selfcheck` and all 132 committed CODE goldens re-extract unchanged.
  Post-fix CODE 3/3 on real weights; MCP and DET re-run green on the rebuilt
  binary.

### `F3` `lsxstorage` had no optimization flags (build defect, found during conversion)

- **Status: closed in the same session.** `lsxstorage` (which owns the SHA-256
  write-ledger hash over every artifact byte) did not link `lsx_tune`, so it
  built at `-O0` in the Release preset and capped artifact writes at ~45 MB/s in
  the writer thread. Added `target_link_libraries(lsxstorage PRIVATE lsx_tune)`;
  the same hash measures ~258 MB/s at `-O3` in isolation, and the Feynman tree
  (171 GB) converted in ~19.5 min end to end.

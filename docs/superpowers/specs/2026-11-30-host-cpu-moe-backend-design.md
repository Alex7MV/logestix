# Host CPU AVX-512 routed-expert backend + hybrid CPU/GPU streaming — design (stage 1)

Date: 2026-11-30
Status: draft for operator approval
Owner: operator (numeric contract, product direction); engineering enforces
Scope of stage 1: **decode only.** Prefill, a GPU-less stack and a residency
policy for trees larger than RAM are named non-goals with their hooks.

---

## 1. Intent

Today every large MoE family in this tree runs the same contour: the router
lands on the GPU, its top-k ids are read back to the host, each id is resolved
into a device-slot LRU, and every miss is 6 × `cudaMemcpyAsync(H2D)` issued on
the compute stream **before** the expert's GEMV can start. So the wall clock of a
400B–1T model on a single 32 GB card is set by `experts_per_token × expert_bytes`
crossing PCIe 5.0 x16, not by arithmetic.

The machine already owns 768 GB of DDR5 and 160 Zen 4 threads that are idle
during decode. Measured on this host (2026-11-30, `/tmp/opencode/membw`):

| probe | result |
|---|---|
| DDR5 streaming read, independent accumulators | **281–305 GB/s** at 16–48 threads (37 GB/s at 1 thread) |
| NVFP4 expert GEMV (E2M1→f32 LUT, per-16 E4M3 scale, f32 FMA, row-per-thread seed) | **252 GB/s at 80 threads** = 0.098 ms for a 24.8 MB expert; 388 GFLOP/s |
| PCIe 5.0 x16 H2D (measured earlier, GigaChat audit 2026-09-24) | **56.8 GB/s**, exposed — no overlap |
| spin barrier, 80 threads | 6.9 µs (5.0 µs at 64, 2.7 µs at 32) |

**The ratio is 4.4×.** And the f32 arithmetic sits 3–6× inside the bandwidth
ceiling, so the CPU path can be *numerically honest* (dequant → f32, per-block
scale, f32 accumulation) and still be bandwidth-bound. That is the whole point:
the win does not have to be bought with a narrower numeric format.

The goal of stage 1 is to make the routed-expert FFN a **positioned workload**:
each expert of each layer is computed where its bytes already are — device slots
on the GPU, host-resident D4 (DDR5) experts on the CPU — with the two halves
running at the same time and nothing extra crossing the bus.

### 1.1 Where the bytes go today (measured, per token)

| model | routed bytes/token | @57 GB/s (PCIe) | @252 GB/s (DDR5) | measured now | GPU-side remainder |
|---|---|---|---|---|---|
| GigaChat4-708B-A41B (61 L × top-8, 24.77 MB/exp) | 12.1 GB | 212 ms | **48 ms** | 270 ms (3.71 t/s) | ~58 ms |
| Nemotron-3-Ultra-550B (48 L × top-22, 11.8 MB/exp) | 12.5 GB | 219 ms | **50 ms** | 562 ms (1.78 t/s) | ~343 ms |
| DeepSeek-V4-Pro-0813 (61 L × top-6, 37.1 MB/exp) | 13.6 GB | 238 ms | **54 ms** | 1299 ms (0.77 t/s) | ~1060 ms — **unattributed** |
| Mistral-Large-4-1T (71 L × top-4, 63.7 MB/exp) | 18.1 GB | 318 ms | **72 ms** | 961 ms (1.04 t/s) | ~643 ms — **unattributed** |

Two honest readings of that table, and they are not the same story:

- **708B and Ultra are copy-dominated** (78 % and 39 % of the token). The copy
  term is exactly what this design deletes. Predicted band, using 150–250 GB/s
  achievable: 708B **≈ 7–9 t/s** (from 3.71), Ultra **≈ 2.3–2.5 t/s** (from 1.78).
- **V4-Pro and Mistral-1T are not.** Their measured remainder (~1 s and ~640 ms)
  is larger than their whole PCIe term and has never been attributed. Their
  expert trees (822 GiB and > 750 GB) also exceed RAM, so part of it is NVMe.
  Stage 1 must *attribute* those two, not promise a factor. They are in the
  pilot set precisely because the neutral layer has to survive them.

---

## 2. Goals, non-goals, anti-goals

**Goals (stage 1)**

1. A neutral, model-agnostic host routed-expert FFN (`lsxcommon::cpu::moe`) that
   computes `Σ_k coeff_k · down(silu(clamp(gate·x)) ⊙ up·x)` for NVFP4 experts
   straight out of the host store, at ≥ 200 GB/s of streamed expert bytes on
   this host.
2. A hybrid driver that places each expert by residency and joins the two halves
   with a fixed, small handoff (≤ 3 host↔device transfers per MoE layer,
   ≤ 100 KB each).
3. Three real-weight pilots proving neutrality: **GigaChat4-708B** (near-total
   CPU), **Nemotron-3-Ultra-550B** (latent bridge, top-22, chunked batch),
   **DeepSeek-V4-Pro-0813** (hash router, tree > RAM).
4. Numeric: **R1 with mandatory top-1/top-5 parity on every gate**, declared and
   measured (§7.1). The GPU-only path stays R3, unchanged.
5. Instruments: per-token hit rate, streamed GB/s on each side, and where the
   remainder goes — so the next model's placement is a measurement, not a guess.

**Non-goals (stage 1)** — each has its hook designed in, none is built:

- Batched / chunked **prefill** on the CPU. (Hook: the compute core is
  row-parallel over `[N, K]`, so an `N > 1` variant slots in without an API
  change. Prefill stays token-by-token, as today.)
- **GPU-less inference.** Attention, norms, KV, router, head stay on the GPU.
  `cpu:*` is not a peer target group for inference in stage 1.
- **Residency policy for trees > RAM** (V4-Pro 822 GiB, Mistral-1T). Stage 1
  measures and logs; it does not decide admission/eviction for NVMe-backed sets.
- **Predictive prefetch** of the next layer's experts (complement B's second
  half). Gated behind a measurement (§6.9).
- Multi-GPU, tensor parallel, batch > 1 (unchanged by this design).

**Anti-goals** — a design that does these is a failure even if it is faster:

- A second numeric dialect per model. One host kernel layer, one declared
  tolerance, applied identically to all families.
- A CLI speed flag. Placement is an **automatic** policy derived from residency
  and measured throughput (§6.2); env knobs exist for tests only, per AGENTS.md.
- Pinning/`cudaHostRegister` of the expert set to make the CPU path work. Pinning
  361 GB starves the page cache and is what the current 708B load already pays;
  the CPU path reads through the cache instead (§6.4).
- Per-family copies of the CPU arithmetic. The three pilots must all reach the
  same neutral object.

---

## 3. Constraints that bind this design

From `AGENTS.md` and the skills, all of which the design must satisfy as written:

| constraint | how this design satisfies it |
|---|---|
| No `std::cout`/`printf` in `libs/` or `apps/` — spdlog/`lsxcommon::log` only | the CPU core logs through `lsxcommon::log`; `test_logging_guard` unchanged |
| `absl::` preferred in host-only C++; forbidden in headers reachable from `.cu`/`.cuh` | `cpu_moe.h` is reachable from `.cu` (pipelines include it) → plain `std::`, POD, no Arrow, no absl, no exceptions (§6.7) |
| `absl::StrFormat` is printf-style | all `%s`/`%d` |
| Arrow reads are mmap-only; writes atomic | the CPU path never opens an Arrow file directly — it consumes `ExpertStore` views (§6.4) |
| Device codegen from `LSX_CUDA_ARCH`; `CUDA_ARCHITECTURES OFF` | untouched; no new device target |
| One GPU workload at a time; device-labeled targets declare `RESOURCE_LOCK "gpu"` | the hybrid runs inside `RunUnderResidencyLock`; new GPU targets declare the lock; host-only unit tests stay `fast` and unlocked |
| One label per target, `SKIP_RETURN_CODE 4` when skip-capable, `lsx_add_test` only | §6.8 |
| Scope verification to what changed | guards (`linux-debug`) + the three models' own targets `-j1`; no label sweeps |
| No parallel subagents | the builder-check was done inline against this document |

**Numeric contract** (`docs/numeric-contract.md`) — §7.1 is an amendment request,
not an existing rule: `cpu:*` is explicitly "not an R3 relationship" with any
GPU today, and this design turns that into a declared R1 class instead of
leaving it undefined.

---

## 4. Approaches considered

**A — Host routed-FFN backend + residency split.** A neutral CPU object replaces
the "stage + GEMV" step; each expert is computed where its bytes already are:
device-slot hits on the GPU, the rest on the CPU. Deletes the copy term outright
and scales with RAM. Cost: a new numeric branch with its own gates, a serial
join per layer (stage 1), and a thin adapter in each large family.

**B — Prefetch only: arithmetic stays on the GPU, copies leave the critical
path.** Dedicated copy stream, double buffering, a predictor of the next token's
experts, deeper VRAM residency. Preserves R3 exactly (no new arithmetic) and
helps every model. Cost: **the ceiling is the bus itself** — even at 100 %
overlap the 708B floor is 212 ms/token ≈ 4.7 t/s, and the Ultra floor is 219 ms.
It cannot answer a 400B–1T question; it can only recover what overlap is left.

**C — Shrink the bytes instead of moving them faster.** 2–3-bit / codebook
encoding for cold experts, 4-bit for hot, an asymmetric format. Multiplies on top
of A and B. Cost: research line with real quality risk, a new converter and a new
codec profile; not a stage-1 place. It is a *format* decision (a hook for it: the
CPU kernel takes a `PlaneCodec`-tagged view, so a second codec is a second
kernel, not a second architecture).

**Decision (operator, 2026-11-30): A as the spine, B as a complement, C
deferred.** Rationale: the binding term for the models that matter is bytes
crossing PCIe — a ceiling B cannot lift and C does not address within this
horizon — while DDR5 on this host moves those same bytes 4.4× faster with f32
arithmetic still inside the bandwidth ceiling. B's cheap half (real concurrency
between the two halves, plus not copying what is already resident) is folded into
A by construction; B's predictive half is deferred to a measurement gate.

**Second decision (operator):** stage 1 = decode only. **Numeric:** R1 with a
declared tolerance **and** mandatory top-1/top-5 agreement on every gate.

---

## 5. The design

### 5.0 The shape in one picture (one MoE layer, one token)

```
            GPU stream                                   CPU pool (80 threads)
  ┌────────────────────────────────┐
  │ attention / norms / router     │
  │  → top-k ids, coeffs           │
  └───────────┬────────────────────┘
              │ ids+coeffs+x  (D2H: K*(4+4) + H*4 = 28.7 KB)
              ▼
  ┌────────────────────────────────┐   cold[]   ┌──────────────────────────────┐
  │ host: split by residency       │──────────▶ │ phase A: K_c × I rows        │
  │  hit[] = slot resident         │            │   gate·x, up·x → silu ⊙ →mid │
  │  cold[] = the rest             │  (barrier) │ phase B: K_c × H rows        │
  └───────────┬────────────────────┘            │   down·mid, ×coeff, += y     │
              │ hit[] (compacted ptrs)          └──────────────┬───────────────┘
              ▼                                                │
  ┌────────────────────────────────┐                           │
  │ GPU: batch GEMV over hit only  │                           │
  │  (same kernels, fewer experts) │                           │
  └───────────┬────────────────────┘                           │
              │ partial[H] f32 (D2H 28.7 KB)                    │ y[H] f32
              ▼                                                 ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ host merges (one add over H), H2D merged (28.7 KB) → shared expert (GPU)│
  └─────────────────────────────────────────────────────────────────────────┘
```

Per layer: **1 host rendezvous** (which already exists today — the router sync),
3 transfers totalling ≤ 86 KB, and the two halves genuinely concurrent.

### 5.1 The seam

The MoE block in every big pipeline is the same six steps. The reference
implementation is `libs/lsxcommon/src/gigachat_moe_inference_pipeline.cu`
lines ~624–680:

```
RunGigaChatRouterTopK                → d_idx, d_w
cudaMemcpyAsync(d_idx → h_idx) + cudaStreamSynchronize     ← the rendezvous
ResolveGcExperts(...)                                       ← staging on miss
RunLsxNvfp4GemmSeq1GemmVExpertBatch × 2 (gate, up)
swiglu_f16_kernel
RunLsxNvfp4GemmSeq1GemmVExpertBatch × 1 (down)
moe_weighted_sum_kernel
[shared expert on GPU, unchanged]
```

The design inserts **one** call where steps 2–6 are, taking the place of the
staging and the three GEMVs, and leaves the router, the shared expert and
everything around them untouched:

```cpp
// Replaces: resolve + 3 expert GEMVs + swiglu + weighted sum.
// Everything upstream (router, D2H of ids) and downstream (shared expert) is
// the family's own code, unchanged.
cudaError_t RunRoutedMoeHybrid(
    lsxcommon::cpu::moe::HybridContext &ctx,   // pool, policy, store view, counters
    cudaStream_t stream,
    const float *d_coeffs, int topk, const int *d_ids,   // router output, on device
    const __half *d_x, int hidden,                        // the f16 activation
    int intermediate, float swiglu_limit,
    float *d_out /* [hidden] f32, OVERWRITTEN (the callee initialises it) */);
```

- Family pipelines call it from their own TU, exactly like they call
  `RunLsxNvfp4Gemm...` today. No family keeps a copy of the arithmetic, and
  `test_model_independence_guard` keeps the neutral layer free of family names.
- `d_coeffs` already exists on device (`p.d_w`); the handoff copies it with the
  ids, so no new router code.
- **`d_x` is f16** because that is what the GPU path consumes; the CPU core
  expands it to f32 exactly. This is the first numeric boundary (§7.1).

### 5.2 The split policy (residency-based, automatic)

For each id in `topk`:

| condition | placed on | why |
|---|---|---|
| the id is resident in the device slot cache **and** the slot survives the layer | GPU | 44 µs of PCIe-free compute vs 98 µs on the CPU; also keeps the GPU path exercised, so the hybrid is a hybrid and not a disguised CPU engine |
| otherwise | CPU | its bytes are already in DDR5 |

Nothing is a static quota. On the 708B (2.5 % device hit rate) this degenerates
to "CPU does 97 % of experts", which is the correct answer for that card; on a
bigger-VRAM card the same code shifts work back without a config change.

Two guard-rails:

- **Minimum GPU batch.** If fewer than `kMinGpuExperts` (default 1) ids hit, the
  GPU batch is skipped entirely (no empty launch, no extra handoff).
- **Cold-path sanity.** If the CPU side would have to read more than
  `cpu_budget_bytes` for this layer (governor `kHostRam` shortfall), the ids are
  left to the GPU path unchanged — the old behaviour — and the shortfall is
  logged once. This is what makes the feature safe on a low-RAM box.

**Misses are never staged (admission decision).** With the split in place a
device-cache miss is not inserted: the expert is computed where its bytes already
are. Consequences, all deliberate:

- No insertion happens during a layer, so a hit chosen at split time cannot be
  evicted by a sibling before its GEMV runs — the "slot survives the layer"
  condition above is trivially satisfied, with no pinning machinery.
- The device cache therefore becomes a **static set filled by
  `PrewarmGcExpertCache` at load** — today that is path order (layer 1..N, expert
  0..), which on a 2.5 %-hit card is close to useless; on a large-VRAM card it is
  worth replacing with a frequency/heat admission policy, which is stage 4's
  residency work, not stage 1's.
- A cold expert costs the device cache nothing, so the cache never churns and the
  `max_retired`/`RetireSlot` machinery is not on the hot path at all.

The policy is **placement, and placement changes bits** (a different accumulation
order). §7.1 therefore requires the parity gate to be asserted at *both*
extremes (all-GPU, all-CPU) so a gate verdict can never depend on the policy.

### 5.3 The CPU compute core — numeric shape and determinism

One function, two phases, flat row-parallel — this is what produced the measured
252 GB/s, and it is what makes the result independent of pool size:

```
phase A: parallel-for over k∈[0,K_c), i∈[0,I):
    g = dot_f32(w1[k,i], x)    // NVFP4: nibble→E2M1 LUT, ×E4M3 per-16 scale,
    u = dot_f32(w3[k,i], x)    //        ×global, f32 FMA, row-owned
    g = round_f16(g)           // ← boundary 1: the device GEMV writes __half
    u = round_f16(u)           // ← boundary 2
    g = min(g, limit)          // dev::SwigluLimitElement, gigachat_moe_device_math.h:82
    u = max(min(u, limit), -limit)
    mid[k,i] = round_f16(silu(g) * u)             // ← boundary 3 (swiglu_f16_kernel)

phase B: parallel-for over k∈[0,K_c), h∈[0,H):
    d = round_f16(dot_f32(w2[k,h], mid[k]))       // ← boundary 4
    y[h] += coeff[k] * d                          // f32, ascending k
    // `y` is zeroed by the driver before phase B (overwrite semantics, §5.1)
```

Properties, each of which is a test (§6.8):

1. **Row ownership.** Every output element of every dot product is produced by
   exactly one thread, with a fixed sequential K order inside two accumulator
   lanes split by block parity. The result is **bit-identical for any pool
   size** — 1 thread and 80 threads produce the same bits. That is what R1
   determinism needs, and it is what stops the parity test from flaking.
2. **Two barriers per layer**, not per expert (122 per token on the 708B):
   0.84 ms at the measured 6.9 µs. Barriers are flat parallel-for join points,
   not per-expert synchronisation.
3. **The four `f16` boundaries are explicit and match the device.** The device
   path is: gate/up GEMV → `__half` (`lsx_nvfp4_gemv_expert_batch_kernel`
   accumulates in f32 and writes `__half`), `swiglu_f16_kernel` →
   `__half`, down GEMV → `__half`, then `moe_weighted_sum_kernel` accumulates
   `w[e] * (float)y[e]` in f32 over ascending `e`. The CPU core replicates all
   four rounding points and the same `k` order, so the *only* residual
   difference between the two paths is accumulation order (§7.1) — not dtype,
   not clamp form, not coefficient handling.
4. **Exact dequant.** E2M1 → f32 is a 16-entry table (exact); the per-16 scale is
   UE4M3 → f32 (exact); the global scale is f32. Dequant is therefore *exact*,
   not approximated — the same claim `nvfp4_codec.h` makes on the device.
5. **The pool never touches the store.** All `K` experts are resolved to POD
   views (§6.4) by the single-threaded driver *before* dispatch. `ExpertStore`'s
   documented "one consumer per instance" contract stays true (see risk R4).

### 5.4 The expert source — read through the page cache, never pin

The CPU core consumes a POD view derived from the store the family already has:

```cpp
// lsxcommon/cpu_moe_expert_view.h  (host-safe, no Arrow, no CUDA)
namespace lsxcommon::cpu::moe {

struct Proj {                     // one projection of one expert
    const uint8_t *packed = nullptr;   // E2M1, 2 per byte, [rows * cols / 2]
    const uint8_t *scales = nullptr;   // UE4M3, one per 16 along the *cols* axis
    float global_scale = 1.0f;
    int rows = 0;                      // N
    int cols = 0;                      // K
    bool ok() const { return packed && scales && rows > 0 && cols > 0; }
};

struct ExpertView {
    Proj gate, up, down;      // logestix order: gated 3-projection MLP
    int64_t bytes = 0;        // accounting only
};

}
```

Built from an `ExpertStore` entry (`host_w1/w3/w2`, the three scale pointers,
`w1/w3/w2_bytes`, `w1/w3/w2_global_scale`) plus the family's two geometry ints.
The neutral layer does not know which family produced it, which is why one
adapter per pilot (≈ 30 lines) is all a family needs.

**Storage policy for stage 1: mmap views, no `PinChunked`, no
`cudaHostRegister`.** Three reasons:

- The CPU path reads the *whole* routed set (97 % of experts on the 708B), so
  "pin the ones we might need" degenerates to "pin the model" — 361 GB of locked
  memory against 750 GB, which is exactly the mistake `open-tasks/…/gigachat4-708b-a41b.md`
  warns about for V4-Pro.
- The GPU staging path already pays the pin cost today; removing it from the
  GPU half and not re-adding it on the CPU half is the invariant.
- Page cache is shared with everything else on the box and evicts gracefully;
  locked memory does not.

Load-time behaviour: the routed set is **warmed** with sequential
`posix_fadvise(POSIX_FADV_WILLNEED)` per layer directory, bounded by the
governor's `kHostRam` lease, and the achieved warm fraction is logged
(`[cpu-moe] warm: 341 GB of 361 GB resident`). No fault-in on the critical path,
and no "first token reads 361 GB from NVMe" (the failure the GPU pin work
already documented at 35 s TTFT).

**Pinning is switched off when the hybrid is active, not merely not added.**
`LoadGcExpertStore` (and the equivalent in the other two pilots) calls
`PinChunked<kStream>()` unless `LSX_EXPERT_PIN=0`; with the CPU path owning the
large majority of experts, that pin is 361 GB of locked memory contending with
the very page cache the CPU path reads from — and it is what makes the 708B's
load take 74–227 s. The hybrid therefore runs the store **unpinned**, which is a
load-time win on its own. The GPU staging ring keeps working from mmap (it already
supports that path), and the only thing that degrades is the copy source
(`cudaMemcpyAsync` from pageable memory), which matters only for the ≤ 2.5 % of
experts the GPU still stages — and those come from the prewarmed set, not from a
fresh fault.

Large-page advice (`madvise(MADV_HUGEPAGE)` on the mapped ranges) is applied
where the mapping is anonymous; for file mappings the achieved THP is logged as
an instrument, not assumed — the 252 GB/s figure came from a hugetlb-advised
buffer and the file-mapped number is a task-1 measurement.

### 5.5 The join — one rendezvous, three small transfers

Deliberately **synchronous per layer in stage 1**, because the rendezvous already
exists today (the router sync) and adding a second one would be a net loss:

1. `D2H`: ids (K×4) + coeffs (K×4) + f16 activation (H×2) — 16 + 32 + 14 336 B.
2. Split on the host; CPU phases; GPU batch over the hit subset (concurrently).
3. `D2H`: GPU partial sum (`H×4`), then the host merges the two partials, then
   `H2D` the merged `H×4`.

Total per layer **86 KB**, vs ~198 MB of expert H2D for the same layer today on
the 708B. A single extra 28.7 KB copy is ~0.5 µs at 57 GB/s; 61 layers ≈ 30 µs
per token. The merge is on the host because it costs H adds and removes any need
for device-side spin-waits on host-written flags.

**Stage 2 lever, explicitly not built here:** flagged memory
(`cudaHostAllocMapped` + `cuStreamWaitValue32`) lets the device continue without
the host touching the merge, and then layer *n*'s CPU work overlaps layer
*n+1*'s GPU work. Modelled benefit: min(CPU, GPU) per layer instead of
CPU + GPU — on the 708B that is 58 ms instead of ~110, i.e. a further ~1.9×.
The reason it is not stage 1: it multiplies the failure modes (stale-flag hangs,
abort during a pending wait) before anything has proven the base path. It is
listed with its acceptance test (R8) so it is a decision, not an omission.

### 5.6 The thread pool

New `lsxcommon::cpu::ThreadPool` (no OpenMP — the tree has none and this design
does not introduce a toolchain dependency):

- N persistent workers, `N = physical cores` (80 here), capped by
  `LSX_CPU_MOE_THREADS` for tests; `nproc`-derived topology, one thread per
  *physical* core, `sched_setaffinity` to the first SMT lane.
- One operation: `Run(begin, end, fn)`, a **static** partition (each worker gets
  a fixed contiguous range) plus a reusable spin-then-park barrier (spin ~200 µs,
  then futex) — measured 6.9 µs at 80 threads while spinning.
- One instance per engine, owned by the model that needs it, sized at `Load()`
  from `ResourceGovernor::hardware().cpu_cores`; destroyed at `Unload()`.
- **No shared mutable state in the kernel layer.** The pool's only contract is
  "call `fn(i)` for every `i` in `[begin, end)`, exactly once". Every
  determinism guarantee comes from the *callers* writing disjoint outputs.
- Abort: `Run` takes an optional `const std::atomic<bool>*`, checked once per
  worker per chunk, so `cooperative_cancel` still stops within one expert
  (risk R6).

**Test pool sizing.** `linux-debug` runs the ~171 `fast` targets at `-j24`, and a
`fast` CPU test that spins up 80 workers would starve every neighbour. Host-only
tests therefore default to `LSX_CPU_MOE_THREADS=8` (set in the target's own ctest
`ENVIRONMENT`), and the determinism test asserts bit-identity across 1/8/64 by
sizing the pool explicitly. Only the `inference`/`selfcheck`/`perf` targets get
the physical-core pool, and they already hold the GPU lock, so they cannot
overlap with anything else.

On a host with no AVX-512 (the Jetson and Windows/5060 Ti boxes) the compute core
falls back to a scalar loop; the pool is then simply not worth starting and the
policy leaves everything on the GPU. `hw::TargetFromCpuFeatures` already names
that target and `exec::ExecPlan` is where the row goes.

### 5.7 Code placement, dispatch and guards

| piece | file | notes |
|---|---|---|
| POD views + pool + policy types | `libs/lsxcommon/include/lsxcommon/cpu_moe.h` | reachable from `.cu`: POD/`std::` only, no Arrow, no absl, no CUDA |
| AVX-512 NVFP4 GEMV, swiglu, accumulate | `libs/lsxcommon/src/cpu_moe_gemv.cpp` | `__attribute__((target("avx512f,avx512vl,avx512bw,avx512dq")))` per function + `__builtin_cpu_supports` dispatch, so the **debug preset without `-march=znver4` still gets the fast path** and a non-AVX-512 host gets the scalar one |
| thread pool | `libs/lsxcommon/src/cpu_thread_pool.cpp` | pthread/`std::thread`, affinity, abort |
| store→view adapters + split + counters | `libs/lsxcommon/src/cpu_moe_hybrid.cpp` | the only TU that includes CUDA |
| one adapter per pilot family | in each family's existing `*_moe_expert_cache.cpp` | `ExpertView` from that family's `ExpertStore` instantiation; no arithmetic |
| execution capability row | `libs/lsxcommon/include/lsxcommon/exec_dispatch.h` + `src/exec_dispatch.cpp` | `bool cpu_avx512_expert_gemv; int cpu_threads_default; bool cpu_moe_hybrid;` — raw `__builtin_cpu_supports` checks stay inside `exec_dispatch.cpp`, per `test_exec_dispatch_guard` |

Guards that must be extended in the same commit (not after):

- `test_model_independence_guard` — the neutral layer must not name a family; the
  seam must be reached from each pipeline through `cpu_moe.h`.
- `test_infrastructure_guard` — `cpu_moe_gemv.cpp` may not spell `_deps` paths;
  the AVX-512 target attribute must not leak into `CMAKE_CXX_FLAGS`.
- `test_exec_dispatch_guard` — CPUID checks live in one file.
- `test_ctest_labels_guard` / `test_manifest_sync` / `test_code_naming_guard` —
  new targets and file names.
- `test_logging_guard` — the pool's diagnostics go through `lsxcommon::log`.

### 5.8 Targets (stage 1)

| target | label | lock | what it pins |
|---|---|---|---|
| `test_cpu_moe_gemv` | `fast` | — | dequant exactness against `nvfp4_codec.h`; GEMV against a scalar reference; **bit-identity across pool sizes 1/8/64**; the f16 boundary at swiglu |
| `test_cpu_thread_pool` | `fast` | — | static partition covers `[begin,end)` exactly once; abort path; no oversubscription |
| `test_cpu_moe_hybrid_split` | `fast` | — | split/compaction for 0 % / 50 % / 100 % hit sets; coefficient mapping; k-order preservation; budget shortfall falls back to GPU |
| `test_host_moe_parity` | `inference` | gpu | synthetic full-geometry model, three runs: all-GPU (R3 reference), all-CPU, auto — top-1 identical, rel-L2(logits) printed and asserted against the declared bound |
| `test_<pilot>_cpu_moe_selfcheck` × 3 | `selfcheck` | gpu | real weights, env `LSX_CPU_MOE=1`: SelfCheck ×3 bit-exact **within** the hybrid path, top-1 `Paris`, and the logits hash recorded |
| `test_perf_baseline_<pilot>_cpu_moe` × 3 | `perf` | gpu | a *separate* seeded row; the canonical row is not rewritten until the hybrid wins, which is a stage-3 decision |

Every GPU-labeled target declares `RESOURCE_LOCK "gpu"`; the three `fast` ones do
not, per the labels guard. No `.cu` targets are added, so `CUDA_ARCHITECTURES`
and `LSX_CUDA_ARCH` are untouched.

---

## 6. Numeric contract (amendment request)

### 6.1 The declared class

`docs/numeric-contract.md` §1.1 item 4 states `cpu:* ↔ any GPU` is *not* an R3
relationship. That is true and it leaves the hybrid undefined. The amendment
declares a new row:

| profile | class | guarantee |
|---|---|---|
| `<model>@nvfp4` (GPU only) | R3, unchanged | bit-identical `final_logits` across ≥ 3 runs and across `{sm_120, sm_121}` |
| `<model>@hybrid-cpu-expert` | **R1 + gate parity** | deterministic per run (row-owned accumulation ⇒ bit-identical for any pool size); `rel-L2(final_logits)` vs the R3 reference ≤ **declared bound**, printed by the test; **top-1 and top-5 identical** on every gate prompt; FSI/CODE/DET/MCP verdicts identical to the GPU-only run |

The bound is a measured number, not a promise: the target is ≤ 1e-4 rel-L2
(the two paths differ only in accumulation order, because dequant is exact and
the f16 boundaries are replicated), and the **acceptance** threshold is 1e-3.
The first real-weight run writes the achieved number into the report and the
bound is tightened to it afterwards — a bound that is never approached is a bound
nobody measures.

### 6.2 Why the parity is asserted at both extremes

Placement changes accumulation order, so a gate that reads goldens would drift
with the policy. The parity test therefore asserts equality of *verdicts and
top-k* across all-GPU, all-CPU and auto, and the goldens are captured under the
auto policy of the machine that ran them. A future card with different VRAM
changes the placement and must not change a verdict — that is the property being
bought.

### 6.3 What this does *not* claim

- No bit-identity with the GPU path (that is `cpu:*` vs `nvidia:*`, different ISA
  and different reduction geometry).
- No cross-host bit-identity: two hosts with different physical core counts may
  partition rows differently — but since each row is owned by one thread with a
  fixed K order, the *bits do not change*; this is a claim to be verified in
  task 1 rather than assumed (see risk R2).

---

## 7. Complement B, scoped to stage 1

Built by construction, costing nothing extra:

- The GPU's hit-subset GEMV and the CPU's cold-subset phases run **at the same
  time** — the CPU dispatch happens after the host split, while the GPU batch is
  still queued on the compute stream.
- The shared expert, the norms and the attention of the next layer stay on the
  GPU stream with no host involvement between them, so a small amount of
  intra-layer overlap survives from the existing deep queue.
- Nothing that is already resident is copied: today a hit costs 0 H2D but still
  costs the resolve; now a hit costs a compacted pointer.

**Not built (measurement gate R9):** predicting the next layer's misses and
prefetching them into device slots. Its economics are entirely a hit-accuracy
question — a prefetch that misses 40 % of the time pays its own copy cost plus
evictions, and Kimi's LFU experiment (2026-09-14) is the cautionary precedent in
this repo. The gate: measure the 2-gram/top-k recurrence of a real 2048-token run
on the 708B and Ultra; build only if accuracy ≥ 60 % *and* the predicted slots do
not evict the working set the CPU path just read from DDR5 (which on the 708B is
everything, so the plausible answer is "no" — a prediction that would have helped
has already been made unnecessary by the split).

---

## 8. Acceptance — definition of done for stage 1

1. **Neutral layer exists and is gated**: all four host-only/inference targets in
   §5.8 green, including bit-identity across pool sizes.
2. **708B**: hybrid decode **≥ 6.0 t/s** (from 3.71), Paris SelfCheck ×3
   bit-exact, top-1 identical to GPU-only, all nine stage verdicts unchanged
   (the two known `I3` reds stay the same two reds — no new red, no accidental
   green).
3. **Ultra**: hybrid **≥ 2.3 t/s** (from 1.78), top-1 parity, latent bridge and
   the top-22/chunked batch path covered by its kernel tests.
4. **V4-Pro**: hybrid **≥ 0.9 t/s** *and* a written attribution of its ~1 s
   remainder into {copy, host staging, NVMe, kernels}. If attribution shows the
   CPU path cannot help it, that is a valid stage-1 result and the report says so.
5. **Instruments**: per-token lines for `hit_rate`, `cpu_bytes`, `cpu_gbps`,
   `gpu_gbps`, `barrier_ms`, `page_cache_hit` — logged at `info` once per run,
   not per token.
6. **Guards**: `ctest --preset linux-debug` green (the ~171 fast targets,
   `test_manifest_sync` included), plus `-R "<pilot>"` `-j1` per pilot. Label
   sweeps are **not** run (infrastructure sweeps are for infrastructure work;
   this is scoped to three named models and one new layer).
7. **Docs**: numeric-contract amendment merged, `docs/MODELS.md` regenerated,
   three perf rows seeded, one open-tasks row per model with the measured band,
   and one `docs/model-reports/` entry for the layer itself (not per model).

If (1)–(4) hold but the numbers land below the bands, that is a **result to
report**, not a failure to hide: the bands came from a bandwidth model whose
inputs are measured (252 GB/s, 57 GB/s) and whose *achievable* fraction is not.

---

## 9. Staging into tasks

Five phases; the plan writes the tasks. Named here so the shape is agreed:

| phase | content | exit |
|---|---|---|
| 1. numeric core (host-only) | pool, `ExpertView`, AVX-512 NVFP4 GEMV + swiglu + accumulate, scalar fallback, dispatch row | `test_cpu_moe_gemv`, `test_cpu_thread_pool` green; measured GB/s per expert written down |
| 2. hybrid driver + first seam (708B) | split policy, handoff, `RunRoutedMoeHybrid`, 708B adapter | `test_cpu_moe_hybrid_split`, `test_host_moe_parity`; 708B SelfCheck in hybrid mode |
| 3. neutrality proof (Ultra, V4-Pro) | two more adapters; latent bridge; hash router; > RAM tree behaviour | both SelfChecks green, top-1 parity, attribution of the remainder |
| 4. instruments + residency | counters, warming policy, page-cache accounting, the > RAM decision table | the log lines of §8.5 + a written table |
| 5. perf, report, docs | three seeded rows, the layer's report, numeric amendment, `MODELS.md`, open-tasks rows | §8 closed |

Phase 2 is the first point where a model gets faster; phases 3–5 are what make it
a *layer* instead of one model's trick.

---

## 10. Risks

| id | risk | mitigation / kill criterion |
|---|---|---|
| R1 | page-cache thrash: the CPU path reads 12 GB/token while the GPU also reads, on a 361 GB tree with 750 GB RAM | sequential per-layer access; `fadvise(WILLNEED)` warming at load; log `page_cache_hit`. **Kill:** if a 2048-token run shows the achieved rate decaying below 100 GB/s, the residency policy (non-goal) becomes mandatory before promoting the feature |
| R2 | determinism across pool sizes is claimed by construction, not yet proven | task-1 test asserts bit-identity 1 vs 8 vs 64 vs 80 threads on real expert bytes; if it fails, the accumulator split is fixed by shape (already is) and the failure is a real bug |
| R3 | debug preset has no `-march` ⇒ generic code | per-function `target("avx512…")` + `__builtin_cpu_supports`; a `fast` test asserts the fast path is selected on this host and the scalar path still passes |
| R4 | `ExpertStore` is documented as single-consumer; the hybrid now has two | **the pool never touches the store**: the driver resolves all K views before dispatch, single-threaded; a guard test forbids store access from inside `Run` |
| R5 | 122 barriers/token at 6.9 µs = 0.84 ms, plus wake latency if the pool parks | spin-then-park; the measured figure is the spinning case. **Kill:** if `barrier_ms` exceeds 3 ms/token, merge phase B across two layers or move to a work-stealing pool |
| R6 | abort/cancel during CPU compute delays teardown | `Run` checks the abort flag per chunk; covered by the existing `cooperative_cancel` plumbing per model |
| R7 | host power is invisible: `avg_power_w` is the GPU only, so a CPU-heavy run reports a *lower* total than it spends | instrument debt, declared: log host package energy where exposed (`amd_energy`/`hwmon`), and never compare hybrid rows to GPU rows on power |
| R8 | the stage-2 flagged-memory join could deadlock or hang on a stale flag | out of scope, but its acceptance test is pre-declared: a hang must be bounded by a device timeout, and abort must complete with a pending wait |
| R9 | predictive prefetch might have helped and is deferred | explicit gate: recurrence ≥ 60 % on a real 2048-token run; the plausible answer on the 708B is "already unnecessary" |
| R10 | the 708B's 2.5 % hit rate means the "hybrid" is really CPU-only there, so the GPU half of the code is barely exercised on the flagship pilot | the parity target runs all three modes, and Ultra (661/55 296 slots) is the same story — a bigger-VRAM box is the only real exercise, so the split test owns it synthetically at 0/50/100 % |

---

## 11. What is left to the builder

Decide freely, with the reason written into the code:

- The exact `Run`/chunk granularity inside the pool, and whether phase A/B are
  fused for small `I` (a family with `I = 512` and `K = 22` has 11 264 rows in
  phase A — still plenty).
- Whether the store→view adapter becomes a template on the entry type (the
  probes say yes: the six pointers and three floats are field-identical across
  the three pilots' entries) or three explicit functions.
- Where the per-token counters live (model vs context) and their exact names.
- The warming granularity (per layer directory vs per file range) and whether
  the warm is bounded by a wall-clock budget or by the governor lease.
- How `test_host_moe_parity` builds its synthetic full-geometry model (the
  existing per-family fixtures and `tests/test_synth_checkpoint.h` primitives
  are available; a new borrow across families is forbidden by
  `test_model_suite_guard`).

Do **not** decide without the operator: the numeric bound in §6.1 (a measured
number, to be ratified), any change to a canonical perf row, and anything that
moves prefill or the GPU-less stack into scope.

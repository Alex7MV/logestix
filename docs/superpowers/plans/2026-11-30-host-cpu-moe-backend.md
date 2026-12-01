# Host CPU AVX-512 routed-expert backend + hybrid CPU/GPU streaming — implementation plan (stage 1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Repo rule override:** `AGENTS.md` §Autonomous Mode forbids Task/parallel subagents. Use `executing-plans` (native, in-session) regardless of the recommendation above.

**Goal:** Make the routed-expert FFN a positioned workload — each expert of each layer computed where its bytes already are (device slots on the GPU, host DDR5 experts on an AVX-512 CPU pool) — so a 400B–1T MoE on a single 32 GB card stops being bound by PCIe.

**Architecture:** A neutral host kernel layer (`lsxcommon::cpu::moe`) computes the routed FFN for NVFP4 experts straight out of the family's existing `ExpertStore` mmap views; a hybrid driver splits each layer's top-k by device residency, runs the CPU phases and the GPU hit-subset batch concurrently, and joins them with three ≤ 29 KB transfers. Families keep their router, shared expert and attention untouched and call one function in place of the staging + three expert GEMVs.

**Tech Stack:** C++20 host code, AVX-512 (F/BW/VL/DQ) via per-function `target` attributes + `__builtin_cpu_supports`, `std::thread` pool (no OpenMP), existing CUDA inference primitives (`lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch`), Arrow-mmap `ExpertStore`, Catch2, CMake `lsx_add_test`.

**Spec:** `docs/superpowers/specs/2026-11-30-host-cpu-moe-backend-design.md`

## Global Constraints

- Numeric class of the hybrid path: **R1 + gate parity** — deterministic per run, bit-identical for any pool size, `rel-L2(final_logits)` vs the R3 reference ≤ **1e-3** (target ≤ 1e-4), and **top-1 and top-5 identical** on every gate prompt plus identical FSI/CODE/DET/MCP verdicts. The GPU-only `nvfp4` path stays R3, untouched.
- Scope: **decode only.** No prefill batching, no GPU-less stack, no residency policy for trees > RAM, no predictive prefetch.
- No `std::cout`/`std::cerr`/`std::clog`/`printf`/`fprintf` in `libs/` or `apps/` — only `lsxcommon::log` / spdlog (`test_logging_guard`).
- `absl::` in host-only C++; **forbidden** in any header reachable from `.cu`/`.cuh` (no `<absl/container/*>`, no Arrow). `cpu_moe.h` and `cpu_moe_hybrid.h` are reachable from `.cu` → POD, `std::`, `<cstdint>`, no exceptions.
- `absl::StrFormat` is printf-style: `%s`/`%d`/`%u`/`%f` — never `{}`.
- Arrow reads are mmap-only; the CPU path never opens an Arrow file — it consumes `ExpertStore` pointers.
- No CLI speed flag. Placement is automatic from residency; env knobs (`LSX_CPU_MOE`, `LSX_CPU_MOE_THREADS`) are test/diagnostic only.
- Every device-labeled test target declares `RESOURCE_LOCK "gpu"`; host-only `fast` targets do not. One label per target, `SKIP_RETURN_CODE 4` when skip-capable, registration only through `cmake/LsxTestHelpers.cmake`.
- `fast` CPU tests run with `LSX_CPU_MOE_THREADS=8` (the debug preset runs ~171 fast targets at `-j24`).
- No `cudaHostRegister`/`PinChunked` on the CPU path; the hybrid runs the expert store unpinned.
- Verification scope: `ctest --preset linux-debug` (guards) + `ctest --test-dir build/linux-debug -R "<pilot>" -j 1` per pilot. **Do not** run the `-inference`/`-convert` label sweeps.
- Commit prefixes `feat:`/`fix:`/`test:`/`docs:`/`build:`; English messages; commit only these files.

## Review Focus

Inputs and conditions the spec implies but no requirement states outright. Each line gets its test in the owning task.

1. **A non-gated expert** — Nemotron Ultra's routed experts are `up → relu² → down` with no gate plane (the store legitimately records a zero-length w1 span, `expert_store.h` `RecordPlaneLocators`). A reasonable user expects the same numbers as the GPU path; a gate-shaped kernel would read a zero span and produce garbage or crash. → Task 3 (`kRelu2Ungated`).
2. **`K_c == 0` or `K_c == 1`** — a layer where every expert hits the device cache, or exactly one is cold. A reasonable user expects no transfer of zero bytes, no launch with a zero-row batch, and no read of a null pinned buffer. → Task 6.
3. **A router id that is `-1` or ≥ `experts_per_layer`** — hash-router layers and degenerate routers emit these. Expected: the id is skipped, coefficients shift with it, no out-of-bounds index into the store or the cache. → Task 5.
4. **Abort or budget refusal mid-layer** — cancel requested between phase A and phase B, or the governor refusing the host lease. Expected: a clean error or an all-GPU fallback, never a partial sum silently published. → Task 6.
5. **A host without AVX-512** (Jetson, the Windows/5060 Ti box) — expected: the scalar path produces the same bits and the policy leaves the work on the GPU. → Task 2 and Task 4.

---

## File Structure

**Create**

| file | responsibility |
|---|---|
| `libs/lsxcommon/include/lsxcommon/cpu_thread_pool.h` | `cpu::ThreadPool` declaration: static partition, spin-then-park barrier, abort hook |
| `libs/lsxcommon/src/cpu_thread_pool.cpp` | the pool's implementation (affinity, barrier, teardown) |
| `libs/lsxcommon/include/lsxcommon/cpu_moe.h` | the neutral CPU FFN's whole public surface: `Proj`, `ExpertView`, `MoeShape`, `Activation`, `MoeStats` — POD only |
| `libs/lsxcommon/src/cpu_moe_gemv.cpp` | one projection row dot: NVFP4 nibble→E2M1, per-16 UE4M3 scale, f32 FMA; AVX-512 + scalar; runtime dispatch |
| `libs/lsxcommon/src/cpu_moe_expert.cpp` | one expert's FFN: phase A (gate/up or up-only), activation, phase B (down), coefficient accumulate |
| `libs/lsxcommon/include/lsxcommon/cpu_moe_hybrid.h` | `RoutedMoeSpec`, `HybridContext`, `RunRoutedMoeHybrid` — the family-facing seam |
| `libs/lsxcommon/src/cpu_moe_hybrid.cpp` | split/compaction policy, handoff, GPU hit-subset launch, merge, counters |
| `tests/test_cpu_thread_pool.cpp` | pool contract |
| `tests/test_cpu_moe_gemv.cpp` | row dot vs scalar reference, dequant exactness, dispatch, dimension validation |
| `tests/test_cpu_moe_expert.cpp` | one expert FFN vs a scalar reference; f16 boundaries; **bit-identity across pool sizes**; both activations |
| `tests/test_cpu_moe_hybrid_split.cpp` | split/compaction: 0 %/50 %/100 % hit sets, bad ids, coefficient mapping |
| `tests/test_host_moe_parity.cpp` | synthetic full-geometry model, three placement modes, top-1/top-5 + rel-L2 |

**Modify**

| file | change |
|---|---|
| `libs/lsxcommon/include/lsxcommon/exec_dispatch.h`, `src/exec_dispatch.cpp` | three capability fields + their CPU rows |
| `libs/lsxcommon/CMakeLists.txt` | add the four sources to `lsxcommon` |
| `tests/CMakeLists.txt` | register the five new targets; extend the guard lists |
| `libs/lsxcommon/src/gigachat_moe_inference_pipeline.cu` | the MoE block calls the seam (Task 8) |
| `libs/lsxcommon/src/gigachat_moe_expert_cache.cpp` | `ExpertView` adapter; skip `PinChunked` when the hybrid is active; warm |
| `libs/lsxcommon/src/gigachat_moe_708b_model.cpp` | create/destroy the pool and hybrid context; log stats |
| `libs/lsxcommon/src/nemotron_moe_ultra_inference_pipeline.cu`, `nemotron_moe_ultra_expert_cache.cpp` | adapter + seam + latent bridge (Task 10) |
| `libs/lsxcommon/src/deepseek_moe_pro_inference_moe.cu`, `deepseek_moe_pro_load.cu` | adapter + seam (Task 11) |
| `models/ai-sage/GigaChat4-708B-A41B.json`, `models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.json`, `models/deepseek-ai/DeepSeek-V4-Pro-0813.json` | hybrid selfcheck + perf targets in `stages`/`target_overrides` |
| `docs/numeric-contract.md` | §1.1 amendment: the `hybrid-cpu-expert` row |
| `docs/MODELS.md` | regenerated via `tools/gen_model_manifest.py` |
| `docs/open-tasks/live/models/<pilot>.md` | measured band per pilot |

---

### Task 1: Thread pool

**Files:**
- Create: `libs/lsxcommon/include/lsxcommon/cpu_thread_pool.h`, `libs/lsxcommon/src/cpu_thread_pool.cpp`, `tests/test_cpu_thread_pool.cpp`
- Modify: `libs/lsxcommon/CMakeLists.txt`, `tests/CMakeLists.txt`

**Interfaces:**
- Produces:
```cpp
namespace lsxcommon::cpu {
class ThreadPool {
public:
    // threads <= 0 => std::thread::hardware_concurrency() physical cores, capped at 256.
    explicit ThreadPool(int threads);
    ~ThreadPool();                       // moves queued work nowhere: joins in-flight Run
    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;
    int Size() const noexcept;
    // Calls fn(i) exactly once for every i in [begin, end). Returns false when
    // `abort` was observed set. Never touches a store, cache or CUDA object.
    bool Run(std::int64_t begin, std::int64_t end, const std::atomic<bool> *abort,
             const std::function<void(std::int64_t)> &fn);
};
} // namespace lsxcommon::cpu
```
- Behaviour the tests pin: static contiguous partition (worker *w* owns a fixed range, so a given `i` always runs on the same worker for a given `(Size, begin, end)`); `Size() == 1` runs everything inline on the calling thread; the abort flag is checked at least once per chunk (chunk ≈ `max(1, count / (Size * 8))`), and a `Run` that returns `false` must have called `fn` for **fewer** than all indices.

- [ ] **Step 1: Write the failing test**

```cpp
#include <catch2/catch_test_macros.hpp>
#include "lsxcommon/cpu_thread_pool.h"

TEST_CASE("cpu thread pool: covers the range exactly once")
{
    lsxcommon::cpu::ThreadPool pool(8);
    std::vector<int> hits(1000, 0);
    REQUIRE(pool.Run(0, 1000, nullptr, [&](std::int64_t i) {
        std::lock_guard<std::mutex> lk(g_mu);
        ++hits[static_cast<std::size_t>(i)];
    }));
    REQUIRE(std::all_of(hits.begin(), hits.end(), [](int v) { return v == 1; }));
}

TEST_CASE("cpu thread pool: one thread runs inline")
{
    lsxcommon::cpu::ThreadPool pool(1);
    REQUIRE(pool.Size() == 1);
    std::vector<int> hits(64, 0);
    REQUIRE(pool.Run(0, 64, nullptr, [&](std::int64_t i) { ++hits[i]; }));
    REQUIRE(hits[63] == 1);
}

TEST_CASE("cpu thread pool: abort stops short and returns false")
{
    lsxcommon::cpu::ThreadPool pool(8);
    std::atomic<bool> abort{false};
    std::atomic<std::int64_t> calls{0};
    const bool ok = pool.Run(0, 100000, &abort, [&](std::int64_t) {
        if (calls.fetch_add(1) == 1000) abort.store(true);
    });
    REQUIRE_FALSE(ok);
    REQUIRE(calls.load() < 100000);
}

TEST_CASE("cpu thread pool: empty range is a success")
{
    lsxcommon::cpu::ThreadPool pool(4);
    REQUIRE(pool.Run(5, 5, nullptr, [](std::int64_t) { FAIL("must not call"); }));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_cpu_thread_pool -V`
Expected: build failure — `lsxcommon/cpu_thread_pool.h: No such file or directory`.

- [ ] **Step 3: Implement the header and `cpu_thread_pool.cpp`**

Header: the class above plus a private `struct Impl; std::unique_ptr<Impl> impl_;` so the header stays POD-free of `<thread>`/pthread. Implementation notes the tests do not determine: one `std::thread` per worker parked on a `condition_variable` after ~200 µs of spinning on an `std::atomic<int> generation` (measured 6.9 µs/barrier at 80 threads while spinning, `std::this_thread::yield` between polls); a `std::atomic<int> arriving` counter closes each barrier; `sched_setaffinity` to CPU `w` (first SMT lane of physical core `w`) when `__linux__`, errors ignored; `Run` publishes `(fn ptr, begin, end, abort)` into an `Impl` field under a mutex the workers do not take on the fast path (workers read a generation-tagged snapshot); the caller thread participates as worker 0.

Register: `lsx_add_test(NAME test_cpu_thread_pool LINK lsxcommon LABEL fast TIMEOUT 120)` and set `ENVIRONMENT "LSX_CPU_MOE_THREADS=8"` on the target.

- [ ] **Step 4: Run tests to verify they pass**

Run: `ctest --test-dir build/linux-debug -R "test_cpu_thread_pool" -V`
Expected: 4/4 cases pass, and a second run in the same process (Catch2 `--rng-seed` fixed) gives identical results.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/cpu_thread_pool.h libs/lsxcommon/src/cpu_thread_pool.cpp libs/lsxcommon/CMakeLists.txt tests/test_cpu_thread_pool.cpp tests/CMakeLists.txt
git commit -m "feat: add the host CPU thread pool for the AVX-512 MoE backend"
```

---

### Task 2: NVFP4 host row dot (AVX-512 + scalar)

**Files:**
- Create: `libs/lsxcommon/include/lsxcommon/cpu_moe.h`, `libs/lsxcommon/src/cpu_moe_gemv.cpp`, `tests/test_cpu_moe_gemv.cpp`
- Modify: `libs/lsxcommon/CMakeLists.txt`, `tests/CMakeLists.txt`

**Interfaces:**
- Consumes: `ThreadPool` (Task 1).
- Produces (all in `cpu_moe.h`, reachable from `.cu`: no Arrow, no absl, no CUDA headers):
```cpp
namespace lsxcommon::cpu::moe {

// One projection of one expert. `packed` is E2M1 2-per-byte, low nibble first
// (k*2 / k*2+1 == elements k / k+1 of the row); `scales` is UE4M3, one per 16
// consecutive `cols`. Rotation-free: rows are the output axis.
struct Proj {
    const uint8_t *packed = nullptr;
    const uint8_t *scales = nullptr;
    float global_scale = 1.0f;
    int rows = 0;             // N (outputs)
    int cols = 0;             // K (inputs)
    bool ok() const { return packed && scales && rows > 0 && cols > 0; }
};

// One expert. Gated families (GigaChat, DeepSeek, Mistral) fill `gate`; a
// non-gated family (Nemotron Ultra) leaves `gate` empty and only fills `up`.
struct ExpertView {
    Proj gate;
    Proj up;
    Proj down;
    std::int64_t bytes = 0;   // accounting only
    bool Valid() const;       // gate.ok() && up.ok() && down.ok(), or (up.ok() && down.ok())
};

enum class Activation { kSiluGated, kRelu2Ungated };

// The E2M1 table (16 floats) and the UE4M3 table (256 floats), initialised once.
const float *E2M1Table();
const float *E4M3ScaleTable();

// bit-exact device math replicas, host side (see gigachat_moe_device_math.h:82)
float RoundF16(float v);
float SwigluLimitElement(float g, float u, float limit);

// y[row] = dot(row of `p`, x) in f32, row-owned, fixed K order.
// Preconditions: p.cols == x_len, p.cols % 16 == 0. Returns false on a bad shape.
bool RowDot(const Proj &p, const float *x, int x_len, int row, float *out);

// Same, over a row range, using `pool` (begin..end are rows).
void RowsDot(ThreadPool &pool, const Proj &p, const float *x, int x_len,
             int rows_begin, int rows_end, float *out);

// True when the running host has AVX-512F/BW/VL/DQ; cached after the first call.
bool HostHasAvx512();
// True when the AVX-512 path (not the scalar fallback) is the one selected.
bool UsingAvx512Path();

} // namespace lsxcommon::cpu::moe
```

- [ ] **Step 1: Write the failing test**

```cpp
// Builds a deterministic ExpertView in host memory: exact nibbles, exact scales.
static lsxcommon::cpu::moe::Proj MakeProj(int rows, int cols, std::uint32_t seed,
                                          std::vector<uint8_t> &packed,
                                          std::vector<uint8_t> &scales)
{
    packed.assign(static_cast<std::size_t>(rows) * cols / 2, 0);
    scales.assign(static_cast<std::size_t>(rows) * cols / 16, 0);
    std::uint32_t s = seed;
    auto next = [&] { s = s * 1664525u + 1013904223u; return static_cast<uint8_t>(s >> 24); };
    for (auto &b : packed) b = next();
    for (auto &b : scales) b = next();          // full UE4M3 range
    return {packed.data(), scales.data(), 1.75f, rows, cols};
}

// Independent reference: decode both formats arithmetically (no tables).
static double RefDot(const Proj &p, const std::vector<float> &x, int row);

TEST_CASE("cpu moe: row dot matches an independent dequant reference")
{
    for (int cols : {16, 64, 256, 7168}) {
        std::vector<uint8_t> pk, sc;
        const auto p = MakeProj(4, cols, 1234u + cols, pk, sc);
        std::vector<float> x(static_cast<std::size_t>(cols));
        for (int k = 0; k < cols; ++k) x[k] = 0.01f * static_cast<float>((k * 37) % 11) - 0.05f;
        for (int r = 0; r < 4; ++r) {
            float got = 0.0f;
            REQUIRE(lsxcommon::cpu::moe::RowDot(p, x.data(), cols, r, &got));
            const double ref = RefDot(p, x, r);
            REQUIRE(std::abs(static_cast<double>(got) - ref) <= 1e-5 * std::max(1.0, std::abs(ref)));
        }
    }
}

TEST_CASE("cpu moe: the tables are the codec's tables, not approximations")
{
    const float *e2 = lsxcommon::cpu::moe::E2M1Table();
    REQUIRE(e2[0] == 0.0f);  REQUIRE(e2[1] == 0.5f);   REQUIRE(e2[2] == 1.0f);
    REQUIRE(e2[7] == 6.0f);  REQUIRE(e2[8] == 0.0f);   REQUIRE(e2[15] == -6.0f);
    const float *s = lsxcommon::cpu::moe::E4M3ScaleTable();
    REQUIRE(s[0] == 0.0f);
    REQUIRE(s[0x38] == 1.0f);            // exponent 7, mantissa 0
}

TEST_CASE("cpu moe: bad shapes are refused, not read")
{
    lsxcommon::cpu::moe::Proj p;         // all null
    float out = 0.0f; float x[16] = {};
    REQUIRE_FALSE(lsxcommon::cpu::moe::RowDot(p, x, 16, 0, &out));
    std::vector<uint8_t> pk, sc;
    auto q = MakeProj(2, 12, 7u, pk, sc);   // cols % 16 != 0
    REQUIRE_FALSE(lsxcommon::cpu::moe::RowDot(q, x, 12, 0, &out));
    auto r = MakeProj(2, 16, 7u, pk, sc);
    REQUIRE_FALSE(lsxcommon::cpu::moe::RowDot(r, x, 16, 2, &out));  // row out of range
}

TEST_CASE("cpu moe: the AVX-512 path is selected on this host")
{
    REQUIRE(lsxcommon::cpu::moe::HostHasAvx512());
    REQUIRE(lsxcommon::cpu::moe::UsingAvx512Path());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_cpu_moe_gemv -V`
Expected: build failure — `cpu_moe.h` missing.

- [ ] **Step 3: Implement `cpu_moe.h` and `cpu_moe_gemv.cpp`**

The algorithm the signature does not determine: per 16-element block, load 8 bytes of nibbles, expand low/high nibbles to 16 `uint32` indices, `_mm512_permutexvar_ps` through the E2M1 table, multiply by the block's `_mm512_set1_ps` E4M3 scale (times `global_scale` folded once into a scalar), then `_mm512_fmadd_ps` into **two accumulators alternating by block parity** (that split is what the measured 252 GB/s came from), `_mm512_reduce_add_ps` at the end. Mark each vector function `__attribute__((target("avx512f,avx512vl,avx512bw,avx512dq")))` and guard the file's dispatch with `__builtin_cpu_supports("avx512f")` so a debug build without `-march=znver4` still runs it. The scalar fallback must compute the identical expression tree (same two-accumulator parity split, same `global_scale` fold) so its output is bit-identical to the vector one — assert that in the test by calling both through a testing hook `RowDotScalarForTest`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `ctest --test-dir build/linux-debug -R test_cpu_moe_gemv -V`
Expected: 4/4 pass. Then record the achieved rate: `build/linux-debug/tests/test_cpu_moe_gemv "[.rate]"` (a `[!benchmark]`-hidden case that dots 2048×7168 rows and prints GB/s through `log::info`) — expect ≥ 100 GB/s at 8 threads.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/cpu_moe.h libs/lsxcommon/src/cpu_moe_gemv.cpp tests/test_cpu_moe_gemv.cpp libs/lsxcommon/CMakeLists.txt tests/CMakeLists.txt
git commit -m "feat: add the AVX-512 NVFP4 host row dot with a scalar fallback"
```

---

### Task 3: One expert's routed FFN, both activation variants

**Files:**
- Create: `libs/lsxcommon/src/cpu_moe_expert.cpp`, `tests/test_cpu_moe_expert.cpp`
- Modify: `libs/lsxcommon/include/lsxcommon/cpu_moe.h` (add `MoeShape`, `ExpertFfn`), `libs/lsxcommon/CMakeLists.txt`, `tests/CMakeLists.txt`

**Interfaces:**
- Consumes: `Proj`, `ExpertView`, `Activation`, `RowsDot`, `RoundF16`, `SwigluLimitElement` (Task 2); `ThreadPool` (Task 1).
- Produces:
```cpp
struct MoeShape {           // per layer; identical for every expert of it
    int in = 0;             // expert input width: hidden, or the latent width
    int inter = 0;          // per-expert intermediate width (I)
    int out = 0;            // expert output width: hidden, or the latent width
    float swiglu_limit = 0; // > 0 clamps gate/up (gigachat 10.0); 0 = no clamp
    Activation act = Activation::kSiluGated;
};

// Scratch owned by the caller: inter*max_k floats + max_k scratch rows.
struct ExpertScratch {
    std::vector<float> mid;   // [max_k * inter]
    std::vector<float> row;   // [max(out, in)]
    bool Resize(const MoeShape &s, int max_k);
};

// y[0..shape.out) += coeff * expert(x), for ONE expert.
// x is f32 of length shape.in; `mid` holds this expert's activation at
// offset k*shape.inter. Deterministic: every output element is produced by one
// call into RowsDot with a fixed K order.
void ExpertFfn(ThreadPool &pool, const ExpertView &e, const MoeShape &shape,
               const float *x, float coeff, int k, ExpertScratch &scratch,
               float *y);
```
- Semantics pinned by the tests, mirroring the device path exactly (`gigachat_moe_inference_pipeline.cu:624-680`):
  - `kSiluGated`: `g = RoundF16(dot(gate,x))`, `u = RoundF16(dot(up,x))`, `mid = RoundF16(SwigluLimitElement(g,u,limit))`, `d = RoundF16(dot(down,mid))`, `y += coeff * d`.
  - `kRelu2Ungated`: `u = RoundF16(dot(up,x))`, `mid = RoundF16(max(u,0)²)`, `d = RoundF16(dot(down,mid))`, `y += coeff * d` (no clamp, no gate plane).
  - `y` is **accumulated**, not overwritten (the seam zeroes it once per layer).

- [ ] **Step 1: Write the failing test**

```cpp
// Scalar reference written independently of the kernels: decode → f32 math,
// applying the four f16 boundaries by hand.
static float RefExpert(const ExpertView &e, const MoeShape &s, const float *x,
                       float coeff, std::vector<float> *y, int n_out);

TEST_CASE("cpu moe: a gated expert matches the device-shaped reference")
{
    for (int inter : {512, 2048}) {
        auto [view, shape, x] = MakeExpert(/*hidden=*/7168, inter, Activation::kSiluGated);
        lsxcommon::cpu::ThreadPool pool(8);
        ExpertScratch scratch; REQUIRE(scratch.Resize(shape, 1));
        std::vector<float> y(static_cast<std::size_t>(shape.out), 0.0f);
        lsxcommon::cpu::moe::ExpertFfn(pool, view, shape, x.data(), 0.375f, 0, scratch, y.data());
        std::vector<float> ref(y.size(), 0.0f);
        RefExpert(view, shape, x.data(), 0.375f, &ref, shape.out);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < y.size(); ++i) {
            num += std::pow(y[i] - ref[i], 2.0);
            den += std::pow(ref[i], 2.0);
        }
        REQUIRE(std::sqrt(num / std::max(den, 1e-30)) <= 1e-6);
    }
}

TEST_CASE("cpu moe: a non-gated relu2 expert needs no gate plane")
{
    auto [view, shape, x] = MakeExpert(8192, 512, Activation::kRelu2Ungated);
    REQUIRE_FALSE(view.gate.ok());
    REQUIRE(view.Valid());
    // ... ExpertFfn vs RefExpert, same 1e-6 bound, on the 2048-wide latent shape
}

TEST_CASE("cpu moe: the result is bit-identical for every pool size")
{
    auto [view, shape, x] = MakeExpert(7168, 2048, Activation::kSiluGated);
    ExpertScratch scratch; REQUIRE(scratch.Resize(shape, 1));
    std::vector<float> base;
    for (int threads : {1, 8, 24, 64, 80}) {
        lsxcommon::cpu::ThreadPool pool(threads);
        std::vector<float> y(static_cast<std::size_t>(shape.out), 0.0f);
        lsxcommon::cpu::moe::ExpertFfn(pool, view, shape, x.data(), 0.5f, 0, scratch, y.data());
        if (base.empty()) base = y;
        else REQUIRE(std::memcmp(base.data(), y.data(), base.size() * sizeof(float)) == 0);
    }
}

TEST_CASE("cpu moe: accumulation over k keeps the router order")
{
    // two experts, coeffs 0.5 / 0.25, accumulated in that order through
    // two successive ExpertFfn calls; a swapped order must differ.
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_cpu_moe_expert -V`
Expected: build failure — `ExpertFfn` undeclared.

- [ ] **Step 3: Implement `ExpertFfn` and `ExpertScratch::Resize`**

Two `RowsDot` calls for phase A (gate and up into two row ranges of `scratch.row`, or one call for the ungated case) — but the *activation* must happen immediately after each row so the `f16` boundary lands on the dot product, not on a later pass: implement phase A as a single row-parallel loop over `rows = up.rows` that computes gate (when gated) and up for row `i`, rounds both, applies the activation and writes `mid[k*inter + i]`. Phase B is a row-parallel loop over `out` rows: `RowsDot(down, mid + k*inter, inter, h, ...)`, round, `+= coeff * d` (each `h` owned by one iteration, so the accumulate is race-free). Both phases take the pool and the abort pointer.

- [ ] **Step 4: Run tests to verify they pass**

Run: `ctest --test-dir build/linux-debug -R test_cpu_moe_expert -V`
Expected: 4/4 pass, the bit-identity case printing the five pool sizes it compared.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/src/cpu_moe_expert.cpp libs/lsxcommon/include/lsxcommon/cpu_moe.h tests/test_cpu_moe_expert.cpp libs/lsxcommon/CMakeLists.txt tests/CMakeLists.txt
git commit -m "feat: add the host routed-expert FFN with gated and relu2 variants"
```

---

### Task 4: Execution-capability row and its guards

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/exec_dispatch.h`, `libs/lsxcommon/src/exec_dispatch.cpp`, `tests/test_exec_dispatch.cpp`, `tests/test_exec_dispatch_guard.cpp`, `tests/test_model_independence_guard.cpp`

**Interfaces:**
- Produces (fields on `ExecPlan`):
```cpp
    bool cpu_avx512_expert_gemv = false;  // may the host AVX-512 FFN run here?
    bool cpu_moe_hybrid = false;          // may a layer be split CPU/GPU?
    int  cpu_threads_default = 0;         // physical cores the pool should start
```
- Rows: every `nvidia:*` row gets `cpu_avx512_expert_gemv = cpu_moe_hybrid = HostHasAvx512()`, `cpu_threads_default = physical cores`; every `cpu:*` row gets `cpu_avx512_expert_gemv` from its own `avx512` bit and `cpu_moe_hybrid = false` (a CPU target has no device to split with). `ResolveExecPlan` stays **pure** for the nvidia rows: the value comes from a module-level `std::atomic<int> cpu_caps_cache{-1}` filled on first call from `cpu::moe::HostHasAvx512()` — a cache, not a device probe, so `test_exec_dispatch` can still assert rows without a CPU.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_exec_dispatch.cpp`:
```cpp
TEST_CASE("exec plan: the host CPU FFN capability is a property of the host, not the GPU")
{
    const auto nv = lsxcommon::exec::ResolveExecPlan(
        lsxcommon::hw::TargetFromId("nvidia:sm_120", nullptr));
    const auto cpu = lsxcommon::exec::ResolveExecPlan(
        lsxcommon::hw::TargetFromId("cpu:avx512+bf16+vnni", nullptr));
    const auto neon = lsxcommon::exec::ResolveExecPlan(
        lsxcommon::hw::TargetFromId("cpu:neon+dotprod", nullptr));
    REQUIRE(nv.cpu_avx512_expert_gemv == cpu.cpu_avx512_expert_gemv);
    REQUIRE(cpu.cpu_avx512_expert_gemv);
    REQUIRE_FALSE(neon.cpu_avx512_expert_gemv);
    REQUIRE(nv.cpu_moe_hybrid);
    REQUIRE_FALSE(cpu.cpu_moe_hybrid);
    REQUIRE(nv.cpu_threads_default >= 1);
}
```
Add to `tests/test_exec_dispatch_guard.cpp`: the raw `__builtin_cpu_supports`/cpuid call may appear only in `exec_dispatch.cpp` and `cpu_moe_gemv.cpp` — a scanner case with a positive and a negative fixture, in the style of the file's existing scanners.

- [ ] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build/linux-debug -R "test_exec_dispatch" -V`
Expected: compile error — no member `cpu_avx512_expert_gemv`.

- [ ] **Step 3: Implement the fields, the rows and the guard scanner**

Physical-core count: `sysconf(_SC_NPROCESSORS_ONLN)` divided by `2` when `/sys/devices/system/cpu/cpu0/topology/thread_siblings_list` lists two ids; 1 on any failure; Windows uses `GetActiveProcessorCount` (no topology heuristic — document that in a comment).

- [ ] **Step 4: Run tests to verify they pass**

Run: `ctest --test-dir build/linux-debug -R "test_exec_dispatch|test_model_independence_guard" -V`
Expected: all pass; `cpu_threads_default == 80` printed by the case on this host.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/exec_dispatch.h libs/lsxcommon/src/exec_dispatch.cpp tests/test_exec_dispatch.cpp tests/test_exec_dispatch_guard.cpp tests/test_model_independence_guard.cpp
git commit -m "feat: declare the host CPU MoE capability in the execution plan"
```

---

### Task 5: Split and compaction policy

**Files:**
- Create: `libs/lsxcommon/include/lsxcommon/cpu_moe_hybrid.h` (the split half only), `tests/test_cpu_moe_hybrid_split.cpp`
- Modify: `libs/lsxcommon/CMakeLists.txt`, `tests/CMakeLists.txt`

**Interfaces:**
- Consumes: `MoeShape`, `ExpertView` (Tasks 2–3).
- Produces (host-only, no CUDA in this task's declarations):
```cpp
namespace lsxcommon::cpu::moe {

struct Placement {          // one expert of one layer's top-k
    int id = -1;            // router id, as the device produced it
    float coeff = 0.0f;
    ExpertView view;        // host-resident expert (used only when !on_device)
    bool on_device = false; // the id is resident in the device slot cache
    int device_slot = -1;   // the device slot, when on_device
    bool valid = false;     // false for a -1 / out-of-range / unresolvable id
};

struct SplitPlan {
    std::vector<int>    cpu_k;        // positions into `p` computed on the CPU
    std::vector<int>    gpu_k;        // positions computed on the GPU batch
    std::vector<float>  gpu_coeff;    // coefficients of gpu_k, in gpu_k order
    int64_t cpu_bytes = 0;            // sum of the CPU experts' bytes
    int dropped = 0;                  // invalid ids skipped
    void Clear();
};

// Decides placement for one layer. Pure: no CUDA, no store, no allocation
// growth after the first call. `cpu_budget_bytes` < 0 means "no limit";
// when the CPU side would exceed it, every cold expert is moved back to the
// GPU list (the pre-hybrid behaviour) and `budget_refused` is set.
SplitPlan PlanSplit(const Placement *p, int k, int64_t cpu_budget_bytes,
                    bool *budget_refused);

} // namespace lsxcommon::cpu::moe
```

- [ ] **Step 1: Write the failing test**

```cpp
TEST_CASE("split: invalid ids are dropped, not indexed")
{
    Placement p[4];
    p[0].id = 3;  p[0].valid = true; p[0].on_device = true;  p[0].device_slot = 11;
    p[1].id = -1; p[1].valid = false;                        // hash-layer "no expert"
    p[2].id = 999; p[2].valid = false;                       // out of range
    p[3].id = 7;  p[3].valid = true; p[3].view = MakeViewSmall();
    bool refused = false;
    const auto plan = lsxcommon::cpu::moe::PlanSplit(p, 4, -1, &refused);
    REQUIRE_FALSE(refused);
    REQUIRE(plan.dropped == 2);
    REQUIRE(plan.gpu_k == std::vector<int>{0});
    REQUIRE(plan.cpu_k == std::vector<int>{3});
}

TEST_CASE("split: coefficients travel with their expert, in router order")
{
    // 4 valid experts, coeffs 0.1/0.2/0.3/0.4, experts 0 and 2 on device:
    // gpu_coeff == {0.1, 0.3}; cpu_k keeps {1, 3} ascending.
}

TEST_CASE("split: 0%%, 50%% and 100%% device hit rates")
{
    for (int hit : {0, 2, 4}) { /* 4 experts, `hit` of them on_device:
        plan.gpu_k.size() == hit, plan.cpu_k.size() == 4 - hit,
        plan.cpu_bytes == sum of the cold views' bytes */ }
}

TEST_CASE("split: an over-budget layer falls back to all-GPU")
{
    Placement p[3]; /* all cold, 40 MiB each */
    bool refused = false;
    const auto plan = lsxcommon::cpu::moe::PlanSplit(p, 3, 64LL << 20, &refused);
    REQUIRE(refused);
    REQUIRE(plan.cpu_k.empty());
    REQUIRE(plan.gpu_k.size() == 3);
    // and a -1 budget never refuses
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_cpu_moe_hybrid_split -V`
Expected: build failure — `cpu_moe_hybrid.h` missing.

- [ ] **Step 3: Implement `PlanSplit`**

Allocation-free after the first call (`SplitPlan::Clear` keeps capacity; the driver owns one plan per layer). `gpu_coeff` is filled in `gpu_k` order because that is the order the device batch consumes coefficients. `Placement::bytes` for the budget comes from `view.bytes`; a cold expert with an empty `view` counts as 0 bytes and stays on the GPU list (it cannot be computed host-side).

- [ ] **Step 4: Run tests to verify they pass**

Run: `ctest --test-dir build/linux-debug -R test_cpu_moe_hybrid_split -V`
Expected: 4/4 pass.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/cpu_moe_hybrid.h tests/test_cpu_moe_hybrid_split.cpp libs/lsxcommon/CMakeLists.txt tests/CMakeLists.txt
git commit -m "feat: add the CPU/GPU expert split policy with budget refusal"
```

---

### Task 6: The hybrid seam

**Files:**
- Modify: `libs/lsxcommon/include/lsxcommon/cpu_moe_hybrid.h`, `libs/lsxcommon/src/cpu_moe_hybrid.cpp` (create), `libs/lsxcommon/CMakeLists.txt`
- Test: `tests/test_cpu_moe_hybrid_split.cpp` (extend with the seam's handoff-shape cases; the CUDA-dependent cases live in Task 7)

**Interfaces:**
- Consumes: `PlanSplit`, `Placement` (Task 5), `ExpertFfn`, `MoeShape` (Task 3), `ThreadPool` (Task 1), `lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch` (existing).
- Produces:
```cpp
struct RoutedMoeSpec {
    MoeShape shape;          // in / inter / out, swiglu_limit, activation
    int topk = 0;
    int experts_per_layer = 0;
};

struct MoeStats {            // per Infer run, reset by the model
    int64_t layers = 0;
    int64_t experts_cpu = 0, experts_gpu = 0, experts_dropped = 0;
    int64_t cpu_bytes = 0;
    double  cpu_ms = 0.0, gpu_ms = 0.0, wait_ms = 0.0, merge_ms = 0.0;
    double  CpuGbps() const;
};

struct HybridContext {
    ThreadPool *pool = nullptr;
    int64_t cpu_budget_bytes = -1;      // <0 = unlimited
    bool force_all_cpu = false;         // LSX_CPU_MOE=all-cpu (test parity mode)
    bool force_all_gpu = false;         // LSX_CPU_MOE=off   (the R3 reference mode)
    MoeStats stats;
    // private scratch (pinned handoff, per-layer view map, plan) lives in the Impl
    std::uint64_t impl_[8] = {};
};

bool InitHybridContext(HybridContext &ctx, int threads, std::string &error);
void FreeHybridContext(HybridContext &ctx);

// Replaces: resolve + 3 expert GEMVs + swiglu + weighted sum for one layer.
// d_ids/d_coeffs are the router's device output (length topk).
// d_x is the f16 activation of width shape.in; d_routed is [shape.out] f32 and
// is OVERWRITTEN. `resolve` maps (layer, id) -> Placement for this family.
cudaError_t RunRoutedMoeHybrid(
    HybridContext &ctx, cudaStream_t stream, int layer, const RoutedMoeSpec &spec,
    const int *d_ids, const float *d_coeffs, const __half *d_x, float *d_routed,
    const std::function<bool(int layer, int id, Placement &out)> &resolve,
    const std::atomic<bool> *abort);
```
- Contract pinned by the tests: `force_all_gpu` reproduces today's behaviour exactly (the CPU list is empty and the GPU batch receives all valid ids); `force_all_cpu` never launches a GPU expert GEMV; `topk == 0` and an all-invalid layer return `cudaSuccess` with `d_routed` zeroed; a `resolve` that leaves a `Placement` invalid drops it and increments `experts_dropped`; an observed `abort` returns `cudaErrorInvalidValue` **before** anything is memcpy'd back into `d_routed`.

- [ ] **Step 1: Write the failing test**

```cpp
TEST_CASE("hybrid: force_all_gpu is the pre-hybrid path")
{
    // MockCudaHarness records every cudaMemcpyAsync and every expert-batch
    // launch. Under force_all_gpu: zero D2H of a partial, one batch covering
    // all valid ids, stats.experts_cpu == 0.
}

TEST_CASE("hybrid: force_all_cpu launches no expert batch and copies the CPU sum")
{
    // one D2H of coeffs+ids+x, one H2D of the merged row; no batch launch.
}

TEST_CASE("hybrid: a layer with no valid expert still zeroes its output")
{
    // all ids -1 => cudaSuccess, d_routed all zeros, dropped == topk.
}

TEST_CASE("hybrid: abort before the handoff leaves d_routed untouched")
{
    // abort already set => cudaErrorInvalidValue, and the harness saw no H2D
    // into d_routed.
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_cpu_moe_hybrid_split -V`
Expected: compile error — `RunRoutedMoeHybrid` undeclared.

- [ ] **Step 3: Implement `Init/Free/RunRoutedMoeHybrid`**

Sequence per layer (this is the whole function): (1) check `abort`; (2) `cudaMemcpyAsync` ids + coeffs + f16 x into the pinned handoff and one `cudaStreamSynchronize` — this is the single rendezvous the design buys; (3) build `Placement[]` through `resolve`, then `PlanSplit`; (4) zero `d_routed` with `cudaMemsetAsync` (overwrite, matching `moe_weighted_sum_kernel`); (5) issue the GPU hit-subset batch (chunked by 8 experts, which is the batch entry point's contract — `nemotron_moe_ultra_inference_pipeline.cu:400`) with `RunLsxNvfp4GemmSeq1GemmVExpertBatch` for gate/up, an activation kernel, then down, accumulating into a device scratch; (6) run the CPU experts through `ExpertFfn` into a host `y`; (7) `cudaStreamSynchronize`, D2H the GPU partial, merge on the host (`y[h] += partial[h]`), `cudaMemcpyAsync` the merged row into `d_routed`; (8) update `stats`. Timings per phase from `std::chrono::steady_clock` (host phases) and a pair of `cudaEvent_t` (the GPU batch).
The GPU-side activation for a hit subset already exists per family; do **not** invent a new kernel here — pass a function pointer in `RoutedMoeSpec` (`void (*act)(__half*, int, cudaStream_t)`) that the family supplies (`RunUltraRelu2Half` for Ultra; a swiglu launch for the gated families). Document that in the header.

- [ ] **Step 4: Run tests to verify they pass**

Run: `ctest --test-dir build/linux-debug -R test_cpu_moe_hybrid_split -V`
Expected: 8/8 pass.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/include/lsxcommon/cpu_moe_hybrid.h libs/lsxcommon/src/cpu_moe_hybrid.cpp libs/lsxcommon/CMakeLists.txt tests/test_cpu_moe_hybrid_split.cpp
git commit -m "feat: add the hybrid CPU/GPU routed-expert seam"
```

---

### Task 7: Parity gate — top-1/top-5 and rel-L2 across placements

**Files:**
- Create: `tests/test_host_moe_parity.cpp`, `tests/test_host_moe_fixture.h`
- Modify: `tests/CMakeLists.txt`

**Interfaces:**
- Consumes: the seam (Task 6); `tests/test_synth_checkpoint.h` primitives (`synthtest::FakeTensor` etc., re-exported by the fixture — never borrowed from another family's fixture).

- [ ] **Step 1: Write the failing test**

```cpp
// A synthetic full-geometry MoE block: hidden 512, I 256, 4 layers, E 8, top-2,
// NVFP4 planes written by the fixture's own writer, an f16 activation and
// coefficients, and a deterministic 32-token logits probe.
TEST_CASE("parity: all-GPU, all-CPU and auto agree on top-1 and top-5")
{
    auto fx = BuildFixture();
    std::vector<float> logits_gpu = Run(fx, Mode::kAllGpu);
    std::vector<float> logits_cpu = Run(fx, Mode::kAllCpu);
    std::vector<float> logits_auto = Run(fx, Mode::kAuto);
    REQUIRE(TopK(logits_cpu, 1) == TopK(logits_gpu, 1));
    REQUIRE(TopK(logits_cpu, 5) == TopK(logits_gpu, 5));
    REQUIRE(TopK(logits_auto, 1) == TopK(logits_gpu, 1));
    REQUIRE(RelL2(logits_cpu, logits_gpu) <= 1e-3);
    lsxcommon::log::info(absl::StrFormat(
        "[parity] rel-L2 cpu=%.3e auto=%.3e", RelL2(logits_cpu, logits_gpu),
        RelL2(logits_auto, logits_gpu)));
}

TEST_CASE("parity: auto is deterministic across three runs")
{
    // bit-identical logits across 3 runs in the same process at pool 8 and 64.
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build/linux-debug -R test_host_moe_parity -V`
Expected: build failure (fixture absent).

- [ ] **Step 3: Implement the fixture and the three modes**

`Mode::kAllGpu` must run the **existing** device path (the family-style batch GEMV + activation + weighted sum), not the hybrid with an empty CPU list — otherwise the reference is the code under test. Register with `lsx_add_test(NAME test_host_moe_parity LINK lsxcommon LABEL inference)` and `RESOURCE_LOCK "gpu"`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `ctest --test-dir build/linux-debug -R test_host_moe_parity -V`
Expected: 2/2 pass; the logged rel-L2 recorded for the report.

- [ ] **Step 5: Commit**

```bash
git add tests/test_host_moe_parity.cpp tests/test_host_moe_fixture.h tests/CMakeLists.txt
git commit -m "test: add the CPU/GPU MoE placement parity gate"
```

---

### Task 8: GigaChat4-708B wiring (first real model)

**Files:**
- Modify: `libs/lsxcommon/src/gigachat_moe_expert_cache.cpp` (adapter + unpinned + warm), `libs/lsxcommon/include/lsxcommon/gigachat_moe_expert_cache.h` (`GcExpertView → cpu::moe::ExpertView`), `libs/lsxcommon/src/gigachat_moe_inference_pipeline.cu:624-680` (the seam call), `libs/lsxcommon/src/gigachat_moe_708b_model.cpp` (pool + context lifecycle, stats log), `models/ai-sage/GigaChat4-708B-A41B.json`, `tests/CMakeLists.txt`
- Test: `tests/test_gigachat_moe_708b_selfcheck.cpp` (add a hybrid mode case)

**Interfaces:**
- Consumes: Tasks 1–7.
- Produces: `bool GcBuildPlacement(const GcExpertCache &cache, int layer, int id, cpu::moe::Placement &out)` in the expert-cache TU; the pipeline holds a `cpu::moe::HybridContext` and calls `RunRoutedMoeHybrid`.

- [ ] **Step 1: Write the failing test**

Add to the 708B selfcheck TU:
```cpp
TEST_CASE("gigachat4-708b: hybrid CPU expert decode passes SelfCheck")
{
    if (!env_root) SKIP("no 708B vault");           // SKIP_RETURN_CODE 4
    for (const char *mode : {"off", "all-cpu"}) {   // LSX_CPU_MOE
        setenv("LSX_CPU_MOE", mode, 1);
        auto model = Make708B();
        REQUIRE(model->Load());
        const auto r = model->SelfCheck(req_with_max_gen_2());
        REQUIRE(r.ok);
        REQUIRE(r.gen_tokens.at(0) == kParisTokenId);
        if (std::strcmp(mode, "off") == 0) reference_hash = HashLogits(r.final_logits);
        else REQUIRE(HashLogits(r.final_logits) == reference_hash);
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `ctest --test-dir build/linux-debug -R "test_gigachat_moe_708b_selfcheck" -V`
Expected: FAIL — the hybrid mode reports "no experts computed on the CPU (`LSX_CPU_MOE` unimplemented)".

- [ ] **Step 3: Implement the adapter, the unpinned store and the seam call**

Three things in this task, all in the same commit because the model cannot run without them: (a) `GcBuildPlacement` fills `Placement` from `cache.device.h_slot_of[flat]` (device hit) or from `cache.store.entries[idx]` (cold, using the existing six pointers and three global scales) — with `view.gate` left empty never happening here because GigaChat experts are gated; (b) `LoadGcExpertStore` skips `PinChunked` when `cpu::moe::HybridActive()` and logs `[cpu-moe] store unpinned: <N> GB routed`; add `WarmGcExpertStore(store)` issuing `posix_fadvise(POSIX_FADV_WILLNEED)` per layer directory, bounded by `-1` (kernel decides) and logging the elapsed time; (c) in `gigachat_moe_inference_pipeline.cu` replace the block at lines ~636-671 with the `RunRoutedMoeHybrid` call, keeping `RunGigaChatRouterTopK`, the D2H of ids (now `cudaMemcpyAsync` without the sync — the seam syncs), and the shared expert untouched. `GigaChat4Moe708BModel::Load` creates the context with `exec::ActiveExecPlan().cpu_threads_default` threads and `cpu_budget_bytes = governor.hardware().ram_available_bytes / 2`; `TeardownWeights` frees it; `FinishLoad` logs `[cpu-moe] hybrid ready: <n> threads, budget <GB> GB`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `ctest --test-dir build/linux-debug -R "test_gigachat_moe_708b" -j 1`
Expected: all pass (loader/model/convert/kernels unaffected), and the new case passes on the real vault with `LSX_TEST_GIGACHAT4_708B_A41B_ROOT` set. Then the acceptance run on the release tree: `LSX_CPU_MOE=all-cpu build/linux-release-znver4-aocc/apps/lsxbenchmark/lsxbenchmark --selfcheck --model <root>/ai-sage/GigaChat4-708B-A41B/nvfp4 --bit-exact` → Paris, 3 cycles.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/src/gigachat_moe_expert_cache.cpp libs/lsxcommon/include/lsxcommon/gigachat_moe_expert_cache.h libs/lsxcommon/src/gigachat_moe_inference_pipeline.cu libs/lsxcommon/src/gigachat_moe_708b_model.cpp models/ai-sage/GigaChat4-708B-A41B.json tests/test_gigachat_moe_708b_selfcheck.cpp
git commit -m "feat: run GigaChat4-708B routed experts on the host CPU with a residency split"
```

---

### Task 9: Instruments, perf row and the 708B result

**Files:**
- Modify: `libs/lsxcommon/src/gigachat_moe_708b_model.cpp` (the one-line-per-run stats log), `models/ai-sage/GigaChat4-708B-A41B.json` (hybrid perf target), `tests/perf/perf_baselines.json`, `docs/open-tasks/live/models/gigachat4-708b-a41b.md`

- [ ] **Step 1: Write the failing check**

```cpp
TEST_CASE("gigachat4-708b: hybrid decode logs its instruments once")
{
    // run 4 tokens with LSX_CPU_MOE=all-cpu, capture the log sink, require
    // exactly one line matching
    //   "[cpu-moe] tokens=4 hit=..% cpu=<N> gpu=<M> dropped=<D> "
    //   "cpu_gbps=<G> barrier_ms=<B> wait_ms=<W>"
    // and require cpu_gbps > 0 and hit + cold == N + M.
}
```

- [ ] **Step 2: Run it to verify it fails**

Run: `ctest --test-dir build/linux-debug -R "test_gigachat_moe_708b_model" -V`
Expected: FAIL — no `[cpu-moe] tokens=` line.

- [ ] **Step 3: Emit the line and seed the perf row**

Emit from `Infer` after the timing events, once per call, `log::info`. Then add `test_perf_baseline_gigachat4_708b_cpu_moe` to the manifest's `stages.perf` (a **second** target; the canonical row is not touched) and run it on the release tree at the canonical 2 048-token protocol with `LSX_CPU_MOE` unset. Record the row and the measured `cpu_gbps` / `hit` in the open-tasks file.

- [ ] **Step 4: Verify**

Run: `ctest --test-dir build/linux-debug -R "test_manifest_sync|test_gigachat_moe_708b_model" -V` → pass.
Run the perf target; expected band **≥ 6.0 t/s** (design §8). If it lands below, keep the row, and write the measured number plus the attribution into the open-tasks file — the band is a prediction from a bandwidth model, not a requirement to fake.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/src/gigachat_moe_708b_model.cpp models/ai-sage/GigaChat4-708B-A41B.json tests/perf/perf_baselines.json docs/open-tasks/live/models/gigachat4-708b-a41b.md
git commit -m "feat: instrument the hybrid decode and seed the 708B CPU-MoE perf row"
```

---

### Task 10: Nemotron-3-Ultra-550B — non-gated experts and the latent bridge

**Files:**
- Modify: `libs/lsxcommon/src/nemotron_moe_ultra_expert_cache.cpp` (adapter), `libs/lsxcommon/src/nemotron_moe_ultra_inference_pipeline.cu:330-425` (seam), `libs/lsxcommon/src/nemotron_moe_ultra_model.cpp` (context), `models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.json`, `tests/CMakeLists.txt`, `docs/open-tasks/live/models/nemotron-3-ultra-550b-a55b.md`
- Test: `tests/test_nemotron_ultra_selfcheck.cpp` (hybrid case)

**Interfaces:**
- Consumes: Tasks 1–7. Produces `UltraBuildPlacement(...)` and a `RoutedMoeSpec` with `act = Activation::kRelu2Ungated`, `shape.in = LAT (2048)`, `shape.inter = I (512)`, `shape.out = LAT`.

- [ ] **Step 1: Write the failing test**

```cpp
TEST_CASE("nemotron-ultra: hybrid decode with relu2 experts passes SelfCheck")
{
    // same shape as Task 8's case; LSX_CPU_MOE=off vs all-cpu must agree on
    // the logits hash. Skipped (rc 4) without LSX_TEST_NEMOTRON_ULTRA_550B_A55B_ROOT.
}
```

- [ ] **Step 2: Run it to verify it fails**

Run: `ctest --test-dir build/linux-debug -R "test_nemotron_ultra_selfcheck" -V`
Expected: FAIL — the hybrid mode is not wired (or the expert view is rejected because `gate` is empty).

- [ ] **Step 3: Implement the adapter and the seam call**

The adapter leaves `view.gate` empty (`w1` has a zero-length span by construction — `expert_store.h:475`), sets `shape.in = out = moe_latent`, and passes `topk = 22` — the seam's chunking at 8 already matches the batch entry point's contract. The latent projection (`latent_up`) and `latent_down` stay on the GPU, outside the seam: the seam returns the routed sum at the latent width, exactly as `s.moe_acc` does today. Keep `RunUltraAddHalfToF32`, the shared expert and the residual add untouched.

- [ ] **Step 4: Verify**

Run: `ctest --test-dir build/linux-debug -R "test_nemotron" -j 1` → all pass.
Release-tree selfcheck in both modes; then the perf target (band **≥ 2.3 t/s**), row + open-tasks file updated with `cpu_gbps`, `hit` and the measured GPU-side share.

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/src/nemotron_moe_ultra_expert_cache.cpp libs/lsxcommon/src/nemotron_moe_ultra_inference_pipeline.cu libs/lsxcommon/src/nemotron_moe_ultra_model.cpp models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.json tests/test_nemotron_ultra_selfcheck.cpp tests/CMakeLists.txt tests/perf/perf_baselines.json docs/open-tasks/live/models/nemotron-3-ultra-550b-a55b.md
git commit -m "feat: run Nemotron-3-Ultra routed experts on the host CPU (relu2, latent bridge)"
```

---

### Task 11: DeepSeek-V4-Pro-0813 — hash router and a tree larger than RAM

**Files:**
- Modify: `libs/lsxcommon/src/deepseek_moe_pro_inference_moe.cu:596-720` (seam), `libs/lsxcommon/src/deepseek_moe_pro_load.cu` (adapter + budget), `libs/lsxcommon/src/deepseek_moe_pro_model.cpp` (context), `models/deepseek-ai/DeepSeek-V4-Pro-0813.json`, `docs/open-tasks/live/models/deepseek-v4-pro-0813.md`
- Test: `tests/test_deepseek_moe_pro_selfcheck.cpp` (hybrid case)

**Interfaces:**
- Consumes: Tasks 1–7. Produces `ProBuildPlacement(...)`; the hash-router layers (0..2, `kHashLayers`) produce `id` values from `tid2eid` and reuse the same adapter.

- [ ] **Step 1: Write the failing test**

```cpp
TEST_CASE("deepseek-v4-pro: hybrid decode passes SelfCheck, hash layers included")
{
    // LSX_CPU_MOE=off vs all-cpu, Paris x3, identical logits hash.
    // Skipped (rc 4) without LSX_TEST_DEEPSEEK_V4_PRO_0813_ROOT.
}
```

- [ ] **Step 2: Run it to verify it fails**

Run: `ctest --test-dir build/linux-debug -R "test_deepseek_moe_pro_selfcheck" -V`
Expected: FAIL — hybrid mode unwired.

- [ ] **Step 3: Implement the adapter and the seam call**

`cpu_budget_bytes` is **derived, not fixed**: `ram_available - resident_bytes - reserve`, and when that is below one layer's cold set the plan refuses per layer and falls back to the GPU path — which is exactly the governor-refusal path Task 6 tests. The 5-slot device cache stays as it is (the split reads `h_slot_of`); do **not** enable `LSX_DEEPSEEK_PRO_PIN`.

- [ ] **Step 4: Verify, then attribute**

Run the hybrid selfcheck in both modes, then a 64-token timed run and fill in this table in the open-tasks file (the acceptance requires the *attribution*, not a target number):

| term | ms/token | how measured |
|---|---|---|
| expert copy (GPU side) | | `stats.wait_ms` + the existing copy accounting |
| CPU expert compute | | `stats.cpu_ms` |
| NVMe / page-cache misses | | `/proc/<pid>/io` read_bytes delta, or `minor/major` fault counters |
| remainder (attention, HC, router, head) | | total − the three above |

- [ ] **Step 5: Commit**

```bash
git add libs/lsxcommon/src/deepseek_moe_pro_inference_moe.cu libs/lsxcommon/src/deepseek_moe_pro_load.cu libs/lsxcommon/src/deepseek_moe_pro_model.cpp models/deepseek-ai/DeepSeek-V4-Pro-0813.json tests/test_deepseek_moe_pro_selfcheck.cpp docs/open-tasks/live/models/deepseek-v4-pro-0813.md
git commit -m "feat: run DeepSeek-V4-Pro routed experts on the host CPU with attribution"
```

---

### Task 12: Residency and warming policy, with the >RAM decision table

**Files:**
- Modify: `libs/lsxcommon/src/cpu_moe_hybrid.cpp` (governor lease + warm accounting), `libs/lsxcommon/include/lsxcommon/cpu_moe_hybrid.h` (`WarmExpertTree`), each pilot's loader call site
- Test: `tests/test_cpu_moe_hybrid_split.cpp` (budget cases)

**Interfaces:**
- Produces:
```cpp
struct WarmResult { int64_t requested_bytes = 0; int64_t warm_bytes = 0;
                    double ms = 0.0; int64_t page_cache_hit_pct = 0; };
// Sequential WILLNEED over a tree, bounded by `budget_bytes` (<=0: the governor's
// kHostRam grantable bytes). Never pins. Logs one line either way.
WarmResult WarmExpertTree(const std::vector<std::string> &layer_dirs,
                          int64_t budget_bytes);
```

- [ ] **Step 1: Write the failing test**

```cpp
TEST_CASE("warm: a zero budget warms nothing and reports it")
TEST_CASE("warm: the plan never exceeds the budget when the tree is larger")
TEST_CASE("hybrid: a lease refusal turns every layer into the GPU path")
```

- [ ] **Step 2: Run to verify failure**, **Step 3: implement**, **Step 4: verify** — `ctest -R test_cpu_moe_hybrid_split -V` → all cases pass.

- [ ] **Step 5: Write the decision table** into `docs/open-tasks/live/models/deepseek-v4-pro-0813.md` and `…/mistral-large-4-1t-a52b.md`: for each > RAM tree — size, RAM, achievable warm fraction, measured NVMe read rate, and whether the hybrid helps, is neutral, or should stay GPU-only. Commit:

```bash
git commit -m "feat: bound and report host expert-tree warming for the hybrid path"
```

---

### Task 13: Numeric contract amendment and per-profile goldens

**Files:**
- Modify: `docs/numeric-contract.md` (§1.1), `libs/lsxcommon/src/golden_profile.cpp` (profile name plumbing only), the three manifests' `profiles`, `docs/MODELS.md` (regenerated)

- [ ] **Step 1: Write the amendment**

In `docs/numeric-contract.md` §1.1, extend the pair table with `hybrid-cpu-expert ↔ nvfp4 (same model)` and state: R1, deterministic per run, bit-identical for any pool size, rel-L2 ≤ 1e-3 measured, top-1/top-5 identical, gate verdicts identical. Cite Task 7's logged rel-L2 as the measured value and tighten the declared bound to it once three pilots have produced one.

- [ ] **Step 2: Verify the guards**

Run: `ctest --preset linux-debug` → all fast targets green, including `test_manifest_sync` (after `python3 tools/gen_model_manifest.py --docs docs/MODELS.md --root .`), `test_model_suite_guard`, `test_model_independence_guard`, `test_ctest_labels_guard`, `test_logging_guard`, `test_absl_format_guard`, `test_infrastructure_guard`, `test_exec_dispatch_guard`.
Expected: `100% tests passed`.

- [ ] **Step 3: Commit**

```bash
git add docs/numeric-contract.md docs/MODELS.md libs/lsxcommon/src/golden_profile.cpp models/ai-sage/GigaChat4-708B-A41B.json models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.json models/deepseek-ai/DeepSeek-V4-Pro-0813.json
git commit -m "docs: declare the hybrid-cpu-expert numeric class and its per-profile goldens"
```

---

### Task 14: The layer's report and branch close

**Files:**
- Create: `docs/model-reports/2026-12-01-host-cpu-moe-backend.md`
- Modify: `CHANGELOG.md`, `docs/OPEN_TASKS.md` (rows for the three pilots already added per task)

- [ ] **Step 1: Run the full scoped verification and record it verbatim**

```bash
ctest --preset linux-debug                       # guards, ~171 targets
ctest --test-dir build/linux-debug -R "gigachat" -j 1
ctest --test-dir build/linux-debug -R "nemotron" -j 1
ctest --test-dir build/linux-debug -R "deepseek_moe_pro" -j 1
```
Expected: all green. State explicitly in the report that the `-inference`/`-convert` label sweeps were **not** run, and why (model-scoped change, `AGENTS.md`).

- [ ] **Step 2: Write the report** with the measured band per pilot against the spec's predictions (7–9 / 2.3–2.5 / attribution), the achieved `rel-L2`, `cpu_gbps`, hit rates, the attribution table for V4-Pro, and every place the prediction was wrong.

- [ ] **Step 3: Commit**

```bash
git add docs/model-reports/2026-12-01-host-cpu-moe-backend.md CHANGELOG.md docs/OPEN_TASKS.md
git commit -m "docs: report the host CPU AVX-512 MoE backend stage 1"
```

---

## Self-review

**Spec coverage.** §5.1 seam → Task 6; §5.2 split policy → Task 5; §5.3 numeric core and four f16 boundaries → Tasks 2–3; §5.4 store views, no pin, warming → Tasks 8, 12; §5.5 join → Task 6; §5.6 pool → Task 1; §5.7 placement/dispatch/guards → Task 4 (+ the guard lists in each task's commit); §5.8 targets → Tasks 1–7 and per-model targets in 8/10/11; §6 numeric → Task 7 + Task 13; §7 complement B → Task 12 (measured decision, no predictive prefetch built); §8 acceptance → Tasks 9/10/11 (bands) + 13/14 (guards, docs); §9 phases → the five phases are the task groups. §2 non-goals: nothing in the plan adds prefill, a GPU-less path, a residency eviction policy for NVMe, or predictive prefetch.

**Unresolved disagreement with the spec, resolved here.** The spec's `RoutedMoeSpec` did not carry an activation variant or an expert width; Nemotron Ultra's experts are `relu²` on the 2048-wide latent (`nemotron_moe_ultra_inference_pipeline.cu:404-415`), so `MoeShape` and `Activation` are added and Task 3 tests both. The spec's single `d_x` was also insufficient for the latent bridge — the seam takes the expert input width from `MoeShape::in`, and the latent projections stay with the family.

**Type consistency.** `Proj`/`ExpertView`/`MoeShape`/`Activation`/`MoeStats`/`Placement`/`SplitPlan`/`RoutedMoeSpec`/`HybridContext` are defined once (Tasks 2, 3, 5, 6) and only referenced afterwards. `RunRoutedMoeHybrid`'s signature in Task 6 is what Tasks 8/10/11 call. `cpu_bytes` is `int64_t` everywhere; `bytes` on `ExpertView` and `SplitPlan` agree.

**Review Focus coverage.** (1) non-gated expert → Task 3 case 2, exercised for real in Task 10; (2) `K_c` 0/1 → Task 6 case 3 (+ Task 5's 0 %/100 % cases); (3) bad ids → Task 5 case 1; (4) abort mid-layer and lease refusal → Task 6 case 4 and Task 12 case 3; (5) no AVX-512 → Task 2's scalar-path equality and Task 4's `neon` row.

**Proportion.** Fourteen tasks, five of them host-only and testable without a GPU; the plan carries signatures and assertions, not bodies, except where an algorithm or an exact transfer sequence is the decision.

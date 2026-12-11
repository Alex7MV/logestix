// cpu_thread_pool — the host worker pool the AVX-512 routed-expert FFN runs on.
//
// Deliberately NOT OpenMP: this tree has no OpenMP dependency and the backend
// must not introduce a compiler-runtime requirement for a feature that has to
// build on MSVC, AOCC and GCC alike.
//
// Contract (all of it pinned by tests/test_cpu_thread_pool.cpp):
//   * Run() calls fn(i) EXACTLY ONCE for every i in [begin, end).
//   * The partition is STATIC and contiguous: for a given (Size, begin, end),
//     index i always runs on the same worker. That is what makes the numeric
//     result of a row-parallel kernel independent of the pool size — the whole
//     determinism claim of the CPU MoE layer rests on it.
//   * Size() == 1 runs everything inline on the calling thread (no thread is
//     created at all), so a single-threaded build or a 1-core container still
//     gets a correct, non-blocking Run.
//   * The abort flag is polled once per chunk; a Run that returns false has
//     called fn for strictly fewer than all indices.
//
// Host-only header: <thread>/<atomic>/<functional> but no CUDA, no Arrow, no
// absl. Reachable from host TUs only (the kernel layer passes it by reference,
// it is never included from a .cu).
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>

namespace lsxcommon {
namespace cpu {

class ThreadPool {
public:
    // threads <= 0 => physical cores of this host (never the SMT sibling count),
    // clamped to [1, 256].
    explicit ThreadPool(int threads);
    // Waits for any in-flight Run() to finish, then stops and joins the workers.
    ~ThreadPool();

    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;

    int Size() const noexcept;

    // Calls fn(i) exactly once for every i in [begin, end), divided into
    // contiguous chunks. Returns false iff `abort` was observed set, in which
    // case some indices were skipped. A null `abort` never stops early. An
    // empty range returns true without calling fn.
    //
    // Thread-safe against ONE concurrent Run (the callers in this tree are
    // single-stream). Not reentrant: fn must not call Run on the same pool.
    bool Run(std::int64_t begin, std::int64_t end,
             const std::atomic<bool> *abort,
             const std::function<void(std::int64_t)> &fn);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Physical cores of this host, or 1 when it cannot be determined. The single
// place the "physical, not logical" rule is implemented, so exec_dispatch and
// the pool cannot disagree.
int PhysicalCoreCount();

// Safety ceiling for host routed-expert threads, matching ThreadPool's own hard
// clamp. This is NOT a measured memory-bandwidth knee: the previous value (64)
// came from a sequential file probe and cost 15% on the first model measured
// with gathered expert reads (G11/O5). A per-host saturation policy needs a
// probe with the real access pattern; until one exists, physical cores are the
// honest default and `LSX_CPU_MOE_THREADS` remains the explicit cap.
inline constexpr int kHybridMaxThreads = 256;

// The pool size the hybrid backend should build:
//   clamp(physical_cores, 1, kHybridMaxThreads)
//
// The second argument is retained for source compatibility and for a future
// caller that has measured a real per-host knee. It is deliberately ignored:
// the old `kHostStreamGbs / kPerThreadStreamGbs` constant came from a sequential
// read probe that did not predict gathered top-k expert reads, and applying it
// silently shrank an 80-thread pool to 64. `0` or a negative value means
// "unmeasured", exactly like the previous API; a positive value no longer
// invents a ceiling from a constant calibrated on one access pattern.
int HybridThreadTarget(int physical_cores, double host_stream_gbs);

} // namespace cpu
} // namespace lsxcommon

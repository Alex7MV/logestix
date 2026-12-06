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

// Upper bound on host routed-expert threads. The pool is BANDWIDTH-bound, not
// core-bound: each participant streams NVFP4 expert planes out of host RAM, so
// past the point where the memory subsystem saturates, extra threads buy
// contention instead of throughput.
//
// 64 is the measured saturation point of this tree's development machine — a
// probe over a real `layer_10` expert directory read 210 GB/s at 64 threads
// (docs/open-tasks/live/models/gigachat4-708b-a41b.md §G6), and the shipped
// 708B host-FFN layer reached 108 GB/s effective with the 80-thread default.
inline constexpr int kHybridMaxThreads = 64;

// Stream bandwidth one AVX-512 participant needs to keep its pipeline fed. It is
// DERIVED, not chosen: the probe measured kHostStreamGbs at kHybridMaxThreads, so
// a host that reaches the same ceiling yields exactly the cap and a host with
// half the bandwidth yields exactly half the pool. Written as the division so the
// two numbers cannot drift apart.
inline constexpr double kHostStreamGbs = 210.0;
inline constexpr double kPerThreadStreamGbs = kHostStreamGbs / kHybridMaxThreads;

// The pool size the hybrid backend should build:
//   min(physical cores, kHybridMaxThreads, host_stream_gbs / kPerThreadStreamGbs)
// clamped to at least one participant.
//
// `host_stream_gbs` is the host's achievable streaming read bandwidth; 0 or a
// negative value means "not measured", which falls back to the core/cap terms
// rather than refusing to run a pool. The argument exists so a caller that DID
// measure its box (a slower memory subsystem, a VM, a different socket) gets a
// smaller pool than the cap instead of the same 64.
int HybridThreadTarget(int physical_cores, double host_stream_gbs);

} // namespace cpu
} // namespace lsxcommon

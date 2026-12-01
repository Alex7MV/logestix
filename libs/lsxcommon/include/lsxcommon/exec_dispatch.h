#pragma once

// ── One dispatcher for execution-optimisation decisions ────────────────────
//
// Every "which kernel family / which tile / which geometry" question in this
// tree used to be answered where it was asked: `prop.major == 12` inside
// lsx_tc_gemm.cu (three times), `cc_major == 12` inside gpu_perf.cpp, an SM-count
// threshold inside a kernel. That is a per-architecture table written as an `if`
// in the file that consumes it, so a new arch row is a hunt and a wrong row is
// silent.
//
// Here the table exists once, keyed on `hw::HardwareTarget` — the same identity
// the codec admission gate uses ("nvidia:sm_120", "nvidia:sm_86",
// "nvidia:sm_87", "cpu:*"). A consumer asks the plan, never the device:
//
//   exec::ActiveExecPlan().tc_nvfp4          // may this target run the FP4 MMA?
//   exec::ActiveExecPlan().int8_gemm_w8a16   // ... the W8A16 prefill GEMM?
//
// WHAT THIS IS NOT. It is not a numeric switch. Two targets in one R3 set emit
// the same bits because they execute the same kernel with the same geometry, so
// the GPU rows below deliberately share ONE set of geometry constants: sm_86 and
// sm_87 differ in shared-memory capacity and nothing else that matters here, and
// the tile is sized for the smaller tier so a single binary serves both.
// Device-derived throughput inputs (SM count, clocks, cache size) stay with the
// perf passport (gpu_perf.h) and the governor: they size caches and pick how many
// blocks to run, never what arithmetic a block performs.
//
// This header is reachable from `.cu`/`.cuh` TUs, so it carries PODs,
// hardware_target.h and `<string>` only: no absl, no Arrow, no logging.

#include <cstdint>
#include <string>

#include "lsxcommon/hardware_target.h"

namespace lsxcommon {
namespace exec {

// One row of the table. Everything a launcher needs to know about the target it
// is about to run on, and nothing about the device it happens to be.
struct ExecPlan {
    hw::HardwareTarget target;      // the row this plan came from

    // ── kernel families the target executes natively ──────────────────────
    bool tc_f16_bf16 = false;       // mma.sync.aligned.m16n8k16 (f16/bf16, f32 acc)
    bool tc_nvfp4 = false;          // kind::mxf4nvf4 block-scale MMA (sm_120a/121a)
    bool tc_f8f6f4 = false;         // kind::f8f6f4 (E4M3)
    bool int8_gemv = false;         // gemv::RunLxGemmVecInt8 (decode)
    bool int8_gemm_w8a16 = false;   // RunW8A16Gemm (prefill)

    // Default for the TC fast-math policy. On a target with no FP4 tensor core
    // there is nothing to default-enable, so the flag is false there — the same
    // value the old `cc_major == 12` test produced.
    bool tc_fast_math_default = false;

    // Shared-memory tier a persistent tile may be sized for, in bytes. For the
    // {sm_86, sm_87} pair this is the SMALLER tier (99 KB) on purpose: one
    // binary serves both cards, and a tile that only fits 163 KB would make the
    // kernel — and therefore the bits — depend on which card is installed.
    int smem_per_block_bytes = 0;

    // ── fixed geometry (identical across a target set, by construction) ───
    int gemv_warps_per_row = 1;     // RunLxGemmVec / RunLxGemmVecInt8
    int gemv_rows_per_block = 8;    // 256 threads per block
    int gemm_tile_m = 0;            // RunW8A16Gemm tile
    int gemm_tile_n = 0;
    int gemm_tile_k = 0;

    // ── the HOST's capability to run routed experts (design §5.7) ─────────
    //
    // This is a property of the machine, not of the GPU in it: the same card
    // pairs with an EPYC that has AVX-512 and with a box that does not. It is
    // therefore filled from one cached CPUID probe rather than from the device
    // row, and `cpu_moe_hybrid` is false on a cpu:* row because a CPU target has
    // no device to split a layer with.
    //
    // Placement only. It selects WHICH executor computes an expert, never what
    // arithmetic that executor performs, so it cannot make a model's bits depend
    // on a device property (numeric-contract §1.1 item 4).
    bool cpu_avx512_expert_gemv = false;  // may the host AVX-512 FFN run here?
    bool cpu_moe_hybrid = false;          // may a layer be split CPU/GPU?
    int cpu_threads_default = 0;          // physical cores the pool should start
};

// The table. Pure: no hardware call, so the whole matrix is testable on a host
// with no accelerator attached.
ExecPlan ResolveExecPlan(const hw::HardwareTarget &t);

// The plan for this process, resolved once from hw::ActiveTarget(). Re-resolved
// when the active target changes (which only the test override can do), so a
// scoped override cannot leave a stale plan behind.
const ExecPlan &ActiveExecPlan();

// Drops the cached plan. Only meaningful next to
// hw::ResetActiveTargetForTesting(); tests use the pair.
void ResetActiveExecPlanForTesting();

} // namespace exec
} // namespace lsxcommon

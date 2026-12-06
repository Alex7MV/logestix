// Execution dispatcher: the per-target table (Task 17a).
//
// The table is a pure function of a HardwareTarget, so the whole matrix is
// testable on a host with no Ampere card attached. What these cases pin:
//
//   * an Ampere row executes the 16-bit MMA and the W8A16 kernels and NOTHING
//     FP4/FP8 (invariant I1: no software emulation);
//   * sm_86 and sm_87 share one geometry — one binary, one tile, one numeric
//     path, because the R3 set is the pair and a tile sized for Orin's 163 KB
//     would change the bits on a 3090;
//   * an unknown or unsupported arch resolves to an EMPTY plan, so a
//     mis-detected device fails closed;
//   * ActiveExecPlan() follows the active target, including a scoped override.
#include <catch2/catch_all.hpp>

#include <string>

#include "lsxcommon/cpu_thread_pool.h"
#include "lsxcommon/exec_dispatch.h"
#include "lsxcommon/hardware_target.h"

namespace hw = lsxcommon::hw;
namespace exec = lsxcommon::exec;

TEST_CASE("Blackwell (sm_120/121) runs every path this tree has")
{
    for (int minor : {0, 1}) {
        const auto t = hw::TargetFromComputeCapability(12, minor);
        const auto p = exec::ResolveExecPlan(t);
        INFO(t.Id());
        REQUIRE(p.target == t);
        CHECK(p.tc_f16_bf16);
        CHECK(p.tc_nvfp4);
        CHECK(p.tc_f8f6f4);
        CHECK(p.int8_gemv);
        CHECK(p.int8_gemm_w8a16);
        CHECK(p.tc_fast_math_default);
        CHECK(p.smem_per_block_bytes >= 99 * 1024);
    }
}

TEST_CASE("Ampere executes int8 and 16-bit MMA, never an FP4 or FP8 path")
{
    for (int minor : {6, 7}) {
        const auto t = hw::TargetFromComputeCapability(8, minor);
        const auto p = exec::ResolveExecPlan(t);
        INFO(t.Id());
        CHECK(p.tc_f16_bf16);
        CHECK_FALSE(p.tc_nvfp4);
        CHECK_FALSE(p.tc_f8f6f4);
        CHECK(p.int8_gemv);
        CHECK(p.int8_gemm_w8a16);
        CHECK_FALSE(p.tc_fast_math_default);
        // The SMALLER tier: one binary serves a 3090 and an Orin NX.
        CHECK(p.smem_per_block_bytes == 99 * 1024);
    }
}

TEST_CASE("sm_86 and sm_87 differ in identity and in nothing numeric")
{
    const auto a = exec::ResolveExecPlan(hw::TargetFromComputeCapability(8, 6));
    const auto b = exec::ResolveExecPlan(hw::TargetFromComputeCapability(8, 7));
    REQUIRE(a.target != b.target);
    CHECK(a.gemv_warps_per_row == b.gemv_warps_per_row);
    CHECK(a.gemv_rows_per_block == b.gemv_rows_per_block);
    CHECK(a.gemm_tile_m == b.gemm_tile_m);
    CHECK(a.gemm_tile_n == b.gemm_tile_n);
    CHECK(a.gemm_tile_k == b.gemm_tile_k);
    CHECK(a.smem_per_block_bytes == b.smem_per_block_bytes);
    // And the tile is declared at all, so a kernel cannot silently pick its own.
    CHECK(a.gemm_tile_m > 0);
    CHECK(a.gemm_tile_n > 0);
    CHECK(a.gemm_tile_k > 0);
    CHECK(a.gemv_rows_per_block > 0);
}

TEST_CASE("a Blackwell plan does not invent a different tile for the same "
          "profile")
{
    const auto blackwell =
        exec::ResolveExecPlan(hw::TargetFromComputeCapability(12, 0));
    const auto ampere =
        exec::ResolveExecPlan(hw::TargetFromComputeCapability(8, 6));
    REQUIRE(blackwell.smem_per_block_bytes > ampere.smem_per_block_bytes);
    CHECK(blackwell.gemm_tile_m == ampere.gemm_tile_m);
    CHECK(blackwell.gemm_tile_n == ampere.gemm_tile_n);
    CHECK(blackwell.gemm_tile_k == ampere.gemm_tile_k);
    CHECK(blackwell.gemv_warps_per_row == ampere.gemv_warps_per_row);
}

TEST_CASE("unsupported, unknown and cpu targets execute no accelerator path")
{
    // sm_80 and sm_89 are not targets (AGENTS.md): empty plan, gate refuses.
    for (const auto &t : {hw::TargetFromComputeCapability(8, 0),
                          hw::TargetFromComputeCapability(8, 9),
                          hw::TargetFromComputeCapability(9, 0),
                          hw::HardwareTarget{}}) {
        const auto p = exec::ResolveExecPlan(t);
        INFO(t.Id());
        CHECK_FALSE(p.tc_f16_bf16);
        CHECK_FALSE(p.tc_nvfp4);
        CHECK_FALSE(p.int8_gemv);
        CHECK_FALSE(p.int8_gemm_w8a16);
        CHECK(p.smem_per_block_bytes == 0);
        CHECK(p.gemm_tile_m == 0);
    }
    const auto cpu = exec::ResolveExecPlan(
        hw::TargetFromCpuFeatures(true, true, true, true, false, false));
    CHECK_FALSE(cpu.int8_gemv);
    CHECK_FALSE(cpu.int8_gemm_w8a16);
    CHECK(cpu.smem_per_block_bytes == 0);
}

TEST_CASE("ActiveExecPlan follows the active target, override included")
{
    const hw::HardwareTarget saved = hw::ActiveTarget();
    hw::SetActiveTargetForTesting(hw::TargetFromComputeCapability(8, 6));
    exec::ResetActiveExecPlanForTesting();
    REQUIRE(exec::ActiveExecPlan().target.Id() == "nvidia:sm_86");
    CHECK(exec::ActiveExecPlan().int8_gemm_w8a16);
    CHECK_FALSE(exec::ActiveExecPlan().tc_nvfp4);

    // A second override on the SAME storage object must be noticed: the cached
    // plan may not outlive the target it described.
    hw::SetActiveTargetForTesting(hw::TargetFromComputeCapability(12, 0));
    REQUIRE(exec::ActiveExecPlan().target.Id() == "nvidia:sm_120");
    CHECK(exec::ActiveExecPlan().tc_nvfp4);

    hw::SetActiveTargetForTesting(saved);
    exec::ResetActiveExecPlanForTesting();
    hw::ResetActiveTargetForTesting();
}

// ── The host CPU MoE capability (design §5.7) ─────────────────────────────
//
// This is a property of the MACHINE, not of the card in it: the same 5090 pairs
// with an EPYC that has AVX-512 and with a box that does not. So the flag must
// agree across every GPU row on one host, and it must be false on an arch the
// tree does not support (an empty row may not silently gain a capability).
TEST_CASE("exec plan: the host CPU FFN capability does not depend on the GPU")
{
    const auto nv120 = lsxcommon::exec::ResolveExecPlan(
        lsxcommon::hw::TargetFromId("nvidia:sm_120", nullptr));
    const auto nv86 = lsxcommon::exec::ResolveExecPlan(
        lsxcommon::hw::TargetFromId("nvidia:sm_86", nullptr));
    const auto cpu = lsxcommon::exec::ResolveExecPlan(
        lsxcommon::hw::TargetFromId("cpu:avx512+bf16+vnni", nullptr));
    const auto neon = lsxcommon::exec::ResolveExecPlan(
        lsxcommon::hw::TargetFromId("cpu:neon+dotprod", nullptr));
    const auto unsupported = lsxcommon::exec::ResolveExecPlan(
        lsxcommon::hw::TargetFromId("nvidia:sm_80", nullptr));

    // Same answer on two different GPU rows.
    CHECK(nv120.cpu_avx512_expert_gemv == nv86.cpu_avx512_expert_gemv);
    CHECK(nv120.cpu_moe_hybrid == nv86.cpu_moe_hybrid);
    CHECK(nv120.cpu_threads_default == nv86.cpu_threads_default);

    // The hybrid needs a device to split with, so a cpu:* row never has it.
    CHECK_FALSE(cpu.cpu_moe_hybrid);
    CHECK_FALSE(neon.cpu_moe_hybrid);
    // ... and a neon host has no AVX-512 FFN at all.
    CHECK_FALSE(neon.cpu_avx512_expert_gemv);
    CHECK(cpu.cpu_avx512_expert_gemv);

    // An arch this tree does not support keeps an EMPTY row: no capability.
    CHECK_FALSE(unsupported.cpu_avx512_expert_gemv);
    CHECK_FALSE(unsupported.cpu_moe_hybrid);

    CHECK(nv120.cpu_threads_default >= 1);
    // The hybrid pool is sized to the HOST MEMORY CEILING, not to the core
    // count: it streams expert planes, so on a box with more cores than the
    // measured saturation point the extra participants only add contention.
    // Pinned through the shared planner so this cannot drift from the pool.
    CHECK(nv120.cpu_threads_default ==
          lsxcommon::cpu::HybridThreadTarget(lsxcommon::cpu::PhysicalCoreCount(),
                                             lsxcommon::cpu::kHostStreamGbs));
    CHECK(nv120.cpu_threads_default <= lsxcommon::cpu::kHybridMaxThreads);
}

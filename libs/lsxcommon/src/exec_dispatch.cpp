// exec_dispatch.cpp — the execution-optimisation table (see
// include/lsxcommon/exec_dispatch.h).
//
// One switch per vendor, one row per arch this tree targets. The comment on each
// row is the hardware reason, not a restatement of the flags: that is what makes
// a future arch a decision instead of a copy-paste.

#include "lsxcommon/exec_dispatch.h"

#include "lsxcommon/cpu_moe.h"
#include "lsxcommon/cpu_thread_pool.h"

#include <mutex>

namespace lsxcommon {
namespace exec {

namespace {

// One cached CPUID probe for the whole process. Deliberately a cache and not a
// device query: ResolveExecPlan stays pure for the GPU rows, so the whole table
// is still testable on a box with no accelerator attached.
bool HostAvx512Once()
{
    static const bool ok = cpu::moe::HostHasAvx512();
    return ok;
}

// Shared geometry for every NVIDIA target: one W8A16 kernel, one tile, so the
// bits do not depend on which card is installed. Sized for the 99 KB tier.
constexpr int kNvGemvRowsPerBlock = 8;
constexpr int kNvTileM = 64;
constexpr int kNvTileN = 64;
constexpr int kNvTileK = 32;

// Per-block shared-memory tiers (CUDA C programming guide, compute capability
// table): 8.6 -> 99 KB usable of 100 KB per SM; 8.7 -> 163 KB usable of 164 KB;
// 12.0/12.1 -> 227 KB usable of 228 KB.
constexpr int kSmemAmpereGa10x = 99 * 1024;
constexpr int kSmemBlackwell = 227 * 1024;

// Ampere row: 16-bit MMA (mma.m16n8k16) and IMMA (mma.m16n8k32.s8) are native;
// block-scale FP4/FP8 tensor cores and TMA are not. `int8-gemm-w8a16` is the
// {sm_86, sm_87} profile's prefill kernel and IS available — it dequantizes the
// int8 weight tile to f16 in shared memory and uses the 16-bit MMA, so it needs
// nothing GA10x lacks.
void FillAmpere(ExecPlan *p)
{
    p->tc_f16_bf16 = true;
    p->tc_nvfp4 = false;
    p->tc_f8f6f4 = false;
    p->int8_gemv = true;
    p->int8_gemm_w8a16 = true;
    p->tc_fast_math_default = false;   // nothing FP4 to accelerate
    p->smem_per_block_bytes = kSmemAmpereGa10x;
    p->gemv_warps_per_row = 1;
    p->gemv_rows_per_block = kNvGemvRowsPerBlock;
    p->gemm_tile_m = kNvTileM;
    p->gemm_tile_n = kNvTileN;
    p->gemm_tile_k = kNvTileK;
}

// Blackwell consumer row: every path this tree has, including the block-scale
// FP4 MMA the nvfp4 profile is built on and the W8A16 kernels (the int8 profile
// is executable on Blackwell by design, spec §2.6). The smem tier is larger but
// the TILE is the Ampere one: a nvfp4/int8 artifact must produce the same bits
// on sm_120 as on sm_86 when both run the same profile.
void FillBlackwell(ExecPlan *p)
{
    p->tc_f16_bf16 = true;
    p->tc_nvfp4 = true;
    p->tc_f8f6f4 = true;
    p->int8_gemv = true;
    p->int8_gemm_w8a16 = true;
    p->tc_fast_math_default = true;
    p->smem_per_block_bytes = kSmemBlackwell;
    p->gemv_warps_per_row = 1;
    p->gemv_rows_per_block = kNvGemvRowsPerBlock;
    p->gemm_tile_m = kNvTileM;
    p->gemm_tile_n = kNvTileN;
    p->gemm_tile_k = kNvTileK;
}

// CPU row: the neutral host kernels exist for F32 only. Every accelerator flag
// stays false, so a `.fb` declaring I8/BF16 on a CPU target is refused by the
// capability mask and never reaches a kernel that would emulate it.
void FillCpu(ExecPlan *p, const hw::HardwareTarget &t)
{
    // For a cpu:* row the TARGET is the CPU, so its own arch spelling is the
    // authority — not this process's CPUID. A cpu:neon target describes a Jetson,
    // and asking the host "do you have AVX-512?" would answer for the machine
    // that happens to be running the table.
    p->cpu_avx512_expert_gemv = t.arch.rfind("avx512", 0) == 0;
    // No device to split a layer with, so the hybrid placement is off.
    p->cpu_moe_hybrid = false;
    p->cpu_threads_default =
        cpu::HybridThreadTarget(cpu::PhysicalCoreCount(), cpu::kHostStreamGbs);
}

} // namespace

ExecPlan ResolveExecPlan(const hw::HardwareTarget &t)
{
    ExecPlan p;
    p.target = t;
    switch (t.vendor) {
    case hw::Vendor::kNvidia:
        if (t.arch == "sm_120" || t.arch == "sm_121") {
            FillBlackwell(&p);
        } else if (t.arch == "sm_86" || t.arch == "sm_87") {
            FillAmpere(&p);
        }
        // Any other nvidia arch is not a supported target (hw::SupportedCodecs
        // returns 0 for it), so the plan stays empty and the load gate refuses
        // before a kernel is asked for anything.
        break;
    case hw::Vendor::kCpu:
        FillCpu(&p, t);
        break;
    case hw::Vendor::kAmd:
    case hw::Vendor::kUnknown:
        break;
    }
    // The host's ability to compute routed experts is INDEPENDENT of the device
    // row: the same 5090 pairs with an EPYC that has AVX-512 and with a box that
    // does not. Filled only for a row that actually exists (smem>0 marks a real
    // nvidia row), so an unsupported arch still refuses at the codec gate.
    if (t.vendor == hw::Vendor::kNvidia && p.smem_per_block_bytes > 0) {
        p.cpu_avx512_expert_gemv = HostAvx512Once();
        p.cpu_moe_hybrid = p.cpu_avx512_expert_gemv;
        // Bandwidth-bound, not core-bound: the pool streams NVFP4 expert planes
        // out of host RAM, so it is sized to the memory ceiling and capped, not
        // to the core count. On an 80-core box the old core-count sizing built
        // 80 participants against a 64-thread saturation point.
        p.cpu_threads_default =
            cpu::HybridThreadTarget(cpu::PhysicalCoreCount(), cpu::kHostStreamGbs);
    }
    return p;
}

namespace {

std::mutex g_plan_mu;
ExecPlan g_plan;
const hw::HardwareTarget *g_plan_for = nullptr;

} // namespace

const ExecPlan &ActiveExecPlan()
{
    std::lock_guard<std::mutex> lock(g_plan_mu);
    const hw::HardwareTarget &t = hw::ActiveTarget();
    // Re-resolve on a different target object OR a different id. The second test
    // matters because the test override reuses one storage object: an override
    // that moves the process from sm_86 to sm_120 must not keep the old row.
    if (g_plan_for != &t || g_plan.target != t) {
        g_plan = ResolveExecPlan(t);
        g_plan_for = &t;
    }
    return g_plan;
}

void ResetActiveExecPlanForTesting()
{
    std::lock_guard<std::mutex> lock(g_plan_mu);
    g_plan = ExecPlan{};
    g_plan_for = nullptr;
}

} // namespace exec
} // namespace lsxcommon

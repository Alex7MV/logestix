// cpu_moe_hybrid.cpp — the placement policy (Task 5: the split half).
//
// Host-only and CUDA-free by design: the policy is the thing worth testing on a
// box with no accelerator, and it is also the thing whose mistakes are silent
// (an expert quietly omitted is a wrong model, not a slow one).
#include "lsxcommon/cpu_moe_hybrid.h"

namespace lsxcommon {
namespace cpu {
namespace moe {

SplitPlan PlanSplit(const Placement *p, int k, std::int64_t cpu_budget_bytes,
                    bool *budget_refused)
{
    SplitPlan plan;
    plan.Clear();
    if (budget_refused != nullptr) *budget_refused = false;
    if (p == nullptr || k <= 0) return plan;

    // Pass 1: classify. Drop invalids, count the CPU side's bytes.
    std::int64_t cpu_bytes = 0;
    for (int i = 0; i < k; ++i) {
        const Placement &pl = p[i];
        if (!pl.valid) {
            ++plan.dropped;
            continue;
        }
        if (pl.on_device) {
            plan.gpu_k.push_back(i);
            plan.gpu_coeff.push_back(pl.coeff);
            continue;
        }
        if (pl.view.Valid()) {
            cpu_bytes += pl.view.bytes;
            plan.cpu_k.push_back(i);
            continue;
        }
        // Cold and unresolvable: it can only run on the GPU.
        plan.gpu_k.push_back(i);
        plan.gpu_coeff.push_back(pl.coeff);
    }

    // Rule 5: the whole layer falls back rather than producing a partial sum.
    // Note that the fallback keeps EVERY valid expert in gpu_k, including the
    // ones pass 1 put on the CPU list — the pre-hybrid path had all of them.
    if (cpu_budget_bytes >= 0 && cpu_bytes > cpu_budget_bytes) {
        plan.cpu_k.clear();
        plan.gpu_k.clear();
        plan.gpu_coeff.clear();
        plan.cpu_bytes = 0;
        for (int i = 0; i < k; ++i) {
            if (!p[i].valid) continue;
            plan.gpu_k.push_back(i);
            plan.gpu_coeff.push_back(p[i].coeff);
        }
        plan.budget_refused = true;
        if (budget_refused != nullptr) *budget_refused = true;
        return plan;
    }

    plan.cpu_bytes = cpu_bytes;
    return plan;
}

} // namespace moe
} // namespace cpu
} // namespace lsxcommon

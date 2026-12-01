// cpu_moe_hybrid.h — WHERE each routed expert of a layer is computed.
//
// Design §5.2. The decision is residency-based and automatic: an expert whose
// bytes already sit in a device slot is computed on the GPU, everything else on
// the host where its bytes live. Nothing here is a static quota — on a 32 GB card
// serving a 360-810 GB expert set the split degenerates to "the CPU does almost
// everything", which is the correct answer for that card, and the same code
// shifts work back as VRAM grows.
//
// This header is the split half only (Task 5). The seam that carries ids in and
// a row out lives in the same header once the GPU side exists.
//
// REACHABLE FROM .cu/.cuh, so: POD, std::, no CUDA, no Arrow, no absl.
#pragma once

#include <cstdint>
#include <vector>

#include "lsxcommon/cpu_moe.h"

namespace lsxcommon {
namespace cpu {
namespace moe {

// One expert of one layer's top-k, as the router produced it.
struct Placement {
    int id = -1;              // router id; -1 and out-of-range are legal inputs
    float coeff = 0.0f;       // the router's weight for this expert
    ExpertView view;          // host-resident expert; only used when !on_device
    bool on_device = false;   // the id is resident in a device slot
    int device_slot = -1;     // that slot, when on_device
    bool valid = false;       // false for -1 / out-of-range / unresolvable
};

// The placement for one layer. Vectors, reused across layers and tokens: the
// driver owns one and calls Clear() rather than allocating per layer.
struct SplitPlan {
    std::vector<int> cpu_k;      // positions into the Placement array, ascending
    std::vector<int> gpu_k;      // positions, ascending
    std::vector<float> gpu_coeff;  // coefficients of gpu_k, index-aligned with it
    std::int64_t cpu_bytes = 0;  // sum of the CPU experts' bytes (accounting)
    int dropped = 0;             // invalid placements skipped
    bool budget_refused = false; // the layer fell back to all-GPU on cost

    void Clear()
    {
        cpu_k.clear();
        gpu_k.clear();
        gpu_coeff.clear();
        cpu_bytes = 0;
        dropped = 0;
        budget_refused = false;
    }
};

// Decides placement for one layer.
//
// Pure: no CUDA, no store access, no allocation after the first call for a given
// k. `cpu_budget_bytes` < 0 means "no limit".
//
// Rules, in order:
//   1. an invalid placement is dropped (counted in `dropped`) and appears in
//      neither list — a -1 id must never reach an index;
//   2. a device-resident expert goes to the GPU list;
//   3. a cold expert with a usable host view goes to the CPU list;
//   4. a cold expert with NO usable view goes to the GPU list anyway: it cannot
//      be computed host-side, and dropping it would produce a silently wrong
//      expert rather than a slow one;
//   5. if the CPU side would exceed the budget, rules 3 and 4 collapse to
//      "everything on the GPU" — the pre-hybrid path — and budget_refused is
//      set. A partial answer is never produced.
//
// `budget_refused` is also reported through the returned plan so a caller can
// log the cause without passing the out-parameter.
SplitPlan PlanSplit(const Placement *p, int k, std::int64_t cpu_budget_bytes,
                    bool *budget_refused);

} // namespace moe
} // namespace cpu
} // namespace lsxcommon

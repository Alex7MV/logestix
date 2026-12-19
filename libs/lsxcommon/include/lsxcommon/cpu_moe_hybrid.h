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

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/cpu_moe.h"

// The seam's declarations name cudaStream_t / __half because its whole job is
// the host<->device handoff. The POD half above does not depend on them.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace lsxcommon {
namespace cpu {
namespace moe {

// Where a device-resident expert's planes live. Field-for-field what the
// families' own caches already produce (GigaChat's GcExpertView, DeepSeek's
// ExpertEntry view), so an adapter is a struct copy rather than arithmetic.
struct DeviceView {
    const std::uint8_t *gate_packed = nullptr;
    const std::uint8_t *gate_scales = nullptr;
    const std::uint8_t *up_packed = nullptr;
    const std::uint8_t *up_scales = nullptr;
    const std::uint8_t *down_packed = nullptr;
    const std::uint8_t *down_scales = nullptr;
    float gate_global_scale = 1.0f;
    float up_global_scale = 1.0f;
    float down_global_scale = 1.0f;

    bool Ok(Activation act) const
    {
        if (up_packed == nullptr || up_scales == nullptr || down_packed == nullptr ||
            down_scales == nullptr)
            return false;
        // A gated expert needs its gate plane; an ungated one must not claim one.
        if (act == Activation::kSiluGated)
            return gate_packed != nullptr && gate_scales != nullptr;
        return true;
    }
};

// One expert of one layer's top-k, as the router produced it.
struct Placement {
    int id = -1;              // router id; -1 and out-of-range are legal inputs
    float coeff = 0.0f;       // the router's weight for this expert
    ExpertView view;          // host-resident expert; only used when !on_device
    DeviceView device;        // device-resident planes; only used when on_device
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

// ── The seam (Task 6) ─────────────────────────────────────────────────────
//
// One call replaces "resolve + 3 expert GEMVs + activation + weighted sum" for a
// layer. Everything upstream (router, the D2H of ids) and downstream (shared
// expert) stays with the family.

// The layer's geometry plus its activation. `topk` is the router's k.
//
// The two activation launchers are supplied by the FAMILY because every pipeline
// already has its own device kernel for it (GigaChat's swiglu_f16_kernel is the
// reference shape). Inventing a neutral one here would mean a new device TU for
// arithmetic the families already run — and the seam must not become a second
// place where an expert's activation is defined.
using GatedActFn = cudaError_t (*)(cudaStream_t, const __half *gate,
                                  const __half *up, int n, float limit,
                                  __half *out);
using UngatedActFn =
    cudaError_t (*)(cudaStream_t, const __half *in, int n, __half *out);

// The family's weighted sum over the per-expert rows: out[h] =
// sum_e coeffs[e] * rows[e*n + h], f32 accumulate ascending. Every family
// already has this kernel (moe_weighted_sum_kernel / RunUltraMoeWeightedSum), so
// the seam applies the SAME arithmetic the pre-hybrid path did instead of
// re-deriving it. `coeffs` is a device array of `count` floats.
using WeightedSumFn = cudaError_t (*)(cudaStream_t, const __half *rows,
                                      const float *coeffs, int count, int n,
                                      float *out);
// The same weighted sum over F32 rows, for a family whose down-projection batch
// writes F32 (shape.down_f32_rows): pairs with the F32 expert-batch GEMV so the
// GPU hit subset keeps the family's own numeric contract.
using WeightedSumF32Fn = cudaError_t (*)(cudaStream_t, const float *rows,
                                         const float *coeffs, int count, int n,
                                         float *out);

// Optional family-native ORDERED JOIN. Families whose canonical device path
// has its own batched kernel set (GLM/DeepSeek V4's moe_gemv_*_batch chain)
// replace the whole GPU-subset + publish sequence with two hooks:
//
//   gpu_subset_rows   called in step 4 (before the CPU subset starts), on the
//                     compute stream: runs the family's device chain stage for
//                     the device-resident subset (leaving each slot's f16 down
//                     row in the family's own scratch);
//   gpu_ordered_join  called in step 6 (after the CPU subset finished): places
//                     the device-hit rows and the host-computed rows of the
//                     cold experts (ascending cpu_k order, pinned f16
//                     [n_cpu][out]) at their router positions and reduces all
//                     K rows in ascending router order in the family's own
//                     arithmetic.
//
// That is what keeps the hybrid placement bit-exact with the device-only
// chain instead of adding a second dot order and a different addition
// association (measured on Feynman-0-Flash: both differences flipped an FSI
// gate answer). shape.down_f32_rows must be false when the join hook is set.
using GpuSubsetRowsFn = cudaError_t (*)(cudaStream_t stream, void *user,
                                        const Placement *placements,
                                        const int *gpu_k, int n_gpu,
                                        const __half *d_x);
using GpuOrderedJoinFn = cudaError_t (*)(cudaStream_t stream, void *user,
                                         const Placement *placements, int k,
                                         const int *gpu_k, int n_gpu,
                                         const int *cpu_k, int n_cpu,
                                         const __half *h_cpu_rows,
                                         float *d_routed);

struct RoutedMoeSpec {
    MoeShape shape;
    int topk = 0;
    int experts_per_layer = 0;
    GatedActFn gated_act = nullptr;      // required for Activation::kSiluGated
    UngatedActFn ungated_act = nullptr;  // required for Activation::kRelu2Ungated
    WeightedSumFn weighted_sum = nullptr;  // required unless shape.down_f32_rows
    // Required instead of weighted_sum when shape.down_f32_rows is set.
    WeightedSumF32Fn weighted_sum_f32 = nullptr;
    // Optional: replaces the whole GPU-subset + publish sequence with the
    // family's ordered join. When set, the seam requires neither weighted_sum,
    // weighted_sum_f32 nor the activations for the GPU half, and
    // shape.down_f32_rows must be false.
    GpuSubsetRowsFn gpu_subset_rows = nullptr;
    GpuOrderedJoinFn gpu_ordered_join = nullptr;
    void *gpu_ordered_join_user = nullptr;
};

// Optional pre-staged handoff. When the caller has ALREADY copied this layer's
// router ids, coefficients and f16 activation into pinned host memory (e.g. on
// a side stream it synchronised), it passes them here and the seam skips its own
// D2H rendezvous and stream drain. That is what lets the host fold the CPU
// subset while the compute stream is still executing earlier kernels of the same
// layer: the seam then does no stream sync at all when every expert landed on
// the host (n_gpu == 0). All three pointers must stay valid until the call
// returns.
struct RoutedMoeHandoff {
    const int *h_ids = nullptr;
    const float *h_coeff = nullptr;
    const __half *h_x = nullptr;
};

// What one Infer run moved, for the instruments. Reset by the model per run.
struct MoeStats {
    std::int64_t layers = 0;
    std::int64_t experts_cpu = 0, experts_gpu = 0, experts_dropped = 0;
    std::int64_t cpu_bytes = 0, gpu_bytes = 0;
    std::int64_t budget_refusals = 0;
    // Host wall-clock, summed over the MoE layers that ran:
    //   handoff_ms     the rendezvous: the router's ids/coeffs and the f16
    //                  activation come back from the device before the host half
    //                  can start, and this is the block that pays for it;
    //   cpu_ms         the host FFN threads' own work (the cold experts);
    //   gpu_submit_ms  issuing the GPU hit-subset's launches — asynchronous, so
    //                  this is submission and NOT completion;
    //   gpu_wait_ms    blocking on the device stream — the seam no longer syncs
    //                  after the GPU subset (its merge is stream-ordered), so
    //                  this stays 0 on the current path and is kept for the
    //                  instruments/log schema;
    //   merge_ms       the join's submission: weighted sum / CPU-row H2D / the
    //                  device add, all enqueued on the stream (no host sync).
    double handoff_ms = 0.0;
    double cpu_ms = 0.0, gpu_submit_ms = 0.0, gpu_wait_ms = 0.0, merge_ms = 0.0;

    // Streamed bytes over the CPU's own wall time: the number that says whether
    // the host side is running at memory speed or at decode speed.
    double CpuGbps() const
    {
        return cpu_ms > 0.0 ? static_cast<double>(cpu_bytes) / 1e6 / cpu_ms : 0.0;
    }
    void Reset() { *this = MoeStats{}; }
};

struct HybridContext;
// Creates the context: the pool (threads <= 0 => physical cores, capped by
// LSX_CPU_MOE_THREADS), the pinned handoff and the device scratch.
bool InitHybridContext(HybridContext **out, int threads, int max_topk,
                       const RoutedMoeSpec &spec, std::string *error);
void FreeHybridContext(HybridContext *ctx);

// The pool and the configuration, so a caller can size or log without reaching
// into the opaque struct.
ThreadPool *HybridPool(HybridContext *ctx);
MoeStats &HybridStats(HybridContext *ctx);
// LSX_CPU_MOE: "off" forces the pre-hybrid all-GPU path, "all-cpu" forces every
// resolvable expert onto the host. Unset/anything else = automatic placement.
// These exist for the parity gate (both extremes must agree on top-1) and for
// diagnosis; they are not operator speed knobs.
void SetHybridMode(HybridContext *ctx, bool force_all_gpu, bool force_all_cpu);
// The host byte budget for one layer (acquired from the governor by the family).
void SetHybridCpuBudget(HybridContext *ctx, std::int64_t bytes);

// Resolves one router id to a Placement. Returns false when the id cannot be
// resolved at all (the caller then leaves the Placement invalid).
using PlacementResolver =
    bool (*)(void *user, int layer, int id, Placement *out);

// Runs one layer's routed experts.
//
//   d_ids, d_coeffs  the router's device output, length spec.topk
//   d_x              the layer's f16 activation, width spec.shape.in
//   d_routed         [spec.shape.out] f32, OVERWRITTEN (the callee zeroes it)
//
// Returns cudaSuccess and publishes the complete routed sum, or an error with
// d_routed untouched. An observed `abort` short-circuits before anything is
// copied back.
//
// The GPU hit-subset and the CPU cold-subset run concurrently; the two partial
// sums are joined ON THE STREAM (device weighted sum + CPU-row H2D + device
// add) and the complete routed row is ENQUEUED on `stream` — no host sync, no
// D2H partial. A caller that reuses the seam's pinned handoff buffers across
// layers must have a device-ordered rendezvous between two calls (every
// current caller does).
cudaError_t RunRoutedMoeHybrid(HybridContext *ctx, cudaStream_t stream, int layer,
                               const RoutedMoeSpec &spec, const int *d_ids,
                               const float *d_coeffs, const __half *d_x,
                               float *d_routed, PlacementResolver resolve,
                               void *resolve_user,
                               const std::atomic<bool> *abort,
                               const RoutedMoeHandoff *handoff = nullptr);

} // namespace moe
} // namespace cpu
} // namespace lsxcommon

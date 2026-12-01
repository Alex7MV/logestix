// cpu_moe_hybrid_seam.cpp — RunRoutedMoeHybrid: one layer's routed experts,
// split between the device and the host.
//
// The shape of one call, and why it is this shape:
//
//   1. abort check, then ONE rendezvous. The ids, the coefficients and the f16
//      activation are copied to pinned memory and the stream is drained. That
//      rendezvous already exists in every family today (the router readback), so
//      the hybrid adds no synchronisation the model did not already pay.
//   2. resolve each id, split by residency (PlanSplit).
//   3. zero the output, then start the GPU hit-subset batch.
//   4. compute the cold subset on the host pool WHILE step 3 is still queued.
//   5. drain, merge the two partial sums on the host (H adds), copy one row back.
//
// Deliberately synchronous per layer: the design (§5.5) measured the handoff at
// 86 KB/layer and 3 transfers, which is ~0.5 us at the bus ceiling — while the
// flagged-memory join that would overlap layer n with layer n+1 multiplies the
// failure modes before anything has proven the base path. That is stage 2 and it
// has a pre-declared acceptance test (§10 R8).
#include "lsxcommon/cpu_moe_hybrid.h"

#include "lsxcommon/cpu_thread_pool.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/log.h"

#include <absl/strings/str_format.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace lsxcommon {
namespace cpu {
namespace moe {

namespace {

constexpr int kGpuChunk = 8;   // RunLsxNvfp4GemmSeq1GemmVExpertBatch's contract

double MsSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

} // namespace

// The context owns the pool, the pinned handoff and the device scratch. Kept
// opaque in the header so the seam's public surface stays POD.
struct HybridContext {
    ThreadPool *pool = nullptr;
    RoutedMoeSpec spec;
    MoeStats stats;
    bool force_all_gpu = false;
    bool force_all_cpu = false;
    std::int64_t cpu_budget_bytes = -1;

    // Pinned handoff: one per token per layer, reused.
    int *h_ids = nullptr;
    float *h_coeff = nullptr;
    __half *h_x = nullptr;
    float *h_x_f32 = nullptr;       // the same activation, expanded once
    int *d_ids_stage = nullptr;     // unused placeholder kept for symmetry
    float *h_partial = nullptr;     // the GPU batch's partial sum
    float *h_merged = nullptr;      // the merged routed row
    float *h_cpu_out = nullptr;     // the CPU subset's partial sum

    // Device scratch.
    __half *d_ff0 = nullptr;        // [topk * inter]
    __half *d_ff1 = nullptr;        // [topk * inter]
    __half *d_mid = nullptr;        // [topk * inter]
    __half *d_row = nullptr;        // [topk * out] down-projection rows
    float *d_partial = nullptr;     // [out]
    float *d_gpu_coeff = nullptr;   // [topk] the GPU subset's coefficients

    // Per-layer working state.
    std::vector<Placement> placements;
    SplitPlan plan;
    std::vector<const std::uint8_t *> gpu_up_p, gpu_up_s, gpu_dn_p, gpu_dn_s;
    std::vector<const std::uint8_t *> gpu_gate_p, gpu_gate_s;
    std::vector<float> gpu_up_g, gpu_dn_g, gpu_gate_g;
    ExpertScratch scratch;
};

bool InitHybridContext(HybridContext **out, int threads, int max_topk,
                       const RoutedMoeSpec &spec, std::string *error)
{
    if (out == nullptr) return false;
    *out = nullptr;
    if (max_topk <= 0 || spec.shape.in <= 0 || spec.shape.inter <= 0 ||
        spec.shape.out <= 0) {
        if (error != nullptr) *error = "hybrid context: bad shape or topk";
        return false;
    }
    if (spec.shape.act == Activation::kSiluGated && spec.gated_act == nullptr) {
        if (error != nullptr) *error = "hybrid context: gated activation launcher missing";
        return false;
    }
    if (spec.shape.act == Activation::kRelu2Ungated && spec.ungated_act == nullptr) {
        if (error != nullptr) *error = "hybrid context: ungated activation launcher missing";
        return false;
    }
    if (spec.weighted_sum == nullptr) {
        // The GPU subset's coefficient weighting is the family's own kernel; the
        // seam must not re-derive the arithmetic that defines the pre-hybrid
        // result, or the parity gate would compare a path against itself.
        if (error != nullptr) *error = "hybrid context: weighted-sum launcher missing";
        return false;
    }

    auto *ctx = new HybridContext();
    ctx->spec = spec;

    // The pool honours LSX_CPU_MOE_THREADS as a cap (test hygiene on a
    // 160-thread box); production sizes it from the machine.
    ctx->pool = new ThreadPool(threads);
    ctx->placements.resize(static_cast<std::size_t>(max_topk));
    ctx->scratch.Resize(spec.shape, max_topk);

    const std::size_t k = static_cast<std::size_t>(max_topk);
    const std::size_t xi = k * static_cast<std::size_t>(spec.shape.inter);
    const std::size_t width_out = static_cast<std::size_t>(spec.shape.out);
    const std::size_t width_in = static_cast<std::size_t>(spec.shape.in);

    auto pin = [](void **p, std::size_t bytes) {
        return cudaHostAlloc(p, bytes, cudaHostAllocDefault) == cudaSuccess;
    };
    bool ok = pin(reinterpret_cast<void **>(&ctx->h_ids), k * sizeof(int)) &&
              pin(reinterpret_cast<void **>(&ctx->h_coeff), k * sizeof(float)) &&
              pin(reinterpret_cast<void **>(&ctx->h_x), width_in * sizeof(__half)) &&
              pin(reinterpret_cast<void **>(&ctx->h_x_f32), width_in * sizeof(float)) &&
              pin(reinterpret_cast<void **>(&ctx->h_partial), width_out * sizeof(float)) &&
              pin(reinterpret_cast<void **>(&ctx->h_merged), width_out * sizeof(float)) &&
              pin(reinterpret_cast<void **>(&ctx->h_cpu_out), width_out * sizeof(float));
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_ff0), xi * sizeof(__half)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_ff1), xi * sizeof(__half)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_mid), xi * sizeof(__half)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_row), k * width_out * sizeof(__half)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_partial), width_out * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_gpu_coeff), k * sizeof(float)) == cudaSuccess;

    ctx->gpu_up_p.reserve(k);
    ctx->gpu_up_s.reserve(k);
    ctx->gpu_dn_p.reserve(k);
    ctx->gpu_dn_s.reserve(k);
    ctx->gpu_gate_p.reserve(k);
    ctx->gpu_gate_s.reserve(k);
    ctx->gpu_up_g.reserve(k);
    ctx->gpu_dn_g.reserve(k);
    ctx->gpu_gate_g.reserve(k);

    if (!ok) {
        if (error != nullptr) *error = "hybrid context: allocation failed";
        FreeHybridContext(ctx);
        return false;
    }
    log::info(absl::StrFormat(
        "[cpu-moe] hybrid context: %d threads, topk %d, in %d inter %d out %d, "
        "activation %s",
        ctx->pool->Size(), max_topk, spec.shape.in, spec.shape.inter,
        spec.shape.out,
        spec.shape.act == Activation::kSiluGated ? "silu-gated" : "relu2"));
    *out = ctx;
    return true;
}

void FreeHybridContext(HybridContext *ctx)
{
    if (ctx == nullptr) return;
    if (ctx->h_ids) cudaFreeHost(ctx->h_ids);
    if (ctx->h_coeff) cudaFreeHost(ctx->h_coeff);
    if (ctx->h_x) cudaFreeHost(ctx->h_x);
    if (ctx->h_x_f32) cudaFreeHost(ctx->h_x_f32);
    if (ctx->h_partial) cudaFreeHost(ctx->h_partial);
    if (ctx->h_merged) cudaFreeHost(ctx->h_merged);
    if (ctx->h_cpu_out) cudaFreeHost(ctx->h_cpu_out);
    if (ctx->d_ff0) cudaFree(ctx->d_ff0);
    if (ctx->d_ff1) cudaFree(ctx->d_ff1);
    if (ctx->d_mid) cudaFree(ctx->d_mid);
    if (ctx->d_row) cudaFree(ctx->d_row);
    if (ctx->d_partial) cudaFree(ctx->d_partial);
    if (ctx->d_gpu_coeff) cudaFree(ctx->d_gpu_coeff);
    delete ctx->pool;
    delete ctx;
}

ThreadPool *HybridPool(HybridContext *ctx) { return ctx ? ctx->pool : nullptr; }
MoeStats &HybridStats(HybridContext *ctx) { return ctx->stats; }

void SetHybridMode(HybridContext *ctx, bool force_all_gpu, bool force_all_cpu)
{
    if (ctx == nullptr) return;
    ctx->force_all_gpu = force_all_gpu;
    ctx->force_all_cpu = force_all_cpu;
}

void SetHybridCpuBudget(HybridContext *ctx, std::int64_t bytes)
{
    if (ctx != nullptr) ctx->cpu_budget_bytes = bytes;
}

cudaError_t RunRoutedMoeHybrid(HybridContext *ctx, cudaStream_t stream, int layer,
                               const RoutedMoeSpec &spec, const int *d_ids,
                               const float *d_coeffs, const __half *d_x,
                               float *d_routed, PlacementResolver resolve,
                               void *resolve_user,
                               const std::atomic<bool> *abort)
{
    if (ctx == nullptr || spec.topk <= 0 || d_ids == nullptr ||
        d_coeffs == nullptr || d_x == nullptr || d_routed == nullptr ||
        resolve == nullptr)
        return cudaErrorInvalidValue;

    // An abort must not publish a partially computed layer.
    if (abort != nullptr && abort->load(std::memory_order_relaxed))
        return cudaErrorInvalidValue;

    const auto t_handoff = std::chrono::steady_clock::now();
    const std::size_t k = static_cast<std::size_t>(spec.topk);
    const std::size_t inter = static_cast<std::size_t>(spec.shape.inter);
    const std::size_t out = static_cast<std::size_t>(spec.shape.out);
    const std::size_t in = static_cast<std::size_t>(spec.shape.in);

    // ── 1. the rendezvous ─────────────────────────────────────────────────
    cudaError_t e = cudaMemcpyAsync(ctx->h_ids, d_ids, k * sizeof(int),
                                    cudaMemcpyDeviceToHost, stream);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(ctx->h_coeff, d_coeffs, k * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(ctx->h_x, d_x, in * sizeof(__half), cudaMemcpyDeviceToHost,
                        stream);
    if (e != cudaSuccess) return e;
    e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return e;
    ctx->stats.handoff_ms += MsSince(t_handoff);

    // The device consumes f16; the host kernel works in f32. Expanding once here
    // (not per expert) is what keeps the CPU side at one decode per element
    // instead of ten.
    for (std::size_t i = 0; i < in; ++i)
        ctx->h_x_f32[i] = __half2float(ctx->h_x[i]);

    // ── 2. resolve + split ────────────────────────────────────────────────
    for (int i = 0; i < spec.topk; ++i) {
        Placement &pl = ctx->placements[static_cast<std::size_t>(i)];
        pl = Placement{};
        pl.id = ctx->h_ids[i];
        pl.coeff = ctx->h_coeff[i];
        // A -1 / out-of-range id is a legal router output (hash layers); the
        // resolver refuses it and it is dropped rather than indexed.
        if (pl.id < 0 || (spec.experts_per_layer > 0 && pl.id >= spec.experts_per_layer)) {
            pl.valid = false;
            continue;
        }
        if (!resolve(resolve_user, layer, pl.id, &pl)) {
            pl.valid = false;
            continue;
        }
        pl.valid = true;
        if (ctx->force_all_gpu) {
            // The pre-hybrid path: everything the device can take stays on the
            // device. Used by the parity gate as the R3 reference.
            pl.on_device = pl.on_device || pl.device.Ok(spec.shape.act);
        } else if (ctx->force_all_cpu) {
            // Every expert that has host bytes runs on the host.
            if (pl.view.Valid()) pl.on_device = false;
        }
    }

    ctx->plan.Clear();
    bool refused = false;
    ctx->plan = PlanSplit(ctx->placements.data(), spec.topk,
                          ctx->force_all_gpu ? 0 : ctx->cpu_budget_bytes, &refused);

    ctx->stats.layers += 1;
    ctx->stats.experts_dropped += ctx->plan.dropped;
    if (ctx->plan.budget_refused) ctx->stats.budget_refusals += 1;

    // ── 3. zero the output (overwrite semantics, like moe_weighted_sum_kernel)
    e = cudaMemsetAsync(d_routed, 0, out * sizeof(float), stream);
    if (e != cudaSuccess) return e;

    const int n_gpu = static_cast<int>(ctx->plan.gpu_k.size());
    const int n_cpu = static_cast<int>(ctx->plan.cpu_k.size());

    // ── 4. the GPU hit-subset batch ───────────────────────────────────────
    if (n_gpu > 0) {
        ctx->gpu_up_p.clear(); ctx->gpu_up_s.clear(); ctx->gpu_up_g.clear();
        ctx->gpu_dn_p.clear(); ctx->gpu_dn_s.clear(); ctx->gpu_dn_g.clear();
        ctx->gpu_gate_p.clear(); ctx->gpu_gate_s.clear(); ctx->gpu_gate_g.clear();
        bool usable = true;
        for (int j = 0; j < n_gpu; ++j) {
            const Placement &pl =
                ctx->placements[static_cast<std::size_t>(ctx->plan.gpu_k[static_cast<std::size_t>(j)])];
            if (!pl.device.Ok(spec.shape.act)) { usable = false; break; }
            ctx->gpu_up_p.push_back(pl.device.up_packed);
            ctx->gpu_up_s.push_back(pl.device.up_scales);
            ctx->gpu_up_g.push_back(pl.device.up_global_scale);
            ctx->gpu_dn_p.push_back(pl.device.down_packed);
            ctx->gpu_dn_s.push_back(pl.device.down_scales);
            ctx->gpu_dn_g.push_back(pl.device.down_global_scale);
            if (spec.shape.act == Activation::kSiluGated) {
                ctx->gpu_gate_p.push_back(pl.device.gate_packed);
                ctx->gpu_gate_s.push_back(pl.device.gate_scales);
                ctx->gpu_gate_g.push_back(pl.device.gate_global_scale);
            }
        }
        if (!usable) return cudaErrorInvalidValue;

        const bool gated = spec.shape.act == Activation::kSiluGated;
        const auto t_gpu = std::chrono::steady_clock::now();
        for (int c = 0; c < n_gpu; c += kGpuChunk) {
            const int cnt = std::min(kGpuChunk, n_gpu - c);
            const std::size_t base = static_cast<std::size_t>(c) * inter;
            if (gated) {
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                    stream, d_x,
                    ctx->gpu_gate_p.data() + c, ctx->gpu_gate_s.data() + c,
                    ctx->gpu_gate_g.data() + c, cnt, /*x_stride=*/0,
                    ctx->d_ff0 + base, static_cast<int>(in),
                    static_cast<int>(inter), false);
                if (e != cudaSuccess) return e;
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                    stream, d_x, ctx->gpu_up_p.data() + c, ctx->gpu_up_s.data() + c,
                    ctx->gpu_up_g.data() + c, cnt, /*x_stride=*/0,
                    ctx->d_ff1 + base, static_cast<int>(in),
                    static_cast<int>(inter), false);
                if (e != cudaSuccess) return e;
            } else {
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                    stream, d_x, ctx->gpu_up_p.data() + c, ctx->gpu_up_s.data() + c,
                    ctx->gpu_up_g.data() + c, cnt, /*x_stride=*/0,
                    ctx->d_ff0 + base, static_cast<int>(in),
                    static_cast<int>(inter), false);
                if (e != cudaSuccess) return e;
            }
        }
        // Activation over the whole hit subset in one launch.
        if (gated) {
            e = spec.gated_act(stream, ctx->d_ff0, ctx->d_ff1,
                               n_gpu * static_cast<int>(inter),
                               spec.shape.swiglu_limit, ctx->d_mid);
        } else {
            e = spec.ungated_act(stream, ctx->d_ff0, n_gpu * static_cast<int>(inter),
                                 ctx->d_mid);
        }
        if (e != cudaSuccess) return e;
        // Down projection, expert e reading its own mid slice.
        for (int c = 0; c < n_gpu; c += kGpuChunk) {
            const int cnt = std::min(kGpuChunk, n_gpu - c);
            const std::size_t mbase = static_cast<std::size_t>(c) * inter;
            const std::size_t rbase = static_cast<std::size_t>(c) * out;
            e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                stream, ctx->d_mid + mbase, ctx->gpu_dn_p.data() + c,
                ctx->gpu_dn_s.data() + c, ctx->gpu_dn_g.data() + c, cnt,
                /*x_stride=*/static_cast<int>(inter), ctx->d_row + rbase,
                static_cast<int>(inter), static_cast<int>(out), false);
            if (e != cudaSuccess) return e;
        }
        // Submission only: the launches are asynchronous, so nothing has
        // completed yet. Completion is paid in the join below.
        ctx->stats.gpu_submit_ms += MsSince(t_gpu);
    }

    // ── 5. the CPU cold subset, concurrently with the queued GPU work ─────
    if (n_cpu > 0) {
        const auto t_cpu = std::chrono::steady_clock::now();
        std::memset(ctx->h_cpu_out, 0, out * sizeof(float));
        for (int j = 0; j < n_cpu; ++j) {
            if (abort != nullptr && abort->load(std::memory_order_relaxed))
                return cudaErrorInvalidValue;
            const std::size_t pos =
                static_cast<std::size_t>(ctx->plan.cpu_k[static_cast<std::size_t>(j)]);
            const Placement &pl = ctx->placements[pos];
            ExpertFfn(*ctx->pool, pl.view, spec.shape, ctx->h_x_f32, pl.coeff, j,
                      ctx->scratch, ctx->h_cpu_out, abort);
            ctx->stats.cpu_bytes += pl.view.bytes;
        }
        ctx->stats.cpu_ms += MsSince(t_cpu);
        ctx->stats.experts_cpu += n_cpu;
    }
    ctx->stats.experts_gpu += n_gpu;

    // ── 6. weight the GPU rows, merge, publish ────────────────────────────
    const auto t_merge = std::chrono::steady_clock::now();
    if (n_gpu > 0) {
        // The coefficients go down as a contiguous device array so the family's
        // weighted-sum kernel can consume them directly.
        e = cudaMemcpyAsync(ctx->d_gpu_coeff, ctx->plan.gpu_coeff.data(),
                            static_cast<std::size_t>(n_gpu) * sizeof(float),
                            cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
        e = spec.weighted_sum(stream, ctx->d_row, ctx->d_gpu_coeff, n_gpu,
                              static_cast<int>(out), ctx->d_partial);
        if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(ctx->h_partial, ctx->d_partial,
                            out * sizeof(float), cudaMemcpyDeviceToHost,
                            stream);
        if (e != cudaSuccess) return e;
        // The one place this layer blocks on the device. Timed separately from
        // the submission above: `gpu_submit_ms + gpu_wait_ms` is what the split
        // costs the host thread, and the ratio is what says whether a hit is
        // worth having.
        const auto t_wait = std::chrono::steady_clock::now();
        e = cudaStreamSynchronize(stream);
        ctx->stats.gpu_wait_ms += MsSince(t_wait);
        if (e != cudaSuccess) return e;
    }

    // Merge: H adds on the host. The CPU subset already holds its own weighted
    // sum, so this is one pass and no ordering subtlety — the two halves cover
    // disjoint expert sets.
    for (std::size_t h = 0; h < out; ++h) {
        float acc = n_cpu > 0 ? ctx->h_cpu_out[h] : 0.0f;
        if (n_gpu > 0) acc += ctx->h_partial[h];
        ctx->h_merged[h] = acc;
    }
    e = cudaMemcpyAsync(d_routed, ctx->h_merged, out * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;
    ctx->stats.merge_ms += MsSince(t_merge);

    // Per-layer diagnostic (LSX_CPU_MOE_TRACE=1): the placement decision and the
    // resolution outcome for THIS layer. A dropped expert contributes nothing and
    // is therefore a silently wrong layer, so the counters have to be visible
    // where the decision is made, not only at the end of a run.
    if (const char *tr = std::getenv("LSX_CPU_MOE_TRACE"); tr && tr[0] == '1') {
        log::info(absl::StrFormat(
            "[cpu-moe] layer %d: cpu=%d gpu=%d dropped=%d refused=%d "
            "handoff_ms=%.2f cpu_ms=%.2f submit_ms=%.2f wait_ms=%.2f",
            layer, n_cpu, n_gpu, ctx->plan.dropped,
            ctx->plan.budget_refused ? 1 : 0, ctx->stats.handoff_ms,
            ctx->stats.cpu_ms, ctx->stats.gpu_submit_ms,
            ctx->stats.gpu_wait_ms));
    }
    return cudaSuccess;
}

} // namespace moe
} // namespace cpu
} // namespace lsxcommon

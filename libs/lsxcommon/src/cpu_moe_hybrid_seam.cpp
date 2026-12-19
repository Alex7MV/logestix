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
#include "lsxcommon/lsx_kernels_moe_act.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/log.h"

#include <absl/strings/str_format.h>

#include <algorithm>
#include <chrono>
#include <cmath>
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
    float *h_cpu_out = nullptr;     // the CPU subset's partial sum

    // Device scratch.
    __half *d_ff0 = nullptr;        // [topk * inter]
    __half *d_ff1 = nullptr;        // [topk * inter]
    __half *d_mid = nullptr;        // [topk * inter]
    __half *d_row = nullptr;        // [topk * out] down-projection rows (f16 path)
    float *d_row_f32 = nullptr;     // [topk * out] down-projection rows (down_f32_rows)
    float *d_partial = nullptr;     // [out]
    float *d_cpu_f32 = nullptr;     // [out] the CPU subset's row, H2D'd for the device join
    // Ordered-join scratch (allocated when that hook is set).
    __half *h_cpu_rows = nullptr;   // pinned [topk * out] f16 rows, cpu_k order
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
    const WeightedSumFn wsum =
        spec.shape.down_f32_rows ? nullptr : spec.weighted_sum;
    const WeightedSumF32Fn wsum_f32 =
        spec.shape.down_f32_rows ? spec.weighted_sum_f32 : nullptr;
    if (spec.gpu_ordered_join != nullptr &&
        (!spec.shape.fast_dot && !spec.shape.shuffle_dot)) {
        // The ordered join consumes the per-slot host rows, which the batched
        // host dispatch produces (fast_dot / shuffle_dot).
        if (error != nullptr)
            *error = "hybrid context: ordered join needs the batched CPU dispatch";
        return false;
    }
    if (spec.gpu_ordered_join != nullptr && spec.shape.down_f32_rows) {
        if (error != nullptr)
            *error = "hybrid context: ordered join needs f16 down rows";
        return false;
    }
    if (spec.gpu_ordered_join == nullptr &&
        (spec.shape.down_f32_rows ? wsum_f32 == nullptr : wsum == nullptr)) {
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
              pin(reinterpret_cast<void **>(&ctx->h_cpu_out), width_out * sizeof(float));
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_ff0), xi * sizeof(__half)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_ff1), xi * sizeof(__half)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_mid), xi * sizeof(__half)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_row), k * width_out * sizeof(__half)) == cudaSuccess;
    if (spec.shape.down_f32_rows)
        ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_row_f32),
                              k * width_out * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_partial), width_out * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void **>(&ctx->d_cpu_f32), width_out * sizeof(float)) == cudaSuccess;
    if (spec.gpu_ordered_join != nullptr)
        ok = ok && pin(reinterpret_cast<void **>(&ctx->h_cpu_rows),
                       k * width_out * sizeof(__half));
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
    if (ctx->h_cpu_out) cudaFreeHost(ctx->h_cpu_out);
    if (ctx->d_ff0) cudaFree(ctx->d_ff0);
    if (ctx->d_ff1) cudaFree(ctx->d_ff1);
    if (ctx->d_mid) cudaFree(ctx->d_mid);
    if (ctx->d_row) cudaFree(ctx->d_row);
    if (ctx->d_row_f32) cudaFree(ctx->d_row_f32);
    if (ctx->d_partial) cudaFree(ctx->d_partial);
    if (ctx->d_cpu_f32) cudaFree(ctx->d_cpu_f32);
    if (ctx->h_cpu_rows) cudaFreeHost(ctx->h_cpu_rows);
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
                               const std::atomic<bool> *abort,
                               const RoutedMoeHandoff *handoff)
{
    if (ctx == nullptr || spec.topk <= 0 || d_routed == nullptr ||
        resolve == nullptr)
        return cudaErrorInvalidValue;
    const bool prepared = handoff != nullptr && handoff->h_ids != nullptr &&
                          handoff->h_coeff != nullptr && handoff->h_x != nullptr;
    if (!prepared && (d_ids == nullptr || d_coeffs == nullptr ||
                      d_x == nullptr))
        return cudaErrorInvalidValue;
    if ((spec.gpu_ordered_join != nullptr || spec.gpu_subset_rows != nullptr) &&
        d_x == nullptr)
        return cudaErrorInvalidValue;

    // An abort must not publish a partially computed layer.
    if (abort != nullptr && abort->load(std::memory_order_relaxed))
        return cudaErrorInvalidValue;

    const auto t_handoff = std::chrono::steady_clock::now();
    const std::size_t k = static_cast<std::size_t>(spec.topk);
    const std::size_t inter = static_cast<std::size_t>(spec.shape.inter);
    const std::size_t out = static_cast<std::size_t>(spec.shape.out);
    const std::size_t in = static_cast<std::size_t>(spec.shape.in);

    cudaError_t e = cudaSuccess;
    const int *h_ids_src = nullptr;
    const float *h_coeff_src = nullptr;
    const __half *h_x_src = nullptr;
    if (prepared) {
        // The caller already staged the handoff on the host (and owns the
        // ordering that makes it current): no D2H, no stream drain.
        h_ids_src = handoff->h_ids;
        h_coeff_src = handoff->h_coeff;
        h_x_src = handoff->h_x;
    } else {
        // ── 1. the rendezvous ─────────────────────────────────────────────
        e = cudaMemcpyAsync(ctx->h_ids, d_ids, k * sizeof(int),
                            cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(ctx->h_coeff, d_coeffs, k * sizeof(float),
                            cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(ctx->h_x, d_x, in * sizeof(__half),
                            cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) return e;
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return e;
        h_ids_src = ctx->h_ids;
        h_coeff_src = ctx->h_coeff;
        h_x_src = ctx->h_x;
    }
    ctx->stats.handoff_ms += MsSince(t_handoff);

    // The device consumes f16; the host kernel works in f32. Expanding once here
    // (not per expert) is what keeps the CPU side at one decode per element
    // instead of ten.
    for (std::size_t i = 0; i < in; ++i)
        ctx->h_x_f32[i] = __half2float(h_x_src[i]);

    // ── 2. resolve + split ────────────────────────────────────────────────
    for (int i = 0; i < spec.topk; ++i) {
        Placement &pl = ctx->placements[static_cast<std::size_t>(i)];
        pl = Placement{};
        pl.id = h_ids_src[i];
        pl.coeff = h_coeff_src[i];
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
    if (n_gpu > 0 && spec.gpu_subset_rows != nullptr) {
        // Family-native device stages for the hit subset, enqueued on the
        // compute stream BEFORE the CPU subset starts so they overlap it.
        const auto t_gpu = std::chrono::steady_clock::now();
        e = spec.gpu_subset_rows(stream, spec.gpu_ordered_join_user,
                                 ctx->placements.data(), ctx->plan.gpu_k.data(),
                                 n_gpu, d_x);
        ctx->stats.gpu_submit_ms += MsSince(t_gpu);
        if (e != cudaSuccess) return e;
    } else if (n_gpu > 0 && spec.gpu_ordered_join == nullptr) {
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
        // Down projection, expert e reading its own mid slice. The f32-row
        // families (shape.down_f32_rows) use the F32 expert-batch GEMV so the
        // GPU hit subset keeps their numeric contract.
        for (int c = 0; c < n_gpu; c += kGpuChunk) {
            const int cnt = std::min(kGpuChunk, n_gpu - c);
            const std::size_t mbase = static_cast<std::size_t>(c) * inter;
            const std::size_t rbase = static_cast<std::size_t>(c) * out;
            if (spec.shape.down_f32_rows) {
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatchF32(
                    stream, ctx->d_mid + mbase, ctx->gpu_dn_p.data() + c,
                    ctx->gpu_dn_s.data() + c, ctx->gpu_dn_g.data() + c, cnt,
                    /*x_stride=*/static_cast<int>(inter),
                    ctx->d_row_f32 + rbase, static_cast<int>(inter),
                    static_cast<int>(out), false);
            } else {
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                    stream, ctx->d_mid + mbase, ctx->gpu_dn_p.data() + c,
                    ctx->gpu_dn_s.data() + c, ctx->gpu_dn_g.data() + c, cnt,
                    /*x_stride=*/static_cast<int>(inter), ctx->d_row + rbase,
                    static_cast<int>(inter), static_cast<int>(out), false);
            }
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
        if (spec.shape.fast_dot || spec.shape.shuffle_dot) {
            // Batched dispatch: ONE pool Run for all top-k up rows and ONE for
            // all output rows, instead of 2*topk per-expert dispatches whose
            // barriers dominate at Flash geometry. Every row is still owned by
            // one thread and the k accumulation is ascending, so the result is
            // bit-identical to the per-expert path with the same dot, and
            // identical for every pool size. The dot itself is RowDotShuffle
            // (the device batched-GEMV reduction order) when the shape asks for
            // it, RowDotFast (tolerance-class vector order) otherwise.
            if (!ctx->scratch.Resize(spec.shape, n_cpu))
                return cudaErrorInvalidValue;
            float *mid = ctx->scratch.mid.data();
            const bool gated = spec.shape.act == Activation::kSiluGated;
            const bool f32_rows = spec.shape.down_f32_rows;
            const bool shuffle = spec.shape.shuffle_dot;
            const bool ordered = spec.gpu_ordered_join != nullptr;
            auto dot_up = [&](const Proj &p, int row, float *v) {
                return shuffle ? RowDotShuffle(p, ctx->h_x_f32,
                                               static_cast<int>(in), row,
                                               spec.shape.shuffle_kp_up, v)
                               : RowDotFast(p, ctx->h_x_f32, static_cast<int>(in),
                                            row, v);
            };
            __half *cpu_rows = ordered ? ctx->h_cpu_rows : nullptr;
            const bool ok_a = ctx->pool->Run(
                0, static_cast<std::int64_t>(n_cpu) * static_cast<std::int64_t>(inter),
                abort, [&](std::int64_t idx) {
                    const int j = static_cast<int>(idx / inter);
                    const int row = static_cast<int>(idx % inter);
                    const Placement &pl = ctx->placements[static_cast<std::size_t>(
                        ctx->plan.cpu_k[static_cast<std::size_t>(j)])];
                    float u = 0.0f;
                    if (!dot_up(pl.view.up, row, &u))
                        return;
                    float acc;
                    if (gated) {
                        float g = 0.0f;
                        if (!dot_up(pl.view.gate, row, &g))
                            return;
                        acc = GatedActValue(spec.shape, RoundF16(g),
                                            RoundF16(u));
                    } else if (spec.shape.relu2_clamp > 0.0f) {
                        const float v = RoundF16(u);
                        const float c = spec.shape.relu2_clamp *
                                        std::tanh(v / spec.shape.relu2_clamp);
                        const float r = c > 0.0f ? c : 0.0f;
                        acc = r * r;
                    } else {
                        acc = Relu2(RoundF16(u));
                    }
                    mid[static_cast<std::size_t>(j) * inter +
                        static_cast<std::size_t>(row)] = RoundF16(acc);
                });
            if (!ok_a) return cudaErrorInvalidValue;
            const bool ok_b = ctx->pool->Run(
                0, static_cast<std::int64_t>(out), abort,
                [&](std::int64_t h64) {
                    const int h = static_cast<int>(h64);
                    float acc = ordered ? 0.0f : ctx->h_cpu_out[h];
                    for (int j = 0; j < n_cpu; ++j) {
                        const std::size_t pos = static_cast<std::size_t>(
                            ctx->plan.cpu_k[static_cast<std::size_t>(j)]);
                        const Placement &pl = ctx->placements[pos];
                        float d = 0.0f;
                        const float *mid_j =
                            mid + static_cast<std::size_t>(j) * inter;
                        if (!(shuffle ? RowDotShuffle(
                                            pl.view.down, mid_j,
                                            static_cast<int>(inter), h,
                                            spec.shape.shuffle_kp_down, &d)
                                      : RowDotFast(pl.view.down, mid_j,
                                                   static_cast<int>(inter), h,
                                                   &d)))
                            return;
                        if (ordered) {
                            cpu_rows[static_cast<std::size_t>(j) * out + h] =
                                __float2half(f32_rows ? d : RoundF16(d));
                        } else {
                            acc += pl.coeff * (f32_rows ? d : RoundF16(d));
                        }
                    }
                    if (!ordered) ctx->h_cpu_out[h] = acc;
                });
            if (!ok_b) return cudaErrorInvalidValue;
            for (int j = 0; j < n_cpu; ++j)
                ctx->stats.cpu_bytes +=
                    ctx->placements[static_cast<std::size_t>(
                                        ctx->plan.cpu_k[static_cast<std::size_t>(j)])]
                        .view.bytes;
        } else {
            for (int j = 0; j < n_cpu; ++j) {
                if (abort != nullptr && abort->load(std::memory_order_relaxed))
                    return cudaErrorInvalidValue;
                const std::size_t pos = static_cast<std::size_t>(
                    ctx->plan.cpu_k[static_cast<std::size_t>(j)]);
                const Placement &pl = ctx->placements[pos];
                ExpertFfn(*ctx->pool, pl.view, spec.shape, ctx->h_x_f32,
                          pl.coeff, j, ctx->scratch, ctx->h_cpu_out, abort);
                ctx->stats.cpu_bytes += pl.view.bytes;
            }
        }
        ctx->stats.cpu_ms += MsSince(t_cpu);
        ctx->stats.experts_cpu += n_cpu;
    }
    ctx->stats.experts_gpu += n_gpu;

    // ── 6. weight the GPU rows, join with the CPU half, publish ────────────
    // Everything below is ENQUEUED on `stream`, in stream order after the GPU
    // hit-subset and the activation kernels: no D2H of a partial sum, no host
    // sync, no host-side add. The old join was a D2H + cudaStreamSynchronize +
    // host add + H2D round trip (~55 us of serial off-GPU latency per layer on
    // the RTX 5090; 2.4 ms/token on a 42-layer model) that blocked the host
    // between the CPU pool's work and the next layer's kernel launches. The
    // CPU row is already in pinned memory (h_cpu_out), so it is copied H2D and
    // added to the GPU partial by a 1-launch device add — bit-identical to the
    // host add it replaces (f32 a + b is commutative, and the halves are
    // disjoint expert sets).
    //
    // Contract: the routed row is complete when the stream reaches the queued
    // work. Callers must order any reuse of the seam's host buffers after that
    // point — every current caller already does (the per-layer rendezvous, or
    // the prepared handoff's event wait, sits behind these kernels on `stream`).
    const auto t_merge = std::chrono::steady_clock::now();
    if (spec.gpu_ordered_join != nullptr) {
        // Family-native ordered join: covers every placement (n_gpu may be 0)
        // and writes the complete routed row in the family's own arithmetic.
        e = spec.gpu_ordered_join(
            stream, spec.gpu_ordered_join_user, ctx->placements.data(),
            spec.topk, ctx->plan.gpu_k.data(), n_gpu, ctx->plan.cpu_k.data(),
            n_cpu, n_cpu > 0 ? ctx->h_cpu_rows : nullptr, d_routed);
        if (e != cudaSuccess) return e;
    } else if (n_gpu > 0 && n_cpu > 0) {
        e = cudaMemcpyAsync(ctx->d_gpu_coeff, ctx->plan.gpu_coeff.data(),
                            static_cast<std::size_t>(n_gpu) * sizeof(float),
                            cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
        e = spec.shape.down_f32_rows
                ? spec.weighted_sum_f32(stream, ctx->d_row_f32,
                                        ctx->d_gpu_coeff, n_gpu,
                                        static_cast<int>(out), ctx->d_partial)
                : spec.weighted_sum(stream, ctx->d_row, ctx->d_gpu_coeff, n_gpu,
                                    static_cast<int>(out), ctx->d_partial);
        if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(ctx->d_cpu_f32, ctx->h_cpu_out, out * sizeof(float),
                            cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
        e = lsxcommon::moe::kernels::RunMoeAddF32(stream, ctx->d_cpu_f32,
                                                  ctx->d_partial,
                                                  static_cast<int>(out),
                                                  d_routed);
        if (e != cudaSuccess) return e;
    } else if (n_gpu > 0) {
        // All-GPU layer: the weighted sum writes the routed row directly.
        e = cudaMemcpyAsync(ctx->d_gpu_coeff, ctx->plan.gpu_coeff.data(),
                            static_cast<std::size_t>(n_gpu) * sizeof(float),
                            cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
        e = spec.shape.down_f32_rows
                ? spec.weighted_sum_f32(stream, ctx->d_row_f32,
                                        ctx->d_gpu_coeff, n_gpu,
                                        static_cast<int>(out), d_routed)
                : spec.weighted_sum(stream, ctx->d_row, ctx->d_gpu_coeff, n_gpu,
                                    static_cast<int>(out), d_routed);
        if (e != cudaSuccess) return e;
    } else {
        // All-CPU layer: publish the host row as-is.
        e = cudaMemcpyAsync(d_routed, ctx->h_cpu_out, out * sizeof(float),
                            cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
    }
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

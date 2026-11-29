// Mellum2 session/scratch lifecycle.
//
// The generation loop itself lands with its own tests (the pipeline commit);
// this TU currently owns only the state the model must be able to release:
// TeardownWeights calls both Free()s unconditionally, so they have to be safe on
// a fresh object, on an already-freed object and after a failed Load.
#include "lsxcommon/mellum_moe_inference_pipeline.h"

#include "lsx_kernels_act.cuh"
#include "lsx_kernels_math.cuh"

#include "lsxcommon/lsx_attn_inference.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/log.h"
#include "lsxcommon/lsx_moe_inference.h"
#include "lsxcommon/mellum_moe_device_math.h"

#include "lsxcommon/mellum_moe_constants.h"
#include "lsxcommon/mellum_moe_inference_attn.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace lsxcommon {
namespace mellum {

std::int64_t MellumSession::Bytes() const
{
    return static_cast<std::int64_t>(cache_bytes);
}

void MellumSession::Free()
{
    if (d_kv_k) { cudaFree(d_kv_k); d_kv_k = nullptr; }
    if (d_kv_v) { cudaFree(d_kv_v); d_kv_v = nullptr; }
    geom = KvCacheGeometry{};
    capacity = 0;
    kv_rows = 0;
    last_tok = -1;
    gen_tail.clear();
    cache_bytes = 0;
}

void MellumSession::Reset()
{
    kv_rows = 0;
    last_tok = -1;
    gen_tail.clear();
}

cudaError_t MellumSession::EnsureCapacity(const MellumTopology &top,
                                          int64_t wanted, cudaStream_t stream)
{
    if (wanted <= capacity && allocated()) return cudaSuccess;
    // Grow, never shrink, and grow to the requested size so a second Infer with
    // a longer prompt does not pay another allocation.
    const int64_t new_capacity = std::max(wanted, capacity);
    if (new_capacity <= 0) return cudaErrorInvalidValue;

    const KvCacheGeometry g = MellumKvGeometry(top, new_capacity);
    const size_t elems = static_cast<size_t>(g.Elements());
    const size_t bytes = elems * sizeof(__half);

    __half *k = nullptr;
    __half *v = nullptr;
    cudaError_t e = cudaMalloc(reinterpret_cast<void **>(&k), bytes);
    if (e != cudaSuccess) return e;
    e = cudaMalloc(reinterpret_cast<void **>(&v), bytes);
    if (e != cudaSuccess) {
        cudaFree(k);
        return e;
    }
    // The cache is addressed by absolute position, so a grown buffer must carry
    // the rows already written. Copy them layer by layer (both layouts are an
    // affine 3-stride index, so a per-layer contiguous span is correct).
    if (allocated() && kv_rows > 0) {
        const size_t old_layer = static_cast<size_t>(geom.LayerStride());
        const size_t new_layer = static_cast<size_t>(g.LayerStride());
        const int64_t layers = std::min<int64_t>(geom.layers, g.layers);
        for (int64_t l = 0; l < layers; ++l) {
            e = cudaMemcpyAsync(
                reinterpret_cast<uint8_t *>(k) + static_cast<size_t>(l) * new_layer * sizeof(__half),
                reinterpret_cast<const uint8_t *>(d_kv_k) + static_cast<size_t>(l) * old_layer * sizeof(__half),
                old_layer * sizeof(__half), cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) break;
            e = cudaMemcpyAsync(
                reinterpret_cast<uint8_t *>(v) + static_cast<size_t>(l) * new_layer * sizeof(__half),
                reinterpret_cast<const uint8_t *>(d_kv_v) + static_cast<size_t>(l) * old_layer * sizeof(__half),
                old_layer * sizeof(__half), cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) break;
        }
        if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) {
            cudaFree(k);
            cudaFree(v);
            return e;
        }
        cudaFree(d_kv_k);
        cudaFree(d_kv_v);
    }
    d_kv_k = k;
    d_kv_v = v;
    geom = g;
    capacity = new_capacity;
    cache_bytes = static_cast<std::int64_t>(bytes) * 2;
    return cudaSuccess;
}

// ── Generation driver ──────────────────────────────────────────────────────

namespace {

using lsxcommon::moe::MoERoutedSlot;

// acc[i] = sum_{k<count} coeff_k * y[k*H + i]  (FP32, ascending k).
__global__ void routed_accumulate_kernel(float *__restrict__ acc,
                                         const __half *__restrict__ y,
                                         const MoERoutedSlot *__restrict__ slots,
                                         int count, int hidden)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float s = 0.0f;
    for (int k = 0; k < count; ++k)
        s += slots[k].coeff * __half2float(y[static_cast<int64_t>(k) * hidden + i]);
    acc[i] = s;
}

// Partial (held by the caller, one warp per layer in flint): tiny helper so the
// step loop reads as one line per op.
inline cudaError_t RoutedAccumulate(cudaStream_t stream, float *acc,
                                    const __half *y, const MoERoutedSlot *slots,
                                    int count, int hidden)
{
    const int threads = 256;
    routed_accumulate_kernel<<<(hidden + threads - 1) / threads, threads, 0,
                               stream>>>(acc, y, slots, count, hidden);
    return cudaGetLastError();
}

// ── FP32 residual stream ────────────────────────────────────────────────────
//
// The residual is FP32, not the checkpoint's own BF16. Measured, not assumed:
// with an FP16 residual this model decodes "plastyplasty…" and then NaNs the
// router at layer 26 — the activation magnitude climbs past FP16's 65504 over 28
// blocks (the flint precedent, independently reached here). Everything the
// projections consume is scale-normalized by the block RMSNorm, so only the
// residual + the two accumulations need the wide type; the GEMM/attention legs
// stay FP16.
__global__ void add_half_to_f32_kernel(float *__restrict__ resid,
                                       const __half *__restrict__ add, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    resid[i] += __half2float(add[i]);
}

inline cudaError_t AddHalfToF32(cudaStream_t stream, float *resid,
                                const __half *add, int n)
{
    const int threads = 256;
    add_half_to_f32_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        resid, add, n);
    return cudaGetLastError();
}

__global__ void add_f32_kernel(float *__restrict__ resid,
                               const float *__restrict__ add, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    resid[i] += add[i];
}

inline cudaError_t AddF32(cudaStream_t stream, float *resid, const float *add,
                          int n)
{
    const int threads = 256;
    add_f32_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(resid,
                                                                        add, n);
    return cudaGetLastError();
}

// RMSNorm with an FP32 input row and an FP16 (normalized) output row: the
// variance is computed in FP32 from the FP32 residual, so the magnitudes never
// leave the accumulator.
__global__ void rmsnorm_f32_in_kernel(const float *__restrict__ x,
                                      const __half *__restrict__ w,
                                      __half *__restrict__ out, int hidden,
                                      float eps)
{
    extern __shared__ float sq[];
    float sum = 0.0f;
    for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
        const float v = x[j];
        sum = __fadd_rn(sum, __fmul_rn(v, v));
    }
    sq[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            sq[threadIdx.x] = __fadd_rn(sq[threadIdx.x], sq[threadIdx.x + s]);
        __syncthreads();
    }
    const float inv =
        rsqrtf(__fadd_rn(__fdiv_rn(sq[0], static_cast<float>(hidden)), eps));
    for (int j = threadIdx.x; j < hidden; j += blockDim.x)
        out[j] = __float2half(__fmul_rn(__fmul_rn(x[j], inv),
                                       __half2float(w[j])));
}

inline cudaError_t NormF32In(cudaStream_t stream, const float *x,
                             const __half *w, __half *out, int hidden,
                             float eps)
{
    const int threads = hidden < 256 ? (hidden < 64 ? 64 : hidden) : 256;
    rmsnorm_f32_in_kernel<<<1, threads, threads * sizeof(float), stream>>>(
        x, w, out, hidden, eps);
    return cudaGetLastError();
}

// Embedding lookup straight into the FP32 residual row.
__global__ void embed_f32_kernel(const __half *__restrict__ table, int32_t id,
                                 float *__restrict__ out, int hidden)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hidden) return;
    out[j] = __half2float(table[static_cast<int64_t>(id) * hidden + j]);
}

inline cudaError_t EmbedF32(cudaStream_t stream, const __half *table, int32_t id,
                            float *out, int hidden)
{
    const int threads = 256;
    embed_f32_kernel<<<(hidden + threads - 1) / threads, threads, 0, stream>>>(
        table, id, out, hidden);
    return cudaGetLastError();
}

// Embedding lookup FP16 -> FP16.
inline cudaError_t EmbedRow(cudaStream_t stream, const __half *table,
                            int32_t id, __half *out, int hidden)
{
    return qwen::RunAttnEmbed(stream, table, nullptr, out, 1, hidden) ==
                   cudaSuccess
               ? cudaSuccess
               : cudaGetLastError();
}

} // namespace

gpu::InferenceResult RunMellumInference(
    const std::string &model_path, const std::vector<int32_t> &input_ids,
    int max_gen_tokens, const std::vector<int32_t> &eos_ids,
    const MellumPinnedWeights &pw, MellumSession &session,
    MellumScratch &scratch, sample::ISampler &sampler, cudaStream_t stream,
    bool ignore_eos, const GenerationStream *gs)
{
    (void)model_path;
    gpu::InferenceResult out;
    const MellumTopology &top = pw.top;
    const int H = top.hidden_size;
    const int NH = top.num_attention_heads;
    const int NKV = top.num_key_value_heads;
    const int HD = top.head_dim;
    const int V = top.vocab_size;
    const int E = top.num_experts;
    const int K = top.num_experts_per_tok;
    const int I = top.moe_intermediate_size;
    const int L = top.num_layers;
    const float eps = static_cast<float>(top.rms_norm_eps);
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    auto fail = [&out](cudaError_t e, const std::string &where) {
        out.ok = false;
        out.error_msg = absl::StrCat(where, ": ", cudaGetErrorString(e));
        return out;
    };

    if (H <= 0 || V <= 0 || NH <= 0 || NKV <= 0 || HD <= 0 || L <= 0 ||
        E <= 0 || K <= 0 || NH % NKV != 0)
        return fail(cudaErrorInvalidValue, "invalid mellum topology");
    if (input_ids.empty() || max_gen_tokens <= 0)
        return fail(cudaErrorInvalidValue,
                    "empty prompt or max_gen_tokens <= 0");

    // ── Session decision (shared incremental-session policy) ──
    const qwen::SessionDecision decision = qwen::DecideSession(
        session.allocated(), session.last_tok, session.gen_tail, input_ids);
    const std::vector<int32_t> prefill = decision.gen_input;
    if (!decision.is_continuation) session.Reset();

    const int prompt_steps = static_cast<int>(prefill.size());
    const int total_steps = prompt_steps + max_gen_tokens - 1;
    const int64_t need_cap = session.kv_rows + prompt_steps + max_gen_tokens + 8;
    if (cudaError_t ce = session.EnsureCapacity(top, need_cap, stream);
        ce != cudaSuccess)
        return fail(ce, "kv cache alloc");

    // ── Rope tables: ONE per layer type, built once per capacity ──
    if (scratch.rope_positions < need_cap ||
        scratch.d_rope_cos_sliding == nullptr) {
        scratch.Free();
        const int64_t n = need_cap * frozen::kRotaryDim;
        const size_t bytes = static_cast<size_t>(n) * sizeof(float);
        std::vector<float> hc(static_cast<size_t>(n)), hs(static_cast<size_t>(n));
        auto upload = [&](const MellumRopeParams &p, float **dcos, float **dsin) {
            if (!BuildMellumRopeTable(p, static_cast<int>(need_cap), hc.data(),
                                      hs.data()))
                return cudaErrorInvalidValue;
            if (cudaMalloc(reinterpret_cast<void **>(dcos), bytes) != cudaSuccess)
                return cudaGetLastError();
            if (cudaMalloc(reinterpret_cast<void **>(dsin), bytes) != cudaSuccess)
                return cudaGetLastError();
            cudaError_t e = cudaMemcpy(*dcos, hc.data(), bytes,
                                       cudaMemcpyHostToDevice);
            if (e != cudaSuccess) return e;
            return cudaMemcpy(*dsin, hs.data(), bytes, cudaMemcpyHostToDevice);
        };
        if (cudaError_t e = upload(SlidingRopeParams(),
                                   &scratch.d_rope_cos_sliding,
                                   &scratch.d_rope_sin_sliding);
            e != cudaSuccess)
            return fail(e, "sliding rope table");
        if (cudaError_t e = upload(FullRopeParams(), &scratch.d_rope_cos_full,
                                   &scratch.d_rope_sin_full);
            e != cudaSuccess)
            return fail(e, "full rope table");
        scratch.rope_positions = need_cap;
    }

    // ── Per-step scratch ──
    {
        const size_t half_elems = static_cast<size_t>(H) * 2 +  // normed, attn_out
                                  static_cast<size_t>(NH * HD) +  // q
                                  static_cast<size_t>(NKV * HD) * 2 +  // k, v
                                  static_cast<size_t>(NH * HD) +       // attn
                                  static_cast<size_t>(I) * K * 2 +     // gate, up
                                  static_cast<size_t>(H) * K;          // expert out
        const size_t half_bytes = ((half_elems + 7) / 8) * 8 * sizeof(__half);
        // resid[H] + the routed accumulator[H]
        const size_t float_bytes = static_cast<size_t>(2) * H * sizeof(float);
        const size_t need = half_bytes + float_bytes + 64;
        if (scratch.arena_bytes < need) {
            if (scratch.arena) cudaFree(scratch.arena);
            scratch.arena = nullptr;
            if (cudaMalloc(&scratch.arena, need) != cudaSuccess)
                return fail(cudaGetLastError(), "arena alloc");
            scratch.arena_bytes = need;
        }
        uint8_t *base = static_cast<uint8_t *>(scratch.arena);
        __half *h = reinterpret_cast<__half *>(base);
        auto take = [&h](size_t n) {
            __half *p = h;
            h += ((n + 7) / 8) * 8;
            return p;
        };
        __half *d_normed = take(H);
        __half *d_attn_out = take(H);
        __half *d_q = take(NH * HD);
        __half *d_k = take(NKV * HD);
        __half *d_v = take(NKV * HD);
        __half *d_attn = take(NH * HD);
        __half *d_gate = take(I * K);
        __half *d_up = take(I * K);
        __half *d_exp = take(H * K);
        float *d_resid = reinterpret_cast<float *>(h);
        float *d_acc = d_resid + H;

        const MellumAttnScratch attn_scratch{d_q, d_k, d_v, d_attn};

        if (!scratch.d_ids &&
            cudaMalloc(reinterpret_cast<void **>(&scratch.d_ids),
                       sizeof(int32_t)) != cudaSuccess)
            return fail(cudaGetLastError(), "ids alloc");
        if (!scratch.d_slots &&
            cudaMalloc(reinterpret_cast<void **>(&scratch.d_slots),
                       sizeof(MoERoutedSlot) * K) != cudaSuccess)
            return fail(cudaGetLastError(), "slots alloc");
        if (!scratch.h_slots &&
            cudaMallocHost(reinterpret_cast<void **>(&scratch.h_slots),
                           sizeof(MoERoutedSlot) * K) != cudaSuccess)
            return fail(cudaGetLastError(), "pinned slots alloc");
        if (!scratch.d_argmax &&
            cudaMalloc(reinterpret_cast<void **>(&scratch.d_argmax),
                       sizeof(int32_t)) != cudaSuccess)
            return fail(cudaGetLastError(), "argmax alloc");
        if (!scratch.d_maxv &&
            cudaMalloc(reinterpret_cast<void **>(&scratch.d_maxv),
                       sizeof(float)) != cudaSuccess)
            return fail(cudaGetLastError(), "maxv alloc");
        if (!scratch.d_logits &&
            cudaMalloc(reinterpret_cast<void **>(&scratch.d_logits),
                       sizeof(float) * V) != cudaSuccess)
            return fail(cudaGetLastError(), "logits alloc");

        // Host pointer tables for the batched expert GEMV (reused per layer).
        std::vector<const uint8_t *> pk_gate(static_cast<size_t>(K)),
            sc_gate(static_cast<size_t>(K)), pk_up(static_cast<size_t>(K)),
            sc_up(static_cast<size_t>(K)), pk_down(static_cast<size_t>(K)),
            sc_down(static_cast<size_t>(K));
        std::vector<float> gs_gate(static_cast<size_t>(K)),
            gs_up(static_cast<size_t>(K)), gs_down(static_cast<size_t>(K));

        std::vector<int32_t> tokens;
        tokens.reserve(static_cast<size_t>(max_gen_tokens));
        bool eos_terminated = false;
        int32_t cur = prefill[0];
        int generated = 0;
        float first_maxv = 0.0f;
        cudaEvent_t ev_start = nullptr, ev_first = nullptr, ev_stop = nullptr;
        cudaEventCreate(&ev_start);
        cudaEventCreate(&ev_first);
        cudaEventCreate(&ev_stop);
        cudaEventRecord(ev_start, stream);

        for (int step = 0; step < total_steps; ++step) {
            const int64_t kv_base = session.kv_rows;
            cudaError_t e = cudaMemcpyAsync(scratch.d_ids, &cur, sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return fail(e, "ids h2d");
            e = EmbedF32(stream, pw.d_embed, cur, d_resid, H);
            if (e != cudaSuccess) {
                return fail(e, "embed");
            }
            // One FP32 residual row per step; attention and MoE both add into
            // it, and only the projections see FP16.
            float *resid = d_resid;

            int full_idx = 0;
            for (int l = 0; l < L; ++l) {
                const MellumLayerWeights &lw = pw.layers[static_cast<size_t>(l)];
                const auto tag = [&](const char *what) {
                    return absl::StrCat(what, " l", l);
                };

                e = NormF32In(stream, resid, lw.attn.d_input_norm, d_normed, H,
                              eps);
                if (e != cudaSuccess) return fail(e, tag("inputnorm"));

                const MellumRopeTableDev rope =
                    lw.is_full_attn
                        ? MellumRopeTableDev{scratch.d_rope_cos_full,
                                             scratch.d_rope_sin_full,
                                             frozen::kRotaryDim}
                        : MellumRopeTableDev{scratch.d_rope_cos_sliding,
                                             scratch.d_rope_sin_sliding,
                                             frozen::kRotaryDim};
                // Per-layer slice of the persistent cache: one geometry per
                // layer, layers == 1, so the base pointer is the layer's rows.
                __half *layer_k =
                    session.d_kv_k + static_cast<int64_t>(l) *
                                         session.geom.LayerStride();
                __half *layer_v =
                    session.d_kv_v + static_cast<int64_t>(l) *
                                         session.geom.LayerStride();
                const KvCacheGeometry layer_geom = KvCacheGeometry::Make(
                    KvCacheLayout::kPosMajor, session.capacity, NKV, HD, 1);
                e = RunMellumAttention(stream, lw.attn, 1, H, NH, NKV, HD,
                                       d_normed, attn_scratch, rope,
                                       static_cast<int>(kv_base), lw.window,
                                       scale, layer_k, layer_v, layer_geom,
                                       d_attn_out);
                if (e != cudaSuccess) return fail(e, tag("attn"));
                ++full_idx;

                e = AddHalfToF32(stream, resid, d_attn_out, H);
                if (e != cudaSuccess) return fail(e, tag("res1"));

                e = NormF32In(stream, resid, lw.attn.d_post_norm, d_normed, H,
                              eps);
                if (e != cudaSuccess) return fail(e, tag("postnorm"));

                // ── Router: softmax over ALL experts, top-K renormalized ──
                e = moe::RunMoERouterTopK(
                    stream, reinterpret_cast<const __nv_bfloat16 *>(lw.d_router),
                    d_normed, 1, E, K, H, scratch.d_slots);
                if (e != cudaSuccess) return fail(e, tag("router"));
                // Host needs the ids to build the per-slot pointer tables: one
                // small D2H + event per layer, exactly like the staged families.
                cudaMemcpyAsync(scratch.h_slots, scratch.d_slots,
                                sizeof(MoERoutedSlot) * K,
                                cudaMemcpyDeviceToHost, stream);
                if (cudaStreamSynchronize(stream) != cudaSuccess)
                    return fail(cudaGetLastError(), tag("router sync"));
                for (int k = 0; k < K; ++k) {
                    const int eid = scratch.h_slots[k].eid;
                    if (eid < 0 || eid >= E) {
                        std::string dbg;
                        for (int kk = 0; kk < K; ++kk)
                            dbg += absl::StrCat(kk ? "," : "", scratch.h_slots[kk].eid,
                                                ":", scratch.h_slots[kk].coeff);
                        lsxcommon::log::error(absl::StrCat(
                            "mellum router slots l", l, " E=", E, " K=", K,
                            " slots=", dbg));
                        return fail(cudaErrorInvalidValue, tag("router eid"));
                    }
                    const size_t ui = static_cast<size_t>(eid);
                    pk_gate[static_cast<size_t>(k)] = lw.packed_gate[ui];
                    sc_gate[static_cast<size_t>(k)] = lw.scales_gate[ui];
                    gs_gate[static_cast<size_t>(k)] = lw.gs_gate[ui];
                    pk_up[static_cast<size_t>(k)] = lw.packed_up[ui];
                    sc_up[static_cast<size_t>(k)] = lw.scales_up[ui];
                    gs_up[static_cast<size_t>(k)] = lw.gs_up[ui];
                    pk_down[static_cast<size_t>(k)] = lw.packed_down[ui];
                    sc_down[static_cast<size_t>(k)] = lw.scales_down[ui];
                    gs_down[static_cast<size_t>(k)] = lw.gs_down[ui];
                }

                // gate/up per expert -> SwiGLU -> down per expert.
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                    stream, d_normed, pk_gate.data(), sc_gate.data(),
                    gs_gate.data(), K, 0, d_gate, H, I, false);
                if (e != cudaSuccess) return fail(e, tag("w1"));
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                    stream, d_normed, pk_up.data(), sc_up.data(), gs_up.data(), K,
                    0, d_up, H, I, false);
                if (e != cudaSuccess) return fail(e, tag("w3"));
                {
                    const int64_t kn = static_cast<int64_t>(K) * I;
                    lsxcommon::kernels::SwigluKernel<__half,
                                                     lsxcommon::kernels::ExpFlavor::Fast,
                                                     false>
                        <<<(int)((kn + 255) / 256), 256, 0, stream>>>(
                            d_gate, d_up, d_gate, kn, 0.0f);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) return fail(e, tag("swiglu"));
                }
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                    stream, d_gate, pk_down.data(), sc_down.data(),
                    gs_down.data(), K, I, d_exp, I, H, false);
                if (e != cudaSuccess) return fail(e, tag("w2"));

                // Weighted accumulate into FP32, then ONE rounding into the
                // FP16 residual. There is no shared expert in this checkpoint.
                e = RoutedAccumulate(stream, d_acc, d_exp, scratch.d_slots, K, H);
                if (e != cudaSuccess) return fail(e, tag("acc"));
                e = AddF32(stream, resid, d_acc, H);
                if (e != cudaSuccess) return fail(e, tag("res2"));
            }

            // ── final norm + lm_head (FP16 weights, FP32 accumulate) ──
            e = NormF32In(stream, resid, pw.d_final_norm, d_normed, H, eps);
            if (e != cudaSuccess) return fail(e, "final norm");
            e = gemv::RunLxGemmVec(stream, pw.d_head, d_normed, 1, V, H,
                                   gemv::LxDtype::kF16, gemv::LxDtype::kF16, 1.0f,
                                   scratch.d_logits, gemv::LxDtype::kF32, 0.0f);
            if (e != cudaSuccess) return fail(e, "head");
            session.kv_rows += 1;

            if (step < prompt_steps - 1) {
                cur = prefill[static_cast<size_t>(step) + 1];
                continue;
            }

            // Cooperative cancel: a request aborted before its first decoded
            // step publishes no tokens at all.
            if (gs && gs->Aborted()) break;

            e = sampler.Sample(stream, scratch.d_logits, V,
                               sample::LogitType::kF32, scratch.d_argmax,
                               scratch.d_maxv);
            if (e != cudaSuccess) return fail(e, "sample");
            int32_t tok = -1;
            float maxv = 0.0f;
            cudaMemcpyAsync(&tok, scratch.d_argmax, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(&maxv, scratch.d_maxv, sizeof(float),
                            cudaMemcpyDeviceToHost, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess)
                return fail(cudaGetLastError(), "token readback");
            if (generated == 0) {
                first_maxv = maxv;
                cudaEventRecord(ev_first, stream);
            }
            tokens.push_back(tok);
            if (gs) {
                gs->Emit(static_cast<std::uint32_t>(tok),
                         static_cast<std::uint32_t>(generated), maxv);
                if (gs->Aborted()) {
                    ++generated;
                    break;
                }
            }
            ++generated;
            if (!ignore_eos) {
                bool stop = false;
                for (int32_t id : eos_ids)
                    if (tok == id) stop = true;
                if (stop) {
                    eos_terminated = true;
                    break;
                }
            }
            cur = tok;
        }

        // ── Publish session state + drain results ──
        if (!tokens.empty()) session.last_tok = tokens.back();
        session.gen_tail = tokens;
        std::vector<float> hlast(static_cast<size_t>(V));
        cudaMemcpyAsync(hlast.data(), scratch.d_logits,
                        sizeof(float) * static_cast<size_t>(V),
                        cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(ev_stop, stream);
        if (cudaEventSynchronize(ev_stop) != cudaSuccess)
            return fail(cudaGetLastError(), "logits fence");

        float ms_total = 0.0f, ms_ttft = 0.0f;
        cudaEventElapsedTime(&ms_total, ev_start, ev_stop);
        ms_ttft = ms_total;
        if (!tokens.empty()) cudaEventElapsedTime(&ms_ttft, ev_start, ev_first);
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_first);
        cudaEventDestroy(ev_stop);

        out.ok = true;
        out.gen_tokens = std::move(tokens);
        out.final_logits = std::move(hlast);
        out.num_tokens = static_cast<int>(out.gen_tokens.size());
        out.num_layers = L;
        out.ttft_ms = ms_ttft;
        out.total_time_ms = ms_total;
        out.tokens_per_sec =
            ms_total > 0.0f
                ? static_cast<double>(out.gen_tokens.size()) / (ms_total / 1000.0)
                : 0.0;
        out.eos_terminated = eos_terminated;
        out.first_gen_tok_id =
            out.gen_tokens.empty() ? -1 : out.gen_tokens.front();
        out.first_gen_maxv = first_maxv;
        out.kv_slots_used = static_cast<int32_t>(session.kv_rows);
        out.weight_resident_bytes =
            pw.resident_bytes + scratch.arena_bytes +
            static_cast<std::uint64_t>(session.Bytes());
    }
    return out;
}

void MellumScratch::Free()
{
    if (d_rope_cos_sliding) { cudaFree(d_rope_cos_sliding); d_rope_cos_sliding = nullptr; }
    if (d_rope_sin_sliding) { cudaFree(d_rope_sin_sliding); d_rope_sin_sliding = nullptr; }
    if (d_rope_cos_full) { cudaFree(d_rope_cos_full); d_rope_cos_full = nullptr; }
    if (d_rope_sin_full) { cudaFree(d_rope_sin_full); d_rope_sin_full = nullptr; }
    if (arena) { cudaFree(arena); arena = nullptr; }
    if (d_ids) { cudaFree(d_ids); d_ids = nullptr; }
    if (d_top_ids) { cudaFree(d_top_ids); d_top_ids = nullptr; }
    if (d_argmax) { cudaFree(d_argmax); d_argmax = nullptr; }
    if (d_maxv) { cudaFree(d_maxv); d_maxv = nullptr; }
    if (d_slots) { cudaFree(d_slots); d_slots = nullptr; }
    // h_slots is PINNED (cudaMallocHost): releasing it with cudaFree sets a
    // sticky cudaErrorInvalidValue that only surfaces on the NEXT CUDA call,
    // where it reads as an unrelated failure (measured: "embed: invalid
    // argument" on the second Infer of a session).
    if (h_slots) { cudaFreeHost(h_slots); h_slots = nullptr; }
    if (d_logits) { cudaFree(d_logits); d_logits = nullptr; }
    arena_bytes = 0;
    rope_positions = 0;
}

} // namespace mellum
} // namespace lsxcommon

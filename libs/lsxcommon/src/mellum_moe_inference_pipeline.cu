// Mellum2 session/scratch lifecycle.
//
// The generation loop itself lands with its own tests (the pipeline commit);
// this TU currently owns only the state the model must be able to release:
// TeardownWeights calls both Free()s unconditionally, so they have to be safe on
// a fresh object, on an already-freed object and after a failed Load.
#include "lsxcommon/mellum_moe_inference_pipeline.h"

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
#include <cstdio>
#include <cstdlib>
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
    if (d_kv_k_ring) { cudaFree(d_kv_k_ring); d_kv_k_ring = nullptr; }
    if (d_kv_v_ring) { cudaFree(d_kv_v_ring); d_kv_v_ring = nullptr; }
    geom = KvCacheGeometry{};
    ring_geom = KvCacheGeometry{};
    ring_rows = 0;
    capacity = 0;
    kv_rows = 0;
    last_tok = -1;
    gen_tail.clear();
    cache_bytes = 0;
    cache_bytes_ring_ = 0;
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

    // Split the cache by layer kind. The topology's layer table decides which
    // layers are sliding, and the sliding ones only ever read the last `window`
    // positions — so they get a window-sized ring, not `capacity` rows.
    int n_sliding = 0, n_full = 0;
    for (int l = 0; l < top.num_layers && l < static_cast<int>(top.layer_types.size());
         ++l) {
        if (top.layer_types[static_cast<size_t>(l)] == "full_attention")
            ++n_full;
        else
            ++n_sliding;
    }
    const int window = top.sliding_window;
    const int64_t ring_cap = (n_sliding > 0 && window > 0) ? window : 0;

    const KvCacheGeometry g = MellumKvGeometry(top, new_capacity);
    const KvCacheGeometry rg =
        ring_cap > 0 ? MellumKvGeometry(top, ring_cap) : KvCacheGeometry{};
    const size_t full_bytes =
        static_cast<size_t>(n_full) * static_cast<size_t>(g.LayerStride()) *
        sizeof(__half);
    const size_t ring_bytes =
        ring_cap > 0
            ? static_cast<size_t>(n_sliding) *
                  static_cast<size_t>(rg.LayerStride()) * sizeof(__half)
            : 0;

    __half *k = nullptr;
    __half *v = nullptr;
    __half *rk = nullptr;
    __half *rv = nullptr;
    cudaError_t e = cudaSuccess;
    if (full_bytes > 0) {
        e = cudaMalloc(reinterpret_cast<void **>(&k), full_bytes);
        if (e != cudaSuccess) return e;
        e = cudaMalloc(reinterpret_cast<void **>(&v), full_bytes);
        if (e != cudaSuccess) { cudaFree(k); return e; }
    }
    if (ring_bytes > 0) {
        e = cudaMalloc(reinterpret_cast<void **>(&rk), ring_bytes);
        if (e != cudaSuccess) { cudaFree(k); cudaFree(v); return e; }
        e = cudaMalloc(reinterpret_cast<void **>(&rv), ring_bytes);
        if (e != cudaSuccess) {
            cudaFree(k); cudaFree(v); cudaFree(rk);
            return e;
        }
    }

    // A grown buffer must carry the rows already written. The full cache is
    // addressed by absolute position, so a per-layer contiguous span carries
    // over; the ring is position-modulo, so an unchanged ring size needs NO
    // copy at all (and a changed one is rebuilt from scratch below).
    if (kv_rows > 0) {
        if (k && d_kv_k && n_full > 0) {
            const size_t old_layer = static_cast<size_t>(geom.LayerStride());
            const size_t new_layer = static_cast<size_t>(g.LayerStride());
            for (int l = 0; l < n_full; ++l) {
                e = cudaMemcpyAsync(
                    reinterpret_cast<uint8_t *>(k) + l * new_layer * sizeof(__half),
                    reinterpret_cast<const uint8_t *>(d_kv_k) +
                        l * old_layer * sizeof(__half),
                    old_layer * sizeof(__half), cudaMemcpyDeviceToDevice, stream);
                if (e != cudaSuccess) break;
                e = cudaMemcpyAsync(
                    reinterpret_cast<uint8_t *>(v) + l * new_layer * sizeof(__half),
                    reinterpret_cast<const uint8_t *>(d_kv_v) +
                        l * old_layer * sizeof(__half),
                    old_layer * sizeof(__half), cudaMemcpyDeviceToDevice, stream);
                if (e != cudaSuccess) break;
            }
        }
        // Ring: same size -> copy verbatim; different size -> the mapping of
        // every stored position changed, so copying would corrupt it. Resetting
        // is correct because a ring only ever holds history a sliding layer can
        // still see, and a changed size means the caller is re-basing anyway.
        if (rk && d_kv_k_ring && ring_bytes == static_cast<size_t>(cache_bytes_ring_)) {
            e = cudaMemcpyAsync(rk, d_kv_k_ring, ring_bytes,
                                cudaMemcpyDeviceToDevice, stream);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(rv, d_kv_v_ring, ring_bytes,
                                    cudaMemcpyDeviceToDevice, stream);
        }
        if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) {
            cudaFree(k); cudaFree(v); cudaFree(rk); cudaFree(rv);
            return e;
        }
        if (d_kv_k) cudaFree(d_kv_k);
        if (d_kv_v) cudaFree(d_kv_v);
        if (d_kv_k_ring) cudaFree(d_kv_k_ring);
        if (d_kv_v_ring) cudaFree(d_kv_v_ring);
    }
    d_kv_k = k;
    d_kv_v = v;
    d_kv_k_ring = rk;
    d_kv_v_ring = rv;
    geom = g;
    ring_geom = rg;
    ring_rows = ring_cap;
    capacity = new_capacity;
    cache_bytes = static_cast<std::int64_t>(full_bytes) * 2 +
                  static_cast<std::int64_t>(ring_bytes) * 2;
    cache_bytes_ring_ = ring_bytes;
    return cudaSuccess;
}

// ── Generation driver ──────────────────────────────────────────────────────

namespace {

using lsxcommon::moe::MoERoutedSlot;

// acc[i] = sum_{k<count} coeff_k * y[k*H + i]  (FP32, ascending k).
__global__ void routed_accumulate_kernel(float *__restrict__ acc,
                                         const __half *__restrict__ y,
                                         const MoERoutedSlot *__restrict__ slots,
                                         int count, int hidden,
                                         const float *__restrict__ out_scale)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float s = 0.0f;
    for (int k = 0; k < count; ++k)
        s += slots[k].coeff * __half2float(y[static_cast<int64_t>(k) * hidden + i]);
    // The FFN intermediate was stored pre-scaled by a power of two; restoring it
    // HERE keeps the whole path in FP32. Descaling into the FP16 expert output
    // would put the value back above the ceiling that the prescale exists to
    // avoid. `out_scale == 1` is an exact multiply, so an unscaled run is
    // bit-identical.
    acc[i] = s * (out_scale ? *out_scale : 1.0f);
}

// Partial (held by the caller, one warp per layer in flint): tiny helper so the
// step loop reads as one line per op.
inline cudaError_t RoutedAccumulate(cudaStream_t stream, float *acc,
                                    const __half *y, const MoERoutedSlot *slots,
                                    int count, int hidden,
                                    const float *out_scale)
{
    const int threads = 256;
    routed_accumulate_kernel<<<(hidden + threads - 1) / threads, threads, 0,
                               stream>>>(acc, y, slots, count, hidden, out_scale);
    return cudaGetLastError();
}

// Fused FFN intermediate: silu(gate)*up in FP32, block absmax, power-of-two
// prescale, FP16 store — ONE launch. The unfused form was four launches per
// layer per token (112 per token across 28 layers), each a 1-block kernel, and
// at ~2 us of launch latency that is ~3% of a 7 ms step.
//
// One block is enough because the intermediate is K*I = 7168 elements: 28 per
// thread at 256 threads. The product is written to a scratch row so the second
// pass re-reads it after the reduction instead of keeping 28 floats per thread
// live across __syncthreads.
__global__ void swiglu_prescale_kernel(const __half *__restrict__ gate,
                                       const __half *__restrict__ up,
                                       float *__restrict__ sw,
                                       __half *__restrict__ out, int n,
                                       float *__restrict__ alpha_out)
{
    __shared__ float red[256];
    float local = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float g = __half2float(gate[i]);
        const float u = __half2float(up[i]);
        // expf, not __expf: this is the neutral SwigluF32Kernel's
        // ExpFlavor::Precise form. The fast exp moved the logits hash, which is
        // the bit-exactness the gates record.
        const float v = __fdiv_rn(g, __fadd_rn(1.0f, expf(-g))) * u;
        sw[i] = v;
        local = fmaxf(local, fabsf(v));
    }
    red[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    // Smallest power of two keeping absmax/alpha inside the FP16 headroom; the
    // reciprocal is exact, so the store and the later accumulate round-trip
    // without losing bits (see MellumFfnInvPrescale for the host contract).
    if (threadIdx.x == 0) {
        const float a = red[0];
        float alpha = 1.0f;
        if (a > kFfnFp16Headroom) {
            int k = 0;
            for (float t = kFfnFp16Headroom; t < a && k < 60; t *= 2.0f) ++k;
            alpha = ldexpf(1.0f, k);
        }
        red[0] = alpha;
        *alpha_out = alpha;
    }
    __syncthreads();
    const float inv = 1.0f / red[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        out[i] = __float2half(__fmul_rn(sw[i], inv));
}

inline cudaError_t SwigluPrescale(cudaStream_t stream, const __half *gate,
                                  const __half *up, float *sw, __half *out,
                                  int n, float *alpha_out)
{
    if (n <= 0 || n > 65536) return cudaErrorInvalidValue;
    swiglu_prescale_kernel<<<1, 256, 0, stream>>>(gate, up, sw, out, n,
                                                  alpha_out);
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
        // resid[H] + the routed accumulator[H] + the F32 swiglu product[K*I]
        // + alpha/inv_alpha. The F32 product is what lets the intermediate be
        // pre-scaled instead of overflowing FP16 (measured, see the header).
        const size_t float_bytes = (static_cast<size_t>(2) * H +
                                    static_cast<size_t>(K) * I + 1) *
                                   sizeof(float);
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
        float *d_sw = d_acc + H;               // [K*I] F32 swiglu product
        float *d_alpha = d_sw + static_cast<size_t>(K) * I;   // [1]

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
        // Second plane (expert residual) tables, filled only when the layer
        // carries one.
        std::vector<const uint8_t *> pk_gate_r(static_cast<size_t>(K)),
            sc_gate_r(static_cast<size_t>(K)), pk_up_r(static_cast<size_t>(K)),
            sc_up_r(static_cast<size_t>(K)), pk_down_r(static_cast<size_t>(K)),
            sc_down_r(static_cast<size_t>(K));
        std::vector<float> gs_gate_r(static_cast<size_t>(K)),
            gs_up_r(static_cast<size_t>(K)), gs_down_r(static_cast<size_t>(K));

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
            int slide_idx = 0;
            for (int l = 0; l < L; ++l) {
                const MellumLayerWeights &lw = pw.layers[static_cast<size_t>(l)];
                // The second plane is a property of the TREE, not a runtime
                // switch: a loader that found it always uses it, so no env knob
                // can silently degrade the numerics a gate measured.
                // Per-projection planes: a tree may carry a subset.
                const bool has_res_gate = lw.has_res_gate;
                const bool has_res_up = lw.has_res_up;
                const bool has_res_down = lw.has_res_down;
                const bool has_res = has_res_gate || has_res_up || has_res_down;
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
                // Per-layer slice of the persistent cache. The layer KIND picks
                // which cache it lives in: full-attention layers address their
                // rows absolutely, sliding layers use a window-sized ring
                // (position j -> row j % window) so their storage does not grow
                // with the session.
                __half *layer_k = nullptr;
                __half *layer_v = nullptr;
                KvCacheGeometry layer_geom{};
                int layer_ring = 0;
                if (lw.is_full_attn) {
                    layer_k = session.d_kv_k + full_idx * session.geom.LayerStride();
                    layer_v = session.d_kv_v + full_idx * session.geom.LayerStride();
                    layer_geom = KvCacheGeometry::Make(
                        KvCacheLayout::kPosMajor, session.capacity, NKV, HD, 1);
                    ++full_idx;
                } else {
                    layer_k = session.d_kv_k_ring +
                              slide_idx * session.ring_geom.LayerStride();
                    layer_v = session.d_kv_v_ring +
                              slide_idx * session.ring_geom.LayerStride();
                    layer_geom = KvCacheGeometry::Make(
                        KvCacheLayout::kPosMajor, session.ring_rows, NKV, HD, 1);
                    layer_ring = static_cast<int>(session.ring_rows);
                    ++slide_idx;
                }
                e = RunMellumAttention(stream, lw.attn, 1, H, NH, NKV, HD,
                                       d_normed, attn_scratch, rope,
                                       static_cast<int>(kv_base), lw.window,
                                       scale, layer_k, layer_v, layer_geom,
                                       layer_ring, d_attn_out);
                if (e != cudaSuccess) return fail(e, tag("attn"));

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
                    if (has_res) {
                        if (has_res_gate) {
                            pk_gate_r[static_cast<size_t>(k)] =
                                lw.packed_gate_res[ui];
                            sc_gate_r[static_cast<size_t>(k)] =
                                lw.scales_gate_res[ui];
                            gs_gate_r[static_cast<size_t>(k)] =
                                lw.gs_gate_res[ui];
                        }
                        if (has_res_up) {
                            pk_up_r[static_cast<size_t>(k)] =
                                lw.packed_up_res[ui];
                            sc_up_r[static_cast<size_t>(k)] =
                                lw.scales_up_res[ui];
                            gs_up_r[static_cast<size_t>(k)] =
                                lw.gs_up_res[ui];
                        }
                        if (has_res_down) {
                            pk_down_r[static_cast<size_t>(k)] =
                                lw.packed_down_res[ui];
                            sc_down_r[static_cast<size_t>(k)] =
                                lw.scales_down_res[ui];
                            gs_down_r[static_cast<size_t>(k)] =
                                lw.gs_down_res[ui];
                        }
                    }
                }

                // gate/up per expert -> SwiGLU -> down per expert.
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                    stream, d_normed, pk_gate.data(), sc_gate.data(),
                    gs_gate.data(), K, 0, d_gate, H, I, false);
                if (e != cudaSuccess) return fail(e, tag("w1"));
                if (has_res_gate) {
                    // Second plane: ONE more batched GEMV with acc=true, so the
                    // arithmetic is "base dot rounds, then the residual dot adds
                    // and rounds once more" — the ~8-effective-bit class.
                    e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                        stream, d_normed, pk_gate_r.data(), sc_gate_r.data(),
                        gs_gate_r.data(), K, 0, d_gate, H, I, true);
                    if (e != cudaSuccess) return fail(e, tag("w1 res"));
                }
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                    stream, d_normed, pk_up.data(), sc_up.data(), gs_up.data(), K,
                    0, d_up, H, I, false);
                if (e != cudaSuccess) return fail(e, tag("w3"));
                if (has_res_up) {
                    e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                        stream, d_normed, pk_up_r.data(), sc_up_r.data(),
                        gs_up_r.data(), K, 0, d_up, H, I, true);
                    if (e != cudaSuccess) return fail(e, tag("w3 res"));
                }
                {
                    // F32 product -> absmax -> power-of-two prescale -> FP16, in
                    // ONE launch. Storing the product straight into FP16
                    // overflows: measured 1211 NaN + 1096 inf of 18432 at layer
                    // 26 on the real tree, max finite 45184 against a 65504
                    // ceiling.
                    const int kn = K * I;
                    e = SwigluPrescale(stream, d_gate, d_up, d_sw, d_gate, kn,
                                       d_alpha);
                    if (e != cudaSuccess) return fail(e, tag("swiglu"));
                }
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                    stream, d_gate, pk_down.data(), sc_down.data(),
                    gs_down.data(), K, I, d_exp, I, H, false);
                if (e != cudaSuccess) return fail(e, tag("w2"));
                if (has_res_down) {
                    e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                        stream, d_gate, pk_down_r.data(), sc_down_r.data(),
                        gs_down_r.data(), K, I, d_exp, I, H, true);
                    if (e != cudaSuccess) return fail(e, tag("w2 res"));
                }

                // Weighted accumulate into FP32, then ONE rounding into the
                // FP16 residual. There is no shared expert in this checkpoint.
                e = RoutedAccumulate(stream, d_acc, d_exp, scratch.d_slots, K, H,
                                     d_alpha);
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
            // Diagnostic seam (LSX_MELLUM_DUMP_LOGITS=<dir>): write the full
            // [V] f32 logits row of each decoded step. Used by the parity
            // investigation to compare the engine's distribution against the
            // SOURCE checkpoint's at the same position — a top-1 comparison
            // cannot tell a near-tie from a structural defect.
            if (const char *dump_dir = std::getenv("LSX_MELLUM_DUMP_LOGITS")) {
                std::vector<float> row(static_cast<size_t>(V));
                cudaError_t de = cudaMemcpyAsync(
                    row.data(), scratch.d_logits,
                    sizeof(float) * static_cast<size_t>(V),
                    cudaMemcpyDeviceToHost, stream);
                if (de == cudaSuccess) de = cudaStreamSynchronize(stream);
                if (de != cudaSuccess) return fail(de, "logits dump");
                // The prompt length tags the file: a gate that runs several
                // cases in one process would otherwise overwrite step_0.f32.
                const std::string path =
                    absl::StrCat(dump_dir, "/np", input_ids.size(), "_step_",
                                 generated, ".f32");
                if (FILE *fh = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(row.data(), sizeof(float), row.size(), fh);
                    std::fclose(fh);
                }
            }
            tokens.push_back(tok);
            bool is_eos = false;
            if (!ignore_eos) {
                for (int32_t id : eos_ids)
                    if (tok == id) is_eos = true;
            }
            // The turn's own stop id stays in `gen_tokens` but is NOT streamed:
            // the shared contract (lsx_moe_inference_pipeline.cu, and
            // tests/test_streaming_assert.h) is "the stream is gen_tokens minus
            // its trailing EOS", so a token that ends the turn is published as
            // output, not as content.
            if (gs && !is_eos) {
                gs->Emit(static_cast<std::uint32_t>(tok),
                         static_cast<std::uint32_t>(generated), maxv);
                if (gs->Aborted()) {
                    ++generated;
                    break;
                }
            }
            ++generated;
            if (is_eos) {
                eos_terminated = true;
                break;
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

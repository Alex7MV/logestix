// Nanbeige4.3-3B dense looped decoder runtime.
// One stream, no per-token cudaDeviceSynchronize. Dense projections go through
// the neutral RunWeightGemm (int8 arm on this profile); norms, RoPE, causal GQA
// attention and SwiGLU use the model-neutral shared kernels. The loop driver
// applies the 22 physical layers twice with per-loop KV slots addressed through
// KvCacheGeometry and applies the final norm after every loop.
#include "lsxcommon/nanbeige_dense_inference.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <vector>

#include "lsxcommon/log.h"
#include "lsxcommon/lsx_dense_inference.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/lsx_weight_gemm.h"

#include "lsx_kernels_act.cuh"
#include "lsx_kernels_math.cuh"

namespace lsxcommon {
namespace nanbeige {

namespace {

constexpr int kThreads = 128;

// ── Workspace ───────────────────────────────────────────────────────────────

struct Workspace {
    __half *x = nullptr;
    __half *norm = nullptr;
    __half *q = nullptr;
    __half *k = nullptr;
    __half *v = nullptr;
    __half *attn = nullptr;
    __half *proj = nullptr;
    __half *gate = nullptr;
    __half *up = nullptr;
    __half *act = nullptr;
    __half *down = nullptr;
    __half *logits = nullptr;
    int32_t *ids = nullptr;
    int32_t *pos = nullptr;
    int32_t *tok = nullptr;
    float *maxv = nullptr;
    float *attn_part = nullptr;
    int max_seq = 0;

    cudaError_t Alloc(const NanbeigeTopology &top, int max_seq_);
    void Free();
};

void Workspace::Free()
{
    cudaFree(x);
    cudaFree(norm);
    cudaFree(q);
    cudaFree(k);
    cudaFree(v);
    cudaFree(attn);
    cudaFree(proj);
    cudaFree(gate);
    cudaFree(up);
    cudaFree(act);
    cudaFree(down);
    cudaFree(logits);
    cudaFree(ids);
    cudaFree(pos);
    cudaFree(tok);
    cudaFree(maxv);
    cudaFree(attn_part);
    *this = Workspace{};
}

cudaError_t Workspace::Alloc(const NanbeigeTopology &top, int max_seq_)
{
    max_seq = max_seq_;
    const int H = top.hidden_size;
    const int I = top.intermediate_size;
    const int V = top.vocab_size;
    const int NH = top.num_attention_heads;
    const int NKV = top.num_key_value_heads;
    const int HD = top.head_dim;
    const int Q = NH * HD;
    const int64_t S = max_seq;

    auto alloc = [](void **p, int64_t bytes) -> cudaError_t {
        return cudaMalloc(p, static_cast<size_t>(bytes));
    };
    cudaError_t e = cudaSuccess;
    if ((e = alloc(reinterpret_cast<void **>(&x), S * H * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&norm), S * H * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&q), S * Q * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&k), S * NKV * HD * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&v), S * NKV * HD * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&attn), S * Q * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&proj), S * H * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&gate), S * I * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&up), S * I * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&act), S * I * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&down), S * H * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&logits),
                   static_cast<int64_t>(V) * 2))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&ids), S * sizeof(int32_t)))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&pos), S * sizeof(int32_t)))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&tok), sizeof(int32_t)))) return e;
    if ((e = alloc(reinterpret_cast<void **>(&maxv), sizeof(float)))) return e;
    const int64_t sp_seq = std::min<int64_t>(S, 8);
    if ((e = alloc(reinterpret_cast<void **>(&attn_part),
                   static_cast<int64_t>(32) * sp_seq * NH * (HD + 2) *
                       sizeof(float)))) return e;
    return cudaSuccess;
}

} // namespace

// ── KV cache ────────────────────────────────────────────────────────────────

void NanbeigeKvCache::Free()
{
    cudaFree(d_k);
    cudaFree(d_v);
    d_k = nullptr;
    d_v = nullptr;
    last_tok = -1;
    kv_rows = 0;
    max_total = 0;
    cache_bytes = 0;
}

cudaError_t NanbeigeKvCache::Allocate(const NanbeigePinnedWeights &pw,
                                      int max_total_, cudaStream_t stream)
{
    Free();
    const auto &t = pw.top;
    const KvCacheGeometry geo = KvCacheGeometry::Make(
        KvCacheLayout::kPosMajor, max_total_, t.num_key_value_heads, t.head_dim,
        t.KvSlots());
    const int64_t bytes = geo.Elements() * static_cast<int64_t>(sizeof(__half));
    cudaError_t e = cudaMalloc(reinterpret_cast<void **>(&d_k),
                               static_cast<size_t>(bytes));
    if (e != cudaSuccess) return e;
    e = cudaMalloc(reinterpret_cast<void **>(&d_v), static_cast<size_t>(bytes));
    if (e != cudaSuccess) {
        Free();
        return e;
    }
    e = cudaMemsetAsync(d_k, 0, static_cast<size_t>(bytes), stream);
    if (e != cudaSuccess) {
        Free();
        return e;
    }
    e = cudaMemsetAsync(d_v, 0, static_cast<size_t>(bytes), stream);
    if (e != cudaSuccess) {
        Free();
        return e;
    }
    max_total = max_total_;
    cache_bytes = bytes * 2;
    return cudaSuccess;
}

cudaError_t NanbeigeKvCache::EnsureCapacity(const NanbeigePinnedWeights &pw,
                                            int needed, cudaStream_t stream)
{
    if (d_k && needed <= max_total) return cudaSuccess;
    const int new_total = std::max(needed, max_total * 2);
    const auto &t = pw.top;
    const int64_t row = static_cast<int64_t>(t.num_key_value_heads) * t.head_dim;
    const int rows = kv_rows;
    const int old_total = max_total;
    __half *old_k = d_k;
    __half *old_v = d_v;
    d_k = nullptr;
    d_v = nullptr;
    max_total = 0;
    cache_bytes = 0;
    cudaError_t e = Allocate(pw, new_total, stream);
    if (e != cudaSuccess) {
        cudaFree(old_k);
        cudaFree(old_v);
        return e;
    }
    if (rows > 0 && old_k) {
        const KvCacheGeometry old_geo = KvCacheGeometry::Make(
            KvCacheLayout::kPosMajor, old_total, t.num_key_value_heads,
            t.head_dim, t.KvSlots());
        const KvCacheGeometry new_geo = KvCacheGeometry::Make(
            KvCacheLayout::kPosMajor, new_total, t.num_key_value_heads,
            t.head_dim, t.KvSlots());
        const size_t copy_bytes =
            static_cast<size_t>(rows) * row * sizeof(__half);
        for (int s = 0; s < t.KvSlots(); ++s) {
            e = cudaMemcpyAsync(d_k + new_geo.Offset(s, 0, 0),
                                old_k + old_geo.Offset(s, 0, 0), copy_bytes,
                                cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) break;
            e = cudaMemcpyAsync(d_v + new_geo.Offset(s, 0, 0),
                                old_v + old_geo.Offset(s, 0, 0), copy_bytes,
                                cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) break;
        }
    }
    cudaFree(old_k);
    cudaFree(old_v);
    return e;
}

// ── Layer / loop driver ─────────────────────────────────────────────────────

namespace {

cudaError_t RunLayer(cudaStream_t stream, const NanbeigePinnedWeights &pw,
                     const NanbeigeLayerWeights &lw, int seq, int kv_base,
                     const int32_t *d_pos, Workspace &ws, __half *cache_k,
                     __half *cache_v)
{
    const auto &top = pw.top;
    const int H = top.hidden_size;
    const int I = top.intermediate_size;
    const int NH = top.num_attention_heads;
    const int NKV = top.num_key_value_heads;
    const int HD = top.head_dim;
    const int Q = NH * HD;
    const int KV = NKV * HD;
    const float eps = static_cast<float>(top.rms_norm_eps);

    cudaError_t e = dense::RunDenseRmsNormKernel(stream, ws.norm, ws.x,
                                                 lw.d_input_norm, seq, H, eps);
    if (e != cudaSuccess) return e;

    e = RunWeightGemm(stream, ws.norm, {}, lw.q, ws.q, {seq, H, Q});
    if (e == cudaSuccess)
        e = RunWeightGemm(stream, ws.norm, {}, lw.k, ws.k, {seq, H, KV});
    if (e == cudaSuccess)
        e = RunWeightGemm(stream, ws.norm, {}, lw.v, ws.v, {seq, H, KV});
    if (e != cudaSuccess) return e;

    e = dense::RunDenseRopeKernel(stream, ws.q, ws.k, d_pos, seq, NH, NKV, HD,
                                  top.rope_theta);
    if (e != cudaSuccess) return e;

    // Append this chunk's K/V rows into the loop's cache slot at kv_base.
    const int64_t row = static_cast<int64_t>(KV);
    const size_t copy_bytes =
        static_cast<size_t>(seq) * row * sizeof(__half);
    // cache_k/cache_v already point at the slot base; absolute position offset
    // is kv_base * row in the pos-major layout.
    e = cudaMemcpyAsync(cache_k + static_cast<int64_t>(kv_base) * row, ws.k,
                        copy_bytes, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(cache_v + static_cast<int64_t>(kv_base) * row, ws.v,
                        copy_bytes, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;

    e = dense::RunDenseAttentionKernel(
        stream, ws.q, cache_k, cache_v, ws.attn, ws.attn_part, seq, NH, NKV,
        HD, static_cast<float>(top.attention_scale), kv_base);
    if (e != cudaSuccess) return e;

    e = RunWeightGemm(stream, ws.attn, {}, lw.o, ws.proj, {seq, Q, H});
    if (e != cudaSuccess) return e;
    kernels::AddInPlaceKernel<__half>
        <<<(seq * H + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            ws.proj, ws.x, static_cast<int64_t>(seq) * H);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    e = dense::RunDenseRmsNormKernel(stream, ws.norm, ws.x, lw.d_post_norm,
                                     seq, H, eps);
    if (e != cudaSuccess) return e;
    e = RunWeightGemm(stream, ws.norm, {}, lw.gate, ws.gate, {seq, H, I});
    if (e == cudaSuccess)
        e = RunWeightGemm(stream, ws.norm, {}, lw.up, ws.up, {seq, H, I});
    if (e != cudaSuccess) return e;

    const int64_t n_act = static_cast<int64_t>(seq) * I;
    const int blocks = static_cast<int>((n_act + kThreads - 1) / kThreads);
    kernels::SwigluKernel<__half, kernels::ExpFlavor::Fast, false>
        <<<blocks, kThreads, 0, stream>>>(ws.gate, ws.up, ws.act, n_act, 0.0f);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    e = RunWeightGemm(stream, ws.act, {}, lw.down, ws.down, {seq, I, H});
    if (e != cudaSuccess) return e;
    kernels::AddInPlaceKernel<__half>
        <<<(seq * H + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            ws.down, ws.x, static_cast<int64_t>(seq) * H);
    return cudaGetLastError();
}

cudaError_t RunStack(cudaStream_t stream, const NanbeigePinnedWeights &pw,
                     int seq, int kv_base, const int32_t *d_pos, Workspace &ws,
                     __half *cache_k, __half *cache_v, int cache_capacity)
{
    const auto &top = pw.top;
    const int H = top.hidden_size;
    const KvCacheGeometry geo = KvCacheGeometry::Make(
        KvCacheLayout::kPosMajor, cache_capacity, top.num_key_value_heads,
        top.head_dim, top.KvSlots());
    for (int loop = 0; loop < top.num_loops; ++loop) {
        for (int l = 0; l < top.num_layers; ++l) {
            const int slot = loop * top.num_layers + l;
            const int64_t slot_off = geo.Offset(slot, 0, 0);
            cudaError_t e = RunLayer(
                stream, pw, pw.layers[static_cast<size_t>(l)], seq, kv_base,
                d_pos, ws, cache_k + slot_off, cache_v + slot_off);
            if (e != cudaSuccess) return e;
        }
        if (!top.skip_loop_final_norm) {
            cudaError_t e = dense::RunDenseRmsNormKernel(
                stream, ws.norm, ws.x, pw.d_final_norm, seq, H,
                static_cast<float>(top.rms_norm_eps));
            if (e != cudaSuccess) return e;
            e = cudaMemcpyAsync(ws.x, ws.norm,
                                static_cast<size_t>(seq) * H * sizeof(__half),
                                cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) return e;
        }
    }
    if (top.skip_loop_final_norm) {
        cudaError_t e = dense::RunDenseRmsNormKernel(
            stream, ws.norm, ws.x, pw.d_final_norm, seq, H,
            static_cast<float>(top.rms_norm_eps));
        if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(ws.x, ws.norm,
                            static_cast<size_t>(seq) * H * sizeof(__half),
                            cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t SampleNext(cudaStream_t stream, Workspace &ws,
                       const NanbeigePinnedWeights &pw, int seq,
                       lsxcommon::sample::ISampler &sampler, int32_t &tok,
                       float &maxv)
{
    const int H = pw.top.hidden_size;
    const int V = pw.top.vocab_size;
    // The loop's final norm is already applied inside RunStack; the last row of
    // ws.x is the final hidden state the lm_head consumes.
    const __half *last = ws.x + static_cast<int64_t>(seq - 1) * H;
    cudaError_t e = gemv::RunLxGemmVec(
        stream, pw.d_head_f16, last, 1, V, H, gemv::LxDtype::kF16,
        gemv::LxDtype::kF16, 1.0f, ws.logits, gemv::LxDtype::kF16, 0.0f);
    if (e != cudaSuccess) return e;
    e = sampler.Sample(stream, ws.logits, V,
                       lsxcommon::sample::LogitType::kF16, ws.tok, ws.maxv);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(&tok, ws.tok, sizeof(int32_t), cudaMemcpyDeviceToHost,
                        stream);
    if (e != cudaSuccess) return e;
    return cudaMemcpyAsync(&maxv, ws.maxv, sizeof(float),
                           cudaMemcpyDeviceToHost, stream);
}

} // namespace

// ── Exposed kernel wrappers ─────────────────────────────────────────────────

cudaError_t RunNanbeigeRmsNormKernel(cudaStream_t stream, __half *out,
                                     const __half *x, const __half *w,
                                     int rows, int hidden, float eps)
{
    return dense::RunDenseRmsNormKernel(stream, out, x, w, rows, hidden, eps);
}

cudaError_t RunNanbeigeRopeKernel(cudaStream_t stream, __half *q, __half *k,
                                  const int32_t *pos, int seq, int nh, int nkv,
                                  int hd, double theta)
{
    return dense::RunDenseRopeKernel(stream, q, k, pos, seq, nh, nkv, hd, theta);
}

cudaError_t RunNanbeigeAttentionKernel(cudaStream_t stream, const __half *q,
                                       const __half *k, const __half *v,
                                       __half *out, float *partials, int seq,
                                       int nh, int nkv, int hd, float scale,
                                       int kv_base)
{
    return dense::RunDenseAttentionKernel(stream, q, k, v, out, partials, seq,
                                          nh, nkv, hd, scale, kv_base);
}

cudaError_t RunNanbeigeSwiGLUKernel(cudaStream_t stream, const __half *gate,
                                    const __half *up, __half *out, int n)
{
    const int blocks = (n + kThreads - 1) / kThreads;
    kernels::SwigluKernel<__half, kernels::ExpFlavor::Fast, false>
        <<<blocks, kThreads, 0, stream>>>(gate, up, out, static_cast<int64_t>(n),
                                          0.0f);
    return cudaGetLastError();
}

// ── Generation ──────────────────────────────────────────────────────────────

cudaError_t RunNanbeigeGeneration(cudaStream_t stream,
                                  const NanbeigePinnedWeights &pw,
                                  const std::vector<int32_t> &prompt,
                                  int max_new, int eos_id,
                                  NanbeigeGenerationResult &result,
                                  lsxcommon::sample::ISampler &sampler,
                                  NanbeigeKvCache *kv,
                                  const lsxcommon::GenerationStream *gs)
{
    const auto t_start = std::chrono::steady_clock::now();
    result = NanbeigeGenerationResult{};
    const auto &top = pw.top;
    const int H = top.hidden_size;
    const int V = top.vocab_size;
    const int P = static_cast<int>(prompt.size());
    if (P <= 0) {
        result.error_msg = "empty prompt";
        return cudaErrorInvalidValue;
    }
    if (top.num_layers <= 0 || top.num_loops <= 0 ||
        pw.layers.size() < static_cast<size_t>(top.num_layers)) {
        result.error_msg = "model has no loaded layers";
        return cudaErrorInvalidValue;
    }
    if (!pw.d_embed_f16 || !pw.d_head_f16 || !pw.d_final_norm) {
        result.error_msg = "embed/head/final-norm missing";
        return cudaErrorInvalidValue;
    }

    Workspace ws;
    const int work_seq = std::max(P, 1);
    cudaError_t e = ws.Alloc(top, work_seq);
    if (e != cudaSuccess) {
        ws.Free();
        result.error_msg = "workspace alloc";
        return e;
    }

    NanbeigeKvCache local_kv;
    NanbeigeKvCache *cache = kv;
    const int pos0 = cache ? cache->kv_rows : 0;
    const int needed = pos0 + P + std::max(max_new, 1);
    if (!cache) {
        e = local_kv.Allocate(pw, needed, stream);
        if (e != cudaSuccess) {
            ws.Free();
            result.error_msg = "kv alloc";
            return e;
        }
        cache = &local_kv;
    } else {
        e = cache->EnsureCapacity(pw, needed, stream);
        if (e != cudaSuccess) {
            ws.Free();
            result.error_msg = "kv grow";
            return e;
        }
    }

    const int64_t kv_row = static_cast<int64_t>(top.num_key_value_heads) *
                           top.head_dim;

    // ── Prefill ──
    {
        const int seq = P;
        std::vector<int32_t> pos(static_cast<size_t>(seq));
        for (int i = 0; i < seq; ++i)
            pos[static_cast<size_t>(i)] = pos0 + i;
        e = cudaMemcpyAsync(ws.ids, prompt.data(),
                            static_cast<size_t>(seq) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(ws.pos, pos.data(),
                                static_cast<size_t>(seq) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream);
        if (e == cudaSuccess)
            kernels::EmbedGatherKernel<__half>
                <<<(seq * H + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                    pw.d_embed_f16, ws.ids, ws.x, seq, H);
        if (e == cudaSuccess) e = cudaGetLastError();
        if (e == cudaSuccess)
            e = RunStack(stream, pw, seq, pos0, ws.pos, ws, cache->d_k,
                         cache->d_v, cache->max_total);
        if (e != cudaSuccess) {
            ws.Free();
            result.error_msg = "prefill stack";
            return e;
        }
        int32_t tok = -1;
        float maxv = 0.f;
        e = SampleNext(stream, ws, pw, seq, sampler, tok, maxv);
        if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
        if (e == cudaSuccess) {
            cache->kv_rows = pos0 + seq;
            cache->last_tok = tok;
            result.first_token = tok;
            result.tokens.push_back(tok);
            if (gs && tok != eos_id)
                gs->Emit(static_cast<std::uint32_t>(tok), 0u);
            result.resident_bytes = pw.resident_bytes;
        } else {
            ws.Free();
            result.error_msg = "prefill sample";
            return e;
        }
    }
    result.ttft_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t_start)
                         .count();
    if (result.first_token == eos_id) result.eos_terminated = true;

    // ── Decode ──
    for (int step = 1; step < max_new && !result.eos_terminated; ++step) {
        if (gs && gs->Aborted()) break;
        const int kv_base = cache->kv_rows;
        const int32_t next = cache->last_tok;
        const int32_t p0 = kv_base;
        e = cudaMemcpyAsync(ws.ids, &next, sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(ws.pos, &p0, sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream);
        if (e == cudaSuccess)
            kernels::EmbedGatherKernel<__half>
                <<<(H + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                    pw.d_embed_f16, ws.ids, ws.x, 1, H);
        if (e == cudaSuccess) e = cudaGetLastError();
        if (e == cudaSuccess)
            e = RunStack(stream, pw, 1, kv_base, ws.pos, ws, cache->d_k,
                         cache->d_v, cache->max_total);
        if (e != cudaSuccess) {
            ws.Free();
            result.error_msg = "decode stack";
            return e;
        }
        int32_t tok = -1;
        float maxv = 0.f;
        e = SampleNext(stream, ws, pw, 1, sampler, tok, maxv);
        if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) {
            ws.Free();
            result.error_msg = "decode sample";
            return e;
        }
        cache->last_tok = tok;
        cache->kv_rows += 1;
        result.tokens.push_back(tok);
        if (tok == eos_id) {
            result.eos_terminated = true;
        } else if (gs) {
            gs->Emit(static_cast<std::uint32_t>(tok),
                     static_cast<std::uint32_t>(result.tokens.size() - 1));
        }
    }
    (void)kv_row;

    {
        std::vector<__half> h(static_cast<size_t>(V));
        e = cudaMemcpyAsync(h.data(), ws.logits,
                            static_cast<size_t>(V) * sizeof(__half),
                            cudaMemcpyDeviceToHost, stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) {
            ws.Free();
            result.error_msg = "logits copy";
            return e;
        }
        result.final_logits.resize(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i)
            result.final_logits[static_cast<size_t>(i)] =
                __half2float(h[static_cast<size_t>(i)]);
    }

    result.ok = !result.tokens.empty();
    if (!result.ok && result.error_msg.empty())
        result.error_msg = "no tokens generated";
    result.total_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t_start)
                          .count();
    result.resident_bytes = pw.resident_bytes;
    ws.Free();
    if (!kv) local_kv.Free();
    return cudaSuccess;
}

} // namespace nanbeige
} // namespace lsxcommon

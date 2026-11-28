// Mellum2 session/scratch lifecycle.
//
// The generation loop itself lands with its own tests (the pipeline commit);
// this TU currently owns only the state the model must be able to release:
// TeardownWeights calls both Free()s unconditionally, so they have to be safe on
// a fresh object, on an already-freed object and after a failed Load.
#include "lsxcommon/mellum_moe_inference_pipeline.h"

#include "lsxcommon/mellum_moe_constants.h"

#include <absl/strings/str_format.h>

#include <algorithm>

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

// The decode loop lands with its own tests (streaming, abort, continuation,
// determinism, capacity). What is REAL here from the start is the abort
// contract: a request whose flag is already set generates nothing and reports
// success, because the loop polls the flag before its first step. Every other
// request fails loudly rather than decoding from unbuilt state.
gpu::InferenceResult RunMellumInference(
    const std::string &model_path, const std::vector<int32_t> &input_ids,
    int max_gen_tokens, const std::vector<int32_t> &eos_ids,
    const MellumPinnedWeights &pw, MellumSession &session,
    MellumScratch &scratch, sample::ISampler &sampler, cudaStream_t stream,
    bool ignore_eos, const GenerationStream *gs)
{
    (void)model_path;
    (void)input_ids;
    (void)max_gen_tokens;
    (void)eos_ids;
    (void)pw;
    (void)session;
    (void)scratch;
    (void)sampler;
    (void)stream;
    (void)ignore_eos;

    gpu::InferenceResult r;
    if (gs && gs->Aborted()) {
        // Nothing was asked for once the request is already cancelled.
        r.ok = true;
        return r;
    }
    r.error_msg = "mellum generation loop not implemented yet";
    return r;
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
    if (h_slots) { cudaFree(h_slots); h_slots = nullptr; }
    if (d_logits) { cudaFree(d_logits); d_logits = nullptr; }
    arena_bytes = 0;
    rope_positions = 0;
}

} // namespace mellum
} // namespace lsxcommon

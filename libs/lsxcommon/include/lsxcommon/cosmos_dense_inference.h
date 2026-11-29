#pragma once

// Cosmos3-Edge text-tower inference: the low-level kernels (pinned by
// tests/test_cosmos_dense_kernels.cu) and the greedy generation driver the
// model class wraps.
//
// The forward is the reference's und path, in this order per layer:
//   RMSNorm(fp32 var, fp32 gain) -> q|k|v (one fused GEMV) -> RoPE over the FULL
//   head_dim at theta 1e8 -> causal GQA attention (scale 1/sqrt(head_dim)) ->
//   o_proj -> residual -> RMSNorm -> up -> relu(x)^2 -> down -> residual
// then final RMSNorm -> lm_head (untied) -> argmax.
//
// Invariants this file's kernels hold: one stream, no per-token
// cudaDeviceSynchronize, deterministic reductions (no atomicAdd anywhere on the
// path to final_logits), fp32 accumulation everywhere a reduction happens.

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "lsxcommon/cosmos_dense_load.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/token_stream.h"

namespace lsxcommon {
namespace cosmos {

// ── Testable kernels (Model Ingestion Protocol stage 5) ───────────────────

// out[r][h] = x[r][h] * rsqrt(mean(x[r]^2) + eps) * w[h], computed in FP32 and
// rounded once to FP16. This is Cosmos3NemotronRMSNorm: the variance AND the
// gain multiply are FP32 (an FP16-accumulated norm is a different function).
cudaError_t RunCosmosRmsNorm(cudaStream_t stream, __half *out,
                             const __half *x, const __half *w, int rows,
                             int hidden, float eps);

// Full-dimension rotary embedding at `pos_base + row`, applied in place to q
// [seq, NH, HD] and k [seq, NKV, HD]. cos/sin are computed in FP32, rounded to
// FP16, and only then multiplied — the reference casts the table to the body
// dtype before use, so rounding after the multiply would be a different number.
// For a text-only sequence the mRoPE interleave of [24,20,20] is the identity
// (three equal position axes), which is why one 1-D table is correct here;
// tests/test_cosmos_dense_kernels.cu pins that equality.
cudaError_t RunCosmosRope(cudaStream_t stream, __half *q, __half *k,
                          int pos_base, int seq, int nh, int nkv, int hd,
                          float theta);

// Causal (seq > 1) or single-step (seq == 1) GQA attention over the persistent
// pos-major KV cache. The cache rows [0, kv_base) are history, rows
// [kv_base, kv_base + seq) are this call's own keys/values (the caller appends
// them before calling). scale = 1/sqrt(head_dim).
cudaError_t RunCosmosAttention(cudaStream_t stream, const __half *q,
                               const __half *k_cache, const __half *v_cache,
                               __half *out, int seq, int kv_base, int nh,
                               int nkv, int hd, float scale, int max_total);

// out[i] = max(x[i], 0)^2, computed in FP32 from FP16 input, rounded once.
cudaError_t RunCosmosRelu2(cudaStream_t stream, __half *x, int64_t n);

// out[r][h] = embed[id[r]][h] (FP16 rows).
cudaError_t RunCosmosEmbedGather(cudaStream_t stream, const __half *embed,
                                 const int32_t *ids, int seq, int hidden,
                                 __half *out);

// out[n][0] = W[n] . x  (one row dot per vocabulary entry) — the bound kernel of
// the decode step, so it is a plain WarpDot GEMV through the shared gemv layer;
// argmax is fused here to avoid a second 131072-element pass over the logits.
cudaError_t RunCosmosLogitsArgmax(cudaStream_t stream,
                                  const gemv::DenseWeight &head,
                                  const __half *x, float *d_logits,
                                  int32_t *d_argmax);

// ── Persistent KV cache ───────────────────────────────────────────────────

struct CosmosKvCache {
    __half *d_k = nullptr;  // [num_layers][max_total][KvSize]
    __half *d_v = nullptr;
    int32_t last_tok = -1;
    int kv_rows = 0;
    int max_total = 0;
    int64_t cache_bytes = 0;

    bool allocated() const { return d_k != nullptr; }
    std::uint64_t Bytes() const
    {
        return static_cast<std::uint64_t>(cache_bytes);
    }

    cudaError_t Allocate(const CosmosPinnedWeights &pw, int max_total,
                         cudaStream_t stream);
    cudaError_t EnsureCapacity(const CosmosPinnedWeights &pw, int needed,
                               cudaStream_t stream);
    void Free();
};

// ── Generation ────────────────────────────────────────────────────────────

struct CosmosGenOptions {
    int max_gen_tokens = 64;
    bool ignore_eos = false;
    int32_t eos_id = -1;
    // Streaming + cancellation go through the house handle: one `Emit` per
    // decoded token and an `Aborted()` poll BETWEEN steps (never inside a
    // kernel, so a half-published token cannot be torn). Null = neither.
    const GenerationStream *gs = nullptr;
    // The request's own sampler (sample::SamplerFor(req.sampling) at the call
    // site). Greedy by default — the bit-exact class every golden pins — and a
    // positive temperature routes the SAME logits row through it. Null means
    // greedy argmax, which is what a fixture or a selfcheck wants.
    sample::ISampler *sampler = nullptr;
};

struct CosmosGenResult {
    bool ok = false;
    std::string error_msg;
    std::vector<int32_t> tokens;
    int32_t first_token = -1;
    std::vector<float> final_logits;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    std::uint64_t resident_bytes = 0;
    bool eos_terminated = false;
    bool aborted = false;
};

// Greedy generation over the frozen loop. A non-null `kv` selects the
// incremental path (history at kv->kv_rows, prompt appended); nullptr runs a
// fresh prefill with no cache persistence.
cudaError_t RunCosmosGeneration(const CosmosPinnedWeights &pw,
                                CosmosKvCache *kv,
                                const std::vector<int32_t> &prompt,
                                const CosmosGenOptions &opt,
                                CosmosGenResult &out);

} // namespace cosmos
} // namespace lsxcommon

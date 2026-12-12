#pragma once

// ZAYA inference kernels and generation state. Device-safe: no absl
// containers are reachable from this header.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/lsx_kv_cache.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/token_stream.h"
#include "lsxcommon/zaya_moe_load.h"

namespace lsxcommon {
namespace zaya {

struct ZayaDims {
    int layers = 0;
    int hidden = 0;
    int q_size = 0;
    int kv_size = 0;
    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int intermediate = 0;
    int experts = 0;
    int top_k = 1;
    int router_classes = 0;
    int router_hidden = 0;
    int cca_time0 = 2;
    int cca_time1 = 2;
    int conv_kernel = 2;
    int conv_channels = 0;
    int rotary_dim = 0;
    int vocab = 0;
    float rms_eps = 1e-5f;
    float rope_theta = 5000000.0f;
};

inline ZayaDims DimsFromTopology(const ZayaTopology &top)
{
    ZayaDims d;
    d.layers = top.num_layers;
    d.hidden = top.hidden_size;
    d.q_size = top.q_size;
    d.kv_size = top.kv_size;
    d.heads = top.num_attention_heads;
    d.kv_heads = top.num_key_value_heads;
    d.head_dim = top.head_dim;
    d.intermediate = top.intermediate_size;
    d.experts = top.num_experts;
    d.top_k = top.num_experts_per_tok;
    d.router_classes = top.router_classes;
    d.router_hidden = top.router_hidden_size;
    d.cca_time0 = top.cca_time0;
    d.cca_time1 = top.cca_time1;
    d.conv_kernel = top.conv_kernel_size;
    d.conv_channels = top.conv_channels;
    d.rotary_dim = top.rotary_dim;
    d.vocab = top.vocab_size;
    d.rms_eps = static_cast<float>(top.rms_norm_eps);
    d.rope_theta = static_cast<float>(top.rope_theta);
    return d;
}

// Persistent CCA state: last two raw qk frames per layer and the previous
// token's delayed-v projection per layer.
struct ZayaCcaState {
    __nv_bfloat16 *d_qk_history = nullptr;  // [layers][conv_kernel][conv_channels]
    __nv_bfloat16 *d_v_delayed = nullptr;   // [layers][kv_size/2]
    int layers = 0;
    int conv_kernel = 0;
    int conv_channels = 0;
    int v_width = 0;
    std::uint64_t state_bytes = 0;

    bool allocated() const { return d_qk_history != nullptr; }
    cudaError_t Allocate(const ZayaDims &dims, int layer_count,
                         cudaStream_t stream);
    void Reset(cudaStream_t stream);
    void Free();
};

struct ZayaKvCache {
    __nv_bfloat16 *d_k = nullptr;  // addressed through `geo` (pos-major)
    __nv_bfloat16 *d_v = nullptr;
    KvCacheGeometry geo;
    int rows = 0;
    std::uint64_t cache_bytes = 0;

    int max_total() const { return static_cast<int>(geo.capacity); }
    int layers() const { return static_cast<int>(geo.layers); }
    bool allocated() const { return d_k != nullptr; }
    cudaError_t Allocate(const ZayaDims &dims, int layer_count,
                         int max_total_tokens, cudaStream_t stream);
    cudaError_t EnsureCapacity(const ZayaDims &dims, int layer_count,
                               int needed, cudaStream_t stream);
    void Free();
};

// Scratch buffers reused by every forward call. `capacity` is the largest
// sequence the buffers can hold; the convolution scratch carries
// `capacity + conv_kernel` rows so the raw qk history can be prepended without
// a per-layer copy.
struct ZayaWorkspace {
    float *d_residual = nullptr;      // [capacity, hidden]
    __nv_bfloat16 *d_normed = nullptr;   // [capacity, hidden]
    __nv_bfloat16 *d_raw_qk = nullptr;   // [capacity + k, conv_channels]
    __nv_bfloat16 *d_q = nullptr;        // [capacity, q_size]
    __nv_bfloat16 *d_k = nullptr;        // [capacity, kv_size]
    __nv_bfloat16 *d_v = nullptr;        // [capacity, kv_size]
    __nv_bfloat16 *d_attn = nullptr;     // [capacity, q_size]
    __nv_bfloat16 *d_branch = nullptr;   // [capacity, hidden]
    __nv_bfloat16 *d_aux = nullptr;      // [capacity, hidden]
    __nv_bfloat16 *d_conv_a = nullptr;   // [capacity + k, conv_channels]
    __nv_bfloat16 *d_conv_b = nullptr;   // [capacity + k, conv_channels]
    __nv_bfloat16 *d_router_state = nullptr;  // [capacity, router_hidden]
    __nv_bfloat16 *d_router_prev = nullptr;   // [capacity, router_hidden]
    __nv_bfloat16 *d_router_tmp = nullptr;    // [capacity, router_hidden]
    __nv_bfloat16 *d_router_h1 = nullptr;     // [capacity, router_hidden]
    __nv_bfloat16 *d_router_h2 = nullptr;     // [capacity, router_hidden]
    __nv_bfloat16 *d_router_logits = nullptr; // [capacity, router_classes]
    int32_t *d_route_ids = nullptr;           // [capacity]
    float *d_route_w = nullptr;               // [capacity]
    float *d_logits = nullptr;                // [vocab]
    int32_t *d_ids = nullptr;                 // [capacity]
    int32_t *d_pos = nullptr;                 // [capacity]
    __half *d_x_h = nullptr;                  // [capacity, hidden]
    __half *d_gate = nullptr;                 // [capacity, intermediate]
    __half *d_up = nullptr;                   // [capacity, intermediate]
    __half *d_down = nullptr;                 // [capacity, hidden]
    int capacity = 0;
    int conv_pad = 0;
    std::uint64_t bytes = 0;

    void Free();
};

cudaError_t EnsureZayaWorkspace(ZayaWorkspace &ws, const ZayaDims &dims,
                                int seq);

// One request's state: the persistent KV cache, the CCA convolution/delayed-v
// state and the scratch the forward pass reuses. Reset() starts an independent
// prompt; a continued prompt keeps the cache.
struct ZayaSession {
    ZayaKvCache kv;
    ZayaCcaState cca;
    ZayaWorkspace ws;
    int layers = 0;

    bool allocated() const { return kv.allocated() && cca.allocated(); }
    cudaError_t Allocate(const ZayaDims &dims, int layer_count,
                         int max_total_tokens, cudaStream_t stream);
    cudaError_t EnsureCapacity(const ZayaDims &dims, int layer_count,
                               int needed, cudaStream_t stream);
    void Reset(cudaStream_t stream);
    void Free();
    std::uint64_t Bytes() const
    {
        return kv.cache_bytes + cca.state_bytes + ws.bytes;
    }
};

cudaError_t RunZayaInputAffine(cudaStream_t stream,
                               const __nv_bfloat16 *embed,
                               const __nv_bfloat16 *scale,
                               const __nv_bfloat16 *bias,
                               const int32_t *ids, float *out, int seq,
                               const ZayaDims &dims);

// int8-w8a16 variant: one row per token gathered from an I8 table, scaled by
// that row's F32 scale, then the same BF16 affine rounding points as above.
cudaError_t RunZayaInputAffineInt8(cudaStream_t stream,
                                   const gemv::DenseWeight &embed,
                                   const __nv_bfloat16 *scale,
                                   const __nv_bfloat16 *bias,
                                   const int32_t *ids, float *out, int seq,
                                   const ZayaDims &dims);
cudaError_t RunZayaRmsNorm(cudaStream_t stream, const float *x,
                           const __nv_bfloat16 *w, __nv_bfloat16 *out,
                           int rows, int hidden, float eps);
cudaError_t RunZayaCca(cudaStream_t stream, const ZayaLayerWeights &lw,
                       const __nv_bfloat16 *x, int layer, int seq,
                       const ZayaDims &dims, ZayaCcaState &state,
                       ZayaWorkspace &ws);
cudaError_t RunZayaQkL2NormRope(cudaStream_t stream, __nv_bfloat16 *q,
                                __nv_bfloat16 *k,
                                const __nv_bfloat16 *qk_temp,
                                const int32_t *positions, int seq,
                                const ZayaDims &dims);
cudaError_t RunZayaAttention(cudaStream_t stream, const __nv_bfloat16 *q,
                             const __nv_bfloat16 *k,
                             const __nv_bfloat16 *v, __nv_bfloat16 *out,
                             ZayaKvCache &cache, int layer, int seq,
                             int pos_base, const ZayaDims &dims);
cudaError_t RunZayaResidualAffine(
    cudaStream_t stream, const __nv_bfloat16 *branch,
    const float *residual, const __nv_bfloat16 *branch_scale,
    const __nv_bfloat16 *branch_bias, const __nv_bfloat16 *residual_scale,
    const __nv_bfloat16 *residual_bias, float *out, int rows,
    int hidden);
cudaError_t RunZayaRoute(cudaStream_t stream, const ZayaLayerWeights &lw,
                         const __nv_bfloat16 *x,
                         const __nv_bfloat16 *prev_router_state,
                         __nv_bfloat16 *next_router_state,
                         int32_t *selected, float *selected_weight, int seq,
                         const ZayaDims &dims, ZayaWorkspace &ws);
cudaError_t RunZayaExpert(cudaStream_t stream, const ZayaLayerWeights &lw,
                          const __nv_bfloat16 *x, const int32_t *selected,
                          const float *selected_weight, __nv_bfloat16 *out,
                          int seq, const ZayaDims &dims, ZayaWorkspace &ws);

struct ZayaForwardOutput {
    float *logits = nullptr;  // [vocab], last position only
    // Ingestion-probe capture (diagnostics only, never set by generation): when
    // `layer_trace` is non-null, the FP32 residual stream after layer l is copied
    // to layer_trace + l*seq*hidden for every l < trace_layers.
    float *layer_trace = nullptr;
    int trace_layers = 0;
};

cudaError_t RunZayaForward(cudaStream_t stream,
                           const ZayaPinnedWeights &pw,
                           const int32_t *ids, int seq, int pos_base,
                           ZayaSession &session, ZayaWorkspace &ws,
                           const ZayaForwardOutput &out);

struct ZayaGenerationResult {
    bool ok = false;
    std::string error_msg;
    std::vector<int32_t> tokens;
    int32_t first_token = -1;
    std::vector<float> final_logits;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    std::uint64_t resident_bytes = 0;
    bool eos_terminated = false;
};

cudaError_t RunZayaGeneration(
    cudaStream_t stream, const ZayaPinnedWeights &pw,
    const std::vector<int32_t> &prompt, int max_new,
    const std::vector<int32_t> &eos_ids, ZayaSession &session,
    ZayaGenerationResult &out,
    lsxcommon::sample::ISampler &sampler =
        lsxcommon::sample::DefaultSampler(),
    const lsxcommon::GenerationStream *gs = nullptr);

} // namespace zaya
} // namespace lsxcommon

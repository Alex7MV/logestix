#include "lsxcommon/nemotron_dense_inference.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include <absl/strings/str_cat.h>

#include "lsxcommon/log.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_weight_gemm.h"
#include "lsxcommon/sampling.h"

#include "lsx_kernels_common.cuh"
#include "lsx_kernels_math.cuh"

namespace lsxcommon {
namespace nemotron_decision {

namespace {

constexpr int kThreads = 128;

// ── RMSNorm (reference rounding: float32 variance -> round to FP16 -> gain) ──
__global__ void nd_rms_norm_kernel(__half *__restrict__ out,
                                   const __half *__restrict__ x,
                                   const __half *__restrict__ w, int hidden,
                                   float eps)
{
    const int row = blockIdx.x;
    const __half *xr = x + static_cast<size_t>(row) * hidden;
    __half *orow = out + static_cast<size_t>(row) * hidden;
    extern __shared__ float sh[];
    float sumsq = 0.f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = __half2float(xr[i]);
        sumsq = __fadd_rn(sumsq, __fmul_rn(v, v));
    }
    sh[threadIdx.x] = sumsq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            sh[threadIdx.x] = __fadd_rn(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(__fadd_rn(
                              __fdiv_rn(sh[0], static_cast<float>(hidden)), eps));
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = __fmul_rn(__half2float(xr[i]), inv);
        // Reference: hidden_states.to(input_dtype) THEN weight * value.
        const __half normed = __float2half_rn(v);
        orow[i] = __float2half_rn(__fmul_rn(__half2float(normed),
                                            __half2float(w[i])));
    }
}

// ── YaRN RoPE + llama_4 query scale ────────────────────────────────────────
__global__ void nd_rope_scale_kernel(__half *__restrict__ q,
                                     __half *__restrict__ k,
                                     const int32_t *__restrict__ pos,
                                     int seq, int nh, int nkv, int hd,
                                     const float *__restrict__ inv_freq,
                                     double llama_beta, int orig_max)
{
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int half = hd / 2;
    const int i = threadIdx.x;
    if (t >= seq || i >= half) return;

    const float freq = inv_freq[i];
    const float angle = __fmul_rn(static_cast<float>(pos[t]), freq);
    // cos/sin computed fp32 and rounded to the body dtype before use.
    const float c = __half2float(__float2half_rn(cosf(angle)));
    const float s = __half2float(__float2half_rn(sinf(angle)));
    const int64_t p = static_cast<int64_t>(pos[t]);
    const float scale_f =
        1.0f + static_cast<float>(llama_beta) *
                   logf(1.0f + floorf(static_cast<float>(p) /
                                      static_cast<float>(orig_max)));
    const float qscale = __half2float(__float2half_rn(scale_f));

    if (h < nh) {
        const int64_t base =
            (static_cast<int64_t>(t) * nh + h) * hd;
        const float x1 = __half2float(q[base + i]);
        const float x2 = __half2float(q[base + i + half]);
        const float o1 = __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s));
        const float o2 = __fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s));
        q[base + i] = __float2half_rn(__fmul_rn(__half2float(
                                           __float2half_rn(o1)),
                                       qscale));
        q[base + i + half] =
            __float2half_rn(__fmul_rn(__half2float(__float2half_rn(o2)),
                                      qscale));
    } else {
        const int64_t base =
            (static_cast<int64_t>(t) * nkv + (h - nh)) * hd;
        const float x1 = __half2float(k[base + i]);
        const float x2 = __half2float(k[base + i + half]);
        const float o1 = __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s));
        const float o2 = __fadd_rn(__fmul_rn(x2, c), __fmul_rn(x1, s));
        k[base + i] = __float2half_rn(o1);
        k[base + i + half] = __float2half_rn(o2);
    }
}

// ── Bidirectional masked GQA attention ─────────────────────────────────────
// One block per (query row, query head). Deterministic online softmax over
// ascending key order; block reductions through shared memory only.
__global__ void nd_attention_kernel(const __half *__restrict__ q,
                                    const __half *__restrict__ k,
                                    const __half *__restrict__ v,
                                    __half *__restrict__ out, int seq, int nh,
                                    int nkv, int hd, float scale,
                                    int state_length, const int32_t *marks,
                                    int num_marks, int layout_mode)
{
    const int t = blockIdx.x / nh;
    const int h = blockIdx.x % nh;
    if (t >= seq) return;
    const int group = nh / nkv;
    const int kvh = h / group;
    const int tid = threadIdx.x;

    extern __shared__ float smem[];
    float *q_s = smem;              // [hd]
    float *o_s = smem + hd;         // [hd]
    float *sc = smem + 2 * hd;      // [blockDim]
    float *rd = sc + blockDim.x;    // [blockDim]

    const __half *qrow = q + (static_cast<int64_t>(t) * nh + h) * hd;
    for (int d = tid; d < hd; d += blockDim.x)
        q_s[d] = __half2float(qrow[d]);
    for (int d = tid; d < hd; d += blockDim.x) o_s[d] = 0.f;
    __syncthreads();

    // Allowed key ranges in ascending order (at most two disjoint ranges).
    int range_b[2] = {0, 0};
    int range_e[2] = {0, 0};
    int n_ranges = 0;
    if (layout_mode == 0 || state_length <= 0 || num_marks <= 0) {
        range_b[0] = 0;
        range_e[0] = seq;
        n_ranges = 1;
    } else if (t < state_length) {
        range_b[0] = 0;
        range_e[0] = layout_mode == 2 ? seq : state_length;
        n_ranges = 1;
    } else {
        int b = 0;
        while (b < num_marks && t >= marks[b]) ++b;
        if (b >= num_marks) return;
        const int qb = (b == 0) ? state_length : marks[b - 1];
        const int qe = marks[b];
        range_b[0] = 0;
        range_e[0] = state_length;
        range_b[1] = qb;
        range_e[1] = qe;
        n_ranges = 2;
    }

    float m = -CUDART_INF_F;
    float l = 0.f;
    for (int ri = 0; ri < n_ranges; ++ri) {
        const int begin = range_b[ri];
        const int end = range_e[ri];
        for (int start = begin; start < end; start += blockDim.x) {
            const int cnt = min(static_cast<int>(blockDim.x), end - start);
            float score = -CUDART_INF_F;
            if (tid < cnt) {
                const __half *krow =
                    k + (static_cast<int64_t>(start + tid) * nkv + kvh) * hd;
                float dot = 0.f;
                for (int d = 0; d < hd; ++d)
                    dot = __fmaf_rn(q_s[d], __half2float(krow[d]), dot);
                score = __fmul_rn(dot, scale);
            }
            sc[tid] = score;
            __syncthreads();
            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s && sc[tid] < sc[tid + s])
                    sc[tid] = sc[tid + s];
                __syncthreads();
            }
            const float m_new = sc[0];
            __syncthreads();
            const float e =
                (tid < cnt) ? __expf(__fsub_rn(score, m_new)) : 0.f;
            sc[tid] = e;
            rd[tid] = e;
            __syncthreads();
            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s)
                    rd[tid] = __fadd_rn(rd[tid], rd[tid + s]);
                __syncthreads();
            }
            const float l_new = rd[0];
            __syncthreads();
            const float rescale =
                (m == -CUDART_INF_F) ? 0.f : __expf(__fsub_rn(m, m_new));
            for (int d = tid; d < hd; d += blockDim.x) {
                float acc = __fmul_rn(o_s[d], rescale);
                for (int j = 0; j < cnt; ++j) {
                    const __half *vrow =
                        v + (static_cast<int64_t>(start + j) * nkv + kvh) *
                                hd;
                    acc = __fmaf_rn(sc[j], __half2float(vrow[d]), acc);
                }
                o_s[d] = acc;
            }
            m = m_new;
            l = __fmaf_rn(l, rescale, l_new);
            __syncthreads();
        }
    }

    const float inv = (l > 0.f) ? __frcp_rn(l) : 0.f;
    __half *orow = out + (static_cast<int64_t>(t) * nh + h) * hd;
    for (int d = tid; d < hd; d += blockDim.x)
        orow[d] = __float2half_rn(__fmul_rn(o_s[d], inv));
}

__global__ void nd_swiglu_kernel(const __half *__restrict__ gate,
                                 const __half *__restrict__ up,
                                 __half *__restrict__ out, int64_t n)
{
    const int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = __half2float(gate[i]);
    const float u = __half2float(up[i]);
    const float s = __fdiv_rn(g, __fadd_rn(1.0f, __expf(-g)));
    out[i] = __float2half_rn(__fmul_rn(s, u));
}

__global__ void nd_gather_rows_kernel(const __half *__restrict__ src,
                                      __half *__restrict__ dst,
                                      const int32_t *__restrict__ rows,
                                      int n_rows, int hidden)
{
    const int64_t total = static_cast<int64_t>(n_rows) * hidden;
    const int64_t i =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int r = static_cast<int>(i / hidden);
    const int j = static_cast<int>(i - static_cast<int64_t>(r) * hidden);
    const int64_t src_row = static_cast<int64_t>(rows[r]) - 1;
    dst[i] = src[src_row * hidden + j];
}

// Device workspace with RAII teardown (CUDA errors are sticky; every error
// path still frees).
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
    __half *hidden_marks = nullptr;
    int32_t *ids = nullptr;
    int32_t *pos = nullptr;
    int32_t *marks = nullptr;
    float *inv_freq = nullptr;
    float *logits = nullptr;
    void *logits_host = nullptr;
    int32_t *marks_host = nullptr;

    int max_seq = 0;
    int n_marks = 0;

    cudaError_t Alloc(const NemotronDecisionTopology &top, int seq,
                      int n_marks_)
    {
        max_seq = seq;
        n_marks = n_marks_;
        const int H = top.hidden_size;
        const int I = top.intermediate_size;
        const int V = top.vocab_size;
        const int NH = top.num_attention_heads;
        const int NKV = top.num_key_value_heads;
        const int HD = top.head_dim;
        const int64_t S = seq;
        const int64_t M = n_marks_;

        auto alloc = [](void **p, int64_t bytes) -> cudaError_t {
            if (bytes <= 0) return cudaErrorInvalidValue;
            return cudaMalloc(p, static_cast<size_t>(bytes));
        };
        cudaError_t e = cudaSuccess;
#define ND_ALLOC(ptr, bytes)                                        \
    if ((e = alloc(reinterpret_cast<void **>(&(ptr)), (bytes))) != \
        cudaSuccess)                                                \
        return e;
        ND_ALLOC(x, S * H * 2);
        ND_ALLOC(norm, S * H * 2);
        ND_ALLOC(q, S * NH * HD * 2);
        ND_ALLOC(k, S * NKV * HD * 2);
        ND_ALLOC(v, S * NKV * HD * 2);
        ND_ALLOC(attn, S * NH * HD * 2);
        ND_ALLOC(proj, S * H * 2);
        ND_ALLOC(gate, S * I * 2);
        ND_ALLOC(up, S * I * 2);
        ND_ALLOC(act, S * I * 2);
        ND_ALLOC(down, S * H * 2);
        ND_ALLOC(hidden_marks, M * H * 2);
        ND_ALLOC(ids, S * sizeof(int32_t));
        ND_ALLOC(pos, S * sizeof(int32_t));
        ND_ALLOC(marks, M * sizeof(int32_t));
        ND_ALLOC(inv_freq, static_cast<int64_t>(HD / 2) * sizeof(float));
        ND_ALLOC(logits, M * V * sizeof(float));
        if (cudaMallocHost(&logits_host, static_cast<size_t>(M * V * sizeof(float))) !=
            cudaSuccess)
            return cudaErrorMemoryAllocation;
        if (cudaMallocHost(&marks_host, static_cast<size_t>(M * sizeof(int32_t))) !=
            cudaSuccess)
            return cudaErrorMemoryAllocation;
#undef ND_ALLOC
        return cudaSuccess;
    }

    void Free()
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
        cudaFree(hidden_marks);
        cudaFree(ids);
        cudaFree(pos);
        cudaFree(marks);
        cudaFree(inv_freq);
        cudaFree(logits);
        if (logits_host) cudaFreeHost(logits_host);
        if (marks_host) cudaFreeHost(marks_host);
        *this = Workspace{};
    }
};

} // namespace

std::vector<float> ComputeNemotronDecisionInvFreq(double theta, int head_dim,
                                                   double factor,
                                                   int original_max_pos,
                                                   double beta_fast,
                                                   double beta_slow)
{
    const int dim = head_dim;
    const double base = theta;
    const double log_base = std::log(base);
    auto find_correction_dim = [&](double num_rotations) {
        return (dim * std::log(static_cast<double>(original_max_pos) /
                               (num_rotations * 2.0 * M_PI))) /
               (2.0 * log_base);
    };
    auto find_correction_range = [&](double low_rot, double high_rot,
                                     bool truncate) {
        double low = find_correction_dim(low_rot);
        double high = find_correction_dim(high_rot);
        if (truncate) {
            low = std::floor(low);
            high = std::ceil(high);
        }
        return std::make_pair(std::max(low, 0.0),
                              std::min(high, static_cast<double>(dim - 1)));
    };
    auto linear_ramp = [&](double mn, double mx, double v) {
        if (mn == mx) mx += 0.001;
        const double lf = (v - mn) / (mx - mn);
        return std::min(std::max(lf, 0.0), 1.0);
    };

    const auto [low, high] =
        find_correction_range(beta_fast, beta_slow, true);
    const int half = dim / 2;
    std::vector<float> out(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        const double pos_freq =
            std::pow(base, static_cast<double>(2 * i) / static_cast<double>(dim));
        const double inv_extrap = 1.0 / pos_freq;
        const double inv_interp = 1.0 / (factor * pos_freq);
        const double extrap_factor =
            1.0 - linear_ramp(low, high, static_cast<double>(i));
        const double inv =
            inv_interp * (1.0 - extrap_factor) + inv_extrap * extrap_factor;
        out[static_cast<size_t>(i)] = static_cast<float>(inv);
    }
    return out;
}

// ── Kernel wrappers ─────────────────────────────────────────────────────────

cudaError_t RunNemotronDecisionRmsNorm(cudaStream_t stream, __half *out,
                                       const __half *x, const __half *w,
                                       int rows, int hidden, float eps)
{
    if (out == nullptr || x == nullptr || w == nullptr || rows <= 0 ||
        hidden <= 0)
        return cudaErrorInvalidValue;
    const size_t smem = static_cast<size_t>(kThreads) * sizeof(float);
    nd_rms_norm_kernel<<<rows, kThreads, smem, stream>>>(out, x, w, hidden,
                                                         eps);
    return cudaGetLastError();
}

cudaError_t RunNemotronDecisionRopeScale(cudaStream_t stream, __half *q,
                                         __half *k, const int32_t *pos, int seq,
                                         int nh, int nkv, int hd,
                                         const float *inv_freq,
                                         double llama_beta, int orig_max)
{
    if (q == nullptr || k == nullptr || pos == nullptr || inv_freq == nullptr ||
        seq <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 || hd % 2 != 0 ||
        orig_max <= 0)
        return cudaErrorInvalidValue;
    const int half = hd / 2;
    const int threads = ((half + 31) / 32) * 32;
    dim3 grid(seq, nh + nkv);
    nd_rope_scale_kernel<<<grid, threads, 0, stream>>>(
        q, k, pos, seq, nh, nkv, hd, inv_freq, llama_beta, orig_max);
    return cudaGetLastError();
}

cudaError_t RunNemotronDecisionAttention(cudaStream_t stream, const __half *q,
                                         const __half *k, const __half *v,
                                         __half *out, int seq, int nh, int nkv,
                                         int hd, float scale, int state_length,
                                         const int32_t *marks, int num_marks,
                                         int layout_mode)
{
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr ||
        seq <= 0 || nh <= 0 || nkv <= 0 || nh % nkv != 0 || hd <= 0)
        return cudaErrorInvalidValue;
    if (layout_mode != 0) {
        if (state_length <= 0 || marks == nullptr || num_marks <= 0 ||
            state_length >= seq)
            return cudaErrorInvalidValue;
    }
    const size_t smem =
        static_cast<size_t>(2 * hd + 2 * kThreads) * sizeof(float);
    nd_attention_kernel<<<seq * nh, kThreads, smem, stream>>>(
        q, k, v, out, seq, nh, nkv, hd, scale, state_length, marks, num_marks,
        layout_mode);
    return cudaGetLastError();
}

cudaError_t RunNemotronDecisionSwiGLU(cudaStream_t stream,
                                      const __half *gate, const __half *up,
                                      __half *out, int64_t n)
{
    if (gate == nullptr || up == nullptr || out == nullptr || n <= 0)
        return cudaErrorInvalidValue;
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    nd_swiglu_kernel<<<blocks, kThreads, 0, stream>>>(gate, up, out, n);
    return cudaGetLastError();
}

// ── Forward ─────────────────────────────────────────────────────────────────

cudaError_t RunNemotronDecisionForward(
    cudaStream_t stream, const NemotronDecisionPinnedWeights &pw,
    const NemotronDecisionReadInput &read,
    NemotronDecisionForwardResult &result)
{
    const auto t_start = std::chrono::steady_clock::now();
    result = NemotronDecisionForwardResult{};
    const auto &top = pw.top;

    const int S = static_cast<int>(read.input_ids.size());
    const int M = static_cast<int>(read.marks.size());
    if (S <= 0) {
        result.error_msg = "empty read";
        return cudaErrorInvalidValue;
    }
    if (static_cast<int>(read.position_ids.size()) != S) {
        result.error_msg = "position_ids length mismatch";
        return cudaErrorInvalidValue;
    }
    if (M <= 0) {
        result.error_msg = "no readout marks";
        return cudaErrorInvalidValue;
    }
    if (top.num_layers <= 0 ||
        static_cast<int>(pw.layers.size()) < top.num_layers) {
        result.error_msg = "model has no loaded layers";
        return cudaErrorInvalidValue;
    }
    if (pw.d_embed_f16 == nullptr || pw.d_head_f16 == nullptr ||
        pw.d_final_norm == nullptr) {
        result.error_msg = "embed/head/final-norm missing";
        return cudaErrorInvalidValue;
    }
    int last = 0;
    for (int m = 0; m < M; ++m) {
        if (read.marks[m] < 1 || read.marks[m] > S ||
            read.marks[m] <= last) {
            result.error_msg = "marks must be strictly increasing in [1, seq]";
            return cudaErrorInvalidValue;
        }
        last = read.marks[m];
    }

    const int H = top.hidden_size;
    const int I = top.intermediate_size;
    const int V = top.vocab_size;
    const int NH = top.num_attention_heads;
    const int NKV = top.num_key_value_heads;
    const int HD = top.head_dim;

    Workspace ws;
    auto free_on_error = [&](cudaError_t e, const char *stage) {
        ws.Free();
        if (result.error_msg.empty()) result.error_msg = stage;
        return e;
    };
    cudaError_t e = ws.Alloc(top, S, M);
    if (e != cudaSuccess) return free_on_error(e, "workspace alloc");
    result.resident_bytes = pw.resident_bytes;

    // Host-side YaRN inverse frequencies + uploads.
    const std::vector<float> inv_freq = ComputeNemotronDecisionInvFreq(
        top.rope_theta, HD, top.rope_factor,
        top.rope_original_max_position_embeddings, top.rope_beta_fast,
        top.rope_beta_slow);
    if (static_cast<int>(inv_freq.size()) != HD / 2)
        return free_on_error(cudaErrorInvalidValue, "inv_freq size");
    e = cudaMemcpyAsync(ws.inv_freq, inv_freq.data(),
                        inv_freq.size() * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return free_on_error(e, "inv_freq upload");
    e = cudaMemcpyAsync(ws.ids, read.input_ids.data(),
                        static_cast<size_t>(S) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return free_on_error(e, "ids upload");
    e = cudaMemcpyAsync(ws.pos, read.position_ids.data(),
                        static_cast<size_t>(S) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return free_on_error(e, "pos upload");
    e = cudaMemcpyAsync(ws.marks, read.marks.data(),
                        static_cast<size_t>(M) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return free_on_error(e, "marks upload");

    // Embedding gather.
    {
        const int64_t total = static_cast<int64_t>(S) * H;
        const int blocks =
            static_cast<int>((total + kThreads - 1) / kThreads);
        kernels::EmbedGatherKernel<__half>
            <<<blocks, kThreads, 0, stream>>>(pw.d_embed_f16, ws.ids, ws.x, S,
                                              H);
        e = cudaGetLastError();
        if (e != cudaSuccess) return free_on_error(e, "embed gather");
    }

    const float eps = static_cast<float>(top.rms_norm_eps);
    // One projection = base plane plus, when the tree carries it, one residual
    // plane accumulated into the same output. The residual is `w - dequant(
    // base)`, so the two dots reconstruct the weight at ~8 effective bits.
    // Legacy 4-bit-only and int8 trees leave the residual null and skip it.
    auto project = [&](const __half *x,
                       const lsx_nvfp4::LsxNvfp4Weight &base,
                       const lsx_nvfp4::LsxNvfp4Weight &res,
                       const gemv::DenseWeight &dense, __half *y,
                       const WeightGemmShape &shape) -> cudaError_t {
        cudaError_t pe = RunWeightGemm(stream, x, base, dense, y, shape);
        if (pe != cudaSuccess) return pe;
        if (base.d_packed == nullptr || res.d_packed == nullptr)
            return cudaSuccess;
        return lsx_nvfp4::RunLsxNvfp4Gemm(
            stream, x, res.d_packed, res.d_scales, res.global_scale, y,
            shape.seq, shape.k, shape.n, true);
    };
    for (int l = 0; l < top.num_layers; ++l) {
        const auto &lw = pw.layers[static_cast<size_t>(l)];
        if (!lw.loaded) return free_on_error(cudaErrorInvalidValue,
                                             "layer not loaded");

        e = RunNemotronDecisionRmsNorm(stream, ws.norm, ws.x, lw.d_input_norm,
                                       S, H, eps);
        if (e != cudaSuccess) return free_on_error(e, "input norm");

        e = project(ws.norm, lw.q, lw.q_res, lw.q_dense, ws.q,
                    {S, H, NH * HD});
        if (e != cudaSuccess) return free_on_error(e, "q proj");
        e = project(ws.norm, lw.k, lw.k_res, lw.k_dense, ws.k,
                    {S, H, NKV * HD});
        if (e != cudaSuccess) return free_on_error(e, "k proj");
        e = project(ws.norm, lw.v, lw.v_res, lw.v_dense, ws.v,
                    {S, H, NKV * HD});
        if (e != cudaSuccess) return free_on_error(e, "v proj");

        e = RunNemotronDecisionRopeScale(
            stream, ws.q, ws.k, ws.pos, S, NH, NKV, HD, ws.inv_freq,
            top.llama_4_scaling_beta,
            top.rope_original_max_position_embeddings);
        if (e != cudaSuccess) return free_on_error(e, "rope scale");

        e = RunNemotronDecisionAttention(
            stream, ws.q, ws.k, ws.v, ws.attn, S, NH, NKV, HD,
            static_cast<float>(top.attention_scale), read.state_length,
            ws.marks, M, read.layout_mode);
        if (e != cudaSuccess) return free_on_error(e, "attention");

        e = project(ws.attn, lw.o, lw.o_res, lw.o_dense, ws.proj,
                    {S, NH * HD, H});
        if (e != cudaSuccess) return free_on_error(e, "o proj");
        {
            const int64_t total = static_cast<int64_t>(S) * H;
            const int blocks =
                static_cast<int>((total + kThreads - 1) / kThreads);
            kernels::AddInPlaceKernel<__half>
                <<<blocks, kThreads, 0, stream>>>(ws.proj, ws.x, total);
            e = cudaGetLastError();
            if (e != cudaSuccess) return free_on_error(e, "attn residual");
        }

        e = RunNemotronDecisionRmsNorm(stream, ws.norm, ws.x, lw.d_post_norm,
                                       S, H, eps);
        if (e != cudaSuccess) return free_on_error(e, "post norm");

        e = project(ws.norm, lw.gate, lw.gate_res, lw.gate_dense, ws.gate,
                    {S, H, I});
        if (e != cudaSuccess) return free_on_error(e, "gate proj");
        e = project(ws.norm, lw.up, lw.up_res, lw.up_dense, ws.up,
                    {S, H, I});
        if (e != cudaSuccess) return free_on_error(e, "up proj");

        e = RunNemotronDecisionSwiGLU(stream, ws.gate, ws.up, ws.act,
                                      static_cast<int64_t>(S) * I);
        if (e != cudaSuccess) return free_on_error(e, "swiglu");

        e = project(ws.act, lw.down, lw.down_res, lw.down_dense, ws.down,
                    {S, I, H});
        if (e != cudaSuccess) return free_on_error(e, "down proj");
        {
            const int64_t total = static_cast<int64_t>(S) * H;
            const int blocks =
                static_cast<int>((total + kThreads - 1) / kThreads);
            kernels::AddInPlaceKernel<__half>
                <<<blocks, kThreads, 0, stream>>>(ws.down, ws.x, total);
            e = cudaGetLastError();
            if (e != cudaSuccess) return free_on_error(e, "mlp residual");
        }
    }

    e = RunNemotronDecisionRmsNorm(stream, ws.norm, ws.x, pw.d_final_norm, S,
                                   H, eps);
    if (e != cudaSuccess) return free_on_error(e, "final norm");

    // Hidden rows at the marks -> lm_head GEMV (FP16 -> FP32 logits).
    {
        const int64_t total = static_cast<int64_t>(M) * H;
        const int blocks =
            static_cast<int>((total + kThreads - 1) / kThreads);
        nd_gather_rows_kernel<<<blocks, kThreads, 0, stream>>>(
            ws.norm, ws.hidden_marks, ws.marks, M, H);
        e = cudaGetLastError();
        if (e != cudaSuccess) return free_on_error(e, "gather marks");
    }
    e = gemv::RunLxGemmVec(stream, pw.d_head_f16, ws.hidden_marks, M, V, H,
                           gemv::LxDtype::kF16, gemv::LxDtype::kF16, 1.0f,
                           ws.logits, gemv::LxDtype::kF32, 0.0f);
    if (e != cudaSuccess) return free_on_error(e, "lm_head");

    e = cudaMemcpyAsync(ws.logits_host, ws.logits,
                        static_cast<size_t>(M) * V * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
    if (e != cudaSuccess) return free_on_error(e, "logits copy");
    e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return free_on_error(e, "stream sync");

    result.mark_logits.assign(static_cast<size_t>(M),
                              std::vector<float>(static_cast<size_t>(V)));
    const float *src = static_cast<const float *>(ws.logits_host);
    for (int m = 0; m < M; ++m)
        std::memcpy(result.mark_logits[static_cast<size_t>(m)].data(),
                    src + static_cast<int64_t>(m) * V,
                    static_cast<size_t>(V) * sizeof(float));

    result.ok = true;
    result.total_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t_start)
                          .count();
    result.resident_bytes = pw.resident_bytes;
    ws.Free();
    return cudaSuccess;
}

} // namespace nemotron_decision
} // namespace lsxcommon

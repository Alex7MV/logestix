// Ling-3.3-flash generation driver: token-by-token hybrid KDA / sparse
// absorbed-MLA prefill and decode over the neutral NVFP4 GEMV, the neutral
// mmap expert store and the device slot LRU. Sparse cut + indexer only from
// position 2052 (the canonical 2048-token protocol stays dense causal).
#include "lsxcommon/ling_moe_flash_inference.h"

#include "ling_moe_flash_constants.h"

#include "lsxcommon/ling_moe_flash_kernels.h"
#include "lsxcommon/log.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/model_runtime.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace lsxcommon::ling_flash {
namespace {

constexpr int kThreads = 256;

cudaError_t GemmPair(cudaStream_t stream, const __half *x,
                     const lsx_nvfp4::LsxNvfp4Weight &base,
                     const lsx_nvfp4::LsxNvfp4Weight &res, __half *y, int K,
                     int N)
{
    return RunLingFlashDenseProjection(stream, x, base, res, y, K, N);
}

cudaError_t GemvHalf(cudaStream_t stream, const __half *w, const __half *x,
                     __half *y, int K, int N)
{
    return gemv::RunLxGemmVec(stream, w, x, 1, N, K, gemv::LxDtype::kF16,
                              gemv::LxDtype::kF16, 1.0f, y,
                              gemv::LxDtype::kF16, 0.0f);
}

cudaError_t GemvHalfToF32(cudaStream_t stream, const __half *w,
                          const __half *x, float *y, int K, int N)
{
    return gemv::RunLxGemmVec(stream, w, x, 1, N, K, gemv::LxDtype::kF16,
                              gemv::LxDtype::kF16, 1.0f, y,
                              gemv::LxDtype::kF32, 0.0f);
}

// a and out may alias (in-place residual add).
__global__ void add_half_kernel(const __half *a, const __half *__restrict__ b,
                                __half *out, int n)
{
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        out[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
}


// Env-gated layer diagnostics (LSX_LING_FLASH_DUMP) — mirrors the Ling-3.1
// LSX_LING_DUMP facility: prints a hidden-state fingerprint after each
// layer's residual add and the top-5 logits at every step.
bool DumpEnabled()
{
    static const bool on = std::getenv("LSX_LING_FLASH_DUMP") != nullptr;
    return on;
}

void DumpHidden(cudaStream_t stream, const __half *d_x, int hidden, int l,
                const char *tag)
{
    std::vector<__half> hx(static_cast<size_t>(hidden));
    cudaMemcpyAsync(hx.data(), d_x, hx.size() * sizeof(__half),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    double ss = 0.0;
    for (int i = 0; i < hidden; ++i) {
        const double v = __half2float(hx[static_cast<size_t>(i)]);
        ss += v * v;
    }
    lsxcommon::log::info(absl::StrFormat(
        "[ling-3.3-dump] %s l=%d x0=%.6f x1=%.6f x2=%.6f rms=%.6f", tag, l,
        __half2float(hx[0]), __half2float(hx[1]), __half2float(hx[2]),
        std::sqrt(ss / hidden)));
}

bool IsMla(const LingFlashIndex &top, int l)
{
    return std::find(top.mla_layers.begin(), top.mla_layers.end(), l) !=
           top.mla_layers.end();
}

int KdaOrdinal(const LingFlashIndex &top, int l)
{
    int n = 0;
    for (int x : top.kda_layers) {
        if (x == l) return n;
        ++n;
    }
    return -1;
}

int MlaOrdinal(const LingFlashIndex &top, int l)
{
    int n = 0;
    for (int x : top.mla_layers) {
        if (x == l) return n;
        ++n;
    }
    return -1;
}

} // namespace

std::int64_t LingFlashSession::Bytes() const
{
    int64_t b = 0;
    if (d_kv)
        b += static_cast<int64_t>(geom.Elements()) *
             static_cast<int64_t>(sizeof(__half));
    if (d_idx_feat)
        b += geom.layers * capacity * frozen::kIndexFeatureDim *
             static_cast<int64_t>(sizeof(__half));
    if (d_idx_key)
        b += geom.layers * max_blocks * frozen::kIndexHeadDim *
             static_cast<int64_t>(sizeof(__half));
    if (d_kda_state)
        b += static_cast<int64_t>(frozen::kKdaLayerCount) * 64 * 128 * 128 *
             static_cast<int64_t>(sizeof(float));
    if (d_conv_hist)
        b += static_cast<int64_t>(frozen::kKdaLayerCount) *
             (frozen::kConvKernel - 1) * 3 * 8192 * sizeof(__half);
    b += static_cast<int64_t>(gen_tail.capacity()) * 4;
    return b;
}

void LingFlashScratch::Free()
{
    if (arena) cudaFree(arena);
    arena = nullptr;
    arena_bytes = 0;
    if (d_logits) cudaFree(d_logits);
    d_logits = nullptr;
    logits_elems = 0;
    if (d_argmax) cudaFree(d_argmax);
    d_argmax = nullptr;
    if (d_maxv) cudaFree(d_maxv);
    d_maxv = nullptr;
    if (d_slots) cudaFree(d_slots);
    d_slots = nullptr;
    if (h_slots) cudaFreeHost(h_slots);
    h_slots = nullptr;
    if (d_scores) cudaFree(d_scores);
    d_scores = nullptr;
    scores_elems = 0;
    if (d_moe_acc) cudaFree(d_moe_acc);
    d_moe_acc = nullptr;
    if (d_mla_ctx) cudaFree(d_mla_ctx);
    d_mla_ctx = nullptr;
    if (d_idx_w) cudaFree(d_idx_w);
    d_idx_w = nullptr;
    if (d_cos) cudaFree(d_cos);
    d_cos = nullptr;
    if (d_sin) cudaFree(d_sin);
    d_sin = nullptr;
    if (d_idx_scores) cudaFree(d_idx_scores);
    d_idx_scores = nullptr;
    if (d_block_keep) cudaFree(d_block_keep);
    d_block_keep = nullptr;
    block_keep_elems = 0;
    if (d_pos_keep) cudaFree(d_pos_keep);
    d_pos_keep = nullptr;
    pos_keep_elems = 0;
    if (cache_ready) moe::FreeMoEExpertCache(cache);
    cache_ready = false;
}

void LingFlashSession::Free()
{
    if (d_kv) cudaFree(d_kv);
    if (d_idx_feat) cudaFree(d_idx_feat);
    if (d_idx_key) cudaFree(d_idx_key);
    if (d_kda_state) cudaFree(d_kda_state);
    if (d_conv_hist) cudaFree(d_conv_hist);
    d_kv = nullptr;
    d_idx_feat = nullptr;
    d_idx_key = nullptr;
    d_kda_state = nullptr;
    d_conv_hist = nullptr;
    geom = {};
    capacity = 0;
    max_blocks = 0;
    kv_rows = 0;
    last_tok = -1;
    gen_tail.clear();
}

void LingFlashSession::Reset(const LingFlashIndex &top, cudaStream_t stream)
{
    kv_rows = 0;
    last_tok = -1;
    gen_tail.clear();
    const int64_t kd = static_cast<int64_t>(top.heads) * top.head_dim;
    if (d_kda_state)
        cudaMemsetAsync(
            d_kda_state, 0,
            static_cast<size_t>(top.kda_layers.size()) * top.heads *
                top.head_dim * top.head_dim * sizeof(float),
            stream);
    if (d_conv_hist)
        cudaMemsetAsync(
            d_conv_hist, 0,
            static_cast<size_t>(top.kda_layers.size()) *
                (top.conv_kernel - 1) * 3 * kd * sizeof(__half),
            stream);
}

cudaError_t LingFlashSession::EnsureCapacity(const LingFlashIndex &top,
                                             int64_t want,
                                             cudaStream_t stream)
{
    if (want <= capacity && d_kv) return cudaSuccess;
    const int64_t cap = std::max<int64_t>(want, capacity * 2);
    const KvCacheGeometry g = LingFlashKvGeometry(top, cap);
    __half *nk = nullptr;
    __half *nf = nullptr;
    __half *nb = nullptr;
    const int64_t nblocks = cap / top.index_ratio + 2;
    if (cudaMalloc(&nk, static_cast<size_t>(g.Elements()) * sizeof(__half)) !=
        cudaSuccess)
        return cudaGetLastError();
    if (cudaMalloc(&nf, static_cast<size_t>(g.layers) * cap *
                            frozen::kIndexFeatureDim * sizeof(__half)) !=
        cudaSuccess) {
        cudaFree(nk);
        return cudaGetLastError();
    }
    if (cudaMalloc(&nb, static_cast<size_t>(g.layers) * nblocks *
                            frozen::kIndexHeadDim * sizeof(__half)) !=
        cudaSuccess) {
        cudaFree(nk);
        cudaFree(nf);
        return cudaGetLastError();
    }
    const int64_t kd = static_cast<int64_t>(top.heads) * top.head_dim;
    if (!d_kda_state) {
        const size_t bytes = static_cast<size_t>(top.kda_layers.size()) *
                             top.heads * top.head_dim * top.head_dim *
                             sizeof(float);
        if (cudaMalloc(&d_kda_state, bytes) != cudaSuccess) {
            cudaFree(nk);
            cudaFree(nf);
            cudaFree(nb);
            return cudaGetLastError();
        }
        cudaMemsetAsync(d_kda_state, 0, bytes, stream);
    }
    if (!d_conv_hist) {
        const size_t bytes = static_cast<size_t>(top.kda_layers.size()) *
                             (top.conv_kernel - 1) * 3 * kd * sizeof(__half);
        if (cudaMalloc(&d_conv_hist, bytes) != cudaSuccess) {
            cudaFree(nk);
            cudaFree(nf);
            cudaFree(nb);
            return cudaGetLastError();
        }
        cudaMemsetAsync(d_conv_hist, 0, bytes, stream);
    }
    if (d_kv && kv_rows > 0) {
        for (int64_t l = 0; l < g.layers; ++l) {
            const size_t bytes = static_cast<size_t>(kv_rows) *
                                 static_cast<size_t>(g.pos_stride) *
                                 sizeof(__half);
            const cudaError_t ce = cudaMemcpyAsync(
                nk + l * g.LayerStride(), d_kv + l * geom.LayerStride(),
                bytes, cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) {
                cudaFree(nk);
                cudaFree(nf);
                cudaFree(nb);
                return ce;
            }
        }
        // Reposition indexer feature rows and block keys to the new stride.
        for (int64_t l = 0; l < g.layers; ++l) {
            for (int64_t p = 0; p < kv_rows; ++p) {
                const size_t fb = frozen::kIndexFeatureDim * sizeof(__half);
                if (cudaMemcpyAsync(
                        nf + (l * cap + p) * frozen::kIndexFeatureDim,
                        d_idx_feat +
                            (l * capacity + p) * frozen::kIndexFeatureDim,
                        fb, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    cudaFree(nk);
                    cudaFree(nf);
                    cudaFree(nb);
                    return cudaGetLastError();
                }
            }
            const int64_t used_blocks = (kv_rows + top.index_ratio - 1) /
                                        top.index_ratio;
            for (int64_t b = 0; b < used_blocks; ++b) {
                if (cudaMemcpyAsync(
                        nb + (l * nblocks + b) * frozen::kIndexHeadDim,
                        d_idx_key +
                            (l * max_blocks + b) * frozen::kIndexHeadDim,
                        frozen::kIndexHeadDim * sizeof(__half),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    cudaFree(nk);
                    cudaFree(nf);
                    cudaFree(nb);
                    return cudaGetLastError();
                }
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            cudaFree(nk);
            cudaFree(nf);
            cudaFree(nb);
            return cudaGetLastError();
        }
    }
    if (d_kv) cudaFree(d_kv);
    if (d_idx_feat) cudaFree(d_idx_feat);
    if (d_idx_key) cudaFree(d_idx_key);
    d_kv = nk;
    d_idx_feat = nf;
    d_idx_key = nb;
    geom = g;
    capacity = cap;
    max_blocks = nblocks;
    return cudaSuccess;
}

bool LingFlashPrepareExpertCache(LingFlashPinnedWeights &pw,
                                 LingFlashScratch &scratch, std::string &error)
{
    if (scratch.cache_ready) return true;
    if (pw.expert_store.records.empty() ||
        pw.expert_store.records[static_cast<size_t>(pw.top.moe_layers.front())]
                               .empty()) {
        error = "expert store geometry missing";
        return false;
    }
    const int l0 = pw.top.moe_layers.front();
    const auto &rec = pw.expert_store.records[static_cast<size_t>(l0)][0];
    const int64_t slot_bytes = rec.w1_bytes + rec.w2_bytes + rec.w3_bytes +
                               rec.s1_bytes + rec.s2_bytes + rec.s3_bytes;
    if (slot_bytes <= 0) {
        error = "expert slot geometry is empty";
        return false;
    }
    size_t free_bytes = 0, total = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) {
        error = "cudaMemGetInfo failed";
        return false;
    }
    const int64_t reserve = int64_t{2} << 30;
    int slots = static_cast<int>(
        (static_cast<int64_t>(free_bytes) - reserve) / slot_bytes);
    const int total_experts =
        static_cast<int>(pw.top.moe_layers.size()) * pw.top.num_experts;
    const int lo = std::min(64, total_experts);
    slots = std::clamp(slots, lo, total_experts);
    if (const char *env = std::getenv("LSX_LING_FLASH_EXPERT_CACHE_SLOTS")) {
        const long v = std::atol(env);
        if (v > 0) slots = static_cast<int>(v);
    }
    if (!moe::AllocateMoEExpertCache(pw.expert_store, slots, scratch.cache,
                                     error))
        return false;
    scratch.cache_ready = true;
    log::info(absl::StrFormat(
        "[ling-3.3] expert cache: %d slots x %s = %s", slots,
        lsxcommon::FormatBytesHuman(static_cast<uint64_t>(slot_bytes)),
        lsxcommon::FormatBytesHuman(
            static_cast<uint64_t>(scratch.cache.DeviceBytes()))));
    return true;
}

namespace {

struct StepCtx {
    cudaStream_t stream;
    LingFlashPinnedWeights &pw;
    LingFlashSession &session;
    LingFlashScratch &scratch;
    const LingFlashIndex &top;
    int H, KD, NH, HD, QL, KVL, QKN, QKR, VH, QKD, KVD, CONV, E, K, G, TG, I,
        SI, DI, MLACOUNT, eos;
    int IDXR, IDXH, IDXD, IDXTK, IDXB, IDXCUT;
    float lower_bound;
};

bool Step(StepCtx &c, int32_t token, int64_t pos, __half *d_x, __half *sc,
          float *f32, std::string &error)
{
    const LingFlashIndex &top = c.top;
    cudaStream_t stream = c.stream;
    const bool dump = DumpEnabled();
    if (cudaError_t ee =
            RunLingFlashEmbedToken(stream, c.pw.d_embed, token, d_x, c.H);
        ee != cudaSuccess) {
        error = absl::StrCat("embed token=", token, " err=",
                             cudaGetErrorString(ee));
        return false;
    }
    __half *d_normed = sc;
    __half *d_attn = sc + c.H;
    __half *d_post = sc + 2 * c.H;
    __half *d_q = sc + 3 * c.H;            // KD
    __half *d_k = d_q + c.KD;
    __half *d_v = d_k + c.KD;
    __half *d_qc = d_v + c.KD;
    __half *d_kc = d_qc + c.KD;
    __half *d_vc = d_kc + c.KD;
    __half *d_f = d_vc + c.KD;
    __half *d_g = d_f + c.KD;
    __half *d_kout = d_g + c.KD;
    __half *d_qa = d_kout + c.KD;          // QL
    __half *d_qb = d_qa + c.QL;            // NH*QKD
    __half *d_ca = d_qb + c.NH * c.QKD;    // KVL+QKR
    __half *d_cn = d_ca + c.KVL + c.QKR;   // KVL
    __half *d_qsp = d_cn + c.KVL;          // NH*(KVL+QKR)
    __half *d_idxq = d_qsp + c.NH * (c.KVL + c.QKR);  // IDXH*IDXD
    __half *d_iwk = d_idxq + c.IDXH * c.IDXD;         // IDXD
    __half *d_iwkg = d_iwk + c.IDXD;                  // IDXD
    __half *d_mattn = d_iwkg + c.IDXD;                // NH*VH
    __half *d_mgate = d_mattn + c.NH * c.VH;          // NH
    const int maxi = std::max(std::max(c.I, c.SI), c.DI);
    const int yg_elems = std::max(2 * c.I, maxi);
    __half *d_yg = d_mgate + c.NH;
    __half *d_yu = d_yg + yg_elems;
    __half *d_y2 = d_yu + maxi;
    __half *d_shared = d_y2 + c.H;
    float *d_beta = f32;
    float *d_decay = d_beta + c.NH;
    float *d_mla_ctx = d_decay + c.NH * c.HD;  // NH*KVL
    float *d_idx_w = d_mla_ctx + c.NH * c.KVL; // IDXH
    float *d_cos = d_idx_w + c.IDXH;           // QKR/2
    float *d_sin = d_cos + c.QKR / 2;          // QKR/2

    for (int l = 0; l < top.num_layers; ++l) {
        const LingFlashLayerWeights &lw = c.pw.layers[static_cast<size_t>(l)];
        if (RunLingFlashRmsNorm(stream, d_x, lw.d_input_norm, d_normed, 1,
                                c.H, static_cast<float>(top.rms_eps)) !=
            cudaSuccess) {
            error = "input norm";
            return false;
        }
        if (!IsMla(top, l)) {
            const int ord = KdaOrdinal(top, l);
            cudaError_t e = GemmPair(stream, d_normed, lw.kda_q, lw.kda_q_res,
                                     d_q, c.H, c.KD);
            if (e == cudaSuccess)
                e = GemmPair(stream, d_normed, lw.kda_k, lw.kda_k_res, d_k,
                             c.H, c.KD);
            if (e == cudaSuccess)
                e = GemmPair(stream, d_normed, lw.kda_v, lw.kda_v_res, d_v,
                             c.H, c.KD);
            if (e == cudaSuccess)
                e = GemmPair(stream, d_normed, lw.kda_f, lw.kda_f_res, d_f,
                             c.H, c.KD);
            if (e == cudaSuccess)
                e = GemmPair(stream, d_normed, lw.kda_g, lw.kda_g_res, d_g,
                             c.H, c.KD);
            if (e == cudaSuccess)
                e = GemvHalf(stream, lw.d_kda_b, d_normed, d_kout, c.H, c.NH);
            if (e != cudaSuccess) {
                error = "kda projections";
                return false;
            }
            __half *hist = c.session.d_conv_hist +
                           static_cast<int64_t>(ord) * (c.CONV - 1) * 3 * c.KD;
            const int64_t plane = static_cast<int64_t>(c.CONV - 1) * c.KD;
            e = RunLingFlashConvDecodeSilu(stream, hist, d_q, lw.d_conv_q,
                                           d_qc, c.KD, c.CONV, true);
            if (e == cudaSuccess)
                e = RunLingFlashConvDecodeSilu(stream, hist + plane, d_k,
                                               lw.d_conv_k, d_kc, c.KD,
                                               c.CONV, true);
            if (e == cudaSuccess)
                e = RunLingFlashConvDecodeSilu(stream, hist + 2 * plane, d_v,
                                               lw.d_conv_v, d_vc, c.KD,
                                               c.CONV, true);
            if (e == cudaSuccess)
                e = RunLingFlashL2NormQK(
                    stream, d_qc, d_kc, c.NH, c.HD,
                    1.0f / std::sqrt(static_cast<float>(c.HD)));
            if (e == cudaSuccess)
                e = RunLingFlashKdaGating(stream, d_kout, d_f, lw.d_a_log,
                                          lw.d_dt_bias, d_beta, d_decay, c.NH,
                                          c.HD, c.lower_bound);
            if (e == cudaSuccess)
                e = RunLingFlashKdaStep(
                    stream, d_qc, d_kc, d_vc, d_beta, d_decay,
                    c.session.d_kda_state + static_cast<int64_t>(ord) * c.NH *
                                                c.HD * c.HD,
                    d_kout, c.NH, c.HD);
            if (e == cudaSuccess)
                e = RunLingFlashRmsNormGated(stream, d_kout, d_g,
                                             lw.d_kda_o_norm, d_qc, c.NH,
                                             c.HD,
                                             static_cast<float>(top.rms_eps));
            if (e == cudaSuccess)
                e = GemmPair(stream, d_qc, lw.kda_o, lw.kda_o_res, d_attn,
                             c.KD, c.H);
            if (e != cudaSuccess) {
                error = absl::StrCat("kda layer ", l);
                return false;
            }
        } else {
            const int ord = MlaOrdinal(top, l);
            const int64_t total = pos + 1;
            cudaError_t e = GemmPair(stream, d_normed, lw.mla_q_a,
                                     lw.mla_q_a_res, d_qa, c.H, c.QL);
            if (e == cudaSuccess)
                e = RunLingFlashRmsNorm(stream, d_qa, lw.d_q_a_norm, d_qa, 1,
                                        c.QL,
                                        static_cast<float>(top.rms_eps));
            if (e == cudaSuccess)
                e = GemmPair(stream, d_qa, lw.mla_q_b, lw.mla_q_b_res, d_qb,
                             c.QL, c.NH * c.QKD);
            if (e == cudaSuccess)
                e = GemmPair(stream, d_normed, lw.mla_kv_a, lw.mla_kv_a_res,
                             d_ca, c.H, c.KVL + c.QKR);
            if (e == cudaSuccess)
                e = RunLingFlashRmsNorm(stream, d_ca, lw.d_kv_a_norm, d_cn, 1,
                                        c.KVL,
                                        static_cast<float>(top.rms_eps));
            if (e == cudaSuccess)
                e = RunLingFlashRopeInterleaved(
                    stream, d_qb, d_ca + c.KVL, c.NH, c.QKD, c.QKR,
                    static_cast<int>(pos), top.rope_theta);
            if (e == cudaSuccess)
                e = RunLingFlashMlaStoreKey(stream, d_cn, d_ca + c.KVL,
                                            c.session.d_kv, c.session.geom,
                                            ord, pos, c.KVL, c.QKR);
            if (e == cudaSuccess)
                e = RunLingFlashMlaAbsorbQ(stream, d_qb, lw.d_w_kc, d_qsp,
                                           c.NH, c.QKD, c.QKN, c.KVL);
            // ── indexer: features + completed-block pooling ──────────────
            if (e == cudaSuccess)
                e = RunLingFlashRopeCosSin(stream, static_cast<int>(pos),
                                           c.QKR, top.rope_theta, d_cos,
                                           d_sin);
            if (e == cudaSuccess)
                e = GemvHalf(stream, lw.d_idx_wk, d_normed, d_iwk, c.H,
                             c.IDXD);
            if (e == cudaSuccess)
                e = GemvHalf(stream, lw.d_idx_wk_gate, d_normed, d_iwkg, c.H,
                             c.IDXD);
            if (e == cudaSuccess)
                e = GemvHalfToF32(stream, lw.d_idx_weights, d_normed, d_idx_w,
                                  c.H, c.IDXH);
            if (e == cudaSuccess) {
                __half *feat_row =
                    c.session.d_idx_feat +
                    (static_cast<int64_t>(ord) * c.session.capacity + pos) *
                        frozen::kIndexFeatureDim;
                e = RunLingFlashIndexerPackFeatures(stream, d_cos, d_sin, d_iwk,
                                                    d_iwkg, feat_row, c.QKR,
                                                    c.IDXD);
                if (e == cudaSuccess && (pos + 1) % c.IDXR == 0) {
                    const int64_t b = pos / c.IDXR;
                    __half *block_feat =
                        c.session.d_idx_feat +
                        (static_cast<int64_t>(ord) * c.session.capacity +
                         b * c.IDXR) *
                            frozen::kIndexFeatureDim;
                    __half *key_out =
                        c.session.d_idx_key +
                        (static_cast<int64_t>(ord) * c.session.max_blocks + b) *
                            frozen::kIndexHeadDim;
                    e = RunLingFlashIndexerPoolBlock(
                        stream, block_feat, c.IDXR, lw.d_idx_k_norm_w,
                        lw.d_idx_k_norm_b, lw.d_idx_wk_gate_ape, c.QKR, c.IDXD,
                        static_cast<float>(top.index_k_norm_eps), key_out);
                }
            }
            const uint8_t *keep_ptr = nullptr;
            if (e == cudaSuccess && total >= c.IDXCUT) {
                const int n_blocks = static_cast<int>(total / c.IDXR);
                __half *keys = c.session.d_idx_key +
                               static_cast<int64_t>(ord) *
                                   c.session.max_blocks * frozen::kIndexHeadDim;
                e = GemvHalf(stream, lw.d_idx_wq_b, d_qa, d_idxq, c.QL,
                             c.IDXH * c.IDXD);
                if (e == cudaSuccess)
                    e = RunLingFlashRotateLeading(stream, d_idxq, d_cos, d_sin,
                                                  c.IDXH, c.IDXD, c.QKR);
                if (e == cudaSuccess)
                    e = RunLingFlashIndexerScores(stream, d_idxq, keys,
                                                  d_idx_w, c.IDXH, c.IDXD,
                                                  n_blocks,
                                                  c.scratch.d_idx_scores);
                if (e == cudaSuccess)
                    e = RunLingFlashIndexerSelect(stream,
                                                  c.scratch.d_idx_scores,
                                                  n_blocks, c.IDXB,
                                                  c.scratch.d_block_keep);
                if (e == cudaSuccess)
                    e = RunLingFlashIndexerExpandKeep(
                        stream, c.scratch.d_block_keep, n_blocks, c.IDXR,
                        total, c.scratch.d_pos_keep);
                keep_ptr = c.scratch.d_pos_keep;
            }
            if (e == cudaSuccess)
                e = RunLingFlashMlaAttention(
                    stream, d_qsp, c.session.d_kv, c.scratch.d_scores,
                    c.session.geom, ord, total, c.NH, c.KVL + c.QKR, c.KVL,
                    1.0f / std::sqrt(static_cast<float>(c.QKD)), keep_ptr,
                    d_mla_ctx);
            if (e == cudaSuccess)
                e = RunLingFlashMlaVProj(stream, d_mla_ctx, lw.d_w_vc,
                                         d_mattn, c.NH, c.KVL, c.VH);
            if (e == cudaSuccess)
                e = GemvHalf(stream, lw.d_mla_g, d_normed, d_mgate, c.H,
                             c.NH);
            if (e == cudaSuccess)
                e = RunLingFlashMlaOutGate(stream, d_mattn, d_mgate, c.NH,
                                           c.VH);
            if (e == cudaSuccess)
                e = GemmPair(stream, d_mattn, lw.mla_dense, lw.mla_dense_res,
                             d_attn, c.NH * c.VH, c.H);
            if (e != cudaSuccess) {
                error = absl::StrCat("mla layer ", l);
                return false;
            }
        }
        add_half_kernel<<<1, kThreads, 0, stream>>>(d_x, d_attn, d_x, c.H);
        if (cudaGetLastError() != cudaSuccess) {
            error = "residual add";
            return false;
        }
        if (dump && pos == 0) DumpHidden(stream, d_x, c.H, l, "attn");
        if (dump && pos == 0) DumpHidden(stream, d_attn, c.H, l, "attnout");
        if (RunLingFlashRmsNorm(stream, d_x, lw.d_post_norm, d_post, 1, c.H,
                                static_cast<float>(top.rms_eps)) !=
            cudaSuccess) {
            error = "post norm";
            return false;
        }
        if (lw.is_moe) {
            cudaMemsetAsync(c.scratch.d_slots, 0,
                            sizeof(moe::MoERoutedSlot) * c.K, stream);
            cudaError_t e = RunLingFlashRouterTopK(
                stream, reinterpret_cast<const uint8_t *>(lw.d_router),
                lw.d_router_bias, d_post, c.E, c.K, c.G, c.TG, c.H,
                static_cast<float>(top.routed_scale), c.scratch.d_slots);
            if (e != cudaSuccess) {
                error = absl::StrCat("router layer ", l);
                return false;
            }
            cudaMemcpyAsync(c.scratch.h_slots, c.scratch.d_slots,
                            sizeof(moe::MoERoutedSlot) * c.K,
                            cudaMemcpyDeviceToHost, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                error = "router readback";
                return false;
            }
            e = GemmPair(stream, d_post, lw.shared_gate, lw.shared_gate_res,
                         d_yg, c.H, c.SI);
            if (e == cudaSuccess)
                e = GemmPair(stream, d_post, lw.shared_up, lw.shared_up_res,
                             d_yu, c.H, c.SI);
            if (e == cudaSuccess)
                e = RunLingFlashSwiGLU(stream, d_yg, d_yu, d_yg, c.SI,
                                       lw.shared_swiglu_limit);
            if (e == cudaSuccess)
                e = GemmPair(stream, d_yg, lw.shared_down,
                             lw.shared_down_res, d_shared, c.SI, c.H);
            if (e != cudaSuccess) {
                error = absl::StrCat("shared expert layer ", l);
                return false;
            }
            cudaMemsetAsync(c.scratch.d_moe_acc, 0,
                            static_cast<size_t>(c.H) * sizeof(float), stream);
            e = moe::RunMoERoutedFFN(
                stream, c.pw.expert_store, c.scratch.cache, l,
                c.scratch.h_slots, c.K, d_post, c.H, c.I, c.scratch.d_moe_acc,
                d_yg, d_yu, d_y2, error, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, lw.expert_swiglu_limit);
            if (e != cudaSuccess) {
                if (error.empty())
                    error = absl::StrCat("routed expert layer ", l);
                return false;
            }
            if (RunLingFlashAddRoutedShared(stream, d_x, d_shared,
                                            c.scratch.d_moe_acc, d_x,
                                            c.H) != cudaSuccess) {
                error = absl::StrCat("combine layer ", l);
                return false;
            }
        } else {
            cudaError_t e = GemmPair(stream, d_post, lw.dense_gate,
                                     lw.dense_gate_res, d_yg, c.H, c.DI);
            if (e == cudaSuccess)
                e = GemmPair(stream, d_post, lw.dense_up, lw.dense_up_res,
                             d_yu, c.H, c.DI);
            if (e == cudaSuccess)
                e = RunLingFlashSwiGLU(stream, d_yg, d_yu, d_yg, c.DI);
            if (e == cudaSuccess)
                e = GemmPair(stream, d_yg, lw.dense_down, lw.dense_down_res,
                             d_attn, c.DI, c.H);
            if (e != cudaSuccess) {
                error = absl::StrCat("dense mlp layer ", l);
                return false;
            }
            add_half_kernel<<<1, kThreads, 0, stream>>>(d_x, d_attn, d_x, c.H);
            if (cudaGetLastError() != cudaSuccess) {
                error = absl::StrCat("dense combine layer ", l);
                return false;
            }
        }
    }
    (void)pos;
    return true;
}

} // namespace

gpu::InferenceResult RunLingFlashInference(
    const std::string &model_path, const std::vector<int32_t> &input_ids,
    int max_gen_tokens, const std::vector<int32_t> &eos_ids,
    LingFlashPinnedWeights &pw, LingFlashSession &session,
    LingFlashScratch &scratch, sample::ISampler &sampler, cudaStream_t stream,
    bool ignore_eos, const GenerationStream *gs)
{
    gpu::InferenceResult out;
    out.num_layers = pw.top.num_layers;
    (void)model_path;
    (void)cudaGetLastError();

    const LingFlashIndex &top = pw.top;
    const int H = top.hidden;
    const int V = top.vocab;
    const int KD = top.heads * top.head_dim;
    const int QKD = top.qk_nope + top.qk_rope;
    const int KVD = top.heads * (top.qk_nope + top.v_head);
    const int I = top.moe_intermediate;
    const int SI = top.shared_intermediate;
    const int DI = top.dense_intermediate;
    const float eps = static_cast<float>(top.rms_eps);
    const int IDXR = top.index_ratio;
    const int IDXH = top.index_heads;
    const int IDXD = top.index_head_dim;
    const int IDXTK = top.index_topk;
    const int IDXB = IDXTK / IDXR;

    if (H <= 0 || V <= 0 || top.num_layers <= 0 || top.num_experts <= 0 ||
        input_ids.empty() || max_gen_tokens <= 0 || IDXR <= 1 || IDXH <= 0 ||
        IDXD <= 0 || IDXB <= 0) {
        out.error_msg = "invalid ling-3.3 topology or request";
        return out;
    }
    std::string error;
    if (!LingFlashPrepareExpertCache(pw, scratch, error)) {
        out.error_msg = error;
        return out;
    }

    const qwen::SessionDecision decision = qwen::DecideSession(
        session.allocated(), session.last_tok, session.gen_tail, input_ids);
    const std::vector<int32_t> prefill = decision.gen_input;
    if (!decision.is_continuation) session.Reset(top, stream);

    const int prompt_steps = static_cast<int>(prefill.size());
    const int64_t need_cap = session.kv_rows + prompt_steps + max_gen_tokens + 8;
    if (cudaError_t ce = session.EnsureCapacity(top, need_cap, stream);
        ce != cudaSuccess) {
        out.error_msg = absl::StrCat("kv/state alloc failed: ",
                                     cudaGetErrorString(ce));
        return out;
    }

    const size_t maxi = static_cast<size_t>(std::max(std::max(I, SI), DI));
    const size_t key_dim = static_cast<size_t>(top.kv_lora + top.qk_rope);
    const size_t sc_halves =
        3 * static_cast<size_t>(H) + 9 * static_cast<size_t>(KD) +
        static_cast<size_t>(top.q_lora) + static_cast<size_t>(top.heads) * QKD +
        static_cast<size_t>(top.kv_lora + top.qk_rope) +
        static_cast<size_t>(top.kv_lora) +
        static_cast<size_t>(top.heads) * key_dim +
        static_cast<size_t>(IDXH) * IDXD + 2 * static_cast<size_t>(IDXD) +
        static_cast<size_t>(top.heads) * top.v_head + top.heads +
        static_cast<size_t>(std::max(2 * I, static_cast<int>(maxi))) + maxi +
        2 * static_cast<size_t>(H);
    const size_t halves = static_cast<size_t>(H) + sc_halves;
    const size_t arena_need = halves * sizeof(__half);
    const size_t f32_need =
        (static_cast<size_t>(top.heads) * (1 + top.head_dim) +
         static_cast<size_t>(top.heads) * top.kv_lora + IDXH +
         2 * static_cast<size_t>(top.qk_rope / 2)) *
        sizeof(float);
    if (!scratch.arena || scratch.arena_bytes < arena_need + f32_need) {
        if (scratch.arena) cudaFree(scratch.arena);
        scratch.arena = nullptr;
        if (cudaMalloc(&scratch.arena, arena_need + f32_need) != cudaSuccess) {
            out.error_msg = "scratch alloc failed";
            return out;
        }
        scratch.arena_bytes = arena_need + f32_need;
    }
    if (!scratch.d_argmax) {
        cudaMalloc(&scratch.d_argmax, sizeof(int32_t));
        cudaMalloc(&scratch.d_maxv, sizeof(float));
        cudaMalloc(&scratch.d_slots,
                   sizeof(moe::MoERoutedSlot) * static_cast<size_t>(top.top_k));
        cudaMallocHost(&scratch.h_slots,
                       sizeof(moe::MoERoutedSlot) * top.top_k);
    }
    if (!scratch.d_moe_acc &&
        cudaMalloc(&scratch.d_moe_acc,
                   static_cast<size_t>(H) * sizeof(float)) != cudaSuccess) {
        out.error_msg = "moe accumulator alloc failed";
        return out;
    }
    // One score row per (MLA layer, head): the attention kernel addresses
    // scores + ordinal * heads * capacity for each sparse-MLA layer.
    const int64_t need_scores =
        static_cast<int64_t>(top.mla_layers.size()) * top.heads *
        session.capacity;
    if (scratch.scores_elems < need_scores) {
        if (scratch.d_scores) cudaFree(scratch.d_scores);
        scratch.d_scores = nullptr;
        if (cudaMalloc(&scratch.d_scores,
                       static_cast<size_t>(need_scores) * sizeof(float)) !=
            cudaSuccess) {
            out.error_msg = "attention score scratch alloc failed";
            return out;
        }
        scratch.scores_elems = need_scores;
    }
    if (!scratch.d_mla_ctx &&
        cudaMalloc(&scratch.d_mla_ctx,
                   static_cast<size_t>(top.heads) * top.kv_lora *
                       sizeof(float)) != cudaSuccess) {
        out.error_msg = "mla context alloc failed";
        return out;
    }
    if (!scratch.d_idx_w &&
        cudaMalloc(&scratch.d_idx_w,
                   static_cast<size_t>(IDXH) * sizeof(float)) != cudaSuccess) {
        out.error_msg = "indexer weight scratch alloc failed";
        return out;
    }
    if (!scratch.d_cos &&
        (cudaMalloc(&scratch.d_cos,
                    static_cast<size_t>(top.qk_rope / 2) * sizeof(float)) !=
             cudaSuccess ||
         cudaMalloc(&scratch.d_sin,
                    static_cast<size_t>(top.qk_rope / 2) * sizeof(float)) !=
             cudaSuccess)) {
        out.error_msg = "rope table scratch alloc failed";
        return out;
    }
    const int64_t max_blocks = session.max_blocks;
    if (scratch.block_keep_elems < max_blocks) {
        if (scratch.d_idx_scores) cudaFree(scratch.d_idx_scores);
        scratch.d_idx_scores = nullptr;
        if (scratch.d_block_keep) cudaFree(scratch.d_block_keep);
        scratch.d_block_keep = nullptr;
        scratch.block_keep_elems = 0;
        if (cudaMalloc(&scratch.d_idx_scores,
                       static_cast<size_t>(max_blocks) * sizeof(float)) !=
                cudaSuccess ||
            cudaMalloc(&scratch.d_block_keep,
                       static_cast<size_t>(max_blocks)) != cudaSuccess) {
            out.error_msg = "indexer select scratch alloc failed";
            return out;
        }
        scratch.block_keep_elems = max_blocks;
    }
    if (scratch.pos_keep_elems < session.capacity) {
        if (scratch.d_pos_keep) cudaFree(scratch.d_pos_keep);
        scratch.d_pos_keep = nullptr;
        scratch.pos_keep_elems = 0;
        if (cudaMalloc(&scratch.d_pos_keep,
                       static_cast<size_t>(session.capacity)) != cudaSuccess) {
            out.error_msg = "indexer keep scratch alloc failed";
            return out;
        }
        scratch.pos_keep_elems = session.capacity;
    }
    if (scratch.logits_elems < V) {
        if (scratch.d_logits) cudaFree(scratch.d_logits);
        scratch.d_logits = nullptr;
        if (cudaMalloc(&scratch.d_logits,
                       static_cast<size_t>(V) * sizeof(float)) != cudaSuccess) {
            out.error_msg = "logits alloc failed";
            return out;
        }
        scratch.logits_elems = V;
    }

    cudaMemsetAsync(scratch.arena, 0, scratch.arena_bytes, stream);
    __half *d_x = static_cast<__half *>(scratch.arena);
    __half *sc = d_x + H;
    float *f32 = reinterpret_cast<float *>(
        static_cast<uint8_t *>(scratch.arena) + arena_need);

    StepCtx ctx{stream,
                pw,
                session,
                scratch,
                top,
                H,
                KD,
                top.heads,
                top.head_dim,
                top.q_lora,
                top.kv_lora,
                top.qk_nope,
                top.qk_rope,
                top.v_head,
                QKD,
                KVD,
                top.conv_kernel,
                top.num_experts,
                top.top_k,
                top.n_group,
                top.topk_group,
                I,
                SI,
                DI,
                static_cast<int>(top.mla_layers.size()),
                top.eos_token_id,
                IDXR,
                IDXH,
                IDXD,
                IDXTK,
                IDXB,
                (IDXB + 1) * IDXR,
                static_cast<float>(top.kda_lower_bound)};

    cudaEvent_t t_start = nullptr, t_ttft = nullptr, t_stop = nullptr,
                tok_ready = nullptr;
    cudaEventCreate(&t_start);
    cudaEventCreate(&t_ttft);
    cudaEventCreate(&t_stop);
    cudaEventCreateWithFlags(&tok_ready, cudaEventDisableTiming);
    cudaEventRecord(t_start, stream);

    std::vector<int32_t> tokens;
    tokens.reserve(static_cast<size_t>(max_gen_tokens));
    float first_maxv = 0.0f;
    bool eos_terminated = false;
    int generated = 0;

    auto cleanup = [&]() {
        if (t_start) cudaEventDestroy(t_start);
        if (t_ttft) cudaEventDestroy(t_ttft);
        if (t_stop) cudaEventDestroy(t_stop);
        if (tok_ready) cudaEventDestroy(tok_ready);
    };

    int32_t cur = prefill[0];
    for (int step = 0;; ++step) {
        const int64_t pos = session.kv_rows;
        if (!Step(ctx, cur, pos, d_x, sc, f32, error)) {
            out.error_msg = absl::StrCat(error, " @pos=", pos);
            cleanup();
            return out;
        }
        if (RunLingFlashRmsNorm(stream, d_x, pw.d_final_norm, sc, 1, H, eps) !=
            cudaSuccess) {
            out.error_msg = "final norm";
            cleanup();
            return out;
        }
        if (gemv::RunLxGemmVec(stream, pw.d_head, sc, 1, V, H,
                               gemv::LxDtype::kF16, gemv::LxDtype::kF16, 1.0f,
                               scratch.d_logits, gemv::LxDtype::kF32, 0.0f) !=
            cudaSuccess) {
            out.error_msg = "head";
            cleanup();
            return out;
        }
        if (DumpEnabled() && step == 0) {
            std::vector<float> hl(static_cast<size_t>(V));
            cudaMemcpyAsync(hl.data(), scratch.d_logits,
                            hl.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            std::vector<int> top(5, -1);
            std::vector<float> tv(5, -1e30f);
            for (int i = 0; i < V; ++i) {
                const float v = hl[static_cast<size_t>(i)];
                for (int k = 0; k < 5; ++k)
                    if (v > tv[static_cast<size_t>(k)]) {
                        for (int j = 4; j > k; --j) {
                            tv[static_cast<size_t>(j)] =
                                tv[static_cast<size_t>(j - 1)];
                            top[static_cast<size_t>(j)] =
                                top[static_cast<size_t>(j - 1)];
                        }
                        tv[static_cast<size_t>(k)] = v;
                        top[static_cast<size_t>(k)] = i;
                        break;
                    }
            }
            lsxcommon::log::info(absl::StrFormat(
                "[ling-3.3-dump] top5 %d:%.4f %d:%.4f %d:%.4f %d:%.4f "
                "%d:%.4f",
                top[0], tv[0], top[1], tv[1], top[2], tv[2], top[3], tv[3],
                top[4], tv[4]));
        }
        session.kv_rows += 1;

        if (step < prompt_steps - 1) {
            cur = prefill[static_cast<size_t>(step) + 1];
            continue;
        }
        if (gs && gs->Aborted()) break;

        cudaError_t e = sampler.Sample(stream, scratch.d_logits, V,
                                       sample::LogitType::kF32,
                                       scratch.d_argmax, scratch.d_maxv);
        if (e != cudaSuccess) {
            out.error_msg = "sampler";
            cleanup();
            return out;
        }
        int32_t tok = -1;
        float maxv = 0.0f;
        cudaMemcpyAsync(&tok, scratch.d_argmax, sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&maxv, scratch.d_maxv, sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(tok_ready, stream);
        cudaEventSynchronize(tok_ready);
        if (generated == 0) {
            first_maxv = maxv;
            cudaEventRecord(t_ttft, stream);
        }
        tokens.push_back(tok);
        if (gs) {
            gs->Emit(static_cast<std::uint32_t>(tok),
                     static_cast<std::uint32_t>(generated), maxv);
            if (gs->Aborted()) break;
        }
        ++generated;
        if (!ignore_eos) {
            bool stop = false;
            for (int32_t id : eos_ids)
                if (tok == id) stop = true;
            if (tok == top.eos_token_id) stop = true;
            if (stop) {
                eos_terminated = true;
                break;
            }
        }
        if (generated >= max_gen_tokens) break;
        cur = tok;
    }

    if (!tokens.empty()) session.last_tok = tokens.back();
    session.gen_tail = tokens;
    {
        std::vector<float> hlast(static_cast<size_t>(V));
        cudaMemcpyAsync(hlast.data(), scratch.d_logits,
                        static_cast<size_t>(V) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(t_stop, stream);
        if (cudaEventSynchronize(t_stop) != cudaSuccess) {
            out.error_msg = "logits fence";
            cleanup();
            return out;
        }
        out.final_logits = std::move(hlast);
    }
    float ms_total = 0.0f, ms_ttft = 0.0f;
    cudaEventElapsedTime(&ms_total, t_start, t_stop);
    ms_ttft = ms_total;
    if (!tokens.empty()) (void)cudaEventElapsedTime(&ms_ttft, t_start, t_ttft);
    cleanup();

    out.gen_tokens = tokens;
    out.ttft_ms = static_cast<double>(ms_ttft);
    out.total_time_ms = static_cast<double>(ms_total);
    out.first_gen_tok_id = tokens.empty() ? -1 : tokens.front();
    out.first_gen_maxv = first_maxv;
    out.eos_terminated = eos_terminated;
    out.ok = true;
    out.weight_resident_bytes =
        pw.resident_bytes + scratch.arena_bytes + session.Bytes();
    out.num_tokens = static_cast<int>(tokens.size());
    if (out.total_time_ms > 0.0)
        out.tokens_per_sec =
            static_cast<double>(out.num_tokens) / (out.total_time_ms / 1000.0);
    out.kv_slots_used = static_cast<int>(session.kv_rows);
    return out;
}

} // namespace lsxcommon::ling_flash

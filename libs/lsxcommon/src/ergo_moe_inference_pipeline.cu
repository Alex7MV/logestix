#include "lsxcommon/ergo_moe_inference_pipeline.h"

#include "ergo_moe_constants.h"
#include "lsx_kernels_common.cuh"
#include "lsx_kernels_norm.cuh"

#include "lsxcommon/log.h"
#include "lsxcommon/lsx_attn_inference.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/lsx_kernels_moe_act.h"
#include "lsxcommon/model_runtime.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace lsxcommon::ergo {
namespace {

constexpr int kThreads = 256;

std::string LayerTag(const char *what, int layer)
{
    return absl::StrCat(what, " l", layer);
}

inline int Blocks(int64_t n)
{
    return static_cast<int>(n / kThreads) + (n % kThreads != 0);
}

// Plain weight-form RMSNorm over [rows, hidden] (F16 in/out, F32 accumulate) —
// the neutral tree-reduction kernel, shared with qwen/gemma. Shared memory is
// the reduction scratch plus the row cache the kernel keeps when it fits.
cudaError_t NormRows(cudaStream_t stream, const __half *x, const __half *w,
                     __half *out, int rows, int hidden, float eps)
{
    const size_t smem = kThreads * sizeof(float) +
                        std::min<size_t>(static_cast<size_t>(hidden) *
                                             sizeof(__half),
                                         48 * 1024);
    kernels::RmsNormTreeKernel<__half, kernels::NormWeight::Direct>
        <<<rows, kThreads, smem, stream>>>(x, w, out, rows, hidden, eps);
    return cudaGetLastError();
}

// Ungated relu^2 MLP: h = relu2(up(x)); out = down(h).
cudaError_t Relu2Mlp(cudaStream_t stream, const __half *x,
                     const lsx_nvfp4::LsxNvfp4Weight &up,
                     const lsx_nvfp4::LsxNvfp4Weight &down, int H, int I,
                     __half *d_h, __half *out)
{
    cudaError_t e = lsx_nvfp4::RunLsxNvfp4Gemm(stream, x, up.d_packed,
                                               up.d_scales, up.global_scale, d_h,
                                               1, H, I, false);
    if (e != cudaSuccess) return e;
    e = moe::kernels::RunMoeRelu2Half(stream, d_h, I, d_h);
    if (e != cudaSuccess) return e;
    return lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_h, down.d_packed,
                                      down.d_scales, down.global_scale, out, 1,
                                      I, H, false);
}

} // namespace

// ── session ─────────────────────────────────────────────────────────────────

std::int64_t ErgoSession::Bytes() const
{
    if (!d_k) return 0;
    return 2 * static_cast<std::int64_t>(geom.Elements()) * 2 +
           static_cast<std::int64_t>(gen_tail.capacity()) * 4;
}

void ErgoSession::Free()
{
    if (d_k) cudaFree(d_k);
    if (d_v) cudaFree(d_v);
    d_k = nullptr;
    d_v = nullptr;
    geom = {};
    capacity = 0;
    kv_rows = 0;
    last_tok = -1;
    gen_tail.clear();
}

void ErgoSession::Reset()
{
    kv_rows = 0;
    last_tok = -1;
    gen_tail.clear();
}

cudaError_t ErgoSession::EnsureCapacity(const ErgoTopology &top, int64_t want,
                                        cudaStream_t stream)
{
    if (want <= capacity && d_k) return cudaSuccess;
    const int64_t cap = std::max<int64_t>(want, capacity * 2);
    const KvCacheGeometry g = ErgoKvGeometry(top, cap);
    const int64_t kv_elems = g.Elements();
    __half *nk = nullptr;
    __half *nv = nullptr;
    if (cudaMalloc(&nk, static_cast<size_t>(kv_elems) * sizeof(__half)) !=
        cudaSuccess)
        return cudaGetLastError();
    if (cudaMalloc(&nv, static_cast<size_t>(kv_elems) * sizeof(__half)) !=
        cudaSuccess) {
        cudaFree(nk);
        return cudaGetLastError();
    }
    if (d_k && kv_rows > 0) {
        for (int l = 0; l < static_cast<int>(g.layers); ++l) {
            const size_t bytes = static_cast<size_t>(kv_rows) *
                                 static_cast<size_t>(g.LayerStride()) *
                                 sizeof(__half);
            cudaMemcpyAsync(nk + l * g.LayerStride(),
                            d_k + l * geom.LayerStride(), bytes,
                            cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(nv + l * g.LayerStride(),
                            d_v + l * geom.LayerStride(), bytes,
                            cudaMemcpyDeviceToDevice, stream);
        }
        cudaStreamSynchronize(stream);
    }
    if (d_k) cudaFree(d_k);
    if (d_v) cudaFree(d_v);
    d_k = nk;
    d_v = nv;
    geom = g;
    capacity = cap;
    return cudaSuccess;
}

void ErgoScratch::Free()
{
    if (arena) cudaFree(arena);
    arena = nullptr;
    arena_bytes = 0;
    half_elems = 0;
    float_elems = 0;
    if (d_ids) cudaFree(d_ids);
    if (d_argmax) cudaFree(d_argmax);
    if (d_maxv) cudaFree(d_maxv);
    if (d_slots) cudaFree(d_slots);
    if (h_slots) cudaFreeHost(h_slots);
    if (d_logits) cudaFree(d_logits);
    d_ids = nullptr;
    d_argmax = nullptr;
    d_maxv = nullptr;
    d_slots = nullptr;
    h_slots = nullptr;
    d_logits = nullptr;
    logits_elems = 0;
}

// ── generation ──────────────────────────────────────────────────────────────

gpu::InferenceResult RunErgoInference(
    const std::string &model_path, const std::vector<int32_t> &input_ids,
    int max_gen_tokens, ErgoPinnedWeights &pw, ErgoSession &session,
    ErgoScratch &scratch, sample::ISampler &sampler, cudaStream_t stream,
    bool ignore_eos, const GenerationStream *gs)
{
    gpu::InferenceResult out;
    out.num_layers = pw.top.num_layers;
    (void)model_path;

    const ErgoTopology &top = pw.top;
    const int H = top.hidden_size;
    const int NH = top.num_attention_heads;
    const int NKV = top.num_key_value_heads;
    const int HD = top.head_dim;
    const int V = top.vocab_size;
    const int E = top.num_experts;
    const int K = top.num_experts_per_tok;
    const int I = top.moe_intermediate_size;
    const int SI = top.shared_intermediate_size;
    const int DI = top.dense_intermediate_size;
    const int L = top.num_layers;
    const int QKV = (NH + 2 * NKV) * HD;
    const int imax = std::max(DI, SI);
    const float eps = static_cast<float>(top.rms_norm_eps);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const float theta = static_cast<float>(top.rope_theta);
    const float routed_scale = static_cast<float>(top.router_scaling_factor);
    const int window = top.local_attention_window;
    const int64_t eos_id = top.eos_token_id;

    if (H <= 0 || V <= 0 || NH <= 0 || NKV <= 0 || HD <= 0 || L <= 0 || E <= 0 ||
        K <= 0 || K > 8) {
        out.error_msg = "invalid Ergo topology";
        return out;
    }
    if (input_ids.empty() || max_gen_tokens <= 0) {
        out.error_msg = "empty prompt or max_gen_tokens <= 0";
        return out;
    }
    const auto is_stop = [&top, eos_id, ignore_eos](int32_t t) {
        if (ignore_eos) return false;
        if (eos_id >= 0 && t == eos_id) return true;
        return std::find(top.eos_ids.begin(), top.eos_ids.end(), t) !=
               top.eos_ids.end();
    };

    // ── session decision (shared incremental-session policy) ──
    const qwen::SessionDecision decision =
        qwen::DecideSession(session.allocated(), session.last_tok,
                            session.gen_tail, input_ids);
    const std::vector<int32_t> prefill = decision.gen_input;
    if (!decision.is_continuation) session.Reset();

    const int prompt_steps = static_cast<int>(prefill.size());
    const int total_steps = prompt_steps + max_gen_tokens - 1;
    const int64_t need_cap = session.kv_rows + prompt_steps + max_gen_tokens + 8;
    if (cudaError_t ce = session.EnsureCapacity(top, need_cap, stream);
        ce != cudaSuccess) {
        out.error_msg = absl::StrCat("kv cache alloc failed: ",
                                     cudaGetErrorString(ce));
        return out;
    }

    // ── scratch ──
    const size_t half_sz[] = {
        static_cast<size_t>(H),         // d_normed
        static_cast<size_t>(H),         // d_branch
        static_cast<size_t>(QKV),       // d_qkv
        static_cast<size_t>(NH * HD),   // d_attn
        static_cast<size_t>(H),         // d_attn_out
        static_cast<size_t>(imax),      // d_h
        static_cast<size_t>(H),         // d_mlp_out
        static_cast<size_t>(H),         // d_shared
        static_cast<size_t>(I) * K,     // d_exp_up  [K][I]
        static_cast<size_t>(H),         // d_final
    };
    size_t half_bytes = 0;
    for (auto s : half_sz) half_bytes += ((s + 7) / 8) * 8 * sizeof(__half);
    half_bytes = (half_bytes + 15) & ~static_cast<size_t>(15);
    // F32: per-route normed parts [K][H], the routed accumulator [H], and the
    // K selected expert ids + coefficients the per-route norm consumes.
    // The residual stream itself is F32: `d_act` (after a layer) and `d_act2`
    // (after the attention branch). vllm/models/ergo/nvidia/model.py states the
    // contract ("the residual stream stays in fp32 and is rounded to the model
    // dtype only at projection inputs") and it is load-bearing for this
    // checkpoint, whose layers drive one coordinate to 589x the row mean by
    // layer 48 — an f16 stream costs a median-magnitude channel 34.5% there.
    size_t float_bytes = static_cast<size_t>(K) * H * sizeof(float) +  // parts
                         static_cast<size_t>(K) * H * sizeof(float) +  // exp_out
                         static_cast<size_t>(H) * sizeof(float) +
                         static_cast<size_t>(2 * K) * sizeof(float) +
                         2 * static_cast<size_t>(H) * sizeof(float);
    float_bytes = (float_bytes + 15) & ~static_cast<size_t>(15);
    const size_t arena_need = half_bytes + float_bytes;
    if (!scratch.arena || scratch.arena_bytes < arena_need) {
        if (scratch.arena) cudaFree(scratch.arena);
        scratch.arena = nullptr;
        if (cudaMalloc(&scratch.arena, arena_need) != cudaSuccess) {
            out.error_msg = "scratch alloc failed";
            return out;
        }
        scratch.arena_bytes = arena_need;
    }
    if (!scratch.d_ids) {
        cudaMalloc(&scratch.d_ids, sizeof(int32_t));
        cudaMalloc(&scratch.d_argmax, sizeof(int32_t));
        cudaMalloc(&scratch.d_maxv, sizeof(float));
        cudaMalloc(&scratch.d_slots,
                   sizeof(ErgoRoutedSlot) * static_cast<size_t>(K));
        cudaMallocHost(&scratch.h_slots,
                       sizeof(ErgoRoutedSlot) * static_cast<size_t>(K));
    }
    if (scratch.logits_elems < V) {
        if (scratch.d_logits) cudaFree(scratch.d_logits);
        if (cudaMalloc(&scratch.d_logits,
                       static_cast<size_t>(V) * sizeof(float)) != cudaSuccess) {
            out.error_msg = "logits alloc failed";
            return out;
        }
        scratch.logits_elems = V;
    }
    __half *ph = static_cast<__half *>(scratch.arena);
    auto adv = [&](size_t elems) {
        __half *r = ph;
        ph += ((elems + 7) / 8) * 8;
        return r;
    };
    __half *d_normed = adv(half_sz[0]);
    __half *d_branch = adv(half_sz[1]);
    __half *d_qkv = adv(half_sz[2]);
    __half *d_attn = adv(half_sz[3]);
    __half *d_attn_out = adv(half_sz[4]);
    __half *d_h = adv(half_sz[5]);
    __half *d_mlp_out = adv(half_sz[6]);
    __half *d_shared = adv(half_sz[7]);
    __half *d_exp_up = adv(half_sz[8]);
    __half *d_final = adv(half_sz[10]);
    float *d_parts = reinterpret_cast<float *>(
        reinterpret_cast<uint8_t *>(scratch.arena) + half_bytes);
    // The routed experts' down-projection output is F32, not F16. Its true value
    // reaches 7.45e4 on real prompt positions (measured 2026-12-08: one prompt
    // position put layer 5 / expert 206 at 7.45e4 in F32), and FP16's 65504
    // ceiling turned 31 channels into +inf, which the per-route norm below
    // turned into NaN for the whole route, which failed the prefill.
    float *d_exp_out = d_parts + static_cast<size_t>(K) * H;
    float *d_routed = d_exp_out + static_cast<size_t>(K) * H;
    int32_t *d_eids = reinterpret_cast<int32_t *>(d_routed + H);
    float *d_coef = reinterpret_cast<float *>(d_eids + K);
    // The F32 residual stream, at the tail of the F32 slice.
    float *d_act = d_coef + K;
    float *d_act2 = d_act + H;

    int32_t *d_ids = scratch.d_ids;
    int32_t *d_argmax = scratch.d_argmax;
    float *d_maxv = scratch.d_maxv;
    ErgoRoutedSlot *d_slots = scratch.d_slots;
    ErgoRoutedSlot *h_slots = scratch.h_slots;
    float *d_logits = scratch.d_logits;

    cudaEvent_t t_start = nullptr, t_ttft = nullptr, t_stop = nullptr;
    cudaEvent_t tok_ready = nullptr;
    cudaEventCreate(&t_start);
    cudaEventCreate(&t_ttft);
    cudaEventCreate(&t_stop);
    cudaEventCreateWithFlags(&tok_ready, cudaEventDisableTiming);
    cudaEventRecord(t_start, stream);

    std::vector<int32_t> tokens;
    tokens.reserve(static_cast<size_t>(max_gen_tokens));
    float first_maxv = 0.0f;
    bool eos_terminated = false;

    auto cleanup = [&]() {
        if (t_start) cudaEventDestroy(t_start);
        if (t_ttft) cudaEventDestroy(t_ttft);
        if (t_stop) cudaEventDestroy(t_stop);
        if (tok_ready) cudaEventDestroy(tok_ready);
    };
    auto fail = [&](cudaError_t err, const std::string &msg) {
        out.error_msg = msg;
        if (err != cudaSuccess)
            out.error_msg += absl::StrCat(" (", cudaGetErrorString(err), ")");
        cleanup();
        return out;
    };

    int32_t cur = prefill[0];
    int32_t kv_rows_dbg = 0;
    int generated = 0;
    bool aborted = false;

    // Optional layer oracle dump (LSX_ERGO_DUMP=<dir>): the residual stream
    // after every layer plus the two branch outputs of the FIRST step, F32,
    // written once. Interpretation lives in tools/ergo_layer_oracle.py.
    // Which step the per-layer branch dumps describe. It defaults to the last
    // prefill step, which is what every earlier check wanted; LSX_ERGO_DUMP_STEP
    // selects another one so a failure part-way through a long prefill can be
    // inspected at the position where it actually happened.
    int64_t last_prompt_step = prompt_steps - 1;
    if (const char *st = std::getenv("LSX_ERGO_DUMP_STEP")) {
        const long v = std::atol(st);
        if (v >= 0 && v < prompt_steps) last_prompt_step = v;
    }
    const char *dump_dir = std::getenv("LSX_ERGO_DUMP");
    const bool dumping = dump_dir != nullptr && dump_dir[0] != '\0';
    auto dump_f32 = [&](const char *name, const __half *src, int n) {
        if (!dumping) return;
        // The compute runs on a NON-BLOCKING stream, and a plain cudaMemcpy on
        // the default stream does not order against it — the first version of
        // this instrument read stale buffers and made correct stages look
        // diverged. Synchronize the producing stream first.
        (void)cudaStreamSynchronize(stream);
        std::vector<__half> h(static_cast<size_t>(n));
        cudaMemcpy(h.data(), src, static_cast<size_t>(n) * sizeof(__half),
                   cudaMemcpyDeviceToHost);
        std::string path = std::string(dump_dir) + "/" + name + ".f32";
        FILE *fp = std::fopen(path.c_str(), "wb");
        if (fp == nullptr) return;
        std::vector<float> f(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) f[static_cast<size_t>(i)] = __half2float(h[static_cast<size_t>(i)]);
        std::fwrite(f.data(), sizeof(float), f.size(), fp);
        std::fclose(fp);
    };
    // The residual stream is f32, so the dumpers need a float source: the f16
    // versions round it again, which is exactly the loss the stream exists to
    // avoid.
    auto dump_f32_from_f32 = [&](const char *name, const float *src, int n) {
        if (!dumping) return;
        (void)cudaStreamSynchronize(stream);
        // `src` is DEVICE memory: it has to be copied out before fwrite. Writing
        // it directly produced a file of zeros that read as a division by zero.
        std::vector<float> h(static_cast<size_t>(n));
        cudaMemcpy(h.data(), src, static_cast<size_t>(n) * sizeof(float),
                   cudaMemcpyDeviceToHost);
        std::string path = std::string(dump_dir) + "/" + name + ".f32";
        FILE *fp = std::fopen(path.c_str(), "wb");
        if (fp == nullptr) return;
        std::fwrite(h.data(), sizeof(float), h.size(), fp);
        std::fclose(fp);
    };
    auto dump_i32 = [&](const char *name, const int32_t *src, int n) {
        if (!dumping) return;
        (void)cudaStreamSynchronize(stream);
        std::string path = std::string(dump_dir) + "/" + name + ".i32";
        FILE *fp = std::fopen(path.c_str(), "wb");
        if (fp == nullptr) return;
        std::fwrite(src, sizeof(int32_t), static_cast<size_t>(n), fp);
        std::fclose(fp);
    };
    // Whole-prefill residual map: row (step, l) holds the stream INTO layer `l`
    // at position `step`, and row (step, num_layers) the final residual. A
    // per-layer check needs the layer's input at EVERY position (attention over
    // one row is just V, which hides q_norm/RoPE/softmax entirely), so this is
    // one seek-addressed file rather than a directory of small dumps.
    FILE *prefill_fp = nullptr;
    const int row_layers = static_cast<int>(top.num_layers) + 1;
    if (dumping) {
        const std::string path = std::string(dump_dir) + "/prefill_rows.f32";
        prefill_fp = std::fopen(path.c_str(), "wb+");
        if (prefill_fp != nullptr) {
            const std::vector<float> zero(static_cast<size_t>(H), 0.0f);
            for (int64_t i = 0;
                 i < static_cast<int64_t>(prompt_steps) * row_layers; ++i)
                std::fwrite(zero.data(), sizeof(float), zero.size(), prefill_fp);
        }
    }
    auto dump_row_f32 = [&](int64_t step, int l, const float *src) {
        if (prefill_fp == nullptr) return;
        (void)cudaStreamSynchronize(stream);
        std::vector<float> h(static_cast<size_t>(H));
        cudaMemcpy(h.data(), src, static_cast<size_t>(H) * sizeof(float),
                   cudaMemcpyDeviceToHost);
        const int64_t off = (step * row_layers + l) * H;
        if (std::fseek(prefill_fp, static_cast<long>(off * sizeof(float)),
                       SEEK_SET) != 0)
            return;
        std::fwrite(h.data(), sizeof(float), h.size(), prefill_fp);
        std::fflush(prefill_fp);
    };
    auto dump_row = [&](int64_t step, int l, const __half *src) {
        if (prefill_fp == nullptr) return;
        (void)cudaStreamSynchronize(stream);
        std::vector<__half> h(static_cast<size_t>(H));
        cudaMemcpy(h.data(), src, static_cast<size_t>(H) * sizeof(__half),
                   cudaMemcpyDeviceToHost);
        std::vector<float> f(static_cast<size_t>(H));
        for (int i = 0; i < H; ++i)
            f[static_cast<size_t>(i)] = __half2float(h[static_cast<size_t>(i)]);
        const int64_t off = (step * row_layers + l) * H;
        if (std::fseek(prefill_fp, static_cast<long>(off * sizeof(float)),
                       SEEK_SET) != 0)
            return;
        std::fwrite(f.data(), sizeof(float), f.size(), prefill_fp);
        std::fflush(prefill_fp);
    };

    // Per-slot host views into the device expert cache (filled per layer).
    const uint8_t *up_p[8] = {};
    const uint8_t *up_s[8] = {};
    const uint8_t *dn_p[8] = {};
    const uint8_t *dn_s[8] = {};
    float gs_up[8] = {};
    float gs_dn[8] = {};
    int32_t h_eids[8] = {};
    float h_coef[8] = {};

    for (int step = 0; step < total_steps; ++step) {
        const int64_t pos = session.kv_rows;
        cudaMemcpyAsync(d_ids, &cur, sizeof(int32_t), cudaMemcpyHostToDevice,
                        stream);
        if (std::getenv("LSX_ERGO_DEBUG")) {
            std::vector<float> h(static_cast<size_t>(H));
            cudaMemcpy(h.data(), d_act, static_cast<size_t>(H) * sizeof(float),
                       cudaMemcpyDeviceToHost);
            float mx = 0.0f;
            for (auto v : h) mx = std::max(mx, std::fabs(v));
            std::fprintf(stderr, "[ergo-debug] step %d pos %lld tok %d act_absmax %g\n",
                         step, static_cast<long long>(pos), cur, mx);
        }

        // The embed row comes from a BF16 table, so it is materialised as f16
        // and widened into the f32 stream: nothing above f16 precision exists to
        // preserve here, and the stream's precision matters for what the 64
        // layers ACCUMULATE, not for this one row.
        cudaError_t e = qwen::RunAttnEmbed(stream, pw.d_embed, d_ids, d_final, 1, H);
        if (e != cudaSuccess) return fail(e, "embed");
        kernels::F16ToF32Kernel<<<Blocks(H), kThreads, 0, stream>>>(d_final, d_act, H);
        e = cudaGetLastError();
        if (e != cudaSuccess) return fail(e, "embed widen");
        if (dumping && step == 0) {
            dump_i32("token", &cur, 1);
            dump_f32_from_f32("embed", d_act, H);
            if (prefill.size() > 0 && prefill.size() < 4096)
                dump_i32("prompt_ids", prefill.data(),
                         static_cast<int>(prefill.size()));
        }

        for (int l = 0; l < L; ++l) {
            const ErgoLayerWeights &lw = pw.layers[static_cast<size_t>(l)];
            const bool full_attn = top.full_attention[static_cast<size_t>(l)];

            // ── attention branch ──
            if (step < prompt_steps) dump_row_f32(step, l, d_act);
            e = RunErgoNormRowF32(stream, d_act, lw.attn.d_input_norm, d_normed, H,
                                  eps);
            if (e != cudaSuccess) return fail(e, LayerTag("norm", l));
            if (dumping && l < 1 && step < 2) {
                dump_f32(("s" + std::to_string(step) + "_l" + std::to_string(l) +
                          "_attn_in").c_str(), d_normed, H);
            }
            if (dumping && step == last_prompt_step && (l < 8 || l >= 62)) {
                dump_f32_from_f32(
                    ("l" + std::to_string(l) + "_stream_in").c_str(), d_act, H);
                dump_f32(("l" + std::to_string(l) + "_attn_in").c_str(), d_normed,
                         H);
            }

            e = lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_normed, lw.attn.wqkv.d_packed,
                                           lw.attn.wqkv.d_scales,
                                           lw.attn.wqkv.global_scale, d_qkv, 1, H,
                                           QKV, false);
            if (e != cudaSuccess) return fail(e, LayerTag("wqkv", l));
            __half *q = d_qkv;
            __half *kbuf = d_qkv + NH * HD;
            __half *vbuf = d_qkv + (NH + NKV) * HD;
            e = RunErgoHeadNorm(stream, q, lw.attn.d_q_norm, q, 1, NH, HD, eps);
            if (e != cudaSuccess) return fail(e, LayerTag("qnorm", l));
            e = RunErgoHeadNorm(stream, kbuf, lw.attn.d_k_norm, kbuf, 1, NKV, HD,
                                eps);
            if (e != cudaSuccess) return fail(e, LayerTag("knorm", l));
            if (!full_attn) {
                e = RunErgoRopeInterleaved(stream, q, kbuf, 1, NH, NKV, HD, theta,
                                           static_cast<int>(pos));
                if (e != cudaSuccess) return fail(e, LayerTag("rope", l));
            }

            __half *k_base = session.d_k + l * session.geom.LayerStride();
            __half *v_base = session.d_v + l * session.geom.LayerStride();
            {
                const size_t row =
                    static_cast<size_t>(session.geom.pos_stride) * sizeof(__half);
                cudaMemcpyAsync(k_base + pos * session.geom.pos_stride, kbuf, row,
                                cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(v_base + pos * session.geom.pos_stride, vbuf, row,
                                cudaMemcpyDeviceToDevice, stream);
            }
            // Sliding layers read only the last `window` rows: the neutral
            // kernel's row base IS the window start, so no windowed variant of
            // the attention kernel is needed.
            int64_t start = 0;
            if (!full_attn && pos + 1 > window) start = pos + 1 - window;
            const int kv_base = static_cast<int>(pos - start);
            const int64_t shift = start * session.geom.pos_stride;
            if (kv_base + 1 > 512 && full_attn) {
                e = qwen::RunAttnFullAttnKernelSplitKV(
                    stream, q, k_base + shift, v_base + shift, d_attn, 1, NH, HD,
                    NKV, attn_scale, kv_base);
            } else {
                e = qwen::RunAttnFullAttnKernel(stream, q, k_base + shift,
                                                v_base + shift, d_attn, 1, NH, HD,
                                                NKV, attn_scale, kv_base);
            }
            if (dumping && step == last_prompt_step && l == 0) {
                // The attention kernel's three inputs, straight from the engine:
                // the rotated q, and the layer's whole K/V cache slice. numpy can
                // then recompute the attention and say whether the KERNEL or the
                // cache layout is what diverges.
                dump_f32("l0_q_rot", q, NH * HD);
                dump_f32("l0_k_cache", k_base,
                         static_cast<int>(session.kv_rows + 1) *
                             static_cast<int>(session.geom.pos_stride));
                dump_f32("l0_v_cache", v_base,
                         static_cast<int>(session.kv_rows + 1) *
                             static_cast<int>(session.geom.pos_stride));
                dump_i32("l0_kv_rows", &kv_rows_dbg, 1);
            }
            if (e != cudaSuccess) return fail(e, LayerTag("attn", l));

            e = lsx_nvfp4::RunLsxNvfp4Gemm(stream, d_attn, lw.attn.wo.d_packed,
                                           lw.attn.wo.d_scales,
                                           lw.attn.wo.global_scale, d_attn_out, 1,
                                           NH * HD, H, false);
            if (e != cudaSuccess) return fail(e, LayerTag("wo", l));
            // post_attention_norm sits ON the branch, then the learned 2-D gate
            // mixes branch and residual per channel.
            e = NormRows(stream, d_attn_out, lw.attn.d_post_norm, d_branch, 1, H,
                         eps);
            if (e != cudaSuccess) return fail(e, LayerTag("postnorm", l));
            e = RunErgoResidualGateF32(stream, d_branch, d_act, lw.attn.d_gate,
                                       d_act2, H);
            if (e != cudaSuccess) return fail(e, LayerTag("res1", l));

            // ── feed-forward branch ──
            if (dumping && step == last_prompt_step && (l < 8 || l >= 62)) {
                dump_f32(("l" + std::to_string(l) + "_qkv").c_str(), d_qkv, QKV);
                dump_f32(("l" + std::to_string(l) + "_attn").c_str(), d_attn,
                         NH * HD);
                dump_f32(("l" + std::to_string(l) + "_attn_out").c_str(),
                         d_attn_out, H);
                dump_f32_from_f32(
                    ("l" + std::to_string(l) + "_post_attn_mix").c_str(),
                    d_act2, H);
            }

            e = RunErgoNormRowF32(stream, d_act2, lw.d_pre_ffn_norm, d_normed, H,
                                  eps);
            if (e != cudaSuccess) return fail(e, LayerTag("ffnnorm", l));
            if (!lw.is_moe) {
                e = Relu2Mlp(stream, d_normed, lw.dense_up, lw.dense_down, H, DI,
                             d_h, d_mlp_out);
                if (e != cudaSuccess) return fail(e, LayerTag("mlp", l));
            } else {
                e = RunErgoRouter(stream, lw.d_router, lw.d_router_bias, d_normed,
                                  1, E, K, H, routed_scale, d_slots);
                if (e != cudaSuccess) return fail(e, LayerTag("router", l));
                cudaMemcpyAsync(h_slots, d_slots,
                                sizeof(ErgoRoutedSlot) * static_cast<size_t>(K),
                                cudaMemcpyDeviceToHost, stream);
                cudaEventRecord(tok_ready, stream);
                cudaEventSynchronize(tok_ready);

                // shared expert: relu2 MLP + its own output RMSNorm
                e = Relu2Mlp(stream, d_normed, lw.shared_up, lw.shared_down, H,
                             SI, d_h, d_shared);
                if (e != cudaSuccess) return fail(e, LayerTag("shared", l));
                e = NormRows(stream, d_shared, lw.d_shared_norm, d_shared, 1, H,
                             eps);
                if (e != cudaSuccess) return fail(e, LayerTag("sharenorm", l));

                for (int k = 0; k < K; ++k) {
                    const int eid = h_slots[k].eid;
                    if (eid < 0 || eid >= E)
                        return fail(cudaErrorInvalidValue,
                                    LayerTag("router eid", l));
                    h_eids[k] = eid;
                    h_coef[k] = h_slots[k].coeff;
                    const int slot = EnsureErgoExpertResident(
                        pw, l, eid, stream, out.error_msg);
                    if (slot < 0) return fail(cudaErrorInvalidValue,
                                              LayerTag("stage", l));
                    const auto &meta = pw.expert_meta;
                    up_p[k] = pw.cache.d_pack +
                              static_cast<size_t>(slot) *
                                  static_cast<size_t>(pw.cache.pack_stride);
                    up_s[k] = pw.cache.d_scale +
                              static_cast<size_t>(slot) *
                                  static_cast<size_t>(pw.cache.scale_stride);
                    dn_p[k] = up_p[k] + meta.up_packed;
                    dn_s[k] = up_s[k] + meta.up_scales;
                    const size_t flat =
                        static_cast<size_t>(l * E + eid);
                    const auto &view = pw.experts.entries[flat];
                    gs_up[k] = view.w3_global_scale;
                    gs_dn[k] = view.w2_global_scale;
                }

                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatch(
                    stream, d_normed, up_p, up_s, gs_up, K, 0, d_exp_up, H, I,
                    false);
                if (e != cudaSuccess) return fail(e, LayerTag("up", l));
                e = moe::kernels::RunMoeRelu2Half(stream, d_exp_up, K * I,
                                                  d_exp_up);
                if (e != cudaSuccess) return fail(e, LayerTag("relu2", l));
                e = lsx_nvfp4::RunLsxNvfp4GemmSeq1GemmVExpertBatchF32(
                    stream, d_exp_up, dn_p, dn_s, gs_dn, K, I, d_exp_out, I, H,
                    false);
                if (e != cudaSuccess) return fail(e, LayerTag("down", l));
                if (dumping && step == last_prompt_step && (l < 8 || l >= 62)) {
                    std::string tag = "l" + std::to_string(l);
                    dump_i32((tag + "_eids").c_str(), h_eids, K);
                    // h_coef is HOST memory, so it bypasses the device
                    // dumpers (which take __half* and copy D2H).
                    if (FILE *cf = std::fopen(
                            (std::string(dump_dir) + "/" + tag + "_coeff.f32")
                                .c_str(), "wb")) {
                        std::fwrite(h_coef, sizeof(float),
                                    static_cast<size_t>(K), cf);
                        std::fclose(cf);
                    }
                    dump_f32((tag + "_shared").c_str(), d_shared, H);
                    dump_f32((tag + "_normed_ffn").c_str(), d_normed, H);

                }
                if (dumping && step == last_prompt_step && (l < 8 || l >= 62))
                    dump_f32_from_f32(
                        ("l" + std::to_string(l) + "_exp_out").c_str(),
                        d_exp_out, K * H);
                cudaMemcpyAsync(d_eids, h_eids, sizeof(int32_t) * K,
                                cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_coef, h_coef, sizeof(float) * K,
                                cudaMemcpyHostToDevice, stream);
                e = RunErgoExpertNormF32(stream, d_exp_out, lw.d_expert_norm,
                                         d_eids, d_coef, d_parts, K, H, eps);
                if (e != cudaSuccess) return fail(e, LayerTag("expnorm", l));
                e = RunErgoRoutedSum(stream, d_parts, d_routed, K, H);
                if (e != cudaSuccess) return fail(e, LayerTag("rsum", l));
                // AFTER the kernels that compute them: placed before, these
                // files held the PREVIOUS layer's contents and looked healthy
                // while the layer actually failed.
                if (dumping && step == last_prompt_step && (l < 8 || l >= 62)) {
                    std::string tag = "l" + std::to_string(l);
                    dump_f32_from_f32((tag + "_parts").c_str(), d_parts, K * H);
                    dump_f32_from_f32((tag + "_routed").c_str(), d_routed, H);
                }
                e = RunErgoMoeCombine(stream, d_routed, d_shared, d_mlp_out, H);
                if (e != cudaSuccess) return fail(e, LayerTag("combine", l));
            }
            e = NormRows(stream, d_mlp_out, lw.d_post_ffn_norm, d_branch, 1, H,
                         eps);
            if (e != cudaSuccess) return fail(e, LayerTag("postffn", l));
            if (dumping && step == last_prompt_step && (l < 8 || l >= 62)) {
                dump_f32(("l" + std::to_string(l) + "_mlp").c_str(), d_mlp_out,
                         H);
                dump_f32(("l" + std::to_string(l) + "_post_ffn_in").c_str(),
                         d_branch, H);
            }

            e = RunErgoResidualGateF32(stream, d_branch, d_act2, lw.d_ffn_gate,
                                       d_act, H);
            if (e != cudaSuccess) return fail(e, LayerTag("res2", l));
            if (dumping && step == last_prompt_step && (l < 8 || l >= 62))
                dump_f32_from_f32(
                    ("l" + std::to_string(l) + "_residual").c_str(), d_act, H);
            if (step < prompt_steps) dump_row_f32(step, l + 1, d_act);

        }

        if (dumping && step == prompt_steps - 1) {
            dump_f32_from_f32("final_residual", d_act, H);
        }
        e = RunErgoNormRowF32(stream, d_act, pw.d_final_norm, d_final, H, eps);
        if (e != cudaSuccess) return fail(e, "final norm");
        if (dumping && step == prompt_steps - 1) dump_f32("final_normed", d_final, H);
        e = gemv::RunLxGemmVec(stream, pw.d_head, d_final, 1, V, H,
                               gemv::LxDtype::kF16, gemv::LxDtype::kF16, 1.0f,
                               d_logits, gemv::LxDtype::kF32, 0.0f);
        if (e != cudaSuccess) return fail(e, "head");
        if (dumping && step == prompt_steps - 1) {
            // Top-64 logits with their ids: enough to compare the argmax and the
            // margin, small enough to read.
            (void)cudaStreamSynchronize(stream);
            std::vector<float> hl(static_cast<size_t>(V));
            cudaMemcpy(hl.data(), d_logits, static_cast<size_t>(V) * sizeof(float),
                       cudaMemcpyDeviceToHost);
            std::vector<int> idx(static_cast<size_t>(V));
            for (int i = 0; i < V; ++i) idx[static_cast<size_t>(i)] = i;
            std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(),
                              [&](int a, int b) {
                                  return hl[static_cast<size_t>(a)] >
                                         hl[static_cast<size_t>(b)];
                              });
            std::string tag = std::string(dump_dir) + "/logits_top64.txt";
            FILE *fp = std::fopen(tag.c_str(), "w");
            if (fp != nullptr) {
                // Formatted into a buffer and written, not `fprintf`: logging in
                // libs/ is spdlog-only (test_logging_guard), and an instrument
                // that writes a FILE is not a log site, so it stays off the
                // allowlist.
                std::string out;
                for (int k = 0; k < 64; ++k) {
                    const int id = idx[static_cast<size_t>(k)];
                    absl::StrAppend(&out, id, " ",
                                    absl::StrFormat("%.9g",
                                                    hl[static_cast<size_t>(id)]),
                                    "\n");
                }
                std::fwrite(out.data(), 1, out.size(), fp);
                std::fclose(fp);
            }
        }
        session.kv_rows += 1;
        kv_rows_dbg = static_cast<int32_t>(session.kv_rows);

        if (step < prompt_steps - 1) {
            cur = prefill[static_cast<size_t>(step) + 1];
            continue;
        }
        if (gs && gs->Aborted()) {
            aborted = true;
            break;
        }

        e = sampler.Sample(stream, d_logits, V, sample::LogitType::kF32, d_argmax,
                           d_maxv);
        if (e != cudaSuccess) return fail(e, "argmax");
        int32_t tok = -1;
        float maxv = 0.0f;
        cudaMemcpyAsync(&tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost,
                        stream);
        cudaMemcpyAsync(&maxv, d_maxv, sizeof(float), cudaMemcpyDeviceToHost,
                        stream);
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
            if (gs->Aborted()) {
                aborted = true;
                break;
            }
        }
        ++generated;
        if (is_stop(tok)) {
            eos_terminated = true;
            break;
        }
        cur = tok;
    }

    if (!tokens.empty()) session.last_tok = tokens.back();
    session.gen_tail = tokens;
    {
        std::vector<float> hlast(static_cast<size_t>(V));
        cudaMemcpyAsync(hlast.data(), d_logits, static_cast<size_t>(V) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
        const cudaError_t le = cudaGetLastError();
        cudaEventRecord(t_stop, stream);
        if (cudaEventSynchronize(t_stop) != cudaSuccess)
            return fail(cudaGetLastError(), "logits fence");
        if (le != cudaSuccess) return fail(le, "logits copy");
        out.final_logits = std::move(hlast);
    }
    float ms_total = 0.0f, ms_ttft = 0.0f;
    cudaEventElapsedTime(&ms_total, t_start, t_stop);
    ms_ttft = ms_total;
    if (!tokens.empty())
        (void)cudaEventElapsedTime(&ms_ttft, t_start, t_ttft);
    if (prefill_fp != nullptr) std::fclose(prefill_fp);
    cleanup();

    out.gen_tokens = tokens;
    out.ttft_ms = static_cast<double>(ms_ttft);
    out.total_time_ms = static_cast<double>(ms_total);
    out.first_gen_tok_id = tokens.empty() ? -1 : tokens.front();
    out.first_gen_maxv = first_maxv;
    out.eos_terminated = eos_terminated;
    out.ok = true;
    out.weight_resident_bytes = pw.resident_bytes + scratch.arena_bytes +
                                session.Bytes();
    out.num_tokens = static_cast<int>(tokens.size());
    if (out.total_time_ms > 0.0)
        out.tokens_per_sec =
            static_cast<double>(out.num_tokens) / (out.total_time_ms / 1000.0);
    out.kv_slots_used = static_cast<int>(session.kv_rows);
    (void)aborted;
    return out;
}

} // namespace lsxcommon::ergo

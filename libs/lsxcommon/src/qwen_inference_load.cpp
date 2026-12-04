#include "lsxcommon/qwen_inference_load.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/log.h"

#include <absl/strings/str_format.h>

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <arrow/ipc/reader.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>
#include <absl/strings/numbers.h>
#include <absl/strings/str_cat.h>

#include "fast_load_internal.h"

namespace lsxcommon::attn {
void lsxcommon::attn::LayerWeights::Free() {
    if (d_arena_bf16) {
        cudaFree(d_arena_bf16);
        d_arena_bf16 = nullptr;
        arena_bytes_bf16 = 0;
        qkv_bf16 = gemv::DenseWeight{};
        z_bf16 = gemv::DenseWeight{};
        b_bf16 = gemv::DenseWeight{};
        a_bf16 = gemv::DenseWeight{};
        out_bf16 = gemv::DenseWeight{};
        q_bf16 = gemv::DenseWeight{};
        k_bf16 = gemv::DenseWeight{};
        v_bf16 = gemv::DenseWeight{};
        o_bf16 = gemv::DenseWeight{};
        mlp_gate_bf16 = gemv::DenseWeight{};
        mlp_up_bf16 = gemv::DenseWeight{};
        mlp_down_bf16 = gemv::DenseWeight{};
    }
    if (d_arena) {
        cudaFree(d_arena);
        d_arena = nullptr;
        arena_bytes = 0;
        d_input_norm = nullptr; d_post_norm = nullptr;
        d_conv1d = nullptr; d_A_log = nullptr; d_dt_bias = nullptr;
        d_attn_norm = nullptr;
        d_q_norm = nullptr; d_k_norm = nullptr;
        qkv.Free(); z.Free(); b.Free(); a.Free(); out.Free();
        q.Free(); k.Free(); v.Free(); o.Free();
        // Residual planes: every plane the loader uploaded must be released
        // here too. A plane left behind is invisible on one model load and
        // surfaces as an out-of-memory on the NEXT one.
        qkv_res.Free(); z_res.Free(); b_res.Free(); a_res.Free();
        out_res.Free();
        q_res.Free(); k_res.Free(); v_res.Free(); o_res.Free();
        mlp_gate.Free(); mlp_up.Free(); mlp_down.Free(); mlp_gate_up.Free();
        norm_size = attn_norm_size = 0;
        conv_dim = conv_kernel = 0;
        q_norm_size = k_norm_size = 0;
        loaded = false;
        return;
    }
    cudaFree(d_input_norm); d_input_norm = nullptr;
    cudaFree(d_post_norm);  d_post_norm = nullptr;
    qkv.Free(); z.Free(); b.Free(); a.Free(); out.Free();
    qkv_res.Free(); z_res.Free(); b_res.Free(); a_res.Free();
    out_res.Free();
    cudaFree(d_conv1d);    d_conv1d = nullptr;
    cudaFree(d_A_log);     d_A_log = nullptr;
    cudaFree(d_dt_bias);   d_dt_bias = nullptr;
    cudaFree(d_attn_norm); d_attn_norm = nullptr;
    q.Free(); k.Free(); v.Free(); o.Free();
    q_res.Free(); k_res.Free(); v_res.Free(); o_res.Free();
    cudaFree(d_q_norm); d_q_norm = nullptr;
    cudaFree(d_k_norm); d_k_norm = nullptr;
    mlp_gate.Free(); mlp_up.Free(); mlp_down.Free(); mlp_gate_up.Free();
    loaded = false;
}
} // namespace lsxcommon::attn

namespace lsxcommon::qwen {

// lsx_nvfp4::LsxNvfp4Weight::Free is defined inline in the header.

void QwenPinnedWeights::Free() {
    embed.Free();
    head.Free();
    if (d_arena_bf16) {
        cudaFree(d_arena_bf16);
        d_arena_bf16 = nullptr;
        arena_bytes_bf16 = 0;
    }
    embed_bf16 = gemv::DenseWeight{};
    head_bf16 = gemv::DenseWeight{};
    cudaFree(d_final_norm); d_final_norm = nullptr;
    for (auto &l : layers) l.Free();
    layers.clear();
    resident_bytes = 0;
}

std::vector<uint8_t> ReadFileBytes(const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
    return buf;
}

namespace {

using fastload::CvKind;
using fastload::OutElemSize;
using fastload::UploadJob;
using fastload::kArenaAlign;
using fastload::AlignUp;
using fastload::StreamDrain;
using fastload::RunUploadJobs;
using fastload::UploadNvfp4Weight;

CvKind NormKind(const TensorView *t)
{
    return (t && t->dtype == "F32") ? CvKind::kF32ToHalf : CvKind::kBf16ToHalf;
}

// Dtype-aware kind for F32-destined tensors: honor BF16-on-disk records
// (e.g. A_log in real Qwen checkpoints) instead of reinterpreting bits.
CvKind CvKindFromDtype(const TensorView *t, CvKind f32_kind)
{
    return (t && t->dtype == "BF16") ? CvKind::kBf16ToF32 : f32_kind;
}

cudaError_t LoadLayer(const TensorBatchViews &raw,
                      const DenseNvfp4BatchViews &nv,
                      attn::LayerWeights &lw, cudaStream_t stream,
                      fastload::PinnedStagingRing &ring,
                      std::uint64_t &bytes_acc, bool is_linear, int layer)
{
    lw.is_linear = is_linear;

    // Every failure below names the layer, the stage and the CUDA error. The
    // previous shape returned the bare cudaError_t and the caller discarded it,
    // so a load that died on layer 5 of 32 printed nothing at all — measured
    // 2026-12-02 debugging this model on an Orin NX, where the only evidence was
    // a kernel-level `NvMapMemAllocInternalTagged: error 12` from someone else's
    // driver. A silent failure is not a diagnostic.
    auto fail = [layer](const char *stage, cudaError_t e) -> cudaError_t {
        lsxcommon::log::error(absl::StrCat("[qwen_load] layer ", layer, " ", stage,
                                          " failed: ", cudaGetErrorString(e),
                                          " (", static_cast<int>(e), ")"));
        return e;
    };

    auto *in_norm = fastload::FindTensorSuffix(raw, "input_layernorm.weight");
    if (in_norm && in_norm->rank > 0)
        lw.norm_size = static_cast<int>(in_norm->shape[0]);
    auto *post_norm = fastload::FindTensorSuffix(raw, "post_attention_layernorm.weight");

    std::vector<UploadJob> jobs = {
        {in_norm,   reinterpret_cast<void **>(&lw.d_input_norm),
                    NormKind(in_norm)},
        {post_norm, reinterpret_cast<void **>(&lw.d_post_norm),
                    NormKind(post_norm)},
    };

    if (is_linear) {
        auto *conv = fastload::FindTensorSuffix(raw, "linear_attn.conv1d.weight");
        if (conv && conv->rank > 0) {
            // nn.Conv1d weight is [C, 1, K] on disk; legacy fixtures store
            // [C, K]. The squeezed [C, K] layout is contiguous either way.
            lw.conv_dim = static_cast<int>(conv->shape[0]);
            lw.conv_kernel = conv->rank >= 3
                ? static_cast<int>(conv->shape[2])
                : static_cast<int>(conv->shape[conv->rank - 1]);
        }
        jobs.push_back({conv,
                        reinterpret_cast<void **>(&lw.d_conv1d),
                        CvKind::kBf16ToHalf});
        jobs.push_back({fastload::FindTensorSuffix(raw, "linear_attn.A_log"),
                        reinterpret_cast<void **>(&lw.d_A_log),
                        CvKindFromDtype(fastload::FindTensorSuffix(raw, "linear_attn.A_log"),
                                        CvKind::kF32Raw)});
        auto *dt = fastload::FindTensorSuffix(raw, "linear_attn.dt_bias");
        // dt_bias is BF16 on disk; kernels consume it as FP32.
        CvKind dt_kind = (!dt || dt->dtype == "BF16" || dt->dtype.empty())
                             ? CvKind::kBf16ToF32 : CvKind::kF32Raw;
        jobs.push_back({dt, reinterpret_cast<void **>(&lw.d_dt_bias), dt_kind});
        auto *an = fastload::FindTensorSuffix(raw, "linear_attn.norm.weight");
        if (an && an->rank > 0)
            lw.attn_norm_size = static_cast<int>(an->shape[0]);
        jobs.push_back({an, reinterpret_cast<void **>(&lw.d_attn_norm),
                        NormKind(an)});
    } else {
        auto *qn = fastload::FindTensorSuffix(raw, "self_attn.q_norm.weight");
        if (qn && qn->rank > 0)
            lw.q_norm_size = static_cast<int>(qn->shape[0]);
        auto *kn = fastload::FindTensorSuffix(raw, "self_attn.k_norm.weight");
        if (kn && kn->rank > 0)
            lw.k_norm_size = static_cast<int>(kn->shape[0]);
        jobs.push_back({qn, reinterpret_cast<void **>(&lw.d_q_norm),
                        NormKind(qn)});
        jobs.push_back({kn, reinterpret_cast<void **>(&lw.d_k_norm),
                        NormKind(kn)});
    }

    cudaError_t e = fastload::RunUploadJobs(std::move(jobs), &lw.d_arena,
                                  &lw.arena_bytes, stream, ring, bytes_acc, nullptr);
    if (e != cudaSuccess) return fail("norms", e);

    // ── The stored (non-quantized) encoding ────────────────────────────────
    //
    // A `bf16` artifact holds the checkpoint's own planes and NO
    // `*_nvfp4.arrow`, so every UploadNvfp4Weight() below is a no-op and the
    // projections must be read from the raw batch as BF16 (CvKind::kBf16Raw is
    // a passthrough: the value is stored, so there is nothing to reconstruct).
    if (nv.records.empty()) {
        struct DenseJob {
            const char *suffix;
            gemv::DenseWeight *out;
        };
        const DenseJob cand[12] = {
            {is_linear ? "linear_attn.in_proj_qkv.weight" : "self_attn.q_proj.weight",
             is_linear ? &lw.qkv_bf16 : &lw.q_bf16},
            {is_linear ? "linear_attn.in_proj_z.weight" : "self_attn.k_proj.weight",
             is_linear ? &lw.z_bf16 : &lw.k_bf16},
            {is_linear ? "linear_attn.in_proj_b.weight" : "self_attn.v_proj.weight",
             is_linear ? &lw.b_bf16 : &lw.v_bf16},
            {is_linear ? "linear_attn.in_proj_a.weight" : "self_attn.o_proj.weight",
             is_linear ? &lw.a_bf16 : &lw.o_bf16},
            {is_linear ? "linear_attn.out_proj.weight" : nullptr,
             is_linear ? &lw.out_bf16 : nullptr},
            {"mlp.gate_proj.weight", &lw.mlp_gate_bf16},
            {"mlp.up_proj.weight", &lw.mlp_up_bf16},
            {"mlp.down_proj.weight", &lw.mlp_down_bf16},
        };
        std::vector<UploadJob> djobs;
        // Encoding per projection: the `int8-w8a16` pair (I8 + `<name>.scale`)
        // when the tree holds it, else the BF16 passthrough. rows/cols/dtype come
        // from the tensor's own shape, so a GEMV cannot be handed a transposed
        // view of an [N,K] plane.
        int stored = 0;
        for (const auto &c : cand) {
            if (c.suffix == nullptr || c.out == nullptr) continue;
            if (fastload::AppendStoredPlaneJobs(raw, c.suffix, c.out, djobs))
                ++stored;
        }
        if (!djobs.empty()) {
            const bool int8_planes = djobs.front().kind == CvKind::kI8Raw;
            e = fastload::RunUploadJobs(std::move(djobs), &lw.d_arena_bf16,
                                        &lw.arena_bytes_bf16, stream, ring,
                                        bytes_acc, nullptr);
            if (e != cudaSuccess) return fail("stored planes", e);
            lsxcommon::log::info(
                absl::StrCat("[qwen_load] stored encoding: ", stored,
                             " projection(s), ",
                             int8_planes ? "int8-w8a16" : "bf16"));
        }
    }

    if (is_linear) {
        e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "linear_attn.in_proj_qkv.weight"), lw.qkv, stream, ring, bytes_acc, nullptr);
        if (e == cudaSuccess) e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "linear_attn.in_proj_z.weight"), lw.z, stream, ring, bytes_acc, nullptr);
        if (e == cudaSuccess) e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "linear_attn.in_proj_b.weight"), lw.b, stream, ring, bytes_acc, nullptr);
        if (e == cudaSuccess) e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "linear_attn.in_proj_a.weight"), lw.a, stream, ring, bytes_acc, nullptr);
        if (e == cudaSuccess) e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "linear_attn.out_proj.weight"), lw.out, stream, ring, bytes_acc, nullptr);
    } else {
        e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "self_attn.q_proj.weight"), lw.q, stream, ring, bytes_acc, nullptr);
        if (e == cudaSuccess) e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "self_attn.k_proj.weight"), lw.k, stream, ring, bytes_acc, nullptr);
        if (e == cudaSuccess) e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "self_attn.v_proj.weight"), lw.v, stream, ring, bytes_acc, nullptr);
        if (e == cudaSuccess) e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "self_attn.o_proj.weight"), lw.o, stream, ring, bytes_acc, nullptr);
    }
    if (e == cudaSuccess) e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "mlp.gate_proj.weight"), lw.mlp_gate, stream, ring, bytes_acc, nullptr);
    if (e == cudaSuccess) e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "mlp.up_proj.weight"),   lw.mlp_up,   stream, ring, bytes_acc, nullptr);
    if (e == cudaSuccess) e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "mlp.down_proj.weight"), lw.mlp_down, stream, ring, bytes_acc, nullptr);
    // Optional fused gate+up (converter-joint quantization): absent in models
    // converted before 2026-08-24 — UploadNvfp4Weight(nullptr) is a no-op.
    if (e == cudaSuccess) e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(nv, "mlp.gate_up_proj.weight"), lw.mlp_gate_up, stream, ring, bytes_acc, nullptr);
    if (e != cudaSuccess) return fail("nvfp4 planes", e);
    if (lw.mlp_gate_up.d_packed) {
        // Derive mlp_gate/mlp_up as non-owning row-slices of the fused
        // buffer: [N,K] nibble packing is per-row contiguous, so the byte
        // split at I rows is exact for both packed data and per-16 scales.
        const int64_t I = lw.mlp_gate_up.rows / 2;
        const int64_t gate_packed = lw.mlp_gate_up.packed_bytes / 2;
        const int64_t gate_scales = lw.mlp_gate_up.scale_bytes / 2;
        auto make_view = [&](lsx_nvfp4::LsxNvfp4Weight &w, const uint8_t *packed,
                             const uint8_t *scales) {
            w.d_packed = packed;
            w.d_scales = scales;
            w.global_scale = lw.mlp_gate_up.global_scale;
            w.rows = static_cast<int>(I);
            w.cols = lw.mlp_gate_up.cols;
            w.packed_bytes = gate_packed;
            w.scale_bytes = gate_scales;
            w.view_only = true;
        };
        make_view(lw.mlp_gate, lw.mlp_gate_up.d_packed,
                  lw.mlp_gate_up.d_scales);
        make_view(lw.mlp_up,
                  lw.mlp_gate_up.d_packed + gate_packed,
                  lw.mlp_gate_up.d_scales + gate_scales);
    }
    if (e != cudaSuccess) return fail("fused gate/up view", e);

    // Mark the layer usable only when its essential weights actually uploaded;
    // missing records previously left loaded=true and failed later as cryptic
    // GEMM null-pointer errors.
    // Each clause accepts EITHER encoding: testing only d_packed is what left
    // every layer of a bf16 tree marked incomplete (defect A3.13) while the
    // weights were in fact resident.
    const bool attn_ok = is_linear
        ? ((lw.qkv.d_packed && lw.out.d_packed) ||
           (lw.qkv_bf16.valid() && lw.out_bf16.valid()))
        : ((lw.q.d_packed && lw.k.d_packed && lw.v.d_packed && lw.o.d_packed) ||
           (lw.q_bf16.valid() && lw.k_bf16.valid() && lw.v_bf16.valid() &&
            lw.o_bf16.valid()));
    const bool mlp_ok =
        (lw.mlp_gate.d_packed && lw.mlp_up.d_packed && lw.mlp_down.d_packed) ||
        (lw.mlp_gate_bf16.valid() && lw.mlp_up_bf16.valid() &&
         lw.mlp_down_bf16.valid());
    lw.loaded = attn_ok && mlp_ok && lw.d_input_norm && lw.d_post_norm;
    if (!lw.loaded)
        log::error("[qwen_load] layer weights incomplete; layer marked not loaded");
    return cudaSuccess;
}

} // namespace

bool LoadQwenPinnedWeights(const std::string &output_root,
                           QwenPinnedWeights &pw, cudaStream_t stream)
{
    namespace fs = std::filesystem;

    // Idempotent re-load: drop any previously uploaded set first (Free() is
    // safe on a nulled/empty set), so calling Load twice without an explicit
    // Free() in between cannot leak the old device allocations.
    pw.Free();

    const auto t0 = std::chrono::steady_clock::now();

    auto pinned_dir = fs::path(output_root) / "pinned";
    if (!fs::exists(pinned_dir))
        pinned_dir = fs::path(output_root) / "pinned";
    if (!fs::exists(pinned_dir)) {
        log::error("[qwen_load] no pinned dir under " + output_root);
        return false;
    }

    auto idx = fs::path(output_root) / "model.index.json";
    if (fs::exists(idx)) {
        pw.top = load_qwen_topology(idx.string());
        if (!pw.top.error_msg.empty()) {
            log::error("[qwen_load] topology error in " + idx.string()
                       + ": " + pw.top.error_msg);
            return false;
        }
    }

    // Drains the stream on every error exit below so pinned staging never
    // dies while a DMA transfer is still in flight.
    StreamDrain drain{stream};

    fastload::PinnedStagingRing ring;
    if (!ring.ok()) return false;
    std::uint64_t &bytes_acc = pw.resident_bytes;
    bytes_acc = 0;

    // Global raw (final norm).
    if (fs::exists(pinned_dir / "global.arrow")) {
        auto raw_res = LoadTensorBatchViews(pinned_dir / "global.arrow");
        if (!raw_res.ok()) {
            log::error("[qwen_load] global.arrow read failed: " +
                       raw_res.status().ToString());
            pw.Free();
            return false;
        }
        auto *fn = fastload::FindTensorSuffix(*raw_res, "norm.weight");
        if (fn && fn->rank > 0) {
            int64_t n = fn->shape[0];
            pw.final_norm_size = static_cast<int>(n);
            cudaError_t e = cudaMalloc(&pw.d_final_norm,
                                        static_cast<size_t>(n) * sizeof(__half));
            if (e != cudaSuccess) { pw.Free(); return false; }
            if (fn->dtype == "F32") {
                std::vector<__half> h(static_cast<size_t>(n));
                const float *src =
                    reinterpret_cast<const float *>(fn->data);
                for (int64_t i = 0; i < n; ++i)
                    h[static_cast<size_t>(i)] = __float2half(src[i]);
                e = cudaMemcpyAsync(pw.d_final_norm, h.data(),
                                    static_cast<size_t>(n) * sizeof(__half),
                                    cudaMemcpyHostToDevice, stream);
            } else {
                e = ring.UploadBf16AsFp16(fn->data, n, pw.d_final_norm,
                                          stream, bytes_acc);
            }
            if (e != cudaSuccess) { pw.Free(); return false; }
        }
    }
    // Global NVFP4 (embed + head).
    if (fs::exists(pinned_dir / "global_nvfp4.arrow")) {
        auto nv_res = LoadDenseNvfp4BatchViews(pinned_dir / "global_nvfp4.arrow");
        if (!nv_res.ok()) {
            log::error("[qwen_load] global_nvfp4.arrow read failed: " +
                       nv_res.status().ToString());
            pw.Free();
            return false;
        }
        cudaError_t e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(*nv_res, "embed_tokens.weight"),
                                          pw.embed, stream, ring, bytes_acc, nullptr);
        if (e == cudaSuccess)
            e = UploadNvfp4Weight(fastload::FindNvfp4Suffix(*nv_res, "lm_head.weight"),
                                  pw.head, stream, ring, bytes_acc, nullptr);
        if (e != cudaSuccess) { pw.Free(); return false; }
    }

    // Global dense edges: a bf16 tree has no global_nvfp4.arrow, so embed and
    // head have to become resident some other way or a decode step has no
    // table to gather from and no matrix to project the logits with.
    if (pw.embed.d_packed == nullptr && pw.head.d_packed == nullptr &&
        fs::exists(pinned_dir / "global.arrow")) {
      {   // scoped: the views must die before the pages can be released
        auto raw_res = LoadTensorBatchViews(pinned_dir / "global.arrow");
        if (!raw_res.ok()) {
            log::error("[qwen_load] global.arrow read failed: " +
                       raw_res.status().ToString());
            pw.Free();
            return false;
        }
        struct EdgeJob {
            const char *suffix;
            gemv::DenseWeight *out;
        };
        const EdgeJob edges[2] = {
            {"embed_tokens.weight", &pw.embed_bf16},
            {"lm_head.weight", &pw.head_bf16},
        };
        std::vector<UploadJob> ejobs;
        std::vector<const EdgeJob *> owners;
        for (const auto &ej : edges) {
            const auto *t = fastload::FindTensorSuffix(*raw_res, ej.suffix);
            if (t == nullptr || t->rank < 2) continue;
            ejobs.push_back({t, const_cast<void **>(&ej.out->d_data),
                             CvKind::kBf16Raw});
            owners.push_back(&ej);
        }
        if (!ejobs.empty()) {
            cudaError_t e = fastload::RunUploadJobs(
                std::move(ejobs), &pw.d_arena_bf16, &pw.arena_bytes_bf16,
                stream, ring, bytes_acc, nullptr);
            if (e != cudaSuccess) { pw.Free(); return false; }
            for (const auto *o : owners) {
                const auto *t = fastload::FindTensorSuffix(*raw_res, o->suffix);
                o->out->rows = static_cast<int>(t->shape[0]);
                o->out->cols = static_cast<int>(t->shape[1]);
                o->out->dtype = gemv::LxDtype::kBF16;
            }
            log::info(absl::StrCat("[qwen_load] dense edges: embed ",
                                   pw.embed_bf16.rows, "x",
                                   pw.embed_bf16.cols, ", head ",
                                   pw.head_bf16.rows, "x", pw.head_bf16.cols));
        }
      }   // <- views unmapped here
        // embed + lm_head are the single largest file in the tree (3.79 GiB here,
        // more than a third of the profile) and they are fully uploaded by now, so
        // their pages go back before the per-layer loop starts allocating. This is
        // the difference between a 10.24 GiB weight set fitting and not: those
        // pages come out of the same physical pool the device allocations do.
        ReleaseFilePages(pinned_dir / "global.arrow");
    }

    // Per-layer.
    int num_layers = pw.top.num_layers;
    if (num_layers <= 0) {
        // Infer from files present.
        for (auto &entry : fs::directory_iterator(pinned_dir)) {
            auto fn = entry.path().filename().string();
            if (fn.rfind("layer_", 0) == 0 && fn.find("_nvfp4") == std::string::npos) {
                int l = 0;
                const std::string layer_str = fn.substr(6, fn.find('.') - 6);
                if (!absl::SimpleAtoi(layer_str, &l)) continue;
                num_layers = std::max(num_layers, l + 1);
            }
        }
    }

    pw.layers.resize(static_cast<size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l) {
        std::string raw_name = absl::StrCat("layer_", l, ".arrow");
        std::string nv_name  = absl::StrCat("layer_", l, "_nvfp4.arrow");
        if (!fs::exists(pinned_dir / raw_name)) continue;

        // The views are scoped so they DIE before the pages are released: a page
        // that is still mapped cannot be handed back, and POSIX_FADV_DONTNEED
        // does not touch mapped pages at all. The first version of this fix asked
        // for the pages with the views alive and the release did nothing
        // (measured: still `out of memory` at layer 26 of 32).
        {
            auto raw = LoadTensorBatchViews(pinned_dir / raw_name);
            if (!raw.ok()) {
                log::error("[qwen_load] " + raw_name + " read failed: " +
                           raw.status().ToString());
                continue;
            }
            DenseNvfp4BatchViews nv;
            if (fs::exists(pinned_dir / nv_name)) {
                auto nv_res = LoadDenseNvfp4BatchViews(pinned_dir / nv_name);
                if (nv_res.ok()) nv = std::move(*nv_res);
            }

            bool is_linear = true;
            if (l < static_cast<int>(pw.top.layer_types.size()))
                is_linear = pw.top.layer_types[static_cast<size_t>(l)] == "linear_attention";

            cudaError_t lerr = LoadLayer(*raw, nv, pw.layers[static_cast<size_t>(l)],
                                         stream, ring, bytes_acc, is_linear, l);
            if (lerr != cudaSuccess) {
                pw.Free();
                return false;
            }
        }   // <- views unmapped here, so the release below can actually work

        // The layer's bytes now live on the device, so the file pages behind them
        // are dead weight — and on a Jetson they compete for the SAME pool the
        // device allocations come from. Dropping them per layer bounds the page
        // cache at "one layer" instead of "the artifact", which is what lets a
        // 10.24 GiB weight set fit a 10.55 GiB allocatable pool.
        ReleaseFilePages(pinned_dir / raw_name);
        if (fs::exists(pinned_dir / nv_name))
            ReleaseFilePages(pinned_dir / nv_name);
    }

    // Resident footprint = every byte uploaded through the ring / host paths
    // (global norm + embed/head + per-layer arenas + NVFP4 blocks).
    pw.resident_bytes = bytes_acc;

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    const double gib =
        static_cast<double>(pw.resident_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double gibs = (ms > 0.0) ? (gib / (ms / 1000.0)) : 0.0;
    log::info(absl::StrCat("[qwen_load] pinned weights: ",
                           pw.resident_bytes >> 20, " MiB in ",
                           static_cast<int>(ms + 0.5), " ms (", gibs,
                           " GiB/s)"));

    return true;
}

} // namespace lsxcommon::qwen
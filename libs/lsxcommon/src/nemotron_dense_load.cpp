#include "lsxcommon/nemotron_dense_load.h"

#include "lsxcommon/nemotron_dense_convert.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include "fast_load_internal.h"
#include "lsxcommon/log.h"
#include "lsxcommon/schema.h"

namespace lsxcommon {
namespace nemotron_decision {

namespace fs = std::filesystem;

void NemotronDecisionLayerWeights::Free()
{
    if (d_arena != nullptr) {
        // The two norm vectors are slices of the arena RunUploadJobs allocated;
        // freeing them individually would be an invalid cudaFree (and leave a
        // sticky CUDA error for the next allocation).
        cudaFree(d_arena);
        d_arena = nullptr;
        arena_bytes = 0;
        d_input_norm = nullptr;
        d_post_norm = nullptr;
        norm_size = 0;
    } else {
        cudaFree(d_input_norm);
        cudaFree(d_post_norm);
        d_input_norm = nullptr;
        d_post_norm = nullptr;
        norm_size = 0;
    }
    q.Free();
    k.Free();
    v.Free();
    o.Free();
    gate.Free();
    up.Free();
    down.Free();
    q_res.Free();
    k_res.Free();
    v_res.Free();
    o_res.Free();
    gate_res.Free();
    up_res.Free();
    down_res.Free();
    // Stored (int8-w8a16) projections are slices of one arena; clear the
    // handles first, then release the arena that owns their memory.
    q_dense = gemv::DenseWeight{};
    k_dense = gemv::DenseWeight{};
    v_dense = gemv::DenseWeight{};
    o_dense = gemv::DenseWeight{};
    gate_dense = gemv::DenseWeight{};
    up_dense = gemv::DenseWeight{};
    down_dense = gemv::DenseWeight{};
    if (d_arena_dense != nullptr) {
        cudaFree(d_arena_dense);
        d_arena_dense = nullptr;
        arena_bytes_dense = 0;
    }
    loaded = false;
}

void NemotronDecisionPinnedWeights::Free()
{
    cudaFree(d_embed_f16);
    cudaFree(d_head_f16);
    cudaFree(d_final_norm);
    d_embed_f16 = nullptr;
    d_head_f16 = nullptr;
    d_final_norm = nullptr;
    embed_rows = embed_cols = head_rows = head_cols = 0;
    final_norm_size = 0;
    for (auto &l : layers) l.Free();
    layers.clear();
    resident_bytes = 0;
}

namespace {

cudaError_t LoadLayer(const TensorBatchViews &raw,
                      const DenseNvfp4BatchViews &nv,
                      const NemotronDecisionTopology &,
                      NemotronDecisionLayerWeights &lw,
                      cudaStream_t stream, fastload::PinnedStagingRing &ring,
                      std::uint64_t &bytes_acc, int layer, std::string *error)
{
    auto *in_norm = fastload::FindTensorSuffix(raw, "input_layernorm.weight");
    auto *post_norm =
        fastload::FindTensorSuffix(raw, "post_attention_layernorm.weight");
    if (in_norm == nullptr || post_norm == nullptr) {
        if (error) *error = "layer norms missing from raw plane";
        return cudaErrorInvalidValue;
    }
    if (in_norm->rank > 0)
        lw.norm_size = static_cast<int>(in_norm->shape[0]);

    std::vector<fastload::UploadJob> jobs = {
        {in_norm, reinterpret_cast<void **>(&lw.d_input_norm),
         fastload::CvKind::kBf16ToHalf, nullptr, nullptr},
        {post_norm, reinterpret_cast<void **>(&lw.d_post_norm),
         fastload::CvKind::kBf16ToHalf, nullptr, nullptr},
    };
    cudaError_t e = fastload::RunUploadJobs(std::move(jobs), &lw.d_arena,
                                            &lw.arena_bytes, stream, ring,
                                            bytes_acc, error);
    if (e != cudaSuccess) return e;

    const bool has_nvfp4 = !nv.records.empty();
    if (!has_nvfp4) {
        // Stored encoding (`int8-w8a16`): the projections live in the raw plane
        // as I8 codes + `<name>.scale` F32 row scales. Upload all seven pairs
        // through the shared appender so codes and scales land in one arena and
        // a handle can never carry codes without scales.
        struct StoredJob {
            const char *suffix;
            gemv::DenseWeight *out;
        };
        const StoredJob stored_jobs[] = {
            {"self_attn.q_proj.weight", &lw.q_dense},
            {"self_attn.k_proj.weight", &lw.k_dense},
            {"self_attn.v_proj.weight", &lw.v_dense},
            {"self_attn.o_proj.weight", &lw.o_dense},
            {"mlp.gate_proj.weight", &lw.gate_dense},
            {"mlp.up_proj.weight", &lw.up_dense},
            {"mlp.down_proj.weight", &lw.down_dense},
        };
        std::vector<fastload::UploadJob> djobs;
        for (const auto &sj : stored_jobs) {
            if (!fastload::AppendStoredPlaneJobs(raw, sj.suffix, sj.out,
                                                 djobs)) {
                if (error)
                    *error = absl::StrCat("layer ", layer,
                                          ": stored plane '", sj.suffix,
                                          "' missing or invalid (I8 codes + "
                                          "F32 row scales)");
                return cudaErrorInvalidValue;
            }
        }
        e = fastload::RunUploadJobs(std::move(djobs), &lw.d_arena_dense,
                                    &lw.arena_bytes_dense, stream, ring,
                                    bytes_acc, error);
        if (e != cudaSuccess) return e;
    } else {
        auto upload = [&](const char *suffix,
                          lsx_nvfp4::LsxNvfp4Weight &w) -> cudaError_t {
            const auto *view = fastload::FindNvfp4Suffix(nv, suffix);
            if (view == nullptr) {
                if (error)
                    *error = absl::StrCat("layer ", layer,
                                          ": NVFP4 plane missing: ", suffix);
                return cudaErrorInvalidValue;
            }
            return fastload::UploadNvfp4Weight(view, w, stream, ring,
                                               bytes_acc, error);
        };
        if ((e = upload("self_attn.q_proj.weight", lw.q)) != cudaSuccess)
            return e;
        if ((e = upload("self_attn.k_proj.weight", lw.k)) != cudaSuccess)
            return e;
        if ((e = upload("self_attn.v_proj.weight", lw.v)) != cudaSuccess)
            return e;
        if ((e = upload("self_attn.o_proj.weight", lw.o)) != cudaSuccess)
            return e;
        if ((e = upload("mlp.gate_proj.weight", lw.gate)) != cudaSuccess)
            return e;
        if ((e = upload("mlp.up_proj.weight", lw.up)) != cudaSuccess) return e;
        if ((e = upload("mlp.down_proj.weight", lw.down)) != cudaSuccess)
            return e;

        // Residual planes are optional as a set: a tree written before the
        // residual existed has none and must keep loading, but a tree that
        // carries some `.res` records must carry all seven — a half-residual
        // layer would silently change the decision values.
        bool any_residual = false;
        for (const auto &r : nv.records) {
            if (r.name.size() >= 4 &&
                r.name.compare(r.name.size() - 4, 4, ".res") == 0) {
                any_residual = true;
                break;
            }
        }
        auto upload_res = [&](const char *suffix,
                              lsx_nvfp4::LsxNvfp4Weight &w) -> cudaError_t {
            const auto *view = fastload::FindNvfp4Suffix(nv, suffix);
            if (view == nullptr) {
                if (!any_residual) return cudaSuccess;  // legacy tree
                if (error)
                    *error = absl::StrCat(
                        "layer ", layer,
                        ": residual plane missing: ", suffix);
                return cudaErrorInvalidValue;
            }
            return fastload::UploadNvfp4Weight(view, w, stream, ring,
                                               bytes_acc, error);
        };
        if ((e = upload_res("self_attn.q_proj.weight.res", lw.q_res)) !=
            cudaSuccess)
            return e;
        if ((e = upload_res("self_attn.k_proj.weight.res", lw.k_res)) !=
            cudaSuccess)
            return e;
        if ((e = upload_res("self_attn.v_proj.weight.res", lw.v_res)) !=
            cudaSuccess)
            return e;
        if ((e = upload_res("self_attn.o_proj.weight.res", lw.o_res)) !=
            cudaSuccess)
            return e;
        if ((e = upload_res("mlp.gate_proj.weight.res", lw.gate_res)) !=
            cudaSuccess)
            return e;
        if ((e = upload_res("mlp.up_proj.weight.res", lw.up_res)) !=
            cudaSuccess)
            return e;
        if ((e = upload_res("mlp.down_proj.weight.res", lw.down_res)) !=
            cudaSuccess)
            return e;
    }

    // "Loaded" is encoding-agnostic: one of the two projection sets must be
    // resident. Testing only the NVFP4 handles left an int8 tree marked
    // incomplete while its weights were there (the A3.13 defect class).
    const bool nvfp4_attn = lw.q.d_packed != nullptr &&
                            lw.k.d_packed != nullptr &&
                            lw.v.d_packed != nullptr &&
                            lw.o.d_packed != nullptr;
    const bool nvfp4_mlp = lw.gate.d_packed != nullptr &&
                           lw.up.d_packed != nullptr &&
                           lw.down.d_packed != nullptr;
    const bool dense_attn = lw.q_dense.valid() && lw.k_dense.valid() &&
                            lw.v_dense.valid() && lw.o_dense.valid();
    const bool dense_mlp = lw.gate_dense.valid() && lw.up_dense.valid() &&
                           lw.down_dense.valid();
    lw.loaded = (nvfp4_attn && nvfp4_mlp) || (dense_attn && dense_mlp);
    lw.loaded = lw.loaded && lw.d_input_norm != nullptr &&
                lw.d_post_norm != nullptr;
    if (!lw.loaded && error && error->empty())
        *error = absl::StrCat("layer ", layer,
                              ": weights incomplete after upload");
    return lw.loaded ? cudaSuccess : cudaErrorInvalidValue;
}

} // namespace

bool LoadNemotronDecisionPinnedWeights(const std::string &output_root,
                                       NemotronDecisionPinnedWeights &pw,
                                       cudaStream_t stream, std::string *error)
{
    pw.Free();
    const auto t0 = std::chrono::steady_clock::now();

    const fs::path pinned_dir = fs::path(output_root) / "pinned";
    if (!fs::exists(pinned_dir)) {
        if (error) *error = "no pinned dir under " + output_root;
        return false;
    }

    const fs::path idx = fs::path(output_root) / "model.index.json";
    if (fs::exists(idx)) {
        pw.top = load_nemotron_decision_topology(idx.string());
        if (!pw.top.error_msg.empty()) {
            if (error) *error = pw.top.error_msg;
            log::error("[nemotron_decision_load] topology error in " +
                       idx.string() + ": " + pw.top.error_msg);
            return false;
        }
    } else {
        if (error) *error = "model.index.json missing under " + output_root;
        return false;
    }

    if (pw.top.error_msg.empty()) {
        if (pw.top.codec_profile != "nvfp4" &&
            pw.top.codec_profile != "int8-w8a16") {
            if (error)
                *error = "unsupported codec_profile '" + pw.top.codec_profile +
                         "' in " + idx.string();
            log::error("[nemotron_decision_load] unsupported codec_profile '" +
                       pw.top.codec_profile + "' in " + idx.string());
            return false;
        }
        log::info("[nemotron_decision_load] codec_profile=" +
                  pw.top.codec_profile);
    }

    fastload::StreamDrain drain{stream};
    fastload::PinnedStagingRing ring;
    if (!ring.ok()) {
        if (error) *error = "pinned staging ring allocation failed";
        return false;
    }
    std::uint64_t &bytes_acc = pw.resident_bytes;
    bytes_acc = 0;

    // Global plane: FP16 edges + final norm (raw BF16 records).
    {
        auto raw_res = LoadTensorBatchViews(pinned_dir / "global.arrow");
        if (!raw_res.ok()) {
            if (error)
                *error = "global.arrow read failed: " +
                         raw_res.status().ToString();
            pw.Free();
            return false;
        }
        auto upload_edge = [&](const char *suffix, __half **dst, int &rows,
                               int &cols) -> cudaError_t {
            auto *t = fastload::FindTensorSuffix(*raw_res, suffix);
            if (t == nullptr || t->rank < 2) return cudaErrorNotSupported;
            rows = static_cast<int>(t->shape[0]);
            cols = static_cast<int>(t->shape[1]);
            const int64_t n = static_cast<int64_t>(rows) * cols;
            cudaError_t e = cudaMalloc(reinterpret_cast<void **>(dst),
                                       static_cast<size_t>(n) * sizeof(__half));
            if (e != cudaSuccess) return e;
            if (t->dtype == "F32") {
                std::vector<__half> h(static_cast<size_t>(n));
                const float *src = reinterpret_cast<const float *>(t->data);
                for (int64_t i = 0; i < n; ++i)
                    h[static_cast<size_t>(i)] = __float2half(src[i]);
                return cudaMemcpyAsync(*dst, h.data(),
                                       static_cast<size_t>(n) * sizeof(__half),
                                       cudaMemcpyHostToDevice, stream);
            }
            return ring.UploadBf16AsFp16(t->data, n, *dst, stream, bytes_acc);
        };
        cudaError_t ee = upload_edge("embed_tokens.weight", &pw.d_embed_f16,
                                     pw.embed_rows, pw.embed_cols);
        if (ee == cudaSuccess)
            ee = upload_edge("lm_head.weight", &pw.d_head_f16, pw.head_rows,
                             pw.head_cols);
        if (ee != cudaSuccess && ee != cudaErrorNotSupported) {
            if (error) *error = "edge upload failed";
            pw.Free();
            return false;
        }
        auto *fn = fastload::FindTensorSuffix(*raw_res, "model.norm.weight");
        if (fn == nullptr || fn->rank < 1) {
            if (error) *error = "model.norm.weight missing from global plane";
            pw.Free();
            return false;
        }
        const int64_t n = fn->shape[0];
        pw.final_norm_size = static_cast<int>(n);
        cudaError_t e = cudaMalloc(&pw.d_final_norm,
                                   static_cast<size_t>(n) * sizeof(__half));
        if (e != cudaSuccess) {
            pw.Free();
            return false;
        }
        if (fn->dtype == "F32") {
            std::vector<__half> h(static_cast<size_t>(n));
            const float *src = reinterpret_cast<const float *>(fn->data);
            for (int64_t i = 0; i < n; ++i)
                h[static_cast<size_t>(i)] = __float2half(src[i]);
            e = cudaMemcpyAsync(pw.d_final_norm, h.data(),
                                static_cast<size_t>(n) * sizeof(__half),
                                cudaMemcpyHostToDevice, stream);
        } else {
            e = ring.UploadBf16AsFp16(fn->data, n, pw.d_final_norm, stream,
                                      bytes_acc);
        }
        if (e != cudaSuccess) {
            if (error) *error = "final norm upload failed";
            pw.Free();
            return false;
        }
    }

    if (pw.d_embed_f16 == nullptr || pw.d_head_f16 == nullptr ||
        pw.d_final_norm == nullptr) {
        if (error) *error = "edges or final norm missing from global plane";
        pw.Free();
        return false;
    }

    const int num_layers = pw.top.num_layers;
    if (num_layers <= 0) {
        if (error) *error = "topology declares no layers";
        pw.Free();
        return false;
    }
    const bool int8_tree = pw.top.codec_profile == "int8-w8a16";
    pw.layers.resize(static_cast<size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l) {
        const std::string raw_name =
            absl::StrCat("layer_", l, ".arrow");
        const std::string nv_name =
            absl::StrCat("layer_", l, "_nvfp4.arrow");
        if (!fs::exists(pinned_dir / raw_name)) {
            if (error)
                *error = absl::StrCat("layer ", l, " raw plane missing");
            pw.Free();
            return false;
        }
        if (int8_tree && fs::exists(pinned_dir / nv_name)) {
            if (error)
                *error = absl::StrCat("layer ", l,
                                      ": int8-w8a16 tree holds an NVFP4 plane");
            pw.Free();
            return false;
        }
        if (!int8_tree && !fs::exists(pinned_dir / nv_name)) {
            if (error)
                *error = absl::StrCat("layer ", l, " NVFP4 plane missing");
            pw.Free();
            return false;
        }
        auto raw = LoadTensorBatchViews(pinned_dir / raw_name);
        if (!raw.ok()) {
            if (error)
                *error = raw_name + " read failed: " + raw.status().ToString();
            pw.Free();
            return false;
        }
        DenseNvfp4BatchViews nv;
        if (!int8_tree) {
            auto nv_res = LoadDenseNvfp4BatchViews(pinned_dir / nv_name);
            if (!nv_res.ok()) {
                if (error)
                    *error =
                        nv_name + " read failed: " + nv_res.status().ToString();
                pw.Free();
                return false;
            }
            nv = std::move(*nv_res);
        }
        cudaError_t e = LoadLayer(*raw, nv, pw.top,
                                  pw.layers[static_cast<size_t>(l)], stream,
                                  ring, bytes_acc, l, error);
        if (e != cudaSuccess) {
            pw.Free();
            return false;
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    log::info(absl::StrCat("[nemotron_decision_load] pinned weights: ",
                           pw.resident_bytes >> 20, " MiB in ",
                           static_cast<int>(ms + 0.5), " ms"));
    return true;
}

} // namespace nemotron_decision
} // namespace lsxcommon

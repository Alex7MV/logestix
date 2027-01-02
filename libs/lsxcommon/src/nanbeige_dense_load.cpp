#include "lsxcommon/nanbeige_dense_load.h"

#include "lsxcommon/log.h"
#include "lsxcommon/nanbeige_dense_convert.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include "fast_load_internal.h"

namespace lsxcommon {
namespace nanbeige {

namespace fs = std::filesystem;

void NanbeigeLayerWeights::Free()
{
    cudaFree(d_arena_norm);
    d_arena_norm = nullptr;
    arena_norm_bytes = 0;
    d_input_norm = nullptr;
    d_post_norm = nullptr;
    norm_size = 0;
    cudaFree(d_arena_planes);
    d_arena_planes = nullptr;
    arena_planes_bytes = 0;
    q = gemv::DenseWeight{};
    k = gemv::DenseWeight{};
    v = gemv::DenseWeight{};
    o = gemv::DenseWeight{};
    gate = gemv::DenseWeight{};
    up = gemv::DenseWeight{};
    down = gemv::DenseWeight{};
    loaded = false;
}

void NanbeigePinnedWeights::Free()
{
    d_embed_f16 = nullptr;
    d_head_f16 = nullptr;
    embed_rows = embed_cols = head_rows = head_cols = 0;
    d_final_norm = nullptr;
    final_norm_size = 0;
    cudaFree(d_arena_globals);
    d_arena_globals = nullptr;
    arena_globals_bytes = 0;
    for (auto &l : layers) l.Free();
    layers.clear();
    resident_bytes = 0;
}

namespace {

using fastload::CvKind;

CvKind NormKind(const TensorView *t)
{
    return (t && t->dtype == "F32") ? CvKind::kF32ToHalf : CvKind::kBf16ToHalf;
}

cudaError_t UploadLayerNorms(const TensorBatchViews &raw,
                             NanbeigeLayerWeights &lw, cudaStream_t stream,
                             fastload::PinnedStagingRing &ring,
                             std::uint64_t &bytes_acc, std::string *error)
{
    const auto *in_norm = fastload::FindTensorSuffix(raw, "input_layernorm.weight");
    const auto *post_norm =
        fastload::FindTensorSuffix(raw, "post_attention_layernorm.weight");
    if (!in_norm || !post_norm || in_norm->rank != 1 || post_norm->rank != 1) {
        if (error) *error = "layer is missing its RMSNorm gains";
        return cudaErrorInvalidValue;
    }
    lw.norm_size = static_cast<int>(in_norm->shape[0]);
    if (post_norm->shape[0] != lw.norm_size) {
        if (error) *error = "input/post norm sizes disagree";
        return cudaErrorInvalidValue;
    }
    std::vector<fastload::UploadJob> jobs = {
        {in_norm, reinterpret_cast<void **>(&lw.d_input_norm), NormKind(in_norm),
         nullptr, nullptr},
        {post_norm, reinterpret_cast<void **>(&lw.d_post_norm),
         NormKind(post_norm), nullptr, nullptr},
    };
    return fastload::RunUploadJobs(std::move(jobs), &lw.d_arena_norm,
                                   &lw.arena_norm_bytes, stream, ring,
                                   bytes_acc, error);
}

cudaError_t UploadLayerPlanes(const TensorBatchViews &raw,
                              NanbeigeLayerWeights &lw, cudaStream_t stream,
                              fastload::PinnedStagingRing &ring,
                              std::uint64_t &bytes_acc, std::string *error)
{
    const std::pair<const char *, gemv::DenseWeight *> planes[] = {
        {"self_attn.q_proj.weight", &lw.q},
        {"self_attn.k_proj.weight", &lw.k},
        {"self_attn.v_proj.weight", &lw.v},
        {"self_attn.o_proj.weight", &lw.o},
        {"mlp.gate_proj.weight", &lw.gate},
        {"mlp.up_proj.weight", &lw.up},
        {"mlp.down_proj.weight", &lw.down},
    };
    std::vector<fastload::UploadJob> jobs;
    for (const auto &p : planes) {
        const auto *t = fastload::FindTensorSuffix(raw, p.first);
        if (t == nullptr || t->rank < 2) {
            if (error)
                *error = absl::StrCat("missing projection '", p.first, "'");
            return cudaErrorInvalidValue;
        }
        if (!fastload::AppendStoredPlaneJobs(raw, p.first, p.second, jobs)) {
            if (error)
                *error = absl::StrCat("incomplete stored plane '", p.first,
                                      "' (missing I8/.scale pair)");
            return cudaErrorInvalidValue;
        }
    }
    return fastload::RunUploadJobs(std::move(jobs), &lw.d_arena_planes,
                                   &lw.arena_planes_bytes, stream, ring,
                                   bytes_acc, error);
}

} // namespace

bool LoadNanbeigePinnedWeights(const std::string &output_root,
                               NanbeigePinnedWeights &pw, cudaStream_t stream,
                               std::string *error)
{
    pw.Free();
    const fs::path root(output_root);
    const fs::path pinned = fs::exists(root / "pinned") ? root / "pinned" : root;

    const auto index_path = root / "model.index.json";
    NanbeigeTopology top = load_nanbeige_topology(index_path.string());
    if (!top.error_msg.empty() || top.num_layers <= 0 || top.num_loops <= 0) {
        if (error)
            *error = top.error_msg.empty() ? "invalid model.index.json topology"
                                           : top.error_msg;
        return false;
    }
    if (top.codec_profile != "int8-w8a16") {
        if (error)
            *error = absl::StrCat("unsupported codec profile '",
                                  top.codec_profile, "' (expected int8-w8a16)");
        return false;
    }
    pw.top = top;

    fastload::PinnedStagingRing ring;
    if (!ring.ok()) {
        if (error) *error = "pinned staging ring allocation failed";
        return false;
    }
    std::uint64_t bytes_acc = 0;

    // ── Globals: embed, untied lm_head, final gain ─────────────────────────
    {
        auto raw = LoadTensorBatchViews(pinned / "global.arrow");
        if (!raw.ok()) {
            if (error) *error = "cannot read pinned/global.arrow";
            return false;
        }
        const auto *emb = fastload::FindTensorSuffix(*raw, "embed_tokens.weight");
        const auto *head = fastload::FindTensorSuffix(*raw, "lm_head.weight");
        const auto *fn = fastload::FindTensorSuffix(*raw, "model.norm.weight");
        if (!emb || !head || emb->rank != 2 || head->rank != 2 || !fn ||
            fn->rank != 1) {
            if (error) *error = "global.arrow missing embed/lm_head/final norm";
            return false;
        }
        pw.embed_rows = static_cast<int>(emb->shape[0]);
        pw.embed_cols = static_cast<int>(emb->shape[1]);
        pw.head_rows = static_cast<int>(head->shape[0]);
        pw.head_cols = static_cast<int>(head->shape[1]);
        pw.final_norm_size = static_cast<int>(fn->shape[0]);
        std::vector<fastload::UploadJob> jobs = {
            {emb, reinterpret_cast<void **>(&pw.d_embed_f16),
             CvKind::kBf16ToHalf, nullptr, nullptr},
            {head, reinterpret_cast<void **>(&pw.d_head_f16),
             CvKind::kBf16ToHalf, nullptr, nullptr},
            {fn, reinterpret_cast<void **>(&pw.d_final_norm), NormKind(fn),
             nullptr, nullptr},
        };
        cudaError_t e = fastload::RunUploadJobs(
            std::move(jobs), &pw.d_arena_globals, &pw.arena_globals_bytes,
            stream, ring, bytes_acc, error);
        if (e != cudaSuccess) {
            pw.Free();
            return false;
        }
        if (pw.d_embed_f16 == pw.d_head_f16) {
            if (error) *error = "embed_tokens and lm_head resolve to one buffer";
            pw.Free();
            return false;
        }
    }

    // ── Layers ─────────────────────────────────────────────────────────────
    int layers_found = 0;
    for (int l = 0;; ++l) {
        if (!fs::exists(pinned / absl::StrCat("layer_", l, ".arrow"))) break;
        ++layers_found;
    }
    if (layers_found == 0) {
        if (error) *error = "no pinned/layer_N.arrow in the artifact";
        pw.Free();
        return false;
    }
    if (!SyntheticGeometryAllowed()) {
        if (layers_found != frozen::kNumLayers) {
            if (error)
                *error = absl::StrFormat("artifact has %d layer batches, the "
                                         "passport freezes %d",
                                         layers_found, frozen::kNumLayers);
            pw.Free();
            return false;
        }
    }
    pw.layers.resize(static_cast<size_t>(layers_found));
    for (int l = 0; l < layers_found; ++l) {
        NanbeigeLayerWeights &lw = pw.layers[static_cast<size_t>(l)];
        const fs::path path = pinned / absl::StrCat("layer_", l, ".arrow");
        auto raw_res = LoadTensorBatchViews(path);
        if (!raw_res.ok()) {
            if (error) *error = absl::StrCat("cannot read layer_", l, ".arrow");
            pw.Free();
            return false;
        }
        const TensorBatchViews &raw = *raw_res;
        std::string why;
        cudaError_t e = UploadLayerNorms(raw, lw, stream, ring, bytes_acc, &why);
        if (e != cudaSuccess) {
            if (error) *error = absl::StrCat("layer ", l, ": ", why);
            pw.Free();
            return false;
        }
        why.clear();
        e = UploadLayerPlanes(raw, lw, stream, ring, bytes_acc, &why);
        if (e != cudaSuccess) {
            if (error) *error = absl::StrCat("layer ", l, ": ", why);
            pw.Free();
            return false;
        }
        const bool ok = lw.q.valid() && lw.k.valid() && lw.v.valid() &&
                        lw.o.valid() && lw.gate.valid() && lw.up.valid() &&
                        lw.down.valid();
        if (!ok) {
            if (error) *error = absl::StrCat("layer ", l, ": incomplete planes");
            pw.Free();
            return false;
        }
        if (!SyntheticGeometryAllowed()) {
            const int q = frozen::kQSize, kv = frozen::kKvSize;
            const int H = frozen::kHiddenSize, I = frozen::kIntermediateSize;
            auto shape_ok = [](const gemv::DenseWeight &w, int rows, int cols) {
                return w.rows == rows && w.cols == cols &&
                       w.is_int8() && w.d_scale != nullptr;
            };
            if (!shape_ok(lw.q, q, H) || !shape_ok(lw.k, kv, H) ||
                !shape_ok(lw.v, kv, H) || !shape_ok(lw.o, H, q) ||
                !shape_ok(lw.gate, I, H) || !shape_ok(lw.up, I, H) ||
                !shape_ok(lw.down, H, I) || lw.norm_size != H) {
                if (error)
                    *error = absl::StrFormat("layer %d disagrees with the passport",
                                             l);
                pw.Free();
                return false;
            }
        }
        lw.loaded = true;
    }
    pw.resident_bytes = bytes_acc;
    return true;
}

} // namespace nanbeige
} // namespace lsxcommon

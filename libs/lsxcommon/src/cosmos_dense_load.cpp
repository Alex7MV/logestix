#include "lsxcommon/cosmos_dense_load.h"

#include "lsxcommon/cosmos_dense_convert.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <string>

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include "fast_load_internal.h"
#include "lsxcommon/log.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

namespace lsxcommon {
namespace cosmos {

namespace fs = std::filesystem;

void CosmosLayerWeights::Free()
{
    if (d_arena != nullptr) {
        cudaFree(d_arena);
        d_arena = nullptr;
        arena_bytes = 0;
    }
    cudaFree(d_input_norm);
    cudaFree(d_post_norm);
    d_input_norm = nullptr;
    d_post_norm = nullptr;
    norm_size = 0;
    qkv = gemv::DenseWeight{};
    o = gemv::DenseWeight{};
    up = gemv::DenseWeight{};
    down = gemv::DenseWeight{};
    // Every plane a load may have added, released here: a leaked plane survives
    // one Load and surfaces as an out-of-memory on the NEXT model, which is the
    // failure mode that looks like a different model's bug.
    qkv_nv.Free();
    o_nv.Free();
    up_nv.Free();
    down_nv.Free();
    qkv_res.Free();
    o_res.Free();
    up_res.Free();
    down_res.Free();
    qkv_res2.Free();
    o_res2.Free();
    up_res2.Free();
    down_res2.Free();
    loaded = false;
}

void CosmosPinnedWeights::Free()
{
    if (d_arena_globals != nullptr) {
        cudaFree(d_arena_globals);
        d_arena_globals = nullptr;
        arena_globals_bytes = 0;
    }
    cudaFree(d_final_norm);
    d_final_norm = nullptr;
    final_norm_size = 0;
    embed = gemv::DenseWeight{};
    head = gemv::DenseWeight{};
    for (auto &l : layers) l.Free();
    layers.clear();
    resident_bytes = 0;
}

namespace {

// Uploads the named 2-D planes of one batch as FP16 rows into a single arena,
// and describes each one so RunWeightGemm can be handed it without guessing.
cudaError_t UploadPlanes(
    const TensorBatchViews &raw,
    const std::vector<std::pair<const char *, gemv::DenseWeight *>> &planes,
    void **arena, size_t *arena_bytes, cudaStream_t stream,
    fastload::PinnedStagingRing &ring, std::uint64_t &bytes_acc,
    std::string *error)
{
    std::vector<fastload::UploadJob> jobs;
    for (const auto &p : planes) {
        if (p.second == nullptr) continue;
        const auto *t = fastload::FindTensorSuffix(raw, p.first);
        // `int8-w8a16` is the one encoding whose stored plane is already in the
        // form the GEMV consumes, so it goes through the shared appender (which
        // also pairs the row scales). Everything else in this family is BF16 on
        // disk, and Cosmos' GEMV contract is FP16 — the old path converts it.
        // Passing BF16 through here silently handed the kernels kBF16 bits and
        // produced fluent-looking garbage (newlines).
        if (t != nullptr && t->dtype == "I8") {
            if (!fastload::AppendStoredPlaneJobs(raw, p.first, p.second, jobs)) {
                if (error)
                    *error = absl::StrCat("incomplete int8 plane '", p.first,
                                          "' (missing or invalid row scales)");
                return cudaErrorInvalidValue;
            }
            continue;
        }
        if (t == nullptr || t->rank < 2) continue;
        p.second->dtype = gemv::LxDtype::kF16;
        p.second->rows = static_cast<int>(t->shape[0]);
        p.second->cols = static_cast<int>(t->shape[1]);
        jobs.push_back({t, const_cast<void **>(&p.second->d_data),
                        fastload::CvKind::kBf16ToHalf, nullptr, nullptr});
    }
    if (jobs.empty()) {
        if (error) *error = "no 2-D projection found in the record batch";
        return cudaErrorInvalidValue;
    }
    cudaError_t e = fastload::RunUploadJobs(std::move(jobs), arena, arena_bytes,
                                           stream, ring, bytes_acc, error);
    if (e != cudaSuccess) return e;
    return cudaSuccess;
}

// Uploads one 1-D gain (RMSNorm weight) as FP16.
cudaError_t UploadGain(const TensorBatchViews &raw, const char *suffix,
                       __half **dst, int *size, cudaStream_t stream,
                       fastload::PinnedStagingRing &ring,
                       std::uint64_t &bytes_acc, std::string *error)
{
    const auto *t = fastload::FindTensorSuffix(raw, suffix);
    if (t == nullptr || t->rank != 1) {
        if (error) *error = absl::StrCat("missing 1-D gain '", suffix, "'");
        return cudaErrorInvalidValue;
    }
    void *arena = nullptr;
    size_t arena_bytes = 0;   // RunUploadJobs dereferences this out-parameter
    void **dst_void = reinterpret_cast<void **>(dst);
    std::vector<fastload::UploadJob> jobs{
        {t, dst_void, fastload::CvKind::kBf16ToHalf}};
    cudaError_t e = fastload::RunUploadJobs(std::move(jobs), &arena,
                                           &arena_bytes, stream, ring, bytes_acc,
                                           error);
    if (e != cudaSuccess) return e;
    // One job per call, so the arena base IS the destination and Free()'s
    // cudaFree(<gain>) releases exactly that allocation.
    *size = static_cast<int>(t->shape[0]);
    return cudaSuccess;
}

} // namespace

bool LoadCosmosPinnedWeights(const std::string &output_root,
                             CosmosPinnedWeights &pw, cudaStream_t stream,
                             std::string *error)
{
    const fs::path root(output_root);
    const fs::path pinned = fs::exists(root / "pinned") ? root / "pinned" : root;

    if (!SyntheticGeometryAllowed()) {
        // The loader is the second half of the frozen-geometry gate: a passport
        // mismatch must fail the LOAD too, not only the conversion, because an
        // artifact can be produced by an older binary.
        static_assert(frozen::kHiddenSize > 0, "passport must be frozen");
    }

    pw.Free();

    // The artifact's own index is the geometry authority, then the passport
    // cross-check below. Reading it first means every later check names real
    // numbers instead of zeros.
    std::string topo_err;
    // The index sits at the ARTIFACT root; only the arrow batches live in
    // pinned/. Looking for it under pinned/ is a silent "cannot parse".
    const fs::path index_path = root / "model.index.json";
    const auto topo = LoadCosmosTopology(index_path.string(), &pw.top);
    if (!topo.ok()) {
        if (error) *error = topo.ToString();
        return false;
    }

    fastload::PinnedStagingRing ring;
    if (!ring.ok()) {
        if (error) *error = "pinned staging ring allocation failed";
        return false;
    }
    std::uint64_t bytes_acc = 0;

    // ── Globals: embed, untied lm_head, final gain ─────────────────────────
    {
        auto batch = LoadTensorBatchViews(pinned / "global.arrow");
        if (!batch.ok()) {
            if (error) *error = "cannot read pinned/global.arrow";
            return false;
        }
        const TensorBatchViews &raw = *batch;
        cudaError_t e = UploadPlanes(
            raw, {{"embed_tokens.weight", &pw.embed},
                  {"lm_head.weight", &pw.head}},
            &pw.d_arena_globals, &pw.arena_globals_bytes, stream, ring,
            bytes_acc, error);
        if (e != cudaSuccess) return false;
        // An untied checkpoint: the two planes must be separate allocations and
        // separate records. A loader that aliased them would produce plausible,
        // wrong logits with no error anywhere.
        if (pw.embed.d_data == pw.head.d_data) {
            if (error) *error = "embed_tokens and lm_head resolve to one buffer";
            return false;
        }
        e = UploadGain(raw, "norm.weight", &pw.d_final_norm,
                       &pw.final_norm_size, stream, ring, bytes_acc, error);
        if (e != cudaSuccess) return false;

        if (!SyntheticGeometryAllowed()) {
            if (pw.embed.rows != frozen::kVocabSize ||
                pw.embed.cols != frozen::kHiddenSize ||
                pw.head.rows != frozen::kVocabSize ||
                pw.final_norm_size != frozen::kHiddenSize) {
                if (error)
                    *error = absl::StrFormat(
                        "globals disagree with the passport (embed %dx%d, head "
                        "%dx%d, final gain %d; expected %dx%d/%dx%d/%d)",
                        pw.embed.rows, pw.embed.cols, pw.head.rows,
                        pw.head.cols, pw.final_norm_size, frozen::kVocabSize,
                        frozen::kHiddenSize, frozen::kVocabSize,
                        frozen::kHiddenSize, frozen::kHiddenSize);
                return false;
            }
        }
    }

    // ── Layers ─────────────────────────────────────────────────────────────
    // The layer count comes from the index-scanning pass below, not from the
    // passport: the passport check happens after, so a tree with the wrong
    // number of layers is reported as such instead of as a missing file.
    int layers_found = 0;
    for (int l = 0;; ++l) {
        const fs::path path = pinned / absl::StrCat("layer_", l, ".arrow");
        if (!fs::exists(path)) break;
        ++layers_found;
    }
    if (layers_found == 0) {
        if (error) *error = "no pinned/layer_N.arrow in the artifact";
        return false;
    }
    if (!SyntheticGeometryAllowed() && layers_found != frozen::kNumLayers) {
        if (error)
            *error = absl::StrFormat("artifact has %d layer batches, the "
                                     "passport freezes %d",
                                     layers_found, frozen::kNumLayers);
        return false;
    }

    pw.layers.resize(static_cast<size_t>(layers_found));
    for (int l = 0; l < layers_found; ++l) {
        CosmosLayerWeights &lw = pw.layers[static_cast<size_t>(l)];
        auto batch = LoadTensorBatchViews(pinned / absl::StrCat("layer_", l, ".arrow"));
        if (!batch.ok()) {
            if (error) *error = absl::StrCat("cannot read layer_", l, ".arrow");
            return false;
        }
        const TensorBatchViews &raw = *batch;
        DenseNvfp4BatchViews nv;
        bool has_nv = false;
        const fs::path nv_path = pinned / absl::StrCat("layer_", l, "_nvfp4.arrow");
        if (fs::exists(nv_path)) {
            auto nv_res = LoadDenseNvfp4BatchViews(nv_path);
            if (!nv_res.ok()) {
                if (error)
                    *error = absl::StrCat("cannot read layer_", l, "_nvfp4.arrow");
                return false;
            }
            nv = std::move(*nv_res);
            has_nv = true;
        }
        if (has_nv) {
            // The 4-bit profile: upload exactly the four projections, and leave
            // the dense handles empty — uploading both would double a resident
            // tree for one encoding, and RunWeightGemm prefers the plane anyway.
            const struct {
                const char *suffix;
                lsx_nvfp4::LsxNvfp4Weight *dst;
            } planes[] = {
                {"self_attn.qkv_proj.weight", &lw.qkv_nv},
                {"self_attn.o_proj.weight", &lw.o_nv},
                {"mlp.up_proj.weight", &lw.up_nv},
                {"mlp.down_proj.weight", &lw.down_nv},
            };
            // The residual planes are OPTIONAL by construction: a 4-bit-only tree
            // carries none, and leaving the handle null is what makes the decode
            // skip its accumulate pass instead of reading uninitialised memory.
            const struct {
                const char *suffix;
                lsx_nvfp4::LsxNvfp4Weight *dst;
            } residuals[] = {
                {"self_attn.qkv_proj.weight.res", &lw.qkv_res},
                {"self_attn.o_proj.weight.res", &lw.o_res},
                {"mlp.up_proj.weight.res", &lw.up_res},
                {"mlp.down_proj.weight.res", &lw.down_res},
                // Plane 2 of a stack. FindNvfp4Suffix returns null on a tree that
                // stops at one plane, and UploadNvfp4Weight is a no-op for null,
                // so the depth is discovered from the artifact rather than from a
                // second copy of the conversion option.
                {"self_attn.qkv_proj.weight.res2", &lw.qkv_res2},
                {"self_attn.o_proj.weight.res2", &lw.o_res2},
                {"mlp.up_proj.weight.res2", &lw.up_res2},
                {"mlp.down_proj.weight.res2", &lw.down_res2},
            };
            for (const auto &p : planes) {
                const auto *view = fastload::FindNvfp4Suffix(nv, p.suffix);
                if (view == nullptr) {
                    if (error)
                        *error = absl::StrCat("layer ", l, ": nvfp4 batch has no '",
                                              p.suffix, "' record");
                    return false;
                }
                const cudaError_t ue = fastload::UploadNvfp4Weight(
                    view, *p.dst, stream, ring, bytes_acc, error);
                if (ue != cudaSuccess) {
                    if (error)
                        *error = absl::StrCat("layer ", l, ": ", *error);
                    return false;
                }
            }
            for (const auto &p : residuals) {
                const cudaError_t ue = fastload::UploadNvfp4Weight(
                    fastload::FindNvfp4Suffix(nv, p.suffix), *p.dst, stream, ring,
                    bytes_acc, error);
                if (ue != cudaSuccess) {
                    if (error)
                        *error = absl::StrCat("layer ", l, ": ", *error);
                    return false;
                }
            }
        } else {
            cudaError_t e = UploadPlanes(
                raw,
                {{"self_attn.qkv_proj.weight", &lw.qkv},
                 {"self_attn.o_proj.weight", &lw.o},
                 {"mlp.up_proj.weight", &lw.up},
                 {"mlp.down_proj.weight", &lw.down}},
                &lw.d_arena, &lw.arena_bytes, stream, ring, bytes_acc, error);
            if (e != cudaSuccess) {
                if (error) *error = absl::StrCat("layer ", l, ": ", *error);
                return false;
            }
        }
        cudaError_t e = UploadGain(raw, "input_layernorm.weight", &lw.d_input_norm,
                                   &lw.norm_size, stream, ring, bytes_acc, error);
        if (e == cudaSuccess)
            e = UploadGain(raw, "post_attention_layernorm.weight",
                           &lw.d_post_norm, &lw.norm_size, stream, ring,
                           bytes_acc, error);
        if (e != cudaSuccess) {
            if (error) *error = absl::StrCat("layer ", l, ": ", *error);
            return false;
        }
        // Encoding-agnostic completeness: whichever encoding the tree carries,
        // all four projections must be resident. A layer that loaded three is
        // not a partial model, it is a broken artifact.
        const bool dense_ok =
            lw.qkv.valid() && lw.o.valid() && lw.up.valid() && lw.down.valid();
        const bool nv_ok = lw.qkv_nv.d_packed != nullptr &&
                           lw.o_nv.d_packed != nullptr &&
                           lw.up_nv.d_packed != nullptr &&
                           lw.down_nv.d_packed != nullptr;
        if (!dense_ok && !nv_ok) {
            if (error)
                *error = absl::StrCat("layer ", l,
                                      ": a text-pathway projection is absent");
            return false;
        }
        if (!SyntheticGeometryAllowed()) {
            const int q = frozen::kQSize;
            const int kv = frozen::kKvSize;
            // Whichever encoding this tree carries: the passport checks the SHAPE
            // of the projections, not how they are stored. Reading the dense
            // handles on an nvfp4 tree would compare zeros and refuse a
            // perfectly good artifact.
            const bool nv = lw.qkv_nv.d_packed != nullptr;
            const int r_qkv = nv ? lw.qkv_nv.rows : lw.qkv.rows;
            const int c_qkv = nv ? lw.qkv_nv.cols : lw.qkv.cols;
            const int r_o = nv ? lw.o_nv.rows : lw.o.rows;
            const int c_o = nv ? lw.o_nv.cols : lw.o.cols;
            const int r_up = nv ? lw.up_nv.rows : lw.up.rows;
            const int c_up = nv ? lw.up_nv.cols : lw.up.cols;
            const int r_dn = nv ? lw.down_nv.rows : lw.down.rows;
            const int c_dn = nv ? lw.down_nv.cols : lw.down.cols;
            if (r_qkv != q + 2 * kv || c_qkv != frozen::kHiddenSize ||
                r_o != frozen::kHiddenSize || c_o != q ||
                r_up != frozen::kIntermediateSize ||
                c_up != frozen::kHiddenSize || r_dn != frozen::kHiddenSize ||
                c_dn != frozen::kIntermediateSize ||
                lw.norm_size != frozen::kHiddenSize) {
                if (error)
                    *error = absl::StrFormat(
                        "layer %d disagrees with the passport (qkv %dx%d, o "
                        "%dx%d, up %dx%d, down %dx%d, gain %d; expected "
                        "%dx%d/%dx%d/%dx%d/%dx%d/%d)",
                        l, r_qkv, c_qkv, r_o, c_o, r_up, c_up, r_dn, c_dn,
                        lw.norm_size, q + 2 * kv, frozen::kHiddenSize,
                        frozen::kHiddenSize, q, frozen::kIntermediateSize,
                        frozen::kHiddenSize, frozen::kHiddenSize,
                        frozen::kIntermediateSize, frozen::kHiddenSize);
                return false;
            }
        }
        lw.loaded = true;
    }

    // Every uploaded byte counts: this number drives the governor lease and the
    // `resident:` line of lsxbenchmark --bench, so it is accumulated at the
    // allocation sites inside RunUploadJobs rather than re-derived here.
    pw.resident_bytes = bytes_acc;
    lsxcommon::log::info(absl::StrFormat(
        "[cosmos-load] %d layers, %s resident",
        layers_found, lsxcommon::FormatBytesHuman(bytes_acc).c_str()));
    return true;
}

} // namespace cosmos
} // namespace lsxcommon

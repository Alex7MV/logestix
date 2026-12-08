#include "lsxcommon/gemma_dense_load.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <arrow/ipc/reader.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <absl/strings/str_cat.h>

#include "fast_load_internal.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/gemma_dense_convert.h"
#include "lsxcommon/log.h"
#include "lsxcommon/schema.h"

namespace lsxcommon {
namespace gemma_dense {

namespace fs = std::filesystem;

// ── Passport gates (shared by every dense Gemma-4 member) ──────────────────

// A missing required field is a parse failure, not a defaulted value: one
// topology struct serves every dense Gemma-4 size, so "the default" would be a
// sibling's geometry and the tree would spread out at the wrong width. Both
// parsers (the checkpoint's config.json and the converted model.index.json)
// call this.
std::string ValidateGemmaDenseTopology(const GemmaDenseTopology &top,
                                       bool kv_heads_derivable)
{
    std::string out;
    const auto need = [&out](const char *field, int v) {
        if (v > 0) return;
        out += absl::StrCat("required geometry field '", field,
                            "' is missing or non-positive (", v, ")\n");
    };
    need("num_layers", top.num_layers);
    need("hidden_size", top.hidden_size);
    need("intermediate_size", top.intermediate_size);
    need("vocab_size", top.vocab_size);
    need("num_attention_heads", top.num_attention_heads);
    need("num_key_value_heads", top.num_key_value_heads);
    // medgemma-2-E4B ships `num_global_key_value_heads: null`; the converter
    // derives it from a full layer's k_proj row count and re-runs this gate
    // with kv_heads_derivable == false. Everything else must state it.
    if (!kv_heads_derivable)
        need("num_global_key_value_heads", top.num_global_key_value_heads);
    need("head_dim", top.head_dim);
    need("global_head_dim", top.global_head_dim);
    return out;
}

// The gate takes the numbers as data, so one implementation serves the 12B and
// the 31B: each class passes its own `frozen::kFrozen`, and a converted tree is
// accepted only by the passport it actually describes. Every difference is
// reported, not just the first — a tree that is wrong twice must not need two
// runs to discover.
std::string GemmaDenseGeometryMismatch(const GemmaDenseFrozen &f,
                                       const GemmaDenseTopology &top)
{
    std::string out;
    const auto add = [&out](const char *field, auto expect, auto got) {
        if (expect == got) return;
        out += absl::StrCat(field, ": passport ", expect, " != tree ", got, "\n");
    };
    add("num_layers", f.num_layers, top.num_layers);
    add("hidden_size", f.hidden_size, top.hidden_size);
    add("intermediate_size", f.intermediate_size, top.intermediate_size);
    add("vocab_size", f.vocab_size, top.vocab_size);
    add("num_attention_heads", f.num_attention_heads, top.num_attention_heads);
    add("num_key_value_heads", f.num_key_value_heads, top.num_key_value_heads);
    add("num_global_key_value_heads", f.num_global_key_value_heads,
        top.num_global_key_value_heads);
    add("head_dim", f.head_dim, top.head_dim);
    add("global_head_dim", f.global_head_dim, top.global_head_dim);
    add("sliding_window", f.sliding_window, top.sliding_window);
    add("rms_norm_eps", static_cast<float>(f.rms_norm_eps), top.rms_norm_eps);
    add("rope_theta_sliding", static_cast<float>(f.rope_theta_sliding),
        top.rope_theta_sliding);
    add("rope_theta_full", static_cast<float>(f.rope_theta_full),
        top.rope_theta_full);
    add("partial_rotary_factor", static_cast<float>(f.partial_rotary_factor),
        top.partial_rotary_factor);
    add("final_logit_softcapping", static_cast<float>(f.final_logit_softcapping),
        top.final_logit_softcapping);

    // The hybrid pattern is the most-missed field of a Gemma-4 checkpoint: a
    // tree whose layer_types disagrees with the passport's period decodes with
    // a sliding band where it needs full attention (or the reverse), and every
    // downstream number stays plausible.
    if (f.full_layer_period > 0 &&
        static_cast<int>(top.layer_types.size()) == top.num_layers) {
        for (int l = 0; l < top.num_layers; ++l) {
            const bool expect_full = (l + 1) % f.full_layer_period == 0;
            if (top.IsFull(l) == expect_full) continue;
            out += absl::StrCat("layer_types[", l, "]: passport ",
                                expect_full ? "full_attention"
                                            : "sliding_attention",
                                " != tree ",
                                top.layer_types[static_cast<size_t>(l)], "\n");
        }
    }

    // The two optional mechanisms. They are NOT cosmetic: a tree converted with
    // PLE handed to a passport without it decodes a model whose per-layer
    // residual stream is missing, and a KV-sharing tree handed to a passport
    // that expects per-layer projections has 18 layers reading an empty cache.
    add("hidden_size_per_layer_input", f.hidden_size_per_layer_input,
        top.hidden_size_per_layer_input);
    add("num_kv_shared_layers", f.num_kv_shared_layers,
        top.num_kv_shared_layers);
    add("attention_k_eq_v", f.attention_k_eq_v, top.attention_k_eq_v);
    return out;
}

// sqrt(hidden_size) cast to bf16 — what Gemma4TextScaledWordEmbedding actually
// multiplies by. Round-to-nearest-even on the low 16 mantissa bits, i.e. exactly
// what `bf16(sqrt(float(hidden)))` does upstream.
float GemmaDenseEmbedScale(int hidden_size)
{
    if (hidden_size <= 0) return 1.0f;
    float exact = std::sqrt(static_cast<float>(hidden_size));
    std::uint32_t bits = 0;
    std::memcpy(&bits, &exact, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    bits &= 0xFFFF0000u;
    float rounded = 0.0f;
    std::memcpy(&rounded, &bits, sizeof(rounded));
    return rounded;
}

namespace {

using fastload::PinnedStagingRing;

const lsxcommon::TensorView *FindTensor(
    const std::vector<lsxcommon::TensorView> &tensors,
    const std::string &suffix)
{
    for (const auto &t : tensors) {
        if (t.name.size() >= suffix.size() &&
            t.name.compare(t.name.size() - suffix.size(), suffix.size(),
                           suffix) == 0)
            return &t;
    }
    return nullptr;
}

// Zero-copy: the returned views point into the mapping and own it through
// their keepalive, so the loader uploads straight from the page cache.
arrow::Result<lsxcommon::TensorBatchViews> LoadArrowFile(const std::string &path)
{
    return lsxcommon::LoadTensorBatchViews(path);
}

// BF16 host bits -> F32 host (exact: BF16 is a truncated F32).
std::vector<float> Bf16BytesToF32(const std::uint8_t *data, int64_t numel)
{
    std::vector<float> out(static_cast<size_t>(numel));
    for (int64_t i = 0; i < numel; ++i) {
        std::uint32_t wide =
            static_cast<std::uint32_t>(data[static_cast<size_t>(i) * 2]) |
            (static_cast<std::uint32_t>(
                 data[static_cast<size_t>(i) * 2 + 1])
             << 8);
        wide <<= 16;
        std::memcpy(&out[static_cast<size_t>(i)], &wide, 4);
    }
    return out;
}

cudaError_t UploadF32(const float *host, int64_t n, float **d_out,
                      cudaStream_t stream, PinnedStagingRing &ring,
                      std::uint64_t &bytes_acc)
{
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    float *d = nullptr;
    cudaError_t e = cudaMalloc(&d, bytes);
    if (e != cudaSuccess) return e;
    e = ring.UploadRaw(host, d, bytes, stream, bytes_acc);
    if (e != cudaSuccess) {
        cudaFree(d);
        return e;
    }
    *d_out = d;
    return cudaSuccess;
}

cudaError_t LoadGlobal(const fs::path &pinned_dir, GemmaDensePinnedWeights &pw,
                       cudaStream_t stream, std::uint64_t &bytes_acc)
{
    auto tensors_res = LoadArrowFile((pinned_dir / "global.arrow").string());
    if (!tensors_res.ok()) {
        log::error("[gemma_dense_load] ERROR loading global.arrow: " +
                   tensors_res.status().ToString());
        return cudaErrorInvalidValue;
    }
    const auto &tensors = tensors_res->tensors;

    PinnedStagingRing ring;
    if (!ring.ok()) return cudaErrorMemoryAllocation;

    // Tied NVFP4 embed / lm_head table (global_nvfp4.arrow, the shared
    // 6-column DenseNvfp4 schema).
    //
    // ABSENT on an `int8-w8a16` tree by design: that profile writes its tables
    // into global.arrow as I8 codes with per-row F32 scales and has no 4-bit
    // layout at all. Requiring the file "because every tree has one" would make
    // the profile unloadable — which is exactly what the loader test caught.
    bool have_embed = false;
    auto nv_res = LoadDenseNvfp4BatchViews(pinned_dir / "global_nvfp4.arrow");
    if (!nv_res.ok()) {
        const bool absent = !fs::exists(pinned_dir / "global_nvfp4.arrow");
        if (!absent) {
            log::error("[gemma_dense_load] ERROR loading global_nvfp4.arrow: " +
                       nv_res.status().ToString());
            return cudaErrorInvalidValue;
        }
        log::info("[gemma_dense_load] no global_nvfp4.arrow: this is a stored-"
                  "encoding tree (int8-w8a16), reading its tables from "
                  "global.arrow");
    }
    for (const auto &r : nv_res.ok() ? nv_res->records
                                     : std::vector<DenseNvfp4View>{}) {
        // Exact names: `embed_tokens_per_layer.weight` is a DIFFERENT table and
        // must not satisfy the tied-head lookup (nor be overwritten by it).
        if (r.name == "model.language_model.embed_tokens.weight") {
            const cudaError_t e = fastload::UploadNvfp4Weight(
                &r, pw.embed, stream, ring, bytes_acc, nullptr);
            if (e != cudaSuccess) {
                log::error(std::string("[gemma_dense_load] nvfp4 embed upload "
                                       "failed: ") +
                           cudaGetErrorString(e));
                return e;
            }
            pw.vocab_size = pw.embed.rows;
            pw.hidden = pw.embed.cols;
            have_embed = true;
        } else if (r.name ==
                   "model.language_model.embed_tokens_per_layer.weight") {
            const cudaError_t e = fastload::UploadNvfp4Weight(
                &r, pw.ple.embed, stream, ring, bytes_acc, nullptr);
            if (e != cudaSuccess) return e;
            pw.has_ple = true;
        } else if (r.name ==
                   "model.language_model.per_layer_model_projection.weight") {
            const cudaError_t e = fastload::UploadNvfp4Weight(
                &r, pw.ple.model_proj, stream, ring, bytes_acc, nullptr);
            if (e != cudaSuccess) return e;
        }
    }
    // ── The stored (non-NVFP4) globals ─────────────────────────────────────
    //
    // An `int8-w8a16` tree holds the tied table, the packed PLE table and the
    // PLE context projection as I8 codes plus a per-row F32 scale, all in
    // `global.arrow`, and there is no `global_nvfp4.arrow` at all. Reading them
    // here is what makes the profile loadable; the shared helper refuses a pair
    // whose companion is missing, so a half-written tree fails loudly instead of
    // decoding `code * garbage`.
    //
    // One RunUploadJobs for all three: they are the tree's largest tensors, and
    // one arena keeps Free() a single release.
    if (!have_embed) {
        // `*tensors_res` is the TensorBatchViews the Arrow mapping owns, so the
        // policy and the views stay alive for the duration of the upload.
        const auto &raw_globals = *tensors_res;
        std::vector<fastload::UploadJob> dense_jobs;
        if (fastload::AppendStoredPlaneJobs(
                raw_globals, "model.language_model.embed_tokens.weight",
                &pw.embed_dense, dense_jobs))
            have_embed = true;
        if (fastload::AppendStoredPlaneJobs(
                raw_globals,
                "model.language_model.embed_tokens_per_layer.weight",
                &pw.ple.embed_dense, dense_jobs))
            pw.has_ple = true;
        fastload::AppendStoredPlaneJobs(
            raw_globals,
            "model.language_model.per_layer_model_projection.weight",
            &pw.ple.model_proj_dense, dense_jobs);
        if (!dense_jobs.empty()) {
            void *arena = nullptr;
            size_t arena_bytes = 0;
            std::string uerr;
            const cudaError_t ge = fastload::RunUploadJobs(
                std::move(dense_jobs), &arena, &arena_bytes, stream, ring,
                bytes_acc, &uerr);
            if (ge != cudaSuccess) {
                // `uerr` carries the byte counts the helper measured; a bare
                // cudaGetErrorString here cost a probe cycle to recover
                // (2026-12-08: "out of memory (arena 0 MiB)" says nothing about
                // WHAT was requested or how much was free).
                log::error(std::string("[gemma_dense_load] stored global upload "
                                       "failed: ") + cudaGetErrorString(ge) +
                           " (arena " + std::to_string(arena_bytes >> 20) +
                           " MiB)" + (uerr.empty() ? "" : "; " + uerr));
                return ge;
            }
            pw.d_arena_dense = arena;
            pw.arena_bytes_dense = arena_bytes;
            // The globals are the LARGEST tensors of the tree (the packed PLE
            // table alone is 2.63 GiB of codes). Their pages are now redundant:
            // the weights are on the device, and this file is mmap'd, read-only.
            // Without this the loader asks for the artifact TWICE — once as page
            // cache, once as device memory — which is the whole reason this
            // board cannot load a tree that fits on paper (see the measured note
            // on ReleaseFilePages in schema.h, and the same call in
            // granite_switch/qwen/phi, the three profiles that already ship on
            // this hardware).
            ReleaseFilePages(pinned_dir / "global.arrow");
        }
        if (have_embed) {
            pw.vocab_size = pw.embed_dense.rows;
            pw.hidden = pw.embed_dense.cols;
        }
    }
    if (!have_embed) {
        log::error("[gemma_dense_load] embed_tokens.weight missing from BOTH "
                   "encodings (global_nvfp4.arrow has no triple and "
                   "global.arrow has no I8 plane with its <name>.scale)");
        return cudaErrorInvalidValue;
    }

    auto *norm = FindTensor(tensors, "model.norm.weight");
    if (!norm || norm->rank != 1 || norm->shape[0] <= 0 ||
        norm->bytes < static_cast<size_t>(norm->shape[0]) * 2) {
        log::error("[gemma_dense_load] model.norm.weight missing/malformed in "
                   "global.arrow");
        return cudaErrorInvalidValue;
    }
    {
        std::vector<lsxcommon::TensorView> views(1);
        views[0].name = norm->name;
        views[0].rank = norm->rank;
        views[0].shape = norm->shape;
        views[0].bytes = norm->bytes;
        views[0].data = norm->data;
        std::vector<fastload::UploadJob> jobs = {
            {&views[0], reinterpret_cast<void **>(&pw.d_final_norm),
             fastload::CvKind::kBf16ToHalf, nullptr, nullptr}};
        void *arena = nullptr;
        size_t arena_bytes = 0;
        const cudaError_t e = fastload::RunUploadJobs(
            std::move(jobs), &arena, &arena_bytes, stream, ring, bytes_acc,
            nullptr);
        if (e != cudaSuccess) return e;
        // The arena holds exactly the final norm; Free() releases it whole.
        pw.final_norm_arena = arena;
        pw.final_norm_arena_bytes = arena_bytes;
    }

    // PLE's global norm (ple_dim wide). Its own arena, because its width is the
    // PLE width and not the hidden size.
    if (pw.has_ple) {
        auto *pnorm = FindTensor(tensors, "per_layer_projection_norm.weight");
        if (!pnorm || pnorm->rank != 1 || pnorm->shape[0] <= 0 ||
            pnorm->bytes < static_cast<size_t>(pnorm->shape[0]) * 2) {
            log::error("[gemma_dense_load] per_layer_projection_norm.weight "
                       "missing/malformed in global.arrow");
            return cudaErrorInvalidValue;
        }
        std::vector<lsxcommon::TensorView> views(1);
        views[0].name = pnorm->name;
        views[0].rank = pnorm->rank;
        views[0].shape = pnorm->shape;
        views[0].bytes = pnorm->bytes;
        views[0].data = pnorm->data;
        std::vector<fastload::UploadJob> jobs = {
            {&views[0], reinterpret_cast<void **>(&pw.ple.d_proj_norm),
             fastload::CvKind::kBf16ToHalf, nullptr, nullptr}};
        void *arena = nullptr;
        size_t arena_bytes = 0;
        const cudaError_t e = fastload::RunUploadJobs(
            std::move(jobs), &arena, &arena_bytes, stream, ring, bytes_acc,
            nullptr);
        if (e != cudaSuccess) return e;
        pw.ple.arena = arena;
        pw.ple.arena_bytes = arena_bytes;
    }
    return cudaSuccess;
}

cudaError_t LoadLayer(const lsxcommon::TensorBatchViews &raw,
                      GemmaDenseLayerWeights &lw, float *h_layer_scalar,
                      bool kv_shared_layer, cudaStream_t stream,
                      std::uint64_t &bytes_acc)
{
    const auto &tensors = raw.tensors;
    PinnedStagingRing ring;
    if (!ring.ok()) return cudaErrorMemoryAllocation;

    // NVFP4 triple detection: "<name>.packed" + ".scales" + ".global_scale".
    struct Nvfp4Recs {
        const lsxcommon::TensorView *packed = nullptr;
        const lsxcommon::TensorView *scales = nullptr;
        const lsxcommon::TensorView *gs = nullptr;
    };
    auto gather = [&](std::string_view base) {
        Nvfp4Recs r;
        for (const auto &t : tensors) {
            const std::string suffix = std::string(base) + ".packed";
            if (t.name.size() > suffix.size() &&
                t.name.compare(t.name.size() - suffix.size(), suffix.size(),
                               suffix) == 0)
                r.packed = &t;
        }
        for (const auto &t : tensors) {
            const std::string suffix = std::string(base) + ".scales";
            if (t.name.size() > suffix.size() &&
                t.name.compare(t.name.size() - suffix.size(), suffix.size(),
                               suffix) == 0)
                r.scales = &t;
        }
        for (const auto &t : tensors) {
            const std::string suffix = std::string(base) + ".global_scale";
            if (t.name.size() > suffix.size() &&
                t.name.compare(t.name.size() - suffix.size(), suffix.size(),
                               suffix) == 0)
                r.gs = &t;
        }
        return r;
    };
    auto complete = [](const Nvfp4Recs &r) {
        return r.packed && r.scales && r.gs;
    };
    auto upload_nv = [&](const Nvfp4Recs &r,
                         lsx_nvfp4::LsxNvfp4Weight &w) -> cudaError_t {
        if (!complete(r)) return cudaErrorInvalidValue;
        w.rows = r.packed->rank >= 2 ? static_cast<int>(r.packed->shape[0]) : 0;
        w.cols = r.packed->rank >= 2 ? static_cast<int>(r.packed->shape[1]) : 0;
        if (w.rows <= 0 || w.cols <= 0) return cudaErrorInvalidValue;
        std::memcpy(&w.global_scale, r.gs->data, sizeof(float));
        w.packed_bytes = static_cast<int64_t>(r.packed->bytes);
        w.scale_bytes = static_cast<int64_t>(r.scales->bytes);
        void *d1 = nullptr;
        cudaError_t e = cudaMalloc(&d1, r.packed->bytes);
        if (e != cudaSuccess) return e;
        void *d2 = nullptr;
        e = cudaMalloc(&d2, r.scales->bytes);
        if (e != cudaSuccess) {
            cudaFree(d1);
            return e;
        }
        e = ring.UploadRaw(r.packed->data, d1, r.packed->bytes,
                           stream, bytes_acc);
        if (e == cudaSuccess)
            e = ring.UploadRaw(r.scales->data, d2, r.scales->bytes,
                               stream, bytes_acc);
        if (e != cudaSuccess) {
            cudaFree(d1);
            cudaFree(d2);
            return e;
        }
        w.d_packed = static_cast<const std::uint8_t *>(d1);
        w.d_scales = static_cast<const std::uint8_t *>(d2);
        return cudaSuccess;
    };

    const Nvfp4Recs q = gather("self_attn.q_proj.weight");
    const Nvfp4Recs k = gather("self_attn.k_proj.weight");
    const Nvfp4Recs v = gather("self_attn.v_proj.weight");
    const Nvfp4Recs o = gather("self_attn.o_proj.weight");
    const Nvfp4Recs gate = gather("mlp.gate_proj.weight");
    const Nvfp4Recs up = gather("mlp.up_proj.weight");
    const Nvfp4Recs down = gather("mlp.down_proj.weight");
    // Per-Layer Embeddings (gemma-4 "E4B" variant). Absent on a 31B/12B tree,
    // and then the layer simply has no PLE half.
    const Nvfp4Recs ple_gate = gather("per_layer_input_gate.weight");
    const Nvfp4Recs ple_proj = gather("per_layer_projection.weight");

    // ── The stored (non-NVFP4) encoding ────────────────────────────────────
    //
    // An `int8-w8a16` tree holds I8 codes plus a `<name>.scale` F32 companion and
    // no `*.packed` triple, so every upload above was a no-op and the projections
    // must be read here. One shared helper picks the encoding the tree holds
    // (AppendStoredPlaneJobs), so this family cannot disagree with phi/qwen/
    // cosmos about what "stored" means — and it REFUSES a pair whose scale
    // companion is missing, which is what keeps `code * garbage` out of a kernel.
    {
        struct Plane {
            const char *suffix;
            gemv::DenseWeight *out;
        };
        const Plane planes[] = {
            {"self_attn.q_proj.weight", &lw.attn_q_dense},
            // k/v are skipped on a KV-shared layer: it ships neither, and a
            // suffix lookup that found one would resurrect ballast the converter
            // deliberately stripped.
            {"self_attn.o_proj.weight", &lw.attn_o_dense},
            {"mlp.gate_proj.weight", &lw.mlp_gate_dense},
            {"mlp.up_proj.weight", &lw.mlp_up_dense},
            {"mlp.down_proj.weight", &lw.mlp_down_dense},
            {"per_layer_input_gate.weight", &lw.ple_gate_dense},
            {"per_layer_projection.weight", &lw.ple_proj_dense},
        };
        std::vector<fastload::UploadJob> dense_jobs;
        bool any = false;
        for (const auto &pl : planes) {
            if (fastload::AppendStoredPlaneJobs(raw, pl.suffix, pl.out,
                                                dense_jobs))
                any = true;
        }
        if (!kv_shared_layer) {
            if (fastload::AppendStoredPlaneJobs(raw, "self_attn.k_proj.weight",
                                                &lw.attn_k_dense, dense_jobs))
                any = true;
            // v is optional even off a shared layer (a tree that ties V to K
            // ships none), so a false return here is not an error.
            fastload::AppendStoredPlaneJobs(raw, "self_attn.v_proj.weight",
                                            &lw.attn_v_dense, dense_jobs);
        }
        if (any) {
            void *arena = nullptr;
            size_t arena_bytes = 0;
            std::string uerr;
            const cudaError_t de = fastload::RunUploadJobs(
                std::move(dense_jobs), &arena, &arena_bytes, stream, ring,
                bytes_acc, &uerr);
            if (de != cudaSuccess) {
                log::error(std::string("[gemma_dense_load] stored-plane upload "
                                       "failed: ") + cudaGetErrorString(de) +
                           " (arena " + std::to_string(arena_bytes >> 20) +
                           " MiB)" + (uerr.empty() ? "" : "; " + uerr));
                return de;
            }
            lw.d_arena_dense = arena;
            lw.arena_bytes_dense = arena_bytes;
        }
    }

    // k_proj is REQUIRED on a layer that owns its K/V and FORBIDDEN on a
    // KV-shared one: a shared layer transports the producer's cache, so a
    // k_proj here would be a weight the engine silently ignores.
    const bool kv_shared = kv_shared_layer;

    // Completeness is a question about ENCODINGS, not about NVFP4: a projection
    // is resident when either its triple or its stored plane is present, and the
    // stored-plane pass below fills the second. Testing only the triple is what
    // once left every layer of a bf16 tree marked incomplete while the weights
    // were in fact on the device.
    const bool have_nvfp4_core = complete(q) && complete(o) && complete(gate) &&
                                 complete(up) && complete(down) &&
                                 (kv_shared || complete(k));
    // Read off the handles the upload above just filled. A pair whose `.scale`
    // companion was missing was refused by AppendStoredPlaneJobs, so its handle
    // is invalid here and the layer fails LOUDLY instead of decoding
    // `code * garbage`.
    const bool have_stored_core =
        lw.attn_q_dense.valid() && lw.attn_o_dense.valid() &&
        lw.mlp_gate_dense.valid() && lw.mlp_up_dense.valid() &&
        lw.mlp_down_dense.valid() &&
        (kv_shared || lw.attn_k_dense.valid());
    if (!have_nvfp4_core && !have_stored_core) {
        log::error("[gemma_dense_load] layer has no complete encoding for q/o/"
                   "gate/up/down (need either an NVFP4 triple or an I8 plane with "
                   "its <name>.scale companion in every one of them)");
        return cudaErrorInvalidValue;
    }
    // A KV-shared layer ships no k_proj/v_proj in ANY encoding; one that does is
    // a tree whose sharing was mis-declared.
    if (kv_shared && (complete(k) || complete(v))) {
        log::error("[gemma_dense_load] a KV-shared layer carries a k_proj or "
                   "v_proj; the converted tree claims to share K/V and does "
                   "not");
        return cudaErrorInvalidValue;
    }

    cudaError_t e = cudaSuccess;
    if (have_nvfp4_core) {
        e = upload_nv(q, lw.attn_q);
        if (e == cudaSuccess && !kv_shared) e = upload_nv(k, lw.attn_k);
        // v is optional: a full-attention layer ties V to K and ships no triple.
        if (e == cudaSuccess && !kv_shared && complete(v))
            e = upload_nv(v, lw.attn_v);
        if (e == cudaSuccess) e = upload_nv(o, lw.attn_o);
        if (e == cudaSuccess) e = upload_nv(gate, lw.mlp_gate);
        if (e == cudaSuccess) e = upload_nv(up, lw.mlp_up);
        if (e == cudaSuccess) e = upload_nv(down, lw.mlp_down);
        // PLE is all-or-nothing per layer: a layer with one half of the triple
        // and not the other is a tree the converter cannot have written.
        if (e == cudaSuccess && complete(ple_gate) != complete(ple_proj)) {
            log::error("[gemma_dense_load] layer has one PLE projection and not "
                       "the other");
            return cudaErrorInvalidValue;
        }
        if (e == cudaSuccess && complete(ple_gate)) {
            e = upload_nv(ple_gate, lw.ple_gate);
            if (e == cudaSuccess) e = upload_nv(ple_proj, lw.ple_proj);
        }
        if (e != cudaSuccess) return e;
    }

    // Residual planes. Optional by construction: a tree converted before the
    // residual existed has none, and the decode must keep working at 4 bits
    // rather than refusing to load. Present planes upload exactly like the base
    // (same schema, same shape) and are counted in resident_bytes, because that
    // number drives the governor lease and the "resident:" line of --bench.
    auto upload_res = [&](const Nvfp4Recs &r,
                          lsx_nvfp4::LsxNvfp4Weight &w) -> cudaError_t {
        if (!complete(r)) return cudaSuccess;      // legacy tree: leave null
        const cudaError_t re = upload_nv(r, w);
        if (re != cudaSuccess) {
            log::error("[gemma_dense_load] residual plane upload failed");
        }
        return re;
    };
    if ((e = upload_res(gather("self_attn.q_proj.weight.res"),
                        lw.attn_q_res)) != cudaSuccess) return e;
    if ((e = upload_res(gather("self_attn.k_proj.weight.res"),
                        lw.attn_k_res)) != cudaSuccess) return e;
    if ((e = upload_res(gather("self_attn.v_proj.weight.res"),
                        lw.attn_v_res)) != cudaSuccess) return e;
    if ((e = upload_res(gather("self_attn.o_proj.weight.res"),
                        lw.attn_o_res)) != cudaSuccess) return e;
    if ((e = upload_res(gather("mlp.gate_proj.weight.res"),
                        lw.mlp_gate_res)) != cudaSuccess) return e;
    if ((e = upload_res(gather("mlp.up_proj.weight.res"),
                        lw.mlp_up_res)) != cudaSuccess) return e;
    if ((e = upload_res(gather("mlp.down_proj.weight.res"),
                        lw.mlp_down_res)) != cudaSuccess) return e;
    if ((e = upload_res(gather("per_layer_input_gate.weight.res"),
                        lw.ple_gate_res)) != cudaSuccess) return e;
    if ((e = upload_res(gather("per_layer_projection.weight.res"),
                        lw.ple_proj_res)) != cudaSuccess) return e;

    auto *in_norm = FindTensor(tensors, "input_layernorm.weight");
    auto *post_norm = FindTensor(tensors, "post_attention_layernorm.weight");
    auto *pre_ffn = FindTensor(tensors, "pre_feedforward_layernorm.weight");
    auto *post_ffn = FindTensor(tensors, "post_feedforward_layernorm.weight");
    auto *q_norm = FindTensor(tensors, "self_attn.q_norm.weight");
    // k_norm is required exactly where k_proj is (a shared layer has neither).
    auto *k_norm = kv_shared ? nullptr
                             : FindTensor(tensors, "self_attn.k_norm.weight");
    if (!in_norm || !post_norm || !pre_ffn || !post_ffn || !q_norm ||
        (!kv_shared && !k_norm)) {
        log::error("[gemma_dense_load] layer missing norm tensors");
        return cudaErrorInvalidValue;
    }
    // "Does this layer carry PLE" is an ENCODING-AGNOSTIC question, and asking it
    // of the NVFP4 triple alone is how an int8 layer kept `d_ple_post_norm` null:
    // the norm was never looked up, never uploaded, and the decode refused the
    // first layer with a bare `invalid argument` at the post-norm check. The
    // dense handles were filled by the stored-plane pass above, so both halves of
    // the answer are available here.
    const bool ple_layer = complete(ple_gate) || lw.ple_gate_dense.valid();
    const bool ple_proj_layer =
        complete(ple_proj) || lw.ple_proj_dense.valid();
    if (ple_layer != ple_proj_layer) {
        log::error("[gemma_dense_load] layer has one PLE projection and not the "
                   "other (in whichever encoding it holds)");
        return cudaErrorInvalidValue;
    }
    const lsxcommon::TensorView *ple_post_norm =
        ple_layer ? FindTensor(tensors, "post_per_layer_input_norm.weight")
                  : nullptr;
    if (ple_layer && !ple_post_norm) {
        log::error("[gemma_dense_load] PLE layer missing "
                   "post_per_layer_input_norm.weight");
        return cudaErrorInvalidValue;
    }

    std::vector<lsxcommon::TensorView> views;
    views.reserve(7);
    auto make_job = [&](const lsxcommon::TensorView *t, void **dst) {
        if (!t) return fastload::UploadJob{nullptr, dst,
                                           fastload::CvKind::kBf16ToHalf,
                                           nullptr, nullptr};
        views.push_back(lsxcommon::TensorView{});
        auto &v = views.back();
        v.name = t->name;
        v.rank = t->rank;
        v.shape = t->shape;
        v.bytes = t->bytes;
        v.data = t->data;
        return fastload::UploadJob{&views.back(), dst,
                                   fastload::CvKind::kBf16ToHalf, nullptr,
                                   nullptr};
    };
    std::vector<fastload::UploadJob> jobs = {
        make_job(in_norm, reinterpret_cast<void **>(&lw.d_input_norm)),
        make_job(post_norm, reinterpret_cast<void **>(&lw.d_post_norm)),
        make_job(pre_ffn, reinterpret_cast<void **>(&lw.d_pre_ffn)),
        make_job(post_ffn, reinterpret_cast<void **>(&lw.d_post_ffn)),
        make_job(q_norm, reinterpret_cast<void **>(&lw.d_q_norm)),
        make_job(k_norm, reinterpret_cast<void **>(&lw.d_k_norm)),
        make_job(ple_post_norm,
                 reinterpret_cast<void **>(&lw.d_ple_post_norm)),
    };
    void *arena = nullptr;
    size_t arena_bytes = 0;
    e = fastload::RunUploadJobs(std::move(jobs), &arena, &arena_bytes, stream,
                                ring, bytes_acc, nullptr);
    lw.d_arena = arena;
    lw.arena_bytes = arena_bytes;
    if (e != cudaSuccess) return e;

    // layer_scalar: BF16 in the real checkpoint, F32 in synthetic fixtures.
    if (const auto *sc = FindTensor(tensors, "layer_scalar");
        sc && sc->rank == 1 &&
        ((sc->dtype == "F32" && sc->bytes >= sizeof(float)) ||
         (sc->dtype == "BF16" && sc->bytes >= 2))) {
        if (sc->dtype == "F32") {
            e = UploadF32(reinterpret_cast<const float *>(sc->data), 1,
                          &lw.d_layer_scalar, stream, ring, bytes_acc);
            if (h_layer_scalar)
                *h_layer_scalar =
                    *reinterpret_cast<const float *>(sc->data);
        } else {
            const auto f32 = Bf16BytesToF32(sc->data, 1);
            e = UploadF32(f32.data(), 1, &lw.d_layer_scalar, stream, ring,
                          bytes_acc);
            if (h_layer_scalar) *h_layer_scalar = f32[0];
        }
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

} // namespace

void GemmaDenseLayerWeights::Free()
{
    if (d_arena) cudaFree(d_arena);
    // The stored (int8/bf16) planes live in their own arena. A leaked arena is
    // invisible on one load and shows up as an OOM on the NEXT model.
    if (d_arena_dense) cudaFree(d_arena_dense);
    if (d_layer_scalar) cudaFree(d_layer_scalar);
    attn_q.Free();
    attn_k.Free();
    attn_v.Free();
    attn_o.Free();
    mlp_gate.Free();
    mlp_up.Free();
    mlp_down.Free();
    // The PLE planes live in their own allocations on a PLE tree.
    ple_gate.Free();
    ple_proj.Free();
    // Every residual plane added by the loader must be released here too: a
    // leaked plane is invisible on one load and shows up as an OOM on the NEXT
    // model (on gemma-4-31b it surfaced as a SelfCheck failure in the following
    // test case, not as a leak report).
    attn_q_res.Free();
    attn_k_res.Free();
    attn_v_res.Free();
    attn_o_res.Free();
    mlp_gate_res.Free();
    mlp_up_res.Free();
    mlp_down_res.Free();
    ple_gate_res.Free();
    ple_proj_res.Free();
    *this = GemmaDenseLayerWeights{};
}

void GemmaDensePleWeights::Free()
{
    if (arena) cudaFree(arena);
    arena = nullptr;
    arena_bytes = 0;
    if (d_arena_dense) cudaFree(d_arena_dense);
    d_arena_dense = nullptr;
    arena_bytes_dense = 0;
    d_proj_norm = nullptr;
    embed.Free();
    model_proj.Free();
    embed_dense = gemv::DenseWeight{};
    model_proj_dense = gemv::DenseWeight{};
}

void GemmaDensePinnedWeights::Free()
{
    if (final_norm_arena) cudaFree(final_norm_arena);
    final_norm_arena = nullptr;
    final_norm_arena_bytes = 0;
    if (d_arena_dense) cudaFree(d_arena_dense);
    d_arena_dense = nullptr;
    arena_bytes_dense = 0;
    d_final_norm = nullptr;
    embed.Free();
    embed_dense = gemv::DenseWeight{};
    ple.Free();
    has_ple = false;
    vocab_size = 0;
    hidden = 0;
    resident_bytes = 0;
    for (auto &l : layers) l.Free();
    layers.clear();
    h_layer_scalar.clear();
}

cudaError_t LoadGemmaDensePinnedWeights(const std::string &model_path,
                                        GemmaDensePinnedWeights &pw,
                                        cudaStream_t stream)
{
    pw.Free();

    fs::path pinned_dir = fs::path(model_path) / "pinned";
    if (!fs::exists(pinned_dir) && fs::exists(fs::path(model_path) / "pinned"))
        pinned_dir = fs::path(model_path) / "pinned";
    if (!fs::exists(pinned_dir)) {
        log::error("[gemma_dense_load] pinned dir not found under " +
                   model_path);
        return cudaErrorInvalidValue;
    }

    std::uint64_t bytes_acc = 0;
    cudaError_t e = LoadGlobal(pinned_dir, pw, stream, bytes_acc);
    if (e != cudaSuccess) return e;

    int max_layer = -1;
    for (const auto &entry : fs::directory_iterator(pinned_dir)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("layer_", 0) != 0) continue;
        if (name.size() < 7 || name.substr(name.size() - 6) != ".arrow")
            continue;
        max_layer = std::max(max_layer, std::atoi(name.c_str() + 6));
    }
    if (max_layer < 0) {
        log::error("[gemma_dense_load] no layer_*.arrow files in " +
                   pinned_dir.string());
        return cudaErrorInvalidValue;
    }
    pw.layers.assign(static_cast<size_t>(max_layer + 1), GemmaDenseLayerWeights{});

    pw.h_layer_scalar.resize(pw.layers.size(), 1.0f);

    // Topology from the index FIRST: the per-layer loader needs to know which
    // layers are KV-shared (they ship no k_proj/k_norm) and which carry PLE, so
    // parsing it after the loop would make a legitimate tree look malformed.
    auto idx_path = fs::path(model_path) / "model.index.json";
    if (!fs::exists(idx_path))
        idx_path = fs::path(model_path) / "model.index.json";
    if (fs::exists(idx_path)) {
        pw.top = load_gemma_dense_topology(idx_path.string());
        if (!pw.top.error_msg.empty())
            log::error("[gemma_dense_load] index topology parse failed: " +
                       pw.top.error_msg);
    }
    // Arithmetic constants derived from the tree that was actually loaded, not
    // from a sibling's passport: the 12B multiplies its embedding by 62.0 and
    // the 31B by 73.5 (bf16-rounded sqrt(hidden_size)), and a shared literal is
    // how one of them ends up 19% off with every number still plausible.
    pw.embed_scale = GemmaDenseEmbedScale(pw.top.hidden_size);
    pw.attention_scale = 1.0f;  // Gemma-4 has no score scale (per-head QK-norm)
    // PLE's own three constants. The second embedding table is scaled by
    // bf16(sqrt(ple_dim)) — 16.0 at the real 256-wide PLE, NOT the main table's
    // 50.5 — and the context projection by hidden_size**-0.5, then the two
    // components are combined with 2**-0.5.
    pw.ple_embed_scale = GemmaDenseEmbedScale(pw.top.hidden_size_per_layer_input);
    pw.ple_context_scale =
        pw.top.hidden_size > 0
            ? 1.0f / std::sqrt(static_cast<float>(pw.top.hidden_size))
            : 1.0f;
    pw.ple_combine_scale = 0.70710678118654752f;

    for (int l = 0; l <= max_layer; ++l) {
        const auto path = pinned_dir / absl::StrCat("layer_", l, ".arrow");
        if (!fs::exists(path)) continue;
        bool layer_ok = false;
        {
            // Scoped so the Arrow VIEWS die before the pages are dropped: a
            // release while a caller is still reading the same mapping would
            // simply fault them back in, and the point is to stop holding them.
            auto tensors_res = LoadArrowFile(path.string());
            if (!tensors_res.ok()) {
                log::error("[gemma_dense_load] ERROR loading " + path.string() +
                           ": " + tensors_res.status().ToString());
                return cudaErrorInvalidValue;
            }
            const bool kv_shared = pw.top.IsKvShared(l);
            e = LoadLayer(*tensors_res, pw.layers[static_cast<size_t>(l)],
                          &pw.h_layer_scalar[static_cast<size_t>(l)], kv_shared,
                          stream, bytes_acc);
            layer_ok = e == cudaSuccess;
        }   // <- the mapping dies here, so the release below can drop the pages
        if (!layer_ok) return e;
        // 92-101 MiB per layer, 42 layers: on this board the device pool and the
        // page cache are one physical memory, so holding the file's pages after
        // its weights are uploaded makes the loader ask for the artifact twice.
        // The failure it produces is not an obvious one — `out of memory
        // requesting 90561536 B with 7577350144 B free` — because the request is
        // small and the pool the allocator can actually use is not the number
        // cudaMemGetInfo reports.
        ReleaseFilePages(path);
    }

    pw.resident_bytes = bytes_acc;
    return cudaSuccess;
}

cudaError_t GemmaDenseKvCache::Allocate(const GemmaDensePinnedWeights &pw,
                                        int max_total_in)
{
    Free();
    if (!pw.top.error_msg.empty() || pw.layers.empty() || max_total_in <= 0)
        return cudaErrorInvalidValue;
    dk.resize(pw.layers.size(), nullptr);
    dv.resize(pw.layers.size(), nullptr);
    geo.assign(pw.layers.size(), KvCacheGeometry{});
    std::uint64_t bytes = 0;
    for (size_t l = 0; l < pw.layers.size(); ++l) {
        // Pos-major (the layout the ingestion protocol ships unless a measured
        // end-to-end number says otherwise); per-layer geometry because the
        // sliding and global layers store different KV widths.
        const int64_t kv_heads = pw.top.KvHeads(static_cast<int>(l));
        const int64_t head_dim = pw.top.HeadDim(static_cast<int>(l));
        if (kv_heads <= 0 || head_dim <= 0) {
            Free();
            return cudaErrorInvalidValue;
        }
        geo[l] = KvCacheGeometry::Make(KvCacheLayout::kPosMajor, max_total_in,
                                       kv_heads, head_dim, 1);
        // A KV-SHARED layer owns no storage: it reads the producer layer's
        // rows (the last non-shared layer of its own type). Allocating here
        // anyway wastes 18/42 of the cache at the real geometry and hides a tree
        // whose sharing was mis-declared.
        if (pw.top.IsKvShared(static_cast<int>(l))) continue;
        const size_t sz = static_cast<size_t>(geo[l].LayerStride()) *
                          sizeof(__half);
        if (cudaMalloc(&dk[l], sz) != cudaSuccess ||
            cudaMalloc(&dv[l], sz) != cudaSuccess) {
            Free();
            return cudaErrorMemoryAllocation;
        }
        bytes += 2 * sz;
    }
    max_total = max_total_in;
    cache_bytes = bytes;
    return cudaSuccess;
}

void GemmaDenseKvCache::Free()
{
    for (auto p : dk)
        if (p) cudaFree(p);
    for (auto p : dv)
        if (p) cudaFree(p);
    dk.clear();
    dv.clear();
    geo.clear();
    max_total = 0;
    cache_bytes = 0;
}

} // namespace gemma_dense
} // namespace lsxcommon

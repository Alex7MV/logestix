#include "lsxcommon/mellum_moe_load.h"

#include "lsxcommon/mellum_moe_constants.h"

#include "fast_load_internal.h"

#include "lsxcommon/converter.h"
#include "lsxcommon/index_layout.h"
#include "lsxcommon/log.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>
#include <simdjson.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <tuple>
#include <vector>

namespace lsxcommon::mellum {
namespace {

using frozen::kType;

} // namespace

MellumTopology LoadMellumTopology(const std::string &model_path)
{
    MellumTopology top;
    const std::filesystem::path path =
        std::filesystem::path(model_path) / "model.index.json";
    std::ifstream f(path);
    if (!f.good()) {
        top.error_msg = absl::StrCat("model.index.json not readable: ",
                                     path.string());
        return top;
    }
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(simdjson::padded_string(json)).get(doc) !=
        simdjson::SUCCESS) {
        top.error_msg = "model.index.json is not valid JSON";
        return top;
    }
    simdjson::dom::object obj;
    if (doc.get_object().get(obj) != simdjson::SUCCESS) {
        top.error_msg = "model.index.json is not a JSON object";
        return top;
    }

    auto key_i = [&obj](const char *k, int dflt) {
        simdjson::dom::element v;
        if (obj[k].get(v) != simdjson::SUCCESS) return dflt;
        int64_t i = 0;
        if (v.get_int64().get(i) == simdjson::SUCCESS)
            return static_cast<int>(i);
        return dflt;
    };
    auto key_d = [&obj](const char *k, double dflt) {
        simdjson::dom::element v;
        if (obj[k].get(v) != simdjson::SUCCESS) return dflt;
        double d = 0.0;
        if (v.get_double().get(d) == simdjson::SUCCESS) return d;
        int64_t i = 0;
        if (v.get_int64().get(i) == simdjson::SUCCESS)
            return static_cast<double>(i);
        return dflt;
    };

    // Format contract: no backward compatibility (AGENTS.md). The SCHEMA
    // generation is what this loader gates on — the per-model `format` tag it
    // used to compare was retired repo-wide in favour of ModelBase's artifact
    // identity check ("the artifact must be the model the caller named"), which
    // also catches two siblings that share a tower.
    const int64_t layout = key_i("layout", 0);
    if (!IndexLayoutSupported(layout)) {
        top.error_msg = IndexLayoutError(layout);
        return top;
    }

    top.num_layers = key_i("num_layers", 0);
    top.hidden_size = key_i("hidden_size", 0);
    top.vocab_size = key_i("vocab_size", 0);
    top.num_attention_heads = key_i("num_attention_heads", 0);
    top.num_key_value_heads = key_i("num_key_value_heads", 0);
    top.head_dim = key_i("head_dim", 0);
    top.moe_intermediate_size = key_i("moe_intermediate_size", 0);
    top.dense_intermediate_size = key_i("intermediate_size", 0);
    top.num_experts = key_i("num_experts", 0);
    top.num_experts_per_tok = key_i("num_experts_per_tok", 0);
    top.sliding_window = key_i("sliding_window", 0);
    top.rms_norm_eps = key_d("rms_norm_eps", 0.0);
    top.eos_token_id = key_i("eos_token_id", -1);
    top.bos_token_id = key_i("bos_token_id", -1);
    top.pad_token_id = key_i("pad_token_id", -1);
    top.rope_theta_sliding = key_d("rope_theta_sliding", 0.0);
    top.rope_theta_full = key_d("rope_theta_full", 0.0);

    top.sliding_rope.theta = static_cast<float>(top.rope_theta_sliding);
    top.sliding_rope.yarn = false;
    top.sliding_rope.attention_factor = 1.0f;
    top.sliding_rope.rotary_dim = frozen::kRotaryDim;

    top.full_rope.theta = static_cast<float>(top.rope_theta_full);
    top.full_rope.yarn = true;
    top.full_rope.factor = static_cast<float>(key_d("yarn_factor", 0.0));
    top.full_rope.original_max_position_embeddings =
        key_i("yarn_original_max_position_embeddings", 0);
    top.full_rope.beta_fast = static_cast<float>(key_d("yarn_beta_fast", 32.0));
    top.full_rope.beta_slow = static_cast<float>(key_d("yarn_beta_slow", 1.0));
    top.full_rope.attention_factor =
        static_cast<float>(key_d("yarn_attention_factor", 1.0));
    top.full_rope.rotary_dim = frozen::kRotaryDim;

    if (top.num_layers <= 0 || top.hidden_size <= 0 || top.vocab_size <= 0 ||
        top.head_dim <= 0 || top.num_key_value_heads <= 0 ||
        top.num_experts <= 0) {
        top.error_msg = "model.index.json is missing core geometry";
        return top;
    }
    if (top.rope_theta_sliding <= 0.0 || top.rope_theta_full <= 0.0) {
        top.error_msg =
            "model.index.json carries no rope_theta_sliding/rope_theta_full "
            "(a tree written before the two-table passport)";
        return top;
    }

    simdjson::dom::array layer_types;
    if (obj["layer_types"].get_array().get(layer_types) != simdjson::SUCCESS) {
        top.error_msg = "model.index.json carries no layer_types array";
        return top;
    }
    for (auto e : layer_types) {
        std::string_view s;
        if (e.get_string().get(s) != simdjson::SUCCESS) {
            top.error_msg = "layer_types holds a non-string entry";
            return top;
        }
        top.layer_types.emplace_back(s);
    }
    if (static_cast<int>(top.layer_types.size()) != top.num_layers) {
        top.error_msg = absl::StrFormat(
            "layer_types has %zu entries, num_layers is %d",
            top.layer_types.size(), top.num_layers);
        return top;
    }
    for (int l = 0; l < top.num_layers; ++l)
        if (top.layer_types[static_cast<size_t>(l)] == "full_attention")
            ++top.num_full_attn_layers;

    simdjson::dom::element vram;
    if (obj["vram"].get(vram) == simdjson::SUCCESS) {
        simdjson::dom::object v;
        if (vram.get_object().get(v) == simdjson::SUCCESS) {
            auto read = [&v](const char *k) {
                simdjson::dom::element x;
                if (v[k].get(x) != simdjson::SUCCESS) return int64_t{0};
                int64_t i = 0;
                if (x.get_int64().get(i) != simdjson::SUCCESS) return int64_t{0};
                return i;
            };
            top.vram.min_bytes = static_cast<std::uint64_t>(read("min_bytes"));
            top.vram.optimal_bytes =
                static_cast<std::uint64_t>(read("optimal_bytes"));
            top.vram.max_bytes = static_cast<std::uint64_t>(read("max_bytes"));
            top.vram.context_tokens = read("context_tokens");
        }
    }
    return top;
}

// ── Weight upload ───────────────────────────────────────────────────────────

namespace {

namespace fs = std::filesystem;

using fastload::CvKind;
using fastload::FindNvfp4Suffix;
using fastload::FindTensorSuffix;
using fastload::PinnedStagingRing;
using fastload::StreamDrain;
using fastload::UploadJob;
using fastload::UploadNvfp4Weight;

int64_t AlignUp16(int64_t v) { return (v + 15) / 16 * 16; }

bool CheckNvfp4Shape(const lsx_nvfp4::LsxNvfp4Weight &w, int rows, int cols)
{
    return w.d_packed && w.rows == rows && w.cols == cols;
}

} // namespace

void MellumPinnedWeights::Free() { FreeMellumPinnedWeights(*this); }

void FreeMellumPinnedWeights(MellumPinnedWeights &pw)
{
    if (pw.d_embed) { cudaFree(pw.d_embed); pw.d_embed = nullptr; }
    if (pw.d_head) { cudaFree(pw.d_head); pw.d_head = nullptr; }
    if (pw.d_final_norm) { cudaFree(pw.d_final_norm); pw.d_final_norm = nullptr; }
    for (auto &lw : pw.layers) {
        lw.attn.q.Free();
        lw.attn.k.Free();
        lw.attn.v.Free();
        lw.attn.o.Free();
        lw.attn.q_res.Free();
        lw.attn.k_res.Free();
        lw.attn.v_res.Free();
        lw.attn.o_res.Free();
        if (lw.attn.d_arena) { cudaFree(lw.attn.d_arena); lw.attn.d_arena = nullptr; }
        lw.attn.d_input_norm = nullptr;
        lw.attn.d_post_norm = nullptr;
        lw.attn.d_q_norm = nullptr;
        lw.attn.d_k_norm = nullptr;
        lw.attn.arena_bytes = 0;
        if (lw.d_router) { cudaFree(lw.d_router); lw.d_router = nullptr; }
        lw.router_bytes = 0;
        if (lw.expert_slab) { cudaFree(lw.expert_slab); lw.expert_slab = nullptr; }
        lw.slab_bytes = 0;
        if (lw.expert_res_slab) {
            cudaFree(lw.expert_res_slab);
            lw.expert_res_slab = nullptr;
        }
        lw.slab_res_bytes = 0;
        lw.experts_res.clear();
        lw.packed_gate_res.clear();
        lw.packed_down_res.clear();
        lw.packed_up_res.clear();
        lw.scales_gate_res.clear();
        lw.scales_down_res.clear();
        lw.scales_up_res.clear();
        lw.gs_gate_res.clear();
        lw.gs_down_res.clear();
        lw.gs_up_res.clear();
        if (lw.d_row_table) { cudaFree(lw.d_row_table); lw.d_row_table = nullptr; }
        lw.experts.clear();
        lw.packed_gate.clear();
        lw.packed_down.clear();
        lw.packed_up.clear();
        lw.scales_gate.clear();
        lw.scales_down.clear();
        lw.scales_up.clear();
        lw.gs_gate.clear();
        lw.gs_down.clear();
        lw.gs_up.clear();
        lw.loaded = false;
    }
    pw.layers.clear();
    pw.embed_elems = 0;
    pw.head_elems = 0;
    pw.resident_bytes = 0;
    pw.top = MellumTopology{};
}

bool LoadMellumWeights(const std::string &model_path, MellumPinnedWeights &pw,
                       cudaStream_t stream, std::string &error)
{
    const fs::path base(model_path);
    const fs::path pinned_dir = base / "pinned";

    pw.top = LoadMellumTopology(model_path);
    if (pw.top.num_layers <= 0) {
        error = pw.top.error_msg;
        return false;
    }

    // Frozen-geometry cross-check. Even under the synthetic escape hatch a shape
    // the kernels cannot execute is refused: the projections must tile the
    // activation stream, whatever the fixture's width is.
    using namespace frozen;
    const int L = pw.top.num_layers;
    const int H = pw.top.hidden_size;
    const int NH = pw.top.num_attention_heads;
    const int NKV = pw.top.num_key_value_heads;
    const int HD = pw.top.head_dim;
    const int E = pw.top.num_experts;
    const int I = pw.top.moe_intermediate_size;
    if (H <= 0 || E <= 0 || I <= 0 || HD <= 0 || NH % NKV != 0) {
        error = absl::StrFormat(
            "index geometry cannot be executed: hidden %d, experts %d, "
            "moe_intermediate %d, head_dim %d, heads %d/%d",
            H, E, I, HD, NH, NKV);
        return false;
    }
    if (!SyntheticGeometryAllowed() &&
        (L != kLayers || H != kHidden || E != kNumExperts || NH != kHeads ||
         NKV != kKvHeads || HD != kHeadDim || pw.top.vocab_size != kVocab ||
         I != kMoeIntermediate || pw.top.num_experts_per_tok != kTopK ||
         pw.top.sliding_window != kWindow ||
         pw.top.num_full_attn_layers != kNumFullAttnLayers)) {
        error = absl::StrFormat(
            "topology mismatches frozen passport: layers %d/%d hidden %d/%d "
            "experts %d/%d window %d/%d",
            L, static_cast<int>(kLayers), H, static_cast<int>(kHidden), E,
            static_cast<int>(kNumExperts), pw.top.sliding_window,
            static_cast<int>(kWindow));
        return false;
    }

    StreamDrain drain{stream};
    PinnedStagingRing ring;
    if (!ring.ok()) {
        error = "pinned staging ring init failed";
        return false;
    }
    std::uint64_t bytes_acc = 0;
    std::string job_error;

    // ── Globals: embed / lm_head / final norm stay FP16. ──
    {
        auto raw = LoadTensorBatchViews(pinned_dir / "global.arrow");
        if (!raw.ok()) {
            error = "global.arrow read failed: " + raw.status().ToString();
            return false;
        }
        auto *fn = FindTensorSuffix(*raw, "norm.weight");
        auto *emb = FindTensorSuffix(*raw, "embed_tokens.weight");
        auto *hd = FindTensorSuffix(*raw, "lm_head.weight");
        if (!fn || fn->rank != 1 || !emb || emb->rank != 2 || !hd ||
            hd->rank != 2) {
            error = "embed_tokens/lm_head/final norm missing in global.arrow";
            pw.Free();
            return false;
        }
        if (static_cast<int>(fn->shape[0]) != H ||
            static_cast<int>(emb->shape[1]) != H ||
            static_cast<int>(hd->shape[1]) != H) {
            error = absl::StrFormat(
                "global.arrow width mismatch: norm %lld, embed %lld, head %lld, "
                "hidden %d",
                static_cast<long long>(fn->shape[0]),
                static_cast<long long>(emb->shape[1]),
                static_cast<long long>(hd->shape[1]), H);
            pw.Free();
            return false;
        }
        const int64_t hn = fn->shape[0];
        if (cudaMalloc(reinterpret_cast<void **>(&pw.d_final_norm),
                       static_cast<size_t>(hn) * sizeof(__half)) != cudaSuccess) {
            error = "final norm alloc failed";
            pw.Free();
            return false;
        }
        if (ring.UploadBf16AsFp16(fn->data, hn, pw.d_final_norm, stream,
                                  bytes_acc) != cudaSuccess) {
            error = "final norm upload failed";
            pw.Free();
            return false;
        }
        pw.embed_elems = emb->shape[0] * emb->shape[1];
        pw.head_elems = hd->shape[0] * hd->shape[1];
        if (cudaMalloc(reinterpret_cast<void **>(&pw.d_embed),
                       static_cast<size_t>(pw.embed_elems) * sizeof(__half)) !=
            cudaSuccess) {
            error = "embed table alloc failed";
            pw.Free();
            return false;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&pw.d_head),
                       static_cast<size_t>(pw.head_elems) * sizeof(__half)) !=
            cudaSuccess) {
            error = "head matrix alloc failed";
            pw.Free();
            return false;
        }
        cudaError_t e = ring.UploadBf16AsFp16(emb->data, pw.embed_elems,
                                              pw.d_embed, stream, bytes_acc);
        if (e == cudaSuccess)
            e = ring.UploadBf16AsFp16(hd->data, pw.head_elems, pw.d_head, stream,
                                      bytes_acc);
        if (e != cudaSuccess) {
            error = absl::StrCat("embed/head upload failed: ",
                                 cudaGetErrorString(e));
            pw.Free();
            return false;
        }
    }

    // ── Per-layer graph ──
    pw.layers.assign(static_cast<size_t>(L), MellumLayerWeights{});
    for (int l = 0; l < L; ++l) {
        auto &lw = pw.layers[static_cast<size_t>(l)];
        const bool full =
            l < static_cast<int>(pw.top.layer_types.size()) &&
            pw.top.layer_types[static_cast<size_t>(l)] == "full_attention";
        lw.is_full_attn = full;
        // The window is a LAYER property (0 = the full-attention layers).
        lw.window = full ? 0 : pw.top.sliding_window;

        auto raw =
            LoadTensorBatchViews(pinned_dir / absl::StrCat("layer_", l, ".arrow"));
        if (!raw.ok()) {
            error = absl::StrCat("layer_", l, ".arrow read failed");
            pw.Free();
            return false;
        }
        auto nv = LoadDenseNvfp4BatchViews(
            pinned_dir / absl::StrCat("layer_", l, "_nvfp4.arrow"));
        if (!nv.ok()) {
            error = absl::StrCat("layer_", l, "_nvfp4.arrow read failed");
            pw.Free();
            return false;
        }

        // Norms: four FP16 vectors in ONE arena (one allocation, four views).
        auto *in_norm = FindTensorSuffix(*raw, "input_layernorm.weight");
        auto *post_norm = FindTensorSuffix(*raw, "post_attention_layernorm.weight");
        auto *q_norm = FindTensorSuffix(*raw, "self_attn.q_norm.weight");
        auto *k_norm = FindTensorSuffix(*raw, "self_attn.k_norm.weight");
        if (!in_norm || !post_norm || !q_norm || !k_norm) {
            error = absl::StrCat("layer_", l, ": a norm is missing");
            pw.Free();
            return false;
        }
        if (static_cast<int>(in_norm->shape[0]) != H ||
            static_cast<int>(post_norm->shape[0]) != H ||
            static_cast<int>(q_norm->shape[0]) != HD ||
            static_cast<int>(k_norm->shape[0]) != HD) {
            error = absl::StrCat("layer_", l,
                                 ": norm widths disagree with the index");
            pw.Free();
            return false;
        }
        // Four FP16 norm vectors in ONE arena, allocated by the shared helper.
        std::vector<UploadJob> jobs = {
            {in_norm, reinterpret_cast<void **>(&lw.attn.d_input_norm),
             CvKind::kBf16ToHalf},
            {post_norm, reinterpret_cast<void **>(&lw.attn.d_post_norm),
             CvKind::kBf16ToHalf},
            {q_norm, reinterpret_cast<void **>(&lw.attn.d_q_norm),
             CvKind::kBf16ToHalf},
            {k_norm, reinterpret_cast<void **>(&lw.attn.d_k_norm),
             CvKind::kBf16ToHalf},
        };
        void *arena = nullptr;
        size_t arena_bytes = 0;
        // Count the ARENA, not the per-tensor upload sizes: the arena carries
        // alignment padding between the four vectors, and resident_bytes drives
        // the governor lease, so it must match what cudaMalloc reserved.
        std::uint64_t norm_bytes = 0;
        if (fastload::RunUploadJobs(jobs, &arena, &arena_bytes, stream, ring,
                                    norm_bytes, &job_error) != cudaSuccess) {
            error = absl::StrCat("layer_", l, " norm upload: ", job_error);
            pw.Free();
            return false;
        }
        lw.attn.d_arena = static_cast<__half *>(arena);
        lw.attn.arena_bytes = arena_bytes;
        bytes_acc += arena_bytes;

        // The router: raw BF16, never NVFP4 (it decides the top-k SELECTION).
        auto *router = FindTensorSuffix(*raw, "mlp.gate.weight");
        if (!router || router->rank != 2 ||
            static_cast<int>(router->shape[0]) != E ||
            static_cast<int>(router->shape[1]) != H) {
            error = absl::StrCat("layer_", l, ": router missing or shape != [E,H]");
            pw.Free();
            return false;
        }
        lw.router_bytes = static_cast<int64_t>(router->bytes);
        if (cudaMalloc(reinterpret_cast<void **>(&lw.d_router),
                       static_cast<size_t>(lw.router_bytes)) != cudaSuccess) {
            error = absl::StrCat("layer_", l, ": router alloc failed");
            pw.Free();
            return false;
        }
        if (ring.UploadRaw(router->data, lw.d_router,
                           static_cast<size_t>(lw.router_bytes), stream,
                           bytes_acc) != cudaSuccess) {
            error = absl::StrCat("layer_", l, ": router upload failed");
            pw.Free();
            return false;
        }

        // Attention projections (NVFP4), shapes from the checkpoint.
        auto up = [&](const char *suffix, lsx_nvfp4::LsxNvfp4Weight &w, int rows,
                      int cols) {
            const auto *view = FindNvfp4Suffix(*nv, suffix);
            if (!view) return false;
            const cudaError_t e = UploadNvfp4Weight(view, w, stream, ring,
                                                    bytes_acc, &job_error);
            return e == cudaSuccess;
        };
        if (!up("self_attn.q_proj.weight", lw.attn.q, NH * HD, H) ||
            !up("self_attn.k_proj.weight", lw.attn.k, NKV * HD, H) ||
            !up("self_attn.v_proj.weight", lw.attn.v, NKV * HD, H) ||
            !up("self_attn.o_proj.weight", lw.attn.o, H, NH * HD)) {
            error = absl::StrCat("layer_", l, ": attention weights: ", job_error);
            pw.Free();
            return false;
        }
        // Optional second plane. A tree WITHOUT it still loads (the decode skips
        // the accumulate pass), which is what keeps an older artifact usable.
        auto up_res = [&](const char *suffix, lsx_nvfp4::LsxNvfp4Weight &w,
                          int rows, int cols) {
            const auto *view = FindNvfp4Suffix(*nv, suffix);
            if (!view) return true;   // legacy single-plane tree
            if (UploadNvfp4Weight(view, w, stream, ring, bytes_acc, &job_error) !=
                cudaSuccess) {
                error = absl::StrCat("layer_", l, " residual: ", job_error);
                return false;
            }
            if (w.rows != rows || w.cols != cols) {
                error = absl::StrCat("layer_", l, " residual shape mismatch");
                return false;
            }
            return true;
        };
        if (!up_res("self_attn.q_proj.weight.res", lw.attn.q_res, NH * HD, H) ||
            !up_res("self_attn.k_proj.weight.res", lw.attn.k_res, NKV * HD, H) ||
            !up_res("self_attn.v_proj.weight.res", lw.attn.v_res, NKV * HD, H) ||
            !up_res("self_attn.o_proj.weight.res", lw.attn.o_res, H, NH * HD)) {
            pw.Free();
            return false;
        }

        // ── Routed experts: one device slab for the whole layer ──
        struct Staged {
            std::vector<uint8_t> w1, w2, w3, s1, s2, s3;
            MellumExpertRecord rec;
        };
        std::vector<Staged> staged(static_cast<size_t>(E));
        int64_t total = 0;
        const int64_t gate_elems = static_cast<int64_t>(I) * H;
        const int64_t down_elems = static_cast<int64_t>(H) * I;
        for (int k = 0; k < E; ++k) {
            const fs::path path = lsxcommon::ExpertArrowPath(base, l, k);
            auto batch = ReadRecordBatchFromFile(path);
            if (!batch.ok()) {
                error = "expert file unreadable: " + path.string();
                pw.Free();
                return false;
            }
            auto pe = ExpertSchema::UnpackBatch(*batch, kNVFP4BlockSize);
            if (!pe.ok()) {
                error = "unpack failed: " + path.string();
                pw.Free();
                return false;
            }
            auto &st = staged[static_cast<size_t>(k)];
            st.w1 = pe->w1_packed;
            st.w2 = pe->w2_packed;
            st.w3 = pe->w3_packed;
            st.s1 = pe->w1_scales;
            st.s2 = pe->w2_scales;
            st.s3 = pe->w3_scales;
            if (static_cast<int64_t>(st.w1.size()) != gate_elems / 2 ||
                static_cast<int64_t>(st.w3.size()) != gate_elems / 2 ||
                static_cast<int64_t>(st.w2.size()) != down_elems / 2) {
                error = absl::StrCat("expert ", k, " layer ", l,
                                     " packed size mismatch");
                pw.Free();
                return false;
            }
            auto &r = st.rec;
            r.w1_off = total;
            r.w1_bytes = static_cast<int64_t>(st.w1.size());
            total += r.w1_bytes;
            r.w2_off = total;
            r.w2_bytes = static_cast<int64_t>(st.w2.size());
            total += r.w2_bytes;
            r.w3_off = total;
            r.w3_bytes = static_cast<int64_t>(st.w3.size());
            total += r.w3_bytes;
            r.gs1 = pe->w1_global_scale;
            r.gs2 = pe->w2_global_scale;
            r.gs3 = pe->w3_global_scale;
            total = AlignUp16(total);
            r.s1_off = total;
            r.s1_bytes = static_cast<int64_t>(st.s1.size());
            total += r.s1_bytes;
            r.s2_off = total;
            r.s2_bytes = static_cast<int64_t>(st.s2.size());
            total += r.s2_bytes;
            r.s3_off = total;
            r.s3_bytes = static_cast<int64_t>(st.s3.size());
            total += r.s3_bytes;
        }

        void *slab = nullptr;
        const cudaError_t ae = cudaMalloc(&slab, static_cast<size_t>(total));
        if (ae != cudaSuccess) {
            error = absl::StrCat("expert slab alloc failed (layer ", l, ", ",
                                 static_cast<unsigned long long>(total >> 20),
                                 " MiB): ", cudaGetErrorString(ae));
            pw.Free();
            return false;
        }
        lw.expert_slab = static_cast<uint8_t *>(slab);
        lw.slab_bytes = static_cast<size_t>(total);
        bytes_acc += static_cast<std::uint64_t>(total);
        for (int k = 0; k < E; ++k) {
            auto &st = staged[static_cast<size_t>(k)];
            const auto &r = st.rec;
            for (const auto [off, bytes, src] :
                 {std::tuple{r.w1_off, r.w1_bytes, &st.w1},
                  {r.w2_off, r.w2_bytes, &st.w2},
                  {r.w3_off, r.w3_bytes, &st.w3},
                  {r.s1_off, r.s1_bytes, &st.s1},
                  {r.s2_off, r.s2_bytes, &st.s2},
                  {r.s3_off, r.s3_bytes, &st.s3}}) {
                if (bytes == 0) continue;
                const cudaError_t cp =
                    cudaMemcpy(lw.expert_slab + off, src->data(),
                               static_cast<size_t>(bytes),
                               cudaMemcpyHostToDevice);
                if (cp != cudaSuccess) {
                    error = "expert H2D copy failed";
                    pw.Free();
                    return false;
                }
            }
            lw.experts.push_back(r);
        }

        // ── Second plane: the experts' residual (optional) ──
        {
            const fs::path res_path =
                base / "experts" / absl::StrCat("layer_", l) / "residual.arrow";
            if (fs::exists(res_path)) {
                auto rv = LoadDenseNvfp4BatchViews(res_path);
                if (!rv.ok()) {
                    error = absl::StrCat("layer_", l, " residual.arrow: ",
                                         rv.status().ToString());
                    pw.Free();
                    return false;
                }
                // Same record layout as the base slab, derived from the view
                // order the converter wrote: expert-major, gate/up/down.
                struct ResStaged {
                    const DenseNvfp4View *w1 = nullptr;
                    const DenseNvfp4View *w2 = nullptr;
                    const DenseNvfp4View *w3 = nullptr;
                    MellumExpertRecord rec;
                };
                std::vector<ResStaged> rstaged(static_cast<size_t>(E));
                bool has_gate = false, has_up = false, has_down = false;
                int64_t rtotal = 0;
                for (int k = 0; k < E; ++k) {
                    const std::string stem =
                        absl::StrCat("model.layers.", l, ".mlp.experts.", k, ".");
                    auto &st = rstaged[static_cast<size_t>(k)];
                    st.w1 = FindNvfp4Suffix(*rv, stem + "gate_proj.weight.res");
                    st.w3 = FindNvfp4Suffix(*rv, stem + "up_proj.weight.res");
                    st.w2 = FindNvfp4Suffix(*rv, stem + "down_proj.weight.res");
                    // A subset is a legitimate tree (the converter writes the
                    // cheapest placement that clears the gates), but EVERY expert
                    // must agree on which projections carry one — a per-expert
                    // disagreement is a broken artifact.
                    const int present = (st.w1 ? 1 : 0) + (st.w2 ? 1 : 0) +
                                        (st.w3 ? 1 : 0);
                    if (k == 0) {
                        has_gate = st.w1 != nullptr;
                        has_up = st.w3 != nullptr;
                        has_down = st.w2 != nullptr;
                    } else if ((has_gate != (st.w1 != nullptr)) ||
                               (has_up != (st.w3 != nullptr)) ||
                               (has_down != (st.w2 != nullptr))) {
                        error = absl::StrCat("layer_", l, " residual: expert ", k,
                                             " disagrees with expert 0 about "
                                             "which projections carry a plane");
                        pw.Free();
                        return false;
                    }
                    if (present == 0) {
                        error = absl::StrCat("layer_", l, " residual: expert ", k,
                                             " carries no plane at all");
                        pw.Free();
                        return false;
                    }
                    const int64_t want = gate_elems / 2;
                    for (const DenseNvfp4View *v : {st.w1, st.w2, st.w3})
                        if (v && v->packed_bytes != want) {
                            error = absl::StrCat("layer_", l, " residual: expert ",
                                                 k, " packed size mismatch");
                            pw.Free();
                            return false;
                        }
                    auto &r = st.rec;
                    auto place = [&rtotal](const DenseNvfp4View *v, int64_t &off,
                                           int64_t &bytes, float &gs) {
                        if (!v) { off = rtotal; bytes = 0; gs = 1.0f; return; }
                        off = rtotal;
                        bytes = v->packed_bytes;
                        gs = v->global_scale;
                        rtotal += bytes;
                    };
                    place(st.w1, r.w1_off, r.w1_bytes, r.gs1);
                    place(st.w2, r.w2_off, r.w2_bytes, r.gs2);
                    place(st.w3, r.w3_off, r.w3_bytes, r.gs3);
                    rtotal = AlignUp16(rtotal);
                    auto place_s = [&rtotal](const DenseNvfp4View *v, int64_t &off,
                                             int64_t &bytes) {
                        if (!v) { off = rtotal; bytes = 0; return; }
                        off = rtotal;
                        bytes = v->scale_bytes;
                        rtotal += bytes;
                    };
                    place_s(st.w1, r.s1_off, r.s1_bytes);
                    place_s(st.w2, r.s2_off, r.s2_bytes);
                    place_s(st.w3, r.s3_off, r.s3_bytes);
                }
                void *rslab = nullptr;
                if (cudaMalloc(&rslab, static_cast<size_t>(rtotal)) !=
                    cudaSuccess) {
                    error = absl::StrCat("layer_", l,
                                         " residual slab alloc failed");
                    pw.Free();
                    return false;
                }
                lw.expert_res_slab = static_cast<uint8_t *>(rslab);
                lw.slab_res_bytes = static_cast<size_t>(rtotal);
                bytes_acc += static_cast<std::uint64_t>(rtotal);
                for (int k = 0; k < E; ++k) {
                    const auto &st = rstaged[static_cast<size_t>(k)];
                    const auto &r = st.rec;
                    for (const auto [off, bytes, src] :
                         {std::tuple{r.w1_off, r.w1_bytes,
                                     st.w1 ? st.w1->packed : nullptr},
                          {r.w2_off, r.w2_bytes,
                           st.w2 ? st.w2->packed : nullptr},
                          {r.w3_off, r.w3_bytes,
                           st.w3 ? st.w3->packed : nullptr},
                          {r.s1_off, r.s1_bytes,
                           st.w1 ? st.w1->scales : nullptr},
                          {r.s2_off, r.s2_bytes,
                           st.w2 ? st.w2->scales : nullptr},
                          {r.s3_off, r.s3_bytes,
                           st.w3 ? st.w3->scales : nullptr}}) {
                        if (bytes == 0) continue;
                        if (cudaMemcpy(lw.expert_res_slab + off, src,
                                       static_cast<size_t>(bytes),
                                       cudaMemcpyHostToDevice) != cudaSuccess) {
                            error =
                                absl::StrCat("layer_", l, " residual H2D failed");
                            pw.Free();
                            return false;
                        }
                    }
                    lw.experts_res.push_back(r);
                }
                lw.has_res_gate = has_gate;
                lw.has_res_up = has_up;
                lw.has_res_down = has_down;
                const size_t rn = static_cast<size_t>(E);
                lw.packed_gate_res.assign(rn, nullptr);
                lw.packed_down_res.assign(rn, nullptr);
                lw.packed_up_res.assign(rn, nullptr);
                lw.scales_gate_res.assign(rn, nullptr);
                lw.scales_down_res.assign(rn, nullptr);
                lw.scales_up_res.assign(rn, nullptr);
                lw.gs_gate_res.assign(rn, 1.0f);
                lw.gs_down_res.assign(rn, 1.0f);
                lw.gs_up_res.assign(rn, 1.0f);
                for (size_t k = 0; k < rn; ++k) {
                    const auto &r = lw.experts_res[k];
                    lw.packed_gate_res[k] =
                        has_gate ? lw.expert_res_slab + r.w1_off : nullptr;
                    lw.scales_gate_res[k] =
                        has_gate ? lw.expert_res_slab + r.s1_off : nullptr;
                    lw.packed_down_res[k] =
                        has_down ? lw.expert_res_slab + r.w2_off : nullptr;
                    lw.scales_down_res[k] =
                        has_down ? lw.expert_res_slab + r.s2_off : nullptr;
                    lw.packed_up_res[k] =
                        has_up ? lw.expert_res_slab + r.w3_off : nullptr;
                    lw.scales_up_res[k] =
                        has_up ? lw.expert_res_slab + r.s3_off : nullptr;
                    lw.gs_gate_res[k] = r.gs1;
                    lw.gs_down_res[k] = r.gs2;
                    lw.gs_up_res[k] = r.gs3;
                }
            }
        }

        // Host pointer tables + the device [3E] pointer row table.
        const size_t n = static_cast<size_t>(E);
        lw.packed_gate.assign(n, nullptr);
        lw.packed_down.assign(n, nullptr);
        lw.packed_up.assign(n, nullptr);
        lw.scales_gate.assign(n, nullptr);
        lw.scales_down.assign(n, nullptr);
        lw.scales_up.assign(n, nullptr);
        lw.gs_gate.assign(n, 1.0f);
        lw.gs_down.assign(n, 1.0f);
        lw.gs_up.assign(n, 1.0f);
        std::vector<lsx_nvfp4::LsxExpertPtrRow> table(3 * n);
        for (size_t k = 0; k < n; ++k) {
            const auto &r = lw.experts[k];
            lw.packed_gate[k] = lw.expert_slab + r.w1_off;
            lw.scales_gate[k] = lw.expert_slab + r.s1_off;
            lw.packed_down[k] = lw.expert_slab + r.w2_off;
            lw.scales_down[k] = lw.expert_slab + r.s2_off;
            lw.packed_up[k] = lw.expert_slab + r.w3_off;
            lw.scales_up[k] = lw.expert_slab + r.s3_off;
            lw.gs_gate[k] = r.gs1;
            lw.gs_down[k] = r.gs2;
            lw.gs_up[k] = r.gs3;
            table[k] = {lw.packed_gate[k], lw.scales_gate[k], r.gs1};
            table[n + k] = {lw.packed_down[k], lw.scales_down[k], r.gs2};
            table[2 * n + k] = {lw.packed_up[k], lw.scales_up[k], r.gs3};
        }
        if (cudaMalloc(reinterpret_cast<void **>(&lw.d_row_table),
                       sizeof(lsx_nvfp4::LsxExpertPtrRow) * table.size()) !=
            cudaSuccess) {
            error = absl::StrCat("layer ", l,
                                 ": expert pointer table alloc failed");
            pw.Free();
            return false;
        }
        bytes_acc += sizeof(lsx_nvfp4::LsxExpertPtrRow) * table.size();
        if (cudaMemcpy(lw.d_row_table, table.data(),
                       sizeof(lsx_nvfp4::LsxExpertPtrRow) * table.size(),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            error = absl::StrCat("layer ", l,
                                 ": expert pointer table upload failed");
            pw.Free();
            return false;
        }
        lw.loaded = true;
    }

    // A CUDA failure so far is sticky; surface it before claiming success.
    if (const cudaError_t sync = cudaStreamSynchronize(stream);
        sync != cudaSuccess) {
        error = absl::StrCat("weight upload drain failed: ",
                             cudaGetErrorString(sync));
        pw.Free();
        return false;
    }
    pw.resident_bytes = bytes_acc;
    log::info(absl::StrFormat(
        "mellum loader: %d layers, %d experts/layer resident, %llu MiB", L, E,
        static_cast<unsigned long long>(bytes_acc >> 20)));
    return true;
}

KvCacheGeometry MellumKvGeometry(const MellumTopology &top, int64_t capacity)
{
    // Geometry comes from the tree (the manifest's job is identity, not
    // arithmetic), and the layout is pos-major: the documented measured default.
    // Both layouts are bit-exact, so switching is a config change, not a code
    // change.
    return KvCacheGeometry::Make(KvCacheLayout::kPosMajor, capacity,
                                 top.num_key_value_heads, top.head_dim,
                                 top.num_layers);
}

} // namespace lsxcommon::mellum

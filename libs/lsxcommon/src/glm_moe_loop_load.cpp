#include "lsxcommon/glm_moe_loop_load.h"

#include "lsxcommon/index_layout.h"

#include "glm_moe_loop_constants.h"
#include "fast_load_internal.h"
#include "lsxcommon/log.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include <absl/strings/str_cat.h>
#include <simdjson.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace lsxcommon::glm_moe_loop {
namespace {

namespace fs = std::filesystem;
using lsxcommon::DenseNvfp4BatchViews;
using lsxcommon::TensorBatchViews;
using lsxcommon::fastload::CvKind;
using lsxcommon::fastload::FindNvfp4Suffix;
using lsxcommon::fastload::FindTensorSuffix;
using lsxcommon::fastload::PinnedStagingRing;
using lsxcommon::fastload::RunUploadJobs;
using lsxcommon::fastload::UploadJob;
using lsxcommon::fastload::UploadNvfp4Weight;

bool Contains(const std::vector<int> &v, int x)
{
    return std::find(v.begin(), v.end(), x) != v.end();
}

bool UploadPair(const DenseNvfp4BatchViews &recs, const std::string &suffix,
                lsx_nvfp4::LsxNvfp4Weight &base,
                lsx_nvfp4::LsxNvfp4Weight &res, cudaStream_t stream,
                PinnedStagingRing &ring, std::uint64_t &acc,
                std::string &error)
{
    const auto *b = FindNvfp4Suffix(recs, suffix);
    if (!b) {
        error = "missing NVFP4 record: " + suffix;
        return false;
    }
    std::string e;
    cudaError_t rc = UploadNvfp4Weight(b, base, stream, ring, acc, &e);
    if (rc != cudaSuccess) {
        error = "NVFP4 upload failed: " + suffix + ": " + e;
        return false;
    }
    const auto *r = FindNvfp4Suffix(recs, suffix + ".res");
    if (r) {
        rc = UploadNvfp4Weight(r, res, stream, ring, acc, &e);
        if (rc != cudaSuccess) {
            error = "NVFP4 residual upload failed: " + suffix + ": " + e;
            return false;
        }
    }
    return true;
}

LoopConfig ParseIndex(const fs::path &idx_path, std::string &error)
{
    LoopConfig c;
    std::ifstream f(idx_path, std::ios::binary);
    if (!f) {
        error = "cannot open " + idx_path.string();
        return c;
    }
    const std::string json((std::istreambuf_iterator<char>(f)),
                           std::istreambuf_iterator<char>());
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json);
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS) {
        error = "index parse error: " + idx_path.string();
        return c;
    }
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) {
        error = "index root is not an object";
        return c;
    }
    auto gi = [&](const char *key, int dflt) {
        int64_t v = 0;
        if (root[key].get_int64().get(v) == simdjson::SUCCESS)
            return static_cast<int>(v);
        return dflt;
    };
    auto gd = [&](const char *key, double dflt) {
        double v = 0;
        if (root[key].get_double().get(v) == simdjson::SUCCESS) return v;
        return dflt;
    };
    auto ints = [&](const char *key) {
        std::vector<int> out;
        simdjson::ondemand::array arr;
        if (root[key].get_array().get(arr) == simdjson::SUCCESS)
            for (auto v : arr) {
                int64_t x = 0;
                if (v.get_int64().get(x) == simdjson::SUCCESS)
                    out.push_back(static_cast<int>(x));
            }
        return out;
    };
    const int layout = gi("layout", 0);
    if (!IndexLayoutSupported(layout)) {
        error = IndexLayoutError(layout);
        return c;
    }
    c.hidden = gi("hidden_size", 0);
    c.layers = gi("num_layers", 0);
    c.heads = gi("num_attention_heads", 0);
    c.q_lora = gi("q_lora_rank", 0);
    c.kv_lora = gi("kv_lora_rank", 0);
    c.qk_nope = gi("qk_nope_head_dim", 0);
    c.qk_rope = gi("qk_rope_head_dim", 0);
    c.v_head = gi("v_head_dim", 0);
    c.dense_inter = gi("intermediate_size", 0);
    c.moe_inter = gi("moe_intermediate_size", 0);
    c.first_dense = gi("first_k_dense_replace", 0);
    c.experts = gi("num_experts", 0);
    c.top_k = gi("num_experts_per_tok", 0);
    c.shared_experts = gi("n_shared_experts", 0);
    c.index_heads = gi("index_n_heads", 0);
    c.index_dim = gi("index_head_dim", 0);
    c.index_topk = gi("index_topk", 2048);
    c.vocab = gi("vocab_size", 0);
    c.loop_prelude = gi("loop_prelude_layers", 0);
    c.loop_layers = gi("loop_layers", 0);
    c.loop_cycles = gi("loop_cycles", 0);
    c.loop_coda = gi("loop_coda_layers", 0);
    c.loop_swa = gi("loop_swa_window", 0);
    c.context = gi("max_position_embeddings", 2048);
    c.rms_eps = static_cast<float>(gd("rms_norm_eps", 1e-5));
    c.routed_scaling =
        static_cast<float>(gd("routed_scaling_factor", 2.5));
    c.dense_layers = ints("dense_layers");
    c.moe_layers = ints("moe_layers");
    c.indexer_full = ints("indexer_layers");
    c.eos_ids = ints("eos_token_id");
    c.mtp_layer = gi("mtp_layer", c.layers);
    std::string verr;
    if (!ParseVramBlock(json, c.vram, verr)) {
        error = "invalid vram block: " + verr;
        return c;
    }
    if (c.layers <= 0 || c.hidden <= 0 || c.heads <= 0 || c.vocab <= 0 ||
        c.experts <= 0 || c.top_k <= 0 || c.q_lora <= 0 || c.kv_lora <= 0 ||
        c.qk_nope <= 0 ||
        c.qk_rope <= 0 || c.v_head <= 0 ||
        c.loop_prelude + c.loop_layers + c.loop_coda != c.layers) {
        error = "index geometry is incomplete or inconsistent";
        return c;
    }
    if (c.dense_layers.empty() && c.moe_layers.empty()) {
        for (int l = 0; l < c.layers; ++l) {
            if (l < c.first_dense)
                c.dense_layers.push_back(l);
            else
                c.moe_layers.push_back(l);
        }
    }
    if (c.indexer_full.empty()) {
        for (int l = 0; l < c.layers; ++l)
            if (l < 3 || l % 4 == 2) c.indexer_full.push_back(l);
    }
    if (c.eos_ids.empty()) c.eos_ids = {frozen::kEos0, frozen::kEos1,
                                        frozen::kEos2};
    return c;
}

void FreeNv(lsx_nvfp4::LsxNvfp4Weight &w)
{
    w.Free();
}

}  // namespace

void LoopLayerWeights::Free()
{
    FreeNv(q_a); FreeNv(q_a_res);
    FreeNv(q_b); FreeNv(q_b_res);
    FreeNv(kv_a); FreeNv(kv_a_res);
    FreeNv(o); FreeNv(o_res);
    FreeNv(wk_t); FreeNv(wk_t_res);
    FreeNv(wv); FreeNv(wv_res);
    FreeNv(mlp_gate); FreeNv(mlp_gate_res);
    FreeNv(mlp_up); FreeNv(mlp_up_res);
    FreeNv(mlp_down); FreeNv(mlp_down_res);
    FreeNv(sh_gate); FreeNv(sh_gate_res);
    FreeNv(sh_up); FreeNv(sh_up_res);
    FreeNv(sh_down); FreeNv(sh_down_res);
    FreeNv(idx_wq_b); FreeNv(idx_wq_b_res);
    FreeNv(idx_wk); FreeNv(idx_wk_res);
    if (d_raw_arena) cudaFree(d_raw_arena);
    d_raw_arena = nullptr;
    d_input_norm = d_post_attn_norm = d_q_a_norm = d_kv_a_norm = nullptr;
    d_router_gate = nullptr;
    d_router_bias = nullptr;
    d_idx_weights_proj = d_idx_k_norm_w = d_idx_k_norm_b = nullptr;
    has_indexer = false;
}

void LoopPinnedWeights::Free()
{
    for (auto &l : layers) l.Free();
    layers.clear();
    if (d_global_arena) cudaFree(d_global_arena);
    d_global_arena = nullptr;
    d_embed = d_head = d_final_norm = nullptr;
    for (int i = 0; i < 2; ++i) {
        d_loop_gate_w[i] = nullptr;
        d_loop_gate_b[i] = nullptr;
    }
    resident_bytes = 0;
}

bool LoadGlmLoopDenseWeights(const std::string &model_path,
                             LoopPinnedWeights &pw, cudaStream_t stream,
                             std::string &error)
{
    pw.Free();
    error.clear();
    const fs::path base(model_path);
    const fs::path pinned = base / "pinned";
    if (!fs::exists(pinned)) {
        error = "no pinned dir under " + base.string();
        return false;
    }
    LoopConfig top = ParseIndex(base / "model.index.json", error);
    if (!error.empty()) return false;
    if (!SyntheticGeometryAllowed()) {
        using namespace frozen;
        if (top.hidden != kHidden || top.layers != kLayers ||
            top.heads != kHeads || top.q_lora != kQLora ||
            top.kv_lora != kKvLora || top.qk_nope != kQkNope ||
            top.qk_rope != kQkRope || top.v_head != kVHead ||
            top.experts != kExperts || top.vocab != kVocab ||
            top.loop_prelude != kLoopPrelude ||
            top.loop_layers != kLoopLayers ||
            top.loop_cycles != kLoopCycles || top.loop_coda != kLoopCoda) {
            error = "frozen geometry mismatch in GLM-5.4 artifact";
            return false;
        }
    }
    pw.top = top;
    PinnedStagingRing ring;
    if (!ring.ok()) {
        error = "pinned staging ring init failed";
        return false;
    }
    std::uint64_t acc = 0;

    // ── Globals ──
    {
        auto raw = LoadTensorBatchViews(pinned / "global.arrow");
        if (!raw.ok()) {
            error = "global.arrow read failed: " + raw.status().ToString();
            return false;
        }
        std::vector<UploadJob> jobs;
        auto add = [&](const char *suffix, CvKind kind, void **dst) {
            const auto *t = FindTensorSuffix(*raw, suffix);
            if (!t) {
                error = std::string("missing global tensor: ") + suffix;
                return false;
            }
            jobs.push_back({t, dst, kind, nullptr, nullptr});
            return true;
        };
        if (!add("embed_tokens.weight", CvKind::kBf16ToHalf,
                 reinterpret_cast<void **>(&pw.d_embed)) ||
            !add("lm_head.weight", CvKind::kBf16ToHalf,
                 reinterpret_cast<void **>(&pw.d_head)) ||
            !add("norm.weight", CvKind::kBf16ToHalf,
                 reinterpret_cast<void **>(&pw.d_final_norm)))
            return false;
        for (int c = 0; c < top.loop_cycles; ++c) {
            const std::string w = absl::StrCat("loop_damp_gates.", c, ".weight");
            const std::string b = absl::StrCat("loop_damp_gates.", c, ".bias");
            if (!add(w.c_str(), CvKind::kBf16ToF32,
                     reinterpret_cast<void **>(&pw.d_loop_gate_w[c])) ||
                !add(b.c_str(), CvKind::kBf16ToF32,
                     reinterpret_cast<void **>(&pw.d_loop_gate_b[c])))
                return false;
        }
        size_t arena_bytes = 0;
        std::string e;
        const cudaError_t rc = RunUploadJobs(
            std::move(jobs), &pw.d_global_arena, &arena_bytes, stream, ring,
            acc, &e);
        if (rc != cudaSuccess) {
            error = "global upload failed: " + e;
            return false;
        }
    }

    // ── Per-layer raw + NVFP4 ──
    pw.layers.resize(static_cast<size_t>(top.layers));
    for (int l = 0; l < top.layers; ++l) {
        auto &lw = pw.layers[static_cast<size_t>(l)];
        lw.has_indexer = Contains(top.indexer_full, l);
        const std::string lname = absl::StrCat("layer_", l);
        auto raw = LoadTensorBatchViews(pinned / (lname + ".arrow"));
        if (!raw.ok()) {
            error = lname + ".arrow read failed: " + raw.status().ToString();
            return false;
        }
        auto nv = LoadDenseNvfp4BatchViews(pinned / (lname + "_nvfp4.arrow"));
        if (!nv.ok()) {
            error = lname + "_nvfp4.arrow read failed: " +
                    nv.status().ToString();
            return false;
        }

        std::vector<UploadJob> jobs;
        auto add_raw = [&](const char *suffix, CvKind kind, void **dst) {
            const auto *t = FindTensorSuffix(*raw, suffix);
            if (!t) {
                error = absl::StrCat(lname, ": missing raw tensor ", suffix);
                return false;
            }
            jobs.push_back({t, dst, kind, nullptr, nullptr});
            return true;
        };
        if (!add_raw("input_layernorm.weight", CvKind::kBf16ToHalf,
                     reinterpret_cast<void **>(&lw.d_input_norm)) ||
            !add_raw("post_attention_layernorm.weight", CvKind::kBf16ToHalf,
                     reinterpret_cast<void **>(&lw.d_post_attn_norm)) ||
            !add_raw("q_a_layernorm.weight", CvKind::kBf16ToHalf,
                     reinterpret_cast<void **>(&lw.d_q_a_norm)) ||
            !add_raw("kv_a_layernorm.weight", CvKind::kBf16ToHalf,
                     reinterpret_cast<void **>(&lw.d_kv_a_norm)))
            return false;
        if (Contains(top.moe_layers, l)) {
            if (!add_raw("mlp.gate.weight", CvKind::kBf16ToF32,
                         reinterpret_cast<void **>(&lw.d_router_gate)) ||
                !add_raw("mlp.gate.e_score_correction_bias", CvKind::kF32Raw,
                         reinterpret_cast<void **>(&lw.d_router_bias)))
                return false;
        }
        if (lw.has_indexer) {
            if (!add_raw("self_attn.indexer.weights_proj.weight",
                         CvKind::kBf16ToF32,
                         reinterpret_cast<void **>(&lw.d_idx_weights_proj)) ||
                !add_raw("self_attn.indexer.k_norm.weight",
                         CvKind::kBf16ToF32,
                         reinterpret_cast<void **>(&lw.d_idx_k_norm_w)) ||
                !add_raw("self_attn.indexer.k_norm.bias",
                         CvKind::kBf16ToF32,
                         reinterpret_cast<void **>(&lw.d_idx_k_norm_b)))
                return false;
        }
        size_t arena_bytes = 0;
        std::string e;
        cudaError_t rc = RunUploadJobs(std::move(jobs), &lw.d_raw_arena,
                                       &arena_bytes, stream, ring, acc, &e);
        if (rc != cudaSuccess) {
            error = absl::StrCat(lname, ": raw upload failed: ", e);
            return false;
        }

        auto pair = [&](const std::string &suffix,
                        lsx_nvfp4::LsxNvfp4Weight &b,
                        lsx_nvfp4::LsxNvfp4Weight &r) {
            return UploadPair(*nv, suffix, b, r, stream, ring, acc, error);
        };
        if (!pair("self_attn.q_a_proj.weight", lw.q_a, lw.q_a_res) ||
            !pair("self_attn.q_b_proj.weight", lw.q_b, lw.q_b_res) ||
            !pair("self_attn.kv_a_proj_with_mqa.weight", lw.kv_a, lw.kv_a_res) ||
            !pair("self_attn.o_proj.weight", lw.o, lw.o_res) ||
            !pair("self_attn.kv_b_proj.wk_t", lw.wk_t, lw.wk_t_res) ||
            !pair("self_attn.kv_b_proj.wv", lw.wv, lw.wv_res))
            return false;
        if (Contains(top.dense_layers, l)) {
            if (!pair("mlp.gate_proj.weight", lw.mlp_gate, lw.mlp_gate_res) ||
                !pair("mlp.up_proj.weight", lw.mlp_up, lw.mlp_up_res) ||
                !pair("mlp.down_proj.weight", lw.mlp_down, lw.mlp_down_res))
                return false;
        }
        if (Contains(top.moe_layers, l)) {
            if (!pair("mlp.shared_experts.gate_proj.weight", lw.sh_gate,
                      lw.sh_gate_res) ||
                !pair("mlp.shared_experts.up_proj.weight", lw.sh_up,
                      lw.sh_up_res) ||
                !pair("mlp.shared_experts.down_proj.weight", lw.sh_down,
                      lw.sh_down_res))
                return false;
        }
        if (lw.has_indexer) {
            if (!pair("self_attn.indexer.wq_b.weight", lw.idx_wq_b,
                      lw.idx_wq_b_res) ||
                !pair("self_attn.indexer.wk.weight", lw.idx_wk,
                      lw.idx_wk_res))
                return false;
        }
        lsxcommon::log::info(absl::StrCat("[glm-5.4] loaded layer ", l));
    }
    pw.resident_bytes = acc;
    return true;
}

}  // namespace lsxcommon::glm_moe_loop
#include "lsxcommon/ergo_moe_load.h"

#include "ergo_moe_constants.h"
#include "fast_load_internal.h"

#include "lsxcommon/config_json.h"
#include "lsxcommon/expert_store.h"
#include "lsxcommon/log.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>
#include <simdjson.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace lsxcommon::ergo {
namespace {

using fastload::AlignUp;
using fastload::CvKind;
using fastload::PinnedStagingRing;
using fastload::RunUploadJobs;
using fastload::UploadJob;
using fastload::UploadNvfp4Weight;
using fastload::kArenaAlign;

// EXACT-name lookups. A suffix match is not safe in this family: every name below
// is the tail of another one —
//   "post_attention_norm.weight"     ends with "attention_norm.weight"
//   "shared_expert_output_norm.scale" ends with "expert_output_norm.scale"
// — so a suffix search silently returns the NEIGHBOUR's payload when both are
// the same size (the two row norms are), or trips a shape check for the pair
// that is not. Both were caught by the loader stage on the fixture; on a real
// 595 GB tree the first form would install the wrong norm and only the parity
// gates would notice.
const TensorView *FindTensorNamed(const TensorBatchViews &tensors,
                                  const std::string &name)
{
    for (const auto &t : tensors.tensors)
        if (t.name == name) return &t;
    return nullptr;
}

const DenseNvfp4View *FindNvfp4Named(const DenseNvfp4BatchViews &recs,
                                     const std::string &name)
{
    for (const auto &r : recs.records)
        if (r.name == name) return &r;
    return nullptr;
}


// Minimum device slots: one full top-k working set per layer, so a layer's
// experts never evict each other inside a single decode step.
int64_t MinSlots(int top_k) { return top_k > 0 ? top_k : 8; }

} // namespace

// ── topology ────────────────────────────────────────────────────────────────

ErgoTopology LoadErgoTopology(const std::string &model_path)
{
    ErgoTopology top;
    const std::filesystem::path idx =
        std::filesystem::path(model_path) / "model.index.json";
    std::ifstream f(idx, std::ios::binary);
    if (!f) {
        top.error_msg = "cannot open " + idx.string();
        return top;
    }
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    simdjson::padded_string pad(json.data(), json.size());
    simdjson::ondemand::parser parser;
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS) {
        top.error_msg = "index JSON parse error";
        return top;
    }
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) {
        top.error_msg = "index is not an object";
        return top;
    }
    namespace cf = lsxcommon::config;
    top.num_layers = cf::GetInt(root, "num_layers", 0);
    top.hidden_size = cf::GetInt(root, "hidden_size", 0);
    top.vocab_size = cf::GetInt(root, "vocab_size", 0);
    top.num_attention_heads = cf::GetInt(root, "num_attention_heads", 0);
    top.num_key_value_heads = cf::GetInt(root, "num_key_value_heads", 0);
    top.head_dim = cf::GetInt(root, "head_dim", 0);
    top.rotary_dim = cf::GetInt(root, "rotary_dim", 0);
    top.num_experts = cf::GetInt(root, "num_experts", 0);
    top.num_experts_per_tok = cf::GetInt(root, "num_experts_per_tok", 0);
    top.moe_intermediate_size = cf::GetInt(root, "moe_intermediate_size", 0);
    top.dense_intermediate_size = cf::GetInt(root, "dense_intermediate_size", 0);
    top.shared_intermediate_size =
        cf::GetInt(root, "shared_intermediate_size", 0);
    top.global_attention_every_n_layers =
        cf::GetInt(root, "global_attention_every_n_layers", 0);
    top.local_attention_window = cf::GetInt(root, "local_attention_window", 0);
    top.first_moe_layer = cf::GetInt(root, "first_moe_layer", 0);
    cf::GetDouble(root, "rms_norm_eps", top.rms_norm_eps);
    cf::GetDouble(root, "rope_theta", top.rope_theta);
    cf::GetDouble(root, "router_scaling_factor", top.router_scaling_factor);
    top.eos_token_id = cf::GetInt(root, "eos_token_id", -1);
    top.bos_token_id = cf::GetInt(root, "bos_token_id", -1);
    top.pad_token_id = cf::GetInt(root, "pad_token_id", -1);
    if (auto arr = root["eos_token_ids"].get_array();
        arr.error() == simdjson::SUCCESS) {
        for (auto v : arr.value()) {
            int64_t id = -1;
            if (v.get_int64().get(id) == simdjson::SUCCESS)
                top.eos_ids.push_back(static_cast<int>(id));
        }
    }
    if (top.eos_ids.empty() && top.eos_token_id >= 0)
        top.eos_ids.push_back(top.eos_token_id);

    if (auto arr = root["mlp_layer_types"].get_array();
        arr.error() == simdjson::SUCCESS) {
        for (auto v : arr.value()) {
            std::string_view s;
            if (v.get_string().get(s) == simdjson::SUCCESS)
                top.mlp_types.emplace_back(s);
        }
    }
    if (auto arr = root["full_attention"].get_array();
        arr.error() == simdjson::SUCCESS) {
        for (auto v : arr.value()) {
            bool b = false;
            if (v.get_bool().get(b) == simdjson::SUCCESS)
                top.full_attention.push_back(b);
        }
    }

    if (top.num_layers <= 0 || top.hidden_size <= 0 || top.vocab_size <= 0 ||
        top.num_attention_heads <= 0 || top.num_key_value_heads <= 0 ||
        top.head_dim <= 0 || top.num_experts <= 0 ||
        top.num_experts_per_tok <= 0 || top.moe_intermediate_size <= 0 ||
        top.shared_intermediate_size <= 0) {
        top.error_msg = "model.index.json is missing ergo geometry fields";
        return top;
    }
    // The per-layer dispatch lists are DATA, not a re-derivation: a hybrid
    // checkpoint that changed its stride must not decode with the old pattern.
    if (static_cast<int>(top.mlp_types.size()) != top.num_layers ||
        static_cast<int>(top.full_attention.size()) != top.num_layers) {
        top.error_msg = absl::StrFormat(
            "index dispatch lists disagree with num_layers (%d/%d vs %d)",
            static_cast<int>(top.mlp_types.size()),
            static_cast<int>(top.full_attention.size()), top.num_layers);
        return top;
    }
    return top;
}

KvCacheGeometry ErgoKvGeometry(const ErgoTopology &top, int64_t capacity)
{
    return KvCacheGeometry::Make(KvCacheLayout::kPosMajor, capacity,
                                 top.num_key_value_heads, top.head_dim,
                                 top.num_layers);
}

// ── device expert cache ─────────────────────────────────────────────────────

namespace {

bool AllocateErgoExpertCache(ErgoPinnedWeights &pw, int slots,
                             std::string &error)
{
    gpu::ExpertDeviceCache &c = pw.cache;
    if (c.d_base) cudaFree(c.d_base);
    c = gpu::ExpertDeviceCache{};
    if (slots <= 0) {
        error = "expert cache needs at least one slot";
        return false;
    }
    c.slots = slots;
    c.pack_stride = pw.expert_meta.pack_stride;
    c.scale_stride = pw.expert_meta.scale_stride;
    c.total_experts = pw.top.num_layers * pw.top.num_experts;
    const size_t bytes = c.DeviceBytes();
    void *base = nullptr;
    if (cudaMalloc(&base, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        error = absl::StrFormat("expert cache alloc of %zu B failed", bytes);
        c = gpu::ExpertDeviceCache{};
        return false;
    }
    c.d_base = static_cast<uint8_t *>(base);
    c.d_pack = c.d_base;
    c.d_scale = c.d_base + static_cast<size_t>(slots) *
                               static_cast<size_t>(c.pack_stride);

    c.h_slot_of = new int32_t[static_cast<size_t>(c.total_experts)];
    c.h_slot_owner = new int32_t[static_cast<size_t>(slots)];
    c.h_lru = new int32_t[static_cast<size_t>(slots)];
    c.h_prev = new int32_t[static_cast<size_t>(slots)];
    c.h_next = new int32_t[static_cast<size_t>(slots)];
    c.h_free = new int32_t[static_cast<size_t>(slots)];
    for (int64_t i = 0; i < c.total_experts; ++i) c.h_slot_of[i] = -1;
    for (int i = 0; i < slots; ++i) {
        c.h_slot_owner[i] = -1;
        c.h_lru[i] = i;
        c.h_prev[i] = -1;
        c.h_next[i] = -1;
        c.h_free[i] = slots - 1 - i;  // pop() hands out 0 first
    }
    c.h_free_top = slots;
    c.h_lru_front = -1;
    c.h_lru_back = -1;
    pw.expert_slots = slots;
    return true;
}

} // namespace

// ── resident expert staging ─────────────────────────────────────────────────

int EnsureErgoExpertResident(ErgoPinnedWeights &pw, int layer, int eid,
                             cudaStream_t stream, std::string &error)
{
    gpu::ExpertDeviceCache &c = pw.cache;
    if (c.slots <= 0 || c.d_base == nullptr) {
        error = "expert cache not allocated";
        return -1;
    }
    if (eid < 0 || eid >= pw.top.num_experts) {
        error = absl::StrFormat("expert id %d out of range", eid);
        return -1;
    }
    const int flat = layer * pw.top.num_experts + eid;
    int slot = c.Lookup(flat);
    if (slot >= 0) return slot;

    // Map the host view (mmap, LRU-bounded by the neutral store) then stage it.
    pw.experts.EnsureResident(layer, eid, stream);
    const size_t idx = static_cast<size_t>(flat);
    if (idx >= pw.experts.entries.size() ||
        pw.experts.entries[idx].host_w3 == nullptr) {
        error = absl::StrFormat("expert view missing for layer %d expert %d",
                                layer, eid);
        return -1;
    }
    const ErgoExpertEntry &v = pw.experts.entries[idx];

    slot = c.Insert(flat);
    if (slot < 0) {
        error = "expert cache insert failed";
        return -1;
    }
    uint8_t *pack = c.d_pack + static_cast<size_t>(slot) *
                                  static_cast<size_t>(c.pack_stride);
    uint8_t *scale = c.d_scale + static_cast<size_t>(slot) *
                                      static_cast<size_t>(c.scale_stride);
    // Slot layout: [up packed][down packed] then [up scales][down scales].
    // ExpertSchema carries the non-gated expert's up projection in w3 and its
    // down projection in w2 (w1 is the empty gate plane).
    const ErgoExpertRecord &m = pw.expert_meta;
    const std::pair<const uint8_t *, int64_t> copies[] = {
        {v.host_w3, m.up_packed},
        {v.host_w2, m.down_packed},
    };
    size_t off = 0;
    for (const auto &cp : copies) {
        if (cp.second <= 0) continue;
        if (cp.first == nullptr) {
            error = absl::StrFormat("expert payload missing (layer %d expert "
                                    "%d)", layer, eid);
            return -1;
        }
        const cudaError_t e = cudaMemcpyAsync(pack + off, cp.first,
                                              static_cast<size_t>(cp.second),
                                              cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) {
            error = absl::StrFormat("expert H2D failed: %s",
                                    cudaGetErrorString(e));
            return -1;
        }
        off += static_cast<size_t>(cp.second);
    }
    off = 0;
    const std::pair<const uint8_t *, int64_t> scale_copies[] = {
        {v.host_w3_scales, m.up_scales},
        {v.host_w2_scales, m.down_scales},
    };
    for (const auto &cp : scale_copies) {
        if (cp.second <= 0) continue;
        if (cp.first == nullptr) {
            error = "expert scale payload missing";
            return -1;
        }
        const cudaError_t e = cudaMemcpyAsync(scale + off, cp.first,
                                              static_cast<size_t>(cp.second),
                                              cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) {
            error = absl::StrFormat("expert scale H2D failed: %s",
                                    cudaGetErrorString(e));
            return -1;
        }
        off += static_cast<size_t>(cp.second);
    }
    // Gate/up global scales are per-tensor; the caller reads them off the view.
    return slot;
}

// ── teardown ────────────────────────────────────────────────────────────────

void ErgoPinnedWeights::Free()
{
    for (auto &l : layers) {
        l.attn.wqkv.Free();
        l.attn.wo.Free();
        l.dense_up.Free();
        l.dense_down.Free();
        l.shared_up.Free();
        l.shared_down.Free();
        if (l.attn.d_arena) cudaFree(l.attn.d_arena);
        if (l.d_router) cudaFree(l.d_router);
        if (l.d_router_bias) cudaFree(l.d_router_bias);
        if (l.d_expert_norm) cudaFree(l.d_expert_norm);
        if (l.attn.d_gate) cudaFree(l.attn.d_gate);
        if (l.d_ffn_gate) cudaFree(l.d_ffn_gate);
    }
    layers.clear();
    if (d_embed) cudaFree(d_embed);
    if (d_head) cudaFree(d_head);
    if (d_final_norm) cudaFree(d_final_norm);
    d_embed = nullptr;
    d_head = nullptr;
    d_final_norm = nullptr;
    embed_elems = 0;
    head_elems = 0;

    if (cache.d_base) cudaFree(cache.d_base);
    delete[] cache.h_slot_of;
    delete[] cache.h_slot_owner;
    delete[] cache.h_lru;
    delete[] cache.h_prev;
    delete[] cache.h_next;
    delete[] cache.h_free;
    cache = gpu::ExpertDeviceCache{};
    experts.Free();
    expert_slots = 0;
    resident_bytes = 0;
    loaded = false;
}

void FreeErgoPinnedWeights(ErgoPinnedWeights &pw) { pw.Free(); }

// ── dense (pinned) load ─────────────────────────────────────────────────────

namespace {

} // namespace

bool LoadErgoDenseWeights(const std::string &model_path,
                          const ErgoPassportGeometry &expect,
                          ErgoPinnedWeights &pw, cudaStream_t stream,
                          std::string &error)
{
    namespace fs = std::filesystem;
    pw.Free();
    error.clear();

    ErgoTopology top = LoadErgoTopology(model_path);
    if (top.num_layers <= 0) {
        error = absl::StrCat("topology unreadable: ", top.error_msg);
        return false;
    }
    // Frozen-geometry cross-check (Model Ingestion Protocol step 3).
    if (!SyntheticGeometryAllowed()) {
        if (top.num_layers != expect.layers || top.hidden_size != expect.hidden ||
            top.num_experts != expect.num_experts ||
            top.num_attention_heads != expect.heads ||
            top.num_key_value_heads != expect.kv_heads ||
            top.head_dim != expect.head_dim || top.vocab_size != expect.vocab ||
            top.moe_intermediate_size != expect.moe_intermediate ||
            top.shared_intermediate_size != expect.shared_intermediate) {
            error = absl::StrFormat(
                "frozen passport mismatch: layers %d/%d hidden %d/%d experts "
                "%d/%d", top.num_layers, expect.layers, top.hidden_size,
                expect.hidden, top.num_experts, expect.num_experts);
            return false;
        }
    }
    pw.top = top;

    const int H = top.hidden_size;
    const int E = top.num_experts;
    const int I = top.moe_intermediate_size;
    const int SI = top.shared_intermediate_size;
    const int DI = top.dense_intermediate_size;
    const int QKV = (top.num_attention_heads + 2 * top.num_key_value_heads) *
                    top.head_dim;
    const float eps = static_cast<float>(top.rms_norm_eps);

    PinnedStagingRing ring;
    if (!ring.ok()) {
        error = "pinned staging ring unavailable (raise `ulimit -l`)";
        return false;
    }
    std::uint64_t uploaded = 0;

    // ── globals ──
    {
        auto gv = LoadTensorBatchViews(fs::path(model_path) / "pinned" /
                                       "global.arrow");
        if (!gv.ok()) {
            error = absl::StrCat("global.arrow unreadable: ",
                                 gv.status().ToString());
            return false;
        }
        const auto *emb = FindTensorNamed(*gv, "tok_embeddings.weight");
        const auto *head = FindTensorNamed(*gv, "output.weight");
        const auto *fn = FindTensorNamed(*gv, "norm.weight");
        if (!emb || !head || !fn) {
            error = "global.arrow is missing embed/head/final-norm";
            return false;
        }
        // The artifact stores these on the profile's declared planes: embed and
        // head as BF16 (the "dense.residual" plane), the final norm as F32 (the
        // "norm" plane). The dtype is part of the contract, and a tree with a
        // different plane must fail here rather than upload 2 bytes of every 4
        // and decode garbage.
        for (const TensorView *t : {emb, head}) {
            if (t->dtype != "BF16")
                return (error = absl::StrCat(std::string(t->name),
                                             " is not BF16 in global.arrow")),
                       false;
            if (t->bytes != static_cast<size_t>(top.vocab_size) * H * 2)
                return (error = absl::StrCat(std::string(t->name),
                                             " is not [V,H] at 2 bytes/elem")),
                       false;
        }
        if (fn->dtype != "F32" || fn->bytes != static_cast<size_t>(H) * 4) {
            error = "norm.weight is not F32 [H] in global.arrow";
            return false;
        }
        pw.embed_elems = static_cast<int64_t>(top.vocab_size) * H;
        pw.head_elems = pw.embed_elems;
        void *arena = nullptr;
        size_t arena_bytes = 0;
        // BF16 -> FP16 on device with the shared in-place kernel: no host
        // buffer, no extra plane (the same path every streamed-expert family
        // takes for its embedding table).
        std::vector<UploadJob> jobs = {
            {emb, reinterpret_cast<void **>(&pw.d_embed), CvKind::kBf16ToHalf,
             nullptr, nullptr},
            {head, reinterpret_cast<void **>(&pw.d_head), CvKind::kBf16ToHalf,
             nullptr, nullptr},
        };
        const cudaError_t e = RunUploadJobs(jobs, &arena, &arena_bytes, stream,
                                            ring, uploaded, &error);
        if (e != cudaSuccess) {
            error = absl::StrCat("global upload failed: ", error);
            return false;
        }
        pw.resident_bytes += arena_bytes;
        // The final norm is F32 in the artifact (the profile's norm plane) and
        // FP16 on device, like every other norm in the graph.
        {
            void *norm_arena = nullptr;
            size_t norm_bytes = 0;
            std::vector<UploadJob> njobs = {
                {fn, reinterpret_cast<void **>(&pw.d_final_norm),
                 CvKind::kF32ToHalf, nullptr, nullptr},
            };
            const cudaError_t e = RunUploadJobs(njobs, &norm_arena, &norm_bytes,
                                                stream, ring, uploaded, &error);
            if (e != cudaSuccess) {
                error = absl::StrCat("final norm upload failed: ", error);
                return false;
            }
            pw.resident_bytes += norm_bytes;
        }
    }

    pw.layers.resize(static_cast<size_t>(top.num_layers));

    for (int l = 0; l < top.num_layers; ++l) {
        ErgoLayerWeights &lw = pw.layers[static_cast<size_t>(l)];
        lw.is_moe = top.mlp_types[static_cast<size_t>(l)] == "sparse";
        const std::string layer_tag = absl::StrCat("layer ", l);

        // ── NVFP4 projections of this layer ──
        auto dv = LoadDenseNvfp4BatchViews(fs::path(model_path) / "pinned" /
                                           absl::StrCat("layer_", l,
                                                        "_nvfp4.arrow"));
        if (!dv.ok()) {
            error = absl::StrCat(layer_tag, ": nvfp4 batch unreadable: ",
                                 dv.status().ToString());
            return false;
        }
        const std::string lp = absl::StrCat("layers.", l, ".");
        auto take = [&](const char *suffix, lsx_nvfp4::LsxNvfp4Weight &w,
                        int want_rows, int want_cols) -> bool {
            const DenseNvfp4View *r = FindNvfp4Named(*dv, lp + suffix);
            if (!r) return true;  // optional for this layer kind
            const cudaError_t e = UploadNvfp4Weight(r, w, stream, ring,
                                                    uploaded, &error);
            if (e != cudaSuccess) {
                error = absl::StrCat(layer_tag, ": upload of ", suffix,
                                     " failed: ", error);
                return false;
            }
            if (w.rows != want_rows || w.cols != want_cols) {
                error = absl::StrFormat("%s: %s is [%d,%d], expected [%d,%d]",
                                        layer_tag, suffix, w.rows, w.cols,
                                        want_rows, want_cols);
                return false;
            }
            return true;
        };
        if (!take("attention.wqkv.weight", lw.attn.wqkv, QKV, H)) return false;
        if (!take("attention.wo.weight", lw.attn.wo, H,
                  top.num_attention_heads * top.head_dim))
            return false;
        if (!lw.is_moe) {
            if (!take("feed_forward.up.weight", lw.dense_up, DI, H)) return false;
            if (!take("feed_forward.down.weight", lw.dense_down, H, DI))
                return false;
        } else {
            if (!take("feed_forward.shared_up_proj", lw.shared_up, SI, H))
                return false;
            if (!take("feed_forward.shared_down_proj", lw.shared_down, H,
                      SI))
                return false;
        }

        // ── high-precision per-layer tensors ──
        auto rv = LoadTensorBatchViews(fs::path(model_path) / "pinned" /
                                       absl::StrCat("layer_", l, ".arrow"));
        if (!rv.ok()) {
            error = absl::StrCat(layer_tag, ": raw batch unreadable: ",
                                 rv.status().ToString());
            return false;
        }
        const TensorView *input_norm =
            FindTensorNamed(*rv, lp + "attention_norm.weight");
        const TensorView *post_attn_norm =
            FindTensorNamed(*rv, lp + "post_attention_norm.weight");
        const TensorView *pre_ffn_norm = FindTensorNamed(*rv, lp + "ffn_norm.weight");
        const TensorView *post_ffn_norm =
            FindTensorNamed(*rv, lp + "post_ffn_norm.weight");
        const TensorView *q_norm = FindTensorNamed(*rv, lp + "attention.q_norm.weight");
        const TensorView *k_norm = FindTensorNamed(*rv, lp + "attention.k_norm.weight");
        const TensorView *attn_gate =
            FindTensorNamed(*rv, lp + "post_attention_residual.scale");
        const TensorView *ffn_gate =
            FindTensorNamed(*rv, lp + "post_ffn_residual.scale");
        if (!input_norm || !post_attn_norm || !pre_ffn_norm || !post_ffn_norm ||
            !q_norm || !k_norm || !attn_gate || !ffn_gate) {
            error = absl::StrCat(layer_tag, ": missing norms/residual gates");
            return false;
        }
        {
            void *arena = nullptr;
            size_t arena_bytes = 0;
            __half *a_input = nullptr;
            __half *a_post_attn = nullptr;
            __half *a_pre_ffn = nullptr;
            __half *a_post_ffn = nullptr;
            __half *a_q = nullptr;
            __half *a_k = nullptr;
            std::vector<UploadJob> jobs = {
                {input_norm, reinterpret_cast<void **>(&a_input),
                 CvKind::kF32ToHalf, nullptr, nullptr},
                {post_attn_norm, reinterpret_cast<void **>(&a_post_attn),
                 CvKind::kF32ToHalf, nullptr, nullptr},
                {pre_ffn_norm, reinterpret_cast<void **>(&a_pre_ffn),
                 CvKind::kF32ToHalf, nullptr, nullptr},
                {post_ffn_norm, reinterpret_cast<void **>(&a_post_ffn),
                 CvKind::kF32ToHalf, nullptr, nullptr},
                {q_norm, reinterpret_cast<void **>(&a_q), CvKind::kF32ToHalf,
                 nullptr, nullptr},
                {k_norm, reinterpret_cast<void **>(&a_k), CvKind::kF32ToHalf,
                 nullptr, nullptr},
            };
            if (lw.is_moe) {
                const TensorView *shared_norm =
                    FindTensorNamed(*rv, lp + "feed_forward.shared_expert_output_norm.scale");
                if (!shared_norm) {
                    error = absl::StrCat(layer_tag,
                                         ": missing shared expert output norm");
                    return false;
                }
                jobs.push_back({shared_norm,
                                reinterpret_cast<void **>(&lw.d_shared_norm),
                                CvKind::kF32ToHalf, nullptr, nullptr});
            }
            const cudaError_t e = RunUploadJobs(jobs, &arena, &arena_bytes,
                                                stream, ring, uploaded, &error);
            if (e != cudaSuccess) {
                error = absl::StrCat(layer_tag, ": norm upload failed: ", error);
                return false;
            }
            lw.attn.d_arena = static_cast<__half *>(arena);
            lw.attn.arena_bytes = arena_bytes;
            // RunUploadJobs hands out 256-byte-aligned views in job order.
            lw.attn.d_input_norm = a_input;
            lw.attn.d_post_norm = a_post_attn;
            lw.d_pre_ffn_norm = a_pre_ffn;
            lw.d_post_ffn_norm = a_post_ffn;
            lw.attn.d_q_norm = a_q;
            lw.attn.d_k_norm = a_k;
            pw.resident_bytes += arena_bytes;
        }
        // Residual gates stay F32: the mix is sigmoid/sqrt/exp per channel.
        if (attn_gate->bytes < static_cast<size_t>(H) * 4 ||
            ffn_gate->bytes < static_cast<size_t>(H) * 4) {
            error = absl::StrCat(layer_tag, ": residual gates are not F32 [H]");
            return false;
        }
        if (cudaMalloc(&lw.attn.d_gate, static_cast<size_t>(H) * 4) !=
                cudaSuccess ||
            cudaMalloc(&lw.d_ffn_gate, static_cast<size_t>(H) * 4) !=
                cudaSuccess) {
            error = absl::StrCat(layer_tag, ": residual gate alloc failed");
            return false;
        }
        if (cudaMemcpyAsync(lw.attn.d_gate, attn_gate->data,
                            static_cast<size_t>(H) * 4, cudaMemcpyHostToDevice,
                            stream) != cudaSuccess ||
            cudaMemcpyAsync(lw.d_ffn_gate, ffn_gate->data,
                            static_cast<size_t>(H) * 4, cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
            error = absl::StrCat(layer_tag, ": residual gate upload failed");
            return false;
        }
        pw.resident_bytes += static_cast<size_t>(H) * 8;

        if (!lw.is_moe) continue;

        // ── router ──
        auto rtv = LoadTensorBatchViews(fs::path(model_path) / "router" /
                                        absl::StrCat("layer_", l, ".arrow"));
        if (!rtv.ok()) {
            error = absl::StrCat(layer_tag, ": router batch unreadable: ",
                                 rtv.status().ToString());
            return false;
        }
        const TensorView *gw = FindTensorNamed(*rtv, lp + "feed_forward.gate_kernel");
        const TensorView *gb = FindTensorNamed(*rtv, lp + "feed_forward.router_bias");
        if (!gw || !gb || gw->dtype != "F32" || gb->dtype != "F32" ||
            gw->rank != 2 || gw->shape[0] != E || gw->shape[1] != H ||
            gb->bytes < static_cast<size_t>(E) * 4) {
            error = absl::StrCat(layer_tag,
                                 ": router gate/bias are not F32 [E,H] / [E]");
            return false;
        }
        if (cudaMalloc(&lw.d_router, static_cast<size_t>(E) * H * 4) !=
            cudaSuccess) {
            error = absl::StrCat(layer_tag, ": router alloc failed");
            return false;
        }
        if (cudaMemcpyAsync(lw.d_router, gw->data,
                            static_cast<size_t>(E) * H * 4,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            error = absl::StrCat(layer_tag, ": router upload failed");
            return false;
        }
        if (cudaMalloc(&lw.d_router_bias, static_cast<size_t>(E) * 4) !=
            cudaSuccess) {
            error = absl::StrCat(layer_tag, ": router bias alloc failed");
            return false;
        }
        if (cudaMemcpyAsync(lw.d_router_bias, gb->data,
                            static_cast<size_t>(E) * 4, cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
            error = absl::StrCat(layer_tag, ": router bias upload failed");
            return false;
        }
        pw.resident_bytes += static_cast<size_t>(E) * H * 4 +
                             static_cast<size_t>(E) * 4;

        // ── per-expert output norm scale [E,H] F32 ──
        const TensorView *eon =
            FindTensorNamed(*rv, lp + "feed_forward.expert_output_norm.scale");
        if (!eon || eon->dtype != "F32" || eon->rank != 2 ||
            eon->shape[0] != E || eon->shape[1] != H) {
            error = absl::StrCat(layer_tag,
                                 ": expert_output_norm.scale is not F32 [E,H]");
            return false;
        }
        if (cudaMalloc(&lw.d_expert_norm, static_cast<size_t>(E) * H * 4) !=
            cudaSuccess) {
            error = absl::StrCat(layer_tag, ": expert norm alloc failed");
            return false;
        }
        if (cudaMemcpyAsync(lw.d_expert_norm, eon->data,
                            static_cast<size_t>(E) * H * 4,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            error = absl::StrCat(layer_tag, ": expert norm upload failed");
            return false;
        }
        pw.resident_bytes += static_cast<size_t>(E) * H * 4;
    }
    (void)eps;

    // ── routed-expert host store (neutral: mmap views + LRU) ──
    {
        ErgoExpertDb &db = pw.experts;
        db.num_layers = top.num_layers;
        db.experts_per_layer = top.num_experts;
        db.first_moe_layer = top.first_moe_layer;
        db.scale_block_size = 16;
        // Warm-up is OFF: 16128 experts at ~35 MB each would walk the whole tree
        // once at load, for capacity the LRU fills from real accesses.
        db.warm_on_load = false;
        // The cap bounds open mappings and address space, not RAM: the payload
        // is file-backed page cache, evictable under memory pressure.
        db.max_open = 1024;
        if (const char *env = std::getenv("LSX_ERGO_EXPERT_MAX_OPEN")) {
            const long v = std::atol(env);
            if (v > 0) db.max_open = static_cast<size_t>(v);
        }
        if (!db.Load(model_path, /*fallback=*/true)) {
            error = absl::StrCat("expert store load failed: ", model_path);
            return false;
        }
        pw.expert_meta.up_packed = static_cast<int64_t>(I) * H / 2;
        pw.expert_meta.up_scales = static_cast<int64_t>(I) * H / 16;
        pw.expert_meta.down_packed = static_cast<int64_t>(H) * I / 2;
        pw.expert_meta.down_scales = static_cast<int64_t>(H) * I / 16;
        pw.expert_meta.pack_stride =
            pw.expert_meta.up_packed + pw.expert_meta.down_packed;
        pw.expert_meta.scale_stride =
            pw.expert_meta.up_scales + pw.expert_meta.down_scales;
    }

    // ── device expert cache: every byte the dense side left free, minus a
    // 2 GiB reserve for the session (KV + scratch + the CUDA context) ──
    {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            error = "cudaMemGetInfo failed";
            return false;
        }
        constexpr size_t kReserve = size_t{2} << 30;
        const size_t usable = free_b > kReserve ? free_b - kReserve : 0;
        const size_t per_slot = static_cast<size_t>(pw.expert_meta.pack_stride +
                                                    pw.expert_meta.scale_stride);
        int slots = per_slot == 0 ? 0 : static_cast<int>(usable / per_slot);
        const int floor_slots = static_cast<int>(MinSlots(top.num_experts_per_tok));
        if (slots > 8192) slots = 8192;
        // Fit the reservation into the SAME allocation: drop slots until the
        // block fits what is actually free.
        while (slots > floor_slots &&
               static_cast<size_t>(slots) * per_slot > usable)
            slots = slots * 3 / 4;
        if (slots < floor_slots)
            log::warn(absl::StrFormat(
                "Ergo: only %d expert slots fit %zu MiB of free VRAM "
                "(top-k floor is %d) — decode will stage on every step",
                slots, usable >> 20, floor_slots));
        if (!AllocateErgoExpertCache(pw, slots, error)) return false;
        pw.resident_bytes += static_cast<size_t>(slots) * per_slot;
        log::info(absl::StrFormat(
            "Ergo: %d expert slots (%zu MiB), dense %zu MiB resident", slots,
            static_cast<size_t>(slots) * per_slot >> 20,
            pw.resident_bytes >> 20));
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        error = absl::StrCat("pinned upload drain failed: ",
                             cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    pw.loaded = true;
    return true;
}

bool LoadErgoDenseWeights(const std::string &model_path, ErgoPinnedWeights &pw,
                          cudaStream_t stream, std::string &error)
{
    return LoadErgoDenseWeights(model_path, ErgoPassport(), pw, stream, error);
}

} // namespace lsxcommon::ergo

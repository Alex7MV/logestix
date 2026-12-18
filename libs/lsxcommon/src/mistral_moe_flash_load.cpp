// Mistral 5 Flash loader (Model Ingestion Protocol stage 3).

#include "lsxcommon/mistral_moe_flash_load.h"

#include "mistral_moe_flash_constants.h"
#include "fast_load_internal.h"

#include "lsxcommon/gpu_perf.h"
#include "lsxcommon/log.h"
#include "lsxcommon/resource_governor.h"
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
#include <sstream>

namespace lsxcommon {
namespace mistral_flash {
namespace {

namespace fs = std::filesystem;
namespace frozen = lsxcommon::mistral_flash::frozen;
using lsxcommon::fastload::UploadBytes;

const TensorView *Find(const TensorBatchViews &b, std::string_view name)
{
    for (const auto &t : b.tensors)
        if (t.name == name) return &t;
    return nullptr;
}
const DenseNvfp4View *FindDense(const DenseNvfp4BatchViews &b,
                                std::string_view name)
{
    for (const auto &r : b.records)
        if (r.name == name) return &r;
    return nullptr;
}

bool GetInt(simdjson::dom::element o, const char *k, int &out)
{
    int64_t v = 0;
    if (o[k].get_int64().get(v) != simdjson::SUCCESS) return false;
    out = static_cast<int>(v);
    return true;
}
int GetIntOr(simdjson::dom::element o, const char *k, int dflt)
{
    int v = dflt;
    return GetInt(o, k, v) ? v : dflt;
}
bool GetDouble(simdjson::dom::element o, const char *k, double &out)
{
    double d = 0.0;
    if (o[k].get_double().get(d) == simdjson::SUCCESS)
    {
        out = d;
        return true;
    }
    int64_t i = 0;
    if (o[k].get_int64().get(i) == simdjson::SUCCESS)
    {
        out = static_cast<double>(i);
        return true;
    }
    return false;
}

bool ParseStringArray(simdjson::dom::element o, const char *key,
                      std::vector<std::string> &out)
{
    simdjson::dom::array arr;
    if (o[key].get_array().get(arr) != simdjson::SUCCESS) return false;
    out.clear();
    for (auto v : arr)
    {
        std::string_view s;
        if (v.get_string().get(s) != simdjson::SUCCESS) return false;
        out.emplace_back(s);
    }
    return true;
}
bool ParseIntArray(simdjson::dom::element o, const char *key,
                   std::vector<int> &out)
{
    simdjson::dom::array arr;
    if (o[key].get_array().get(arr) != simdjson::SUCCESS) return false;
    out.clear();
    for (auto v : arr)
    {
        int64_t x = 0;
        if (v.get_int64().get(x) != simdjson::SUCCESS) return false;
        out.push_back(static_cast<int>(x));
    }
    return true;
}

cudaError_t UploadRaw(const TensorView &v, const void **dst,
                      std::vector<const void *> &owned, std::uint64_t &acc)
{
    const uint8_t *raw = nullptr;
    const cudaError_t e = UploadBytes(v.data, v.bytes, &raw, acc);
    if (e != cudaSuccess) return e;
    if (raw) owned.push_back(raw);
    *dst = raw;
    return cudaSuccess;
}

cudaError_t UploadNvfp4(const DenseNvfp4View &v,
                        lsx_nvfp4::LsxNvfp4Weight &w,
                        std::vector<const void *> &owned, std::uint64_t &acc)
{
    const uint8_t *p = nullptr, *s = nullptr;
    cudaError_t e = UploadBytes(v.packed, static_cast<size_t>(v.packed_bytes),
                                &p, acc);
    if (e != cudaSuccess) return e;
    if (p) owned.push_back(p);
    e = UploadBytes(v.scales, static_cast<size_t>(v.scale_bytes), &s, acc);
    if (e != cudaSuccess) return e;
    if (s) owned.push_back(s);
    w.d_packed = p;
    w.d_scales = s;
    w.packed_bytes = v.packed_bytes;
    w.scale_bytes = v.scale_bytes;
    w.global_scale = v.global_scale;
    w.rows = v.rank > 0 ? static_cast<int>(v.shape[0]) : 0;
    w.cols = v.rank > 1 ? static_cast<int>(v.shape[1]) : 0;
    return cudaSuccess;
}

bool AllocateFlashExpertCache(FlashPinnedWeights &pw, int slots,
                             std::string &error)
{
    gpu::ExpertDeviceCache &c = pw.cache;
    c = gpu::ExpertDeviceCache{};
    if (slots <= 0)
    {
        error = "expert cache needs at least one slot";
        return false;
    }
    c.slots = slots;
    c.pack_stride = pw.expert_meta.pack_stride;
    c.scale_stride = pw.expert_meta.scale_stride;
    c.total_experts = pw.top.layers * pw.top.num_experts;
    const std::size_t bytes = c.DeviceBytes();
    void *base = nullptr;
    if (cudaMalloc(&base, bytes) != cudaSuccess)
    {
        (void)cudaGetLastError();
        error = absl::StrFormat("expert cache alloc of %u B failed", bytes);
        c = gpu::ExpertDeviceCache{};
        return false;
    }
    c.d_base = static_cast<uint8_t *>(base);
    c.d_pack = c.d_base;
    c.d_scale = c.d_base + static_cast<std::size_t>(slots) *
                               static_cast<std::size_t>(c.pack_stride);
    c.h_slot_of = new int32_t[static_cast<size_t>(c.total_experts)];
    c.h_slot_owner = new int32_t[static_cast<size_t>(slots)];
    c.h_lru = new int32_t[static_cast<size_t>(slots)];
    c.h_prev = new int32_t[static_cast<size_t>(slots)];
    c.h_next = new int32_t[static_cast<size_t>(slots)];
    c.h_free = new int32_t[static_cast<size_t>(slots)];
    for (int64_t i = 0; i < c.total_experts; ++i) c.h_slot_of[i] = -1;
    for (int i = 0; i < slots; ++i)
    {
        c.h_slot_owner[i] = -1;
        c.h_lru[i] = i;
        c.h_prev[i] = -1;
        c.h_next[i] = -1;
        c.h_free[i] = slots - 1 - i;
    }
    c.h_free_top = slots;
    c.h_lru_front = -1;
    c.h_lru_back = -1;
    pw.expert_slots = slots;
    return true;
}

} // namespace

FlashTopology LoadMistralFlashTopology(const std::string &model_path)
{
    FlashTopology t;
    t.model_path = model_path;
    const fs::path idx = fs::path(model_path) / "model.index.json";
    std::ifstream f(idx, std::ios::binary);
    if (!f)
    {
        t.error_msg = "cannot open " + idx.string();
        return t;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    auto perr = parser.parse(simdjson::padded_string(ss.str())).get(root);
    if (perr != simdjson::SUCCESS)
    {
        t.error_msg = "model.index.json parse error";
        return t;
    }
    t.hidden = GetIntOr(root, "hidden_size", 0);
    t.vocab = GetIntOr(root, "vocab_size", 0);
    t.sublayers = GetIntOr(root, "num_sublayers", 0);
    t.layers = GetIntOr(root, "num_layers", 0);
    t.heads = GetIntOr(root, "num_attention_heads", 0);
    t.kv_heads = GetIntOr(root, "num_key_value_heads", 0);
    t.head_dim = GetIntOr(root, "head_dim", 0);
    t.dense_inter = GetIntOr(root, "dense_intermediate_size", 0);
    t.moe_inter = GetIntOr(root, "moe_intermediate_size", 0);
    t.shared_inter = GetIntOr(root, "shared_intermediate_size", 0);
    t.routed_latent = GetIntOr(root, "routed_latent_size", 0);
    t.num_experts = GetIntOr(root, "num_experts", 0);
    t.top_k = GetIntOr(root, "num_experts_per_tok", 0);
    t.gdp_heads = GetIntOr(root, "gdp_heads", 0);
    t.gdp_k_head = GetIntOr(root, "gdp_k_head_dim", 0);
    t.gdp_v_head = GetIntOr(root, "gdp_v_head_dim", 0);
    t.gdp_householder = GetIntOr(root, "gdp_householder", 0);
    t.conv_kernel = GetIntOr(root, "conv_kernel", 0);
    t.index_heads = GetIntOr(root, "index_n_heads", 0);
    t.index_head_dim = GetIntOr(root, "index_head_dim", 0);
    t.index_topk = GetIntOr(root, "index_topk", 0);
    t.max_context = GetIntOr(root, "max_position_embeddings", 0);
    t.residual_streams = GetIntOr(root, "residual_streams", 0);
    t.bos_id = GetIntOr(root, "bos_token_id", -1);
    t.eos_id = GetIntOr(root, "eos_token_id", -1);
    t.pad_id = GetIntOr(root, "pad_token_id", -1);
    t.unk_id = GetIntOr(root, "unk_token_id", 0);
    t.tokenizer_kind = GetIntOr(root, "tokenizer_kind", 15);
    t.total_experts = GetIntOr(root, "total_experts", 0);
    t.skipped_visual = GetIntOr(root, "skipped_visual_tensors", 0);
    double d = 0.0;
    if (GetDouble(root, "rms_norm_eps", d)) t.rms_eps = d;
    if (GetDouble(root, "activation_tanh_clamp_scale", d))
        t.act_clamp_scale = d;
    if (GetDouble(root, "routed_scale", d)) t.routed_scale = d;
    if (GetDouble(root, "max_forget", d)) t.max_forget = d;
    {
        std::string_view bs;
        if (root["router_bias_space"].get_string().get(bs) ==
                simdjson::SUCCESS &&
            bs == "logit")
            t.router_bias_logit = 1;
        if (!GetDouble(root, "gdp_decay_lower_bound", d))
            t.gdp_decay_lower_bound = 0.0;
        else
            t.gdp_decay_lower_bound = d;
    }

    if (!ParseStringArray(root, "layer_types", t.layer_types) ||
        !ParseStringArray(root, "ffn_layer_types", t.ffn_layer_types) ||
        !ParseIntArray(root, "indexer_layers", t.indexer_layers))
    {
        t.error_msg = "index missing per-layer topology arrays";
        return t;
    }
    if (static_cast<int>(t.layer_types.size()) != t.layers ||
        static_cast<int>(t.ffn_layer_types.size()) != t.layers ||
        static_cast<int>(t.indexer_layers.size()) != t.layers)
    {
        t.error_msg = "index per-layer arrays do not match num_layers";
        return t;
    }
    if (t.hidden <= 0 || t.layers <= 0 || t.vocab <= 0 ||
        t.num_experts <= 0 || t.top_k <= 0)
    {
        t.error_msg = "index missing core geometry fields";
        return t;
    }

    if (!SyntheticGeometryAllowed())
    {
        bool ok = t.hidden == frozen::kHidden && t.layers == frozen::kLayers &&
                  t.sublayers == frozen::kSublayers &&
                  t.vocab == frozen::kVocab && t.heads == frozen::kFullHeads &&
                  t.kv_heads == frozen::kFullKvHeads &&
                  t.head_dim == frozen::kFullHeadDim &&
                  t.dense_inter == frozen::kDenseIntermediate &&
                  t.moe_inter == frozen::kMoeIntermediate &&
                  t.shared_inter == frozen::kSharedIntermediate &&
                  t.routed_latent == frozen::kRoutedLatent &&
                  t.num_experts == frozen::kNumExperts &&
                  t.top_k == frozen::kTopK &&
                  t.gdp_heads == frozen::kGdpHeads &&
                  t.gdp_k_head == frozen::kGdpKHeadDim &&
                  t.gdp_v_head == frozen::kGdpVHeadDim &&
                  t.gdp_householder == frozen::kGdpHouseholder &&
                  t.conv_kernel == frozen::kConvKernel &&
                  t.index_heads == frozen::kIndexHeads &&
                  t.index_head_dim == frozen::kIndexHeadDim &&
                  t.index_topk == frozen::kIndexTopk &&
                  t.residual_streams == frozen::kResidualStreams &&
                  t.router_bias_logit == frozen::kRouterBiasLogit &&
                  static_cast<float>(t.gdp_decay_lower_bound) ==
                      frozen::kGdpDecayLowerBound;
        for (int b = 0; ok && b < t.layers; ++b)
        {
            ok = (t.layer_types[static_cast<size_t>(b)] == "full") ==
                 (frozen::kFullAttn[static_cast<size_t>(b)] != 0);
            const char *want_ffn =
                frozen::kFfn[static_cast<size_t>(b)] == 1
                    ? "dense"
                    : (frozen::kFfn[static_cast<size_t>(b)] == 2 ? "moe"
                                                                 : "none");
            ok = ok && t.ffn_layer_types[static_cast<size_t>(b)] == want_ffn &&
                 t.indexer_layers[static_cast<size_t>(b)] ==
                     static_cast<int>(frozen::kIndexerLayer[
                         static_cast<size_t>(b)]);
        }
        if (!ok)
            t.error_msg = "frozen geometry mismatch between the converted index "
                          "and the Mistral 5 Flash passport";
    }
    return t;
}

void FreeMistralFlashWeights(FlashPinnedWeights &pw)
{
    for (const void *p : pw.owned)
        if (p) cudaFree(const_cast<void *>(p));
    pw.owned.clear();
    pw.layers.clear();
    pw.embed = FlashBf16Weight{};
    pw.head = FlashBf16Weight{};
    pw.final_norm = nullptr;
    pw.final_read_logit = nullptr;

    if (pw.cache.d_base) cudaFree(pw.cache.d_base);
    delete[] pw.cache.h_slot_of;
    delete[] pw.cache.h_slot_owner;
    delete[] pw.cache.h_lru;
    delete[] pw.cache.h_prev;
    delete[] pw.cache.h_next;
    delete[] pw.cache.h_free;
    pw.cache = gpu::ExpertDeviceCache{};
    pw.experts.Free();
    pw.experts_pinned = false;
    pw.expert_slots = 0;
    pw.expert_meta = FlashExpertRecord{};
    pw.expert_w3_gs.clear();
    pw.expert_w2_gs.clear();
    pw.resident_bytes = 0;
    pw.top = FlashTopology{};
}

cudaError_t LoadMistralFlashWeights(const std::string &model_path,
                                   FlashPinnedWeights &pw,
                                   cudaStream_t stream, std::string &error)
{
    error.clear();
    FreeMistralFlashWeights(pw);
    FlashTopology top = LoadMistralFlashTopology(model_path);
    if (top.hidden <= 0)
    {
        error = absl::StrCat("topology error: ", top.error_msg);
        return cudaErrorInvalidValue;
    }
    pw.top = top;
    const int H = top.hidden;
    const int E = top.num_experts;
    const int QDim = top.gdp_heads * top.gdp_k_head;
    const int KDim = top.gdp_heads * top.gdp_householder * top.gdp_k_head;
    const int VDim = top.gdp_heads * top.gdp_householder * top.gdp_v_head;
    const int ODim = top.gdp_heads * top.gdp_v_head;
    const int QSize = top.heads * top.head_dim;
    const int KvSize = top.kv_heads * top.head_dim;

    auto fail = [&error](const std::string &msg) {
        error = msg;
        return cudaErrorInvalidValue;
    };

    // ── globals ─────────────────────────────────────────────────────────────
    {
        auto gv = LoadTensorBatchViews(fs::path(model_path) / "pinned" /
                                       "global.arrow");
        if (!gv.ok())
            return fail(absl::StrCat("global.arrow unreadable: ",
                                     gv.status().ToString()));
        const TensorView *emb = Find(*gv, "tok_embeddings.weight");
        const TensorView *head = Find(*gv, "output.weight");
        const TensorView *fn = Find(*gv, "norm.weight");
        const TensorView *rl = Find(*gv, "wide_residual_readout.read_logit");
        if (!emb || !head || !fn || !rl)
            return fail("global.arrow missing embed/head/norm/read_logit");
        if (emb->dtype != "BF16" || head->dtype != "BF16" || fn->dtype != "BF16")
            return fail("global BF16 table dtype mismatch");
        if (rl->dtype != "F32" || rl->bytes != 3 * sizeof(float))
            return fail("wide_residual_readout.read_logit is not F32 [3]");
        if (emb->bytes != static_cast<size_t>(top.vocab) * H * 2 ||
            head->bytes != static_cast<size_t>(top.vocab) * H * 2 ||
            fn->bytes != static_cast<size_t>(H) * 2)
            return fail("global tensor shape mismatch");
        const void *p = nullptr;
        cudaError_t e = UploadRaw(*emb, &p, pw.owned, pw.resident_bytes);
        if (e != cudaSuccess) return e;
        pw.embed.data = static_cast<const __nv_bfloat16 *>(p);
        pw.embed.rows = top.vocab;
        pw.embed.cols = H;
        pw.embed.bytes = static_cast<int64_t>(emb->bytes);
        e = UploadRaw(*head, &p, pw.owned, pw.resident_bytes);
        if (e != cudaSuccess) return e;
        pw.head.data = static_cast<const __nv_bfloat16 *>(p);
        pw.head.rows = top.vocab;
        pw.head.cols = H;
        pw.head.bytes = static_cast<int64_t>(head->bytes);
        e = UploadRaw(*fn, &p, pw.owned, pw.resident_bytes);
        if (e != cudaSuccess) return e;
        pw.final_norm = static_cast<const __nv_bfloat16 *>(p);
        e = UploadRaw(*rl, &p, pw.owned, pw.resident_bytes);
        if (e != cudaSuccess) return e;
        pw.final_read_logit = static_cast<const float *>(p);
    }

    pw.layers.resize(static_cast<size_t>(top.layers));
    for (int l = 0; l < top.layers; ++l)
    {
        auto &lw = pw.layers[static_cast<size_t>(l)];
        lw.is_full = top.layer_types[static_cast<size_t>(l)] == "full";
        lw.has_ffn = top.ffn_layer_types[static_cast<size_t>(l)] != "none";
        lw.is_moe = top.ffn_layer_types[static_cast<size_t>(l)] == "moe";
        lw.is_dense_ffn =
            top.ffn_layer_types[static_cast<size_t>(l)] == "dense";
        const std::string tag = absl::StrCat("block ", l);

        auto rv = LoadTensorBatchViews(fs::path(model_path) / "pinned" /
                                       absl::StrCat("layer_", l, ".arrow"));
        if (!rv.ok())
            return fail(absl::StrCat(tag, ": raw batch unreadable: ",
                                     rv.status().ToString()));
        auto up_bf16 = [&](const char *name, FlashBf16Weight *w,
                           int64_t rows, int64_t cols) -> cudaError_t {
            const TensorView *v = Find(*rv, name);
            if (!v)
                return fail(absl::StrCat(tag, ": missing ", name));
            if (v->dtype != "BF16")
                return fail(absl::StrCat(tag, ": ", name, " is not BF16"));
            if (rows > 0 && v->bytes != static_cast<size_t>(rows * cols) * 2)
                return fail(absl::StrCat(tag, ": ", name, " shape mismatch"));
            const void *p = nullptr;
            const cudaError_t e =
                UploadRaw(*v, &p, pw.owned, pw.resident_bytes);
            if (e != cudaSuccess) return e;
            if (w)
            {
                w->data = static_cast<const __nv_bfloat16 *>(p);
                w->rows = rows;
                w->cols = cols;
                w->bytes = static_cast<int64_t>(v->bytes);
            }
            return cudaSuccess;
        };
        auto up_bf16_ptr = [&](const char *name,
                               const __nv_bfloat16 **dst,
                               size_t want_bytes) -> cudaError_t {
            const TensorView *v = Find(*rv, name);
            if (!v)
                return fail(absl::StrCat(tag, ": missing ", name));
            if (v->dtype != "BF16" || v->bytes != want_bytes)
                return fail(absl::StrCat(tag, ": ", name, " dtype/size mismatch"));
            const void *p = nullptr;
            const cudaError_t e =
                UploadRaw(*v, &p, pw.owned, pw.resident_bytes);
            if (e != cudaSuccess) return e;
            *dst = static_cast<const __nv_bfloat16 *>(p);
            return cudaSuccess;
        };
        // Copies one BF16 tensor into an existing device buffer (part of a
        // packed multi-projection weight) after validating its shape.
        auto copy_bf16_into = [&](const char *name, __nv_bfloat16 *dst,
                                  int64_t rows, int64_t cols) -> cudaError_t {
            const TensorView *v = Find(*rv, name);
            if (!v)
                return fail(absl::StrCat(tag, ": missing ", name));
            if (v->dtype != "BF16" ||
                v->bytes != static_cast<size_t>(rows * cols) * 2)
                return fail(absl::StrCat(tag, ": ", name, " shape mismatch"));
            const cudaError_t cp =
                cudaMemcpy(static_cast<void *>(dst), v->data, v->bytes,
                           cudaMemcpyHostToDevice);
            if (cp != cudaSuccess) return cp;
            return cudaSuccess;
        };
        // Allocates @p bytes on the device, records the allocation for Free()
        // and returns the pointer.
        auto alloc_owned = [&](size_t bytes, void **out) -> cudaError_t {
            void *p = nullptr;
            const cudaError_t ce = cudaMalloc(&p, bytes);
            if (ce != cudaSuccess) return ce;
            pw.owned.push_back(p);
            pw.resident_bytes += bytes;
            *out = p;
            return cudaSuccess;
        };
        auto up_f32_ptr = [&](const char *name, const float **dst,
                              size_t want_count) -> cudaError_t {
            const TensorView *v = Find(*rv, name);
            if (!v)
                return fail(absl::StrCat(tag, ": missing ", name));
            if (v->dtype != "F32" || v->bytes != want_count * sizeof(float))
                return fail(absl::StrCat(tag, ": ", name, " is not F32[",
                                         want_count, "]"));
            const void *p = nullptr;
            const cudaError_t e =
                UploadRaw(*v, &p, pw.owned, pw.resident_bytes);
            if (e != cudaSuccess) return e;
            *dst = static_cast<const float *>(p);
            return cudaSuccess;
        };

        cudaError_t e = cudaSuccess;
        e = up_bf16_ptr("attention_norm.weight", &lw.attention_norm,
                        static_cast<size_t>(H) * 2);
        if (e != cudaSuccess) return e;
        e = up_f32_ptr("attn_read_logit", &lw.attn_read_logit, 3);
        if (e != cudaSuccess) return e;
        e = up_f32_ptr("attn_write_logit", &lw.attn_write_logit, 3);
        if (e != cudaSuccess) return e;
        e = up_f32_ptr("attn_retention_logit", &lw.attn_retention_logit, 3);
        if (e != cudaSuccess) return e;

        if (!lw.is_full)
        {
            // The five H-column GDP projections are packed row-concatenated
            // [wq | wk | wv | wo_gate | w_decay | w_beta] into one device
            // buffer so the decode step reads them with ONE GEMV (the old six
            // calls averaged 1.27 TB/s; two of them were 24/72-row kernels
            // paying the 5.7 us launch floor each). Same total bytes.
            const int64_t fused_rows =
                static_cast<int64_t>(QDim) + KDim + VDim + ODim +
                top.gdp_heads + top.gdp_heads * top.gdp_householder;
            __nv_bfloat16 *base = nullptr;
            e = alloc_owned(static_cast<size_t>(fused_rows) * H * 2,
                            reinterpret_cast<void **>(&base));
            if (e != cudaSuccess) return e;
            struct Slice {
                const char *name;
                int64_t rows;
                FlashBf16Weight *w;
            };
            const Slice slices[] = {
                {"attention.wq.weight", QDim, &lw.gdp_wq},
                {"attention.wk.weight", KDim, &lw.gdp_wk},
                {"attention.wv.weight", VDim, &lw.gdp_wv},
                {"attention.wo_gate.weight", ODim, &lw.gdp_wo_gate},
                {"attention.w_decay.weight", top.gdp_heads, &lw.gdp_w_decay},
                {"attention.w_beta.weight",
                 static_cast<int64_t>(top.gdp_heads) * top.gdp_householder,
                 &lw.gdp_w_beta},
            };
            int64_t row = 0;
            for (const Slice &sl : slices)
            {
                e = copy_bf16_into(sl.name, base + row * H, sl.rows, H);
                if (e != cudaSuccess) return e;
                sl.w->data = base + row * H;
                sl.w->rows = sl.rows;
                sl.w->cols = H;
                sl.w->bytes = sl.rows * H * 2;
                row += sl.rows;
            }
            // wo has a different column count (ODim), so it stays separate.
            e = up_bf16("attention.wo.weight", &lw.gdp_wo, H, ODim);
            if (e != cudaSuccess) return e;
            e = up_bf16("attention.q_conv1d.weight", &lw.gdp_q_conv, QDim,
                        top.conv_kernel);
            if (e != cudaSuccess) return e;
            e = up_bf16("attention.k_conv1d.weight", &lw.gdp_k_conv, KDim,
                        top.conv_kernel);
            if (e != cudaSuccess) return e;
            e = up_bf16("attention.v_conv1d.weight", &lw.gdp_v_conv, VDim,
                        top.conv_kernel);
            if (e != cudaSuccess) return e;
            e = up_bf16_ptr("attention.o_norm.weight", &lw.gdp_o_norm,
                            static_cast<size_t>(ODim) * 2);
            if (e != cudaSuccess) return e;
            e = up_f32_ptr("attention.decay.A_log", &lw.gdp_a_log,
                           static_cast<size_t>(top.gdp_heads));
            if (e != cudaSuccess) return e;
            e = up_f32_ptr("attention.decay.dt_bias", &lw.gdp_dt_bias,
                           static_cast<size_t>(top.gdp_heads));
            if (e != cudaSuccess) return e;
        }

        if (lw.has_ffn)
        {
            e = up_bf16_ptr("ffn_norm.weight", &lw.ffn_norm,
                            static_cast<size_t>(H) * 2);
            if (e != cudaSuccess) return e;
            e = up_f32_ptr("ffn_read_logit", &lw.ffn_read_logit, 3);
            if (e != cudaSuccess) return e;
            e = up_f32_ptr("ffn_write_logit", &lw.ffn_write_logit, 3);
            if (e != cudaSuccess) return e;
            e = up_f32_ptr("ffn_retention_logit", &lw.ffn_retention_logit, 3);
            if (e != cudaSuccess) return e;
        }

        if (lw.is_moe)
        {
            // gate [E, H] and routed_expert_down_proj [latent, H] share the
            // shortcut input row: pack them into one buffer for one GEMV
            // (outputs are contiguous F32: logits then latent).
            {
                const int64_t fused_rows =
                    static_cast<int64_t>(E) + top.routed_latent;
                __nv_bfloat16 *base = nullptr;
                e = alloc_owned(static_cast<size_t>(fused_rows) * H * 2,
                                reinterpret_cast<void **>(&base));
                if (e != cudaSuccess) return e;
                e = copy_bf16_into("gate.weight", base, E, H);
                if (e != cudaSuccess) return e;
                e = copy_bf16_into("routed_expert_down_proj.weight",
                                   base + static_cast<int64_t>(E) * H,
                                   top.routed_latent, H);
                if (e != cudaSuccess) return e;
                lw.router_gate.data = base;
                lw.router_gate.rows = E;
                lw.router_gate.cols = H;
                lw.router_gate.bytes = static_cast<int64_t>(E) * H * 2;
                lw.routed_down.data =
                    base + static_cast<int64_t>(E) * H;
                lw.routed_down.rows = top.routed_latent;
                lw.routed_down.cols = H;
                lw.routed_down.bytes =
                    static_cast<int64_t>(top.routed_latent) * H * 2;
            }
            e = up_f32_ptr("router_biases", &lw.router_biases,
                           static_cast<size_t>(E));
            if (e != cudaSuccess) return e;
            e = up_bf16_ptr("shortcut_moe_pre_norm.weight", &lw.shortcut_norm,
                            static_cast<size_t>(H) * 2);
            if (e != cudaSuccess) return e;
            e = up_f32_ptr("shortcut_read_logit", &lw.shortcut_read_logit, 3);
            if (e != cudaSuccess) return e;
            e = up_bf16_ptr("routed_expert_norm.weight", &lw.routed_norm,
                            static_cast<size_t>(top.routed_latent) * 2);
            if (e != cudaSuccess) return e;
            e = up_bf16("routed_expert_up_proj.weight", &lw.routed_up, H,
                        top.routed_latent);
            if (e != cudaSuccess) return e;
        }

        // NVFP4 projections of this block, when any.
        const fs::path nv_path =
            fs::path(model_path) / "pinned" / absl::StrCat("layer_", l, "_nvfp4.arrow");
        if (lw.is_full || lw.has_ffn)
        {
            auto dv = LoadDenseNvfp4BatchViews(nv_path);
            if (!dv.ok())
                return fail(absl::StrCat(tag, ": nvfp4 batch unreadable: ",
                                         dv.status().ToString()));
            auto take = [&](const char *name, lsx_nvfp4::LsxNvfp4Weight &w,
                            int want_rows, int want_cols) -> cudaError_t {
                const DenseNvfp4View *r = FindDense(*dv, name);
                if (!r)
                    return fail(absl::StrCat(tag, ": missing NVFP4 ", name));
                const cudaError_t ce =
                    UploadNvfp4(*r, w, pw.owned, pw.resident_bytes);
                if (ce != cudaSuccess) return ce;
                if (w.rows != want_rows || w.cols != want_cols)
                    return fail(absl::StrCat(tag, ": ", name, " shape mismatch"));
                return cudaSuccess;
            };
            if (lw.is_full)
            {
                e = take("attention.wq.weight", lw.full_wq, QSize, H);
                if (e != cudaSuccess) return e;
                e = take("attention.wk.weight", lw.full_wk, KvSize, H);
                if (e != cudaSuccess) return e;
                e = take("attention.wv.weight", lw.full_wv, KvSize, H);
                if (e != cudaSuccess) return e;
                e = take("attention.wo.weight", lw.full_wo, H, QSize);
                if (e != cudaSuccess) return e;
                e = take("attention.indexer.wq_b.weight", lw.indexer_wq_b,
                         top.index_heads * top.index_head_dim, H);
                if (e != cudaSuccess) return e;
                // indexer.wk [idx_dim, H] and weights_proj [idx_heads, H]
                // read the same normed row: one packed buffer, one GEMV.
                {
                    const int64_t fused_rows =
                        static_cast<int64_t>(top.index_head_dim) +
                        top.index_heads;
                    __nv_bfloat16 *base = nullptr;
                    e = alloc_owned(static_cast<size_t>(fused_rows) * H * 2,
                                    reinterpret_cast<void **>(&base));
                    if (e != cudaSuccess) return e;
                    e = copy_bf16_into("attention.indexer.wk.weight", base,
                                       top.index_head_dim, H);
                    if (e != cudaSuccess) return e;
                    e = copy_bf16_into(
                        "attention.indexer.weights_proj.weight",
                        base + static_cast<int64_t>(top.index_head_dim) * H,
                        top.index_heads, H);
                    if (e != cudaSuccess) return e;
                    lw.indexer_wk.data = base;
                    lw.indexer_wk.rows = top.index_head_dim;
                    lw.indexer_wk.cols = H;
                    lw.indexer_wk.bytes =
                        static_cast<int64_t>(top.index_head_dim) * H * 2;
                    lw.indexer_weights_proj.data =
                        base + static_cast<int64_t>(top.index_head_dim) * H;
                    lw.indexer_weights_proj.rows = top.index_heads;
                    lw.indexer_weights_proj.cols = H;
                    lw.indexer_weights_proj.bytes =
                        static_cast<int64_t>(top.index_heads) * H * 2;
                }
                e = up_bf16_ptr("attention.indexer.q_input_norm.weight",
                                &lw.indexer_q_norm_w,
                                static_cast<size_t>(H) * 2);
                if (e != cudaSuccess) return e;
                e = up_bf16_ptr("attention.indexer.q_input_norm.bias",
                                &lw.indexer_q_norm_b,
                                static_cast<size_t>(H) * 2);
                if (e != cudaSuccess) return e;
                e = up_bf16_ptr("attention.indexer.k_norm.weight",
                                &lw.indexer_k_norm_w,
                                static_cast<size_t>(top.index_head_dim) * 2);
                if (e != cudaSuccess) return e;
                e = up_bf16_ptr("attention.indexer.k_norm.bias",
                                &lw.indexer_k_norm_b,
                                static_cast<size_t>(top.index_head_dim) * 2);
                if (e != cudaSuccess) return e;
            }
            if (lw.is_dense_ffn)
            {
                e = take("ffn.ffn.w1.weight", lw.dense_w1, top.dense_inter, H);
                if (e != cudaSuccess) return e;
                e = take("ffn.ffn.w2.weight", lw.dense_w2, H, top.dense_inter);
                if (e != cudaSuccess) return e;
            }
            if (lw.is_moe)
            {
                e = take("shared_experts.w1.weight", lw.shared_w1,
                         top.shared_inter, H);
                if (e != cudaSuccess) return e;
                e = take("shared_experts.w2.weight", lw.shared_w2, H,
                         top.shared_inter);
                if (e != cudaSuccess) return e;
            }
        }
    }

    // ── routed expert host store + device slot cache ────────────────────────
    pw.expert_meta.up_packed =
        static_cast<int64_t>(top.moe_inter) * top.routed_latent / 2;
    pw.expert_meta.up_scales =
        static_cast<int64_t>(top.moe_inter) * top.routed_latent / 16;
    pw.expert_meta.down_packed =
        static_cast<int64_t>(top.routed_latent) * top.moe_inter / 2;
    pw.expert_meta.down_scales =
        static_cast<int64_t>(top.routed_latent) * top.moe_inter / 16;
    pw.expert_meta.pack_stride =
        pw.expert_meta.up_packed + pw.expert_meta.down_packed;
    pw.expert_meta.scale_stride =
        pw.expert_meta.up_scales + pw.expert_meta.down_scales;

    pw.experts.num_layers = top.layers;
    pw.experts.experts_per_layer = E;
    pw.experts.max_open = 1024;
    pw.experts.warm_on_load = false;
    pw.experts.first_moe_layer = 0;
    pw.experts.scale_block_size = 16;
    pw.experts.log_prefix = "[mistral-flash-expert] ";
    if (!pw.experts.Load(model_path, false))
    {
        error = absl::StrCat("expert store load failed: ", pw.experts.error_msg);
        return cudaErrorInvalidValue;
    }
    // Pin the whole routed-expert host store (the Flash set is ~228 GB and the
    // host has 768 GB RAM): a pageable cudaMemcpyAsync blocks the host until
    // the stream drains, which was 10.7 s of a 19.4 s token trace. With the
    // store pinned every staging copy is an asynchronous DMA. Set
    // LSX_MISTRAL_FLASH_PIN_EXPERTS=0 to fall back to the mmap LRU store.
    const bool pin_experts = [] {
        const char *v = std::getenv("LSX_MISTRAL_FLASH_PIN_EXPERTS");
        return v == nullptr || v[0] != '0';
    }();
    if (pin_experts)
    {
        for (int l = 0; l < top.layers; ++l)
            if (top.ffn_layer_types[static_cast<size_t>(l)] != "moe")
                for (int e = 0; e < E; ++e)
                    pw.experts.paths[static_cast<size_t>(l) * E + e].clear();
        pw.experts.pin_chunk_bytes = int64_t{16} << 30;
        pw.experts.LoadParallelParse(64);
        if (pw.experts.PinChunked<moe::MoEExpertDb::PinLayout::kStream>(32))
            pw.experts_pinned = true;
        else
        {
            pw.experts.lru.clear();
            lsxcommon::log::warn(
                "[mistral-flash-expert] host pinning unavailable; falling back "
                "to the mmap LRU store (set LSX_MISTRAL_FLASH_PIN_EXPERTS=0 to "
                "skip the attempt)");
        }
    }

    const int total_experts = top.layers * E;
    pw.expert_w3_gs.assign(static_cast<size_t>(total_experts), 0.0f);
    pw.expert_w2_gs.assign(static_cast<size_t>(total_experts), 0.0f);
    const size_t per_expert = static_cast<size_t>(pw.expert_meta.pack_stride +
                                                  pw.expert_meta.scale_stride);
    int slots = total_experts;
    if (const char *env = std::getenv("LSX_MISTRAL_FLASH_EXPERT_CACHE_SLOTS"))
    {
        const int v = std::atoi(env);
        if (v > 0) slots = std::min(v, total_experts);
    }
    else
    {
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
            // The 8 GiB default reserve is calibrated for families with big
            // generation arenas; this model's whole session scratch is well
            // under 200 MiB at the canonical context, so a 1 GiB reserve is
            // enough and the freed ~7 GiB buys ~2100 more expert slots.
            slots = lifecycle::ExpertCacheSlots(
                free_bytes, per_expert, total_experts,
                perf::CurrentKnobs().expert_slots_pct,
                static_cast<std::size_t>(1) << 30);
    }
    if (slots <= 0) slots = std::min(total_experts, 16);
    if (slots > total_experts) slots = total_experts;
    if (!AllocateFlashExpertCache(pw, slots, error)) return cudaErrorMemoryAllocation;
    if (stream) cudaStreamSynchronize(stream);
    return cudaSuccess;
}

int EnsureMistralFlashExpertResident(FlashPinnedWeights &pw, int layer, int eid,
                                    cudaStream_t stream, std::string &error)
{
    gpu::ExpertDeviceCache &c = pw.cache;
    if (c.slots <= 0 || c.d_base == nullptr)
    {
        error = "expert cache not allocated";
        return -1;
    }
    if (eid < 0 || eid >= pw.top.num_experts)
    {
        error = absl::StrFormat("expert id %d out of range", eid);
        return -1;
    }
    const int flat = layer * pw.top.num_experts + eid;
    int slot = c.Lookup(flat);
    if (slot >= 0) return slot;

    if (!pw.experts_pinned) pw.experts.EnsureResident(layer, eid, stream);
    const size_t idx = static_cast<size_t>(flat);
    if (idx >= pw.experts.entries.size() ||
        pw.experts.entries[idx].host_w3 == nullptr ||
        pw.experts.entries[idx].host_w2 == nullptr)
    {
        error = absl::StrFormat("expert view missing for layer %d expert %d",
                                layer, eid);
        return -1;
    }
    const moe::MoEExpertEntry &v = pw.experts.entries[idx];
    pw.expert_w3_gs[idx] = v.w3_global_scale;
    pw.expert_w2_gs[idx] = v.w2_global_scale;

    slot = c.Insert(flat);
    if (slot < 0)
    {
        error = "expert cache insert failed";
        return -1;
    }
    uint8_t *pack = c.d_pack + static_cast<size_t>(slot) *
                                  static_cast<size_t>(c.pack_stride);
    uint8_t *scale = c.d_scale + static_cast<size_t>(slot) *
                                      static_cast<size_t>(c.scale_stride);
    const FlashExpertRecord &m = pw.expert_meta;
    const std::pair<const uint8_t *, int64_t> copies[] = {
        {v.host_w3, m.up_packed},
        {v.host_w2, m.down_packed},
    };
    size_t off = 0;
    for (const auto &cp : copies)
    {
        if (cp.second <= 0) continue;
        if (cp.first == nullptr)
        {
            error = absl::StrFormat("expert payload missing (layer %d expert %d)",
                                    layer, eid);
            return -1;
        }
        const cudaError_t e = cudaMemcpyAsync(
            pack + off, cp.first, static_cast<size_t>(cp.second),
            cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess)
        {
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
    for (const auto &cp : scale_copies)
    {
        if (cp.second <= 0) continue;
        if (cp.first == nullptr)
        {
            error = "expert scale payload missing";
            return -1;
        }
        const cudaError_t e = cudaMemcpyAsync(
            scale + off, cp.first, static_cast<size_t>(cp.second),
            cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess)
        {
            error = absl::StrFormat("expert scale H2D failed: %s",
                                    cudaGetErrorString(e));
            return -1;
        }
        off += static_cast<size_t>(cp.second);
    }
    return slot;
}

} // namespace mistral_flash
} // namespace lsxcommon

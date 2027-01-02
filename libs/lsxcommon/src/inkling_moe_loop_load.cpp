#include "lsxcommon/inkling_moe_loop_load.h"
#include "lsxcommon/index_layout.h"
#include "lsxcommon/config_json.h"

#include "inkling_moe_loop_constants.h"

#include "lsxcommon/log.h"
#include "lsxcommon/schema.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>
#include <simdjson.h>

#include "lsxcommon/layer_codec_map.h"
#include "lsxstorage/artifact.h"

#include "lsxcommon/synthetic_geometry.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string_view>

namespace lsxcommon::inkling {
namespace frozen = lsxcommon::inkling::loop::frozen;
namespace {

using lsxcommon::config::GetDouble;
inline bool get_d(simdjson::ondemand::object &o, const char *k, double &out)
{
    return GetDouble(o, k, out);
}

namespace fs = std::filesystem;

bool get_i(simdjson::ondemand::object &o, const char *k, int &out)
{
    int64_t v;
    if (o[k].get_int64().get(v) != simdjson::SUCCESS) return false;
    out = static_cast<int>(v);
    return true;
}

bool get_b(simdjson::ondemand::object &o, const char *k, bool &out)
{
    bool v;
    if (o[k].get_bool().get(v) != simdjson::SUCCESS) return false;
    out = v;
    return true;
}

}  // namespace

arrow::Status LoadInklingLoopTopology(const std::string &model_path,
                                      InklingLoopTopology &out,
                                      const std::vector<uint64_t> *layer_codec)
{
    out = InklingLoopTopology{};
    const fs::path idx = fs::path(model_path) / "model.index.json";
    std::ifstream f(idx);
    if (!f) return arrow::Status::IOError("cannot open ", idx.string());
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());

    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json);
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS) {
        out.error_msg = "index JSON parse error";
        return arrow::Status::Invalid("inkling loop index: parse error");
    }
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS)
        return arrow::Status::Invalid("inkling loop index: root is not an object");

    int64_t layout_v = 0;
    if (root["layout"].get_int64().get(layout_v) == simdjson::SUCCESS)
        out.layout = layout_v;
    if (!lsxcommon::IndexLayoutSupported(out.layout)) {
        // One refusal text for every loader in the tree, naming both numbers and
        // the fix. The old text interpolated the caller's format tag here, so it
        // read "expected format logestix-inkling-2-mini, got 1" — describing a
        // gate that no longer compares tags.
        out.error_msg = lsxcommon::IndexLayoutError(out.layout);
        return arrow::Status::Invalid(out.error_msg);
    }
    std::string_view s;
    if (root["source_model_type"].get_string().get(s) == simdjson::SUCCESS)
        out.source_model_type.assign(s.data(), s.size());

    get_i(root, "num_layers", out.num_layers);
    get_i(root, "hidden_size", out.hidden);
    get_i(root, "vocab_size", out.vocab);
    get_i(root, "unpadded_vocab_size", out.unpadded_vocab);
    get_i(root, "num_attention_heads", out.num_heads);
    get_i(root, "num_key_value_heads", out.num_kv_heads);
    get_i(root, "head_dim", out.head_dim);
    get_i(root, "d_rel", out.d_rel);
    get_i(root, "rel_extent", out.rel_extent);
    get_i(root, "sliding_window_size", out.sliding_window);
    get_i(root, "conv_kernel", out.conv_kernel);
    get_i(root, "attn_res_block", out.attn_res_block);
    get_i(root, "num_experts", out.num_experts);
    get_i(root, "num_experts_per_tok", out.top_k);
    get_i(root, "moe_intermediate_size", out.moe_intermediate);
    get_i(root, "num_shared_experts", out.shared_experts);
    get_i(root, "log_scaling_n_floor", out.log_scaling_n_floor);
    get_i(root, "loop_start", out.loop_start);
    get_i(root, "loop_end", out.loop_end);
    get_i(root, "loop_passes", out.loop_passes);
    // The slab ceiling and the capability flag. An index without them is a
    // fixed-pass tree from before varloop existed: its own count IS its
    // ceiling, so both defaults reproduce the previous behaviour exactly.
    if (!get_i(root, "loop_passes_max", out.loop_passes_max))
        out.loop_passes_max = out.loop_passes;
    get_b(root, "varloop", out.varloop);
    get_i(root, "loop_gate_rank", out.loop_gate_rank);
    get_i(root, "bos_id", out.bos_id);
    get_i(root, "eos_id", out.eos_id);
    get_i(root, "stop_id_alt", out.stop_id_alt);
    get_i(root, "pad_id", out.pad_id);
    get_i(root, "tokenizer_kind", out.tokenizer_kind);
    get_i(root, "skipped_visual_tensors", out.skipped_visual);
    get_i(root, "int8_tensor_count", out.int8_tensor_count);
    if (root["profile"].get_string().get(s) == simdjson::SUCCESS)
        out.profile.assign(s.data(), s.size());
    get_d(root, "attn_scale_denom", out.attn_scale_denom);
    get_d(root, "rms_norm_eps", out.rms_eps);
    get_d(root, "qk_l2_clip", out.qk_l2_clip);
    get_d(root, "rel_l2_clip", out.rel_l2_clip);
    get_d(root, "log_scaling_alpha", out.log_scaling_alpha);
    get_d(root, "mlp_gate_softcap", out.mlp_gate_softcap);
    get_d(root, "mlp_up_softcap", out.mlp_up_softcap);
    get_d(root, "final_logit_softcap", out.final_logit_softcap);
    get_d(root, "routed_scaling_factor", out.route_scale);
    get_b(root, "moe_renormalize", out.moe_renormalize);

    if (auto arr = root["full_layers"].get_array();
        arr.error() == simdjson::SUCCESS)
        for (auto e : arr.value()) {
            int64_t v = 0;
            if (e.get_int64().get(v) == simdjson::SUCCESS)
                out.full_layers.push_back(static_cast<int>(v));
        }
    if (auto arr = root["sliding_layers"].get_array();
        arr.error() == simdjson::SUCCESS)
        for (auto e : arr.value()) {
            int64_t v = 0;
            if (e.get_int64().get(v) == simdjson::SUCCESS)
                out.sliding_layers.push_back(static_cast<int>(v));
        }
    // NO per-layer codec keys are read here (design §2.4.3 rule 5). Which
    // expert layers are NVFP4 and which are MXFP8 comes from
    // artifact.fb::layer_codec, projected onto these flags by the model after
    // BeginLoad — one source of truth, and the index cannot contradict it.
    // No per-layer evidence in the index (rule 5 removed those keys), so derive
    // it from the BYTES: the same classification artifact.fb records, pointed at
    // a tree that may not have an artifact yet (a fixture, or the moment between
    // conversion and emit). Doing it here keeps the topology self-sufficient for
    // every caller — including the tests that parse it directly, with no model
    // to project for them — and the model may still override it from
    // artifact.fb, which is the authority once one exists.
    if (out.expert_nvfp4.empty() || out.expert_fp8.empty() ||
        out.expert_int8.empty()) {
        if (layer_codec != nullptr && !layer_codec->empty()) {
            lsxcommon::ProjectLayerCodecs(*layer_codec, &out.expert_nvfp4,
                                          &out.expert_fp8, &out.expert_int8);
        } else {
            const auto scan = lsx::storage::ScanArtifactTree(model_path);
            if (!scan.layer_codec.empty())
                lsxcommon::ProjectLayerCodecs(scan.layer_codec,
                                              &out.expert_nvfp4,
                                              &out.expert_fp8,
                                              &out.expert_int8);
        }
    }

    if (out.num_layers <= 0 || out.hidden <= 0 || out.num_experts <= 0 ||
        static_cast<int>(out.full_layers.size() + out.sliding_layers.size()) !=
            out.num_layers) {
        out.error_msg = "index is missing the layer partition";
        return arrow::Status::Invalid("inkling loop index: ", out.error_msg);
    }
    if (out.loop_passes < 1 || out.loop_start <= 0 ||
        out.loop_start >= out.loop_end || out.loop_end > out.num_layers ||
        out.loop_gate_rank <= 0) {
        out.error_msg = "index is missing a valid loop core";
        return arrow::Status::Invalid("inkling loop index: ", out.error_msg);
    }
    // The slab must cover the run: a ceiling below the active count would write
    // past the allocation, and a non-varloop tree has no separate ceiling.
    if (out.loop_passes_max < out.loop_passes || out.loop_passes_max < 1) {
        out.error_msg = absl::StrFormat(
            "loop_passes_max %d cannot be below loop_passes %d",
            out.loop_passes_max, out.loop_passes);
        return arrow::Status::Invalid("inkling loop index: ", out.error_msg);
    }
    return arrow::Status::OK();
}

bool InklingLoopTopologyMatchesFrozenGeometry(const InklingLoopTopology &top)
{
    if (SyntheticGeometryAllowed()) return true;
    return top.num_layers == frozen::kLayers && top.hidden == frozen::kHidden &&
           top.vocab == frozen::kVocab &&
           top.unpadded_vocab == frozen::kBaseVocab &&
           top.num_heads == frozen::kHeads &&
           top.num_kv_heads == frozen::kKvHeads &&
           top.head_dim == frozen::kHeadDim && top.d_rel == frozen::kDRel &&
           top.rel_extent == frozen::kRelExtent &&
           top.sliding_window == frozen::kSlidingWindow &&
           top.conv_kernel == frozen::kConvKernel &&
           top.attn_res_block == frozen::kAttnResBlock &&
           top.num_experts == frozen::kExperts && top.top_k == frozen::kTopK &&
           top.moe_intermediate == frozen::kMoeIntermediate &&
           top.shared_experts == frozen::kSharedExperts &&
           top.loop_start == frozen::kLoopStart &&
           top.loop_end == frozen::kLoopEnd &&
           top.loop_gate_rank == frozen::kLoopGateRank &&
           top.log_scaling_n_floor == frozen::kLogScaleFloor &&
           static_cast<int>(top.full_layers.size()) == frozen::kFullLayerCount;
}

bool InklingLoopLoopCoreMatches(const InklingLoopTopology &top, int passes_min,
                                int passes_max)
{
    if (SyntheticGeometryAllowed()) return true;
    return top.loop_passes >= passes_min && top.loop_passes <= passes_max &&
           top.loop_passes_max >= top.loop_passes &&
           top.loop_passes_max <= passes_max;
}

bool InklingLoopTopologyMatchesFrozen(const InklingLoopTopology &top)
{
    // The fixed-pass row: exactly one legal count, no capability flag, and the
    // ceiling is that same count.
    return InklingLoopTopologyMatchesFrozenGeometry(top) &&
           InklingLoopLoopCoreMatches(top, frozen::kLoopPasses,
                                      frozen::kLoopPasses) &&
           (!top.varloop || SyntheticGeometryAllowed());
}

namespace {

// ── upload helpers ─────────────────────────────────────────────────────────
const TensorView *FindRaw(const TensorBatchViews &v, std::string_view n)
{
    for (const auto &t : v.tensors)
        if (t.name == n) return &t;
    return nullptr;
}

// BF16 -> F32. NOT `__ushort_as_half`: BF16 and FP16 share a width but not an
// exponent bias (127 vs 15); reinterpreting the bits corrupts every weight.
inline float Bf16BitsToFloat(uint16_t b)
{
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

// BF16 (or F32) host view -> FP16 device tensor.
__half *UploadHalf(const TensorView &t, cudaStream_t s)
{
    const size_t n = t.bytes / (t.dtype == "F32" ? 4 : 2);
    std::vector<__half> h(n);
    if (t.dtype == "F32") {
        const float *f = reinterpret_cast<const float *>(t.data);
        for (size_t i = 0; i < n; ++i) h[i] = __float2half(f[i]);
    } else {
        for (size_t i = 0; i < n; ++i) {
            const uint16_t b =
                static_cast<uint16_t>(t.data[2 * i] | (t.data[2 * i + 1] << 8));
            h[i] = __float2half(Bf16BitsToFloat(b));
        }
    }
    void *d = nullptr;
    if (cudaMalloc(&d, n * sizeof(__half)) != cudaSuccess) return nullptr;
    cudaMemcpyAsync(d, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice, s);
    return static_cast<__half *>(d);
}

// BF16/F32 host view -> FP32 device tensor (the reference keeps these at full
// precision: the L2-clip scales, the relative bank, the router, the gates).
float *UploadF32(const TensorView &t, cudaStream_t s)
{
    const size_t n = t.bytes / (t.dtype == "F32" ? 4 : 2);
    std::vector<float> h(n);
    if (t.dtype == "F32") {
        std::memcpy(h.data(), t.data, n * 4);
    } else {
        const uint16_t *b = reinterpret_cast<const uint16_t *>(t.data);
        for (size_t i = 0; i < n; ++i) h[i] = Bf16BitsToFloat(b[i]);
    }
    void *d = nullptr;
    if (cudaMalloc(&d, n * sizeof(float)) != cudaSuccess) return nullptr;
    cudaMemcpyAsync(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice, s);
    return static_cast<float *>(d);
}

std::string LayerName(int layer, const char *rest)
{
    return absl::StrCat("model.llm.layers.", layer, ".", rest);
}

bool RequireDenseF16(const TensorBatchViews &v, int layer, const char *rest,
                     InklingLoopDenseF16 &out, cudaStream_t s, const char *tag)
{
    const std::string name = LayerName(layer, rest);
    const TensorView *t = FindRaw(v, name);
    if (t == nullptr) {
        log::error(absl::StrFormat("[inkling_loop_load] missing tensor %s (%s)",
                                   name, tag));
        return false;
    }
    if (t->dtype == "I8") {
        log::error(absl::StrFormat(
            "[inkling_loop_load] %s is an I8 plane but this tree is not the "
            "int8-w8a16 profile",
            name));
        return false;
    }
    if (t->rank != 2) {
        log::error(absl::StrFormat("[inkling_loop_load] %s is not 2-D", name));
        return false;
    }
    out.rows = static_cast<int>(t->shape[0]);
    out.cols = static_cast<int>(t->shape[1]);
    out.d = UploadHalf(*t, s);
    if (out.d == nullptr) {
        log::error(absl::StrFormat("[inkling_loop_load] upload failed for %s",
                                   name));
        return false;
    }
    return true;
}

bool RequireRaw(const TensorBatchViews &v, int layer, const char *rest,
                std::string_view want_dtype, const char *tag,
                std::function<void(const TensorView &)> take)
{
    const std::string name = LayerName(layer, rest);
    const TensorView *t = FindRaw(v, name);
    if (t == nullptr) {
        log::error(absl::StrFormat("[inkling_loop_load] missing tensor %s (%s)",
                                   name, tag));
        return false;
    }
    if (t->dtype != want_dtype) {
        log::error(absl::StrFormat(
            "[inkling_loop_load] %s has dtype %s, expected %s", name,
            std::string(t->dtype), std::string(want_dtype)));
        return false;
    }
    take(*t);
    return true;
}

// The int8-w8a16 dense projection: I8 codes [rows, cols] + its F32 companion
// `<name>.scale` [rows], uploaded together so a handle can never carry codes
// with no scales. A missing / wrongly typed companion is a load error.
bool RequireInt8Dense(const TensorBatchViews &v, int layer, const char *rest,
                      gemv::DenseWeight &out, cudaStream_t s,
                      std::uint64_t &resident, const char *tag)
{
    const std::string name = LayerName(layer, rest);
    const TensorView *t = FindRaw(v, name);
    if (t == nullptr) {
        log::error(absl::StrFormat("[inkling_loop_load] missing tensor %s (%s)",
                                   name, tag));
        return false;
    }
    if (t->dtype != "I8" || t->rank != 2) {
        log::error(absl::StrFormat(
            "[inkling_loop_load] %s is not an I8 2-D plane (dtype %s, rank %lld)",
            name, std::string(t->dtype), static_cast<long long>(t->rank)));
        return false;
    }
    const std::string sname = name + ".scale";
    const TensorView *sc = FindRaw(v, sname);
    if (sc == nullptr || sc->dtype != "F32" || sc->rank != 1 ||
        sc->bytes < static_cast<size_t>(t->shape[0]) * 4) {
        log::error(absl::StrFormat(
            "[inkling_loop_load] %s has no readable F32 .scale companion", name));
        return false;
    }
    const int64_t rows = t->shape[0];
    const int64_t cols = t->shape[1];
    if (rows <= 0 || cols <= 0 ||
        t->bytes != static_cast<size_t>(rows * cols) ||
        sc->shape[0] != rows) {
        log::error(absl::StrFormat(
            "[inkling_loop_load] %s int8 plane geometry mismatch", name));
        return false;
    }
    void *dq = nullptr;
    void *ds = nullptr;
    if (cudaMalloc(&dq, static_cast<size_t>(rows * cols)) != cudaSuccess) {
        log::error(absl::StrFormat("[inkling_loop_load] int8 upload failed for %s",
                                   name));
        return false;
    }
    if (cudaMalloc(&ds, static_cast<size_t>(rows) * sizeof(float)) !=
        cudaSuccess) {
        cudaFree(dq);
        log::error(absl::StrFormat("[inkling_loop_load] int8 scale upload failed "
                                   "for %s",
                                   name));
        return false;
    }
    cudaError_t e = cudaMemcpyAsync(dq, t->data, static_cast<size_t>(rows * cols),
                                    cudaMemcpyHostToDevice, s);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(ds, sc->data,
                            static_cast<size_t>(rows) * sizeof(float),
                            cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) {
        cudaFree(dq);
        cudaFree(ds);
        log::error(absl::StrFormat("[inkling_loop_load] int8 copy failed for %s",
                                   name));
        return false;
    }
    out.d_data = dq;
    out.d_scale = static_cast<const float *>(ds);
    out.rows = static_cast<int>(rows);
    out.cols = static_cast<int>(cols);
    out.dtype = gemv::LxDtype::kI8;
    resident += static_cast<std::uint64_t>(rows * cols) +
                static_cast<std::uint64_t>(rows) * sizeof(float);
    return true;
}

}  // namespace

InklingLoopDeviceExperts LoadInklingLoopDeviceExperts(
    InklingLoopExpertDb &db, const InklingLoopTopology &top, int64_t inter,
    int64_t hidden, cudaStream_t stream, int64_t max_slots)
{
    InklingLoopDeviceExperts cache;
    const int layers = top.num_layers;
    if (layers <= 0 || db.experts_per_layer <= 0) return cache;

    cache.block_bytes.assign(static_cast<size_t>(layers), 0);
    cache.layer_offset.assign(static_cast<size_t>(layers), 0);
    cache.layer_experts.assign(static_cast<size_t>(layers),
                               db.experts_per_layer);
    int64_t total = 0;
    int64_t max_block = 0;
    for (int l = 0; l < layers; ++l) {
        const int64_t block = InklingLoopExpertPlaneOffsets(
                                  static_cast<int>(inter),
                                  static_cast<int>(hidden), top.ExpertCodec(l))
                                  .block_bytes;
        cache.block_bytes[static_cast<size_t>(l)] = block;
        max_block = std::max(max_block, block);
        cache.layer_offset[static_cast<size_t>(l)] = total;
        total += block * db.experts_per_layer;
    }
    if (total <= 0) return cache;
    const int64_t total_experts = static_cast<int64_t>(layers) *
                                  db.experts_per_layer;

    // Full-slab mode: every expert of every layer resident for the whole
    // session (the mixed NVFP4/MXFP8 tree fits; a test may force bounded mode
    // with max_slots).
    if (max_slots <= 0) {
        if (cudaMalloc(&cache.base, static_cast<size_t>(total)) == cudaSuccess) {
            cache.total_bytes = total;
            // One DMA per expert, straight from the (pinned) store block into
            // the slab. The store and the slab share
            // InklingLoopExpertPlaneOffsets by contract (pinned-loader test),
            // so no per-plane gather is needed.
            const bool contiguous = !db.pinned_pools.empty();
            for (int l = 0; l < layers; ++l) {
                const int64_t block = cache.block_bytes[static_cast<size_t>(l)];
                for (int e = 0; e < db.experts_per_layer; ++e) {
                    db.EnsureResident(l, e, stream);
                    const InklingLoopExpertEntry &en =
                        db.entries[static_cast<size_t>(l) *
                                       static_cast<size_t>(
                                           db.experts_per_layer) +
                                   static_cast<size_t>(e)];
                    if (en.host_w1 == nullptr) continue;
                    uint8_t *dst =
                        cache.base + cache.layer_offset[static_cast<size_t>(l)] +
                        block * static_cast<int64_t>(e);
                    if (contiguous) {
                        cudaMemcpyAsync(dst, en.host_w1,
                                        static_cast<size_t>(block),
                                        cudaMemcpyHostToDevice, stream);
                    } else {
                        const InklingLoopExpertPlanes off =
                            InklingLoopExpertPlaneOffsets(
                                static_cast<int>(inter),
                                static_cast<int>(hidden), top.ExpertCodec(l));
                        cudaMemcpyAsync(dst + off.w1, en.host_w1,
                                        static_cast<size_t>(en.w1_bytes),
                                        cudaMemcpyHostToDevice, stream);
                        cudaMemcpyAsync(dst + off.w3, en.host_w3,
                                        static_cast<size_t>(en.w3_bytes),
                                        cudaMemcpyHostToDevice, stream);
                        cudaMemcpyAsync(dst + off.w2, en.host_w2,
                                        static_cast<size_t>(en.w2_bytes),
                                        cudaMemcpyHostToDevice, stream);
                        cudaMemcpyAsync(dst + off.w1_scales,
                                        en.host_w1_scales,
                                        static_cast<size_t>(
                                            en.w1_scales_bytes),
                                        cudaMemcpyHostToDevice, stream);
                        cudaMemcpyAsync(dst + off.w3_scales,
                                        en.host_w3_scales,
                                        static_cast<size_t>(
                                            en.w3_scales_bytes),
                                        cudaMemcpyHostToDevice, stream);
                        cudaMemcpyAsync(dst + off.w2_scales,
                                        en.host_w2_scales,
                                        static_cast<size_t>(
                                            en.w2_scales_bytes),
                                        cudaMemcpyHostToDevice, stream);
                    }
                    ++cache.experts;
                }
            }
            const cudaError_t e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) {
                log::warn(absl::StrFormat(
                    "[inkling_loop] device expert upload failed (cuda %d) — "
                    "falling back to host copies",
                    static_cast<int>(e)));
                cache.Free();
                return cache;
            }
            log::info(absl::StrFormat(
                "[inkling_loop] routed experts device-resident: %zu experts, "
                "%.2f GiB",
                cache.experts,
                static_cast<double>(cache.total_bytes) / (1 << 30)));
            return cache;
        }
        (void)cudaGetLastError();
    }

    // Bounded LRU mode: the whole expert set does not fit on the card (the
    // int8-w8a16 tree is 24.5 GiB). Allocate as many slots as fit after a
    // reserve for the dense plane, the KV cache and the decode workspace.
    const int64_t kReserveBytes = int64_t{5} << 30;
    int64_t slots = max_slots;
    if (slots <= 0) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            free_b = 0;
        }
        const int64_t avail =
            static_cast<int64_t>(free_b) > kReserveBytes
                ? static_cast<int64_t>(free_b) - kReserveBytes
                : 0;
        slots = max_block > 0 ? avail / max_block : 0;
    }
    slots = std::min(slots, total_experts);
    if (slots <= 0) {
        log::warn(absl::StrFormat(
            "[inkling_loop] routed experts stay host-resident: %.2f GiB does "
            "not fit in VRAM",
            static_cast<double>(total) / (1 << 30)));
        return cache;
    }
    const int64_t slot_bytes = (max_block + 255) / 256 * 256;
    while (slots > 0) {
        if (cudaMalloc(&cache.base,
                       static_cast<size_t>(slot_bytes * slots)) == cudaSuccess)
            break;
        (void)cudaGetLastError();
        cache.base = nullptr;
        if (max_slots > 0) {
            slots = 0;
            break;
        }
        slots /= 2;
    }
    if (cache.base == nullptr) {
        log::warn("[inkling_loop] routed experts stay host-resident: bounded "
                  "device cache allocation failed");
        return cache;
    }
    cache.bounded = true;
    cache.slot_bytes = slot_bytes;
    cache.slots = static_cast<int>(slots);
    cache.total_bytes = slot_bytes * slots;
    cache.slot_of.assign(static_cast<size_t>(total_experts), -1);
    cache.slot_owner.assign(static_cast<size_t>(slots), -1);
    cache.experts = 0;
    log::info(absl::StrFormat(
        "[inkling_loop] routed experts bounded device cache: %lld slots x %.2f "
        "MiB = %.2f GiB of %lld experts (%.2f GiB tree)",
        static_cast<long long>(slots),
        static_cast<double>(slot_bytes) / (1 << 20),
        static_cast<double>(cache.total_bytes) / (1 << 30),
        static_cast<long long>(total_experts),
        static_cast<double>(total) / (1 << 30)));
    return cache;
}

int64_t InklingLoopEnsureDeviceExpert(InklingLoopDeviceExperts &cache,
                                      InklingLoopExpertDb &db, int layer,
                                      int expert, int64_t inter, int64_t hidden,
                                      InklingLoopExpertCodec codec,
                                      cudaStream_t stream, std::string *err)
{
    if (cache.base == nullptr) return -1;
    if (layer < 0 || layer >= db.num_layers || expert < 0 ||
        expert >= db.experts_per_layer)
        return -1;
    const size_t flat = static_cast<size_t>(layer) *
                            static_cast<size_t>(db.experts_per_layer) +
                        static_cast<size_t>(expert);
    if (!cache.bounded) {
        const int64_t at = cache.ExpertOffset(layer, expert);
        if (at < 0) return -1;
        db.EnsureResident(layer, expert, stream);
        return at;
    }
    if (flat >= cache.slot_of.size()) return -1;
    int32_t slot = cache.slot_of[flat];
    if (slot >= 0) {
        // Refresh recency (linear over the slot count; a decode token does
        // ~384 touches against ~2 300 slots, so this stays in the microsecond
        // range and keeps the LRU exact).
        const int32_t f = static_cast<int32_t>(flat);
        for (auto it = cache.lru.begin(); it != cache.lru.end(); ++it) {
            if (*it == f) {
                if (it != cache.lru.begin()) {
                    cache.lru.erase(it);
                    cache.lru.insert(cache.lru.begin(), f);
                }
                break;
            }
        }
        return static_cast<int64_t>(slot) * cache.slot_bytes;
    }
    // Miss: take a free slot, or evict the LRU tail.
    if (static_cast<int>(cache.lru.size()) < cache.slots) {
        slot = -1;
        for (int s = 0; s < cache.slots; ++s)
            if (cache.slot_owner[static_cast<size_t>(s)] < 0) {
                slot = s;
                break;
            }
    } else {
        if (cache.lru.empty()) return -1;
        const int32_t victim = cache.lru.back();
        cache.lru.pop_back();
        for (int s = 0; s < cache.slots; ++s) {
            if (cache.slot_owner[static_cast<size_t>(s)] == victim) {
                slot = s;
                break;
            }
        }
        if (slot < 0) return -1;
        cache.slot_of[static_cast<size_t>(victim)] = -1;
        cache.slot_owner[static_cast<size_t>(slot)] = -1;
    }
    if (slot < 0) return -1;

    db.EnsureResident(layer, expert, stream);
    const InklingLoopExpertEntry &en =
        db.entries[static_cast<size_t>(layer) *
                       static_cast<size_t>(db.experts_per_layer) +
                   static_cast<size_t>(expert)];
    const InklingLoopExpertPlanes off = InklingLoopExpertPlaneOffsets(
        static_cast<int>(inter), static_cast<int>(hidden), codec);
    if (en.host_w1 == nullptr || en.host_w2 == nullptr ||
        en.host_w3 == nullptr || en.host_w1_scales == nullptr ||
        en.host_w2_scales == nullptr || en.host_w3_scales == nullptr) {
        if (err != nullptr)
            *err = absl::StrFormat(
                "routed expert %d of layer %d is not readable from the store",
                expert, layer);
        return -1;
    }
    const int64_t layer_block = cache.block_bytes.empty()
                                    ? 0
                                    : cache.block_bytes[static_cast<size_t>(
                                          layer < static_cast<int>(
                                                      cache.block_bytes.size())
                                              ? layer
                                              : 0)];
    if (off.block_bytes > cache.slot_bytes) {
        if (err != nullptr)
            *err = absl::StrFormat("expert block %lld exceeds the cache slot %lld",
                                   static_cast<long long>(off.block_bytes),
                                   static_cast<long long>(cache.slot_bytes));
        return -1;
    }
    uint8_t *dst = cache.base + static_cast<int64_t>(slot) * cache.slot_bytes;
    const bool contiguous = !db.pinned_pools.empty();
    if (contiguous && layer_block > 0) {
        cudaMemcpyAsync(dst, en.host_w1, static_cast<size_t>(layer_block),
                        cudaMemcpyHostToDevice, stream);
    } else {
        cudaMemcpyAsync(dst + off.w1, en.host_w1,
                        static_cast<size_t>(en.w1_bytes),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(dst + off.w3, en.host_w3,
                        static_cast<size_t>(en.w3_bytes),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(dst + off.w2, en.host_w2,
                        static_cast<size_t>(en.w2_bytes),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(dst + off.w1_scales, en.host_w1_scales,
                        static_cast<size_t>(en.w1_scales_bytes),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(dst + off.w3_scales, en.host_w3_scales,
                        static_cast<size_t>(en.w3_scales_bytes),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(dst + off.w2_scales, en.host_w2_scales,
                        static_cast<size_t>(en.w2_scales_bytes),
                        cudaMemcpyHostToDevice, stream);
    }
    cache.slot_of[flat] = slot;
    cache.slot_owner[static_cast<size_t>(slot)] = static_cast<int32_t>(flat);
    cache.lru.insert(cache.lru.begin(), static_cast<int32_t>(flat));
    cache.experts = cache.lru.size();
    return static_cast<int64_t>(slot) * cache.slot_bytes;
}

InklingLoopExpertPlanes InklingLoopExpertPlaneOffsets(int inter, int hidden,
                                                     bool mxfp8)
{
    return InklingLoopExpertPlaneOffsets(
        inter, hidden,
        mxfp8 ? InklingLoopExpertCodec::kMxfp8
              : InklingLoopExpertCodec::kNvfp4);
}

InklingLoopExpertPlanes InklingLoopExpertPlaneOffsets(
    int inter, int hidden, InklingLoopExpertCodec codec)
{
    // Same 256-byte rounding ExpertStore::PinChunked applies (its `aln`).
    const auto aln = [](int64_t v) { return (v + 255) / 256 * 256; };
    const int64_t elems = static_cast<int64_t>(inter) * hidden;
    const bool int8 = codec == InklingLoopExpertCodec::kInt8;
    const bool mxfp8 = codec == InklingLoopExpertCodec::kMxfp8;
    // NVFP4: two elements per byte. MXFP8 and int8: one byte per element.
    const int64_t packed = (codec == InklingLoopExpertCodec::kNvfp4) ? elems / 2
                                                                    : elems;
    // NVFP4/MXFP8 carry per-16 descriptors on one plane size for all three
    // projections; int8 carries ONE F32 scale per output row, so gate/up have
    // `inter` scales and down has `hidden`.
    const int64_t gate_scales =
        int8 ? static_cast<int64_t>(inter) * 4 : elems / 16;
    const int64_t down_scales =
        int8 ? static_cast<int64_t>(hidden) * 4 : elems / 16;
    (void)mxfp8;
    InklingLoopExpertPlanes p;
    p.w1 = 0;
    p.w3 = p.w1 + aln(packed);
    p.w2 = p.w3 + aln(packed);
    p.w1_scales = p.w2 + aln(packed);
    p.w3_scales = p.w1_scales + aln(gate_scales);
    p.w2_scales = p.w3_scales + aln(gate_scales);
    p.block_bytes = p.w2_scales + aln(down_scales);
    return p;
}

size_t InklingLoopExpertWindowFloor(const InklingLoopTopology &top)
{
    // One token draws top_k experts in every layer APPLICATION: the loop layers
    // are visited once per pass, so the working set follows the application
    // count, not the physical layer count.
    //
    // The floor is the SLAB's application count, i.e. the artifact's maximum
    // pass count, not the count this run happens to use. Two reasons: the window
    // is retention (mapped mmap views, bounded by `max_open`, not by resident
    // bytes), and a varloop tree can change its count between loads — a window
    // sized for 3 passes would then fall into a cyclic scan the moment someone
    // asks for 5, which is the provably-zero-hit case recorded for the Kimi
    // trees. Over-mapping costs page-cache, not correctness.
    const int slab_layers =
        top.num_layers + (std::max(top.loop_passes, top.loop_passes_max) - 1) *
                             top.LoopLayers();
    return static_cast<size_t>(slab_layers) * static_cast<size_t>(top.top_k);
}

size_t InklingLoopResolveExpertWindow(const InklingLoopTopology &top,
                                      long requested)
{
    const size_t floor = InklingLoopExpertWindowFloor(top);
    if (requested <= 0) return floor;
    return std::max<size_t>(static_cast<size_t>(requested), floor);
}

InklingLoopExpertDb LoadInklingLoopExpertIndex(const std::string &model_path,
                                               int num_layers,
                                               int experts_per_layer,
                                               size_t max_open,
                                               bool warm_on_load,
                                               bool pin_host_memory)
{
    InklingLoopExpertDb db;
    db.num_layers = num_layers;
    db.experts_per_layer = experts_per_layer;
    db.first_moe_layer = 0;  // every layer of this model is sparse
    db.max_open = max_open;
    // The MXFP8 expert layers are 1 byte per element (E4M3), not packed
    // nibbles, so the per-16 count heuristic would reject them by 2x. The
    // staging path verifies exact plane sizes against the topology instead.
    db.scale_block_size = 0;
    db.log_batch_fails = true;
    db.log_prefix = "[inkling_loop]";
    db.mmap_fail_verb = "inkling loop expert mmap fail ";
    db.warm_on_load = warm_on_load;
    if (!db.Load(model_path, /*fallback=*/false))
        log::error("[inkling_loop_load] routed-expert store failed to load");
    // Pin the routed-expert store into locked host memory (shared
    // ExpertStore::PinChunked). This is the measured lever for THIS family:
    // 48 layer applications x top_k 8 x 6 planes = 2 304 H2D copies per token,
    // and a pageable source makes each one cost ~43 us of HOST stall (nsys
    // 2026-11-22: 118 155 copies, 5.11 s of GPU-idle gaps, 89% of the decode
    // wall). From a pinned source the same copies are genuinely asynchronous,
    // so the stall leaves the critical path. LSX_EXPERT_PIN=0 keeps mmap views.
    if (!pin_host_memory ||
        (std::getenv("LSX_EXPERT_PIN") != nullptr &&
         std::getenv("LSX_EXPERT_PIN")[0] == '0')) {
        return db;
    }
    // PinChunked only pins entries whose planes are already parsed, so the
    // window must be warmed first (the store hands out mmap views lazily).
    for (size_t idx = 0; idx < db.paths.size(); ++idx) {
        if (db.entries[idx].host_w1 != nullptr) continue;
        if (idx / static_cast<size_t>(db.experts_per_layer) <
            static_cast<size_t>(db.first_moe_layer))
            continue;
        (void)db.EnsureResident(
            static_cast<int>(idx / static_cast<size_t>(db.experts_per_layer)),
            static_cast<int>(idx % static_cast<size_t>(db.experts_per_layer)),
            nullptr);
    }
    if (!db.PinChunked<InklingLoopExpertDb::PinLayout::kStream>())
        log::warn("[inkling_loop_load] expert pinning unavailable — keeping "
                  "file-backed mmap sources");
    return db;
}

void EnsureInklingLoopExpertResident(InklingLoopExpertDb &db, int layer,
                                     int expert, cudaStream_t stream)
{
    db.EnsureResident(layer, expert, stream);
}

void FreeInklingLoopExpertIndex(InklingLoopExpertDb &db) { db.Free(); }

void FreeInklingLoopPinnedWeights(InklingLoopPinnedWeights &pw)
{
    auto release = [](auto *p) {
        if (p) cudaFree(p);
    };
    auto release_i8 = [](gemv::DenseWeight &w) {
        if (w.d_data) cudaFree(const_cast<void *>(w.d_data));
        if (w.d_scale) cudaFree(const_cast<float *>(w.d_scale));
        w = gemv::DenseWeight{};
    };
    pw.is_int8 = false;
    release(pw.embed);
    release(pw.head);
    pw.embed = nullptr;
    pw.head = nullptr;
    pw.embed_rows = 0;
    pw.embed_cols = 0;
    release(pw.embed_norm);
    pw.embed_norm = nullptr;
    release(pw.final_norm);
    pw.final_norm = nullptr;
    release(pw.attn_queries);
    pw.attn_queries = nullptr;
    release(pw.mlp_queries);
    pw.mlp_queries = nullptr;
    release(pw.out_query);
    pw.out_query = nullptr;
    release(pw.message_queries);
    pw.message_queries = nullptr;
    delete[] pw.attn_query_offset;
    pw.attn_query_offset = nullptr;
    for (auto &l : pw.layers) {
        for (auto *w : {&l.wq, &l.wk, &l.wv, &l.wo, &l.wr, &l.attn_gate,
                        &l.ksconv_proj, &l.vsconv_proj}) {
            if (w->d) cudaFree(w->d);
            *w = InklingLoopDenseF16{};
        }
        for (auto *w : {&l.wq_i8, &l.wk_i8, &l.wv_i8, &l.wo_i8, &l.wr_i8,
                        &l.attn_gate_i8, &l.ksconv_proj_i8,
                        &l.vsconv_proj_i8})
            release_i8(*w);
        release(l.attn_norm);
        l.attn_norm = nullptr;
        release(l.q_in_norm);
        l.q_in_norm = nullptr;
        release(l.k_in_norm);
        l.k_in_norm = nullptr;
        release(l.v_in_norm);
        l.v_in_norm = nullptr;
        release(l.mlp_norm);
        l.mlp_norm = nullptr;
        release(l.sink_proj);
        l.sink_proj = nullptr;
        release(l.q_clip);
        l.q_clip = nullptr;
        release(l.rel_clip);
        l.rel_clip = nullptr;
        release(l.rel_proj);
        l.rel_proj = nullptr;
        release(l.kconv_w);
        l.kconv_w = nullptr;
        release(l.vconv_w);
        l.vconv_w = nullptr;
        release(l.kconv_static);
        l.kconv_static = nullptr;
        release(l.vconv_static);
        l.vconv_static = nullptr;
        release(l.attn_conv_w);
        l.attn_conv_w = nullptr;
        release(l.mlp_conv_w);
        l.mlp_conv_w = nullptr;
        release(l.router_w);
        l.router_w = nullptr;
        release(l.router_bias);
        l.router_bias = nullptr;
        for (auto &g : l.msg) {
            if (g.down.d) cudaFree(g.down.d);
            g.down = InklingLoopDenseF16{};
            release(g.forget);
            g.forget = nullptr;
            release(g.gain);
            g.gain = nullptr;
        }
        release(l.conv_state);
        l.conv_state = nullptr;
        l.conv_state_bytes = 0;
    }
    pw.layers.clear();
    pw.device_experts.Free();
    pw.resident_bytes = 0;
}

bool LoadInklingLoopPinnedWeights(const std::string &root,
                                  InklingLoopPinnedWeights &pw,
                                  cudaStream_t stream)
{
    namespace fs = std::filesystem;
    const fs::path base = fs::path(root);
    const fs::path pinned = base / "pinned";
    const InklingLoopTopology &top = pw.top;
    const int H = top.hidden;
    const int kv_dim = top.num_kv_heads * top.head_dim;
    const int k = top.conv_kernel;
    pw.is_int8 = top.IsInt8Profile();

    auto g_raw = LoadTensorBatchViews(pinned / "global.arrow");
    if (!g_raw.ok()) {
        log::error(absl::StrFormat("[inkling_loop_load] global: %s",
                                   g_raw.status().ToString()));
        return false;
    }

    // ── globals ─────────────────────────────────────────────────────────────
    const TensorView *emb = FindRaw(*g_raw, "model.llm.embed.weight");
    const TensorView *hd = FindRaw(*g_raw, "model.llm.unembed.weight");
    if (emb == nullptr || hd == nullptr || emb->rank != 2 || hd->rank != 2) {
        log::error("[inkling_loop_load] embed/unembed absent from the BF16 plane");
        return false;
    }
    pw.embed_rows = static_cast<int>(emb->shape[0]);
    pw.embed_cols = static_cast<int>(emb->shape[1]);
    pw.embed = UploadHalf(*emb, stream);
    pw.head = UploadHalf(*hd, stream);
    if (pw.embed == nullptr || pw.head == nullptr) {
        log::error("[inkling_loop_load] embed/head upload failed");
        return false;
    }
    auto need_global_half = [&](const char *name, __half *&dst) {
        const TensorView *t = FindRaw(*g_raw, name);
        if (!t) {
            log::error(absl::StrFormat("[inkling_loop_load] missing %s", name));
            return false;
        }
        dst = UploadHalf(*t, stream);
        return dst != nullptr;
    };
    if (!need_global_half("model.llm.embed_norm.weight", pw.embed_norm) ||
        !need_global_half("model.llm.norm.weight", pw.final_norm))
        return false;
    {
        const TensorView *t = FindRaw(*g_raw, "model.llm.attn_res.output_query");
        if (!t) {
            log::error("[inkling_loop_load] missing output_query");
            return false;
        }
        pw.out_query = UploadF32(*t, stream);
        if (!pw.out_query) return false;
    }
    // Merged cross-pass message queries [loop_layers, 4, hidden] FP32.
    {
        const TensorView *t = FindRaw(*g_raw, "model.llm.message_queries");
        if (!t || t->dtype != "F32" || t->rank != 3) {
            log::error("[inkling_loop_load] missing/invalid message_queries");
            return false;
        }
        const int64_t want = static_cast<int64_t>(top.LoopLayers()) * 4 * H;
        if (t->shape[0] != top.LoopLayers() || t->shape[1] != 4 ||
            t->shape[2] != H ||
            static_cast<int64_t>(t->bytes / 4) != want) {
            log::error("[inkling_loop_load] message_queries shape mismatch");
            return false;
        }
        pw.message_queries = UploadF32(*t, stream);
        if (!pw.message_queries) return false;
    }

    // AttnRes query banks (re-indexed to the owning layer by the converter).
    pw.attn_query_offset = new int[static_cast<size_t>(top.num_layers)]();
    size_t total_q = 0;
    for (int l = 0; l < top.num_layers; ++l) {
        pw.attn_query_offset[l] = static_cast<int>(total_q);
        if (l > 0) total_q += static_cast<size_t>(top.IsFull(l) ? 3 : 1);
    }
    {
        std::vector<float> all_q;
        all_q.reserve(total_q * static_cast<size_t>(H));
        for (int l = 1; l < top.num_layers; ++l) {
            const std::string real = absl::StrFormat(
                "model.llm.attn_res.attn_queries.%d", l);
            const TensorView *t = FindRaw(*g_raw, real);
            if (!t) {
                log::error(absl::StrFormat("[inkling_loop_load] missing %s",
                                           real));
                return false;
            }
            const size_t n = t->bytes / (t->dtype == "F32" ? 4 : 2);
            const size_t rows = n / static_cast<size_t>(H);
            const size_t want = top.IsFull(l) ? 3u : 1u;
            if (rows != want) {
                log::error(absl::StrFormat(
                    "[inkling_loop_load] %s has %zu rows, expected %zu", real,
                    rows, want));
                return false;
            }
            std::vector<float> tmp(n);
            if (t->dtype == "F32") {
                std::memcpy(tmp.data(), t->data, n * 4);
            } else {
                const uint16_t *b = reinterpret_cast<const uint16_t *>(t->data);
                for (size_t i = 0; i < n; ++i) tmp[i] = Bf16BitsToFloat(b[i]);
            }
            all_q.insert(all_q.end(), tmp.begin(), tmp.end());
        }
        if (all_q.size() != total_q * static_cast<size_t>(H)) {
            log::error("[inkling_loop_load] attn query bank size mismatch");
            return false;
        }
        void *d = nullptr;
        if (cudaMalloc(&d, all_q.size() * sizeof(float)) != cudaSuccess) {
            log::error("[inkling_loop_load] attn query bank allocation failed");
            return false;
        }
        cudaMemcpyAsync(d, all_q.data(), all_q.size() * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
        pw.attn_queries = static_cast<float *>(d);
    }
    {
        std::vector<float> all_m;
        all_m.reserve(static_cast<size_t>(top.num_layers) * H);
        for (int l = 0; l < top.num_layers; ++l) {
            const std::string real = absl::StrFormat(
                "model.llm.attn_res.mlp_queries.%d", l);
            const TensorView *t = FindRaw(*g_raw, real);
            if (!t) {
                log::error(absl::StrFormat("[inkling_loop_load] missing %s",
                                           real));
                return false;
            }
            const size_t n = t->bytes / (t->dtype == "F32" ? 4 : 2);
            if (n != static_cast<size_t>(H)) {
                log::error(absl::StrFormat("[inkling_loop_load] %s has %zu rows",
                                           real, n));
                return false;
            }
            std::vector<float> tmp(n);
            if (t->dtype == "F32") {
                std::memcpy(tmp.data(), t->data, n * 4);
            } else {
                const uint16_t *b = reinterpret_cast<const uint16_t *>(t->data);
                for (size_t i = 0; i < n; ++i) tmp[i] = Bf16BitsToFloat(b[i]);
            }
            all_m.insert(all_m.end(), tmp.begin(), tmp.end());
        }
        void *d = nullptr;
        if (cudaMalloc(&d, all_m.size() * sizeof(float)) != cudaSuccess)
            return false;
        cudaMemcpyAsync(d, all_m.data(), all_m.size() * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
        pw.mlp_queries = static_cast<float *>(d);
    }

    // ── per layer ───────────────────────────────────────────────────────────
    pw.layers.resize(static_cast<size_t>(top.num_layers));
    std::uint64_t resident = 0;
    for (int l = 0; l < top.num_layers; ++l) {
        InklingLoopLayerWeights &lw = pw.layers[static_cast<size_t>(l)];
        lw.full = top.IsFull(l);
        lw.loop = top.IsLoop(l);

        const fs::path raw_path = absl::StrFormat("layer_%d.arrow", l);
        auto raw = LoadTensorBatchViews(pinned / raw_path);
        if (!raw.ok()) {
            log::error(absl::StrFormat("[inkling_loop_load] %s: %s",
                                       raw_path.string(),
                                       raw.status().ToString()));
            return false;
        }
        auto load_dense = [&](const char *rest, InklingLoopDenseF16 &f16,
                              gemv::DenseWeight &i8,
                              const char *tag) -> bool {
            if (pw.is_int8)
                return RequireInt8Dense(*raw, l, rest, i8, stream, resident,
                                        tag);
            return RequireDenseF16(*raw, l, rest, f16, stream, tag);
        };
        if (!load_dense("attn.wq_du.weight", lw.wq, lw.wq_i8, "wq") ||
            !load_dense("attn.wk_dv.weight", lw.wk, lw.wk_i8, "wk") ||
            !load_dense("attn.wv_dv.weight", lw.wv, lw.wv_i8, "wv") ||
            !load_dense("attn.wo_ud.weight", lw.wo, lw.wo_i8, "wo") ||
            !load_dense("attn.wr_du.weight", lw.wr, lw.wr_i8, "wr") ||
            !load_dense("attn.gate_attn.weight", lw.attn_gate,
                        lw.attn_gate_i8, "attn gate"))
            return false;
        if (lw.full &&
            (!load_dense("attn.k_sconv.weight_proj", lw.ksconv_proj,
                         lw.ksconv_proj_i8, "k conv proj") ||
             !load_dense("attn.v_sconv.weight_proj", lw.vsconv_proj,
                         lw.vsconv_proj_i8, "v conv proj")))
            return false;
        if (!pw.is_int8) {
            for (const auto &w : {lw.wq, lw.wk, lw.wv, lw.wo, lw.wr,
                                  lw.attn_gate, lw.ksconv_proj, lw.vsconv_proj})
                resident += static_cast<std::uint64_t>(w.rows) *
                            static_cast<std::uint64_t>(w.cols) * sizeof(__half);
        }

        auto half_into = [&](const char *rest, __half *&dst, const char *tag) {
            return RequireRaw(*raw, l, rest, "BF16", tag, [&](const TensorView &t) {
                dst = UploadHalf(t, stream);
            }) && dst != nullptr;
        };
        auto f32_into = [&](const char *rest, float *&dst, const char *tag) {
            return RequireRaw(*raw, l, rest, "BF16", tag, [&](const TensorView &t) {
                dst = UploadF32(t, stream);
            }) && dst != nullptr;
        };

        if (lw.full) {
            if (!half_into("q_input_norm.weight", lw.q_in_norm, "q input norm") ||
                !half_into("k_input_norm.weight", lw.k_in_norm, "k input norm") ||
                !half_into("v_input_norm.weight", lw.v_in_norm, "v input norm"))
                return false;
        } else {
            if (!half_into("attn_norm.weight", lw.attn_norm, "attn norm"))
                return false;
        }
        if (!half_into("mlp_norm.weight", lw.mlp_norm, "mlp norm")) return false;
        if (!half_into("attn.attn_sink_proj.weight", lw.sink_proj, "sink proj"))
            return false;
        if (!f32_into("attn.q_l2_clip.scale", lw.q_clip, "q clip")) return false;
        if (!f32_into("attn.rel_l2_clip.scale", lw.rel_clip, "rel clip"))
            return false;
        if (!f32_into("attn.rel_logits_proj.proj", lw.rel_proj, "rel bank"))
            return false;
        if (!f32_into("attn_sconv.weight", lw.attn_conv_w, "attn conv"))
            return false;
        if (!f32_into("mlp_sconv.weight", lw.mlp_conv_w, "mlp conv")) return false;
        if (lw.full) {
            if (!f32_into("attn.k_sconv.static_w", lw.kconv_static, "k static"))
                return false;
            if (!f32_into("attn.v_sconv.static_w", lw.vconv_static, "v static"))
                return false;
        } else {
            if (!f32_into("attn.k_sconv.weight", lw.kconv_w, "k conv"))
                return false;
            if (!f32_into("attn.v_sconv.weight", lw.vconv_w, "v conv"))
                return false;
        }
        {
            // Router: FP32 weight and FP32 selection bias.
            const TensorView *rw = FindRaw(*raw, LayerName(l, "mlp.gate.weight"));
            const TensorView *rb = FindRaw(*raw, LayerName(l, "mlp.gate.bias"));
            if (!rw || !rb) {
                log::error(absl::StrFormat(
                    "[inkling_loop_load] layer %d: router tensors missing", l));
                return false;
            }
            lw.router_w = UploadF32(*rw, stream);
            lw.router_bias = UploadF32(*rb, stream);
            if (!lw.router_w || !lw.router_bias) return false;
            resident += static_cast<std::uint64_t>(rw->bytes) +
                        static_cast<std::uint64_t>(rb->bytes);
        }

        // Loop controllers: four MessageGates (q/k/v/mlp), loop layers only.
        if (lw.loop) {
            static constexpr const char *kMsg[4] = {"attn", "k", "v", "mlp"};
            for (int m = 0; m < 4; ++m) {
                InklingLoopMessageGate &g = lw.msg[m];
                const std::string down =
                    absl::StrFormat("controllers.%s.down_weight", kMsg[m]);
                const std::string forget =
                    absl::StrFormat("controllers.%s.forget_weight", kMsg[m]);
                const std::string gain =
                    absl::StrFormat("controllers.%s.gain_weight", kMsg[m]);
                if (!RequireDenseF16(*raw, l, down.c_str(), g.down, stream,
                                     "msg down"))
                    return false;
                if (g.down.rows != top.loop_gate_rank ||
                    g.down.cols != 2 * H) {
                    log::error(absl::StrFormat(
                        "[inkling_loop_load] layer %d msg %d down shape %dx%d",
                        l, m, g.down.rows, g.down.cols));
                    return false;
                }
                if (!f32_into(forget.c_str(), g.forget, "msg forget") ||
                    !f32_into(gain.c_str(), g.gain, "msg gain"))
                    return false;
                resident += static_cast<std::uint64_t>(g.down.rows) *
                            static_cast<std::uint64_t>(g.down.cols) *
                            sizeof(__half);
                resident += 2ull * static_cast<std::uint64_t>(H) *
                            static_cast<std::uint64_t>(top.loop_gate_rank) *
                            sizeof(float);
            }
        }

        // Four recurrent convolutions: k and v (kv_dim channels each) then the
        // post-attention and post-MLP ones (hidden channels each). This is the
        // pass-0 template; the session owns one copy per cache slot.
        const size_t floats = 2 * static_cast<size_t>(k) * kv_dim +
                              2 * static_cast<size_t>(k) * H;
        float *state = nullptr;
        if (cudaMalloc(&state, floats * sizeof(float)) != cudaSuccess)
            return false;
        if (cudaMemsetAsync(state, 0, floats * sizeof(float), stream) !=
            cudaSuccess)
            return false;
        lw.conv_state = state;
        lw.conv_state_bytes = static_cast<int64_t>(floats * sizeof(float));
        resident += floats * sizeof(float);
    }

    // Small tensors: count them from the uploaded shapes.
    resident += 2ull * static_cast<std::uint64_t>(pw.embed_rows) *
                static_cast<std::uint64_t>(pw.embed_cols) * sizeof(__half);
    resident += static_cast<std::uint64_t>(
        (total_q + static_cast<size_t>(top.num_layers) + 1) *
        static_cast<size_t>(H) * sizeof(float));
    resident += static_cast<std::uint64_t>(top.LoopLayers()) * 4 *
                static_cast<std::uint64_t>(H) * sizeof(float);
    resident += static_cast<std::uint64_t>(2 * H * sizeof(__half));
    pw.resident_bytes = resident;
    cudaStreamSynchronize(stream);
    return true;
}

}  // namespace lsxcommon::inkling
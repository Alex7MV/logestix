#include "lsxcommon/ergo_moe_convert.h"

#include "ergo_moe_constants.h"

#include "lsxcommon/config_json.h"
#include "lsxcommon/converter.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include <absl/container/btree_map.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>
#include <simdjson.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string_view>
#include <thread>
#include <vector>

namespace lsxcommon::ergo {
namespace {

namespace cfg = lsxcommon::config;

// The checkpoint's hybrid rule, restated for an explicit stride: layer `l`
// attends the whole context iff (l + 1) % stride == 0 (0-based).
bool FullAttentionWithStride(int l, int stride)
{
    return stride > 0 && ((l + 1) % stride) == 0;
}

// Cross-checks the parsed config against the caller's frozen passport. Returns
// false and fills `why` on mismatch (synthetic fixtures bypass this upstream).
bool CheckFrozenGeometry(const ErgoPassportGeometry &g, const ErgoTopology &t,
                         std::string &why)
{
    auto bad = [&why](const char *field, long long got, long long want) {
        why = absl::StrFormat("%s: got %lld, want %lld", field, got, want);
        return false;
    };
    if (t.hidden_size != g.hidden) return bad("hidden_size", t.hidden_size, g.hidden);
    if (t.num_layers != g.layers)
        return bad("num_hidden_layers", t.num_layers, g.layers);
    if (t.num_attention_heads != g.heads)
        return bad("num_attention_heads", t.num_attention_heads, g.heads);
    if (t.num_key_value_heads != g.kv_heads)
        return bad("num_key_value_heads", t.num_key_value_heads, g.kv_heads);
    if (t.head_dim != g.head_dim) return bad("head_dim", t.head_dim, g.head_dim);
    if (t.rotary_dim != g.rotary_dim)
        return bad("rotary_dim", t.rotary_dim, g.rotary_dim);
    if (t.vocab_size != g.vocab) return bad("vocab_size", t.vocab_size, g.vocab);
    if (t.num_experts != g.num_experts)
        return bad("num_experts", t.num_experts, g.num_experts);
    if (t.num_experts_per_tok != g.top_k)
        return bad("num_experts_per_tok", t.num_experts_per_tok, g.top_k);
    if (t.moe_intermediate_size != g.moe_intermediate)
        return bad("moe_intermediate_size", t.moe_intermediate_size,
                   g.moe_intermediate);
    if (t.shared_intermediate_size != g.shared_intermediate)
        return bad("shared_intermediate_size", t.shared_intermediate_size,
                   g.shared_intermediate);
    if (t.dense_intermediate_size != g.dense_intermediate)
        return bad("first_dense_intermediate_size", t.dense_intermediate_size,
                   g.dense_intermediate);
    if (t.first_moe_layer != g.first_moe_layer)
        return bad("num_dense_blocks", t.first_moe_layer, g.first_moe_layer);
    if (t.global_attention_every_n_layers != g.global_attention_every)
        return bad("global_attention_every_n_layers",
                   t.global_attention_every_n_layers, g.global_attention_every);
    if (t.local_attention_window != g.local_window)
        return bad("local_attention_window", t.local_attention_window,
                   g.local_window);
    // Numeric semantics are part of the passport: a different eps, theta or
    // routed scale is a different model, and each silently moves every output.
    if (std::abs(t.rms_norm_eps - g.rms_norm_eps) > 1e-15)
        return bad("rms_norm_eps", static_cast<long long>(std::llround(t.rms_norm_eps * 1e12)),
                   static_cast<long long>(std::llround(g.rms_norm_eps * 1e12)));
    if (std::abs(t.rope_theta - g.rope_theta) > 1.0)
        return bad("rope_theta", static_cast<long long>(t.rope_theta),
                   static_cast<long long>(g.rope_theta));
    if (std::abs(t.router_scaling_factor - g.routed_scaling_factor) > 1e-9)
        return bad("moe_routed_scaling_factor",
                   static_cast<long long>(std::llround(t.router_scaling_factor * 1e9)),
                   static_cast<long long>(std::llround(g.routed_scaling_factor * 1e9)));
    return true;
}

// "layers.<N>.<body>" -> layer + body.
bool SplitLayerName(const std::string &name, int &layer, std::string &body)
{
    static const std::string kPrefix = "layers.";
    if (name.rfind(kPrefix, 0) != 0) return false;
    const size_t digits_start = kPrefix.size();
    const size_t dot = name.find('.', digits_start);
    if (dot == std::string::npos || dot == digits_start) return false;
    int v = 0;
    for (size_t i = digits_start; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
        v = v * 10 + (name[i] - '0');
    }
    layer = v;
    body = name.substr(dot + 1);
    return true;
}

int64_t Product(const std::vector<int64_t> &shape)
{
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

std::string Float(double v)
{
    // %.17g round-trips a double exactly and is locale-independent here.
    return absl::StrFormat("%.17g", v);
}

// BF16 record for a tensor the engine keeps at half precision on device (the
// embedding table and the head). The profile language names this plane
// "dense.residual = BF16", and the loader converts BF16 -> FP16 with the shared
// in-place device kernel — a host-side cast here would either need a second
// 8.6 GB host buffer at every load or an F32 plane the profile does not declare.
// The cast is done ONCE, at conversion, in parallel.
std::vector<uint8_t> CastToBf16(const std::vector<uint8_t> &src,
                                const std::string &dtype, int64_t numel)
{
    std::vector<uint8_t> out(static_cast<size_t>(numel) * 2);
    auto *dst = reinterpret_cast<uint16_t *>(out.data());
    const int64_t chunk = (numel + 63) / 64;
    auto worker = [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            if (dtype == "BF16") {
                // Already BF16: copy the bits verbatim (no double rounding).
                dst[i] = static_cast<uint16_t>(
                    src[static_cast<size_t>(i) * 2]) |
                    static_cast<uint16_t>(
                        static_cast<uint16_t>(src[static_cast<size_t>(i) * 2 + 1])
                        << 8);
                continue;
            }
            float v;
            std::memcpy(&v, src.data() + static_cast<size_t>(i) * 4, 4);
            uint32_t u;
            std::memcpy(&u, &v, sizeof(u));
            if ((u & 0x7f800000u) == 0x7f800000u) {  // NaN/Inf: keep top bits
                dst[i] = static_cast<uint16_t>(u >> 16);
                continue;
            }
            u += 0x7fffu + ((u >> 16) & 1u);  // round-to-nearest-even
            dst[i] = static_cast<uint16_t>(u >> 16);
        }
    };
    std::vector<std::thread> pool;
    for (int64_t t = 1; t < 64; ++t) {
        const int64_t b = t * chunk;
        if (b >= numel) break;
        pool.emplace_back(worker, b, std::min(numel, b + chunk));
    }
    worker(0, std::min(numel, chunk));
    for (auto &th : pool) th.join();
    return out;
}

// Transposes a BF16 [rows, cols] matrix into the [cols, rows] orientation
// used by the engine's row-major [out, in] GEMV. Used where the checkpoint
// stores [in, out] (the router gate and the shared expert).
std::vector<uint8_t> TransposeBf16(const std::vector<uint8_t> &src,
                                   int64_t rows, int64_t cols)
{
    std::vector<uint8_t> out(static_cast<size_t>(rows) *
                             static_cast<size_t>(cols) * 2);
    const auto *s = reinterpret_cast<const uint16_t *>(src.data());
    auto *d = reinterpret_cast<uint16_t *>(out.data());
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c)
            d[c * rows + r] = s[r * cols + c];
    return out;
}

} // namespace

// ── config ──────────────────────────────────────────────────────────────────

ErgoTopology ParseErgoConfig(const std::string &input_dir)
{
    ErgoTopology top;
    namespace fs = std::filesystem;
    const fs::path cfg_path = fs::path(input_dir) / "config.json";
    std::error_code ec;
    if (!fs::exists(cfg_path, ec)) {
        top.error_msg = "config.json not found: " + cfg_path.string();
        return top;
    }
    std::ifstream f(cfg_path, std::ios::binary);
    if (!f) {
        top.error_msg = "config.json unreadable: " + cfg_path.string();
        return top;
    }
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());

    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json.data(), json.size());
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS) {
        top.error_msg = "config.json parse error";
        return top;
    }
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) {
        top.error_msg = "config.json is not an object";
        return top;
    }

    top.hidden_size = cfg::GetInt(root, "hidden_size", 0);
    top.num_layers = cfg::GetInt(root, "num_hidden_layers", 0);
    top.vocab_size = cfg::GetInt(root, "vocab_size", 0);
    top.num_attention_heads = cfg::GetInt(root, "num_attention_heads", 0);
    top.num_key_value_heads = cfg::GetInt(root, "num_key_value_heads", 0);
    top.head_dim = cfg::GetInt(root, "head_dim", 0);
    top.num_experts = cfg::GetInt(root, "num_experts",
                                  cfg::GetInt(root, "num_local_experts", 0));
    top.num_experts_per_tok = cfg::GetInt(root, "num_experts_per_tok", 0);
    top.dense_intermediate_size =
        cfg::GetInt(root, "first_dense_intermediate_size",
                    cfg::GetInt(root, "intermediate_size", 0));
    top.moe_intermediate_size = cfg::GetInt(root, "moe_intermediate_size", 0);
    top.shared_intermediate_size =
        cfg::GetInt(root, "shared_intermediate_size", 0);
    top.global_attention_every_n_layers =
        cfg::GetInt(root, "global_attention_every_n_layers", 0);
    top.local_attention_window =
        cfg::GetInt(root, "local_attention_window",
                    cfg::GetInt(root, "sliding_window", 0));
    top.first_moe_layer = cfg::GetInt(root, "num_dense_blocks", 0);
    cfg::GetDouble(root, "rms_norm_eps", top.rms_norm_eps);
    cfg::GetDouble(root, "rope_theta", top.rope_theta);
    cfg::GetDouble(root, "moe_routed_scaling_factor",
                   top.router_scaling_factor);
    top.eos_token_id = cfg::GetInt(root, "eos_token_id", -1);
    top.bos_token_id = cfg::GetInt(root, "bos_token_id", -1);
    top.pad_token_id = cfg::GetInt(root, "pad_token_id", -1);

    // Rotary width: full head unless partial_rotary_factor narrows it. Ergo has
    // no partial factor (all 128 head dims rotate on sliding layers), and a
    // checkpoint that gained one would rotate a different sub-space.
    double partial = 1.0;
    cfg::GetDouble(root, "partial_rotary_factor", partial);
    top.rotary_dim = static_cast<int>(static_cast<double>(top.head_dim) * partial);

    // Semantics switches. Turning either off is a DIFFERENT architecture, not a
    // variant: silently accepting it produces fluent wrong tokens.
    if (!cfg::GetInt(root, "moe_expert_output_rms_norm", 1))
        top.error_msg =
            "moe_expert_output_rms_norm is false: the routed experts would skip "
            "their per-expert output RMSNorm";
    if (cfg::GetInt(root, "moe_latent_size", 0) != 0 && top.error_msg.empty())
        top.error_msg = "moe_latent_size != 0 is not a supported contour";

    // Stop ids: the config's scalar eos, then generation_config's array (Ergo
    // stops on both <eos> 1 and <ctrl100> 248).
    if (top.eos_token_id >= 0) top.eos_ids.push_back(top.eos_token_id);
    cfg::MergeGenerationConfigEos(input_dir, top.eos_ids);
    if (top.eos_token_id < 0 && !top.eos_ids.empty())
        top.eos_token_id = top.eos_ids.front();

    // BOS/pad may live only in generation_config.json.
    if (top.bos_token_id < 0 || top.pad_token_id < 0) {
        std::ifstream gf(fs::path(input_dir) / "generation_config.json");
        if (gf) {
            std::string gjson((std::istreambuf_iterator<char>(gf)),
                              std::istreambuf_iterator<char>());
            simdjson::ondemand::parser gp;
            simdjson::padded_string gpad(gjson.data(), gjson.size());
            simdjson::ondemand::document gdoc;
            simdjson::ondemand::object go;
            if (gp.iterate(gpad).get(gdoc) == simdjson::SUCCESS &&
                gdoc.get_object().get(go) == simdjson::SUCCESS) {
                if (top.bos_token_id < 0)
                    top.bos_token_id = cfg::GetInt(go, "bos_token_id", -1);
                if (top.pad_token_id < 0)
                    top.pad_token_id = cfg::GetInt(go, "pad_token_id", -1);
            }
        }
    }

    if (top.hidden_size <= 0 || top.num_layers <= 0 || top.vocab_size <= 0 ||
        top.num_attention_heads <= 0 || top.num_key_value_heads <= 0 ||
        top.head_dim <= 0 || top.num_experts <= 0 ||
        top.num_experts_per_tok <= 0 || top.moe_intermediate_size <= 0 ||
        top.dense_intermediate_size <= 0 || top.shared_intermediate_size <= 0 ||
        top.global_attention_every_n_layers <= 0 ||
        top.local_attention_window <= 0) {
        if (top.error_msg.empty())
            top.error_msg = "config.json missing required ergo fields";
        return top;
    }
    if (top.num_attention_heads * top.head_dim != top.hidden_size) {
        top.error_msg = absl::StrCat("num_attention_heads*head_dim = ",
                                     top.num_attention_heads * top.head_dim,
                                     " != hidden_size ", top.hidden_size);
        return top;
    }
    if (top.first_moe_layer < 0 || top.first_moe_layer >= top.num_layers) {
        top.error_msg = absl::StrCat("num_dense_blocks ", top.first_moe_layer,
                                     " outside 0..", top.num_layers - 1);
        return top;
    }
    if (top.num_experts_per_tok > top.num_experts ||
        top.num_experts_per_tok > 8) {
        top.error_msg = absl::StrCat("num_experts_per_tok ",
                                     top.num_experts_per_tok,
                                     " unsupported (expert GEMV batch max 8)");
        return top;
    }

    // Per-layer dispatch. The checkpoint carries neither list: `mlp_layer_types`
    // follows from num_dense_blocks and the attention type from the stride, so
    // both are derived here and WRITTEN INTO THE INDEX — the loader reads them
    // and never re-derives, so one layer_types assumption cannot decode garbage.
    top.mlp_types.clear();
    top.full_attention.clear();
    for (int l = 0; l < top.num_layers; ++l) {
        top.mlp_types.emplace_back(l < top.first_moe_layer ? "dense" : "sparse");
        top.full_attention.push_back(
            FullAttentionWithStride(l, top.global_attention_every_n_layers));
    }
    return top;
}

// ── classification ──────────────────────────────────────────────────────────

ParsedErgoTensor classify_ergo_tensor(const std::string &name)
{
    ParsedErgoTensor r;
    using K = ErgoTensorKind;
    if (name == "tok_embeddings.weight") {
        r.kind = K::Embed;
        return r;
    }
    if (name == "output.weight") {
        r.kind = K::LmHead;
        return r;
    }
    if (name == "norm.weight") {
        r.kind = K::FinalNorm;
        return r;
    }
    int layer = -1;
    std::string body;
    if (!SplitLayerName(name, layer, body)) return r;
    r.layer = layer;

    static const std::pair<const char *, K> kMap[] = {
        {"attention_norm.weight", K::InputNorm},
        {"post_attention_norm.weight", K::PostAttnNorm},
        {"ffn_norm.weight", K::PreFfnNorm},
        {"post_ffn_norm.weight", K::PostFfnNorm},
        {"post_attention_residual.scale", K::AttnResidualGate},
        {"post_ffn_residual.scale", K::FfnResidualGate},
        {"attention.q_norm.weight", K::AttnQNorm},
        {"attention.k_norm.weight", K::AttnKNorm},
        {"attention.wqkv.weight", K::AttnQkv},
        {"attention.wo.weight", K::AttnO},
        {"feed_forward.up.weight", K::DenseUp},
        {"feed_forward.down.weight", K::DenseDown},
        {"feed_forward.shared_up_proj", K::SharedUp},
        {"feed_forward.shared_down_proj", K::SharedDown},
        {"feed_forward.shared_expert_output_norm.scale", K::SharedOutNorm},
        {"feed_forward.gate_kernel", K::RouterGate},
        {"feed_forward.router_bias", K::RouterBias},
        {"feed_forward.expert_output_norm.scale", K::ExpertOutNorm},
        {"feed_forward.up_proj", K::ExpertUp},
        {"feed_forward.up_proj_scale", K::ExpertUpScale},
        {"feed_forward.down_proj", K::ExpertDown},
        {"feed_forward.down_proj_scale", K::ExpertDownScale},
    };
    for (const auto &entry : kMap) {
        if (body == entry.first) {
            r.kind = entry.second;
            return r;
        }
    }
    return r;
}

bool ergo_tensor_is_nvfp4(ErgoTensorKind kind)
{
    switch (kind) {
    case ErgoTensorKind::AttnQkv:
    case ErgoTensorKind::AttnO:
    case ErgoTensorKind::DenseUp:
    case ErgoTensorKind::DenseDown:
    case ErgoTensorKind::SharedUp:
    case ErgoTensorKind::SharedDown:
    case ErgoTensorKind::ExpertUp:
    case ErgoTensorKind::ExpertDown:
        return true;
    default:
        return false;
    }
}

bool ergo_tensor_is_routed_expert(ErgoTensorKind kind)
{
    return kind == ErgoTensorKind::ExpertUp ||
           kind == ErgoTensorKind::ExpertUpScale ||
           kind == ErgoTensorKind::ExpertDown ||
           kind == ErgoTensorKind::ExpertDownScale;
}

ErgoPassportGeometry ErgoPassport()
{
    using namespace frozen;
    ErgoPassportGeometry g;
    g.layers = kLayers;
    g.hidden = kHidden;
    g.heads = kHeads;
    g.kv_heads = kKvHeads;
    g.head_dim = kHeadDim;
    g.rotary_dim = kRotaryDim;
    g.vocab = kVocab;
    g.dense_intermediate = kDenseIntermediate;
    g.moe_intermediate = kMoeIntermediate;
    g.shared_intermediate = kSharedIntermediate;
    g.num_experts = kNumExperts;
    g.top_k = kTopK;
    g.first_moe_layer = kFirstMoeLayer;
    g.global_attention_every = kGlobalAttentionEvery;
    g.local_window = kLocalWindow;
    g.rms_norm_eps = kRmsNormEps;
    g.rope_theta = kRopeTheta;
    g.routed_scaling_factor = kRoutedScalingFactor;
    return g;
}

// ── conversion ──────────────────────────────────────────────────────────────

arrow::Status ConvertErgoModel(const std::string &input_dir,
                               const std::string &output_root)
{
    namespace fs = std::filesystem;

    // (1) Topology: config.json is mandatory and authoritative.
    ErgoTopology top = ParseErgoConfig(input_dir);
    if (!top.error_msg.empty())
        return arrow::Status::Invalid("Ergo config error: ", top.error_msg);
    const bool synthetic = SyntheticGeometryAllowed();
    if (!synthetic) {
        std::string why;
        if (!CheckFrozenGeometry(ErgoPassport(), top, why))
            return arrow::Status::Invalid("Ergo frozen geometry mismatch: ", why);
    }

    auto model = scan_directory(input_dir);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards found in ",
                                      input_dir);

    // (2) Classify the whole inventory up front: an unknown name is a hard
    // error, and the four routed-expert tensors are indexed for the
    // expert-major second pass (they are 96% of the bytes and must never be
    // held in host RAM as a whole).
    struct Loc {
        const SafetensorsModel::Shard *shard = nullptr;
        const TensorInfo *info = nullptr;
    };
    struct LayerExpertLocs {
        Loc up, up_scale, down, down_scale;
    };
    std::vector<LayerExpertLocs> expert_locs(
        static_cast<size_t>(top.num_layers));
    absl::btree_map<int, int> layer_tensor_count;
    for (const auto &shard : model.shards) {
        for (const auto &t : shard.tensors) {
            const auto p = classify_ergo_tensor(t.name);
            if (p.kind == ErgoTensorKind::Unknown)
                return arrow::Status::Invalid("unrecognized tensor in Ergo "
                                              "checkpoint: ", t.name);
            // Globals classify with layer == -1; anything else must name a
            // layer of THIS stack.
            if (p.kind != ErgoTensorKind::Embed &&
                p.kind != ErgoTensorKind::LmHead &&
                p.kind != ErgoTensorKind::FinalNorm &&
                (p.layer < 0 || p.layer >= top.num_layers))
                return arrow::Status::Invalid("tensor on out-of-range layer: ",
                                              t.name);
            if (p.layer < 0) continue;  // a global: no layer dispatch to check
            ++layer_tensor_count[p.layer];
            const bool sparse =
                top.mlp_types[static_cast<size_t>(p.layer)] == "sparse";
            switch (p.kind) {
            case ErgoTensorKind::DenseUp:
            case ErgoTensorKind::DenseDown:
                if (sparse)
                    return arrow::Status::Invalid(
                        "dense-MLP tensor on a sparse layer: ", t.name);
                break;
            case ErgoTensorKind::SharedUp:
            case ErgoTensorKind::SharedDown:
            case ErgoTensorKind::SharedOutNorm:
            case ErgoTensorKind::RouterGate:
            case ErgoTensorKind::RouterBias:
            case ErgoTensorKind::ExpertOutNorm:
                if (!sparse)
                    return arrow::Status::Invalid(
                        "MoE tensor on a dense-MLP layer: ", t.name);
                break;
            default:
                break;
            }
            auto &sl = expert_locs[static_cast<size_t>(p.layer)];
            switch (p.kind) {
            case ErgoTensorKind::ExpertUp: sl.up = {&shard, &t}; break;
            case ErgoTensorKind::ExpertUpScale: sl.up_scale = {&shard, &t}; break;
            case ErgoTensorKind::ExpertDown: sl.down = {&shard, &t}; break;
            case ErgoTensorKind::ExpertDownScale:
                sl.down_scale = {&shard, &t};
                break;
            default:
                break;
            }
        }
    }
    for (int l = 0; l < top.num_layers; ++l)
        if (!layer_tensor_count.contains(l))
            return arrow::Status::Invalid("layer ", l, " has no tensors");

    // Every routed-expert tensor set must be complete before any output exists.
    const int64_t H = top.hidden_size;
    const int64_t I = top.moe_intermediate_size;
    for (int l = top.first_moe_layer; l < top.num_layers; ++l) {
        const auto &sl = expert_locs[static_cast<size_t>(l)];
        if (!sl.up.info || !sl.up_scale.info || !sl.down.info ||
            !sl.down_scale.info)
            return arrow::Status::Invalid("layer ", l,
                                          ": incomplete routed-expert tensor "
                                          "set (up/down/scale)");
        const std::vector<int64_t> want_up{top.num_experts, I, H / 2};
        const std::vector<int64_t> want_up_s{top.num_experts, I, H / 32};
        const std::vector<int64_t> want_down{top.num_experts, H, I / 2};
        const std::vector<int64_t> want_down_s{top.num_experts, H, I / 32};
        if (sl.up.info->shape != want_up ||
            sl.up_scale.info->shape != want_up_s ||
            sl.down.info->shape != want_down ||
            sl.down_scale.info->shape != want_down_s)
            return arrow::Status::Invalid(
                "layer ", l,
                ": routed-expert tensors are not [E, out, in/2] MXFP4 with "
                "[E, out, in/32] E8M0 scales");
        for (const Loc *loc : {&sl.up, &sl.up_scale, &sl.down, &sl.down_scale})
            if (loc->info->dtype != "U8")
                return arrow::Status::Invalid("layer ", l, ": ",
                                              loc->info->name,
                                              " must be U8, got ",
                                              loc->info->dtype);
    }

    // (3) Source reads must be complete before any output is written. The
    // routed-expert payloads are re-read (and bounds-checked) per slice in the
    // expert pass, so this pass covers the dense side.
    {
        SafetensorsModel resident_only;
        for (const auto &shard : model.shards) {
            SafetensorsModel::Shard s;
            s.filename = shard.filename;
            s.file_size = shard.file_size;
            for (const auto &t : shard.tensors) {
                if (ergo_tensor_is_routed_expert(classify_ergo_tensor(t.name).kind))
                    continue;
                s.tensors.push_back(t);
            }
            if (!s.tensors.empty()) resident_only.shards.push_back(std::move(s));
        }
        ARROW_RETURN_NOT_OK(
            integrity::VerifyAllTensorReads(input_dir, resident_only));
    }

    const fs::path base = fs::path(output_root);
    const fs::path pinned_dir = base / "pinned";
    const fs::path router_dir = base / "router";
    for (const fs::path &d : {base, pinned_dir, router_dir}) {
        std::error_code ec;
        fs::create_directories(d, ec);
    }

    absl::btree_map<int, std::vector<DenseNvfp4Record>> nvfp4_by_layer;
    absl::btree_map<int, std::vector<TensorRecord>> raw_by_layer;
    absl::btree_map<int, std::vector<TensorRecord>> router_by_layer;
    std::vector<TensorRecord> global_raw;
    int64_t total_pinned = 0;

    // (4) Dense pass.
    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            const auto p = classify_ergo_tensor(t.name);
            if (ergo_tensor_is_routed_expert(p.kind)) continue;

            auto data = ReadTensorData(input_dir, shard, t);
            if (data.empty() ||
                static_cast<int64_t>(data.size()) != t.byte_size())
                return arrow::Status::IOError("failed to read tensor data: ",
                                              t.name);

            switch (p.kind) {
            case ErgoTensorKind::Embed:
            case ErgoTensorKind::LmHead: {
                // Half precision on the device (the head's row error multiplies
                // every logit, so it is never 4-bit), stored as the profile's
                // BF16 residual plane: the loader converts BF16 -> FP16 with the
                // shared in-place device kernel, so a load costs no host buffer
                // and no extra plane.
                if (t.dtype != "F32" && t.dtype != "BF16")
                    return arrow::Status::Invalid(
                        t.name, " must be F32 or BF16, got ", t.dtype);
                TensorRecord r;
                r.name = t.name;
                r.dtype = "BF16";
                r.shape = t.shape;
                r.data = CastToBf16(data, t.dtype, t.numel());
                global_raw.push_back(std::move(r));
                ++total_pinned;
                break;
            }
            case ErgoTensorKind::FinalNorm: {
                // Norms are the profile's F32 plane and stay F32 end to end:
                // they are 8192 values, and the loader converts them with the
                // shared F32 -> FP16 host path.
                TensorRecord r;
                r.name = t.name;
                r.dtype = "F32";
                r.shape = t.shape;
                if (t.dtype == "F32") {
                    r.data = std::move(data);
                } else {
                    r.data.resize(static_cast<size_t>(t.numel()) * 4);
                    auto *dst = reinterpret_cast<float *>(r.data.data());
                    const uint16_t *src =
                        reinterpret_cast<const uint16_t *>(data.data());
                    for (int64_t i = 0; i < t.numel(); ++i) {
                        const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
                        std::memcpy(&dst[i], &bits, sizeof(bits));
                    }
                }
                global_raw.push_back(std::move(r));
                ++total_pinned;
                break;
            }
            case ErgoTensorKind::AttnQkv:
            case ErgoTensorKind::AttnO:
            case ErgoTensorKind::DenseUp:
            case ErgoTensorKind::DenseDown: {
                if (t.shape.size() != 2)
                    return arrow::Status::Invalid("expected a 2-D projection: ",
                                                  t.name);
                DenseNvfp4Record r;
                r.name = t.name;
                r.shape = t.shape;
                r.dtype = t.dtype;
                if (!QuantizeSlice(data.data(), t.numel(), t.dtype, r))
                    return arrow::Status::IOError("GPU quantization failed for ",
                                                  t.name);
                nvfp4_by_layer[p.layer].push_back(std::move(r));
                ++total_pinned;
                break;
            }
            case ErgoTensorKind::SharedUp:
            case ErgoTensorKind::SharedDown: {
                // vLLM's Ergo loader `_transpose_in_out`: the checkpoint
                // stores the shared-expert linears [in, out], like
                // gate_kernel, while a Linear (and our NVFP4 GEMV) is
                // [out, in]. Both dimensions happen to be 8192 on the real
                // model, so a shape check cannot catch a missing transpose —
                // it has to be encoded here (and is, with H != SI in the
                // synthetic fixture).
                const bool up = p.kind == ErgoTensorKind::SharedUp;
                const int64_t want_in = up ? H : top.shared_intermediate_size;
                const int64_t want_out = up ? top.shared_intermediate_size : H;
                if (t.shape.size() != 2 || t.shape[0] != want_in ||
                    t.shape[1] != want_out)
                    return arrow::Status::Invalid(
                        t.name, " must be [in, out] = [", want_in, ", ",
                        want_out, "]; got ", t.shape.size() == 2 ? t.shape[0] : -1,
                        "x", t.shape.size() == 2 ? t.shape[1] : -1);
                if (t.dtype != "BF16")
                    return arrow::Status::Invalid(t.name, " must be BF16");
                std::vector<uint8_t> transposed =
                    TransposeBf16(data, want_in, want_out);
                DenseNvfp4Record r;
                r.name = t.name;
                r.shape = {want_out, want_in};
                r.dtype = t.dtype;
                if (!QuantizeSlice(transposed.data(), t.numel(), t.dtype, r))
                    return arrow::Status::IOError("GPU quantization failed for ",
                                                  t.name);
                nvfp4_by_layer[p.layer].push_back(std::move(r));
                ++total_pinned;
                break;
            }
            case ErgoTensorKind::RouterGate: {
                // The checkpoint stores gate_kernel as [H, E] — the transpose of
                // the module's [E, H] linear weight (its forward is
                // `x @ gate_kernel`). Transposing here is the only place the
                // orientation is known; the loader and the router kernel take
                // [E, H] like every other family's router.
                if (t.shape.size() != 2 ||
                    t.shape[0] != top.hidden_size ||
                    t.shape[1] != top.num_experts)
                    return arrow::Status::Invalid(
                        "gate_kernel must be [hidden, experts]; got ",
                        t.shape.size() == 2 ? t.shape[0] : -1, "x",
                        t.shape.size() == 2 ? t.shape[1] : -1);
                if (t.dtype != "BF16")
                    return arrow::Status::Invalid("gate_kernel must be BF16");
                const auto *src = reinterpret_cast<const uint16_t *>(data.data());
                TensorRecord r;
                r.name = t.name;
                r.dtype = "F32";
                r.shape = {static_cast<int64_t>(top.num_experts),
                           static_cast<int64_t>(top.hidden_size)};
                r.data.resize(static_cast<size_t>(Product(r.shape)) * 4);
                auto *dst = reinterpret_cast<float *>(r.data.data());
                for (int e = 0; e < top.num_experts; ++e) {
                    for (int64_t h = 0; h < H; ++h) {
                        const uint32_t bits =
                            static_cast<uint32_t>(src[h * top.num_experts + e])
                            << 16;
                        float v;
                        std::memcpy(&v, &bits, sizeof(v));
                        dst[static_cast<int64_t>(e) * H + h] = v;
                    }
                }
                router_by_layer[p.layer].push_back(std::move(r));
                ++total_pinned;
                break;
            }
            case ErgoTensorKind::RouterBias: {
                if (t.dtype != "F32")
                    return arrow::Status::Invalid("router_bias must be F32");
                TensorRecord r;
                r.name = t.name;
                r.dtype = t.dtype;
                r.shape = t.shape;
                r.data = std::move(data);
                router_by_layer[p.layer].push_back(std::move(r));
                ++total_pinned;
                break;
            }
            case ErgoTensorKind::InputNorm:
            case ErgoTensorKind::PostAttnNorm:
            case ErgoTensorKind::PreFfnNorm:
            case ErgoTensorKind::PostFfnNorm:
            case ErgoTensorKind::AttnQNorm:
            case ErgoTensorKind::AttnKNorm:
            case ErgoTensorKind::AttnResidualGate:
            case ErgoTensorKind::FfnResidualGate:
            case ErgoTensorKind::SharedOutNorm:
            case ErgoTensorKind::ExpertOutNorm: {
                // Norms, the residual gates and the per-expert output-norm
                // scales stay high precision on purpose: the residual gate is a
                // nonlinear per-channel mix of the whole stream and the expert
                // norm scale is applied in F32.
                TensorRecord r;
                r.name = t.name;
                r.dtype = t.dtype;
                r.shape = t.shape;
                r.data = std::move(data);
                raw_by_layer[p.layer].push_back(std::move(r));
                ++total_pinned;
                break;
            }
            case ErgoTensorKind::ExpertUp:
            case ErgoTensorKind::ExpertDown:
            case ErgoTensorKind::ExpertUpScale:
            case ErgoTensorKind::ExpertDownScale:
                break;  // handled by the expert pass
            default:
                return arrow::Status::Invalid("unhandled tensor kind: ", t.name);
            }
        }
    }

    // (5) Dense-side artifacts.
    if (!global_raw.empty())
        ARROW_RETURN_NOT_OK(WriteBatch(PinnedSchema::MakeBatch(global_raw),
                                      pinned_dir / "global.arrow"));
    for (auto &entry : nvfp4_by_layer)
        ARROW_RETURN_NOT_OK(WriteBatch(
            DenseNvfp4Schema::MakeBatch(entry.second),
            pinned_dir / absl::StrCat("layer_", entry.first, "_nvfp4.arrow")));
    for (auto &entry : raw_by_layer)
        ARROW_RETURN_NOT_OK(WriteBatch(
            PinnedSchema::MakeBatch(entry.second),
            pinned_dir / absl::StrCat("layer_", entry.first, ".arrow")));
    for (auto &entry : router_by_layer)
        ARROW_RETURN_NOT_OK(WriteBatch(
            PinnedSchema::MakeBatch(entry.second),
            router_dir / absl::StrCat("layer_", entry.first, ".arrow")));

    // (6) Routed experts: expert-major second pass. Each (layer, expert) reads
    // its two MXFP4 payloads and their E8M0 scale tensors as SLICES of the
    // layer-wide 3-D tensors, repacks the scales to per-16 E4M3 and writes one
    // ExpertSchema file. w1 (the gate projection) is EMPTY: Ergo's expert is a
    // non-gated relu^2 MLP, which the neutral schema already expresses (the
    // nemotron precedent), so no bytes are wasted on a zero plane.
    const int moe_layers = top.num_layers - top.first_moe_layer;
    const int64_t experts_total = static_cast<int64_t>(moe_layers) *
                                  top.num_experts;
    const std::string skip_env = std::getenv("LSX_ERGO_SKIP_EXPERTS")
                                     ? std::getenv("LSX_ERGO_SKIP_EXPERTS")
                                     : "";
    if (!skip_env.empty())
        lsxcommon::log::info("Ergo: LSX_ERGO_SKIP_EXPERTS set — reusing the "
                             "existing expert store");

    auto convert_one = [&](int64_t flat) -> arrow::Status {
        const int l = top.first_moe_layer +
                      static_cast<int>(flat / top.num_experts);
        const int e = static_cast<int>(flat % top.num_experts);
        const auto &sl = expert_locs[static_cast<size_t>(l)];
        auto slice = [&](const Loc &loc, int64_t bytes_per_expert,
                         std::vector<uint8_t> &dst) -> arrow::Status {
            auto res = ReadTensorRangeChecked(*loc.shard, *loc.info,
                                              e * bytes_per_expert,
                                              bytes_per_expert, input_dir);
            if (!res.ok())
                return arrow::Status::IOError("expert read failed: ",
                                              res.detail);
            dst = std::move(res.bytes);
            return arrow::Status::OK();
        };
        std::vector<uint8_t> up, up_s, down, down_s;
        ARROW_RETURN_NOT_OK(slice(sl.up, I * H / 2, up));
        ARROW_RETURN_NOT_OK(slice(sl.up_scale, I * H / 32, up_s));
        ARROW_RETURN_NOT_OK(slice(sl.down, H * I / 2, down));
        ARROW_RETURN_NOT_OK(slice(sl.down_scale, H * I / 32, down_s));

        PackedExpert pe;
        pe.w1_shape = {0, 0};
        pe.w1_global_scale = 1.0f;
        pe.w2_shape = {H, I};   // down [hidden, intermediate]
        pe.w3_shape = {I, H};   // up   [intermediate, hidden]

        // The routed experts are source MXFP4: E2M1 nibbles + one F8_E8M0
        // exponent per 32 elements. Two paths, chosen PER TENSOR because the
        // answer is measured, not assumed:
        //
        //  * EXACT (preferred, free): when the tensor's exponent bytes span <=
        //    13 steps, the whole plane is representable on the pow2-E4M3 grid —
        //    the nibbles are copied verbatim and only the exponents are
        //    remapped, with the shift folded into global_scale.
        //  * REQUANTIZE (fallback): this checkpoint's experts span 20 steps
        //    (bytes 102..122), where an exact repack is arithmetically
        //    impossible — an exponent shift would move a whole 32-element block
        //    by a factor of two. Those tensors are decoded on the GPU with
        //    their true exponent and re-quantized to per-16 E4M3 + a
        //    per-tensor global scale: the same 4-bit grid with finer scale
        //    granularity than the source.
        auto requant = [&](const std::vector<uint8_t> &packed,
                           const std::vector<uint8_t> &e8m0, int64_t rows,
                           int64_t cols, std::vector<uint8_t> &out_packed,
                           std::vector<uint8_t> &out_scales,
                           float &out_gs) -> arrow::Status {
            auto exact = RepackMxfp4ToNvfp4(packed.data(),
                                            static_cast<int64_t>(packed.size()),
                                            e8m0.data(),
                                            static_cast<int64_t>(e8m0.size()),
                                            out_scales, out_gs);
            ARROW_RETURN_NOT_OK(exact);
            if (exact.ValueUnsafe()) {
                out_packed = packed;  // nibbles are already E2M1
                return arrow::Status::OK();
            }
            if (!gpu::quantize_tensor_gpu(
                    packed.data(), rows * cols, "MXFP4", e8m0.data(),
                    {rows, cols}, {rows, cols / 32}, out_packed, out_scales,
                    out_gs))
                return arrow::Status::IOError(
                    "GPU MXFP4 -> NVFP4 requantize failed (layer ", l,
                    ", expert ", e, ")");
            return arrow::Status::OK();
        };
        ARROW_RETURN_NOT_OK(requant(up, up_s, I, H, pe.w3_packed, pe.w3_scales,
                                    pe.w3_global_scale));
        ARROW_RETURN_NOT_OK(requant(down, down_s, H, I, pe.w2_packed,
                                    pe.w2_scales, pe.w2_global_scale));
        return WriteExpertArrow(ExpertArrowPath(base, l, e), pe);
    };

    if (skip_env.empty()) {
        // The expert pass is GPU-bound on the requantize fallback: each worker
        // holds ~600 MB of device scratch (a float32 copy of the projection plus
        // its block maxima) for the tensors whose exponent spread exceeds the
        // exact window. Four workers therefore cap the device footprint near
        // 2.5 GB while still overlapping the disk I/O of one expert with the
        // GPU work of another. The EXACT path is pure host arithmetic and would
        // take more, so the cap is set by the fallback.
        unsigned threads = std::thread::hardware_concurrency();
        if (threads == 0) threads = 4;
        threads = std::min(threads, 4u);
        std::atomic<int64_t> next{0};
        std::atomic<int64_t> done{0};
        std::atomic<bool> failed{false};
        std::mutex err_mutex;
        std::string first_error;
        std::mutex log_mutex;
        int last_pct = -1;
        auto worker = [&]() {
            for (;;) {
                const int64_t flat = next.fetch_add(1);
                if (flat >= experts_total) return;
                if (failed.load()) return;
                auto st = convert_one(flat);
                if (!st.ok()) {
                    std::lock_guard<std::mutex> lk(err_mutex);
                    if (first_error.empty()) first_error = st.ToString();
                    failed.store(true);
                    return;
                }
                const int64_t d = done.fetch_add(1) + 1;
                const int pct = static_cast<int>(100 * d / experts_total);
                if (pct != last_pct && pct % 5 == 0) {
                    std::lock_guard<std::mutex> lk(log_mutex);
                    if (pct != last_pct) {
                        last_pct = pct;
                        lsxcommon::log::info(absl::StrFormat(
                            "Ergo experts: %lld/%lld (%d%%)", d, experts_total,
                            pct));
                    }
                }
            }
        };
        std::vector<std::thread> pool;
        for (unsigned i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto &th : pool) th.join();
        if (!first_error.empty())
            return arrow::Status::IOError("Ergo expert conversion failed: ",
                                          first_error);
    }

    // (7) Tokenizer bridge. Byte-fallback raw-text BPE with ▁ word markers and
    // no auto-BOS: `pretokenizer = 9` selects the kind-11 vocabulary/merge
    // writer, which is the one that reads the piece table VERBATIM.
    const fs::path tok_path = fs::path(input_dir) / "tokenizer.json";
    bool tokenizer_ok = false;
    if (fs::exists(tok_path)) {
        TokenizerSpecialPolicy tok_policy;
        tok_policy.bos_id = top.bos_token_id >= 0 ? top.bos_token_id : -1;
        // add_bos_token = false: the template spells the turn markers out as
        // text, so an auto-prepended BOS would duplicate it.
        tok_policy.bos_id = -1;
        tok_policy.pretokenizer = 9;
        if (top.eos_token_id >= 0) tok_policy.eos_id = top.eos_token_id;
        if (top.pad_token_id >= 0) tok_policy.pad_id = top.pad_token_id;
        ARROW_RETURN_NOT_OK(integrity::BuildAndVerifyTokenizer(
            tok_path.string(), pinned_dir,
            integrity::TokenizerSpecialIds{.bos_required = false,
                                           .eos_required = true,
                                           .pad_required = true},
            tok_policy));
        tokenizer_ok = true;
    } else if (!synthetic) {
        return arrow::Status::Invalid("tokenizer.json not found in ", input_dir);
    }

    // (8) Conversion-time VRAM profile. The routed experts are streamed through
    // an LRU device cache (575 GB at NVFP4 cannot be resident), so they are
    // classified RoutedExpert; everything else is Resident.
    VramGeometry vg;
    vg.hidden_dim = top.hidden_size;
    vg.kv_dim = top.head_dim * top.num_key_value_heads;
    vg.num_attn_layers = top.num_layers;
    vg.num_moe_layers = moe_layers;
    vg.experts_per_layer = top.num_experts;
    vg.context_length =
        ReadContextLength((fs::path(input_dir) / "config.json").string());
    std::vector<VramTensorInfo> inv;
    for (auto &shard : model.shards)
        for (auto &t : shard.tensors)
            inv.push_back({t.name, t.numel(), t.byte_size()});
    const VramProfile vram = EstimateVram(
        inv,
        {+[](const std::string &n) {
             return ergo_tensor_is_nvfp4(classify_ergo_tensor(n).kind);
         },
         +[](const std::string &n) -> VramTensorClass {
             return ergo_tensor_is_routed_expert(classify_ergo_tensor(n).kind)
                        ? VramTensorClass::RoutedExpert
                        : VramTensorClass::Resident;
         },
         nullptr},
        vg);
    top.vram = vram;
    top.total_pinned_tensors = static_cast<int>(total_pinned);

    // (9) Structural manifest (deterministic byte content).
    {
        std::ostringstream j;
        j << "{\n  \"layout\": 2,\n"
          << "  \"model\": \"" << frozen::kModelName << "\",\n"
          << "  \"model_type\": \"" << frozen::kType << "\",\n"
          << "  \"num_layers\": " << top.num_layers << ",\n"
          << "  \"mlp_layer_types\": [";
        for (size_t i = 0; i < top.mlp_types.size(); ++i) {
            if (i) j << ",";
            j << "\"" << top.mlp_types[i] << "\"";
        }
        j << "],\n  \"full_attention\": [";
        for (size_t i = 0; i < top.full_attention.size(); ++i) {
            if (i) j << ",";
            j << (top.full_attention[i] ? "true" : "false");
        }
        j << "],\n  \"hidden_size\": " << top.hidden_size
          << ",\n  \"vocab_size\": " << top.vocab_size
          << ",\n  \"num_attention_heads\": " << top.num_attention_heads
          << ",\n  \"num_key_value_heads\": " << top.num_key_value_heads
          << ",\n  \"head_dim\": " << top.head_dim
          << ",\n  \"rotary_dim\": " << top.rotary_dim
          << ",\n  \"rms_norm_eps\": " << Float(top.rms_norm_eps)
          << ",\n  \"rope_theta\": " << Float(top.rope_theta)
          << ",\n  \"num_experts\": " << top.num_experts
          << ",\n  \"num_experts_per_tok\": " << top.num_experts_per_tok
          << ",\n  \"moe_intermediate_size\": " << top.moe_intermediate_size
          << ",\n  \"dense_intermediate_size\": " << top.dense_intermediate_size
          << ",\n  \"shared_intermediate_size\": " << top.shared_intermediate_size
          << ",\n  \"router_scaling_factor\": "
          << Float(top.router_scaling_factor)
          << ",\n  \"global_attention_every_n_layers\": "
          << top.global_attention_every_n_layers
          << ",\n  \"local_attention_window\": " << top.local_attention_window
          << ",\n  \"first_moe_layer\": " << top.first_moe_layer
          << ",\n  \"eos_token_id\": " << top.eos_token_id
          << ",\n  \"eos_token_ids\": [";
        for (size_t i = 0; i < top.eos_ids.size(); ++i) {
            if (i) j << ",";
            j << top.eos_ids[i];
        }
        j << "],\n  \"bos_token_id\": " << top.bos_token_id
          << ",\n  \"pad_token_id\": " << top.pad_token_id << ",\n"
          << FormatVramJson(vram)
          << ",\n  \"skipped_visual_tensors\": " << top.skipped_ballast_tensors
          << ",\n  \"tokenizer\": \"" << (tokenizer_ok ? "binary" : "fixture")
          << "\",\n  \"total_pinned_tensors\": " << top.total_pinned_tensors
          << ",\n  \"total_experts\": " << experts_total << "\n}";
        std::ofstream out(base / "model.index.json");
        out << j.str();
        if (!out) return arrow::Status::IOError("cannot write ",
                                                (base / "model.index.json").string());
    }

    // (10) Final verification: every produced dense arrow file re-opens cleanly.
    for (const fs::path &dir : {pinned_dir, router_dir}) {
        std::error_code ec;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end;
             it.increment(ec)) {
            if (!it->is_regular_file()) continue;
            auto res = ReadRecordBatchFromFile(it->path());
            if (!res.ok())
                return arrow::Status::IOError("unreadable output arrow: ",
                                              it->path().string());
        }
        if (ec) return arrow::Status::IOError("cannot list ", dir.string());
    }

    lsxcommon::log::info(absl::StrFormat(
        "Ergo conversion: %d layers (%d MoE), %d experts/layer, "
        "%lld pinned tensors, %lld routed experts, context %lld",
        top.num_layers, moe_layers, top.num_experts, total_pinned,
        experts_total, vram.context_tokens));
    return arrow::Status::OK();
}

} // namespace lsxcommon::ergo

#include "lsxcommon/glm_moe_loop_convert.h"

#include "glm_moe_loop_constants.h"
#include "lsxcommon/converter.h"
#include "lsxcommon/index_layout.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"
#include "lsxcommon/tokenizer.h"

#include <absl/container/flat_hash_map.h>
#include <absl/strings/str_cat.h>
#include <simdjson.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace lsxcommon::glm_moe_loop {
namespace {

namespace fs = std::filesystem;
using lsxcommon::DenseNvfp4Record;
using lsxcommon::PackedExpert;
using lsxcommon::SafetensorsModel;
using lsxcommon::TensorInfo;
using lsxcommon::TensorRecord;

constexpr int kRealMtpLayer = 78;

bool StartsWith(std::string_view s, std::string_view p)
{
    return s.size() >= p.size() && s.substr(0, p.size()) == p;
}

bool EndsWith(std::string_view s, std::string_view p)
{
    return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}

// "model.language_model.layers.N.<rest>" / "model.layers.N.<rest>"
bool SplitLayer(const std::string &name, int &layer, std::string &rest)
{
    static constexpr std::array<const char *, 2> kPrefixes = {
        "model.language_model.layers.", "model.layers."};
    for (const char *pre : kPrefixes) {
        const std::string p(pre);
        if (!StartsWith(name, p)) continue;
        const size_t ds = p.size();
        size_t i = ds;
        while (i < name.size() && name[i] >= '0' && name[i] <= '9') ++i;
        if (i == ds || i >= name.size() || name[i] != '.') continue;
        try {
            layer = std::stoi(name.substr(ds, i - ds));
        } catch (...) {
            return false;
        }
        rest = name.substr(i + 1);
        return true;
    }
    return false;
}

bool SplitExpert(const std::string &rest, int &expert, std::string &suffix)
{
    static constexpr const char *kKey = "mlp.experts.";
    const size_t p = rest.find(kKey);
    if (p == std::string::npos) return false;
    const size_t ds = p + std::strlen(kKey);
    size_t i = ds;
    while (i < rest.size() && rest[i] >= '0' && rest[i] <= '9') ++i;
    if (i == ds || i >= rest.size() || rest[i] != '.') return false;
    try {
        expert = std::stoi(rest.substr(ds, i - ds));
    } catch (...) {
        return false;
    }
    suffix = rest.substr(i + 1);
    return true;
}

int ProjId(std::string_view suffix)
{
    if (StartsWith(suffix, "gate_proj")) return 1;
    if (StartsWith(suffix, "down_proj")) return 2;
    if (StartsWith(suffix, "up_proj")) return 3;
    return 0;
}

}  // namespace

ParsedLoopTensor ClassifyGlmLoopTensor(const std::string &name)
{
    ParsedLoopTensor out;
    if (EndsWith(name, ".weight_scale_inv")) {
        out.kind = LoopTensorKind::ScaleCompanion;
        return out;
    }
    if (name == "model.language_model.embed_tokens.weight" ||
        name == "model.embed_tokens.weight") {
        out.kind = LoopTensorKind::Embed;
        return out;
    }
    if (name == "lm_head.weight") {
        out.kind = LoopTensorKind::LmHead;
        return out;
    }
    if (name == "model.language_model.norm.weight" ||
        name == "model.norm.weight") {
        out.kind = LoopTensorKind::FinalNorm;
        return out;
    }
    if (StartsWith(name, "model.visual.") || StartsWith(name, "visual.")) {
        out.kind = LoopTensorKind::Visual;
        return out;
    }
    if (StartsWith(name, "loop_region_gate_")) {
        out.kind = LoopTensorKind::LoopGate;
        return out;
    }

    int layer = -1;
    std::string rest;
    if (!SplitLayer(name, layer, rest)) return out;
    out.layer = layer;
    if (layer >= kRealMtpLayer) {
        out.kind = LoopTensorKind::Mtp;
        return out;
    }
    if (rest == "eh_proj.weight" || rest == "enorm.weight" ||
        rest == "hnorm.weight" || rest == "shared_head.norm.weight") {
        out.kind = LoopTensorKind::Mtp;
        return out;
    }
    int expert = -1;
    std::string suffix;
    if (SplitExpert(rest, expert, suffix)) {
        out.kind = LoopTensorKind::RoutedExpert;
        out.expert = expert;
        out.proj_id = ProjId(suffix);
        return out;
    }
    if (StartsWith(rest, "mlp.shared_experts.")) {
        out.kind = LoopTensorKind::SharedExpert;
        out.proj_id = ProjId(std::string_view(rest).substr(
            std::strlen("mlp.shared_experts.")));
        return out;
    }
    if (rest == "mlp.gate.weight" ||
        rest == "mlp.gate.e_score_correction_bias") {
        out.kind = LoopTensorKind::Router;
        out.base = rest;
        return out;
    }
    if (StartsWith(rest, "mlp.gate_proj") || StartsWith(rest, "mlp.up_proj") ||
        StartsWith(rest, "mlp.down_proj")) {
        out.kind = LoopTensorKind::DenseMlp;
        out.proj_id = ProjId(std::string_view(rest).substr(4));
        return out;
    }
    if (StartsWith(rest, "self_attn.indexer.")) {
        out.kind = LoopTensorKind::Indexer;
        out.base = rest;
        return out;
    }
    if (StartsWith(rest, "self_attn.")) {
        out.kind = LoopTensorKind::Attention;
        out.base = rest;
        return out;
    }
    if (EndsWith(rest, "_layernorm.weight")) {
        out.kind = LoopTensorKind::LayerNorm;
        out.base = rest;
        return out;
    }
    return out;
}

namespace {

struct SrcRef {
    const SafetensorsModel::Shard *shard = nullptr;
    const TensorInfo *info = nullptr;
};

std::vector<uint8_t> Read(const std::string &input_dir, const SrcRef &ref)
{
    if (!ref.shard || !ref.info) return {};
    return lsxcommon::ReadTensorData(input_dir, *ref.shard, *ref.info);
}

LoopConfig ParseLoopConfigImpl(const std::string &input_dir, bool enforce_frozen)
{
    LoopConfig c;
    const fs::path path = fs::path(input_dir) / "config.json";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        c.error = "config.json not found: " + path.string();
        return c;
    }
    const std::string json((std::istreambuf_iterator<char>(f)),
                           std::istreambuf_iterator<char>());
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json);
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS) {
        c.error = "config.json parse error";
        return c;
    }
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) {
        c.error = "config.json root is not an object";
        return c;
    }
    simdjson::ondemand::object text;
    if (root["text_config"].get_object().get(text) != simdjson::SUCCESS) {
        c.error = "config.json has no text_config";
        return c;
    }
    auto gi = [&](const char *key, int dflt) {
        int64_t v = 0;
        if (text[key].get_int64().get(v) == simdjson::SUCCESS)
            return static_cast<int>(v);
        return dflt;
    };
    auto gd = [&](const char *key, double dflt) {
        double v = 0;
        if (text[key].get_double().get(v) == simdjson::SUCCESS) return v;
        return dflt;
    };
    c.hidden = gi("hidden_size", 0);
    c.layers = gi("num_hidden_layers", 0);
    c.heads = gi("num_attention_heads", 0);
    c.q_lora = gi("q_lora_rank", 0);
    c.kv_lora = gi("kv_lora_rank", 0);
    c.qk_nope = gi("qk_nope_head_dim", 0);
    c.qk_rope = gi("qk_rope_head_dim", 0);
    c.v_head = gi("v_head_dim", 0);
    c.dense_inter = gi("intermediate_size", 0);
    c.moe_inter = gi("moe_intermediate_size", 0);
    c.experts = gi("n_routed_experts", 0);
    c.top_k = gi("num_experts_per_tok", 0);
    c.shared_experts = gi("n_shared_experts", 0);
    c.index_heads = gi("index_n_heads", 0);
    c.index_dim = gi("index_head_dim", 0);
    c.index_topk = gi("index_topk", 2048);
    c.first_dense = gi("first_k_dense_replace", 0);
    c.vocab = gi("vocab_size", 0);
    c.loop_prelude = gi("loop_prelude_layers", 0);
    c.loop_layers = gi("loop_layers", 0);
    c.loop_cycles = gi("loop_cycles", 0);
    c.loop_coda = gi("loop_coda_layers", 0);
    c.loop_swa = gi("loop_swa_window", 0);
    c.rms_eps = static_cast<float>(gd("rms_norm_eps", 1e-5));
    c.routed_scaling =
        static_cast<float>(gd("routed_scaling_factor", 2.5));
    c.context = gi("max_position_embeddings", 2048);
    c.mtp_layer = c.layers;

    simdjson::ondemand::array it;
    if (text["indexer_types"].get_array().get(it) == simdjson::SUCCESS) {
        int i = 0;
        for (auto v : it) {
            std::string_view s;
            if (v.get_string().get(s) != simdjson::SUCCESS) {
                c.error = "indexer_types is not a string array";
                return c;
            }
            if (s == "full") c.indexer_full.push_back(i);
            ++i;
        }
    }
    if (c.indexer_full.empty()) {
        for (int l = 0; l < c.layers; ++l)
            if (l < 3 || l % 4 == 2) c.indexer_full.push_back(l);
    }
    simdjson::ondemand::array mt;
    if (text["mlp_layer_types"].get_array().get(mt) == simdjson::SUCCESS) {
        int i = 0;
        for (auto v : mt) {
            std::string_view s;
            if (v.get_string().get(s) == simdjson::SUCCESS) {
                if (s == "dense") c.dense_layers.push_back(i);
                if (s == "sparse") c.moe_layers.push_back(i);
            }
            ++i;
        }
    }
    if (c.dense_layers.empty() && c.moe_layers.empty()) {
        for (int l = 0; l < c.layers; ++l) {
            if (l < c.first_dense)
                c.dense_layers.push_back(l);
            else
                c.moe_layers.push_back(l);
        }
    }
    if (c.layers <= 0 || c.hidden <= 0 || c.heads <= 0 || c.vocab <= 0 ||
        c.experts <= 0 || c.top_k <= 0 || c.q_lora <= 0 || c.kv_lora <= 0 ||
        c.loop_cycles < 2 ||
        c.loop_prelude + c.loop_layers + c.loop_coda != c.layers ||
        c.qk_nope + c.qk_rope <= 0 || c.v_head <= 0) {
        c.error = "invalid or inconsistent glm_loop text_config";
        return c;
    }
    if (!enforce_frozen || SyntheticGeometryAllowed()) return c;

    using namespace frozen;
    auto bad = [&](const char *field, int got, int want) {
        c.error = absl::StrCat("frozen geometry mismatch: ", field, " got ",
                               got, " want ", want);
        return c;
    };
    if (c.hidden != kHidden) return bad("hidden_size", c.hidden, kHidden);
    if (c.layers != kLayers) return bad("num_hidden_layers", c.layers, kLayers);
    if (c.heads != kHeads) return bad("num_attention_heads", c.heads, kHeads);
    if (c.q_lora != kQLora) return bad("q_lora_rank", c.q_lora, kQLora);
    if (c.kv_lora != kKvLora) return bad("kv_lora_rank", c.kv_lora, kKvLora);
    if (c.qk_nope != kQkNope)
        return bad("qk_nope_head_dim", c.qk_nope, kQkNope);
    if (c.qk_rope != kQkRope)
        return bad("qk_rope_head_dim", c.qk_rope, kQkRope);
    if (c.v_head != kVHead) return bad("v_head_dim", c.v_head, kVHead);
    if (c.dense_inter != kDenseInter)
        return bad("intermediate_size", c.dense_inter, kDenseInter);
    if (c.moe_inter != kMoeInter)
        return bad("moe_intermediate_size", c.moe_inter, kMoeInter);
    if (c.experts != kExperts) return bad("n_routed_experts", c.experts, kExperts);
    if (c.top_k != kTopK) return bad("num_experts_per_tok", c.top_k, kTopK);
    if (c.index_heads != kIndexHeads)
        return bad("index_n_heads", c.index_heads, kIndexHeads);
    if (c.index_dim != kIndexHeadDim)
        return bad("index_head_dim", c.index_dim, kIndexHeadDim);
    if (c.vocab != kVocab) return bad("vocab_size", c.vocab, kVocab);
    if (c.loop_prelude != kLoopPrelude)
        return bad("loop_prelude_layers", c.loop_prelude, kLoopPrelude);
    if (c.loop_layers != kLoopLayers)
        return bad("loop_layers", c.loop_layers, kLoopLayers);
    if (c.loop_cycles != kLoopCycles)
        return bad("loop_cycles", c.loop_cycles, kLoopCycles);
    if (c.loop_coda != kLoopCoda)
        return bad("loop_coda_layers", c.loop_coda, kLoopCoda);
    return c;
}

arrow::Status QuantizeMxfp8Record(const std::vector<uint8_t> &data,
                                  const TensorInfo &info,
                                  const std::vector<uint8_t> &scales,
                                  const std::vector<int64_t> &scale_shape,
                                  const std::string &name, bool residual,
                                  std::vector<DenseNvfp4Record> &out)
{
    DenseNvfp4Record base;
    base.name = name;
    base.shape = info.shape;
    base.dtype = "F8_E4M3";
    const std::string dtype = info.dtype;
    const int64_t numel = info.numel();
    const bool is_fp8 = dtype == "F8_E4M3";
    const uint8_t *sp = scales.empty() ? nullptr : scales.data();
    const bool ok = is_fp8
                        ? lsxcommon::QuantizeSlice(data.data(), numel, dtype,
                                                   sp, info.shape, scale_shape,
                                                   base)
                        : lsxcommon::QuantizeSlice(data.data(), numel, dtype,
                                                   base);
    if (!ok)
        return arrow::Status::IOError("GPU quantization failed for ", name);
    out.push_back(base);
    if (!residual) return arrow::Status::OK();

    DenseNvfp4Record res;
    res.name = name + ".res";
    res.shape = info.shape;
    res.dtype = dtype;
    bool rok = false;
    if (is_fp8) {
        rok = gpu::quantize_residual_tensor_gpu_scaled(
            data.data(), numel, dtype, info.shape, sp, scale_shape,
            base.packed, base.scales, base.global_scale, res.packed,
            res.scales, res.global_scale);
    } else {
        rok = lsxcommon::QuantizeSliceBf16Residual(data.data(), numel, base,
                                                   res);
    }
    if (!rok)
        return arrow::Status::IOError("residual quantization failed for ",
                                      name);
    out.push_back(std::move(res));
    return arrow::Status::OK();
}

// Split the source [heads*(qk_nope+v_head), kv_lora] kv_b projection into the
// two absorbed-attention planes Wk^T [heads*kv_lora, qk_nope] and
// Wv [heads*v_head, kv_lora]. Both are re-quantized from the exact BF16
// dequantization of the MXFP8 source, with their own residual plane.
arrow::Status QuantizeKvSplit(const std::vector<uint8_t> &src,
                              const TensorInfo &info,
                              const std::vector<uint8_t> &scales,
                              const std::vector<int64_t> &scale_shape,
                              int heads, int qk_nope, int v_head, int kv_lora,
                              std::vector<DenseNvfp4Record> &out)
{
    if (info.shape.size() != 2 ||
        info.shape[0] != heads * (qk_nope + v_head) ||
        info.shape[1] != kv_lora)
        return arrow::Status::Invalid("kv_b_proj shape mismatch: ",
                                      info.name);
    std::vector<uint8_t> bf16;
    if (info.dtype == "F8_E4M3") {
        ARROW_RETURN_NOT_OK(gpu::DequantMxfp8ToBf16Gpu(src, info.shape, scales,
                                                       scale_shape, bf16));
    } else if (info.dtype == "BF16") {
        bf16 = src;
    } else {
        return arrow::Status::Invalid("unsupported kv_b dtype ", info.dtype);
    }
    const size_t total = static_cast<size_t>(heads) * kv_lora *
                         (qk_nope + v_head);
    if (bf16.size() < total * 2)
        return arrow::Status::IOError("short BF16 kv_b buffer");
    const auto at = [&](int h, int r, int c) -> uint16_t {
        const size_t idx = (static_cast<size_t>(h) * (qk_nope + v_head) + r) *
                               kv_lora +
                           c;
        uint16_t v;
        std::memcpy(&v, bf16.data() + idx * 2, 2);
        return v;
    };
    std::vector<uint8_t> wk(static_cast<size_t>(heads) * kv_lora * qk_nope * 2);
    std::vector<uint8_t> wv(static_cast<size_t>(heads) * v_head * kv_lora * 2);
    for (int h = 0; h < heads; ++h) {
        for (int r = 0; r < qk_nope; ++r)
            for (int c = 0; c < kv_lora; ++c) {
                const uint16_t v = at(h, r, c);
                const size_t o =
                    (static_cast<size_t>(h) * kv_lora + c) * qk_nope + r;
                std::memcpy(wk.data() + o * 2, &v, 2);
            }
        for (int r = 0; r < v_head; ++r)
            for (int c = 0; c < kv_lora; ++c) {
                const uint16_t v = at(h, qk_nope + r, c);
                const size_t o =
                    (static_cast<size_t>(h) * v_head + r) * kv_lora + c;
                std::memcpy(wv.data() + o * 2, &v, 2);
            }
    }
    auto quant = [&](const std::vector<uint8_t> &w,
                     const std::vector<int64_t> &shape,
                     const std::string &name) -> arrow::Status {
        DenseNvfp4Record base;
        base.name = name;
        base.shape = shape;
        base.dtype = "BF16";
        const int64_t n = shape[0] * shape[1];
        if (!lsxcommon::QuantizeSliceBf16(w.data(), n, base))
            return arrow::Status::IOError("GPU quantization failed for ",
                                          name);
        out.push_back(base);
        DenseNvfp4Record res;
        res.name = name + ".res";
        res.shape = shape;
        res.dtype = "BF16";
        if (!lsxcommon::QuantizeSliceBf16Residual(w.data(), n, base, res))
            return arrow::Status::IOError("residual quantization failed for ",
                                          name);
        out.push_back(std::move(res));
        return arrow::Status::OK();
    };
    ARROW_RETURN_NOT_OK(quant(wk, {heads * kv_lora, qk_nope},
                              "self_attn.kv_b_proj.wk_t"));
    ARROW_RETURN_NOT_OK(quant(wv, {heads * v_head, kv_lora},
                              "self_attn.kv_b_proj.wv"));
    return arrow::Status::OK();
}

VramProfile EstimateLoopVram(const SafetensorsModel &model,
                             const LoopConfig &cfg)
{
    std::vector<VramTensorInfo> inv;
    auto is_nvfp4 = [](const ParsedLoopTensor &p, const std::string &name) {
        if (p.kind == LoopTensorKind::DenseMlp ||
            p.kind == LoopTensorKind::Attention ||
            p.kind == LoopTensorKind::SharedExpert ||
            p.kind == LoopTensorKind::RoutedExpert)
            return true;
        if (p.kind == LoopTensorKind::Indexer)
            return name.find(".wq_b.weight") != std::string::npos ||
                   name.find(".wk.weight") != std::string::npos;
        return false;
    };
    auto has_res = [](const ParsedLoopTensor &p, const std::string &name) {
        if (p.kind == LoopTensorKind::RoutedExpert) return false;
        if (p.kind == LoopTensorKind::DenseMlp ||
            p.kind == LoopTensorKind::Attention ||
            p.kind == LoopTensorKind::SharedExpert)
            return true;
        if (p.kind == LoopTensorKind::Indexer)
            return name.find(".wq_b.weight") != std::string::npos ||
                   name.find(".wk.weight") != std::string::npos;
        return false;
    };
    for (const auto &shard : model.shards) {
        for (const auto &t : shard.tensors) {
            const ParsedLoopTensor p = ClassifyGlmLoopTensor(t.name);
            if (p.kind == LoopTensorKind::Visual ||
                p.kind == LoopTensorKind::Mtp ||
                p.kind == LoopTensorKind::ScaleCompanion)
                continue;
            inv.push_back({t.name, t.numel(), t.byte_size(),
                           t.shape.size() == 2 ? t.shape[0] : 0});
        }
    }
    VramTensorPolicy policy;
    policy.is_nvfp4 = [](const std::string &n) {
        const auto p = ClassifyGlmLoopTensor(n);
        if (p.kind == LoopTensorKind::DenseMlp ||
            p.kind == LoopTensorKind::Attention ||
            p.kind == LoopTensorKind::SharedExpert ||
            p.kind == LoopTensorKind::RoutedExpert)
            return true;
        if (p.kind == LoopTensorKind::Indexer)
            return n.find(".wq_b.weight") != std::string::npos ||
                   n.find(".wk.weight") != std::string::npos;
        return false;
    };
    policy.mem_class = [](const std::string &n) {
        return ClassifyGlmLoopTensor(n).kind == LoopTensorKind::RoutedExpert
                   ? VramTensorClass::RoutedExpert
                   : VramTensorClass::Resident;
    };
    policy.has_residual = [](const std::string &n) {
        const auto p = ClassifyGlmLoopTensor(n);
        if (p.kind == LoopTensorKind::RoutedExpert) return false;
        if (p.kind == LoopTensorKind::DenseMlp ||
            p.kind == LoopTensorKind::Attention ||
            p.kind == LoopTensorKind::SharedExpert)
            return true;
        if (p.kind == LoopTensorKind::Indexer)
            return n.find(".wq_b.weight") != std::string::npos ||
                   n.find(".wk.weight") != std::string::npos;
        return false;
    };
    (void)is_nvfp4;
    (void)has_res;
    VramGeometry vg;
    vg.hidden_dim = cfg.hidden;
    // One latent KV vector per token per effective bank (K and V share it);
    // EstimateVram bills kv_dim * 2 (K,V) * 2 (FP16 bytes).
    vg.kv_dim = (cfg.kv_lora + cfg.qk_rope) / 2;
    vg.num_attn_layers = cfg.loop_prelude +
                         cfg.loop_cycles * cfg.loop_layers + cfg.loop_coda;
    vg.num_moe_layers = static_cast<int>(cfg.moe_layers.size());
    vg.experts_per_layer = cfg.experts;
    vg.context_length = cfg.context;
    return EstimateVram(inv, policy, vg);
}

}  // namespace

LoopConfig ParseLoopConfig(const std::string &input_dir)
{
    return ParseLoopConfigImpl(input_dir, true);
}

arrow::Status ConvertGlmLoopModel(const std::string &input_path,
                                  const fs::path &output_root)
{
    LoopConfig cfg = ParseLoopConfig(input_path);
    if (!cfg.error.empty())
        return arrow::Status::Invalid("GLM-5.4 config error: ", cfg.error);

    auto model = lsxcommon::scan_directory(input_path);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards in ", input_path);

    // Index the inventory once. Unknown names are hard errors; the MTP block
    // and the vision tower are counted ballast, never applied.
    absl::flat_hash_map<std::string, SrcRef> by_name;
    int visual = 0;
    int mtp = 0;
    for (const auto &shard : model.shards) {
        for (const auto &t : shard.tensors) {
            by_name[t.name] = {&shard, &t};
            ParsedLoopTensor p = ClassifyGlmLoopTensor(t.name);
            if (p.kind == LoopTensorKind::ScaleCompanion) continue;
            if (p.layer >= cfg.layers && p.layer >= 0)
                p.kind = LoopTensorKind::Mtp;
            if (p.kind == LoopTensorKind::Visual) {
                ++visual;
                continue;
            }
            if (p.kind == LoopTensorKind::Mtp) {
                ++mtp;
                continue;
            }
            if (p.kind == LoopTensorKind::Unknown)
                return arrow::Status::Invalid(
                    "unrecognized tensor in GLM-5.4 checkpoint: ", t.name);
        }
    }
    ARROW_RETURN_NOT_OK(
        lsxcommon::integrity::VerifyTensorDescriptors(input_path, model));

    const fs::path pinned = output_root / "pinned";
    std::error_code ec;
    fs::create_directories(pinned, ec);

    // Tokenizer before the first weight write, same rule as the other
    // converters: a missing tokenizer must not leave a half-published tree.
    if (fs::exists(fs::path(input_path) / "tokenizer.json")) {
        TokenizerSpecialPolicy policy;
        policy.pretokenizer = 6;
        ARROW_RETURN_NOT_OK(integrity::PrepareTokenizerBeforeWrite(
            input_path, pinned,
            integrity::TokenizerSpecialIds{.bos_required = false,
                                           .eos_required = true},
            policy));
    } else if (!SyntheticGeometryAllowed()) {
        return arrow::Status::Invalid("tokenizer.json not found in ",
                                      input_path);
    }

    auto find = [&](const std::string &name) -> SrcRef {
        auto it = by_name.find(name);
        return it == by_name.end() ? SrcRef{} : it->second;
    };
    auto scales_for = [&](const TensorInfo &info) {
        const std::string base = info.name;
        const std::string sn =
            base.substr(0, base.size() - std::strlen(".weight")) +
            ".weight_scale_inv";
        SrcRef sr = find(sn);
        return std::make_pair(Read(input_path, sr),
                              sr.info ? sr.info->shape
                                      : std::vector<int64_t>{});
    };

    // ── Globals (raw) + loop damp gates ────────────────────────────────────
    {
        std::vector<TensorRecord> globals;
        for (const char *name : {"model.language_model.embed_tokens.weight",
                                 "lm_head.weight",
                                 "model.language_model.norm.weight"}) {
            SrcRef r = find(name);
            if (!r.info)
                return arrow::Status::Invalid("missing global tensor: ", name);
            auto data = Read(input_path, r);
            if (data.size() != static_cast<size_t>(r.info->byte_size()))
                return arrow::Status::IOError("short read: ", name);
            globals.push_back({name, r.info->dtype, r.info->shape,
                               std::move(data)});
        }
        for (int cycle = 0; cycle < cfg.loop_cycles; ++cycle) {
            for (const char *suffix : {"weight", "bias"}) {
                const std::string src = absl::StrCat(
                    "loop_region_gate_1_", cycle, ".", suffix);
                SrcRef r = find(src);
                if (!r.info)
                    return arrow::Status::Invalid("missing loop gate: ", src);
                auto data = Read(input_path, r);
                if (data.size() != static_cast<size_t>(r.info->byte_size()))
                    return arrow::Status::IOError("short read: ", src);
                globals.push_back(
                    {absl::StrCat("loop_damp_gates.", cycle, ".", suffix),
                     r.info->dtype, r.info->shape, std::move(data)});
            }
        }
        ARROW_RETURN_NOT_OK(lsxcommon::WriteBatch(
            PinnedSchema::MakeBatch(globals), pinned / "global.arrow"));
    }

    // ── Routed experts (base NVFP4 only; residual stays on resident weights)
    // Experts are independent files, so a small worker pool keeps the GPU
    // quantizer and the NVMe read/write pipeline busy at the same time. The
    // count is deliberately bounded: each worker owns its CUDA stream and a
    // few hundred MB of device scratch.
    constexpr int kExpertWorkers = 16;
    for (int layer : cfg.moe_layers) {
        const auto t0 = std::chrono::steady_clock::now();
        int written = 0;
        int skipped = 0;
        for (int base = 0; base < cfg.experts; base += kExpertWorkers) {
            std::vector<std::future<arrow::Status>> jobs;
            for (int e = base;
                 e < std::min(cfg.experts, base + kExpertWorkers); ++e) {
                const fs::path dst =
                    lsxcommon::ExpertArrowPath(output_root, layer, e);
                std::error_code fec;
                if (fs::exists(dst, fec) && fs::file_size(dst, fec) > 0) {
                    ++skipped;
                    continue;
                }
                jobs.push_back(std::async(
                    std::launch::async,
                    [&, layer, e, dst]() -> arrow::Status {
                        PackedExpert pe;
                        pe.dtype = "NVFP4";
                        for (int proj = 1; proj <= 3; ++proj) {
                            const char *pn = proj == 1 ? "gate_proj"
                                                       : proj == 2 ? "down_proj"
                                                                   : "up_proj";
                            const std::string name = absl::StrCat(
                                "model.language_model.layers.", layer,
                                ".mlp.experts.", e, ".", pn, ".weight");
                            SrcRef r = find(name);
                            if (!r.info)
                                return arrow::Status::Invalid(
                                    "missing expert tensor: ", name);
                            auto data = Read(input_path, r);
                            if (data.size() !=
                                static_cast<size_t>(r.info->byte_size()))
                                return arrow::Status::IOError("short read: ",
                                                              name);
                            auto [sc, ssh] = scales_for(*r.info);
                            if (sc.empty())
                                return arrow::Status::Invalid(
                                    "missing scales for ", name);
                            DenseNvfp4Record rec;
                            rec.name = name;
                            rec.shape = r.info->shape;
                            rec.dtype = r.info->dtype;
                            if (!lsxcommon::QuantizeSlice(
                                    data.data(), r.info->numel(), r.info->dtype,
                                    sc.data(), r.info->shape, ssh, rec))
                                return arrow::Status::IOError(
                                    "expert quantize failed: ", name);
                            if (proj == 1) {
                                pe.w1_packed = std::move(rec.packed);
                                pe.w1_scales = std::move(rec.scales);
                                pe.w1_shape = rec.shape;
                                pe.w1_global_scale = rec.global_scale;
                            } else if (proj == 2) {
                                pe.w2_packed = std::move(rec.packed);
                                pe.w2_scales = std::move(rec.scales);
                                pe.w2_shape = rec.shape;
                                pe.w2_global_scale = rec.global_scale;
                            } else {
                                pe.w3_packed = std::move(rec.packed);
                                pe.w3_scales = std::move(rec.scales);
                                pe.w3_shape = rec.shape;
                                pe.w3_global_scale = rec.global_scale;
                            }
                        }
                        return lsxcommon::WriteExpertArrow(dst, pe);
                    }));
            }
            for (auto &job : jobs) {
                arrow::Status st = job.get();
                if (!st.ok())
                    return arrow::Status::IOError(
                        "GLM-5.4 expert write failed: ", st.ToString());
                ++written;
            }
        }
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        lsxcommon::log::info(absl::StrCat(
            "[glm-5.4] experts layer ", layer, " written=", written,
            " resumed=", skipped, " in ", ms, " ms"));
    }

    // ── Per-layer raw + resident NVFP4 planes ──────────────────────────────
    for (int layer = 0; layer < cfg.layers; ++layer) {
        const std::string resume_name = absl::StrCat("layer_", layer);
        std::error_code rec;
        const bool layer_done =
            fs::exists(pinned / (resume_name + ".arrow"), rec) &&
            fs::file_size(pinned / (resume_name + ".arrow"), rec) > 0 &&
            fs::exists(pinned / (resume_name + "_nvfp4.arrow"), rec) &&
            fs::file_size(pinned / (resume_name + "_nvfp4.arrow"), rec) > 0;
        if (layer_done) {
            lsxcommon::log::info(absl::StrCat("[glm-5.4] layer ", layer,
                                              " already present; skipped"));
            continue;
        }
        std::vector<TensorRecord> raw;
        std::vector<DenseNvfp4Record> nv;
        for (const auto &shard : model.shards) {
            for (const auto &t : shard.tensors) {
                ParsedLoopTensor p = ClassifyGlmLoopTensor(t.name);
                if (p.layer != layer) continue;
                if (p.kind == LoopTensorKind::ScaleCompanion ||
                    p.kind == LoopTensorKind::RoutedExpert ||
                    p.kind == LoopTensorKind::Visual ||
                    p.kind == LoopTensorKind::Mtp ||
                    p.kind == LoopTensorKind::LoopGate)
                    continue;
                if (t.name == "model.language_model.embed_tokens.weight" ||
                    t.name == "lm_head.weight" ||
                    t.name == "model.language_model.norm.weight")
                    continue;
                auto data = Read(input_path, {&shard, &t});
                if (data.size() != static_cast<size_t>(t.byte_size()))
                    return arrow::Status::IOError("short read: ", t.name);

                // kv_b is rewritten as the absorbed Wk^T/Wv pair below.
                if (p.kind == LoopTensorKind::Attention &&
                    p.base == "self_attn.kv_b_proj.weight")
                    continue;

                const bool attn_linear =
                    p.base == "self_attn.q_a_proj.weight" ||
                    p.base == "self_attn.q_b_proj.weight" ||
                    p.base == "self_attn.kv_a_proj_with_mqa.weight" ||
                    p.base == "self_attn.o_proj.weight";
                const bool indexer_linear =
                    p.base == "self_attn.indexer.wq_b.weight" ||
                    p.base == "self_attn.indexer.wk.weight";
                const bool quant =
                    EndsWith(t.name, ".weight") &&
                    ((p.kind == LoopTensorKind::Attention && attn_linear) ||
                     p.kind == LoopTensorKind::DenseMlp ||
                     p.kind == LoopTensorKind::SharedExpert ||
                     (p.kind == LoopTensorKind::Indexer && indexer_linear));
                if (quant) {
                    auto [sc, ssh] = scales_for(t);
                    const bool residual = true;
                    ARROW_RETURN_NOT_OK(QuantizeMxfp8Record(
                        data, t, sc, ssh, t.name, residual, nv));
                    continue;
                }
                raw.push_back({t.name, t.dtype, t.shape, std::move(data)});
            }
        }

        // Derived absorbed-MLA planes from kv_b.
        {
            const std::string name = absl::StrCat(
                "model.language_model.layers.", layer,
                ".self_attn.kv_b_proj.weight");
            SrcRef r = find(name);
            if (!r.info)
                return arrow::Status::Invalid("missing kv_b tensor: ", name);
            auto data = Read(input_path, r);
            auto [sc, ssh] = scales_for(*r.info);
            ARROW_RETURN_NOT_OK(QuantizeKvSplit(
                data, *r.info, sc, ssh, cfg.heads, cfg.qk_nope, cfg.v_head,
                cfg.kv_lora, nv));
        }

        const std::string lname = absl::StrCat("layer_", layer);
        ARROW_RETURN_NOT_OK(lsxcommon::WriteBatch(
            PinnedSchema::MakeBatch(raw), pinned / (lname + ".arrow")));
        ARROW_RETURN_NOT_OK(lsxcommon::WriteBatch(
            DenseNvfp4Schema::MakeBatch(nv), pinned / (lname + "_nvfp4.arrow")));
        lsxcommon::log::info(absl::StrCat("[glm-5.4] layer ", layer,
                                          " written (", nv.size(),
                                          " nvfp4 records)"));
    }

    // ── model.index.json ───────────────────────────────────────────────────
    const VramProfile vram = EstimateLoopVram(model, cfg);
    std::ofstream f(output_root / "model.index.json", std::ios::binary);
    if (!f)
        return arrow::Status::IOError("cannot write model.index.json");
    auto list = [](const std::vector<int> &v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) s += ", ";
            s += std::to_string(v[i]);
        }
        return s + "]";
    };
    f << "{\n"
      << "  \"layout\": " << lsxcommon::kIndexLayout << ",\n"
      << "  \"model\": \"GLM-5.4\",\n"
      << "  \"model_type\": \"glm-5.4\",\n"
      << "  \"family\": \"glm\",\n"
      << "  \"hidden_size\": " << cfg.hidden << ",\n"
      << "  \"num_layers\": " << cfg.layers << ",\n"
      << "  \"effective_layers\": "
      << cfg.loop_prelude + cfg.loop_cycles * cfg.loop_layers + cfg.loop_coda
      << ",\n"
      << "  \"num_attention_heads\": " << cfg.heads << ",\n"
      << "  \"q_lora_rank\": " << cfg.q_lora << ",\n"
      << "  \"kv_lora_rank\": " << cfg.kv_lora << ",\n"
      << "  \"qk_nope_head_dim\": " << cfg.qk_nope << ",\n"
      << "  \"qk_rope_head_dim\": " << cfg.qk_rope << ",\n"
      << "  \"v_head_dim\": " << cfg.v_head << ",\n"
      << "  \"intermediate_size\": " << cfg.dense_inter << ",\n"
      << "  \"moe_intermediate_size\": " << cfg.moe_inter << ",\n"
      << "  \"first_k_dense_replace\": " << cfg.first_dense << ",\n"
      << "  \"index_n_heads\": " << cfg.index_heads << ",\n"
      << "  \"index_head_dim\": " << cfg.index_dim << ",\n"
      << "  \"index_topk\": " << cfg.index_topk << ",\n"
      << "  \"vocab_size\": " << cfg.vocab << ",\n"
      << "  \"max_position_embeddings\": " << cfg.context << ",\n"
      << "  \"rms_norm_eps\": " << cfg.rms_eps << ",\n"
      << "  \"routed_scaling_factor\": " << cfg.routed_scaling << ",\n"
      << "  \"num_experts\": " << cfg.experts << ",\n"
      << "  \"num_experts_per_tok\": " << cfg.top_k << ",\n"
      << "  \"n_shared_experts\": " << cfg.shared_experts << ",\n"
      << "  \"experts_per_layer\": " << cfg.experts << ",\n"
      << "  \"total_experts\": "
      << static_cast<int64_t>(cfg.moe_layers.size()) * cfg.experts << ",\n"
      << "  \"dense_layers\": " << list(cfg.dense_layers) << ",\n"
      << "  \"moe_layers\": " << list(cfg.moe_layers) << ",\n"
      << "  \"indexer_layers\": " << list(cfg.indexer_full) << ",\n"
      << "  \"loop_prelude_layers\": " << cfg.loop_prelude << ",\n"
      << "  \"loop_layers\": " << cfg.loop_layers << ",\n"
      << "  \"loop_cycles\": " << cfg.loop_cycles << ",\n"
      << "  \"loop_coda_layers\": " << cfg.loop_coda << ",\n"
      << "  \"loop_swa_window\": " << cfg.loop_swa << ",\n"
      << "  \"mtp_layer\": " << cfg.mtp_layer << ",\n"
      << "  \"skipped_visual_tensors\": " << visual << ",\n"
      << "  \"skipped_mtp_tensors\": " << mtp << ",\n"
      << "  \"residual\": true,\n"
      << "  \"residual_planes\": 1,\n"
      << "  \"eos_token_id\": [154820, 154827, 154829],\n"
      << "  \"tokenizer_kind\": 8,\n"
      << "  " << FormatVramJson(vram) << "\n"
      << "}\n";
    f.close();
    if (!f)
        return arrow::Status::IOError("failed writing model.index.json");
    lsxcommon::log::info(absl::StrCat(
        "[glm-5.4] conversion complete: ", cfg.layers, " physical / ",
        cfg.loop_prelude + cfg.loop_cycles * cfg.loop_layers + cfg.loop_coda,
        " effective layers, ", mtp, " MTP tensors skipped, ", visual,
        " visual tensors skipped"));
    return arrow::Status::OK();
}

arrow::Status RecomputeGlmLoopVram(const std::string &input_path,
                                   const fs::path &output_root)
{
    LoopConfig cfg = ParseLoopConfig(input_path);
    if (!cfg.error.empty())
        return arrow::Status::Invalid("GLM-5.4 config error: ", cfg.error);
    auto model = lsxcommon::scan_directory(input_path);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards in ", input_path);
    const fs::path idx = output_root / "model.index.json";
    std::ifstream f(idx, std::ios::binary);
    if (!f)
        return arrow::Status::IOError("cannot open ", idx.string());
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    f.close();
    const VramProfile vram = EstimateLoopVram(model, cfg);
    std::ofstream out(idx, std::ios::binary | std::ios::trunc);
    out << ReplaceVramBlock(json, vram);
    return out ? arrow::Status::OK()
               : arrow::Status::IOError("cannot write ", idx.string());
}

}  // namespace lsxcommon::glm_moe_loop
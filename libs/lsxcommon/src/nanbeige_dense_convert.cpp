#include "lsxcommon/nanbeige_dense_convert.h"

#include "lsxcommon/converter.h"
#include "lsxcommon/int8_quant.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include <simdjson.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <regex>
#include <sstream>

#include <absl/container/btree_map.h>
#include <absl/container/flat_hash_map.h>
#include <absl/strings/numbers.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

namespace lsxcommon {
namespace nanbeige {

namespace {

std::optional<ParsedTensor> match_layer(const std::string &name,
                                        const std::regex &re, TensorKind kind)
{
    std::smatch m;
    if (!std::regex_match(name, m, re)) return std::nullopt;
    ParsedTensor p;
    p.kind = kind;
    if (!absl::SimpleAtoi(m[1].str(), &p.layer)) return std::nullopt;
    return p;
}

std::string layer_regex(const std::string &suffix)
{
    return R"(model\.layers\.(\d+)\.)" + suffix;
}

std::regex &re_linear(const std::string &s)
{
    static absl::flat_hash_map<std::string, std::regex> cache;
    auto it = cache.find(s);
    if (it == cache.end())
        it = cache.emplace(s, std::regex(layer_regex(s))).first;
    return it->second;
}

std::vector<std::string> generate_expected_names(const NanbeigeTopology &top)
{
    std::vector<std::string> expected;
    expected.push_back("model.embed_tokens.weight");
    expected.push_back("lm_head.weight");
    expected.push_back("model.norm.weight");
    for (int l = 0; l < top.num_layers; ++l) {
        const std::string base = absl::StrCat("model.layers.", l, ".");
        expected.push_back(base + "input_layernorm.weight");
        expected.push_back(base + "post_attention_layernorm.weight");
        expected.push_back(base + "self_attn.q_proj.weight");
        expected.push_back(base + "self_attn.k_proj.weight");
        expected.push_back(base + "self_attn.v_proj.weight");
        expected.push_back(base + "self_attn.o_proj.weight");
        expected.push_back(base + "mlp.gate_proj.weight");
        expected.push_back(base + "mlp.up_proj.weight");
        expected.push_back(base + "mlp.down_proj.weight");
    }
    return expected;
}

void collect_present(const SafetensorsModel &model,
                     std::vector<std::string> &present_names,
                     absl::flat_hash_set<int> &present_layers)
{
    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            auto p = classify_nanbeige_tensor(t.name);
            if (p.kind == TensorKind::Unknown) continue;
            present_names.push_back(t.name);
            if (p.layer >= 0) present_layers.insert(p.layer);
        }
    }
}

void derive_actual_shapes(const SafetensorsModel &model, int &vocab,
                          int &hidden, int &intermediate, int &tensor_layers)
{
    int max_layer = -1;
    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            auto p = classify_nanbeige_tensor(t.name);
            if (p.kind == TensorKind::Unknown) continue;
            if (p.layer >= 0) max_layer = std::max(max_layer, p.layer);
            if (t.shape.size() < 2) continue;
            const int64_t r = t.shape[0];
            const int64_t c = t.shape[1];
            switch (p.kind) {
            case TensorKind::Embed:
            case TensorKind::LmHead:
                vocab = static_cast<int>(r);
                if (!hidden) hidden = static_cast<int>(c);
                break;
            case TensorKind::MlpDown:
                hidden = static_cast<int>(r);
                intermediate = static_cast<int>(c);
                break;
            default:
                break;
            }
        }
    }
    tensor_layers = max_layer + 1;
}

bool read_config(const std::string &path, NanbeigeTopology &t)
{
    std::ifstream cf(path);
    if (!cf) return false;
    std::string cj((std::istreambuf_iterator<char>(cf)),
                   std::istreambuf_iterator<char>());
    simdjson::ondemand::parser cp;
    simdjson::padded_string pad(cj.data(), cj.size());
    simdjson::ondemand::document cd;
    if (cp.iterate(pad).get(cd) != simdjson::SUCCESS) return false;

    auto get_i = [&](simdjson::ondemand::object &o, const char *k, int dflt) {
        int64_t v;
        if (o[k].get_int64().get(v) != simdjson::SUCCESS) return dflt;
        return static_cast<int>(v);
    };
    auto get_d = [&](simdjson::ondemand::object &o, const char *k, double dflt) {
        simdjson::ondemand::value x;
        if (o[k].get(x) != simdjson::SUCCESS) return dflt;
        if (auto d = x.get_double(); d.error() == simdjson::SUCCESS)
            return d.value();
        if (auto i = x.get_int64(); i.error() == simdjson::SUCCESS)
            return static_cast<double>(i.value());
        return dflt;
    };
    auto get_b = [&](simdjson::ondemand::object &o, const char *k, bool dflt) {
        bool v = dflt;
        const auto err = o[k].get_bool().get(v);
        (void)err;
        return v;
    };

    simdjson::ondemand::object root;
    if (cd.get_object().get(root) != simdjson::SUCCESS) return false;

    t.hidden_size = get_i(root, "hidden_size", t.hidden_size);
    t.intermediate_size = get_i(root, "intermediate_size", t.intermediate_size);
    t.vocab_size = get_i(root, "vocab_size", t.vocab_size);
    t.num_layers = get_i(root, "num_hidden_layers", t.num_layers);
    t.num_attention_heads =
        get_i(root, "num_attention_heads", t.num_attention_heads);
    t.num_key_value_heads =
        get_i(root, "num_key_value_heads", t.num_key_value_heads);
    t.head_dim = get_i(root, "head_dim", t.head_dim);
    if (t.head_dim == 0 && t.num_attention_heads > 0 && t.hidden_size > 0)
        t.head_dim = t.hidden_size / t.num_attention_heads;
    t.rms_norm_eps = get_d(root, "rms_norm_eps", t.rms_norm_eps);
    t.rope_theta = get_d(root, "rope_theta", t.rope_theta);
    t.max_position_embeddings = get_i(root, "max_position_embeddings",
                                      t.max_position_embeddings);
    t.skip_loop_final_norm =
        get_b(root, "skip_loop_final_norm", t.skip_loop_final_norm);
    t.num_loops = get_i(root, "num_loops", t.num_loops);
    // _get_num_loops: a non-empty loop_loss_weights array wins and adds one.
    if (auto arr = root["loop_loss_weights"].get_array();
        arr.error() == simdjson::SUCCESS) {
        int n = 0;
        for (auto v : arr.value()) {
            (void)v;
            ++n;
        }
        if (n > 0) t.num_loops = n + 1;
    }
    t.bos_id = get_i(root, "bos_token_id", t.bos_id);
    t.eos_id = get_i(root, "eos_token_id", t.eos_id);
    t.pad_id = get_i(root, "pad_token_id", t.pad_id);
    if (t.head_dim > 0)
        t.attention_scale = 1.0 / std::sqrt(static_cast<double>(t.head_dim));
    return true;
}

} // namespace

ParsedTensor classify_nanbeige_tensor(const std::string &name)
{
    using K = TensorKind;
    if (name == "model.embed_tokens.weight") return {K::Embed, -1};
    if (name == "lm_head.weight") return {K::LmHead, -1};
    if (name == "model.norm.weight") return {K::FinalNorm, -1};

    auto P = [&](K kind, const std::string &suffix) -> std::optional<ParsedTensor> {
        return match_layer(name, re_linear(suffix), kind);
    };
    if (auto p = P(K::AttnQ, R"(self_attn\.q_proj\.weight$)")) return *p;
    if (auto p = P(K::AttnK, R"(self_attn\.k_proj\.weight$)")) return *p;
    if (auto p = P(K::AttnV, R"(self_attn\.v_proj\.weight$)")) return *p;
    if (auto p = P(K::AttnO, R"(self_attn\.o_proj\.weight$)")) return *p;
    if (auto p = P(K::MlpGate, R"(mlp\.gate_proj\.weight$)")) return *p;
    if (auto p = P(K::MlpUp, R"(mlp\.up_proj\.weight$)")) return *p;
    if (auto p = P(K::MlpDown, R"(mlp\.down_proj\.weight$)")) return *p;
    if (auto p = P(K::InputNorm, R"(input_layernorm\.weight$)")) return *p;
    if (auto p = P(K::PostNorm, R"(post_attention_layernorm\.weight$)")) return *p;
    return {K::Unknown, -1};
}

bool nanbeige_tensor_is_quantized(TensorKind kind)
{
    switch (kind) {
    case TensorKind::AttnQ:
    case TensorKind::AttnK:
    case TensorKind::AttnV:
    case TensorKind::AttnO:
    case TensorKind::MlpGate:
    case TensorKind::MlpUp:
    case TensorKind::MlpDown:
        return true;
    default:
        return false;
    }
}

NanbeigeTopology load_nanbeige_topology(const std::string &index_path)
{
    NanbeigeTopology top;
    std::ifstream f(index_path);
    if (!f) return top;
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    if (json.empty()) return top;

    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json.data(), json.size());
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS) {
        top.error_msg = "model.index.json parse failed";
        return top;
    }
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) {
        top.error_msg = "model.index.json root is not an object";
        return top;
    }

    auto get_int = [&](const char *k, int dflt) {
        int64_t v;
        simdjson::ondemand::value x;
        if (root[k].get(x) != simdjson::SUCCESS ||
            x.get_int64().get(v) != simdjson::SUCCESS)
            return dflt;
        return static_cast<int>(v);
    };
    auto get_dbl = [&](const char *k, double dflt) {
        simdjson::ondemand::value x;
        if (root[k].get(x) != simdjson::SUCCESS) return dflt;
        if (auto d = x.get_double(); d.error() == simdjson::SUCCESS)
            return d.value();
        if (auto i = x.get_int64(); i.error() == simdjson::SUCCESS)
            return static_cast<double>(i.value());
        return dflt;
    };
    auto get_str = [&](const char *k) {
        std::string_view v;
        if (root[k].get_string().get(v) != simdjson::SUCCESS) return std::string();
        return std::string(v);
    };

    top.layout = get_int("layout", 0);
    top.model = get_str("model");
    top.num_layers = get_int("num_layers", 0);
    top.num_loops = get_int("num_loops", 0);
    top.skip_loop_final_norm = false;
    if (simdjson::ondemand::value v; root["skip_loop_final_norm"].get(v) ==
                                         simdjson::SUCCESS) {
        const auto err = v.get_bool().get(top.skip_loop_final_norm);
        (void)err;
    }
    top.hidden_size = get_int("hidden_size", 0);
    top.intermediate_size = get_int("intermediate_size", 0);
    top.vocab_size = get_int("vocab_size", 0);
    top.num_attention_heads = get_int("num_attention_heads", 0);
    top.num_key_value_heads = get_int("num_key_value_heads", 0);
    top.head_dim = get_int("head_dim", 0);
    top.max_position_embeddings = get_int("max_position_embeddings", 0);
    top.rms_norm_eps = get_dbl("rms_norm_eps", 1e-5);
    top.rope_theta = get_dbl("rope_theta", 120000000.0);
    top.attention_scale = get_dbl("attention_scale", 0.08838834764831845);
    top.bos_id = get_int("bos_id", -1);
    top.eos_id = get_int("eos_id", -1);
    top.pad_id = get_int("pad_id", -1);
    top.total_pinned_tensors = get_int("total_pinned_tensors", 0);
    top.codec_profile = get_str("codec_profile");

    std::string verr;
    if (!ParseVramBlock(json, top.vram, verr)) {
        NanbeigeTopology failed;
        failed.error_msg = verr;
        return failed;
    }
    return top;
}

arrow::Status WriteNanbeigeModelIndex(const std::string &output_root,
                                      const NanbeigeTopology &top)
{
    namespace fs = std::filesystem;
    auto dir = fs::path(output_root);
    auto st = fs::create_directories(dir);
    if (!st && !fs::exists(dir))
        return arrow::Status::IOError("cannot create ", dir.string());

    std::ostringstream j;
    j << "{\n"
      << "  \"layout\": 2,\n"
      << "  \"model\": \"Nanbeige4.3-3B\",\n"
      << "  \"edges\": \"fp16\",\n"
      << "  \"codec_profile\": \"" << top.codec_profile << "\",\n"
      << "  \"num_layers\": " << top.num_layers << ",\n"
      << "  \"num_loops\": " << top.num_loops << ",\n"
      << "  \"skip_loop_final_norm\": "
      << (top.skip_loop_final_norm ? "true" : "false") << ",\n"
      << "  \"hidden_size\": " << top.hidden_size << ",\n"
      << "  \"intermediate_size\": " << top.intermediate_size << ",\n"
      << "  \"vocab_size\": " << top.vocab_size << ",\n"
      << "  \"num_attention_heads\": " << top.num_attention_heads << ",\n"
      << "  \"num_key_value_heads\": " << top.num_key_value_heads << ",\n"
      << "  \"head_dim\": " << top.head_dim << ",\n"
      << "  \"max_position_embeddings\": " << top.max_position_embeddings
      << ",\n  \"rms_norm_eps\": " << top.rms_norm_eps
      << ",\n  \"rope_theta\": " << top.rope_theta
      << ",\n  \"attention_scale\": " << top.attention_scale
      << ",\n  \"bos_id\": " << top.bos_id
      << ",\n  \"eos_id\": " << top.eos_id
      << ",\n  \"pad_id\": " << top.pad_id
      << ",\n  \"total_pinned_tensors\": " << top.total_pinned_tensors
      << ",\n" << FormatVramJson(top.vram)
      << "\n}";

    std::ofstream out(dir / "model.index.json");
    out << j.str();
    return out ? arrow::Status::OK()
               : arrow::Status::IOError("cannot write model.index.json");
}

arrow::Status BuildNanbeigeTokenizer(const std::string &input_dir,
                                     const std::filesystem::path &pinned_dir)
{
    namespace fs = std::filesystem;
    // The checkpoint's added tokens live in tokenizer_config.json
    // added_tokens_decoder (ids above the SentencePiece table).
    std::vector<TokenizerExtraToken> extras;
    const fs::path tcfg = fs::path(input_dir) / "tokenizer_config.json";
    if (fs::exists(tcfg)) {
        std::ifstream cf(tcfg);
        std::string cj((std::istreambuf_iterator<char>(cf)),
                       std::istreambuf_iterator<char>());
        simdjson::ondemand::parser cparser;
        simdjson::padded_string cpad(cj.data(), cj.size());
        simdjson::ondemand::document cdoc;
        if (cparser.iterate(cpad).get(cdoc) != simdjson::SUCCESS)
            return arrow::Status::Invalid("tokenizer_config.json parse failed");
        simdjson::ondemand::object croot;
        if (cdoc.get_object().get(croot) != simdjson::SUCCESS)
            return arrow::Status::Invalid(
                "tokenizer_config.json root is not an object");
        simdjson::ondemand::object atd;
        if (croot["added_tokens_decoder"].get_object().get(atd) ==
            simdjson::SUCCESS) {
            for (simdjson::ondemand::field field : atd) {
                std::string_view key_sv;
                int64_t id = -1;
                if (field.unescaped_key().get(key_sv) == simdjson::SUCCESS)
                    (void)absl::SimpleAtoi(std::string(key_sv), &id);
                simdjson::ondemand::object obj;
                if (field.value().get_object().get(obj) != simdjson::SUCCESS)
                    continue;
                std::string_view content;
                if (obj["content"].get_string().get(content) !=
                    simdjson::SUCCESS)
                    continue;
                bool special = false;
                const auto serr = obj["special"].get_bool().get(special);
                (void)serr;
                if (id < 0) continue;
                extras.push_back(TokenizerExtraToken{
                    std::string(content), static_cast<int32_t>(id), special});
            }
        }
    }

    SpSpecialTokens sp;
    sp.bos = "<|im_start|>";
    sp.eos = "<|im_end|>";
    sp.pad = "<unk>";
    sp.unk = "<unk>";
    sp.extra_tokens = std::move(extras);
    // Chat frames always start with an added marker, so a per-run dummy prefix
    // would prepend a spurious U+2581 to the text after it. The checkpoint's
    // fast tokenizer matches the same rendered text with no dummy prefix.
    sp.add_dummy_prefix_override = 0;
    return integrity::PrepareTokenizerBeforeWrite(
        input_dir, pinned_dir,
        integrity::TokenizerSpecialIds{.bos_required = true,
                                       .eos_required = true,
                                       .pad_required = true},
        {}, sp, integrity::TokenizerSource::kSentencePiece);
}

arrow::Status ConvertNanbeigeModel(const std::string &input_path,
                                   const std::string &output_root,
                                   CodecProfile profile)
{
    namespace fs = std::filesystem;
    if (profile != CodecProfile::kInt8W8A16)
        return arrow::Status::Invalid(
            "Nanbeige conversion: only int8-w8a16 is implemented, got ",
            CodecProfileName(profile));
    lsxcommon::log::info(
        "nanbeige conversion: codec profile 'int8-w8a16' (INT8 per-channel)");

    auto model = lsxcommon::scan_directory(input_path);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards found in ",
                                      input_path);

    int max_layer = -1;
    for (auto &shard : model.shards)
        for (auto &t : shard.tensors) {
            auto p = classify_nanbeige_tensor(t.name);
            if (p.kind == TensorKind::Unknown)
                return arrow::Status::Invalid("unclassified tensor in source: ",
                                              t.name);
            if (p.layer >= 0) max_layer = std::max(max_layer, p.layer);
        }
    if (max_layer < 0)
        return arrow::Status::Invalid("no recognized layer tensors in ",
                                      input_path);

    const auto cfg_path = fs::path(input_path) / "config.json";
    if (!fs::exists(cfg_path))
        return arrow::Status::Invalid("config.json not found in ", input_path);
    NanbeigeTopology top;
    if (!read_config(cfg_path.string(), top))
        return arrow::Status::Invalid("failed to parse ", cfg_path.string());

    const int cfg_num_layers = top.num_layers;
    top.num_layers = max_layer + 1;
    top.model = "Nanbeige4.3-3B";
    top.codec_profile = "int8-w8a16";

    ARROW_RETURN_NOT_OK(integrity::VerifyTensorDescriptors(input_path, model));

    auto expected = generate_expected_names(top);
    std::vector<std::string> present_names;
    absl::flat_hash_set<int> present_layers;
    collect_present(model, present_names, present_layers);
    ARROW_RETURN_NOT_OK(
        integrity::CheckTensorCoverage(expected, present_names, "nanbeige"));
    ARROW_RETURN_NOT_OK(
        integrity::CheckLayerContiguity(top.num_layers, present_layers));

    int tensor_vocab = 0, tensor_hidden = 0, tensor_intermediate = 0,
        tensor_layers = 0;
    derive_actual_shapes(model, tensor_vocab, tensor_hidden,
                         tensor_intermediate, tensor_layers);
    ARROW_RETURN_NOT_OK(integrity::CheckGeometryFields({
        {"num_layers", {cfg_num_layers, tensor_layers}},
        {"hidden_size", {top.hidden_size, tensor_hidden}},
        {"vocab_size", {top.vocab_size, tensor_vocab}},
        {"intermediate_size", {top.intermediate_size, tensor_intermediate}},
    }));

    const auto pinned_dir = fs::path(output_root) / "pinned";
    ARROW_RETURN_NOT_OK(BuildNanbeigeTokenizer(input_path, pinned_dir));
    if (!fs::exists(pinned_dir)) {
        std::error_code ec;
        fs::create_directories(pinned_dir, ec);
        if (ec)
            return arrow::Status::IOError(pinned_dir.string(), ": ",
                                          ec.message());
    }

    absl::btree_map<int, std::vector<TensorRecord>> raw_by_layer;
    std::vector<TensorRecord> global_raw;
    int64_t total_pinned = 0;

    for (auto &shard : model.shards) {
        for (auto &t : shard.tensors) {
            auto p = classify_nanbeige_tensor(t.name);
            auto data = ReadTensorData(input_path, shard, t);
            if (data.empty())
                return arrow::Status::IOError("failed to read tensor data: ",
                                              t.name);

            if (p.kind == TensorKind::Embed || p.kind == TensorKind::LmHead ||
                p.kind == TensorKind::FinalNorm) {
                TensorRecord r;
                r.name = t.name;
                r.dtype = t.dtype;
                r.shape = t.shape;
                r.data = std::move(data);
                global_raw.push_back(std::move(r));
                ++total_pinned;
                continue;
            }
            const int layer = p.layer;
            if (nanbeige_tensor_is_quantized(p.kind)) {
                TensorRecord r;
                r.name = t.name;
                r.dtype = "I8";
                r.shape = t.shape;
                std::vector<uint8_t> scale_bytes;
                if (!int8q::QuantizeWeightToPlane(
                        data.data(), t.numel(), t.dtype, t.shape, r.data,
                        scale_bytes))
                    return arrow::Status::IOError(
                        "int8 quantisation failed for ", t.name);
                TensorRecord srec;
                srec.name = t.name + ".scale";
                srec.dtype = "F32";
                srec.shape = {t.shape[0]};
                srec.data = std::move(scale_bytes);
                raw_by_layer[layer].push_back(std::move(r));
                raw_by_layer[layer].push_back(std::move(srec));
            } else {
                TensorRecord r;
                r.name = t.name;
                r.dtype = t.dtype;
                r.shape = t.shape;
                r.data = std::move(data);
                raw_by_layer[layer].push_back(std::move(r));
            }
            ++total_pinned;
        }
    }

    if (!global_raw.empty()) {
        auto batch = PinnedSchema::MakeBatch(global_raw);
        if (!batch.ok()) return batch.status();
        ARROW_RETURN_NOT_OK(
            WriteRecordBatchToFile(*batch, pinned_dir / "global.arrow"));
    }
    for (auto &[layer, recs] : raw_by_layer) {
        auto batch = PinnedSchema::MakeBatch(recs);
        if (!batch.ok()) return batch.status();
        auto fname = absl::StrCat("layer_", layer, ".arrow");
        ARROW_RETURN_NOT_OK(WriteRecordBatchToFile(*batch, pinned_dir / fname));
    }

    top.total_pinned_tensors = static_cast<int>(total_pinned);

    {
        VramGeometry vg;
        vg.hidden_dim = top.hidden_size;
        vg.kv_dim = top.head_dim * top.num_key_value_heads;
        // One KV cache slot per (physical layer, loop) = 44 slots.
        vg.num_attn_layers = top.num_layers * top.num_loops;
        vg.context_length = ReadContextLength(cfg_path.string());

        std::vector<VramTensorInfo> vram_inventory;
        for (const auto &shard : model.shards)
            for (const auto &t : shard.tensors) {
                VramTensorInfo info;
                info.name = t.name;
                info.numel = t.numel();
                info.raw_bytes = t.byte_size();
                if (t.shape.size() == 2) info.rows = t.shape[0];
                vram_inventory.push_back(std::move(info));
            }
        VramTensorPolicy policy;
        policy.is_int8 = +[](const std::string &n) {
            return nanbeige_tensor_is_quantized(
                classify_nanbeige_tensor(n).kind);
        };
        top.vram = EstimateVram(vram_inventory, policy, vg);
        lsxcommon::log::info(absl::StrFormat(
            "VRAM profile: min=%s optimal=%s max=%s (ctx=%d)",
            lsxcommon::FormatBytesHuman(top.vram.min_bytes),
            lsxcommon::FormatBytesHuman(top.vram.optimal_bytes),
            lsxcommon::FormatBytesHuman(top.vram.max_bytes),
            top.vram.context_tokens));
    }

    return WriteNanbeigeModelIndex(output_root, top);
}

arrow::Status RecomputeNanbeigeVram(const std::string &input_path,
                                    const std::string &output_root)
{
    namespace fs = std::filesystem;
    const auto idx = fs::path(output_root) / "model.index.json";
    std::ifstream f(idx);
    if (!f) return arrow::Status::IOError("cannot open ", idx.string());
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());

    auto model = lsxcommon::scan_directory(input_path);
    if (model.shards.empty())
        return arrow::Status::Invalid("no safetensors shards found in ",
                                      input_path);
    NanbeigeTopology top;
    const auto cfg_path = fs::path(input_path) / "config.json";
    if (fs::exists(cfg_path)) read_config(cfg_path.string(), top);

    VramGeometry vg;
    vg.hidden_dim = top.hidden_size;
    vg.kv_dim = top.head_dim * top.num_key_value_heads;
    vg.num_attn_layers = top.num_layers * top.num_loops;
    vg.context_length = ReadContextLength(cfg_path.string());
    std::vector<VramTensorInfo> inventory;
    for (const auto &shard : model.shards)
        for (const auto &t : shard.tensors) {
            VramTensorInfo info;
            info.name = t.name;
            info.numel = t.numel();
            info.raw_bytes = t.byte_size();
            if (t.shape.size() == 2) info.rows = t.shape[0];
            inventory.push_back(std::move(info));
        }
    VramTensorPolicy policy;
    policy.is_int8 = +[](const std::string &n) {
        return nanbeige_tensor_is_quantized(classify_nanbeige_tensor(n).kind);
    };
    const VramProfile profile = EstimateVram(inventory, policy, vg);
    std::ofstream out(idx, std::ios::trunc);
    if (!out) return arrow::Status::IOError("cannot write ", idx.string());
    out << ReplaceVramBlock(json, profile);
    return arrow::Status::OK();
}

} // namespace nanbeige
} // namespace lsxcommon

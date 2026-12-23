#include "lsxcommon/zonos_moe_convert.h"

#include "lsxcommon/converter.h"
#include "lsxcommon/log.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"

#include <simdjson.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace lsxcommon::zonos {
namespace {

namespace fs = std::filesystem;
using lsxcommon::DenseNvfp4Record;
using lsxcommon::PackedExpert;
using lsxcommon::TensorRecord;

constexpr int kExpertGateUpHalves = 0;
constexpr int kExpertGateUpInterleaved = 1;
constexpr int kExpertUpDownInterleaved = 2;

// The task checkpoint stores experts as `gate_up_proj_*`. The vendor's HF
// mapping produces [gate; up] halves, which is the default here. The other
// two orders are kept for the source-oracle cross-check.
constexpr int kExpertRowOrder = kExpertGateUpHalves;

float Bf16ToFloat(uint16_t u)
{
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t FloatToBf16(float v)
{
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7f800000U) == 0x7f800000U) return static_cast<uint16_t>(u >> 16);
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<uint16_t>(u >> 16);
}

std::vector<uint8_t> Bf16ToF32Bytes(const std::vector<uint8_t> &in)
{
    std::vector<uint8_t> out((in.size() / 2) * 4);
    for (size_t i = 0; i < in.size() / 2; ++i) {
        const uint16_t u = static_cast<uint16_t>(in[2 * i]) |
                           (static_cast<uint16_t>(in[2 * i + 1]) << 8);
        const float f = Bf16ToFloat(u);
        std::memcpy(out.data() + i * 4, &f, sizeof(f));
    }
    return out;
}

std::vector<uint8_t> F32Bytes(const std::vector<float> &v)
{
    std::vector<uint8_t> out(v.size() * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::vector<float> ReadF32Vector(const std::vector<uint8_t> &bytes)
{
    std::vector<float> out(bytes.size() / sizeof(float));
    std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
    return out;
}

int64_t JsonInt(simdjson::dom::object obj, const char *key, int64_t fallback)
{
    int64_t v = fallback;
    if (obj[key].get_int64().get(v) == simdjson::SUCCESS) return v;
    return fallback;
}

double JsonDouble(simdjson::dom::object obj, const char *key, double fallback)
{
    double v = fallback;
    if (obj[key].get_double().get(v) == simdjson::SUCCESS) return v;
    return fallback;
}

std::string JsonString(simdjson::dom::object obj, const char *key)
{
    std::string_view v;
    if (obj[key].get_string().get(v) == simdjson::SUCCESS)
        return std::string(v);
    return {};
}

struct SourceShard {
    fs::path dir;
    lsxcommon::SafetensorsModel::Shard shard;
    std::map<std::string, const lsxcommon::TensorInfo *> by_name;
    std::set<std::string> consumed;

    bool Open(const fs::path &path, std::string &error)
    {
        dir = path.parent_path();
        shard = lsxcommon::read_safetensors_file(path.string());
        if (shard.tensors.empty()) {
            error = "no tensors in " + path.string();
            return false;
        }
        for (const auto &t : shard.tensors) by_name[t.name] = &t;
        return true;
    }

    const lsxcommon::TensorInfo *Find(const std::string &name) const
    {
        auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : it->second;
    }

    std::vector<uint8_t> Read(const std::string &name, std::string &error)
    {
        const auto *info = Find(name);
        if (!info) {
            error = "missing tensor " + name;
            return {};
        }
        auto r = lsxcommon::ReadTensorDataChecked(
            dir, shard, *info);
        if (!r.ok()) {
            error = r.detail;
            return {};
        }
        consumed.insert(name);
        return std::move(r.bytes);
    }
};

std::vector<uint8_t> SliceRows(const std::vector<uint8_t> &src, int rows,
                               int row_bytes, const std::vector<int> &indices)
{
    (void)rows;
    std::vector<uint8_t> out(static_cast<size_t>(indices.size()) * row_bytes);
    for (size_t i = 0; i < indices.size(); ++i) {
        std::memcpy(out.data() + i * row_bytes,
                    src.data() + static_cast<size_t>(indices[i]) * row_bytes,
                    row_bytes);
    }
    return out;
}

std::vector<int> RowIndices(int half, int rows, int order, bool gate)
{
    std::vector<int> out;
    out.reserve(rows);
    if (order == kExpertGateUpHalves) {
        const int base = gate ? 0 : half;
        for (int i = 0; i < half; ++i) out.push_back(base + i);
    } else if (order == kExpertGateUpInterleaved) {
        const int start = gate ? 0 : 1;
        for (int i = 0; i < half; ++i) out.push_back(2 * i + start);
    } else {
        const int start = gate ? 1 : 0;
        for (int i = 0; i < half; ++i) out.push_back(2 * i + start);
    }
    return out;
}

arrow::Status WriteRaw(const fs::path &path,
                       const std::vector<TensorRecord> &records)
{
    auto batch = lsxcommon::PinnedSchema::MakeBatch(records);
    if (!batch.ok()) return batch.status();
    return lsxcommon::WriteRecordBatchToFile(*batch, path);
}

arrow::Status WriteNvfp4(const fs::path &path,
                         const std::vector<DenseNvfp4Record> &records)
{
    auto batch = lsxcommon::DenseNvfp4Schema::MakeBatch(records);
    if (!batch.ok()) return batch.status();
    return lsxcommon::WriteRecordBatchToFile(*batch, path);
}

DenseNvfp4Record QuantizeBf16(const std::string &name,
                              const std::vector<uint8_t> &bf16, int rows,
                              int cols)
{
    DenseNvfp4Record rec;
    rec.name = name;
    rec.shape = {rows, cols};
    rec.dtype = "BF16";
    if (!lsxcommon::QuantizeSliceBf16(bf16.data(),
                                      static_cast<int64_t>(rows) * cols,
                                      rec)) {
        rec.packed.clear();
        rec.scales.clear();
    }
    return rec;
}

std::vector<uint8_t> ConcatRows(const std::vector<std::vector<uint8_t>> &parts,
                                int row_bytes)
{
    size_t total = 0;
    for (const auto &p : parts) total += p.size();
    std::vector<uint8_t> out;
    out.reserve(total);
    for (const auto &p : parts) out.insert(out.end(), p.begin(), p.end());
    (void)row_bytes;
    return out;
}

std::vector<uint8_t> RepeatRow(const std::vector<uint8_t> &row, int times)
{
    std::vector<uint8_t> out;
    out.reserve(row.size() * times);
    for (int i = 0; i < times; ++i) out.insert(out.end(), row.begin(), row.end());
    return out;
}

// ZONOS stores RoPE as interleaved pairs (d0,d1),(d2,d3),... while the
// neutral attention kernel uses rotate_half pairs (d0,d64),(d1,d65),... .
// Reordering rows even-then-odd makes the latter reproduce the former exactly.
std::vector<uint8_t> PermuteRopeRows(const std::vector<uint8_t> &src,
                                     int heads, int head_dim,
                                     int row_bytes)
{
    std::vector<uint8_t> out(src.size());
    const int half = head_dim / 2;
    for (int h = 0; h < heads; ++h) {
        for (int j = 0; j < half; ++j) {
            const uint8_t *even =
                src.data() + static_cast<size_t>(h * head_dim + 2 * j) * row_bytes;
            const uint8_t *odd =
                src.data() + static_cast<size_t>(h * head_dim + 2 * j + 1) * row_bytes;
            std::memcpy(out.data() +
                            static_cast<size_t>(h * head_dim + j) * row_bytes,
                        even, row_bytes);
            std::memcpy(out.data() +
                            static_cast<size_t>(h * head_dim + half + j) * row_bytes,
                        odd, row_bytes);
        }
    }
    return out;
}

std::vector<uint8_t> FoldRouterGain(const std::vector<uint8_t> &router,
                                    const std::vector<uint8_t> &gain,
                                    int experts, int hidden)
{
    std::vector<uint8_t> out(router.size());
    for (int e = 0; e < experts; ++e) {
        for (int h = 0; h < hidden; ++h) {
            const size_t i = static_cast<size_t>(e) * hidden + h;
            const uint16_t ru = static_cast<uint16_t>(router[2 * i]) |
                                (static_cast<uint16_t>(router[2 * i + 1]) << 8);
            const uint16_t gu = static_cast<uint16_t>(gain[2 * h]) |
                                (static_cast<uint16_t>(gain[2 * h + 1]) << 8);
            const uint16_t v = FloatToBf16(Bf16ToFloat(ru) * Bf16ToFloat(gu));
            out[2 * i] = static_cast<uint8_t>(v & 0xff);
            out[2 * i + 1] = static_cast<uint8_t>(v >> 8);
        }
    }
    return out;
}

std::string ReadFileText(const fs::path &p)
{
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

void WriteFileText(const fs::path &p, const std::string &text)
{
    std::ofstream f(p, std::ios::binary);
    f << text;
}

std::string ChatTemplate()
{
    return "{% for message in messages %}"
           "{% if message['role'] == 'system' %}{{'<|system|>'}}"
           "{{ message['content'] }}"
           "{% elif message['role'] == 'user' %}{{'<|user|>'}}"
           "{{ message['content'] }}"
           "{% elif message['role'] == 'assistant' %}{{'<|assistant|>'}}"
           "{{ message['content'] }}{'<|end|>'}"
           "{% elif message['role'] == 'tool' %}{{'<|user|>'}}"
           "{{ message['content'] }}"
           "{% endif %}{% endfor %}{{'<|assistant|>'}}";
}

} // namespace

ZonosConfig ParseZonosConfig(const std::string &input_dir)
{
    ZonosConfig cfg;
    cfg.input_dir = input_dir;
    const fs::path root(input_dir);
    fs::path params = root / "lm" / "zonos3" / "params.json";
    if (!fs::exists(params)) params = root / "params.json";
    cfg.params_path = params;
    if (!fs::exists(params)) {
        cfg.error_msg = "params.json not found under " + root.string();
        return cfg;
    }
    const std::string json = ReadFileText(params);
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(json).get(doc) != simdjson::SUCCESS) {
        cfg.error_msg = "params.json parse failed";
        return cfg;
    }
    simdjson::dom::object model;
    if (doc["model"].get_object().get(model) != simdjson::SUCCESS) {
        cfg.error_msg = "params.json has no model object";
        return cfg;
    }

    cfg.num_layers = static_cast<int>(JsonInt(model, "n_layers", cfg.num_layers));
    cfg.hidden = static_cast<int>(JsonInt(model, "dim", cfg.hidden));
    cfg.num_heads = static_cast<int>(JsonInt(model, "n_heads", cfg.num_heads));
    cfg.num_kv_heads = static_cast<int>(JsonInt(model, "n_kv_heads", cfg.num_kv_heads));
    cfg.head_dim = static_cast<int>(JsonInt(model, "head_dim", cfg.head_dim));
    cfg.max_seq_len = static_cast<int>(JsonInt(model, "max_seqlen", cfg.max_seq_len));
    cfg.norm_eps = static_cast<float>(JsonDouble(model, "norm_eps", cfg.norm_eps));
    cfg.rope_theta = static_cast<float>(JsonDouble(model, "rope_theta", cfg.rope_theta));
    cfg.logit_softcap = static_cast<float>(JsonDouble(model, "loss_softcap", cfg.logit_softcap));
    cfg.moe_experts = static_cast<int>(JsonInt(model, "moe_n_experts", cfg.moe_experts));
    cfg.moe_topk = static_cast<int>(JsonInt(model, "moe_router_topk", cfg.moe_topk));
    cfg.moe_start_layer = static_cast<int>(JsonInt(model, "moe_start_from_layer", cfg.moe_start_layer));
    cfg.gdn_inner_dim = static_cast<int>(JsonInt(model, "gdn_inner_dim", cfg.gdn_inner_dim));
    cfg.gdn_head_dim = static_cast<int>(JsonInt(model, "gdn_head_dim", cfg.gdn_head_dim));
    cfg.gdn_v_heads = static_cast<int>(JsonInt(model, "gdn_v_heads", cfg.gdn_v_heads));
    cfg.text_vocab = static_cast<int>(JsonInt(model, "text_vocab", cfg.text_vocab));
    cfg.text_pad = cfg.text_vocab;
    const int codebook_size = static_cast<int>(JsonInt(model, "codebook_size", 4096));
    cfg.audio_codebooks = static_cast<int>(JsonInt(model, "n_codebooks", cfg.audio_codebooks));
    cfg.audio_vocab = codebook_size + 2;
    cfg.audio_pad = static_cast<int>(JsonInt(model, "audio_pad_id", cfg.audio_pad));
    cfg.audio_head_rows = cfg.audio_codebooks * cfg.audio_vocab;

    const double ffn_mult = JsonDouble(model, "ffn_dim_multiplier", 2.0);
    const int multiple_of = static_cast<int>(JsonInt(model, "multiple_of", 64));
    cfg.dense_ffn_hidden = static_cast<int>(multiple_of *
        ((static_cast<int>(ffn_mult * cfg.hidden) + multiple_of - 1) / multiple_of));
    const double moe_mult = JsonDouble(model, "moe_ffn_dim_multiplier", 1.0);
    const int moe_multiple = static_cast<int>(JsonInt(model, "moe_multiple_of", 64));
    cfg.moe_expert_hidden = static_cast<int>(moe_multiple *
        ((static_cast<int>(moe_mult * cfg.hidden) + moe_multiple - 1) / moe_multiple));
    const double alpha = JsonDouble(model, "moe_alpha", 0.25);
    cfg.moe_latent_dim = std::max(1, static_cast<int>(std::lround(cfg.hidden * alpha)));
    cfg.gdn_qk_heads = cfg.gdn_inner_dim / cfg.gdn_head_dim;
    cfg.gdn_value_dim = cfg.gdn_v_heads * cfg.gdn_head_dim;
    cfg.gdn_conv_dim = 2 * cfg.gdn_inner_dim + cfg.gdn_value_dim;
    cfg.gdn_conv_kernel = 4;
    const int block_size = static_cast<int>(JsonInt(model, "block_attnres_block_size", 8));
    cfg.attnres_layers_per_block = std::max(1, block_size / 2);
    cfg.attnres_blocks = (cfg.num_layers + cfg.attnres_layers_per_block - 1) /
                         cfg.attnres_layers_per_block;
    cfg.attnres_queries = 2 * cfg.num_layers + 1;

    cfg.synthetic = lsxcommon::SyntheticGeometryAllowed() &&
                    (cfg.num_layers != frozen::kNumLayers ||
                     cfg.hidden != frozen::kHidden);
    if (!cfg.synthetic) {
        const bool ok =
            cfg.num_layers == frozen::kNumLayers &&
            cfg.hidden == frozen::kHidden &&
            cfg.num_heads == frozen::kNumAttentionHeads &&
            cfg.num_kv_heads == frozen::kNumKeyValueHeads &&
            cfg.head_dim == frozen::kHeadDim &&
            cfg.gdn_inner_dim == frozen::kGdnInnerDim &&
            cfg.gdn_head_dim == frozen::kGdnHeadDim &&
            cfg.gdn_v_heads == frozen::kGdnVHeads &&
            cfg.gdn_conv_dim == frozen::kGdnConvDim &&
            cfg.dense_ffn_hidden == frozen::kDenseFfnHidden &&
            cfg.moe_experts == frozen::kMoeExperts &&
            cfg.moe_topk == frozen::kMoeTopK &&
            cfg.moe_expert_hidden == frozen::kMoeExpertHidden &&
            cfg.moe_latent_dim == frozen::kMoeLatentDim &&
            cfg.moe_start_layer == frozen::kMoeStartLayer &&
            cfg.text_vocab == frozen::kTextVocab;
        if (!ok) {
            cfg.error_msg = "frozen geometry mismatch (set "
                            "LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1 only for "
                            "synthetic fixtures)";
            return cfg;
        }
    }

    const fs::path base = params.parent_path();
    cfg.safetensors_path = base / "model.safetensors";
    if (!fs::exists(cfg.safetensors_path))
        cfg.safetensors_path = root / "model.safetensors";
    if (!fs::exists(cfg.safetensors_path)) {
        cfg.error_msg = "model.safetensors not found beside " + params.string();
        return cfg;
    }

    std::string tok_rel;
    simdjson::dom::object spec;
    if (model["text_tokenizer_spec"].get_object().get(spec) == simdjson::SUCCESS)
        tok_rel = JsonString(spec, "path");
    cfg.tokenizer_path = tok_rel.empty() ? base / "tokenizer.json"
                                         : base / tok_rel;
    if (!fs::exists(cfg.tokenizer_path))
        cfg.tokenizer_path = root / "tokenizer.json";
    if (!fs::exists(cfg.tokenizer_path)) {
        cfg.error_msg = "tokenizer not found for " + params.string();
        return cfg;
    }
    return cfg;
}

TokenizerSpecialPolicy ZonosTokenizerPolicy()
{
    TokenizerSpecialPolicy policy;
    policy.pretokenizer = 13;
    policy.vocab_id_offset = 4;
    policy.bos_id = frozen::kBosId;
    policy.eos_id = frozen::kEosId;
    policy.pad_id = frozen::kTextPadId;
    auto add = [&](int id, const std::string &content) {
        TokenizerExtraToken t;
        t.id = id;
        t.content = content;
        t.special = true;
        policy.extra_tokens.push_back(std::move(t));
    };
    add(2, "<|bos|>");
    add(3, "<|eos|>");
    const std::pair<int, const char *> named[] = {
        {40964, "<|system|>"}, {40965, "<|user|>"},
        {40966, "<|assistant|>"}, {40967, "<|end|>"},
        {40968, "<|audio|>"}, {40969, "<|tts|>"},
        {40970, "<|asr|>"}, {40971, "<|generate|>"},
        {40972, "<|caption|>"}, {40973, "<|chat|>"},
        {40991, "<|stream|>"}, {40992, "<|more|>"},
        {40993, "<|eot|>"}, {40994, "<|ahead|>"},
        {40995, "<|skip|>"}, {41022, "<|pauses|>"},
        {41087, "<|context_audio|>"}, {41088, "<|text_pad|>"},
    };
    for (const auto &[id, text] : named) add(id, text);
    for (int k = 1; k <= 16; ++k) {
        add(40974 + k, "<|speaker:" + std::to_string(k) + "|>");
        add(40995 + k, "<|backchannel:" + std::to_string(k) + "|>");
    }
    for (int k = 1; k <= 10; ++k)
        add(41011 + k, "<|pause:" + std::to_string(k) + "|>");
    bool present[frozen::kTextPadId + 1] = {};
    for (int id = 4; id <= 40963; ++id) present[id] = true;
    for (const auto &t : policy.extra_tokens) present[t.id] = true;
    present[0] = present[1] = true;
    for (int id = 0; id <= frozen::kTextPadId; ++id) {
        if (!present[id])
            add(id, "<|zonos_unused_" + std::to_string(id) + "|>");
    }
    return policy;
}

arrow::Status ConvertZonosMoeModel(const std::string &input_dir,
                                  const fs::path &output_root)
{
    const ZonosConfig cfg = ParseZonosConfig(input_dir);
    if (!cfg.error_msg.empty()) return arrow::Status::Invalid(cfg.error_msg);
    std::error_code ec;
    fs::create_directories(output_root, ec);
    fs::create_directories(output_root / "pinned", ec);
    fs::create_directories(output_root / "experts", ec);

    SourceShard src;
    std::string error;
    if (!src.Open(cfg.safetensors_path, error))
        return arrow::Status::IOError(error);

    const int D = cfg.hidden;
    const int H = cfg.moe_expert_hidden;
    const int R = cfg.moe_latent_dim;
    const int E = cfg.moe_experts;
    const int NH = cfg.num_heads;
    const int NKV = cfg.num_kv_heads;
    const int HD = cfg.head_dim;
    const int VD = cfg.gdn_value_dim;
    const int CD = cfg.gdn_conv_dim;

    // ── globals ────────────────────────────────────────────────────────────
    std::vector<TensorRecord> global;
    auto add_global = [&](const char *name, const char *src_name,
                          const std::vector<int64_t> &shape, bool to_f32) {
        auto bytes = src.Read(src_name, error);
        if (bytes.empty() && !error.empty()) return;
        TensorRecord r;
        r.name = name;
        r.dtype = to_f32 ? "F32" : "BF16";
        r.shape = shape;
        r.data = to_f32 ? Bf16ToF32Bytes(bytes) : std::move(bytes);
        global.push_back(std::move(r));
    };
    add_global("emb.audio0", "multi_embedder.embedders.0.weight",
               {cfg.audio_vocab, D}, false);
    add_global("emb.audio1", "multi_embedder.embedders.1.weight",
               {cfg.audio_vocab, D}, false);
    add_global("emb.text", "multi_embedder.embedders.2.weight",
               {cfg.text_vocab + 1, D}, false);
    add_global("head.audio", "multi_output.weight", {cfg.audio_head_rows, D},
               false);
    add_global("head.text", "multi_output_text.weight", {cfg.text_vocab, D},
               false);
    add_global("queries", "block_attnres_queries", {cfg.attnres_queries, D},
               true);
    add_global("out_norm", "out_norm.weight", {D}, true);
    if (!error.empty()) return arrow::Status::IOError(error);
    auto st = WriteRaw(output_root / "pinned" / "global.raw.arrow", global);
    if (!st.ok()) return st;

    // ── deferred audio/refcomp payloads ────────────────────────────────────
    std::vector<TensorRecord> refcomp;
    std::vector<std::string> deferred_files;
    int64_t deferred_bytes = 0;
    for (const auto &t : src.shard.tensors) {
        if (t.name.rfind("refcomp_", 0) != 0) continue;
        auto bytes = src.Read(t.name, error);
        if (!error.empty()) return arrow::Status::IOError(error);
        TensorRecord r;
        r.name = t.name;
        r.dtype = t.dtype;
        r.shape = t.shape;
        r.data = std::move(bytes);
        refcomp.push_back(std::move(r));
    }
    fs::create_directories(output_root / "pinned" / "audio", ec);
    if (!refcomp.empty()) {
        st = WriteRaw(output_root / "pinned" / "audio" / "refcomp.raw.arrow",
                      refcomp);
        if (!st.ok()) return st;
        deferred_files.push_back("pinned/audio/refcomp.raw.arrow");
    }
    auto copy_sidecar = [&](const fs::path &from, const fs::path &to) {
        if (!fs::exists(from)) return;
        fs::create_directories(to.parent_path(), ec);
        fs::copy_file(from, to, fs::copy_options::overwrite_existing, ec);
        if (ec) return;
        deferred_files.push_back(
            to.lexically_relative(output_root).generic_string());
        deferred_bytes += static_cast<int64_t>(fs::file_size(to, ec));
    };
    auto copy_first = [&](std::initializer_list<fs::path> candidates,
                          const fs::path &to) {
        for (const auto &from : candidates) {
            if (!fs::exists(from)) continue;
            copy_sidecar(from, to);
            return;
        }
    };
    auto copy_tree = [&](const fs::path &from_dir, const fs::path &to_dir) {
        if (!fs::exists(from_dir)) return;
        for (const auto &entry : fs::recursive_directory_iterator(from_dir, ec)) {
            if (!entry.is_regular_file()) continue;
            const fs::path rel = entry.path().lexically_relative(from_dir);
            copy_sidecar(entry.path(), to_dir / rel);
        }
    };
    // Native serving layout keeps these under lm/zonos3; the synthetic
    // fixture (and older exports) keep them at the checkpoint root.
    copy_first({cfg.input_dir / "lm" / "zonos3" / "wave_encoder.safetensors",
                cfg.input_dir / "wave_encoder.safetensors"},
               output_root / "pinned" / "audio" / "wave_encoder.safetensors");
    copy_first({cfg.input_dir / "lm" / "zonos3" / "refcomp_dequantizer.pt",
                cfg.input_dir / "refcomp_dequantizer.pt"},
               output_root / "pinned" / "audio" / "refcomp_dequantizer.pt");
    copy_tree(cfg.input_dir / "autoencoder",
              output_root / "pinned" / "audio" / "autoencoder");
    copy_tree(cfg.input_dir / "registries",
              output_root / "pinned" / "audio" / "registries");
    if (!refcomp.empty()) {
        const fs::path refcomp_path =
            output_root / "pinned" / "audio" / "refcomp.raw.arrow";
        deferred_bytes += static_cast<int64_t>(fs::file_size(refcomp_path, ec));
    }

    // ── per-layer tensors ──────────────────────────────────────────────────
    int nvfp4_count = 0;
    int pinned_count = static_cast<int>(global.size() + refcomp.size());
    int expert_tensor_count = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const std::string lp = "l" + std::to_string(l) + ".";
        std::vector<DenseNvfp4Record> nv;
        std::vector<TensorRecord> raw;

        auto raw_f32_from_bf16 = [&](const std::string &name,
                                     const std::string &src_name,
                                     const std::vector<int64_t> &shape) {
            auto bytes = src.Read(src_name, error);
            if (!error.empty()) return;
            TensorRecord r;
            r.name = name;
            r.dtype = "F32";
            r.shape = shape;
            r.data = Bf16ToF32Bytes(bytes);
            raw.push_back(std::move(r));
        };

        raw_f32_from_bf16(lp + "attn_norm", p + "attention_norm.weight", {D});
        raw_f32_from_bf16(lp + "ffn_norm", p + "ffn_norm.weight", {D});

        if (cfg.is_gdn(l)) {
            auto in_proj = src.Read(p + "attention.in_proj.weight", error);
            auto ab = src.Read(p + "attention.ab_proj.weight", error);
            if (!error.empty()) return arrow::Status::IOError(error);
            const int qkv_rows = CD;
            const int z_rows = VD;
            const int nv_heads = cfg.gdn_v_heads;
            const int row_bytes = D * 2;
            std::vector<int> qkv_idx(qkv_rows), z_idx(z_rows);
            for (int i = 0; i < qkv_rows; ++i) qkv_idx[i] = i;
            for (int i = 0; i < z_rows; ++i) z_idx[i] = qkv_rows + i;
            auto qkv = SliceRows(in_proj, qkv_rows + z_rows, row_bytes, qkv_idx);
            auto z = SliceRows(in_proj, qkv_rows + z_rows, row_bytes, z_idx);
            std::vector<int> a_idx(nv_heads), b_idx(nv_heads);
            for (int i = 0; i < nv_heads; ++i) {
                a_idx[i] = i;
                b_idx[i] = nv_heads + i;
            }
            auto a = SliceRows(ab, 2 * nv_heads, row_bytes, a_idx);
            auto b = SliceRows(ab, 2 * nv_heads, row_bytes, b_idx);
            auto wo = src.Read(p + "attention.wo.weight", error);
            if (!error.empty()) return arrow::Status::IOError(error);
            nv.push_back(QuantizeBf16(lp + "gdn_qkv", qkv, qkv_rows, D));
            nv.push_back(QuantizeBf16(lp + "gdn_z", z, z_rows, D));
            nv.push_back(QuantizeBf16(lp + "gdn_a", a, nv_heads, D));
            nv.push_back(QuantizeBf16(lp + "gdn_b", b, nv_heads, D));
            nv.push_back(QuantizeBf16(lp + "gdn_wo", wo, D, VD));
            raw_f32_from_bf16(lp + "gdn_conv", p + "attention.conv.weight",
                              {CD, cfg.gdn_conv_kernel});
            raw_f32_from_bf16(lp + "gdn_A_log", p + "attention.A_log",
                              {cfg.gdn_v_heads});
            raw_f32_from_bf16(lp + "gdn_dt_bias", p + "attention.dt_bias",
                              {cfg.gdn_v_heads});
            raw_f32_from_bf16(lp + "gdn_out_weight", p + "attention.out_weight",
                              {cfg.gdn_head_dim});
        } else {
            auto wq = src.Read(p + "attention.wq.weight", error);
            auto wkv = src.Read(p + "attention.wkv.weight", error);
            auto gater = src.Read(p + "attention.gater.weight", error);
            auto temp = src.Read(p + "attention.temp", error);
            auto wo = src.Read(p + "attention.wo.weight", error);
            if (!error.empty()) return arrow::Status::IOError(error);
            const int row_bytes = D * 2;
            std::vector<int> k_idx(NKV * HD), v_idx(NKV * HD);
            for (int i = 0; i < NKV * HD; ++i) {
                k_idx[i] = i;
                v_idx[i] = NKV * HD + i;
            }
            auto k = SliceRows(wkv, 2 * NKV * HD, row_bytes, k_idx);
            auto v = SliceRows(wkv, 2 * NKV * HD, row_bytes, v_idx);
            k = PermuteRopeRows(k, NKV, HD, row_bytes);

            // q_gate rows are [q_head; gate_head] per head. The gate is the
            // per-head scalar gater row repeated HD times, so the neutral
            // per-feature sigmoid gate reproduces the scalar gate.
            std::vector<uint8_t> q_gate;
            q_gate.reserve(static_cast<size_t>(2) * NH * HD * row_bytes);
            std::vector<float> temp_abs(NH, 1.0f);
            for (int h = 0; h < NH; ++h) {
                const uint16_t tu =
                    static_cast<uint16_t>(temp[2 * h]) |
                    (static_cast<uint16_t>(temp[2 * h + 1]) << 8);
                temp_abs[h] = std::fabs(Bf16ToFloat(tu));
            }
            const auto q_perm = PermuteRopeRows(wq, NH, HD, row_bytes);
            for (int h = 0; h < NH; ++h) {
                const uint8_t *qrow = q_perm.data() +
                    static_cast<size_t>(h) * HD * row_bytes;
                q_gate.insert(q_gate.end(), qrow, qrow + HD * row_bytes);
                std::vector<uint8_t> grow(
                    gater.begin() + static_cast<size_t>(h) * row_bytes,
                    gater.begin() + static_cast<size_t>(h + 1) * row_bytes);
                auto repeated = RepeatRow(grow, HD);
                q_gate.insert(q_gate.end(), repeated.begin(), repeated.end());
            }
            nv.push_back(QuantizeBf16(lp + "attn_q_gate", q_gate,
                                      2 * NH * HD, D));
            nv.push_back(QuantizeBf16(lp + "attn_k", k, NKV * HD, D));
            nv.push_back(QuantizeBf16(lp + "attn_v", v, NKV * HD, D));
            nv.push_back(QuantizeBf16(lp + "attn_o", wo, D, NH * HD));

            std::vector<float> q_norm(static_cast<size_t>(NH) * HD);
            std::vector<float> k_norm(static_cast<size_t>(NKV) * HD, 0.0f);
            for (int h = 0; h < NH; ++h)
                for (int d = 0; d < HD; ++d)
                    q_norm[static_cast<size_t>(h) * HD + d] = temp_abs[h] - 1.0f;
            TensorRecord qr;
            qr.name = lp + "attn_q_norm";
            qr.dtype = "F32";
            qr.shape = {NH * HD};
            qr.data = F32Bytes(q_norm);
            raw.push_back(std::move(qr));
            TensorRecord kr;
            kr.name = lp + "attn_k_norm";
            kr.dtype = "F32";
            kr.shape = {NKV * HD};
            kr.data = F32Bytes(k_norm);
            raw.push_back(std::move(kr));
        }

        if (cfg.is_moe(l)) {
            const std::string f = p + "feed_forward.";
            auto latent_down = src.Read(f + "latent_down.weight", error);
            auto latent_up = src.Read(f + "latent_up.weight", error);
            auto router = src.Read(f + "router.router_linear.weight", error);
            auto gain = src.Read(f + "router.rmsnorm_eda.weight", error);
            auto bias = src.Read(f + "router.balancing_biases", error);
            if (!error.empty()) return arrow::Status::IOError(error);
            auto folded = FoldRouterGain(router, gain, E, D);
            nv.push_back(QuantizeBf16(lp + "latent_down", latent_down, R, D));
            nv.push_back(QuantizeBf16(lp + "router", folded, E, D));
            nv.push_back(QuantizeBf16(lp + "latent_up", latent_up, D, R));
            TensorRecord br;
            br.name = lp + "router_bias";
            br.dtype = "F32";
            br.shape = {E};
            br.data = Bf16ToF32Bytes(bias);
            raw.push_back(std::move(br));
            // The source carries an unused router denominator; consume it so
            // the coverage check does not report a silent drop.
            (void)src.Read(f + "router.ent_denom", error);
            if (!error.empty()) return arrow::Status::IOError(error);

            auto w13 = src.Read(f + "experts.gate_up_proj_packed", error);
            auto s13 = src.Read(f + "experts.gate_up_proj_block_scale", error);
            auto g13 = src.Read(f + "experts.gate_up_proj_global_scale", error);
            auto w2 = src.Read(f + "experts.down_proj_packed", error);
            auto s2 = src.Read(f + "experts.down_proj_block_scale", error);
            auto g2 = src.Read(f + "experts.down_proj_global_scale", error);
            if (!error.empty()) return arrow::Status::IOError(error);
            const auto gs13 = ReadF32Vector(g13);
            const auto gs2 = ReadF32Vector(g2);
            const int w13_row_bytes = R / 2;
            const int s13_row_bytes = R / 16;
            const int w2_row_bytes = H / 2;
            const int s2_row_bytes = H / 16;
            const auto gate_rows = RowIndices(H, H, kExpertRowOrder, true);
            const auto up_rows = RowIndices(H, H, kExpertRowOrder, false);
            fs::create_directories(output_root / "experts" /
                                   ("layer_" + std::to_string(l)), ec);
            for (int e = 0; e < E; ++e) {
                const size_t w13_base = static_cast<size_t>(e) * 2 * H * w13_row_bytes;
                const size_t s13_base = static_cast<size_t>(e) * 2 * H * s13_row_bytes;
                const size_t w2_base = static_cast<size_t>(e) * R * w2_row_bytes;
                const size_t s2_base = static_cast<size_t>(e) * R * s2_row_bytes;
                std::vector<uint8_t> w13_e(w13.begin() + w13_base,
                                           w13.begin() + w13_base + 2 * H * w13_row_bytes);
                std::vector<uint8_t> s13_e(s13.begin() + s13_base,
                                           s13.begin() + s13_base + 2 * H * s13_row_bytes);
                std::vector<uint8_t> w2_e(w2.begin() + w2_base,
                                          w2.begin() + w2_base + R * w2_row_bytes);
                std::vector<uint8_t> s2_e(s2.begin() + s2_base,
                                          s2.begin() + s2_base + R * s2_row_bytes);
                PackedExpert pe;
                pe.w1_packed = SliceRows(w13_e, 2 * H, w13_row_bytes, gate_rows);
                pe.w3_packed = SliceRows(w13_e, 2 * H, w13_row_bytes, up_rows);
                pe.w1_scales = SliceRows(s13_e, 2 * H, s13_row_bytes, gate_rows);
                pe.w3_scales = SliceRows(s13_e, 2 * H, s13_row_bytes, up_rows);
                pe.w2_packed = std::move(w2_e);
                pe.w2_scales = std::move(s2_e);
                pe.w1_shape = {H, R};
                pe.w3_shape = {H, R};
                pe.w2_shape = {R, H};
                pe.w1_global_scale = gs13[e];
                pe.w3_global_scale = gs13[e];
                pe.w2_global_scale = gs2[e];
                pe.dtype = "NVFP4";
                const auto ep = output_root / "experts" /
                                ("layer_" + std::to_string(l)) /
                                ("exp_" + std::to_string(e) + ".arrow");
                auto est = lsxcommon::WriteExpertArrow(ep, pe);
                if (!est.ok()) return est;
                ++expert_tensor_count;
            }
        } else {
            auto w_in = src.Read(p + "feed_forward.w_in.weight", error);
            auto w_out = src.Read(p + "feed_forward.w_out.weight", error);
            if (!error.empty()) return arrow::Status::IOError(error);
            const int row_bytes = D * 2;
            std::vector<int> up_idx(cfg.dense_ffn_hidden), gate_idx(cfg.dense_ffn_hidden);
            for (int i = 0; i < cfg.dense_ffn_hidden; ++i) {
                up_idx[i] = i;
                gate_idx[i] = cfg.dense_ffn_hidden + i;
            }
            auto up = SliceRows(w_in, 2 * cfg.dense_ffn_hidden, row_bytes, up_idx);
            auto gate = SliceRows(w_in, 2 * cfg.dense_ffn_hidden, row_bytes, gate_idx);
            nv.push_back(QuantizeBf16(lp + "mlp_gate", gate,
                                      cfg.dense_ffn_hidden, D));
            nv.push_back(QuantizeBf16(lp + "mlp_up", up,
                                      cfg.dense_ffn_hidden, D));
            nv.push_back(QuantizeBf16(lp + "mlp_down", w_out, D,
                                      cfg.dense_ffn_hidden));
        }

        if (!error.empty()) return arrow::Status::IOError(error);
        for (const auto &r : nv) {
            if (r.packed.empty())
                return arrow::Status::Invalid("NVFP4 quantization failed: " + r.name);
        }
        st = WriteNvfp4(output_root / "pinned" /
                        ("layer_" + std::to_string(l) + ".nvfp4.arrow"), nv);
        if (!st.ok()) return st;
        st = WriteRaw(output_root / "pinned" /
                      ("layer_" + std::to_string(l) + ".raw.arrow"), raw);
        if (!st.ok()) return st;
        nvfp4_count += static_cast<int>(nv.size());
        pinned_count += static_cast<int>(raw.size());
    }

    // Every source tensor must be accounted for: consumed by a converter path
    // or copied into the deferred audio plane.
    for (const auto &t : src.shard.tensors) {
        if (src.consumed.count(t.name) == 0)
            return arrow::Status::Invalid("unclassified source tensor: " + t.name);
    }

    // ── tokenizer + chat template ──────────────────────────────────────────
    fs::copy_file(cfg.tokenizer_path, output_root / "tokenizer.json",
                  fs::copy_options::overwrite_existing, ec);
    const auto tok_policy = ZonosTokenizerPolicy();
    st = lsxcommon::BuildTokenizerArrowFiles(
        cfg.tokenizer_path.string(), output_root / "pinned", tok_policy);
    if (!st.ok()) return st;
    WriteFileText(output_root / "chat_template.jinja", ChatTemplate());

    // ── model.index.json ───────────────────────────────────────────────────
    int64_t tree_bytes = 0;
    for (const auto &entry : fs::recursive_directory_iterator(output_root, ec)) {
        if (entry.is_regular_file())
            tree_bytes += static_cast<int64_t>(entry.file_size(ec));
    }
    const int64_t min_vram = tree_bytes + (2LL << 30);
    std::string idx = "{\n";
    idx += " \"layout\": 2,\n";
    idx += " \"model\": \"ZONOS3-Small\",\n";
    idx += " \"model_type\": \"zonos3-small\",\n";
    idx += " \"num_layers\": " + std::to_string(cfg.num_layers) + ",\n";
    idx += " \"hidden_size\": " + std::to_string(cfg.hidden) + ",\n";
    idx += " \"num_attention_heads\": " + std::to_string(cfg.num_heads) + ",\n";
    idx += " \"num_key_value_heads\": " + std::to_string(cfg.num_kv_heads) + ",\n";
    idx += " \"head_dim\": " + std::to_string(cfg.head_dim) + ",\n";
    idx += " \"max_position_embeddings\": " + std::to_string(cfg.max_seq_len) + ",\n";
    idx += " \"vocab_size\": " + std::to_string(cfg.text_vocab) + ",\n";
    idx += " \"text_pad_token_id\": " + std::to_string(cfg.text_pad) + ",\n";
    idx += " \"bos_token_id\": " + std::to_string(cfg.bos_id) + ",\n";
    idx += " \"eos_token_ids\": [" + std::to_string(cfg.eos_id) + ", " +
           std::to_string(cfg.chat_end_id) + "],\n";
    idx += " \"tokenizer_kind\": 16,\n";
    idx += " \"rope_permuted\": true,\n";
    idx += " \"num_experts\": " + std::to_string(cfg.moe_experts) + ",\n";
    idx += " \"num_experts_per_tok\": " + std::to_string(cfg.moe_topk) + ",\n";
    idx += " \"moe_latent_size\": " + std::to_string(cfg.moe_latent_dim) + ",\n";
    idx += " \"moe_intermediate_size\": " +
           std::to_string(cfg.moe_expert_hidden) + ",\n";
    idx += " \"moe_start_layer\": " + std::to_string(cfg.moe_start_layer) + ",\n";
    idx += " \"gdn_inner_dim\": " + std::to_string(cfg.gdn_inner_dim) + ",\n";
    idx += " \"gdn_head_dim\": " + std::to_string(cfg.gdn_head_dim) + ",\n";
    idx += " \"gdn_qk_heads\": " + std::to_string(cfg.gdn_qk_heads) + ",\n";
    idx += " \"gdn_v_heads\": " + std::to_string(cfg.gdn_v_heads) + ",\n";
    idx += " \"gdn_conv_dim\": " + std::to_string(cfg.gdn_conv_dim) + ",\n";
    idx += " \"dense_ffn_hidden\": " + std::to_string(cfg.dense_ffn_hidden) + ",\n";
    idx += " \"attnres_blocks\": " + std::to_string(cfg.attnres_blocks) + ",\n";
    idx += " \"attnres_layers_per_block\": " +
           std::to_string(cfg.attnres_layers_per_block) + ",\n";
    idx += " \"audio_vocab\": " + std::to_string(cfg.audio_vocab) + ",\n";
    idx += " \"audio_codebooks\": " + std::to_string(cfg.audio_codebooks) + ",\n";
    idx += " \"audio_pad_token_id\": " + std::to_string(cfg.audio_pad) + ",\n";
    idx += " \"norm_eps\": " + std::to_string(cfg.norm_eps) + ",\n";
    idx += " \"rope_theta\": " + std::to_string(cfg.rope_theta) + ",\n";
    idx += " \"logit_softcap\": " + std::to_string(cfg.logit_softcap) + ",\n";
    idx += " \"total_source_tensors\": " +
           std::to_string(src.shard.tensors.size()) + ",\n";
    idx += " \"nvfp4_tensor_count\": " + std::to_string(nvfp4_count) + ",\n";
    idx += " \"expert_tensor_count\": " + std::to_string(expert_tensor_count) + ",\n";
    idx += " \"total_pinned_tensors\": " + std::to_string(pinned_count) + ",\n";
    idx += " \"deferred\": {\n";
    idx += "   \"reason\": \"audio codec/refcomp preserved; not executed by the text lifecycle\",\n";
    idx += "   \"files\": [";
    for (size_t i = 0; i < deferred_files.size(); ++i) {
        if (i) idx += ", ";
        idx += "\"" + deferred_files[i] + "\"";
    }
    idx += "],\n";
    idx += "   \"refcomp_tensors\": " + std::to_string(refcomp.size()) + ",\n";
    idx += "   \"bytes\": " + std::to_string(deferred_bytes) + "\n";
    idx += " },\n";
    idx += " \"vram\": {\"min_bytes\": " + std::to_string(min_vram) +
           ", \"optimal_bytes\": " + std::to_string(min_vram) +
           ", \"max_bytes\": " + std::to_string(min_vram) +
           ", \"context_tokens\": " + std::to_string(cfg.max_seq_len) + "}\n";
    idx += "}\n";
    WriteFileText(output_root / "model.index.json", idx);
    return arrow::Status::OK();
}

} // namespace lsxcommon::zonos

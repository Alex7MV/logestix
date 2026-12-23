// ZONOS3-Small converter TDD: frozen passport + synthetic end-to-end.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/zonos_moe_convert.h"
#include "lsxcommon/byte_unicode.h"
#include "lsxcommon/schema.h"
#include "test_synth_checkpoint.h"
#include "nvfp4_scale.h"

#include <simdjson.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using synthtest::FakeTensor;
namespace fs = std::filesystem;

std::string JsonEscape(const std::string &s)
{
    std::string out;
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                const char *hex = "0123456789abcdef";
                out += "\\u00";
                out += hex[c >> 4];
                out += hex[c & 15];
            } else {
                out += static_cast<char>(c);
            }
        }
    }
    return out;
}

std::vector<uint8_t> Bf16(int64_t n, float scale = 1.0f)
{
    return synthtest::MakeBf16Values(
        n, [scale](int64_t i) {
            return scale * static_cast<float>((i % 17) - 8) / 16.0f;
        });
}

std::vector<uint8_t> F32(int64_t n, float scale = 1.0f)
{
    return synthtest::MakeF32Values(
        n, [scale](int64_t i) {
            return scale * static_cast<float>((i % 13) - 6) / 8.0f;
        });
}

std::vector<uint8_t> U8(int64_t n)
{
    std::vector<uint8_t> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
        out[static_cast<size_t>(i)] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
    return out;
}

void WriteSyntheticTokenizer(const fs::path &path)
{
    std::string vocab;
    for (int id = 0; id < 40960; ++id) {
        std::string key;
        if (id < 256) {
            const uint8_t byte = static_cast<uint8_t>(id);
            key = lsxcommon::byte_unicode::bytes_to_key(&byte, 1);
        } else {
            const uint8_t pair[2] = {static_cast<uint8_t>(id & 0xff),
                                     static_cast<uint8_t>((id >> 8) & 0xff)};
            key = lsxcommon::byte_unicode::bytes_to_key(pair, 2);
        }
        if (id) vocab += ",";
        vocab += "\"" + JsonEscape(key) + "\":" + std::to_string(id);
    }
    const std::string json =
        std::string("{\"added_tokens\":["
                    "{\"id\":0,\"content\":\"<|endoftext|>\",\"special\":true},"
                    "{\"id\":1,\"content\":\"<|pad|>\",\"special\":true}],"
                    "\"normalizer\":null,\"pre_tokenizer\":null,"
                    "\"model\":{\"type\":\"BPE\",\"byte_fallback\":false,"
                    "\"ignore_merges\":false,\"vocab\":{") +
        vocab + "},\"merges\":[[\"A\",\"B\"]]}}";
    std::ofstream f(path, std::ios::binary);
    f << json;
}

struct Synthetic {
    fs::path root;
    fs::path params;
    fs::path weights;
};

Synthetic MakeSynthetic(const fs::path &root)
{
    std::filesystem::remove_all(root);
    fs::create_directories(root / "lm" / "zonos3");
    fs::create_directories(root / "autoencoder");
    Synthetic s{root, root / "lm" / "zonos3" / "params.json",
                root / "lm" / "zonos3" / "model.safetensors"};

    const std::string params = R"({
  "model": {
    "n_layers": 4, "dim": 64, "head_dim": 16, "n_heads": 4,
    "n_kv_heads": 2, "ffn_dim_multiplier": 2.0, "multiple_of": 64,
    "moe_ffn_dim_multiplier": 1.0, "moe_multiple_of": 64,
    "norm_eps": 1e-5, "rope_theta": 10000.0, "max_seqlen": 128,
    "n_codebooks": 10, "codebook_size": 4096, "eoa_id": 4096,
    "audio_pad_id": 4097, "context_codebooks": 2, "text_vocab": 41088,
    "block_attnres_block_size": 8, "moe_router_topk": 2,
    "moe_n_experts": 4, "moe_alpha": 0.25, "moe_start_from_layer": 1,
    "loss_softcap": 15.0, "gdn_inner_dim": 32, "gdn_head_dim": 16,
    "gdn_v_heads": 4, "gdn_split_ab": true, "embedding_norm": true,
    "attention_pattern": "gdn3_global1", "residual_type": "block_attnres",
    "refcomp_x": 1, "refcomp_latent_dim": 16, "refcomp_encoder": "transformer",
    "refcomp_enc_dim": 16, "refcomp_enc_layers": 1, "refcomp_enc_head_dim": 16,
    "refcomp_enc_ffn": 0, "text_tokenizer_spec": {
      "kind": "superbpe", "path": "tokenizer.json", "sha256": "",
      "vocab_size": 256, "offset": 4, "bos": 2, "eos": 3
    }
  }
})";
    { std::ofstream f(s.params); f << params; }
    WriteSyntheticTokenizer(root / "lm" / "zonos3" / "tokenizer.json");

    std::vector<FakeTensor> t;
    auto add = [&](const std::string &name, const std::string &dtype,
                   std::vector<int64_t> shape, std::vector<uint8_t> data) {
        t.push_back(FakeTensor{name, dtype, std::move(shape), std::move(data)});
    };
    add("multi_embedder.embedders.0.weight", "BF16", {4098, 64}, Bf16(4098 * 64));
    add("multi_embedder.embedders.1.weight", "BF16", {4098, 64}, Bf16(4098 * 64, 0.5f));
    add("multi_embedder.embedders.2.weight", "BF16", {41089, 64}, Bf16(41089 * 64));
    add("multi_output.weight", "BF16", {40980, 64}, Bf16(40980 * 64));
    add("multi_output_text.weight", "BF16", {41088, 64}, Bf16(41088 * 64));
    add("block_attnres_queries", "BF16", {9, 64}, Bf16(9 * 64));
    add("out_norm.weight", "BF16", {64}, Bf16(64));
    add("refcomp_projection.weight", "BF16", {64, 16}, Bf16(64 * 16));

    for (int l = 0; l < 4; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add(p + "attention_norm.weight", "BF16", {64}, Bf16(64));
        add(p + "ffn_norm.weight", "BF16", {64}, Bf16(64));
        if (l % 4 != 3) {
            add(p + "attention.in_proj.weight", "BF16", {200, 64}, Bf16(200 * 64));
            add(p + "attention.ab_proj.weight", "BF16", {8, 64}, Bf16(8 * 64));
            add(p + "attention.conv.weight", "BF16", {128, 1, 4}, Bf16(128 * 4));
            add(p + "attention.out_weight", "BF16", {16}, Bf16(16));
            add(p + "attention.A_log", "BF16", {4}, Bf16(4));
            add(p + "attention.dt_bias", "BF16", {4}, Bf16(4));
            add(p + "attention.wo.weight", "BF16", {64, 64}, Bf16(64 * 64));
        } else {
            add(p + "attention.wq.weight", "BF16", {64, 64}, Bf16(64 * 64));
            add(p + "attention.wkv.weight", "BF16", {2, 32, 64}, Bf16(2 * 32 * 64));
            add(p + "attention.gater.weight", "BF16", {4, 64}, Bf16(4 * 64));
            add(p + "attention.temp", "BF16", {1, 4, 1}, Bf16(4, 2.0f));
            add(p + "attention.wo.weight", "BF16", {64, 64}, Bf16(64 * 64));
        }
        if (l == 0) {
            add(p + "feed_forward.w_in.weight", "BF16", {2, 128, 64}, Bf16(2 * 128 * 64));
            add(p + "feed_forward.w_out.weight", "BF16", {64, 128}, Bf16(64 * 128));
        } else {
            const std::string f = p + "feed_forward.";
            add(f + "latent_down.weight", "BF16", {16, 64}, Bf16(16 * 64));
            add(f + "latent_up.weight", "BF16", {64, 16}, Bf16(64 * 16));
            add(f + "router.router_linear.weight", "BF16", {4, 64}, Bf16(4 * 64));
            add(f + "router.rmsnorm_eda.weight", "BF16", {64}, Bf16(64));
            add(f + "router.balancing_biases", "BF16", {4}, Bf16(4));
            add(f + "router.ent_denom", "BF16", {}, std::vector<uint8_t>{0, 0});
            add(f + "experts.gate_up_proj_packed", "U8", {4, 128, 8}, U8(4 * 128 * 8));
            add(f + "experts.gate_up_proj_block_scale", "F8_E4M3", {4, 128, 1},
                std::vector<uint8_t>(4 * 128, 0x38));
            add(f + "experts.gate_up_proj_global_scale", "F32", {4},
                synthtest::MakeF32Values(4, [](int64_t i) { return 0.5f + 0.1f * i; }));
            add(f + "experts.down_proj_packed", "U8", {4, 16, 32}, U8(4 * 16 * 32));
            add(f + "experts.down_proj_block_scale", "F8_E4M3", {4, 16, 4},
                std::vector<uint8_t>(4 * 16 * 4, 0x38));
            add(f + "experts.down_proj_global_scale", "F32", {4},
                synthtest::MakeF32Values(4, [](int64_t i) { return 0.25f + 0.1f * i; }));
        }
    }
    synthtest::WriteSafetensors(s.weights.parent_path(),
                                           s.weights.filename().string(), t);

    { std::ofstream f(root / "wave_encoder.safetensors"); f << "wave"; }
    { std::ofstream f(root / "refcomp_dequantizer.pt"); f << "deq"; }
    { std::ofstream f(root / "autoencoder" / "generator.pt"); f << "gen"; }
    { std::ofstream f(root / "autoencoder" / "hybrid_10cb.json"); f << "{}"; }
    return s;
}

bool HasRecord(const std::vector<lsxcommon::DenseNvfp4Record> &records,
               const std::string &name)
{
    for (const auto &r : records)
        if (r.name == name) return true;
    return false;
}

bool HasRaw(const std::vector<lsxcommon::TensorRecord> &records,
            const std::string &name)
{
    for (const auto &r : records)
        if (r.name == name) return true;
    return false;
}

float E2M1Value(int nib)
{
    static constexpr float k[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                                   2.0f, 3.0f, 4.0f, 6.0f};
    const float v = k[nib & 7];
    return (nib & 8) ? -v : v;
}

float DequantAt(const lsxcommon::DenseNvfp4Record &r, int64_t i)
{
    const uint8_t byte = r.packed[static_cast<size_t>(i) >> 1];
    const int nib = (i & 1) ? (byte >> 4) : (byte & 0xF);
    return E2M1Value(nib) *
           lsxcommon::nvfp4::E4m3ToFloat(r.scales[static_cast<size_t>(i) >> 4]) *
           r.global_scale;
}

float Bf16At(const std::vector<uint8_t> &bytes, size_t i)
{
    const uint16_t u = static_cast<uint16_t>(bytes[2 * i]) |
                       (static_cast<uint16_t>(bytes[2 * i + 1]) << 8);
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

std::vector<lsxcommon::DenseNvfp4Record> ReadNvfp4(
    const fs::path &path)
{
    auto views = lsxcommon::LoadDenseNvfp4BatchViews(path);
    REQUIRE(views.ok());
    std::vector<lsxcommon::DenseNvfp4Record> out;
    for (const auto &v : views->records) {
        lsxcommon::DenseNvfp4Record r;
        r.name = std::string(v.name);
        r.dtype = std::string(v.dtype);
        r.shape.assign(v.shape, v.shape + v.rank);
        r.packed.assign(v.packed, v.packed + v.packed_bytes);
        r.scales.assign(v.scales, v.scales + v.scale_bytes);
        r.global_scale = v.global_scale;
        out.push_back(std::move(r));
    }
    return out;
}

std::vector<lsxcommon::TensorRecord> ReadRaw(const fs::path &path)
{
    auto views = lsxcommon::LoadTensorBatchViews(path);
    INFO(path.string());
    INFO(views.status().ToString());
    REQUIRE(views.ok());
    std::vector<lsxcommon::TensorRecord> out;
    for (const auto &v : views->tensors) {
        lsxcommon::TensorRecord r;
        r.name = std::string(v.name);
        r.dtype = std::string(v.dtype);
        r.shape.assign(v.shape, v.shape + v.rank);
        r.data.assign(v.data, v.data + v.bytes);
        out.push_back(std::move(r));
    }
    return out;
}

} // namespace

TEST_CASE("zonos frozen passport matches the source architecture",
          "[zonos][convert]")
{
    using namespace lsxcommon::zonos::frozen;
    CHECK(kNumLayers == 48);
    CHECK(kHidden == 2560);
    CHECK(kGdnLayers == 36);
    CHECK(kFullAttnLayers == 12);
    CHECK(kGdnQkHeads == 12);
    CHECK(kGdnVHeads == 24);
    CHECK(kGdnConvDim == 6144);
    CHECK(kMoeExperts == 256);
    CHECK(kMoeTopK == 8);
    CHECK(kMoeLatentDim == 640);
    CHECK(kMoeExpertHidden == 2560);
    CHECK(kDenseFfnHidden == 5120);
    CHECK(kAttnResQueries == 97);
    CHECK(kAttnResBlocks == 12);
    CHECK(kTextVocab == 41088);
    CHECK(kTextPadId == 41088);
    CHECK(kAudioVocab == 4098);
    CHECK(kAudioHeadRows == 40980);
}

TEST_CASE("zonos synthetic conversion covers every tensor class",
          "[zonos][convert]")
{
    const auto root = std::filesystem::temp_directory_path() / "zonos_convert_test";
    const auto out = std::filesystem::temp_directory_path() / "zonos_convert_out";
    std::filesystem::remove_all(out);
    const auto syn = MakeSynthetic(root);

    const auto cfg = lsxcommon::zonos::ParseZonosConfig(root.string());
    REQUIRE(cfg.error_msg.empty());
    CHECK(cfg.synthetic);
    CHECK(cfg.num_layers == 4);
    CHECK(cfg.hidden == 64);
    CHECK(cfg.gdn_qk_heads == 2);
    CHECK(cfg.gdn_v_heads == 4);
    CHECK(cfg.moe_experts == 4);
    CHECK(cfg.moe_topk == 2);
    CHECK(cfg.moe_latent_dim == 16);
    CHECK(cfg.moe_expert_hidden == 64);
    CHECK(cfg.dense_ffn_hidden == 128);
    CHECK(cfg.text_vocab == 41088);
    CHECK(cfg.safetensors_path == syn.weights);

    auto st = lsxcommon::zonos::ConvertZonosMoeModel(root.string(), out);
    INFO(st.ToString());
    REQUIRE(st.ok());

    REQUIRE(std::filesystem::exists(out / "model.index.json"));
    REQUIRE(std::filesystem::exists(out / "tokenizer.json"));
    REQUIRE(std::filesystem::exists(out / "pinned" / "tokenizer_vocab.arrow"));
    REQUIRE(std::filesystem::exists(out / "pinned" / "tokenizer_merges.arrow"));
    REQUIRE(std::filesystem::exists(out / "pinned" / "global.raw.arrow"));
    REQUIRE(std::filesystem::exists(out / "pinned" / "audio" / "refcomp.raw.arrow"));
    REQUIRE(std::filesystem::exists(out / "pinned" / "audio" / "wave_encoder.safetensors"));
    REQUIRE(std::filesystem::exists(out / "pinned" / "audio" / "refcomp_dequantizer.pt"));
    REQUIRE(std::filesystem::exists(out / "pinned" / "audio" / "autoencoder" / "generator.pt"));
    REQUIRE(std::filesystem::exists(out / "pinned" / "audio" / "autoencoder" / "hybrid_10cb.json"));

    const auto global = ReadRaw(out / "pinned" / "global.raw.arrow");
    CHECK(HasRaw(global, "emb.audio0"));
    CHECK(HasRaw(global, "emb.audio1"));
    CHECK(HasRaw(global, "emb.text"));
    CHECK(HasRaw(global, "head.audio"));
    CHECK(HasRaw(global, "head.text"));
    CHECK(HasRaw(global, "queries"));
    CHECK(HasRaw(global, "out_norm"));

    const auto l0 = ReadNvfp4(out / "pinned" / "layer_0.nvfp4.arrow");
    CHECK(HasRecord(l0, "l0.mlp_gate"));
    CHECK(HasRecord(l0, "l0.mlp_up"));
    CHECK(HasRecord(l0, "l0.mlp_down"));
    const auto l0raw = ReadRaw(out / "pinned" / "layer_0.raw.arrow");
    CHECK(HasRaw(l0raw, "l0.attn_norm"));
    CHECK(HasRaw(l0raw, "l0.ffn_norm"));

    const auto l1 = ReadNvfp4(out / "pinned" / "layer_1.nvfp4.arrow");
    CHECK(HasRecord(l1, "l1.gdn_qkv"));
    CHECK(HasRecord(l1, "l1.gdn_z"));
    CHECK(HasRecord(l1, "l1.gdn_a"));
    CHECK(HasRecord(l1, "l1.gdn_b"));
    CHECK(HasRecord(l1, "l1.gdn_wo"));
    CHECK(HasRecord(l1, "l1.latent_down"));
    CHECK(HasRecord(l1, "l1.router"));
    CHECK(HasRecord(l1, "l1.latent_up"));
    const auto l1raw = ReadRaw(out / "pinned" / "layer_1.raw.arrow");
    CHECK(HasRaw(l1raw, "l1.gdn_conv"));
    CHECK(HasRaw(l1raw, "l1.gdn_A_log"));
    CHECK(HasRaw(l1raw, "l1.gdn_dt_bias"));
    CHECK(HasRaw(l1raw, "l1.gdn_out_weight"));
    CHECK(HasRaw(l1raw, "l1.router_bias"));

    const auto l3 = ReadNvfp4(out / "pinned" / "layer_3.nvfp4.arrow");
    CHECK(HasRecord(l3, "l3.attn_q_gate"));
    CHECK(HasRecord(l3, "l3.attn_k"));
    CHECK(HasRecord(l3, "l3.attn_v"));
    CHECK(HasRecord(l3, "l3.attn_o"));
    // q/k rows are permuted from interleaved RoPE pairs to rotate_half pairs.
    const auto qg = std::find_if(l3.begin(), l3.end(),
                                 [](const auto &r) {
                                     return r.name == "l3.attn_q_gate";
                                 });
    REQUIRE(qg != l3.end());
    const auto source_w = Bf16(64 * 64);
    for (int j = 0; j < 8; ++j) {
        const float even = DequantAt(*qg, static_cast<int64_t>(j) * 64);
        const float odd = DequantAt(*qg, static_cast<int64_t>(8 + j) * 64);
        // NVFP4 has 4-bit mantissas; 0.0625 is one quantization step at
        // this fixture's magnitude, so compare within one step.
        CHECK(std::fabs(even - Bf16At(source_w, static_cast<size_t>(2 * j) * 64)) <
              0.1f);
        CHECK(std::fabs(odd -
                        Bf16At(source_w, static_cast<size_t>(2 * j + 1) * 64)) <
              0.1f);
    }
    const auto l3raw = ReadRaw(out / "pinned" / "layer_3.raw.arrow");
    CHECK(HasRaw(l3raw, "l3.attn_q_norm"));
    CHECK(HasRaw(l3raw, "l3.attn_k_norm"));

    for (int l = 1; l < 4; ++l) {
        for (int e = 0; e < 4; ++e) {
            const auto ep = out / "experts" / ("layer_" + std::to_string(l)) /
                            ("exp_" + std::to_string(e) + ".arrow");
            REQUIRE(std::filesystem::exists(ep));
            auto batch = lsxcommon::ReadRecordBatchFromFile(ep);
            REQUIRE(batch.ok());
            auto expert = lsxcommon::ExpertSchema::UnpackBatch(*batch);
            INFO(expert.status().ToString());
            REQUIRE(expert.ok());
            CHECK(expert->dtype == "NVFP4");
            CHECK(expert->w1_packed.size() == 64 * 16 / 2);
            CHECK(expert->w2_packed.size() == 16 * 64 / 2);
            CHECK(expert->w1_scales.size() == 64 * 16 / 16);
            CHECK(expert->w2_scales.size() == 16 * 64 / 16);
        }
    }

    std::ifstream idx(out / "model.index.json");
    const std::string index((std::istreambuf_iterator<char>(idx)),
                            std::istreambuf_iterator<char>());
    CHECK(index.find("\"model_type\": \"zonos3-small\"") != std::string::npos);
    CHECK(index.find("\"num_layers\": 4") != std::string::npos);
    CHECK(index.find("\"tokenizer_kind\": 16") != std::string::npos);
    CHECK(index.find("\"deferred\"") != std::string::npos);
    CHECK(index.find("refcomp") != std::string::npos);
}

#pragma once

// Shared synthetic ZONOS3 checkpoint for the loader/model tests. The
// converter test owns an equivalent builder; both use the family-neutral
// synthtest primitives and the same tiny geometry.

#include "lsxcommon/byte_unicode.h"
#include "test_synth_checkpoint.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace zonostest {

namespace fs = std::filesystem;

struct Synthetic {
    fs::path root;
    fs::path params;
    fs::path weights;
};

inline std::string JsonEscape(const std::string &s)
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

inline std::vector<uint8_t> Bf16(int64_t n, float scale = 1.0f)
{
    return synthtest::MakeBf16Values(n, [scale](int64_t i) {
        return scale * static_cast<float>((i % 17) - 8) / 16.0f;
    });
}

inline std::vector<uint8_t> F32(int64_t n, float scale = 1.0f)
{
    return synthtest::MakeF32Values(n, [scale](int64_t i) {
        return scale * static_cast<float>((i % 13) - 6) / 8.0f;
    });
}

inline std::vector<uint8_t> U8(int64_t n)
{
    std::vector<uint8_t> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
        out[static_cast<size_t>(i)] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
    return out;
}

inline void WriteTokenizer(const fs::path &path)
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

inline Synthetic MakeSynthetic(const fs::path &root)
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
    WriteTokenizer(root / "lm" / "zonos3" / "tokenizer.json");

    std::vector<synthtest::FakeTensor> t;
    auto add = [&](const std::string &name, const std::string &dtype,
                   std::vector<int64_t> shape, std::vector<uint8_t> data) {
        t.push_back(synthtest::FakeTensor{name, dtype, std::move(shape),
                                          std::move(data)});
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

} // namespace zonostest

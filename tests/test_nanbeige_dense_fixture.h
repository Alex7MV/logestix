#pragma once

// Shared fixture builder for the Nanbeige4.3-3B converter / loader / model /
// kernel / tool-framing tests. Tensor-writing primitives live in the
// family-neutral test_synth_checkpoint.h (suite-autonomy invariant) and are
// re-exported under nbtest.
//
// The synthetic checkpoint reproduces the SHAPE of the real one:
//   * a LOOPED dense decoder (num_loops = 2 over every physical layer), with
//     rectangular attention (heads*head_dim != hidden_size, q 6:2 GQA);
//   * separate q/k/v and gate/up/down projections (the source does not fuse);
//   * untied embed_tokens / lm_head, BF16 source, SwiGLU, RMSNorm;
//   * a SentencePiece-BPE tokenizer.model (byte fallback + a merge) plus the
//     seven checkpoint added tokens at ids 265..271, mirroring the real
//     checkpoint's added_tokens_decoder.

#include "test_synth_checkpoint.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace nbtest {

using synthtest::FakeTensor;
using synthtest::MakeBf16;
using synthtest::MakeBf16Values;
using synthtest::TensorNamesIn;
using synthtest::WriteSafetensors;

struct NanbeigeTestConfig {
    int hidden_size = 64;
    int intermediate_size = 128;
    int vocab_size = 270;           // 263 SP pieces + 7 added tokens
    int num_layers = 2;
    int num_loops = 2;
    int num_attention_heads = 6;
    int num_key_value_heads = 2;
    int head_dim = 16;              // q = 96 != hidden 64, like the real model
    double rms_norm_eps = 1e-5;
    double rope_theta = 120000000.0;
    int bos_id = 263;               // <|im_start|>
    int eos_id = 264;               // <|im_end|>
    int pad_id = 0;                 // <unk>
    int max_position_embeddings = 524288;
};

inline const NanbeigeTestConfig &TestCfg()
{
    static NanbeigeTestConfig cfg;
    return cfg;
}

inline int QSize() { return TestCfg().num_attention_heads * TestCfg().head_dim; }
inline int KVSize() { return TestCfg().num_key_value_heads * TestCfg().head_dim; }

// The seven added tokens of the checkpoint, at the synthetic ids right above
// the 263 SentencePiece pieces (the real checkpoint has 166100 pieces and the
// same seven tokens at 166100..166106).
struct MarkerSpec {
    const char *content;
    int32_t id;
    bool special;
};

inline const std::vector<MarkerSpec> &Markers()
{
    static const std::vector<MarkerSpec> v = {
        {"<|im_start|>", 263, true},
        {"<|im_end|>", 264, true},
        {"<|endoftext|>", 265, true},
        {"<think>", 266, false},
        {"</think>", 267, false},
        {"<tool_call>", 268, false},
        {"</tool_call>", 269, false},
    };
    return v;
}

inline int32_t MarkerId(const std::string &content)
{
    for (const auto &m : Markers())
        if (content == m.content) return m.id;
    return -1;
}

inline std::string ConfigJson()
{
    const auto &c = TestCfg();
    return std::string("{\n") +
           "  \"architectures\": [\"NanbeigeForCausalLM\"],\n" +
           "  \"model_type\": \"nanbeige\",\n" +
           "  \"attention_bias\": false,\n" +
           "  \"attention_dropout\": 0.0,\n" +
           "  \"bos_token_id\": " + std::to_string(c.bos_id) + ",\n" +
           "  \"eos_token_id\": " + std::to_string(c.eos_id) + ",\n" +
           "  \"pad_token_id\": " + std::to_string(c.pad_id) + ",\n" +
           "  \"head_dim\": " + std::to_string(c.head_dim) + ",\n" +
           "  \"hidden_act\": \"silu\",\n" +
           "  \"hidden_size\": " + std::to_string(c.hidden_size) + ",\n" +
           "  \"intermediate_size\": " + std::to_string(c.intermediate_size) + ",\n" +
           "  \"max_position_embeddings\": " + std::to_string(c.max_position_embeddings) + ",\n" +
           "  \"num_attention_heads\": " + std::to_string(c.num_attention_heads) + ",\n" +
           "  \"num_hidden_layers\": " + std::to_string(c.num_layers) + ",\n" +
           "  \"num_key_value_heads\": " + std::to_string(c.num_key_value_heads) + ",\n" +
           "  \"num_loops\": " + std::to_string(c.num_loops) + ",\n" +
           "  \"loop_loss_weights\": [],\n" +
           "  \"skip_loop_final_norm\": false,\n" +
           "  \"rms_norm_eps\": 1e-5,\n" +
           "  \"rope_scaling\": null,\n" +
           "  \"rope_theta\": 120000000,\n" +
           "  \"tie_word_embeddings\": false,\n" +
           "  \"torch_dtype\": \"bfloat16\",\n" +
           "  \"vocab_size\": " + std::to_string(c.vocab_size) + "\n" +
           "}\n";
}

inline std::string TokenizerConfigJson()
{
    std::string s = "{\n  \"added_tokens_decoder\": {\n";
    bool first = true;
    for (const auto &m : Markers()) {
        if (!first) s += ",\n";
        first = false;
        s += "    \"" + std::to_string(m.id) + "\": {\"content\": \"" +
             m.content + "\", \"special\": " +
             (m.special ? "true" : "false") + "}";
    }
    s += "\n  }\n}\n";
    return s;
}

// ── Minimal SentencePiece ModelProto writer for the synthetic fixture ─────
//
// The repo's SentencePiece bridge parses a real protobuf; a JSON stand-in
// would not exercise it. The writer below emits exactly the fields the bridge
// reads: pieces (field 1), trainer_spec.model_type=2 + byte_fallback (field 2),
// normalizer_spec identity/dummy-prefix/escape (field 3).

inline void PbVarint(std::string &out, uint64_t v)
{
    while (v >= 0x80) {
        out.push_back(static_cast<char>((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back(static_cast<char>(v));
}

inline void PbTag(std::string &out, uint32_t field, uint32_t wire)
{
    PbVarint(out, (static_cast<uint64_t>(field) << 3) | wire);
}

inline void PbLen(std::string &out, uint32_t field, const std::string &bytes)
{
    PbTag(out, field, 2);
    PbVarint(out, bytes.size());
    out += bytes;
}

inline std::string PbPiece(const std::string &piece, float score, uint32_t type)
{
    std::string p;
    PbLen(p, 1, piece);
    PbTag(p, 2, 5);
    uint32_t bits;
    std::memcpy(&bits, &score, 4);
    for (int i = 0; i < 4; ++i)
        p.push_back(static_cast<char>((bits >> (8 * i)) & 0xff));
    PbTag(p, 3, 0);
    PbVarint(p, type);
    return p;
}

inline std::string SentencePieceModelBytes()
{
    std::string model;
    auto add = [&](const std::string &piece, float score, uint32_t type) {
        PbLen(model, 1, PbPiece(piece, score, type));
    };
    add("<unk>", 0.0f, 2);   // unknown
    add("<s>", 0.0f, 3);     // control
    add("</s>", 0.0f, 3);    // control
    char hex[8];
    for (int b = 0; b < 256; ++b) {
        std::snprintf(hex, sizeof(hex), "<0x%02X>", b);
        add(hex, 0.0f, 6);   // byte fallback
    }
    // Single-codepoint pieces + one merge so the BPE table is non-empty and
    // the merge deterministically wins on "hi".
    add("h", -1.0f, 1);
    add("i", -1.0f, 1);
    add("hi", -2.0f, 1);
    add("\xE2\x96\x81", 0.0f, 1);  // U+2581 word marker

    std::string trainer;
    PbTag(trainer, 3, 0);
    PbVarint(trainer, 2);   // model_type = BPE
    PbTag(trainer, 35, 0);
    PbVarint(trainer, 1);   // byte_fallback
    PbLen(model, 2, trainer);

    std::string norm;
    PbLen(norm, 1, "identity");
    PbTag(norm, 3, 0);
    PbVarint(norm, 1);      // add_dummy_prefix
    PbTag(norm, 5, 0);
    PbVarint(norm, 1);      // escape_whitespaces
    PbLen(model, 3, norm);
    return model;
}

inline int SentencePiecePieceCount()
{
    return 3 + 256 + 4;  // specials + byte fallback + h/i/hi/▁ = 263
}

inline std::vector<FakeTensor> BuildSyntheticNanbeigeModel()
{
    const auto &c = TestCfg();
    const int H = c.hidden_size;
    const int I = c.intermediate_size;
    const int V = c.vocab_size;
    const int Q = QSize();
    const int KV = KVSize();

    auto w = [](int64_t n, uint32_t salt) {
        return MakeBf16Values(n, [salt](int64_t i) {
            const uint32_t h =
                static_cast<uint32_t>(i) * 2654435761u + salt * 97u;
            return (static_cast<float>(h % 2001u) / 1000.0f - 1.0f) * 0.05f;
        });
    };
    auto normv = [](int64_t n, uint32_t salt) {
        return MakeBf16Values(n, [salt](int64_t i) {
            const uint32_t h = static_cast<uint32_t>(i) * 40503u + salt;
            return 0.95f + static_cast<float>(h % 101u) / 1000.0f;
        });
    };

    std::vector<FakeTensor> t;
    t.push_back({"model.embed_tokens.weight", "BF16", {V, H},
                 w(static_cast<int64_t>(V) * H, 11)});
    t.push_back({"lm_head.weight", "BF16", {V, H},
                 w(static_cast<int64_t>(V) * H, 12)});
    t.push_back({"model.norm.weight", "BF16", {H}, normv(H, 13)});

    for (int L = 0; L < c.num_layers; ++L) {
        const std::string lp = "model.layers." + std::to_string(L) + ".";
        t.push_back({lp + "input_layernorm.weight", "BF16", {H},
                     normv(H, 100 + L)});
        t.push_back({lp + "post_attention_layernorm.weight", "BF16", {H},
                     normv(H, 200 + L)});
        const uint32_t s = 1000 + 100 * static_cast<uint32_t>(L);
        t.push_back({lp + "self_attn.q_proj.weight", "BF16", {Q, H},
                     w(static_cast<int64_t>(Q) * H, s + 1)});
        t.push_back({lp + "self_attn.k_proj.weight", "BF16", {KV, H},
                     w(static_cast<int64_t>(KV) * H, s + 2)});
        t.push_back({lp + "self_attn.v_proj.weight", "BF16", {KV, H},
                     w(static_cast<int64_t>(KV) * H, s + 3)});
        t.push_back({lp + "self_attn.o_proj.weight", "BF16", {H, Q},
                     w(static_cast<int64_t>(H) * Q, s + 4)});
        t.push_back({lp + "mlp.gate_proj.weight", "BF16", {I, H},
                     w(static_cast<int64_t>(I) * H, s + 5)});
        t.push_back({lp + "mlp.up_proj.weight", "BF16", {I, H},
                     w(static_cast<int64_t>(I) * H, s + 6)});
        t.push_back({lp + "mlp.down_proj.weight", "BF16", {H, I},
                     w(static_cast<int64_t>(H) * I, s + 7)});
    }
    return t;
}

inline void WriteConfig(const std::filesystem::path &dir)
{
    std::ofstream f(dir / "config.json");
    f << ConfigJson();
}

inline void WriteTokenizerConfig(const std::filesystem::path &dir)
{
    std::ofstream f(dir / "tokenizer_config.json");
    f << TokenizerConfigJson();
}

inline void WriteTokenizerModel(const std::filesystem::path &dir)
{
    std::ofstream f(dir / "tokenizer.model", std::ios::binary);
    const std::string bytes = SentencePieceModelBytes();
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

inline void WriteSyntheticCheckpoint(const std::filesystem::path &dir)
{
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    WriteSafetensors(dir, "model.safetensors", BuildSyntheticNanbeigeModel());
    WriteConfig(dir);
    WriteTokenizerConfig(dir);
    WriteTokenizerModel(dir);
}

} // namespace nbtest

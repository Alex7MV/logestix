#pragma once

// Synthetic Qwen4-35B-A3B checkpoint fixture. Suite-local on purpose: the
// suite guard forbids one family's tests borrowing another family's fixture, so
// this file re-exports the family-NEUTRAL primitives from
// test_synth_checkpoint.h and reuses the qwen4_exp *builder* only for the parts
// whose tensor inventory is identical (it is: the module graph is the same).
//
// What this fixture changes from the qwen4_exp one, and why each matters:
//   * ple_embed_dim 2048 with 8 heads per n-gram -> PLE head_dim 128 (the real
//     member's), so the gather width and the PLE inject geometry are exercised
//     at this member's shape;
//   * make_ngram_vocab_size_divisible_by 512, so the row-space arithmetic is
//     driven by 512 and not by the sibling's 128;
//   * a tokenizer-compat/ subdirectory holding tokenizer.json and
//     chat_template.jinja, because that is where the real checkpoint keeps them
//     and the converter must copy both into the artifact.
//
// Geometry deliberately stays at fixture scale (4 layers, 8 experts), so the
// converter's frozen gates have to be relaxed with
// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY — the same discipline every other family
// follows.

#include "test_synth_checkpoint.h"

#include "lsxcommon/qwen_moe_exp_convert.h"
#include "qwen_moe_v4_constants.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen_moe_v4_test {

namespace fs = std::filesystem;

using synthtest::FakeTensor;
using synthtest::MakeBf16;
using synthtest::MakeBf16Values;
using synthtest::MakeF32Values;
using synthtest::WriteSafetensors;

struct V4TestConfig {
    // Dense backbone: the shared qwen hybrid layout the kernels expect at
    // fixture scale, with the v4 member's head geometry where it is free.
    int hidden_size = 64;
    int vocab_size = 64;
    int num_layers = 4;
    std::vector<std::string> layer_types = {
        "linear_attention", "linear_attention", "linear_attention",
        "full_attention"};
    int num_attention_heads = 4;
    int num_key_value_heads = 1;
    int head_dim = 32;
    int linear_num_key_heads = 2;
    int linear_num_value_heads = 4;
    int linear_key_head_dim = 8;
    int linear_value_head_dim = 8;
    int linear_conv_kernel_dim = 4;

    // MoE.
    int num_experts = 8;
    int num_experts_per_tok = 2;
    int moe_intermediate_size = 16;
    int shared_expert_intermediate_size = 16;

    // Hyper-connections: the v4 member's lowrank is 256 at hidden 2048; at
    // fixture scale 8 keeps the same "lowrank << hc*hidden" relationship.
    int hc_count = 2;
    int hc_lowrank = 8;

    // QSA indexer.
    int indexer_n_heads = 2;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 8;
    int indexer_budget = 8;
    int indexer_compress_ratio = 2;

    // PLE: 16 heads x 128 dims on the real member. At fixture scale the same
    // 16-head shape makes head_dim = ple_embed_dim / 16, so ple_embed_dim 128
    // gives head_dim 8 while keeping the 16-head hash table.
    int ngram_size = 3;
    int heads_per_ngram = 8;              // -> 16 heads
    int ple_embed_dim = 128;              // -> head_dim 8 at 16 heads
    int ple_conv_kernel_size = 4;
    int split_ngram_parts = 2;
    // Small enough that the padded row space is a few thousand rows: the
    // fixture writes real shard files of exactly padded/split_parts rows, so
    // the loader's shard arithmetic is exercised against real byte counts.
    int64_t ngram_vocab_size_base = 1000;
    int64_t make_ngram_vocab_size_divisible_by = 512;
    int64_t seed = 1234;
    std::vector<int> ple_layer_ids = {2};  // 1-based; tensors under layers.1
    int eos_token_id = 7;
    // Tokenizer files in a subdirectory, as the real release ships them.
    bool tokenizer_compat_subdir = true;
};

inline const V4TestConfig &V4Cfg()
{
    static V4TestConfig cfg;
    return cfg;
}

inline fs::path WriteConfig(const fs::path &dir,
                            int64_t make_ngram_divisor = -1)
{
    const auto &c = V4Cfg();
    const int64_t divisor =
        make_ngram_divisor > 0 ? make_ngram_divisor
                               : c.make_ngram_vocab_size_divisible_by;
    std::string layer_types = "[";
    for (size_t i = 0; i < c.layer_types.size(); ++i) {
        if (i) layer_types += ",";
        layer_types += "\"" + c.layer_types[i] + "\"";
    }
    layer_types += "]";
    std::string ple_ids = "[";
    for (size_t i = 0; i < c.ple_layer_ids.size(); ++i) {
        if (i) ple_ids += ",";
        ple_ids += std::to_string(c.ple_layer_ids[i]);
    }
    ple_ids += "]";

    std::string json =
        "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],"
        "\"model_type\":\"qwen4_moe\","
        "\"eos_token_id\":" + std::to_string(c.eos_token_id) + ","
        "\"text_config\":{"
        "\"model_type\":\"qwen4_moe_text\""
        ",\"hidden_size\":" + std::to_string(c.hidden_size) +
        ",\"num_hidden_layers\":" + std::to_string(c.num_layers) +
        ",\"vocab_size\":" + std::to_string(c.vocab_size) +
        ",\"num_attention_heads\":" + std::to_string(c.num_attention_heads) +
        ",\"num_key_value_heads\":" + std::to_string(c.num_key_value_heads) +
        ",\"head_dim\":" + std::to_string(c.head_dim) +
        ",\"linear_num_key_heads\":" + std::to_string(c.linear_num_key_heads) +
        ",\"linear_num_value_heads\":" +
        std::to_string(c.linear_num_value_heads) +
        ",\"linear_key_head_dim\":" + std::to_string(c.linear_key_head_dim) +
        ",\"linear_value_head_dim\":" +
        std::to_string(c.linear_value_head_dim) +
        ",\"linear_conv_kernel_dim\":" +
        std::to_string(c.linear_conv_kernel_dim) +
        ",\"rms_norm_eps\":1e-06"
        ",\"partial_rotary_factor\":0.25"
        ",\"rope_theta\":10000000.0"
        ",\"layer_types\":" + layer_types +
        ",\"num_experts\":" + std::to_string(c.num_experts) +
        ",\"num_experts_per_tok\":" + std::to_string(c.num_experts_per_tok) +
        ",\"moe_intermediate_size\":" +
        std::to_string(c.moe_intermediate_size) +
        ",\"shared_expert_intermediate_size\":" +
        std::to_string(c.shared_expert_intermediate_size) +
        ",\"output_gate_type\":\"sigmoid\""
        ",\"output_router_logits\":false"
        ",\"hidden_act\":\"silu\""
        ",\"eos_token_id\":" + std::to_string(c.eos_token_id) +
        ",\"hc_count\":" + std::to_string(c.hc_count) +
        ",\"hc_lowrank\":" + std::to_string(c.hc_lowrank) +
        ",\"indexer_n_heads\":" + std::to_string(c.indexer_n_heads) +
        ",\"indexer_kv_heads\":" + std::to_string(c.indexer_kv_heads) +
        ",\"indexer_head_dim\":" + std::to_string(c.indexer_head_dim) +
        ",\"indexer_budget\":" + std::to_string(c.indexer_budget) +
        ",\"indexer_compress_ratio\":" +
        std::to_string(c.indexer_compress_ratio) +
        ",\"ngram_size\":" + std::to_string(c.ngram_size) +
        ",\"heads_per_ngram\":" + std::to_string(c.heads_per_ngram) +
        ",\"ple_embed_dim\":" + std::to_string(c.ple_embed_dim) +
        ",\"ple_conv_kernel_size\":" + std::to_string(c.ple_conv_kernel_size) +
        ",\"ple_layer_ids\":" + ple_ids +
        ",\"split_ngram_parts\":" + std::to_string(c.split_ngram_parts) +
        ",\"ngram_vocab_size_base\":" +
        std::to_string(c.ngram_vocab_size_base) +
        ",\"make_ngram_vocab_size_divisible_by\":" +
        std::to_string(divisor) +
        ",\"seed\":" + std::to_string(c.seed) +
        ",\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":1e7,"
        "\"partial_rotary_factor\":0.25}"
        "}}";
    std::ofstream f(dir / "config.json");
    f << json;
    f.close();
    return dir / "config.json";
}

inline int64_t FindNthPrimeAfter(int64_t start, int64_t count)
{
    auto is_prime = [](int64_t v) {
        if (v < 2) return false;
        if (v % 2 == 0) return v == 2;
        for (int64_t d = 3; d * d <= v; d += 2)
            if (v % d == 0) return false;
        return true;
    };
    int64_t p = start;
    for (int64_t i = 0; i < count; ++i) {
        ++p;
        while (!is_prime(p)) ++p;
    }
    return p;
}

// Padded PLE row space and rows per shard, computed exactly as
// qwen_moe_exp::ComputePleMeta does (smallest multiple of the divisor covering
// the per-head prime total).
struct PleSpace {
    int heads = 0;
    int head_dim = 0;
    int64_t total_rows = 0;
    int64_t padded_rows = 0;
    int64_t rows_per_shard = 0;
};

inline PleSpace Space()
{
    const auto &c = V4Cfg();
    PleSpace s;
    s.heads = (c.ngram_size - 1) * c.heads_per_ngram;
    s.head_dim = c.ple_embed_dim / s.heads;
    s.total_rows = 0;
    for (int h = 0; h < s.heads; ++h)
        s.total_rows += FindNthPrimeAfter(c.ngram_vocab_size_base - 1, h + 1);
    const int64_t div = c.make_ngram_vocab_size_divisible_by;
    s.padded_rows = (s.total_rows + div - 1) / div * div;
    s.rows_per_shard = s.padded_rows / c.split_ngram_parts;
    return s;
}

// Tensor inventory of a qwen4_moe checkpoint at fixture scale. Same shape of
// inventory as the real release: GDN or QSA per layer, attn+mlp
// hyper-connections, a MoE block on every layer, PLE projections + n-gram
// shards on layer 1, plus the decoys the converter must classify (MTP, vision).
inline std::vector<FakeTensor> BuildTensors()
{
    const auto &c = V4Cfg();
    const int H = c.hidden_size;
    const int V = c.vocab_size;
    const int E = c.num_experts;
    const int I = c.moe_intermediate_size;
    const int SI = c.shared_expert_intermediate_size;
    const int HC = c.hc_count;
    const int HCH = H * HC;
    const int LR = c.hc_lowrank;

    const int KD = c.linear_num_key_heads * c.linear_key_head_dim;
    const int VD = c.linear_num_value_heads * c.linear_value_head_dim;
    const int CD = KD * 2 + VD;
    const int NH = c.num_attention_heads * c.head_dim * 2;  // gate doubled
    const int KV = c.num_key_value_heads * c.head_dim;
    const int IDX = (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim;
    const int PLE_HEADS = (c.ngram_size - 1) * c.heads_per_ngram;
    const int PLE_HDIM = c.ple_embed_dim / PLE_HEADS;

    auto weight_pattern = [](int64_t i) {
        return ((static_cast<float>(i * 37 % 251)) / 251.0f) - 0.5f;
    };

    std::vector<FakeTensor> t;
    t.push_back({"model.language_model.embed_tokens.weight", "BF16", {V, H},
                 MakeBf16(V * H)});
    t.push_back({"lm_head.weight", "BF16", {V, H}, MakeBf16(V * H)});
    t.push_back({"model.language_model.hyper_connection_mixer.hc_norm.weight",
                 "BF16", {HCH}, MakeBf16(HCH)});
    t.push_back(
        {"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
         "BF16", {LR, HCH},
         MakeBf16Values(static_cast<int64_t>(LR) * HCH, weight_pattern)});
    t.push_back(
        {"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
         "BF16", {HCH, LR},
         MakeBf16Values(static_cast<int64_t>(HCH) * LR, weight_pattern)});

    for (int l = 0; l < c.num_layers; ++l) {
        const std::string lp =
            "model.language_model.layers." + std::to_string(l) + ".";
        const bool full = c.layer_types[static_cast<size_t>(l)] == "full_attention";

        if (full) {
            const auto fa = lp + "self_attn.";
            t.push_back({fa + "q_proj.weight", "BF16", {NH, H}, MakeBf16(NH * H)});
            t.push_back({fa + "k_proj.weight", "BF16", {KV, H}, MakeBf16(KV * H)});
            t.push_back({fa + "v_proj.weight", "BF16", {KV, H}, MakeBf16(KV * H)});
            t.push_back({fa + "o_proj.weight", "BF16",
                         {H, c.num_attention_heads * c.head_dim},
                         MakeBf16(H * c.num_attention_heads * c.head_dim)});
            t.push_back({fa + "q_norm.weight", "BF16", {c.head_dim},
                         MakeBf16(c.head_dim)});
            t.push_back({fa + "k_norm.weight", "BF16", {c.head_dim},
                         MakeBf16(c.head_dim)});
            t.push_back({fa + "indexer.index_qk_proj.weight", "BF16", {IDX, H},
                         MakeBf16(IDX * H)});
            t.push_back({fa + "indexer.q_layernorm.weight", "BF16",
                         {c.indexer_head_dim}, MakeBf16(c.indexer_head_dim)});
            t.push_back({fa + "indexer.k_layernorm.weight", "BF16",
                         {c.indexer_head_dim}, MakeBf16(c.indexer_head_dim)});
        } else {
            const auto la = lp + "linear_attn.";
            t.push_back({la + "in_proj_qkv.weight", "BF16", {CD, H},
                         MakeBf16(CD * H)});
            t.push_back({la + "in_proj_a.weight", "BF16",
                         {c.linear_num_value_heads, H},
                         MakeBf16(c.linear_num_value_heads * H)});
            t.push_back({la + "in_proj_b.weight", "BF16",
                         {c.linear_num_value_heads, H},
                         MakeBf16(c.linear_num_value_heads * H)});
            t.push_back({la + "in_proj_z.weight", "BF16", {VD, H},
                         MakeBf16(VD * H)});
            t.push_back({la + "out_proj.weight", "BF16", {H, VD},
                         MakeBf16(H * VD)});
            t.push_back({la + "conv1d.weight", "BF16",
                         {CD, c.linear_conv_kernel_dim},
                         MakeBf16(CD * c.linear_conv_kernel_dim)});
            t.push_back({la + "norm.weight", "BF16",
                         {c.linear_value_head_dim},
                         MakeBf16(c.linear_value_head_dim)});
            t.push_back({la + "A_log", "F32", {c.linear_num_value_heads},
                         MakeF32Values(c.linear_num_value_heads,
                                       [](int64_t i) {
                                           return static_cast<float>(i) * 0.5f + 1.0f;
                                       })});
            t.push_back({la + "dt_bias", "F32", {c.linear_num_value_heads},
                         MakeF32Values(c.linear_num_value_heads,
                                       [](int64_t i) {
                                           return static_cast<float>(i) * 0.1f;
                                       })});
        }

        for (const char *which :
             {"attn_hyper_connection", "mlp_hyper_connection"}) {
            const auto hp = lp + which + ".";
            t.push_back({hp + "hc_norm.weight", "BF16", {HCH}, MakeBf16(HCH)});
            t.push_back({hp + "input_mix_weight_down.weight", "BF16", {LR, HCH},
                         MakeBf16Values(static_cast<int64_t>(LR) * HCH,
                                        weight_pattern)});
            t.push_back({hp + "input_mix_weight_up.weight", "BF16", {HCH, LR},
                         MakeBf16Values(static_cast<int64_t>(HCH) * LR,
                                        weight_pattern)});
            t.push_back({hp + "block_inject_weight.weight", "BF16", {HC, HCH},
                         MakeBf16Values(static_cast<int64_t>(HC) * HCH,
                                        weight_pattern)});
        }

        t.push_back({lp + "mlp.gate.weight", "BF16", {E, H},
                     MakeBf16Values(E * H, weight_pattern)});
        t.push_back({lp + "mlp.experts.gate_up_proj", "BF16", {E, 2 * I, H},
                     MakeBf16Values(static_cast<int64_t>(E) * 2 * I * H,
                                    weight_pattern)});
        t.push_back({lp + "mlp.experts.down_proj", "BF16", {E, H, I},
                     MakeBf16Values(static_cast<int64_t>(E) * H * I,
                                    weight_pattern)});
        t.push_back({lp + "mlp.shared_expert.gate_proj.weight", "BF16", {SI, H},
                     MakeBf16Values(SI * H, weight_pattern)});
        t.push_back({lp + "mlp.shared_expert.up_proj.weight", "BF16", {SI, H},
                     MakeBf16Values(SI * H, weight_pattern)});
        t.push_back({lp + "mlp.shared_expert.down_proj.weight", "BF16", {H, SI},
                     MakeBf16Values(H * SI, weight_pattern)});
        t.push_back({lp + "mlp.shared_expert_gate.weight", "BF16", {1, H},
                     MakeBf16Values(H, [](int64_t i) {
                         return -0.5f + static_cast<float>(i) * 0.01f;
                     })});

        if (l == 1) {
            const auto pp = lp + "ple.";
            t.push_back({pp + "key_proj.weight", "BF16", {HCH, c.ple_embed_dim},
                         MakeBf16Values(
                             static_cast<int64_t>(HCH) * c.ple_embed_dim,
                             weight_pattern)});
            t.push_back({pp + "value_proj.weight", "BF16", {H, c.ple_embed_dim},
                         MakeBf16Values(
                             static_cast<int64_t>(H) * c.ple_embed_dim,
                             weight_pattern)});
            t.push_back({pp + "norm_key.weight", "BF16", {HCH}, MakeBf16(HCH)});
            t.push_back({pp + "norm_query.weight", "BF16", {HCH}, MakeBf16(HCH)});
            t.push_back({pp + "norm_conv.weight", "BF16", {HCH}, MakeBf16(HCH)});
            t.push_back({pp + "conv1d.weight", "BF16",
                         {HCH, 1, c.ple_conv_kernel_size},
                         MakeBf16(HCH * c.ple_conv_kernel_size)});
            // Real shard shape: rows_per_shard rows of head_dim BF16 columns,
            // the same partition the real release ships (1250028 x 128 there).
            const PleSpace space = Space();
            const int64_t rows = space.rows_per_shard;
            for (int s = 0; s < c.split_ngram_parts; ++s) {
                t.push_back({pp + "ple_embedding.ngram_embedding.shard_" +
                                 std::to_string(s) + ".weight",
                             "BF16", {rows, PLE_HDIM},
                             MakeBf16(rows * PLE_HDIM)});
            }
            const int64_t vb = c.ngram_vocab_size_base;
            std::vector<int64_t> sizes;
            for (int h = 0; h < PLE_HEADS; ++h)
                sizes.push_back(FindNthPrimeAfter(vb - 1, h + 1));
            std::vector<int64_t> offs;
            int64_t tot = 0;
            for (int64_t s : sizes) {
                offs.push_back(tot);
                tot += s;
            }
            {
                const uint64_t kMask = ~0ull;
                const uint64_t kGamma = 0x9E3779B97F4A7C15ull;
                const uint64_t kM1 = 0xBF58476D1CE4E5B9ull;
                const uint64_t kM2 = 0x94D049BB133111EBull;
                auto sm64 = [&](uint64_t v) {
                    v = (v + kGamma) & kMask;
                    v = ((v ^ (v >> 30)) * kM1) & kMask;
                    v = ((v ^ (v >> 27)) * kM2) & kMask;
                    return (v ^ (v >> 31)) & kMask;
                };
                const int64_t max_long = std::numeric_limits<int64_t>::max();
                const int64_t half = std::max<int64_t>(1, (max_long / V) / 2);
                const int64_t base = c.seed;  // ple_layer_index 0
                std::vector<int64_t> mult;
                for (int i = 0; i < c.ngram_size; ++i) {
                    const uint64_t v = static_cast<uint64_t>(base) +
                                       kGamma * static_cast<uint64_t>(i + 1);
                    mult.push_back(static_cast<int64_t>(
                        2 * (sm64(v) % static_cast<uint64_t>(half)) + 1));
                }
                std::vector<uint8_t> raw(mult.size() * 8);
                std::memcpy(raw.data(), mult.data(), raw.size());
                t.push_back({pp + "ple_embedding.layer_multipliers", "I64",
                             {static_cast<int64_t>(mult.size())},
                             std::move(raw)});
            }
            std::vector<uint8_t> raw_off(offs.size() * 8);
            std::memcpy(raw_off.data(), offs.data(), raw_off.size());
            t.push_back({pp + "ple_embedding.ngram_heads_offsets", "I64",
                         {static_cast<int64_t>(offs.size())},
                         std::move(raw_off)});
            std::vector<uint8_t> raw_sz(sizes.size() * 8);
            std::memcpy(raw_sz.data(), sizes.data(), raw_sz.size());
            t.push_back({pp + "ple_embedding.ngram_heads_vocab_sizes", "I64",
                         {static_cast<int64_t>(sizes.size())},
                         std::move(raw_sz)});
        }
    }

    // Decoys: the vision tower is skipped and counted, MTP is stored and never
    // applied.
    t.push_back({"model.visual.blocks.0.attn.qkv.weight", "BF16", {H, H},
                 MakeBf16(H * H)});
    t.push_back({"model.visual.blocks.0.norm1.weight", "BF16", {H},
                 MakeBf16(H)});
    t.push_back({"mtp.fc_hidden.weight", "BF16", {H, H}, MakeBf16(H * H)});
    t.push_back({"mtp.pre_fc_norm_hidden.weight", "BF16", {H}, MakeBf16(H)});
    return t;
}

// Tokenizer + chat template, written either at the checkpoint root or in
// tokenizer-compat/. The tokenizer content is the repo's model-neutral
// synthetic byte-level BPE (tests/data/synthetic_qwen_tok.json) — it already
// carries the ChatML sentinels the bridge injects by id, and copying it keeps
// this fixture from inventing a second vocabulary the converter would have to
// special-case.
inline bool WriteTokenizerFiles(const fs::path &dir, std::string &error)
{
    const auto &c = V4Cfg();
    const fs::path out = c.tokenizer_compat_subdir ? dir / "tokenizer-compat" : dir;
    std::error_code ec;
    fs::create_directories(out, ec);
    if (ec) {
        error = "cannot create " + out.string();
        return false;
    }
    const fs::path src = fs::path(LSX_TEST_DATA_DIR) / "synthetic_qwen_tok.json";
    if (!fs::is_regular_file(src, ec)) {
        error = "tokenizer fixture missing at " + src.string();
        return false;
    }
    fs::copy_file(src, out / "tokenizer.json",
                  fs::copy_options::overwrite_existing, ec);
    if (ec) {
        error = "cannot copy tokenizer fixture: " + ec.message();
        return false;
    }
    // A template that is structurally valid jinja: the converter and the
    // artifact emitter only copy it (the engine renders with its own codec, and
    // test_qwen_tool_framing pins that codec against the REAL template).
    std::ofstream cf(out / "chat_template.jinja");
    cf << "{%- for m in messages %}{{ m['role'] }}{%- endfor %}\n";
    cf.close();
    // A root-level tiktoken reference encoder, as the real release ships: the
    // converter must NOT mistake it for the byte-level BPE.
    std::ofstream tiktok(dir / "tiktoken.model");
    tiktok << "fixture\n";
    return true;
}

// Builds <dir>/config.json + <dir>/model.safetensors (+ tokenizer files).
// Returns the number of tensors written.
inline int BuildCheckpoint(const fs::path &dir, int64_t make_ngram_divisor = -1,
                           bool with_tokenizer = true)
{
    fs::create_directories(dir);
    auto tensors = BuildTensors();
    WriteSafetensors(dir, "model.safetensors", tensors);
    WriteConfig(dir, make_ngram_divisor);
    if (with_tokenizer) {
        std::string error;
        if (!WriteTokenizerFiles(dir, error))
            throw std::runtime_error(error);
    }
    return static_cast<int>(tensors.size());
}

// The fixture's values as a topology, for tests that drive the load/plan path
// directly.
inline lsxcommon::qwen_moe_exp::Qwen4ExpTopology ToTopology()
{
    const auto &c = V4Cfg();
    lsxcommon::qwen_moe_exp::Qwen4ExpTopology t;
    t.num_layers = c.num_layers;
    t.layer_types = c.layer_types;
    t.hidden_size = c.hidden_size;
    t.vocab_size = c.vocab_size;
    t.num_attention_heads = c.num_attention_heads;
    t.num_key_value_heads = c.num_key_value_heads;
    t.head_dim = c.head_dim;
    t.linear_num_key_heads = c.linear_num_key_heads;
    t.linear_num_value_heads = c.linear_num_value_heads;
    t.linear_key_head_dim = c.linear_key_head_dim;
    t.linear_value_head_dim = c.linear_value_head_dim;
    t.linear_conv_kernel_dim = c.linear_conv_kernel_dim;
    t.num_experts = c.num_experts;
    t.num_experts_per_tok = c.num_experts_per_tok;
    t.moe_intermediate_size = c.moe_intermediate_size;
    t.shared_expert_intermediate_size = c.shared_expert_intermediate_size;
    t.hc_count = c.hc_count;
    t.hc_lowrank = c.hc_lowrank;
    t.indexer_n_heads = c.indexer_n_heads;
    t.indexer_kv_heads = c.indexer_kv_heads;
    t.indexer_head_dim = c.indexer_head_dim;
    t.indexer_budget = c.indexer_budget;
    t.indexer_compress_ratio = c.indexer_compress_ratio;
    t.ngram_size = c.ngram_size;
    t.heads_per_ngram = c.heads_per_ngram;
    t.ple_embed_dim = c.ple_embed_dim;
    t.ple_conv_kernel_size = c.ple_conv_kernel_size;
    t.split_ngram_parts = c.split_ngram_parts;
    t.ple_layer_ids = c.ple_layer_ids;
    t.ngram_vocab_size_base = c.ngram_vocab_size_base;
    t.make_ngram_divisor =
        static_cast<int>(c.make_ngram_vocab_size_divisible_by);
    t.ple_seed = c.seed;
    t.eos_token_id = c.eos_token_id;
    t.rms_norm_eps = 1e-6;
    t.partial_rotary_factor = 0.25;
    t.rope_theta = 10000000.0;
    return t;
}

// The real member's topology, for the geometry gate (which is geometry, not
// scale, so it needs the real numbers).
inline lsxcommon::qwen_moe_exp::Qwen4ExpTopology RealTopology()
{
    namespace F = lsxcommon::qwen_moe_v4::frozen;
    lsxcommon::qwen_moe_exp::Qwen4ExpTopology t;
    t.num_layers = F::kLayers;
    t.layer_types.assign(static_cast<size_t>(F::kLayers), "linear_attention");
    for (int l = F::kFullAttnInterval - 1; l < F::kLayers;
         l += F::kFullAttnInterval)
        t.layer_types[static_cast<size_t>(l)] = "full_attention";
    t.hidden_size = F::kHidden;
    t.vocab_size = F::kVocab;
    t.num_attention_heads = F::kHeads;
    t.num_key_value_heads = F::kKVHeads;
    t.head_dim = F::kHeadDim;
    t.linear_num_key_heads = F::kLinearNumKeyHeads;
    t.linear_num_value_heads = F::kLinearNumValueHeads;
    t.linear_key_head_dim = F::kLinearKeyHeadDim;
    t.linear_value_head_dim = F::kLinearValueHeadDim;
    t.linear_conv_kernel_dim = F::kLinearConvKernelDim;
    t.num_experts = F::kNumExperts;
    t.num_experts_per_tok = F::kTopK;
    t.moe_intermediate_size = F::kMoeIntermediate;
    t.shared_expert_intermediate_size = F::kSharedIntermediate;
    t.hc_count = F::kHcCount;
    t.hc_lowrank = F::kHcLowrank;
    t.indexer_n_heads = F::kIndexerNHeads;
    t.indexer_kv_heads = F::kIndexerKVHeads;
    t.indexer_head_dim = F::kIndexerHeadDim;
    t.indexer_budget = F::kIndexerBudget;
    t.indexer_compress_ratio = F::kIndexerCompress;
    t.ngram_size = F::kPleNgramSize;
    t.heads_per_ngram = F::kPleHeadsPerNgram;
    t.ple_embed_dim = F::kPleEmbedDim;
    t.ple_conv_kernel_size = F::kPleConvKernel;
    t.split_ngram_parts = F::kPleSplitParts;
    t.ple_layer_ids = {F::kPleLayerIdx + 1};
    t.ngram_vocab_size_base = F::kPleNgramVocabBase;
    t.make_ngram_divisor = F::kPleRowDivisor;
    t.ple_seed = static_cast<int64_t>(F::kPleSeed);
    t.eos_token_id = F::kEosPrimary;
    t.rms_norm_eps = F::kRmsNormEps;
    t.partial_rotary_factor = F::kPartialRotaryFactor;
    t.rope_theta = F::kRopeTheta;
    return t;
}

// Cross-platform env helpers (etalon: test_qwen_moe_exp_fixture.h).
inline void SetEnv(const char *name, const char *value)
{
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

inline void UnsetEnv(const char *name)
{
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

} // namespace qwen_moe_v4_test

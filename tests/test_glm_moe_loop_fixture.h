#pragma once

// GLM-5.4 (glm_loop) synthetic checkpoint fixture. Tiny geometry: the
// converter's frozen gate is relaxed with LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1,
// exactly like the other model families' convert fixtures.
#include "test_synth_checkpoint.h"

#include "lsxcommon/schema.h"

#include <absl/strings/str_cat.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace glmlooptest {

struct Cfg {
    int hidden = 64;
    int layers = 3;          // physical: prelude 1 + loop 1 + coda 1
    int loop_prelude = 1;
    int loop_layers = 1;
    int loop_cycles = 2;
    int loop_coda = 1;
    int loop_swa = 2;
    int heads = 2;
    int qk_nope = 32;
    int qk_rope = 8;
    int v_head = 32;
    int q_lora = 64;
    int kv_lora = 32;
    int dense_inter = 64;
    int moe_inter = 32;
    int vocab = 128;
    int experts = 4;
    int top_k = 2;
    int index_heads = 4;
    int index_dim = 32;
    int first_dense = 1;
};

inline const Cfg &TestCfg()
{
    static const Cfg c;
    return c;
}

inline int QkHead() { return TestCfg().qk_nope + TestCfg().qk_rope; }

inline void WriteConfig(const std::filesystem::path &dir)
{
    const Cfg &c = TestCfg();
    std::ofstream f(dir / "config.json");
    f << "{\"architectures\":[\"GlmLoopForConditionalGeneration\"],\"model_type\":\"glm_loop\",\"eos_token_id\":[154820,154827,154829],\"tie_word_embeddings\":false,\"text_config\":{";
    f << "\"model_type\":\"glm_loop_text\""
      << ",\"hidden_size\":" << c.hidden
      << ",\"intermediate_size\":" << c.dense_inter
      << ",\"moe_intermediate_size\":" << c.moe_inter
      << ",\"num_hidden_layers\":" << c.layers
      << ",\"num_attention_heads\":" << c.heads
      << ",\"num_key_value_heads\":" << c.heads
      << ",\"q_lora_rank\":" << c.q_lora
      << ",\"kv_lora_rank\":" << c.kv_lora
      << ",\"qk_nope_head_dim\":" << c.qk_nope
      << ",\"qk_rope_head_dim\":" << c.qk_rope
      << ",\"v_head_dim\":" << c.v_head
      << ",\"n_routed_experts\":" << c.experts
      << ",\"num_experts_per_tok\":" << c.top_k
      << ",\"n_shared_experts\":1"
      << ",\"first_k_dense_replace\":" << c.first_dense
      << ",\"index_n_heads\":" << c.index_heads
      << ",\"index_head_dim\":" << c.index_dim
      << ",\"index_topk\":2048"
      << ",\"indexer_types\":[\"full\",\"shared\",\"full\"]"
      << ",\"mlp_layer_types\":[\"dense\",\"sparse\",\"sparse\"]"
      << ",\"loop_prelude_layers\":" << c.loop_prelude
      << ",\"loop_layers\":" << c.loop_layers
      << ",\"loop_cycles\":" << c.loop_cycles
      << ",\"loop_coda_layers\":" << c.loop_coda
      << ",\"loop_swa_window\":" << c.loop_swa
      << ",\"num_nextn_predict_layers\":1"
      << ",\"rms_norm_eps\":1e-05"
      << ",\"rope_theta\":8000000"
      << ",\"rope_parameters\":{\"rope_theta\":8000000,"
         "\"rope_type\":\"default\",\"partial_rotary_factor\":1.0,"
         "\"mrope_section\":[1,1,2]}"
      << ",\"routed_scaling_factor\":2.5"
      << ",\"scoring_func\":\"sigmoid\""
      << ",\"topk_method\":\"noaux_tc\""
      << ",\"moe_router_dtype\":\"float32\""
      << ",\"vocab_size\":" << c.vocab
      << ",\"max_position_embeddings\":128}"
      << ",\"quantization_config\":{\"quant_method\":\"mxfp8\","
         "\"fmt\":\"e4m3\",\"scale_fmt\":\"ue8m0\","
         "\"weight_block_size\":[1,32]}}"
      << "\n";
}

inline float Bf16ToFloat(uint16_t b)
{
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline uint8_t FloatToE8m0Pow2(float magnitude)
{
    if (!(magnitude > 0.0f)) return 127;
    int e = static_cast<int>(std::ceil(std::log2(magnitude)));
    int u = e + 127;
    if (u < 0) u = 0;
    if (u > 254) u = 254;
    return static_cast<uint8_t>(u);
}

inline float E8m0ToFloat(uint8_t u)
{
    return std::ldexp(1.0f, static_cast<int>(u) - 127);
}

inline std::vector<float> DecodeBf16(const std::vector<uint8_t> &raw, int64_t n)
{
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        uint16_t b;
        std::memcpy(&b, raw.data() + static_cast<size_t>(i) * 2, 2);
        out[static_cast<size_t>(i)] = Bf16ToFloat(b);
    }
    return out;
}

inline void QuantizeMxfp8(const std::vector<uint8_t> &bf16, int64_t rows,
                          int64_t cols, std::vector<uint8_t> &fp8,
                          std::vector<uint8_t> &scales)
{
    const std::vector<float> w = DecodeBf16(bf16, rows * cols);
    const int64_t nb = cols / 32;
    fp8.assign(static_cast<size_t>(rows * cols), 0);
    scales.assign(static_cast<size_t>(rows * nb), 0);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            float mx = 0.0f;
            for (int64_t j = 0; j < 32; ++j)
                mx = std::fmax(mx, std::fabs(w[static_cast<size_t>(r * cols + b * 32 + j)]));
            const uint8_t e = FloatToE8m0Pow2(mx / 400.0f);
            scales[static_cast<size_t>(r * nb + b)] = e;
            const float s = E8m0ToFloat(e);
            for (int64_t j = 0; j < 32; ++j) {
                const size_t i = static_cast<size_t>(r * cols + b * 32 + j);
                const float q = w[i] / s;
                // The payload is SIGNED E4M3 (unlike the unsigned NVFP4
                // block-scale table); encode magnitude then set the sign bit.
                uint8_t code = lsxcommon::float_to_e4m3(std::fabs(q));
                if (q < 0.0f) code |= 0x80;
                fp8[i] = code;
            }
        }
    }
}

inline std::vector<synthtest::FakeTensor> Tensors()
{
    const Cfg &c = TestCfg();
    std::vector<synthtest::FakeTensor> t;
    auto vals = [](int64_t n, int64_t seed) {
        return synthtest::MakeBf16Values(n, [seed](int64_t i) {
            const int64_t k = (i * 7 + seed * 13) % 29;
            return static_cast<float>(k - 14) * 0.017f;
        });
    };
    auto bf16 = [&](const std::string &name, std::vector<int64_t> shape,
                    int64_t seed) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        synthtest::FakeTensor f{name, "BF16", std::move(shape), vals(n, seed)};
        return f;
    };
    auto f32 = [&](const std::string &name, std::vector<int64_t> shape,
                   int64_t seed) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        synthtest::FakeTensor f;
        f.name = name;
        f.dtype = "F32";
        f.shape = std::move(shape);
        f.data = synthtest::MakeF32Values(n, [seed](int64_t i) {
            const int64_t k = (i * 5 + seed * 3) % 17;
            return static_cast<float>(k - 8) * 0.004f;
        });
        return f;
    };
    auto mxfp8 = [&](const std::string &name, int64_t rows, int64_t cols,
                     int64_t seed) {
        auto raw = vals(rows * cols, seed);
        std::vector<uint8_t> fp8, scales;
        QuantizeMxfp8(raw, rows, cols, fp8, scales);
        t.push_back({name + ".weight", "F8_E4M3", {rows, cols}, std::move(fp8)});
        t.push_back({name + ".weight_scale_inv", "U8",
                     {rows, cols / 32}, std::move(scales)});
        return raw;  // source values for the residual assertions
    };

    t.push_back(bf16("model.language_model.embed_tokens.weight",
                     {c.vocab, c.hidden}, 1));
    t.push_back(bf16("lm_head.weight", {c.vocab, c.hidden}, 2));
    t.push_back(bf16("model.language_model.norm.weight", {c.hidden}, 3));
    t.push_back(bf16("loop_region_gate_1_0.weight", {1, c.hidden}, 4));
    t.push_back(bf16("loop_region_gate_1_0.bias", {1}, 5));
    t.push_back(bf16("loop_region_gate_1_1.weight", {1, c.hidden}, 6));
    t.push_back(bf16("loop_region_gate_1_1.bias", {1}, 7));
    t.push_back(bf16("model.visual.blocks.0.attn.qkv.weight", {8, 8}, 8));

    for (int l = 0; l < c.layers; ++l) {
        const std::string p =
            absl::StrCat("model.language_model.layers.", l, ".");
        t.push_back(bf16(p + "input_layernorm.weight", {c.hidden}, 10 + l));
        t.push_back(bf16(p + "post_attention_layernorm.weight",
                         {c.hidden}, 20 + l));
        t.push_back(bf16(p + "self_attn.q_a_layernorm.weight",
                         {c.q_lora}, 30 + l));
        t.push_back(bf16(p + "self_attn.kv_a_layernorm.weight",
                         {c.kv_lora}, 40 + l));
        mxfp8(p + "self_attn.q_a_proj", c.q_lora, c.hidden, 50 + l);
        mxfp8(p + "self_attn.q_b_proj", c.heads * QkHead(), c.q_lora, 60 + l);
        mxfp8(p + "self_attn.kv_a_proj_with_mqa", c.kv_lora + c.qk_rope,
              c.hidden, 70 + l);
        mxfp8(p + "self_attn.kv_b_proj",
              c.heads * (c.qk_nope + c.v_head), c.kv_lora, 80 + l);
        mxfp8(p + "self_attn.o_proj", c.hidden, c.heads * c.v_head, 90 + l);
        if (l == 0 || l == 2) {
            t.push_back(bf16(p + "self_attn.indexer.k_norm.weight",
                             {c.index_dim}, 100 + l));
            t.push_back(bf16(p + "self_attn.indexer.k_norm.bias",
                             {c.index_dim}, 110 + l));
            t.push_back(bf16(p + "self_attn.indexer.weights_proj.weight",
                             {c.index_heads, c.hidden}, 120 + l));
            mxfp8(p + "self_attn.indexer.wq_b", c.index_heads * c.index_dim,
                  c.q_lora, 130 + l);
            mxfp8(p + "self_attn.indexer.wk", c.index_dim, c.hidden, 140 + l);
        }
        if (l < c.first_dense) {
            mxfp8(p + "mlp.gate_proj", c.dense_inter, c.hidden, 150 + l);
            mxfp8(p + "mlp.up_proj", c.dense_inter, c.hidden, 160 + l);
            mxfp8(p + "mlp.down_proj", c.hidden, c.dense_inter, 170 + l);
        } else {
            t.push_back(bf16(p + "mlp.gate.weight", {c.experts, c.hidden},
                             180 + l));
            t.push_back(f32(p + "mlp.gate.e_score_correction_bias",
                            {c.experts}, 190 + l));
            mxfp8(p + "mlp.shared_experts.gate_proj", c.moe_inter, c.hidden,
                  200 + l);
            mxfp8(p + "mlp.shared_experts.up_proj", c.moe_inter, c.hidden,
                  210 + l);
            mxfp8(p + "mlp.shared_experts.down_proj", c.hidden, c.moe_inter,
                  220 + l);
            for (int e = 0; e < c.experts; ++e) {
                const std::string ep =
                    absl::StrCat(p, "mlp.experts.", e, ".");
                mxfp8(ep + "gate_proj", c.moe_inter, c.hidden,
                      1000 + e * 3 + l);
                mxfp8(ep + "down_proj", c.hidden, c.moe_inter,
                      1001 + e * 3 + l);
                mxfp8(ep + "up_proj", c.moe_inter, c.hidden,
                      1002 + e * 3 + l);
            }
        }
    }
    // MTP/nextn block: stored-not-applied ballast (the main loop stops at 3).
    t.push_back(bf16("model.language_model.layers.3.eh_proj.weight",
                     {c.hidden, c.hidden}, 300));
    t.push_back(bf16("model.language_model.layers.3.enorm.weight",
                     {c.hidden}, 301));
    t.push_back(bf16("model.language_model.layers.3.hnorm.weight",
                     {c.hidden}, 302));
    t.push_back(bf16("model.language_model.layers.3.shared_head.norm.weight",
                     {c.hidden}, 303));
    return t;
}

inline int BuildSyntheticCheckpoint(const std::filesystem::path &dir)
{
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    WriteConfig(dir);
    auto all = Tensors();
    std::vector<synthtest::FakeTensor> a, b;
    int64_t bytes_a = 0;
    const int64_t split = 16 * 1024;
    for (auto &t : all) {
        if (bytes_a < split) {
            bytes_a += static_cast<int64_t>(t.data.size());
            a.push_back(std::move(t));
        } else {
            b.push_back(std::move(t));
        }
    }
    if (!a.empty()) synthtest::WriteSafetensors(dir, "model-00001.safetensors", a);
    if (!b.empty()) synthtest::WriteSafetensors(dir, "model-00002.safetensors", b);
    return 0;
}

}  // namespace glmlooptest

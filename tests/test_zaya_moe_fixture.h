#pragma once

// Independent synthetic fixture for the ZAYA1.5-8B-Diffusion family.
// The real source geometry is frozen in zaya_moe_constants.h; this fixture is
// deliberately tiny and is only reachable with
// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1.

#include "test_synth_checkpoint.h"

#include <absl/strings/str_cat.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace zayatest {

struct Cfg {
    int hidden = 64;
    int layers = 4;
    int heads = 4;
    int kv_heads = 2;
    int head_dim = 16;
    int q_size = heads * head_dim;   // 64
    int kv_size = kv_heads * head_dim; // 32
    int intermediate = 32;
    int experts = 4;
    int top_k = 1;
    int router_classes = experts + 1;
    int router_hidden = 16;
    int vocab = 128;
    int cca_time0 = 2;
    int cca_time1 = 2;
    int bos = 2;
    int pad = 0;
    int eos_primary = 106;
    int eos_secondary = 1;
    int draft_rank = 8;
};

inline const Cfg &TestCfg()
{
    static const Cfg cfg;
    return cfg;
}

inline std::string LayerTypesJson()
{
    const Cfg &c = TestCfg();
    std::string s = "[";
    for (int l = 0; l < c.layers; ++l) {
        if (l) s += ",";
        s += "\"hybrid\"";
    }
    s += "]";
    return s;
}

inline void WriteConfig(const std::filesystem::path &dir)
{
    const Cfg &c = TestCfg();
    std::ofstream f(dir / "config.json");
    f << "{\"architectures\":[\"ZayaForCausalLM\"],"
      << "\"model_type\":\"zaya\","
      << "\"hidden_size\":" << c.hidden
      << ",\"num_hidden_layers\":" << c.layers
      << ",\"num_attention_heads\":" << c.heads
      << ",\"num_key_value_heads\":" << c.kv_heads
      << ",\"head_dim\":" << c.head_dim
      << ",\"vocab_size\":" << c.vocab
      << ",\"moe_intermediate_size\":" << c.intermediate
      << ",\"num_experts\":" << c.experts
      << ",\"num_experts_per_tok\":" << c.top_k
      << ",\"router_hidden_size\":" << c.router_hidden
      << ",\"cca_time0\":" << c.cca_time0
      << ",\"cca_time1\":" << c.cca_time1
      << ",\"hidden_act\":\"silu\","
      << "\"attention_bias\":false,"
      << "\"lm_head_bias\":false,"
      << "\"tie_word_embeddings\":true,"
      << "\"rms_norm_eps\":1e-5,"
      << "\"partial_rotary_factor\":0.5,"
      << "\"max_position_embeddings\":1024,"
      << "\"sliding_window\":null,"
      << "\"rope_theta\":5000000,"
      << "\"rope_parameters\":{"
      << "\"rope_type\":\"default\","
      << "\"hybrid\":{\"rope_type\":\"default\","
      << "\"rope_theta\":5000000,\"partial_rotary_factor\":0.5},"
      << "\"hybrid_sliding\":{\"rope_type\":\"default\","
      << "\"rope_theta\":10000,\"partial_rotary_factor\":0.5}},"
      << "\"layer_types\":" << LayerTypesJson()
      << ",\"bos_token_id\":" << c.bos
      << ",\"eos_token_id\":" << c.eos_primary
      << ",\"pad_token_id\":" << c.pad
      << ",\"single_forward\":{\"block_size\":16,"
      << "\"draft_head_type\":\"dspark_markov\","
      << "\"markov_rank\":" << c.draft_rank
      << ",\"mask_token_id\":4}}\n";
    f.close();

    std::ofstream g(dir / "generation_config.json");
    g << "{\"bos_token_id\":" << c.bos
      << ",\"eos_token_id\":[" << c.eos_secondary << ","
      << c.eos_primary << "],\"pad_token_id\":" << c.pad << "}\n";
    g.close();

    std::ofstream t(dir / "chat_template.jinja");
    t << "{{ bos_token }}<|im_start|>user\n{{ messages[0]['content'] }}"
      << "<|im_end|>\n<|im_start|>assistant\n";
    t.close();
}

inline synthtest::FakeTensor Bf16(const std::string &name,
                                  std::vector<int64_t> shape,
                                  int64_t seed,
                                  float scale = 0.025f)
{
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    synthtest::FakeTensor f;
    f.name = name;
    f.dtype = "BF16";
    f.shape = std::move(shape);
    f.data = synthtest::MakeBf16Values(n, [seed, scale](int64_t i) {
        const int64_t k = (i * 7 + seed * 13) % 29;
        return static_cast<float>(k - 14) * scale;
    });
    return f;
}

inline synthtest::FakeTensor F32(const std::string &name,
                                 std::vector<int64_t> shape,
                                 int64_t seed,
                                 float scale = 0.01f)
{
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    synthtest::FakeTensor f;
    f.name = name;
    f.dtype = "F32";
    f.shape = std::move(shape);
    f.data = synthtest::MakeF32Values(n, [seed, scale](int64_t i) {
        const int64_t k = (i * 5 + seed * 11) % 31;
        return static_cast<float>(k - 15) * scale;
    });
    return f;
}

inline std::vector<synthtest::FakeTensor> Tensors()
{
    const Cfg &c = TestCfg();
    const int H = c.hidden;
    const int Q = c.q_size;
    const int KV = c.kv_size;
    const int R = c.router_hidden;
    const int E = c.experts;
    const int I = c.intermediate;
    const int C = Q + KV;
    std::vector<synthtest::FakeTensor> t;

    t.push_back(Bf16("model.embed_tokens.weight", {c.vocab, H}, 1));
    t.push_back(Bf16("model.norm.weight", {H}, 2));
    t.push_back(Bf16("model.input_hidden_states_scale", {H}, 3, 0.5f));
    t.push_back(Bf16("model.input_hidden_states_bias", {H}, 4, 0.01f));

    for (int l = 0; l < c.layers; ++l) {
        const std::string p = absl::StrCat("model.layers.", l, ".");
        t.push_back(Bf16(p + "input_layernorm.weight", {H}, 10 + l));
        t.push_back(Bf16(p + "post_attention_layernorm.weight", {H}, 20 + l));

        const std::string a = p + "self_attn.";
        t.push_back(Bf16(a + "qkv_proj.q_proj.weight", {Q, H}, 30 + l));
        t.push_back(Bf16(a + "qkv_proj.k_proj.weight", {KV, H}, 40 + l));
        t.push_back(Bf16(a + "qkv_proj.v_proj_current.weight", {KV / 2, H}, 50 + l));
        t.push_back(Bf16(a + "qkv_proj.v_proj_delayed.weight", {KV / 2, H}, 60 + l));
        t.push_back(Bf16(a + "o_proj.weight", {H, Q}, 70 + l));
        t.push_back(Bf16(a + "qkv_proj.conv_qk_depthwise.weight",
                         {C, 1, c.cca_time0}, 80 + l));
        t.push_back(Bf16(a + "qkv_proj.conv_qk_depthwise.bias", {C}, 90 + l));
        t.push_back(Bf16(a + "qkv_proj.conv_qk_grouped.weight",
                         {C, C / (c.heads + c.kv_heads), c.cca_time1}, 100 + l));
        t.push_back(Bf16(a + "qkv_proj.conv_qk_grouped.bias", {C}, 110 + l));
        t.push_back(Bf16(a + "qk_norm.temp", {c.kv_heads}, 120 + l, 0.5f));

        const std::string m = p + "mlp.";
        if (l > 0)
            t.push_back(Bf16(m + "gate.router_states_scale", {R}, 130 + l, 0.5f));
        t.push_back(Bf16(m + "gate.down_proj.weight", {R, H}, 140 + l));
        t.push_back(Bf16(m + "gate.down_proj.bias", {R}, 150 + l));
        t.push_back(Bf16(m + "gate.router_mlp.norm.weight", {R}, 160 + l));
        t.push_back(Bf16(m + "gate.router_mlp.fc1.weight", {R, R}, 170 + l));
        t.push_back(Bf16(m + "gate.router_mlp.fc1.bias", {R}, 180 + l));
        t.push_back(Bf16(m + "gate.router_mlp.fc2.weight", {R, R}, 190 + l));
        t.push_back(Bf16(m + "gate.router_mlp.fc2.bias", {R}, 200 + l));
        t.push_back(Bf16(m + "gate.router_mlp.out_proj.weight",
                         {c.router_classes, R}, 210 + l));
        t.push_back(F32(m + "gate.balancing_biases", {c.router_classes}, 220 + l));
        t.push_back(Bf16(m + "experts.gate_up_proj", {E, 2 * I, H}, 300 + l));
        t.push_back(Bf16(m + "experts.down_proj", {E, H, I}, 400 + l));

        const std::string ra = p + "post_attention_residual_scale.";
        t.push_back(Bf16(ra + "hidden_states_scale", {H}, 500 + l, 0.5f));
        t.push_back(Bf16(ra + "hidden_states_bias", {H}, 510 + l));
        t.push_back(Bf16(ra + "residual_scale", {H}, 520 + l, 0.5f));
        t.push_back(Bf16(ra + "residual_bias", {H}, 530 + l));
        const std::string rm = p + "post_mlp_residual_scale.";
        t.push_back(Bf16(rm + "hidden_states_scale", {H}, 540 + l, 0.5f));
        t.push_back(Bf16(rm + "hidden_states_bias", {H}, 550 + l));
        t.push_back(Bf16(rm + "residual_scale", {H}, 560 + l, 0.5f));
        t.push_back(Bf16(rm + "residual_bias", {H}, 570 + l));
    }
    return t;
}

inline std::vector<synthtest::FakeTensor> DraftTensors()
{
    const Cfg &c = TestCfg();
    return {
        Bf16("diffusion_output_layer.weight", {c.vocab, c.hidden}, 700),
        Bf16("diffusion_markov_head.w1", {c.vocab, c.draft_rank}, 701),
        Bf16("diffusion_markov_head.w2", {c.draft_rank, c.vocab}, 702),
    };
}

inline int ActiveTensorCount()
{
    return static_cast<int>(Tensors().size());
}

inline bool WriteTokenizer(const std::filesystem::path &dir)
{
    const std::filesystem::path src =
        std::filesystem::path(TOKENIZER_TEST_DATA_DIR) / "synthetic_gemma_tok.json";
    std::error_code ec;
    std::filesystem::copy_file(
        src, dir / "tokenizer.json",
        std::filesystem::copy_options::overwrite_existing, ec);
    return !ec;
}

inline int BuildSyntheticCheckpoint(const std::filesystem::path &dir,
                                    bool with_tokenizer = true)
{
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    WriteConfig(dir);
    if (with_tokenizer) {
        if (!WriteTokenizer(dir)) return -1;
    }
    auto all = Tensors();
    std::vector<synthtest::FakeTensor> a, b;
    int64_t bytes_a = 0;
    const int64_t kSplit = 32 * 1024;
    for (auto &t : all) {
        if (bytes_a < kSplit) {
            bytes_a += static_cast<int64_t>(t.data.size());
            a.push_back(std::move(t));
        } else {
            b.push_back(std::move(t));
        }
    }
    if (!a.empty())
        synthtest::WriteSafetensors(dir, "model-00001-of-00002.safetensors", a);
    if (!b.empty())
        synthtest::WriteSafetensors(dir, "model-00002-of-00002.safetensors", b);
    auto draft = DraftTensors();
    synthtest::WriteSafetensors(dir, "draft-heads.safetensors", draft);
    return static_cast<int>(all.size() + draft.size());
}

} // namespace zayatest

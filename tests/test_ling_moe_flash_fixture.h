#pragma once

// Ling-3.3-flash synthetic checkpoint fixture (converter tests). Builds the
// family-neutral primitives from test_synth_checkpoint.h at toy geometry so
// the whole FP8 -> NVFP4 (+ residual) pipeline runs inside a bounded convert
// TIMEOUT.
//
// Structure pinned by the fixture:
//   * VL wrapper: text tower nested under `text_config`, `model.visual.*` and
//     `linear_proj.*` ballast, `layer_group_size` as a per-layer 0/1 list;
//   * 1-in-`layer_group_size` sparse MLA layer (w_kc/w_vc + CSA indexer, no
//     kv_b_proj) and KDA otherwise;
//   * dense-MLP prefix, group-limited top-k router with expert bias, ungated
//     shared experts, SwiGLU limit list (nonzero on the tail layer here).
#include "test_synth_checkpoint.h"

#include <absl/strings/str_cat.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace lingflash_test {

struct Cfg {
    int hidden = 256;
    int layers = 8;
    int vocab = 512;
    int heads = 2;
    int kv_heads = 2;
    int head_dim = 64;
    int qk_head_dim = 96;
    int qk_nope = 64;
    int qk_rope = 32;
    int v_head = 64;
    int q_lora = 64;
    int kv_lora = 64;
    int conv = 4;
    int experts = 8;
    int top_k = 2;
    int n_group = 2;
    int topk_group = 1;
    int moe_inter = 128;
    int shared_inter = 128;
    int dense_inter = 256;
    int first_k_dense = 1;
    int layer_group_size = 8;  // list form: 0 = MLA, 1 = KDA
    int index_ratio = 4;
    int index_heads = 4;
    int index_head_dim = 64;
    int index_topk = 16;       // 16 // 4 = 4 blocks budget
    int eos = 500;
    int pad = 501;
};

inline const Cfg &TestCfg()
{
    static const Cfg c;
    return c;
}

inline int KdaProj()
{
    return TestCfg().heads * TestCfg().head_dim;
}

inline std::vector<int> LayerGroupList()
{
    const Cfg &c = TestCfg();
    std::vector<int> v(static_cast<size_t>(c.layers), 1);
    for (int l = 0; l < c.layers; ++l)
        if ((l + 1) % c.layer_group_size == 0) v[static_cast<size_t>(l)] = 0;
    return v;
}

inline void WriteConfig(const std::filesystem::path &dir)
{
    const Cfg &c = TestCfg();
    std::ofstream f(dir / "config.json");
    f << R"({"architectures":["BailingMoeV3VLForConditionalGeneration"],)"
      << R"("model_type":"bailing_moe_v3_vl",)"
      << R"("text_config":{)"
      << "\"hidden_size\":" << c.hidden
      << ",\"num_hidden_layers\":" << c.layers
      << ",\"vocab_size\":" << c.vocab
      << ",\"num_attention_heads\":" << c.heads
      << ",\"num_key_value_heads\":" << c.kv_heads
      << ",\"head_dim\":" << c.head_dim
      << ",\"qk_head_dim\":" << c.qk_head_dim
      << ",\"qk_nope_head_dim\":" << c.qk_nope
      << ",\"qk_rope_head_dim\":" << c.qk_rope
      << ",\"v_head_dim\":" << c.v_head
      << ",\"q_lora_rank\":" << c.q_lora
      << ",\"kv_lora_rank\":" << c.kv_lora
      << ",\"short_conv_kernel_size\":" << c.conv
      << ",\"num_experts\":" << c.experts
      << ",\"num_experts_per_tok\":" << c.top_k
      << ",\"n_group\":" << c.n_group
      << ",\"topk_group\":" << c.topk_group
      << ",\"moe_intermediate_size\":" << c.moe_inter
      << ",\"moe_shared_expert_intermediate_size\":" << c.shared_inter
      << ",\"intermediate_size\":" << c.dense_inter
      << ",\"first_k_dense_replace\":" << c.first_k_dense
      << ",\"layer_group_size\":[";
    const auto lgs = LayerGroupList();
    for (size_t i = 0; i < lgs.size(); ++i) {
        if (i) f << ",";
        f << lgs[i];
    }
    f << "]"
      << ",\"index_compress_ratio\":" << c.index_ratio
      << ",\"index_n_heads\":" << c.index_heads
      << ",\"index_head_dim\":" << c.index_head_dim
      << ",\"index_topk\":" << c.index_topk
      << ",\"index_k_norm_type\":\"LayerNorm\","
      << "\"index_k_norm_eps\":1e-6,\"index_weighted_pooling\":true,"
      << "\"indexer_rope_interleave\":true,"
      << "\"num_nextn_predict_layers\":0"
      << R"(,"rms_norm_eps":1e-6,"rope_theta":20000000.0,)"
      << R"("routed_scaling_factor":2.5,"hidden_act":"silu",)"
      << R"("scoring_func":"sigmoid","topk_method":"noaux_tc",)"
      << R"("gated_attention_proj_granularity_type":"head_wise",)"
      << R"("norm_topk_prob":true,"tie_word_embeddings":false,)"
      << R"("use_bias":false,"use_qkv_bias":false,"no_kda_lora":true,)"
      << R"("kda_safe_gate":true,"kda_lower_bound":-5.0,)"
      << R"("linear_silu":true,"moe_router_enable_expert_bias":true,)"
      << R"("rope_interleave":true,"partial_rotary_factor":0.5,)"
      << R"("use_attention_residual":false,"attention_residual_block_size":0,)"
      << R"("use_latent_moe":false,"use_power_adaptive_activation":false,)"
      << R"("use_mla_nope":false,"rope_scaling":null,)"
      << "\"expert_swiglu_limit_list\":[";
    for (int l = 0; l < c.layers; ++l) {
        if (l) f << ",";
        f << (l >= c.layers - 1 ? 10.0 : 0.0);
    }
    f << "],\"share_expert_swiglu_limit_list\":[";
    for (int l = 0; l < c.layers; ++l) {
        if (l) f << ",";
        f << (l >= c.layers - 1 ? 10.0 : 0.0);
    }
    f << "],";
    f << "\"eos_token_id\":" << c.eos
      << ",\"pad_token_id\":" << c.pad << "}}\n";
}

inline std::vector<uint8_t> Fp8Bytes(int64_t n)
{
    std::vector<uint8_t> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
        out[static_cast<size_t>(i)] =
            static_cast<uint8_t>(0x08 + ((i * 7) % 13));
    return out;
}

inline void AddFp8(std::vector<synthtest::FakeTensor> &ts,
                   const std::string &name, int rows, int cols)
{
    synthtest::FakeTensor w;
    w.name = name;
    w.dtype = "F8_E4M3";
    w.shape = {rows, cols};
    w.data = Fp8Bytes(static_cast<int64_t>(rows) * cols);
    ts.push_back(std::move(w));

    const int sr = (rows + 127) / 128;
    const int sc = (cols + 127) / 128;
    synthtest::FakeTensor s;
    s.name = name + "_scale_inv";
    s.dtype = "F32";
    s.shape = {sr, sc};
    s.data = synthtest::MakeF32Values(sr * sc, [](int64_t i) {
        return 0.5f + 0.0625f * static_cast<float>(i % 3);
    });
    ts.push_back(std::move(s));
}

inline void AddBf16(std::vector<synthtest::FakeTensor> &ts,
                    const std::string &name, std::vector<int64_t> shape,
                    int64_t n)
{
    synthtest::FakeTensor t;
    t.name = name;
    t.dtype = "BF16";
    t.shape = std::move(shape);
    t.data = synthtest::MakeBf16Values(
        n, [](int64_t i) { return 0.01f * static_cast<float>(i % 17); });
    ts.push_back(std::move(t));
}

inline void AddF32(std::vector<synthtest::FakeTensor> &ts,
                   const std::string &name, std::vector<int64_t> shape,
                   int64_t n)
{
    synthtest::FakeTensor t;
    t.name = name;
    t.dtype = "F32";
    t.shape = std::move(shape);
    t.data = synthtest::MakeF32Values(
        n, [](int64_t i) { return 0.001f * static_cast<float>(i % 13); });
    ts.push_back(std::move(t));
}

inline std::vector<synthtest::FakeTensor> MakeTensors()
{
    const Cfg &c = TestCfg();
    const int H = c.hidden;
    const int KD = KdaProj();
    const int QD = c.heads * (c.qk_nope + c.qk_rope);
    const int VD = c.heads * c.v_head;
    const int IDX = c.index_heads * c.index_head_dim;

    std::vector<synthtest::FakeTensor> ts;
    AddBf16(ts, "model.word_embeddings.weight", {c.vocab, H},
            static_cast<int64_t>(c.vocab) * H);
    AddBf16(ts, "lm_head.weight", {c.vocab, H},
            static_cast<int64_t>(c.vocab) * H);
    AddBf16(ts, "model.norm.weight", {H}, H);

    for (int l = 0; l < c.layers; ++l) {
        const std::string p = absl::StrCat("model.layers.", l, ".");
        AddBf16(ts, p + "input_layernorm.weight", {H}, H);
        AddBf16(ts, p + "post_attention_layernorm.weight", {H}, H);
        const bool mla = (l + 1) % c.layer_group_size == 0;
        if (mla) {
            AddFp8(ts, p + "attention.q_a_proj.weight", c.q_lora, H);
            AddFp8(ts, p + "attention.q_b_proj.weight", QD, c.q_lora);
            AddFp8(ts, p + "attention.kv_a_proj_with_mqa.weight",
                   c.kv_lora + c.qk_rope, H);
            AddFp8(ts, p + "attention.dense.weight", H, VD);
            AddBf16(ts, p + "attention.q_a_layernorm.weight", {c.q_lora},
                    c.q_lora);
            AddBf16(ts, p + "attention.kv_a_layernorm.weight", {c.kv_lora},
                    c.kv_lora);
            AddBf16(ts, p + "attention.g_proj.weight", {c.heads, H},
                    static_cast<int64_t>(c.heads) * H);
            AddBf16(ts, p + "attention.w_kc",
                    {c.heads, c.qk_nope, c.kv_lora},
                    static_cast<int64_t>(c.heads) * c.qk_nope * c.kv_lora);
            AddBf16(ts, p + "attention.w_vc",
                    {c.heads, c.kv_lora, c.v_head},
                    static_cast<int64_t>(c.heads) * c.kv_lora * c.v_head);
            AddBf16(ts, p + "attention.indexer.wq_b.weight",
                    {IDX, c.q_lora}, static_cast<int64_t>(IDX) * c.q_lora);
            AddBf16(ts, p + "attention.indexer.wk.weight",
                    {c.index_head_dim, H},
                    static_cast<int64_t>(c.index_head_dim) * H);
            AddBf16(ts, p + "attention.indexer.wk_gate.weight",
                    {c.index_head_dim, H},
                    static_cast<int64_t>(c.index_head_dim) * H);
            AddBf16(ts, p + "attention.indexer.wk_gate_ape",
                    {c.index_ratio, c.index_head_dim},
                    static_cast<int64_t>(c.index_ratio) * c.index_head_dim);
            AddBf16(ts, p + "attention.indexer.weights_proj.weight",
                    {c.index_heads, H},
                    static_cast<int64_t>(c.index_heads) * H);
            AddBf16(ts, p + "attention.indexer.k_norm.weight",
                    {c.index_head_dim}, c.index_head_dim);
            AddBf16(ts, p + "attention.indexer.k_norm.bias",
                    {c.index_head_dim}, c.index_head_dim);
        } else {
            AddFp8(ts, p + "attention.q_proj.weight", KD, H);
            AddFp8(ts, p + "attention.k_proj.weight", KD, H);
            AddFp8(ts, p + "attention.v_proj.weight", KD, H);
            AddFp8(ts, p + "attention.o_proj.weight", H, KD);
            AddFp8(ts, p + "attention.f_proj.weight", KD, H);
            AddFp8(ts, p + "attention.g_proj.weight", KD, H);
            AddBf16(ts, p + "attention.q_conv1d.weight", {KD, 1, c.conv},
                    static_cast<int64_t>(KD) * c.conv);
            AddBf16(ts, p + "attention.k_conv1d.weight", {KD, 1, c.conv},
                    static_cast<int64_t>(KD) * c.conv);
            AddBf16(ts, p + "attention.v_conv1d.weight", {KD, 1, c.conv},
                    static_cast<int64_t>(KD) * c.conv);
            AddF32(ts, p + "attention.A_log", {c.heads}, c.heads);
            AddF32(ts, p + "attention.dt_bias", {KD}, KD);
            AddBf16(ts, p + "attention.b_proj.weight", {c.heads, H},
                    static_cast<int64_t>(c.heads) * H);
            AddBf16(ts, p + "attention.o_norm.weight", {c.head_dim},
                    c.head_dim);
        }
        if (l < c.first_k_dense) {
            AddFp8(ts, p + "mlp.gate_proj.weight", c.dense_inter, H);
            AddFp8(ts, p + "mlp.up_proj.weight", c.dense_inter, H);
            AddFp8(ts, p + "mlp.down_proj.weight", H, c.dense_inter);
        } else {
            AddBf16(ts, p + "mlp.gate.weight", {c.experts, H},
                    static_cast<int64_t>(c.experts) * H);
            AddF32(ts, p + "mlp.gate.expert_bias", {c.experts}, c.experts);
            AddFp8(ts, p + "mlp.shared_experts.gate_proj.weight",
                   c.shared_inter, H);
            AddFp8(ts, p + "mlp.shared_experts.up_proj.weight",
                   c.shared_inter, H);
            AddFp8(ts, p + "mlp.shared_experts.down_proj.weight", H,
                   c.shared_inter);
            for (int e = 0; e < c.experts; ++e) {
                const std::string ep =
                    absl::StrCat(p, "mlp.experts.", e, ".");
                AddFp8(ts, ep + "gate_proj.weight", c.moe_inter, H);
                AddFp8(ts, ep + "up_proj.weight", c.moe_inter, H);
                AddFp8(ts, ep + "down_proj.weight", H, c.moe_inter);
            }
        }
    }

    // Stored-not-applied layer after the last main layer (deferred, counted).
    {
        const std::string mp = absl::StrCat("model.layers.", c.layers, ".");
        AddFp8(ts, mp + "attention.q_proj.weight", KD, H);
        AddBf16(ts, mp + "eh_proj.weight", {H, 2 * H},
                static_cast<int64_t>(H) * 2 * H);
    }

    // VL wrapper ballast: visual blocks + projector.
    AddBf16(ts, "model.visual.blocks.0.attn.qkv.weight", {96, 32}, 96 * 32);
    AddBf16(ts, "model.visual.blocks.0.attn.qkv.bias", {96}, 96);
    AddBf16(ts, "model.visual.patch_embed.proj.weight", {32, 3, 2, 4, 4},
            32 * 3 * 2 * 4 * 4);
    AddBf16(ts, "linear_proj.0.weight", {H, 64}, static_cast<int64_t>(H) * 64);
    AddBf16(ts, "linear_proj.0.bias", {H}, H);
    AddBf16(ts, "linear_proj.2.weight", {H, H},
            static_cast<int64_t>(H) * H);
    AddBf16(ts, "linear_proj.2.bias", {H}, H);
    return ts;
}

inline void WriteCheckpoint(const std::filesystem::path &dir)
{
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    WriteConfig(dir);
    synthtest::WriteSafetensors(dir, "model-00001-of-00001.safetensors",
                                MakeTensors());
}

} // namespace lingflash_test

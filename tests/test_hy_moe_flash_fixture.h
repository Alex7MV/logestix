#pragma once

// Hy4.1-flash synthetic checkpoint fixture (converter tests). Builds the
// family-neutral primitives from test_synth_checkpoint.h at toy geometry so the
// whole BF16 -> NVFP4 (+ residual) pipeline runs inside a bounded convert
// TIMEOUT. Same tensor-name grammar as tencent/Hy4.1-flash: 2 layers (one SWA
// dense FFN, one DSA LatentMoE with the compressed indexer), split-key kv_b,
// 3-D packed expert tensors, plus one sample of each stripped ballast bucket.
#include "test_synth_checkpoint.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace hy4flash_test {

struct Cfg {
    int hidden = 64;
    int layers = 2;
    int vocab = 128;
    int heads_dsa = 2;
    int heads_swa = 4;
    int q_lora = 32;
    int kv_lora = 16;
    int qk_nope = 8;
    int qk_rope = 4;
    int v_head = 8;
    int window = 8;
    int hc_mult = 2;
    int dense_inter = 64;
    int experts = 4;
    int top_k = 2;
    int moe_inter = 32;
    int latent = 32;
    int shared_inter = 32;
    int index_heads = 2;
    int index_dim = 16;
    int index_topk = 8;
    int pool_ratio = 4;
    int group_topk = 4;
    int bos = 10;
    int eos = 11;
    int pad = 12;
};

inline const Cfg &TestCfg()
{
    static const Cfg c;
    return c;
}

inline void WriteConfig(const std::filesystem::path &dir)
{
    const Cfg &c = TestCfg();
    std::ofstream f(dir / "config.json");
    f << R"({"architectures":["HYV4FlashForConditionalGeneration"],)"
      << R"("model_type":"hy_v4_flash","text_config":{)"
      << "\"hidden_size\":" << c.hidden
      << ",\"num_hidden_layers\":" << c.layers
      << ",\"vocab_size\":" << c.vocab
      << ",\"intermediate_size\":" << c.dense_inter
      << ",\"moe_intermediate_size\":" << c.moe_inter
      << ",\"routed_expert_hidden_size\":" << c.latent
      << ",\"n_routed_experts\":" << c.experts
      << ",\"num_experts_per_tok\":" << c.top_k
      << ",\"n_shared_experts\":1"
      << ",\"q_lora_rank\":" << c.q_lora
      << ",\"kv_lora_rank\":" << c.kv_lora
      << ",\"qk_nope_head_dim\":" << c.qk_nope
      << ",\"qk_rope_head_dim\":" << c.qk_rope
      << ",\"v_head_dim\":" << c.v_head
      << ",\"num_attention_heads\":" << c.heads_dsa
      << ",\"swa_num_attention_heads\":" << c.heads_swa
      << ",\"sliding_window\":" << c.window
      << ",\"hc_mult\":" << c.hc_mult
      << ",\"index_n_heads\":" << c.index_heads
      << ",\"index_head_dim\":" << c.index_dim
      << ",\"index_topk\":" << c.index_topk
      << ",\"compressed_indexer_compress_ratio\":" << c.pool_ratio
      << ",\"compressed_indexer_group_topk\":" << c.group_topk
      << ",\"max_position_embeddings\":2048"
      << ",\"layer_types\":[\"sliding_attention\",\"deepseek_sparse_attention\"]"
      << ",\"mlp_layer_types\":[\"dense\",\"sparse\"]"
      << ",\"engram_layer_ids\":[2,12]"
      << ",\"rms_norm_eps\":1e-5,\"hc_eps\":1e-6,\"hc_magnitude\":2.0"
      << ",\"routed_scaling_factor\":3.998,\"swiglu_limit\":10.0"
      << ",\"bos_token_id\":" << c.bos
      << ",\"eos_token_id\":" << c.eos
      << ",\"pad_token_id\":" << c.pad
      << "}}\n";
}

// Non-trivial BF16 values around 1.0 so NVFP4 base error is measurable and the
// residual carries real information.
inline float Pattern(int64_t i)
{
    return 0.75f + 0.25f * static_cast<float>((i * 37) % 19) / 19.0f -
           0.5f * static_cast<float>((i * 11) % 7) / 7.0f;
}

inline void AddBf16(std::vector<synthtest::FakeTensor> &ts,
                    const std::string &name, std::vector<int64_t> shape)
{
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    synthtest::FakeTensor t;
    t.name = name;
    t.dtype = "BF16";
    t.shape = std::move(shape);
    t.data = synthtest::MakeBf16Values(
        n, [](int64_t i) { return Pattern(i); });
    ts.push_back(std::move(t));
}

inline void AddF32(std::vector<synthtest::FakeTensor> &ts,
                   const std::string &name, std::vector<int64_t> shape)
{
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    synthtest::FakeTensor t;
    t.name = name;
    t.dtype = "F32";
    t.shape = std::move(shape);
    t.data = synthtest::MakeF32Values(
        n, [](int64_t i) { return 0.001f * static_cast<float>((i % 13) - 6); });
    ts.push_back(std::move(t));
}

inline std::vector<synthtest::FakeTensor> MakeTensors()
{
    const Cfg &c = TestCfg();
    const int H = c.hidden;
    const int HC = c.hc_mult;
    const int HCD = HC * H;

    std::vector<synthtest::FakeTensor> ts;
    AddBf16(ts, "model.embed_tokens.weight", {c.vocab, H});
    AddBf16(ts, "lm_head.weight", {c.vocab, H});
    AddBf16(ts, "model.norm.weight", {H});
    AddF32(ts, "model.hc_head.hc_head_fn", {HC, HCD});
    AddF32(ts, "model.hc_head.hc_head_base", {HC});
    AddF32(ts, "model.hc_head.hc_head_scale", {1});

    for (int l = 0; l < c.layers; ++l) {
        const bool dsa = l == 1;
        const bool moe = l == 1;
        const int heads = dsa ? c.heads_dsa : c.heads_swa;
        const int q_dim = heads * c.v_head;
        const std::string p = "model.layers." + std::to_string(l) + ".";

        // Raw layer tensors.
        AddBf16(ts, p + "input_layernorm.weight", {H});
        AddBf16(ts, p + "post_attention_layernorm.weight", {H});
        AddF32(ts, p + "hc_attn_layer.hc_pre.hc_fn", {2 * HC, HCD});
        AddF32(ts, p + "hc_attn_layer.hc_pre.hc_base", {2 * HC});
        AddF32(ts, p + "hc_attn_layer.hc_pre.hc_scale", {2});
        AddF32(ts, p + "hc_mlp_layer.hc_pre.hc_fn", {2 * HC, HCD});
        AddF32(ts, p + "hc_mlp_layer.hc_pre.hc_base", {2 * HC});
        AddF32(ts, p + "hc_mlp_layer.hc_pre.hc_scale", {2});
        AddBf16(ts, p + "self_attn.q_a_layernorm.weight", {c.q_lora});
        AddBf16(ts, p + "self_attn.kv_a_layernorm.weight", {c.kv_lora});
        AddBf16(ts, p + "self_attn.post_proj_norm.weight", {H});
        AddF32(ts, p + "self_attn.learnable_sink_param", {heads});

        // Dense attention projections (NVFP4 base + residual).
        AddBf16(ts, p + "self_attn.q_a_proj.weight", {c.q_lora, H});
        AddBf16(ts, p + "self_attn.q_b_proj.weight",
                {heads * (c.qk_nope + c.qk_rope), c.q_lora});
        AddBf16(ts, p + "self_attn.kv_a_proj_with_mqa.weight",
                {c.kv_lora + c.qk_rope, H});
        AddBf16(ts, p + "self_attn.kv_b_proj.weight",
                {heads * (c.qk_nope + c.v_head), c.kv_lora});
        AddBf16(ts, p + "self_attn.o_proj.weight", {H, q_dim});
        AddBf16(ts, p + "self_attn.linear_gate.weight", {q_dim, H});

        if (dsa) {
            const std::string ix = p + "self_attn.compressed_indexer.";
            AddF32(ts, ix + "key_value_projection.weight",
                   {c.index_dim, c.index_dim});
            AddF32(ts, ix + "key_gate_projection.weight",
                   {c.index_dim, c.index_dim});
            AddBf16(ts, ix + "token_key_norm.weight", {c.index_dim});
            AddF32(ts, ix + "key_norm.weight", {c.index_dim});
            AddF32(ts, ix + "intra_group_ape",
                   {c.pool_ratio, c.index_dim});
            AddBf16(ts, ix + "query_projection.weight",
                    {c.index_heads * c.index_dim, c.q_lora});
            AddBf16(ts, ix + "token_key_projection.weight",
                    {c.index_dim, H});
            AddBf16(ts, ix + "head_weight_projection.weight",
                    {c.index_heads, H});
        }

        if (!moe) {
            AddBf16(ts, p + "mlp.gate_proj.weight", {c.dense_inter, H});
            AddBf16(ts, p + "mlp.up_proj.weight", {c.dense_inter, H});
            AddBf16(ts, p + "mlp.down_proj.weight", {H, c.dense_inter});
            AddBf16(ts, p + "mlp.post_fc2_norm.weight", {H});
        } else {
            AddBf16(ts, p + "mlp.gate.weight", {c.experts, H});
            AddF32(ts, p + "mlp.gate.e_score_correction_bias", {c.experts});
            AddBf16(ts, p + "mlp.shared_experts.gate_proj.weight",
                    {c.shared_inter, H});
            AddBf16(ts, p + "mlp.shared_experts.up_proj.weight",
                    {c.shared_inter, H});
            AddBf16(ts, p + "mlp.shared_experts.down_proj.weight",
                    {H, c.shared_inter});
            AddBf16(ts, p + "mlp.routed_expert_down_proj.weight",
                    {c.latent, H});
            AddBf16(ts, p + "mlp.routed_expert_up_proj.weight",
                    {H, c.latent});
            AddBf16(ts, p + "mlp.combine_output_norm.weight", {H});
            AddBf16(ts, p + "mlp.experts.gate_up_proj",
                    {c.experts, 2 * c.moe_inter, c.latent});
            AddBf16(ts, p + "mlp.experts.down_proj",
                    {c.experts, c.latent, c.moe_inter});
        }
    }

    // Ballast samples: counted, never converted.
    AddBf16(ts, "vit.layers.0.weight", {4, 4});
    AddBf16(ts, "model.dfly_layers.0.mlp.up_proj.weight", {4, 4});
    synthtest::FakeTensor engram;
    engram.name = "model.layers.1.engram_layer.lookup_table";
    engram.dtype = "BF16";
    engram.shape = {4, 4};
    engram.data = synthtest::MakeBf16Values(16, [](int64_t) { return 0.5f; });
    ts.push_back(std::move(engram));
    return ts;
}

inline void WriteCheckpoint(const std::filesystem::path &dir)
{
    std::filesystem::create_directories(dir);
    WriteConfig(dir);
    synthtest::WriteSafetensors(dir, "model.safetensors", MakeTensors());
}

} // namespace hy4flash_test

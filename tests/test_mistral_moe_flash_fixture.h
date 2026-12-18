#pragma once

// Mistral 5 Flash synthetic checkpoint fixture (Model Ingestion Protocol stage
// 1). Family-owned: includes only the family-neutral test_synth_checkpoint.h.
//
// Reproduces the topology features the converter must branch on:
//   * "M-M-M*EMEME": 2 linear+dense blocks, 1 linear+none block, 1 full+moe
//     block and 2 linear+moe blocks;
//   * GDP raw BF16 projections, full-attention NVFP4 projections with
//     qscale_weight companions, indexer BF16 edges;
//   * shared experts / dense FFN BF16 + qscale_weight;
//   * routed experts MXFP4 (U8 packed + U8 E8M0 per 32);
//   * vision ballast + MTP tensors (stripped and counted).

#include "test_synth_checkpoint.h"

#include <absl/strings/str_cat.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace mistralflashtest {

using synthtest::FakeTensor;

struct FlashSynthGeom {
    int hidden = 64;
    int vocab = 64;
    int sublayers = 11;
    int layers = 6;
    int heads = 2;
    int kv_heads = 1;
    int head_dim = 32;
    int dense_inter = 128;
    int moe_inter = 64;
    int shared_inter = 64;
    int routed_latent = 32;
    int num_experts = 4;
    int top_k = 2;
    int gdp_heads = 2;
    int gdp_k_head = 32;
    int gdp_v_head = 16;
    int gdp_householder = 2;
    int conv_kernel = 4;
    int index_heads = 2;
    int index_head_dim = 16;
    int index_topk = 8;
    int max_context = 512;
    float decay_lower_bound = -20.0f;
    std::string pattern = "M-M-M*EMEME";

    int gdp_qdim() const { return gdp_heads * gdp_k_head; }
    int gdp_kdim() const
    {
        return gdp_heads * gdp_householder * gdp_k_head;
    }
    int gdp_vdim() const
    {
        return gdp_heads * gdp_householder * gdp_v_head;
    }
    int gdp_odim() const { return gdp_heads * gdp_v_head; }
    int full_q() const { return heads * head_dim; }
    int full_kv() const { return kv_heads * head_dim; }
};

// Sublayer indices for the fixed synthetic pattern "M-M-M*EMEME".
//   block 0: mixer 0, dense ffn 1
//   block 1: mixer 2, dense ffn 3
//   block 2: mixer 4 (no ffn)
//   block 3: mixer 5 full, moe ffn stored under 5 (E at 6)
//   block 4: mixer 7 linear, moe ffn stored under 7 (E at 8)
//   block 5: mixer 9 linear, moe ffn stored under 9 (E at 10)
inline void SyntheticBlockSublayers(int b, int &mixer, int &ffn,
                                    char &mixer_type, char &ffn_type)
{
    static const int kMixer[6] = {0, 2, 4, 5, 7, 9};
    static const int kFfn[6] = {1, 3, -1, 5, 7, 9};
    static const char kMixerType[6] = {'M', 'M', 'M', '*', 'M', 'M'};
    static const char kFfnType[6] = {'-', '-', ' ', 'E', 'E', 'E'};
    mixer = kMixer[b];
    ffn = kFfn[b];
    mixer_type = kMixerType[b];
    ffn_type = kFfnType[b];
}

inline std::vector<uint8_t> Bf16(int64_t n, int seed = 0)
{
    return synthtest::MakeBf16Values(n, [seed](int64_t i) {
        return 0.04f * static_cast<float>(((i * 7 + seed * 3) % 13) - 6);
    });
}

inline std::vector<uint8_t> F32Vals(int64_t n, float base = 0.02f)
{
    return synthtest::MakeF32Values(n, [base](int64_t i) {
        return base * (1.0f + 0.1f * static_cast<float>(i % 5));
    });
}

inline std::vector<uint8_t> U8Pattern(int64_t n, int seed)
{
    std::vector<uint8_t> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
        out[static_cast<size_t>(i)] =
            static_cast<uint8_t>((i * 13 + seed * 5) & 0xFF);
    return out;
}

inline FakeTensor T(const std::string &name, const std::string &dtype,
                    const std::vector<int64_t> &shape,
                    std::vector<uint8_t> data)
{
    FakeTensor t;
    t.name = name;
    t.dtype = dtype;
    t.shape = shape;
    t.data = std::move(data);
    return t;
}

inline void AddBf16(std::vector<FakeTensor> &ts, const std::string &name,
                    const std::vector<int64_t> &shape, int seed = 0)
{
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    ts.push_back(T(name, "BF16", shape, Bf16(n, seed)));
}

inline void AddF32(std::vector<FakeTensor> &ts, const std::string &name,
                   const std::vector<int64_t> &shape)
{
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    ts.push_back(T(name, "F32", shape, F32Vals(n)));
}

// BF16 weight + its FP32 qscale_weight companion ([rows, cols/32]).
inline void AddQuantPair(std::vector<FakeTensor> &ts, const std::string &prefix,
                         int64_t rows, int64_t cols, int seed = 0)
{
    AddBf16(ts, prefix + ".weight", {rows, cols}, seed);
    if (cols % 32 != 0)
    {
        // synthetic geometry always has cols %% 32 == 0; guard the fixture
        return;
    }
    AddF32(ts, prefix + ".qscale_weight", {rows, cols / 32});
}

inline void AddMoEBlock(std::vector<FakeTensor> &ts, int sublayer,
                        const FlashSynthGeom &g)
{
    const std::string lp = absl::StrCat("layers.", sublayer, ".");
    const int64_t H = g.hidden;
    AddBf16(ts, lp + "ffn_norm.weight", {H}, 1);
    AddBf16(ts, lp + "ffn_connection.reader.read_logit", {3}, 2);
    AddBf16(ts, lp + "ffn_connection.writer.write_logit", {3}, 3);
    AddBf16(ts, lp + "ffn_connection.writer.discount.retention_logit", {3}, 4);
    AddBf16(ts, lp + "shortcut_moe_pre_norm.weight", {H}, 5);
    AddBf16(ts, lp + "shortcut_moe_reader.read_logit", {3}, 6);
    AddBf16(ts, lp + "gate.weight", {g.num_experts, H}, 7);
    AddF32(ts, lp + "router_biases", {g.num_experts});
    AddBf16(ts, lp + "routed_expert_down_proj.weight", {g.routed_latent, H}, 8);
    AddBf16(ts, lp + "routed_expert_norm.weight", {g.routed_latent}, 9);
    AddBf16(ts, lp + "routed_expert_up_proj.weight", {H, g.routed_latent}, 10);
    AddQuantPair(ts, lp + "shared_experts.w1", g.shared_inter, H, 11);
    AddQuantPair(ts, lp + "shared_experts.w2", H, g.shared_inter, 12);
    for (int e = 0; e < g.num_experts; ++e)
    {
        const std::string ep = absl::StrCat(lp, "experts.", e, ".");
        ts.push_back(T(ep + "w1.weight", "U8",
                       {g.moe_inter, g.routed_latent / 2},
                       U8Pattern(static_cast<int64_t>(g.moe_inter) *
                                     (g.routed_latent / 2),
                                 e + 1)));
        ts.push_back(T(ep + "w1.weight_scale", "U8",
                       {g.moe_inter, g.routed_latent / 32},
                       std::vector<uint8_t>(
                           static_cast<size_t>(g.moe_inter) *
                               static_cast<size_t>(g.routed_latent / 32),
                           127)));
        ts.push_back(T(ep + "w2.weight", "U8",
                       {g.routed_latent, g.moe_inter / 2},
                       U8Pattern(static_cast<int64_t>(g.routed_latent) *
                                     (g.moe_inter / 2),
                                 e + 11)));
        ts.push_back(T(ep + "w2.weight_scale", "U8",
                       {g.routed_latent, g.moe_inter / 32},
                       std::vector<uint8_t>(
                           static_cast<size_t>(g.routed_latent) *
                               static_cast<size_t>(g.moe_inter / 32),
                           127)));
    }
}

inline void WriteCheckpoint(const std::filesystem::path &dir,
                            const FlashSynthGeom &g = {})
{
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    // params.json
    {
        std::ofstream f(dir / "params.json");
        f << "{\n"
          << "  \"dim\": " << g.hidden << ",\n"
          << "  \"n_layers\": " << g.sublayers << ",\n"
          << "  \"head_dim\": " << g.head_dim << ",\n"
          << "  \"hidden_dim\": " << g.dense_inter << ",\n"
          << "  \"n_heads\": " << g.heads << ",\n"
          << "  \"n_kv_heads\": " << g.kv_heads << ",\n"
          << "  \"rope_theta\": 10000.0,\n"
          << "  \"norm_eps\": 0.00001,\n"
          << "  \"vocab_size\": " << g.vocab << ",\n"
          << "  \"tied_embeddings\": false,\n"
          << "  \"max_position_embeddings\": " << g.max_context << ",\n"
          << "  \"nope\": \"nope\",\n"
          << "  \"ssmax_scaling\": false,\n"
          << "  \"lerope\": false,\n"
          << "  \"layer_naming_convention\": \"megatron\",\n"
          << "  \"ffn_type\": \"squared_relu\",\n"
          << "  \"squared_relu_tanh_clamp_scale\": 16.0,\n"
          << "  \"hybrid_layer_pattern\": \"" << g.pattern << "\",\n"
          << "  \"dsa\": {\n"
          << "    \"topk\": " << g.index_topk << ",\n"
          << "    \"n_heads\": " << g.index_heads << ",\n"
          << "    \"head_dim\": " << g.index_head_dim << ",\n"
          << "    \"rope_head_dim\": 0,\n"
          << "    \"match_nope\": true,\n"
          << "    \"ssmax_scaling\": false,\n"
          << "    \"norm_eps\": 0.000001,\n"
          << "    \"sharing\": \"";
        std::string sharing;
        for (int s = 0; s < g.sublayers; ++s)
        {
            if (s) sharing += ",";
            sharing += (s == 5) ? "full" : "off";
        }
        f << sharing << "\",\n"
          << "    \"fp8_indexer\": true,\n"
          << "    \"fp8_kv_cache\": true\n"
          << "  },\n"
          << "  \"yarn\": null,\n"
          << "  \"kv_sharing\": null,\n"
          << "  \"moe\": {\n"
          << "    \"expert_parallel\": 1,\n"
          << "    \"expert_model_parallel\": 1,\n"
          << "    \"route_every_n\": 1,\n"
          << "    \"first_k_dense_replace\": 0,\n"
          << "    \"num_experts\": " << g.num_experts << ",\n"
          << "    \"num_experts_per_tok\": " << g.top_k << ",\n"
          << "    \"num_expert_groups\": 1,\n"
          << "    \"num_expert_groups_per_tok\": 1,\n"
          << "    \"routed_scale\": 3.16,\n"
          << "    \"expert_hidden_dim\": " << g.moe_inter << ",\n"
          << "    \"num_shared_experts\": 1,\n"
          << "    \"expert_latent_dim\": " << g.routed_latent << ",\n"
          << "    \"expert_latent_rms_norm\": true,\n"
          << "    \"shortcut_moe_pos1\": true,\n"
          << "    \"experts_fake_quant\": \"mxfp4\",\n"
          << "    \"renorm_strategy\": \"NORMALIZED_SIGMOID\",\n"
          << "    \"use_load_balancing_bias\": true,\n"
          << "    \"router_bias_space\": \"logit\"\n"
          << "  },\n"
          << "  \"gdp\": {\n"
          << "    \"n_qk_heads\": " << g.gdp_heads << ",\n"
          << "    \"n_v_heads\": " << g.gdp_heads << ",\n"
          << "    \"qk_head_dim\": " << g.gdp_k_head << ",\n"
          << "    \"v_head_dim\": " << g.gdp_v_head << ",\n"
          << "    \"conv_kernel_size\": " << g.conv_kernel << ",\n"
          << "    \"output_gate\": \"mamba2\",\n"
          << "    \"decay\": {\"activation\": \"softplus\", \"lower_bound\": "
          << g.decay_lower_bound << "},\n"
          << "    \"num_householder\": " << g.gdp_householder << "\n"
          << "  },\n"
          << "  \"residual\": {\n"
          << "    \"residual_discount\": null,\n"
          << "    \"wide_residual\": {\n"
          << "      \"num_residuals\": 3,\n"
          << "      \"wide_embedding\": false,\n"
          << "      \"write_init_scale\": 0.01,\n"
          << "      \"retention\": {\"init\": 0.999, \"max_forget\": 0.1}\n"
          << "    }\n"
          << "  },\n"
          << "  \"converted\": {\"PackMxfp4RoutedExperts\": true},\n"
          << "  \"mtp\": {\"n_layers\": 1, \"depth\": 3, \"is_moe\": true},\n"
          << "  \"vision_encoder\": {\"num_hidden_layers\": 1}\n"
          << "}\n";
    }

    std::vector<FakeTensor> ts;
    ts.push_back(T("tok_embeddings.weight", "BF16", {g.vocab, g.hidden},
                   Bf16(static_cast<int64_t>(g.vocab) * g.hidden, 1)));
    ts.push_back(T("output.weight", "BF16", {g.vocab, g.hidden},
                   Bf16(static_cast<int64_t>(g.vocab) * g.hidden, 2)));
    AddBf16(ts, "norm.weight", {g.hidden}, 3);
    AddBf16(ts, "wide_residual_readout.read_logit", {3}, 4);
    // Ballast: 4 vision tensors + 3 MTP tensors.
    ts.push_back(T("vision_encoder.patch_conv.weight", "BF16", {4, 4},
                   Bf16(16, 1)));
    ts.push_back(T("vision_language_adapter.w_in.weight", "BF16", {4, 4},
                   Bf16(16, 2)));
    ts.push_back(T("patch_merger.merging_layer.weight", "BF16", {4, 4},
                   Bf16(16, 3)));
    AddBf16(ts, "pre_mm_projector_norm.weight", {4}, 4);
    AddBf16(ts, "mtp_layers.0.attention_norm.weight", {g.hidden}, 5);
    ts.push_back(T("mtp_linear.weight", "BF16", {4, 4}, Bf16(16, 6)));
    AddBf16(ts, "mtp_norm.weight", {g.hidden}, 7);

    const int64_t H = g.hidden;
    for (int b = 0; b < g.layers; ++b)
    {
        int s = 0, sf = 0;
        char mt = 0, ft = 0;
        SyntheticBlockSublayers(b, s, sf, mt, ft);
        const std::string lp = absl::StrCat("layers.", s, ".");
        AddBf16(ts, lp + "attention_norm.weight", {H}, 10 + b);
        AddBf16(ts, lp + "attention_connection.reader.read_logit", {3}, 11);
        AddBf16(ts, lp + "attention_connection.writer.write_logit", {3}, 12);
        AddBf16(ts,
                lp + "attention_connection.writer.discount.retention_logit",
                {3}, 13);
        if (mt == 'M')
        {
            AddBf16(ts, lp + "attention.decay.A_log", {g.gdp_heads}, 14);
            AddBf16(ts, lp + "attention.decay.dt_bias", {g.gdp_heads}, 15);
            AddBf16(ts, lp + "attention.q_conv1d.weight",
                    {g.gdp_qdim(), g.conv_kernel}, 16);
            AddBf16(ts, lp + "attention.k_conv1d.weight",
                    {g.gdp_kdim(), g.conv_kernel}, 17);
            AddBf16(ts, lp + "attention.v_conv1d.weight",
                    {g.gdp_vdim(), g.conv_kernel}, 18);
            AddBf16(ts, lp + "attention.w_decay.weight", {g.gdp_heads, H}, 19);
            AddBf16(ts, lp + "attention.w_beta.weight",
                    {g.gdp_heads * g.gdp_householder, H}, 20);
            AddBf16(ts, lp + "attention.o_norm.weight", {g.gdp_odim()}, 21);
            AddBf16(ts, lp + "attention.wq.weight", {g.gdp_qdim(), H}, 22);
            AddBf16(ts, lp + "attention.wk.weight", {g.gdp_kdim(), H}, 23);
            AddBf16(ts, lp + "attention.wv.weight", {g.gdp_vdim(), H}, 24);
            AddBf16(ts, lp + "attention.wo.weight", {H, g.gdp_odim()}, 25);
            AddBf16(ts, lp + "attention.wo_gate.weight", {g.gdp_odim(), H}, 26);
        }
        else
        {
            AddQuantPair(ts, lp + "attention.wq", g.full_q(), H, 30);
            AddQuantPair(ts, lp + "attention.wk", g.full_kv(), H, 31);
            AddQuantPair(ts, lp + "attention.wv", g.full_kv(), H, 32);
            AddQuantPair(ts, lp + "attention.wo", H, g.full_q(), 33);
            AddQuantPair(ts, lp + "attention.indexer.wq_b",
                         g.index_heads * g.index_head_dim, H, 34);
            AddBf16(ts, lp + "attention.indexer.wk.weight",
                    {g.index_head_dim, H}, 35);
            AddBf16(ts, lp + "attention.indexer.weights_proj.weight",
                    {g.index_heads, H}, 36);
            AddBf16(ts, lp + "attention.indexer.q_input_norm.weight", {H}, 37);
            AddBf16(ts, lp + "attention.indexer.q_input_norm.bias", {H}, 38);
            AddBf16(ts, lp + "attention.indexer.k_norm.weight",
                    {g.index_head_dim}, 39);
            AddBf16(ts, lp + "attention.indexer.k_norm.bias",
                    {g.index_head_dim}, 40);
        }
        if (ft == '-')
        {
            const std::string fp = absl::StrCat("layers.", sf, ".");
            AddBf16(ts, fp + "ffn_norm.weight", {H}, 50);
            AddBf16(ts, fp + "ffn_connection.reader.read_logit", {3}, 51);
            AddBf16(ts, fp + "ffn_connection.writer.write_logit", {3}, 52);
            AddBf16(ts,
                    fp + "ffn_connection.writer.discount.retention_logit",
                    {3}, 53);
            AddQuantPair(ts, fp + "ffn.ffn.w1", g.dense_inter, H, 54);
            AddQuantPair(ts, fp + "ffn.ffn.w2", H, g.dense_inter, 55);
        }
        else if (ft == 'E')
        {
            AddMoEBlock(ts, s, g);
        }
    }

    // Split into two shards to exercise multi-shard scanning.
    std::vector<FakeTensor> a, b;
    for (size_t i = 0; i < ts.size(); ++i)
        (i % 2 == 0 ? a : b).push_back(std::move(ts[i]));
    synthtest::WriteSafetensors(dir, "consolidated-00001-of-00002.safetensors",
                                a);
    synthtest::WriteSafetensors(dir, "consolidated-00002-of-00002.safetensors",
                                b);
}

} // namespace mistralflashtest

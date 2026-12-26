#pragma once

// Nibbling synthetic-checkpoint fixture. Same small geometry as the
// Inkling-2-Small fixture (6 layers, 4 experts, one full layer at 5), but the
// routed experts use Nibbling's PER-EXPERT names (`experts.<e>.w1/w2/w3`) and
// the config carries Nibbling's `inkling2_mm_model` identity,
// `n_layers_per_attnres_block` spelling and 8192 log-scaling floor.
//
// Source codec split: layers 0-3 NVFP4, layers 4-5 MXFP8. The
// hf_quant_config.json deliberately lists the FUSED w13/w2 names, matching the
// real release's config/disk mismatch.

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <absl/strings/str_cat.h>

#include "test_inkling_fixture.h"
#include "test_synth_checkpoint.h"

namespace nibblingtest {

namespace it = inklingtest;

inline constexpr int kHidden = it::kHidden;
inline constexpr int kLayers = it::kLayers;
inline constexpr int kHeads = it::kHeads;
inline constexpr int kKvHeads = it::kKvHeads;
inline constexpr int kHeadDim = it::kHeadDim;
inline constexpr int kDRel = it::kDRel;
inline constexpr int kRelExtent = it::kRelExtent;
inline constexpr int kWindow = it::kWindow;
inline constexpr int kConvK = it::kConvK;
inline constexpr int kAttnResBlock = it::kAttnResBlock;
inline constexpr int kExperts = it::kExperts;
inline constexpr int kMoeInter = it::kMoeInter;
inline constexpr int kVocab = it::kVocab;
inline constexpr int kUnpadded = it::kUnpadded;
inline constexpr int kNovfp4Layers = it::kNovfp4Layers;
inline constexpr int kFullLayer = it::kFullLayer;
inline constexpr int kQDim = it::kQDim;
inline constexpr int kKvDim = it::kKvDim;
inline constexpr int kRelDim = it::kRelDim;
inline constexpr int kGateUp = it::kGateUp;

inline bool IsFull(int layer) { return it::IsFull(layer); }
inline const char *Shard0() { return it::Shard0(); }
inline std::string Llm(const std::string &rest) { return it::Llm(rest); }
inline std::string Layer(int l, const std::string &rest)
{
    return it::Layer(l, rest);
}

inline void Push(std::vector<synthtest::FakeTensor> &out, std::string name,
                 std::string dtype, std::vector<int64_t> shape,
                 std::vector<uint8_t> data)
{
    it::Push(out, std::move(name), std::move(dtype), std::move(shape),
             std::move(data));
}

// Per-expert source planes. w3 deliberately has no amax: the converter must
// give it w1's global scale.
inline std::vector<synthtest::FakeTensor> MakeExpertPlane(int layer)
{
    std::vector<synthtest::FakeTensor> t;
    const int64_t I = kMoeInter;
    const int64_t H = kHidden;
    const bool nvfp4 = layer < kNovfp4Layers;
    for (int e = 0; e < kExperts; ++e) {
        const std::string p =
            absl::StrCat("model.llm.layers.", layer, ".mlp.experts.", e);
        const float amax1 = 0.08f + 0.001f * static_cast<float>(e);
        const float amax2 = 0.04f + 0.001f * static_cast<float>(e);
        if (nvfp4) {
            Push(t, p + ".w1.weight", "U8", {I, H / 2},
                 it::Nibbles(I * (H / 2), static_cast<uint8_t>(3 + e)));
            Push(t, p + ".w1.scale", "F8_E4M3", {I, H / 16},
                 it::ScalesE4m3(I * (H / 16), static_cast<uint8_t>(5 + e)));
            Push(t, p + ".w1.amax", "F32", {1},
                 synthtest::MakeF32Values(1, [amax1](int64_t) { return amax1; }));
            Push(t, p + ".w3.weight", "U8", {I, H / 2},
                 it::Nibbles(I * (H / 2), static_cast<uint8_t>(7 + e)));
            Push(t, p + ".w3.scale", "F8_E4M3", {I, H / 16},
                 it::ScalesE4m3(I * (H / 16), static_cast<uint8_t>(9 + e)));
            Push(t, p + ".w2.weight", "U8", {H, I / 2},
                 it::Nibbles(H * (I / 2), static_cast<uint8_t>(11 + e)));
            Push(t, p + ".w2.scale", "F8_E4M3", {H, I / 16},
                 it::ScalesE4m3(H * (I / 16), static_cast<uint8_t>(13 + e)));
            Push(t, p + ".w2.amax", "F32", {1},
                 synthtest::MakeF32Values(1, [amax2](int64_t) { return amax2; }));
        } else {
            Push(t, p + ".w1.weight", "F8_E4M3", {I, H},
                 it::E4m3Bytes(I * H, static_cast<uint8_t>(3 + e)));
            Push(t, p + ".w1.scale", "U8", {I, H / 32},
                 it::Ue8m0Scales(I * (H / 32)));
            Push(t, p + ".w1.amax", "F32", {1},
                 synthtest::MakeF32Values(1, [amax1](int64_t) { return amax1; }));
            Push(t, p + ".w3.weight", "F8_E4M3", {I, H},
                 it::E4m3Bytes(I * H, static_cast<uint8_t>(5 + e)));
            Push(t, p + ".w3.scale", "U8", {I, H / 32},
                 it::Ue8m0Scales(I * (H / 32)));
            Push(t, p + ".w2.weight", "F8_E4M3", {H, I},
                 it::E4m3Bytes(H * I, static_cast<uint8_t>(7 + e)));
            Push(t, p + ".w2.scale", "U8", {H, I / 32},
                 it::Ue8m0Scales(H * (I / 32)));
            Push(t, p + ".w2.amax", "F32", {1},
                 synthtest::MakeF32Values(1, [amax2](int64_t) { return amax2; }));
        }
    }
    Push(t, Layer(layer, "mlp.experts.w13.outer_scale_denominator"), "F32",
         {1}, synthtest::MakeF32Values(1, [](int64_t) { return 2688.0f; }));
    Push(t, Layer(layer, "mlp.experts.w2.outer_scale_denominator"), "F32",
         {1}, synthtest::MakeF32Values(1, [](int64_t) { return 2688.0f; }));
    return t;
}

inline void WriteConfig(const std::filesystem::path &dir)
{
    std::string local;
    for (int l = 0; l < kLayers; ++l) {
        if (IsFull(l)) continue;
        if (!local.empty()) local += ",";
        local += std::to_string(l);
    }
    const std::string text = absl::StrCat(
        "{\n"
        "  \"architectures\": [\"Inkling2ForConditionalGeneration\"],\n"
        "  \"model_type\": \"inkling2_mm_model\",\n"
        "  \"eos_token_id\": 200006,\n"
        "  \"text_config\": {\n"
        "    \"hidden_size\": ", kHidden,
        ",\n    \"num_hidden_layers\": ", kLayers,
        ",\n    \"vocab_size\": ", kVocab,
        ",\n    \"unpadded_vocab_size\": ", kUnpadded,
        ",\n    \"num_attention_heads\": ", kHeads,
        ",\n    \"num_key_value_heads\": ", kKvHeads,
        ",\n    \"head_dim\": ", kHeadDim,
        ",\n    \"d_rel\": ", kDRel,
        ",\n    \"rel_extent\": ", kRelExtent,
        ",\n    \"sliding_window_size\": ", kWindow,
        ",\n    \"sconv_kernel_size\": ", kConvK,
        ",\n    \"n_layers_per_attnres_block\": ", kAttnResBlock,
        ",\n    \"n_routed_experts\": ", kExperts,
        ",\n    \"num_experts_per_tok\": 2"
        ",\n    \"intermediate_size\": ", kMoeInter,
        ",\n    \"n_shared_experts\": 0"
        ",\n    \"route_scale\": 8.0"
        ",\n    \"rms_norm_eps\": 1e-06"
        ",\n    \"qk_l2_clip_threshold\": 22.627416997969522"
        ",\n    \"rel_l2_clip_threshold\": 8.0"
        ",\n    \"log_scaling_n_floor\": 8192"
        ",\n    \"log_scaling_alpha\": 0.1"
        ",\n    \"mlp_gate_softcap\": 4.0"
        ",\n    \"mlp_up_softcap\": 25.0"
        ",\n    \"final_logit_softcapping\": 30.0"
        ",\n    \"local_layer_ids\": [", local, "]\n"
        "  }\n"
        "}\n");
    std::ofstream f(dir / "config.json");
    f << text;
}

inline void WriteQuantConfig(const std::filesystem::path &dir)
{
    std::string nvfp4, mxfp8;
    for (int l = 0; l < kLayers; ++l) {
        const bool nv = l < kNovfp4Layers;
        for (const char *kind : {"w13", "w2"}) {
            std::string &dst = nv ? nvfp4 : mxfp8;
            if (!dst.empty()) dst += ",";
            dst += absl::StrCat("\"model.llm.layers.", l, ".mlp.experts.",
                                kind, "_weight\"");
        }
    }
    std::ofstream f(dir / "hf_quant_config.json");
    f << absl::StrCat(
        "{\"model\": {\"parameter_groups\": [",
        "{\"compute_dtype\": \"nvfp4\", \"tensors\": [", nvfp4, "]}, ",
        "{\"compute_dtype\": \"mxfp8\", \"tensors\": [", mxfp8, "]}]}}\n");
}

// Writes the complete synthetic checkpoint. `sane=true` renders the bounded
// BF16/F32 field used by the numeric tests; packed/FP8 expert payloads and the
// amax/denominator tensors are untouched.
inline void WriteCheckpoint(const std::filesystem::path &dir, bool sane = true)
{
    WriteConfig(dir);
    WriteQuantConfig(dir);

    std::vector<synthtest::FakeTensor> t;
    Push(t, Llm("embed.weight"), "BF16", {kVocab, kHidden},
         synthtest::MakeBf16(kVocab * kHidden));
    Push(t, Llm("unembed.weight"), "BF16", {kVocab, kHidden},
         synthtest::MakeBf16(kVocab * kHidden));
    Push(t, Llm("embed_norm.weight"), "BF16", {kHidden},
         synthtest::MakeBf16(kHidden));
    Push(t, Llm("norm.weight"), "BF16", {kHidden}, synthtest::MakeBf16(kHidden));
    Push(t, Llm("attn_res.output_query"), "F32", {kHidden},
         synthtest::MakeF32Values(kHidden, [](int64_t i) {
             return 0.001f * static_cast<float>(i + 1);
         }));
    for (int l = 0; l < kLayers; ++l) {
        Push(t, Llm(absl::StrCat("attn_res.mlp_queries.", l)), "F32", {kHidden},
             synthtest::MakeF32Values(kHidden, [l](int64_t i) {
                 return 0.0005f * static_cast<float>(i + 1 + l);
             }));
        if (l == 0) continue;
        const std::vector<int64_t> shape =
            IsFull(l) ? std::vector<int64_t>{3, kHidden}
                      : std::vector<int64_t>{kHidden};
        const int64_t n = IsFull(l) ? 3 * kHidden : kHidden;
        Push(t, Llm(absl::StrCat("attn_res.attn_queries.", l - 1)), "F32", shape,
             synthtest::MakeF32Values(n, [l](int64_t i) {
                 return 0.0007f * static_cast<float>(i + 1 + l);
             }));
    }
    Push(t, "model.visual.backbone.ln_pre.weight", "BF16", {kHidden},
         synthtest::MakeBf16(kHidden));
    Push(t, "model.visual.proj_out.weight", "BF16", {kHidden, kHidden},
         synthtest::MakeBf16(kHidden * kHidden));
    // MTP ballast: a separate file in the real release, not part of the text
    // tower. It must be stripped and counted, never applied.
    Push(t, "fuse_weight", "BF16", {6, 8}, synthtest::MakeBf16(48));

    for (int l = 0; l < kLayers; ++l) {
        auto layer_t = it::MakeLayerTensors(l);
        t.insert(t.end(), layer_t.begin(), layer_t.end());
        auto plane = MakeExpertPlane(l);
        t.insert(t.end(), plane.begin(), plane.end());
    }
    if (sane) it::RenderSaneValues(t);
    synthtest::WriteSafetensors(dir, Shard0(), t);
}

// The exact BF16 source of one dense tensor as float, after the same sane
// render WriteCheckpoint applies. Used by the residual reconstruction test.
inline std::vector<float> SourceDenseF32(int layer, const std::string &name)
{
    auto ts = it::MakeLayerTensors(layer);
    it::RenderSaneValues(ts);
    for (const auto &t : ts) {
        if (t.name != name) continue;
        std::vector<float> out(t.data.size() / 2);
        for (size_t i = 0; i < out.size(); ++i) {
            const uint16_t b = static_cast<uint16_t>(
                t.data[2 * i] | (t.data[2 * i + 1] << 8));
            const uint32_t bits = static_cast<uint32_t>(b) << 16;
            std::memcpy(&out[i], &bits, sizeof(float));
        }
        return out;
    }
    return {};
}

}  // namespace nibblingtest
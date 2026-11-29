#pragma once

// Shared fixture builder for the Cosmos3-Edge converter / loader / model /
// kernel tests. Tensor-writing primitives live in the family-neutral
// test_synth_checkpoint.h (suite-autonomy invariant) and are re-exported here.
//
// The synthetic checkpoint reproduces the SHAPE of the real one, because the
// shape is where the ingest can go wrong:
//   * the weights sit in a `transformer/` SUBDIRECTORY, next to a
//     `transformer/config.json`, not at the checkpoint root;
//   * every layer carries BOTH pathways — the text one (ingested) and the
//     generation one (ballast, counted) — so a converter that ignores the split
//     is caught by the deferred counts, not by a crash;
//   * `vision_encoder/` and `vae/` shards exist and must be counted, not read;
//   * attention is RECTANGULAR (heads*head_dim != hidden_size) exactly like the
//     real model, and q|k|v arrive as three separate projections.

#include "test_synth_checkpoint.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace cosmotest {

using synthtest::FakeTensor;
using synthtest::MakeBf16;
using synthtest::MakeBf16Values;
using synthtest::MakeF32Values;
using synthtest::TensorNamesIn;
using synthtest::WriteSafetensors;

struct CosmosTestConfig {
    int hidden_size = 64;
    int intermediate_size = 128;
    int vocab_size = 96;
    int num_layers = 2;
    int num_attention_heads = 4;
    int num_key_value_heads = 2;
    int head_dim = 8;   // 4*8 = 32 != 64: rectangular attention, like the real model
    double rms_norm_eps = 1e-5;
    double rope_theta = 1.0e8;
    int eos_id = 11;
    int pad_id = 11;
};

inline const CosmosTestConfig &TestCfg()
{
    static CosmosTestConfig cfg;
    return cfg;
}

inline int QSize() { return TestCfg().num_attention_heads * TestCfg().head_dim; }
inline int KVSize() { return TestCfg().num_key_value_heads * TestCfg().head_dim; }

inline std::string ConfigJson(bool text_config_agrees = true,
                              const std::string &hidden_act = "relu2")
{
    const auto &c = TestCfg();
    const int root_hidden = text_config_agrees ? c.hidden_size : c.hidden_size * 2;
    // The pipeline root: a nested text_config plus the multimodal settings the
    // ingest ignores.
    return std::string("{\n") +
           "  \"architectures\": [\"Cosmos3EdgeForConditionalGeneration\"],\n" +
           "  \"model_type\": \"cosmos3_edge\",\n" +
           "  \"tie_word_embeddings\": false,\n" +
           "  \"image_token_id\": 19, \"video_token_id\": 18,\n" +
           "  \"vision_start_token_id\": 20, \"vision_end_token_id\": 21,\n" +
           "  \"text_config\": {\n" +
           "    \"hidden_act\": \"" + hidden_act + "\",\n" +
           "    \"hidden_size\": " + std::to_string(root_hidden) + ",\n" +
           "    \"num_hidden_layers\": " + std::to_string(c.num_layers) + ",\n" +
           "    \"num_attention_heads\": " + std::to_string(c.num_attention_heads) + ",\n" +
           "    \"num_key_value_heads\": " + std::to_string(c.num_key_value_heads) + ",\n" +
           "    \"head_dim\": " + std::to_string(c.head_dim) + ",\n" +
           "    \"intermediate_size\": " + std::to_string(c.intermediate_size) + ",\n" +
           "    \"vocab_size\": " + std::to_string(c.vocab_size) + ",\n" +
           "    \"rms_norm_eps\": 1e-05,\n" +
           "    \"eos_token_id\": " + std::to_string(c.eos_id) + ",\n" +
           "    \"rope_parameters\": {\"rope_theta\": 100000000, "
           "\"mrope_section\": [24, 20, 20], \"rope_type\": \"default\"}\n" +
           "  }\n}\n";
}

inline std::string TransformerConfigJson(bool qk_norm_for_text = false,
                                         const std::string &hidden_act = "relu2")
{
    const auto &c = TestCfg();
    return std::string("{\n") +
           "  \"_class_name\": \"Cosmos3OmniTransformer\",\n" +
           "  \"backbone_type\": \"cosmos3_edge_nemotron_dense\",\n" +
           "  \"hidden_act\": \"" + hidden_act + "\",\n" +
           "  \"qk_norm_for_text\": " + (qk_norm_for_text ? "true" : "false") + ",\n" +
           "  \"hidden_size\": " + std::to_string(c.hidden_size) + ",\n" +
           "  \"num_hidden_layers\": " + std::to_string(c.num_layers) + ",\n" +
           "  \"num_attention_heads\": " + std::to_string(c.num_attention_heads) + ",\n" +
           "  \"num_key_value_heads\": " + std::to_string(c.num_key_value_heads) + ",\n" +
           "  \"head_dim\": " + std::to_string(c.head_dim) + ",\n" +
           "  \"intermediate_size\": " + std::to_string(c.intermediate_size) + ",\n" +
           "  \"vocab_size\": " + std::to_string(c.vocab_size) + ",\n" +
           "  \"rms_norm_eps\": 1e-05,\n" +
           "  \"rope_theta\": 100000000,\n" +
           "  \"rope_scaling\": {\"mrope_section\": [24, 20, 20]}\n}\n";
}

// The TEXT pathway of one layer, as the checkpoint spells it.
//
// `sane` selects the weight generator. The default (`MakeBf16`) writes raw BF16
// bit patterns 0..65535, which encode NaNs, infinities and 1e38 in the middle of
// the range: fine for a shape/count assertion, useless for a NUMERIC one (4-bit
// error against a NaN is not a number). A case that compares decoded weights
// against their source must ask for the sane generator.
inline void PushTextLayer(std::vector<FakeTensor> &out, int l, bool sane = false)
{
    const auto &c = TestCfg();
    const std::string base = "layers." + std::to_string(l) + ".";
    auto w = [sane](int64_t n, uint32_t salt) {
        if (!sane) return MakeBf16(n);
        // Deterministic, well-conditioned values in [-1, 1].
        return MakeBf16Values(n, [salt](int64_t i) {
            const uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt;
            return static_cast<float>(h % 2001u) / 1000.0f - 1.0f;
        });
    };
    out.push_back({base + "input_layernorm.weight", "BF16", {c.hidden_size},
                   MakeBf16Values(c.hidden_size, [](int64_t) { return 1.0f; })});
    out.push_back({base + "post_attention_layernorm.weight", "BF16",
                   {c.hidden_size},
                   MakeBf16Values(c.hidden_size, [](int64_t) { return 1.0f; })});
    out.push_back({base + "self_attn.to_q.weight", "BF16",
                   {QSize(), c.hidden_size}, w(QSize() * c.hidden_size, 1)});
    out.push_back({base + "self_attn.to_k.weight", "BF16",
                   {KVSize(), c.hidden_size}, w(KVSize() * c.hidden_size, 2)});
    out.push_back({base + "self_attn.to_v.weight", "BF16",
                   {KVSize(), c.hidden_size}, w(KVSize() * c.hidden_size, 3)});
    out.push_back({base + "self_attn.to_out.weight", "BF16",
                   {c.hidden_size, QSize()}, w(c.hidden_size * QSize(), 4)});
    out.push_back({base + "mlp.up_proj.weight", "BF16",
                   {c.intermediate_size, c.hidden_size},
                   w(c.intermediate_size * c.hidden_size, 5)});
    out.push_back({base + "mlp.down_proj.weight", "BF16",
                   {c.hidden_size, c.intermediate_size},
                   w(c.hidden_size * c.intermediate_size, 6)});
}

// The GENERATION pathway of one layer: every one of these must be counted and
// none of them may reach the artifact.
inline void PushGenLayer(std::vector<FakeTensor> &out, int l)
{
    const auto &c = TestCfg();
    const std::string base = "layers." + std::to_string(l) + ".";
    out.push_back({base + "self_attn.add_q_proj.weight", "BF16",
                   {QSize(), c.hidden_size}, MakeBf16(QSize() * c.hidden_size)});
    out.push_back({base + "self_attn.k_norm_und_for_gen.weight", "BF16",
                   {c.head_dim}, MakeBf16(c.head_dim)});
    out.push_back({base + "input_layernorm_moe_gen.weight", "BF16",
                   {c.hidden_size}, MakeBf16(c.hidden_size)});
    out.push_back({base + "mlp_moe_gen.up_proj.weight", "BF16",
                   {c.intermediate_size, c.hidden_size},
                   MakeBf16(c.intermediate_size * c.hidden_size)});
}

// Writes a whole synthetic checkpoint and returns its root.
//
// `sane_projections` switches the text-pathway projections to the
// well-conditioned generator (see PushTextLayer). A NUMERIC case must set it;
// a shape/count case may leave it off.
inline std::filesystem::path MakeCosmosCheckpoint(
    int num_layers = 2, const std::string &extra_tensor = "",
    bool text_config_agrees = true, bool qk_norm_for_text = false,
    const std::string &hidden_act = "relu2", bool sane_projections = false)
{
    namespace fs = std::filesystem;
    const auto &c = TestCfg();
    static int counter = 0;
    const fs::path root = fs::temp_directory_path() /
                          ("cosmos_ckpt_" + std::to_string(::getpid()) + "_" +
                           std::to_string(counter++));
    fs::remove_all(root);
    fs::create_directories(root / "transformer");
    fs::create_directories(root / "vision_encoder");
    fs::create_directories(root / "vae");

    { std::ofstream f(root / "config.json"); f << ConfigJson(text_config_agrees, hidden_act); }
    { std::ofstream f(root / "transformer" / "config.json");
      f << TransformerConfigJson(qk_norm_for_text, hidden_act); }

    std::vector<FakeTensor> tf;
    tf.push_back({"embed_tokens.weight", "BF16", {c.vocab_size, c.hidden_size},
                  sane_projections
                      ? MakeBf16Values(c.vocab_size * c.hidden_size,
                                       [](int64_t i) {
                                           const uint32_t h =
                                               static_cast<uint32_t>(i) * 2654435761u + 11u;
                                           return static_cast<float>(h % 2001u) / 1000.0f - 1.0f;
                                       })
                      : MakeBf16(c.vocab_size * c.hidden_size)});
    tf.push_back({"lm_head.weight", "BF16", {c.vocab_size, c.hidden_size},
                  MakeBf16Values(c.vocab_size * c.hidden_size,
                                 [](int64_t i) { return 0.25f + 0.001f * static_cast<float>(i % 17); })});
    tf.push_back({"norm.weight", "BF16", {c.hidden_size},
                  MakeBf16Values(c.hidden_size, [](int64_t) { return 1.0f; })});
    tf.push_back({"norm_moe_gen.weight", "BF16", {c.hidden_size},
                  MakeBf16(c.hidden_size)});
    for (int l = 0; l < num_layers; ++l) {
        PushTextLayer(tf, l, sane_projections);
        PushGenLayer(tf, l);
    }
    // Generation-only globals: the latent projections, the timestep MLP and the
    // action heads.
    tf.push_back({"proj_in.weight", "BF16", {c.hidden_size, 4}, MakeBf16(c.hidden_size * 4)});
    tf.push_back({"proj_in.bias", "BF16", {c.hidden_size}, MakeBf16(c.hidden_size)});
    tf.push_back({"proj_out.weight", "BF16", {4, c.hidden_size}, MakeBf16(c.hidden_size * 4)});
    tf.push_back({"proj_out.bias", "BF16", {4}, MakeBf16(4)});
    tf.push_back({"time_embedder.linear_1.weight", "BF16", {c.hidden_size, 8},
                  MakeBf16(c.hidden_size * 8)});
    tf.push_back({"time_embedder.linear_1.bias", "BF16", {c.hidden_size},
                  MakeBf16(c.hidden_size)});
    tf.push_back({"action_modality_embed", "BF16", {c.hidden_size}, MakeBf16(c.hidden_size)});
    tf.push_back({"action_proj_in.fc.weight", "BF16", {8, c.hidden_size},
                  MakeBf16(8 * c.hidden_size)});
    if (!extra_tensor.empty())
        tf.push_back({extra_tensor, "BF16", {c.hidden_size}, MakeBf16(c.hidden_size)});

    WriteSafetensors(root / "transformer",
                     "diffusion_pytorch_model-00001-of-00002.safetensors", tf);

    WriteSafetensors(root / "vision_encoder", "model.safetensors",
                     {{"vision_layers.0.attn.qkv.weight", "BF16", {8, 8}, MakeBf16(64)},
                      {"vision_layers.0.attn.proj.weight", "BF16", {8, 8}, MakeBf16(64)}});
    WriteSafetensors(root / "vae", "diffusion_pytorch_model.safetensors",
                     {{"decoder.conv_in.weight", "BF16", {8, 8}, MakeBf16(64)},
                      {"encoder.conv_in.weight", "BF16", {8, 8}, MakeBf16(64)},
                      {"quant_conv.weight", "BF16", {8, 8}, MakeBf16(64)}});

    // The tokenizer the converter bridges: markers at the ids the real
    // checkpoint uses (im_start 10, im_end 11).
#ifndef TOKENIZER_TEST_DATA_DIR
#define TOKENIZER_TEST_DATA_DIR "tests/data"
#endif
    const fs::path tok_src =
        fs::path(TOKENIZER_TEST_DATA_DIR) / "synthetic_cosmos_tok.json";
    fs::copy_file(tok_src, root / "tokenizer.json",
                  fs::copy_options::overwrite_existing);
    fs::create_directories(root / "text_tokenizer");
    fs::copy_file(tok_src, root / "text_tokenizer" / "tokenizer.json",
                  fs::copy_options::overwrite_existing);
    { std::ofstream f(root / "text_tokenizer" / "tokenizer_config.json");
      f << "{\"add_bos_token\": false, \"bos_token\": \"<s>\", "
           "\"eos_token\": \"<|im_end|>\", \"pad_token\": \"<|im_end|>\", "
           "\"unk_token\": \"<unk>\"}\n"; }
    return root;
}

} // namespace cosmotest

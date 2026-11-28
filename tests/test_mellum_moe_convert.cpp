// Mellum2 converter stage (Model Ingestion Protocol stages 1/2): config parsing,
// tensor classification, quantization policy, and — from Task 2 — a synthetic
// end-to-end conversion labelled `convert` with a bounded TIMEOUT.
//
// The frozen geometry gate is relaxed for the fixture with
// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY (a test property, never a compile define).
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "lsxcommon/mellum_moe_convert.h"
#include <lsxcommon/mellum_moe_constants.h>

using namespace lsxcommon::mellum;
namespace fs = std::filesystem;

namespace {

std::string ReadAll(const fs::path &p)
{
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// The checkpoint's config.json, verbatim in the fields the converter reads.
std::string RealConfigJson()
{
    return R"({
  "architectures": ["MellumForCausalLM"],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 0,
  "dtype": "bfloat16",
  "eos_token_id": 28,
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 2304,
  "intermediate_size": 7168,
  "layer_types": ["sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention"],
  "mlp_layer_types": ["sparse","sparse","sparse","sparse","sparse","sparse","sparse","sparse",
                      "sparse","sparse","sparse","sparse","sparse","sparse","sparse","sparse",
                      "sparse","sparse","sparse","sparse","sparse","sparse","sparse","sparse",
                      "sparse","sparse","sparse","sparse"],
  "max_position_embeddings": 131072,
  "model_type": "mellum",
  "moe_intermediate_size": 896,
  "norm_topk_prob": true,
  "num_attention_heads": 32,
  "num_experts": 64,
  "num_experts_per_tok": 8,
  "num_hidden_layers": 28,
  "num_key_value_heads": 4,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {
    "full_attention": {"rope_type": "yarn", "rope_theta": 500000.0, "factor": 16.0,
                       "original_max_position_embeddings": 8192, "beta_fast": 32.0,
                       "beta_slow": 1.0, "attention_factor": 1.2772588722239782},
    "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0}
  },
  "sliding_window": 1024,
  "tie_word_embeddings": false,
  "use_sliding_window": true,
  "vocab_size": 98304
})";
}

fs::path WriteConfigDir(const std::string &json)
{
    fs::path dir = fs::temp_directory_path() / "lsx_mellum_cfg";
    fs::remove_all(dir);
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << json;
    return dir;
}

} // namespace

TEST_CASE("ParseMellumConfig reads the geometry, the layer table and both rope "
          "blocks",
          "[mellum][convert]")
{
    const fs::path dir = WriteConfigDir(RealConfigJson());
    auto top = ParseMellumConfig(dir.string());
    REQUIRE(top.error_msg.empty());

    CHECK(top.hidden_size == 2304);
    CHECK(top.num_layers == 28);
    CHECK(top.num_attention_heads == 32);
    CHECK(top.num_key_value_heads == 4);
    CHECK(top.head_dim == 128);
    CHECK(top.vocab_size == 98304);
    CHECK(top.moe_intermediate_size == 896);
    CHECK(top.num_experts == 64);
    CHECK(top.num_experts_per_tok == 8);
    CHECK(top.sliding_window == 1024);
    CHECK(top.rms_norm_eps == Catch::Approx(1e-6));
    CHECK(top.eos_token_id == 28);
    CHECK(top.bos_token_id == 0);
    CHECK(top.num_full_attn_layers == 7);

    REQUIRE(top.layer_types.size() == 28);
    CHECK(top.layer_types[0] == "sliding_attention");
    CHECK(top.layer_types[3] == "full_attention");
    CHECK(top.layer_types[27] == "full_attention");

    // Two DIFFERENT rope blocks: a single global theta decodes garbage on one
    // of the two layer kinds.
    CHECK(top.rope_theta_sliding == Catch::Approx(500000.0));
    CHECK(top.rope_theta_full == Catch::Approx(500000.0));
    CHECK(top.full_rope.yarn);
    CHECK(top.full_rope.factor == Catch::Approx(16.0));
    CHECK(top.full_rope.original_max_position_embeddings == 8192);
    CHECK(top.full_rope.attention_factor == Catch::Approx(1.2772588722239782));
    CHECK_FALSE(top.sliding_rope.yarn);

    std::error_code ec;
    fs::remove_all(dir, ec);
}

TEST_CASE("ParseMellumConfig fails on a missing config", "[mellum][convert]")
{
    auto top = ParseMellumConfig("/nonexistent_dir_lsx_mellum");
    CHECK_FALSE(top.error_msg.empty());
}

TEST_CASE("ParseMellumConfig rejects a semantics drift the kernels cannot express",
          "[mellum][convert]")
{
    const auto rewrite = [](const char *needle, const char *replacement) {
        std::string j = RealConfigJson();
        const auto at = j.find(needle);
        REQUIRE(at != std::string::npos);
        j.replace(at, std::char_traits<char>::length(needle), replacement);
        const fs::path dir = WriteConfigDir(j);
        auto top = ParseMellumConfig(dir.string());
        std::error_code ec;
        fs::remove_all(dir, ec);
        return top;
    };

    // A layer table of the wrong length: which layers use which rope table is
    // then undecidable.
    CHECK_FALSE(rewrite("\"num_hidden_layers\": 28",
                        "\"num_hidden_layers\": 27").error_msg.empty());
    // hidden_act != silu is a different activation than the SwiGLU kernel.
    CHECK_FALSE(rewrite("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"")
                    .error_msg.empty());
    // The two frozen-geometry gates below only run when the synthetic escape
    // hatch is OFF — that is the production path — so the test turns it off for
    // the duration (ctest sets it to 1 for every synthetic-geometry stage).
    const auto rewrite_frozen = [&rewrite](const char *needle,
                                          const char *replacement) {
        unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
        auto top = rewrite(needle, replacement);
        setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
        return top;
    };
    // A full layer that is not every fourth one means the converter and the
    // kernel disagree about which rope table applies.
    CHECK_FALSE(rewrite_frozen("\"sliding_attention\",\"sliding_attention\",\"full_attention\",",
                               "\"sliding_attention\",\"full_attention\",\"sliding_attention\",")
                    .error_msg.empty());
    // A missing full_attention YaRN block would silently become plain RoPE.
    CHECK_FALSE(rewrite_frozen("\"full_attention\": {\"rope_type\": \"yarn\"",
                               "\"full_attention\": {\"rope_type\": \"default\"")
                    .error_msg.empty());
}

TEST_CASE("classify_mellum_tensor maps every real name and refuses the rest",
          "[mellum][convert]")
{
    using K = MellumTensorKind;
    const struct {
        const char *name;
        K kind;
    } kCases[] = {
        {"model.embed_tokens.weight", K::Embed},
        {"lm_head.weight", K::LmHead},
        {"model.norm.weight", K::FinalNorm},
        {"model.layers.0.input_layernorm.weight", K::InputNorm},
        {"model.layers.0.post_attention_layernorm.weight", K::PostNorm},
        {"model.layers.0.self_attn.q_proj.weight", K::AttnQ},
        {"model.layers.0.self_attn.k_proj.weight", K::AttnK},
        {"model.layers.0.self_attn.v_proj.weight", K::AttnV},
        {"model.layers.0.self_attn.o_proj.weight", K::AttnO},
        {"model.layers.0.self_attn.q_norm.weight", K::AttnQNorm},
        {"model.layers.0.self_attn.k_norm.weight", K::AttnKNorm},
        {"model.layers.7.mlp.gate.weight", K::RouterGate},
        {"model.layers.7.mlp.experts.63.gate_proj.weight", K::ExpertGate},
        {"model.layers.7.mlp.experts.63.down_proj.weight", K::ExpertDown},
        {"model.layers.7.mlp.experts.63.up_proj.weight", K::ExpertUp},
    };
    for (const auto &c : kCases) {
        INFO(c.name);
        const auto p = classify_mellum_tensor(c.name);
        CHECK(p.kind == c.kind);
    }
    CHECK(classify_mellum_tensor("model.layers.7.mlp.experts.63.gate_proj.weight")
              .layer == 7);
    CHECK(classify_mellum_tensor("model.layers.7.mlp.experts.63.up_proj.weight")
              .expert == 63);
    CHECK(classify_mellum_tensor("model.layers.0.input_layernorm.weight").layer ==
          0);
    CHECK(classify_mellum_tensor("model.layers.0.input_layernorm.weight").expert ==
          -1);

    // Names this checkpoint does not have are errors, never silent skips.
    for (const char *bad : {"model.layers.0.mlp.shared_expert.gate_proj.weight",
                            "model.layers.0.mlp.gate_proj.weight",
                            "model.layers.0.self_attn.q_proj.bias",
                            "vision_model.patch_embed.weight",
                            "model.layers.28.self_attn.q_proj.weight"})
        CHECK(classify_mellum_tensor(bad).kind == K::Unknown);
}

TEST_CASE("mellum quantization policy keeps norms, router and edges precise",
          "[mellum][convert]")
{
    using K = MellumTensorKind;
    CHECK(mellum_tensor_is_nvfp4(K::AttnQ));
    CHECK(mellum_tensor_is_nvfp4(K::AttnO));
    CHECK(mellum_tensor_is_nvfp4(K::ExpertGate));
    CHECK(mellum_tensor_is_nvfp4(K::ExpertDown));
    CHECK(mellum_tensor_is_nvfp4(K::ExpertUp));
    // The router moves the top-k SELECTION, the norms are per-head scales and
    // the head multiplies every logit: all three stay precise.
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::RouterGate));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::AttnQNorm));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::AttnKNorm));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::InputNorm));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::FinalNorm));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::Embed));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::LmHead));

    CHECK(mellum_tensor_is_routed_expert(K::ExpertGate));
    CHECK(mellum_tensor_is_routed_expert(K::ExpertUp));
    CHECK(mellum_tensor_is_routed_expert(K::ExpertDown));
    CHECK_FALSE(mellum_tensor_is_routed_expert(K::RouterGate));
    // This checkpoint has no shared expert at all.
    CHECK_FALSE(mellum_tensor_has_shared_expert());
}

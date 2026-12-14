// Feynman-0-Flash converter suite: frozen sibling passport, real-config
// agreement, card-name identity, BF16 routed-expert requantization, and the
// family fixture's router-bias record (A3.8).
#include <catch2/catch_test_macros.hpp>

#include <simdjson.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "test_manifest_query_root.h"
#include "glm_moe_feynman_constants.h"
#include "glm_moe_flash_constants.h"
#include "test_glm_moe_flash_fixture.h"

#include "lsxcommon/glm_moe_flash_convert.h"
#include "lsxcommon/schema.h"

namespace fs = std::filesystem;

using namespace lsxcommon;
using namespace lsxcommon::glm_moe_flash;
namespace feynman_frozen = lsxcommon::glm_moe_feynman::frozen;

TEST_CASE("feynman frozen passport matches the GLM-5.3-Flash tower")
{
    STATIC_REQUIRE(feynman_frozen::kHidden == 4096);
    STATIC_REQUIRE(feynman_frozen::kLayers == 45);
    STATIC_REQUIRE(feynman_frozen::kMtpLayer == 45);
    STATIC_REQUIRE(feynman_frozen::kHeads == 64);
    STATIC_REQUIRE(feynman_frozen::kHeadDim == 128);
    STATIC_REQUIRE(feynman_frozen::kQkHeadDim == 256);
    STATIC_REQUIRE(feynman_frozen::kQLora == 1536);
    STATIC_REQUIRE(feynman_frozen::kKvLora == 512);
    STATIC_REQUIRE(feynman_frozen::kNumExperts == 288);
    STATIC_REQUIRE(feynman_frozen::kTopK == 8);
    STATIC_REQUIRE(feynman_frozen::kMoeIntermediate == 2048);
    STATIC_REQUIRE(feynman_frozen::kDenseIntermediate == 12288);
    STATIC_REQUIRE(feynman_frozen::kHcCount == 4);
    STATIC_REQUIRE(feynman_frozen::kConvKernel == 4);
    STATIC_REQUIRE(feynman_frozen::kGateLowrank == 128);
    STATIC_REQUIRE(feynman_frozen::kIndexerHeads == 32);
    STATIC_REQUIRE(feynman_frozen::kIndexerHeadDim == 128);
    STATIC_REQUIRE(feynman_frozen::kIndexerTopk == 2048);
    STATIC_REQUIRE(feynman_frozen::kIndexerKpool == 4);
    STATIC_REQUIRE(feynman_frozen::kVocab == 154880);
    STATIC_REQUIRE(feynman_frozen::kFirstKDense == 3);
    STATIC_REQUIRE(feynman_frozen::kKdaLayerCount == 34);
    STATIC_REQUIRE(feynman_frozen::kDsaLayerCount == 11);

    // The sibling pins every number against the parent passport; a source
    // drift becomes a compile error here rather than a silently wrong library.
    STATIC_REQUIRE(feynman_frozen::kHidden == glm_moe_flash::frozen::kHidden);
    STATIC_REQUIRE(feynman_frozen::kLayers == glm_moe_flash::frozen::kLayers);
    STATIC_REQUIRE(feynman_frozen::kMtpLayer == glm_moe_flash::frozen::kMtpLayer);
    STATIC_REQUIRE(feynman_frozen::kHeads == glm_moe_flash::frozen::kHeads);
    STATIC_REQUIRE(feynman_frozen::kHeadDim == glm_moe_flash::frozen::kHeadDim);
    STATIC_REQUIRE(feynman_frozen::kQkHeadDim ==
                   glm_moe_flash::frozen::kQkHeadDim);
    STATIC_REQUIRE(feynman_frozen::kQLora == glm_moe_flash::frozen::kQLora);
    STATIC_REQUIRE(feynman_frozen::kKvLora == glm_moe_flash::frozen::kKvLora);
    STATIC_REQUIRE(feynman_frozen::kConvKernel ==
                   glm_moe_flash::frozen::kConvKernel);
    STATIC_REQUIRE(feynman_frozen::kGateLowrank ==
                   glm_moe_flash::frozen::kGateLowrank);
    STATIC_REQUIRE(feynman_frozen::kFirstKDense ==
                   glm_moe_flash::frozen::kFirstKDense);
    STATIC_REQUIRE(feynman_frozen::kNumExperts ==
                   glm_moe_flash::frozen::kNumExperts);
    STATIC_REQUIRE(feynman_frozen::kTopK == glm_moe_flash::frozen::kTopK);
    STATIC_REQUIRE(feynman_frozen::kMoeIntermediate ==
                   glm_moe_flash::frozen::kMoeIntermediate);
    STATIC_REQUIRE(feynman_frozen::kDenseIntermediate ==
                   glm_moe_flash::frozen::kDenseIntermediate);
    STATIC_REQUIRE(feynman_frozen::kHcCount ==
                   glm_moe_flash::frozen::kHcCount);
    STATIC_REQUIRE(feynman_frozen::kHcFnRows ==
                   glm_moe_flash::frozen::kHcFnRows);
    STATIC_REQUIRE(feynman_frozen::kIndexerHeads ==
                   glm_moe_flash::frozen::kIndexerHeads);
    STATIC_REQUIRE(feynman_frozen::kIndexerHeadDim ==
                   glm_moe_flash::frozen::kIndexerHeadDim);
    STATIC_REQUIRE(feynman_frozen::kIndexerTopk ==
                   glm_moe_flash::frozen::kIndexerTopk);
    STATIC_REQUIRE(feynman_frozen::kIndexerKpool ==
                   glm_moe_flash::frozen::kIndexerKpool);
    STATIC_REQUIRE(feynman_frozen::kMoeFirstLayer ==
                   glm_moe_flash::frozen::kMoeFirstLayer);
    STATIC_REQUIRE(feynman_frozen::kRoutedScalingNum ==
                   glm_moe_flash::frozen::kRoutedScalingNum);
    STATIC_REQUIRE(feynman_frozen::kRoutedScalingDen ==
                   glm_moe_flash::frozen::kRoutedScalingDen);
    STATIC_REQUIRE(feynman_frozen::kVocab == glm_moe_flash::frozen::kVocab);

    for (int i = 0; i < feynman_frozen::kKdaLayerCount; ++i)
        CHECK(feynman_frozen::kKdaLayerIds[i] ==
              glm_moe_flash::frozen::kKdaLayerIds[i]);
    for (int i = 0; i < feynman_frozen::kDsaLayerCount; ++i)
        CHECK(feynman_frozen::kDsaLayerIds[i] ==
              glm_moe_flash::frozen::kDsaLayerIds[i]);

    REQUIRE(feynman_frozen::IsKdaLayer(0));
    REQUIRE(feynman_frozen::IsKdaLayer(44));
    REQUIRE_FALSE(feynman_frozen::IsKdaLayer(3));
    REQUIRE(feynman_frozen::IsDsaLayer(43));
    REQUIRE_FALSE(feynman_frozen::IsDsaLayer(42));
    REQUIRE(feynman_frozen::IsMoeLayer(3));
    REQUIRE(feynman_frozen::IsMoeLayer(45));
    REQUIRE_FALSE(feynman_frozen::IsMoeLayer(2));

    CHECK(std::string(lsxcommon::glm_moe_feynman::kType) ==
          "feynman-0-flash");
    CHECK(std::string(lsxcommon::glm_moe_feynman::kModelName) ==
          "Feynman-0-Flash");
}

TEST_CASE("ParseFlashConfig: real Feynman-0-Flash text_config")
{
    manifest_query::RequireSourceRoot();
    const fs::path dir = manifest_query::SourceDirFor("feynman-0-flash");
    const std::string cfg_path = (dir / "config.json").string();
    if (dir.empty() || !fs::exists(cfg_path))
        SKIP(std::string("Feynman-0-Flash checkpoint not present: ") +
             cfg_path);

    auto top = ParseFlashConfig(dir.string());
    REQUIRE(top.error_msg.empty());
    REQUIRE(top.hidden == 4096);
    REQUIRE(top.layers == 45);
    REQUIRE(top.vocab == 154880);
    REQUIRE(top.num_experts == 288);
    REQUIRE(top.top_k == 8);
    REQUIRE(top.hc_count == 4);
    REQUIRE(top.q_lora == 1536);
    REQUIRE(top.kv_lora == 512);
    REQUIRE(top.moe_intermediate == 2048);
    REQUIRE(top.dense_intermediate == 12288);
    REQUIRE(top.routed_scaling == 2.5);
    REQUIRE(top.eos_ids == (std::vector<int>{154820, 154827, 154829}));
    REQUIRE(top.pad_id == 154820);

    // Light-file agreement: every semantic the kernels hard-code matches the
    // checkpoint's own config.json (the Feynman checkpoint class is the
    // GLM-5.3-Flash tower, so a drift here is a wrong-answer bug).
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.load(cfg_path.c_str()).get(doc) == simdjson::SUCCESS);
    simdjson::dom::object tc;
    REQUIRE(doc["text_config"].get_object().get(tc) == simdjson::SUCCESS);
    auto iv = [&](const char *k) {
        int64_t v = 0;
        REQUIRE(tc[k].get_int64().get(v) == simdjson::SUCCESS);
        return static_cast<int>(v);
    };
    auto dv = [&](const char *k) {
        double v = 0.0;
        REQUIRE(tc[k].get_double().get(v) == simdjson::SUCCESS);
        return v;
    };
    CHECK(iv("hidden_size") == feynman_frozen::kHidden);
    CHECK(iv("num_hidden_layers") == feynman_frozen::kLayers);
    CHECK(iv("num_attention_heads") == feynman_frozen::kHeads);
    CHECK(iv("qk_head_dim") == feynman_frozen::kQkHeadDim);
    CHECK(iv("q_lora_rank") == feynman_frozen::kQLora);
    CHECK(iv("kv_lora_rank") == feynman_frozen::kKvLora);
    CHECK(iv("moe_intermediate_size") == feynman_frozen::kMoeIntermediate);
    CHECK(iv("intermediate_size") == feynman_frozen::kDenseIntermediate);
    CHECK(iv("n_routed_experts") == feynman_frozen::kNumExperts);
    CHECK(iv("num_experts_per_tok") == feynman_frozen::kTopK);
    CHECK(iv("hc_mult") == feynman_frozen::kHcCount);
    CHECK(iv("vocab_size") == feynman_frozen::kVocab);
    CHECK(iv("first_k_dense_replace") == feynman_frozen::kFirstKDense);
    CHECK(dv("swiglu_limit") == 10.0);
    CHECK(dv("routed_scaling_factor") == 2.5);
    CHECK(dv("hc_eps") == 1e-6);
    CHECK(iv("hc_sinkhorn_iters") == 20);
    CHECK(iv("index_head_dim") == feynman_frozen::kIndexerHeadDim);
    CHECK(iv("index_n_heads") == feynman_frozen::kIndexerHeads);
    CHECK(iv("index_topk") == feynman_frozen::kIndexerTopk);
    CHECK(iv("index_kpool") == feynman_frozen::kIndexerKpool);
    CHECK(iv("n_shared_experts") == 1);
    CHECK(tc["mla_use_nope"].get_bool().value());
    CHECK(tc["norm_topk_prob"].get_bool().value());
    {
        std::string_view scoring, method;
        REQUIRE(tc["scoring_func"].get_string().get(scoring) ==
                simdjson::SUCCESS);
        REQUIRE(tc["topk_method"].get_string().get(method) ==
                simdjson::SUCCESS);
        CHECK(scoring == "sigmoid");
        CHECK(method == "noaux_tc");
    }

    simdjson::dom::object lac;
    REQUIRE(tc["linear_attn_config"].get_object().get(lac) ==
            simdjson::SUCCESS);
    simdjson::dom::array kda_arr, full_arr;
    REQUIRE(lac["kda_layers"].get_array().get(kda_arr) == simdjson::SUCCESS);
    REQUIRE(lac["full_attn_layers"].get_array().get(full_arr) ==
            simdjson::SUCCESS);
    std::vector<int> got_kda, got_full;
    for (auto e : kda_arr) {
        int64_t v = 0;
        REQUIRE(e.get_int64().get(v) == simdjson::SUCCESS);
        got_kda.push_back(static_cast<int>(v));
    }
    for (auto e : full_arr) {
        int64_t v = 0;
        REQUIRE(e.get_int64().get(v) == simdjson::SUCCESS);
        got_full.push_back(static_cast<int>(v));
    }
    CHECK(got_kda == std::vector<int>(std::begin(feynman_frozen::kKdaLayerIds),
                                      std::end(feynman_frozen::kKdaLayerIds)));
    CHECK(got_full == std::vector<int>(std::begin(feynman_frozen::kDsaLayerIds),
                                       std::end(feynman_frozen::kDsaLayerIds)));
}

TEST_CASE("FlashModelNameMatches: card names normalize before comparing")
{
    CHECK(FlashModelNameMatches("Feynman-0-Flash", "feynman-0-flash"));
    CHECK(FlashModelNameMatches("GLM-5.3-Flash", "glm-5.3-flash"));
    CHECK(FlashModelNameMatches("feynman 0 flash", "feynman-0-flash"));
    CHECK_FALSE(FlashModelNameMatches("GLM-5.3-Flash", "feynman-0-flash"));
    CHECK_FALSE(FlashModelNameMatches("Feynman-0-Flash", "glm-5.3-flash"));
    CHECK_FALSE(FlashModelNameMatches("", "feynman-0-flash"));
}

TEST_CASE("ConvertGlm5NextModel: BF16 routed experts + Feynman card identity")
{
    glmflash::ConvertedFlashFixture fix;
    fix.in = fs::temp_directory_path() / "lsx_feynman_conv_bf16_in";
    fix.out = fs::temp_directory_path() / "lsx_feynman_conv_bf16_out";
    fs::remove_all(fix.in);
    fs::remove_all(fix.out);

    auto st = fix.Convert("Feynman-0-Flash", /*bf16_experts=*/true);
    INFO("convert status: " << st.ToString());
    REQUIRE(st.ok());
    const fs::path base = fix.out;

    // The index records the checkpoint's own card name, so path detection
    // resolves the converted tree to this model's factory key.
    {
        std::ifstream f(base / "model.index.json");
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string idx = ss.str();
        CHECK(idx.find("\"model\": \"Feynman-0-Flash\"") !=
              std::string::npos);
        CHECK(idx.find("\"layout\": 2") != std::string::npos);
    }

    // BF16 routed experts (no FP8 scale tile) quantize through the same GPU
    // codec path; each written expert carries packed + scales + global scale.
    for (int e = 0; e < glmflash::kSynthE; ++e) {
        const fs::path arrow =
            base / "experts" / "layer_003" /
            ("exp_00" + std::to_string(e) + ".arrow");
        REQUIRE(fs::exists(arrow));
        auto batch = ReadRecordBatchFromFile(arrow.string());
        REQUIRE(batch.ok());
        auto pe = ExpertSchema::UnpackBatch(*batch, kNVFP4BlockSize);
        REQUIRE(pe.ok());
        CHECK_FALSE(pe->w1_packed.empty());
        CHECK_FALSE(pe->w2_packed.empty());
        CHECK_FALSE(pe->w3_packed.empty());
        CHECK_FALSE(pe->w1_scales.empty());
        CHECK(pe->w1_global_scale > 0.0f);
        CHECK(pe->w2_global_scale > 0.0f);
        CHECK(pe->w3_global_scale > 0.0f);
    }

    // Shared experts (BF16 source) land in the layer NVFP4 batch.
    {
        auto nv = LoadDenseNvfp4BatchViews(base / "pinned" /
                                           "layer_003_nvfp4.arrow");
        REQUIRE(nv.ok());
        const std::string suffix = "shared_experts.gate_proj.weight";
        bool shared = false;
        for (const auto &r : nv->records) {
            if (r.name.size() >= suffix.size() &&
                r.name.compare(r.name.size() - suffix.size(), suffix.size(),
                               suffix) == 0) {
                shared = true;
                CHECK(r.packed_bytes > 0);
                CHECK(r.scale_bytes > 0);
                CHECK(r.global_scale > 0.0f);
            }
        }
        CHECK(shared);
    }

    // A3.8: the router bias record must survive the fixture writer (it used to
    // be dropped as malformed, leaving the loader with "missing router bias").
    {
        auto raw = LoadTensorBatchViews(base / "pinned" / "layer_003.arrow");
        REQUIRE(raw.ok());
        const TensorView *bias = nullptr;
        for (const auto &t : raw->tensors) {
            const std::string_view suffix =
                "mlp.gate.e_score_correction_bias";
            if (t.name.size() >= suffix.size() &&
                t.name.compare(t.name.size() - suffix.size(), suffix.size(),
                               suffix) == 0)
                bias = &t;
        }
        REQUIRE(bias != nullptr);
        CHECK(bias->bytes ==
              static_cast<size_t>(glmflash::kSynthE) * sizeof(float));
    }

    std::error_code ec;
    fs::remove_all(fix.in, ec);
    fs::remove_all(fix.out, ec);
}

TEST_CASE("ConvertGlm5NextModel: empty card name uses the input directory leaf")
{
    glmflash::ConvertedFlashFixture fix;
    fix.in = fs::temp_directory_path() / "lsx_feynman_cardleaf_in";
    fix.out = fs::temp_directory_path() / "lsx_feynman_cardleaf_out";
    fs::remove_all(fix.in);
    fs::remove_all(fix.out);
    auto st = fix.Convert("", /*bf16_experts=*/false);
    INFO("convert status: " << st.ToString());
    REQUIRE(st.ok());
    std::ifstream f(fix.out / "model.index.json");
    std::stringstream ss;
    ss << f.rdbuf();
    CHECK(ss.str().find("\"model\": \"lsx_feynman_cardleaf_in\"") !=
          std::string::npos);
    std::error_code ec;
    fs::remove_all(fix.in, ec);
    fs::remove_all(fix.out, ec);
}

// Mistral 5 Flash passport + converter tests (Model Ingestion Protocol stages
// 0/1/2). The passport cases are host-only; the synthetic E2E converter case
// runs the real pipeline on a fixture (label `convert`, bounded TIMEOUT,
// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY as a runtime env var).
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <fstream>
#include <iterator>

#include "mistral_moe_flash_constants.h"
#include "lsxcommon/mistral_moe_flash_convert.h"
#include "lsxcommon/schema.h"
#include "test_mistral_moe_flash_fixture.h"

namespace fs = std::filesystem;
using namespace lsxcommon::mistral_flash;
namespace frozen = lsxcommon::mistral_flash::frozen;
using K = FlashTensorKind;

TEST_CASE("Mistral 5 Flash passport is compile-time locked",
          "[mistral_flash][convert]")
{
    STATIC_REQUIRE(frozen::kHidden == 5632);
    STATIC_REQUIRE(frozen::kLayers == 52);
    STATIC_REQUIRE(frozen::kSublayers == 92);
    STATIC_REQUIRE(frozen::kVocab == 262144);
    STATIC_REQUIRE(frozen::kFullHeads == 32);
    STATIC_REQUIRE(frozen::kFullKvHeads == 1);
    STATIC_REQUIRE(frozen::kFullHeadDim == 256);
    STATIC_REQUIRE(frozen::kIndexHeads == 8);
    STATIC_REQUIRE(frozen::kIndexHeadDim == 128);
    STATIC_REQUIRE(frozen::kIndexTopk == 2048);
    STATIC_REQUIRE(frozen::kIndexWeightScale == 0.03125f);
    STATIC_REQUIRE(frozen::kGdpHeads == 40);
    STATIC_REQUIRE(frozen::kGdpHouseholder == 3);
    STATIC_REQUIRE(frozen::kGdpConvDim == 28160);
    STATIC_REQUIRE(frozen::kRoutedLatent == 1536);
    STATIC_REQUIRE(frozen::kMoeIntermediate == 7168);
    STATIC_REQUIRE(frozen::kDenseIntermediate == 22528);
    STATIC_REQUIRE(frozen::kNumExperts == 512);
    STATIC_REQUIRE(frozen::kTopK == 10);
    STATIC_REQUIRE(frozen::kResidualStreams == 3);
    STATIC_REQUIRE(frozen::kGdpLayers == 40);
    STATIC_REQUIRE(frozen::kFullLayers == 12);
    STATIC_REQUIRE(frozen::kMoeLayers == 36);
    STATIC_REQUIRE(frozen::kDenseLayers == 4);
    STATIC_REQUIRE(frozen::kRouterBiasLogit == 1);
    STATIC_REQUIRE(frozen::kGdpDecayLowerBound == -20.0f);
    CHECK(std::string(frozen::kType) == "mistral-5-flash-422b");
    CHECK(std::string(frozen::kModelName) ==
          "NemoChonk-Flash-422B-A24B-Preview");
}

TEST_CASE("Mistral 5 Flash pattern parser covers the source hybrid pattern",
          "[mistral_flash][convert]")
{
    std::vector<std::string> lt, ft;
    std::vector<int> sb;
    std::string err;
    REQUIRE(parse_mistral_flash_pattern(frozen::kHybridPattern, lt, ft, sb,
                                        err));
    REQUIRE(static_cast<int>(lt.size()) == frozen::kLayers);
    REQUIRE(static_cast<int>(ft.size()) == frozen::kLayers);
    REQUIRE(static_cast<int>(sb.size()) == frozen::kSublayers);
    for (int b = 0; b < frozen::kLayers; ++b)
    {
        CHECK((lt[static_cast<size_t>(b)] == "full") ==
              (frozen::kFullAttn[static_cast<size_t>(b)] != 0));
        const char *want = frozen::kFfn[static_cast<size_t>(b)] == 1
                               ? "dense"
                               : (frozen::kFfn[static_cast<size_t>(b)] == 2
                                      ? "moe"
                                      : "none");
        CHECK(ft[static_cast<size_t>(b)] == want);
    }
    // Flash maps 92 sublayers to 52 blocks: dense ffn lives on its own '-'
    // sublayer, MoE FFN on the mixer sublayer, the no-FFN blocks have no E/-.
    CHECK(lt[0] == "linear");
    CHECK(sb[1] == 0);    // dense ffn of block 0
    CHECK(ft[0] == "dense");
    CHECK(ft[2] == "none");  // block 2 (third mixer, sublayer 4)
    CHECK(lt[3] == "full");  // block 3 (sublayer 5 '*')
    CHECK(sb[5] == 3);
    CHECK(sb[6] == 3);    // E sublayer of block 3
    CHECK(ft[3] == "moe");
    CHECK(lt[31] == "linear");
    CHECK(lt[32] == "full");  // block 32 (sublayer 56 '*')
    CHECK(lt[51] == "linear");
    CHECK(ft[51] == "dense");
    CHECK(sb[90] == 51);
    CHECK(sb[91] == 51);

    REQUIRE_FALSE(parse_mistral_flash_pattern("M--", lt, ft, sb, err));
    REQUIRE_FALSE(parse_mistral_flash_pattern("-M", lt, ft, sb, err));
}

TEST_CASE("Mistral 5 Flash tensor classifier covers the inventory family",
          "[mistral_flash][convert]")
{
    auto p = mistral_flash_classify("tok_embeddings.weight");
    CHECK(p.kind == K::Global);
    CHECK(mistral_flash_classify("vision_encoder.patch_conv.weight").kind ==
          K::Ballast);
    CHECK(mistral_flash_classify("mtp_layers.0.gate.weight").is_ballast_mtp);
    CHECK(mistral_flash_classify("layers.5.gate.weight").kind == K::RawBf16);
    CHECK(mistral_flash_classify("layers.5.router_biases").kind == K::RawBf16);
    CHECK(mistral_flash_classify("layers.5.experts.7.w1.weight").kind ==
          K::ExpertProj);
    CHECK(mistral_flash_classify("layers.5.experts.7.w2.weight_scale").scale);
    CHECK(mistral_flash_classify("layers.12.attention.wq.weight").kind ==
          K::AttnProj);
    CHECK(mistral_flash_classify("layers.12.attention.wq.qscale_weight").kind ==
          K::QScale);
    CHECK(mistral_flash_classify("layers.12.attention.indexer.wq_b.weight").kind ==
          K::Nvfp4Proj);
    CHECK(mistral_flash_classify("layers.1.ffn.ffn.w1.weight").kind ==
          K::Nvfp4Proj);
    CHECK(mistral_flash_classify("layers.5.shortcut_moe_pre_norm.weight").kind ==
          K::RawBf16);
    CHECK(mistral_flash_classify("layers.0.attention_connection.reader.read_logit")
              .kind == K::RawF32);
    CHECK(mistral_flash_classify("layers.0.attention_connection.reader.read_logit")
              .base == "attn_read_logit");
    CHECK(mistral_flash_classify("layers.0.unknown.thing").kind == K::Unknown);
}

TEST_CASE("Mistral 5 Flash converter emits the full synthetic artifact tree",
          "[mistral_flash][convert]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const fs::path in = fs::temp_directory_path() / "mistral_flash_conv_in";
    const fs::path out = fs::temp_directory_path() / "mistral_flash_conv_out";
    fs::remove_all(out);
    mistralflashtest::FlashSynthGeom g;
    mistralflashtest::WriteCheckpoint(in, g);

    const auto st = ConvertMistralFlashModel(in.string(), out.string());
    INFO(st.ToString());
    REQUIRE(st.ok());

    // Index fields.
    {
        std::ifstream f(out / "model.index.json");
        REQUIRE(f);
        std::string json((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());
        CHECK(json.find("\"num_layers\": 6") != std::string::npos);
        CHECK(json.find("\"num_sublayers\": 11") != std::string::npos);
        CHECK(json.find("\"hidden_size\": 64") != std::string::npos);
        CHECK(json.find("\"total_experts\": 12") != std::string::npos);
        CHECK(json.find("\"skipped_visual_tensors\": 4") != std::string::npos);
        CHECK(json.find("\"mtp_tensors\": 3") != std::string::npos);
        CHECK(json.find("\"tokenizer_kind\": 15") != std::string::npos);
        CHECK(json.find("\"tokenizer\": \"fixture\"") != std::string::npos);
        CHECK(json.find("\"model_type\": \"mistral-5-flash-422b\"") !=
              std::string::npos);
        CHECK(json.find("\"router_bias_space\": \"logit\"") !=
              std::string::npos);
        CHECK(json.find("\"gdp_decay_lower_bound\": -20.000000000") !=
              std::string::npos);
    }

    // Global raw plane: source bytes preserved, logits converted to F32.
    {
        auto b = lsxcommon::ReadRecordBatchFromFile(out / "pinned" /
                                                    "global.arrow");
        REQUIRE(b.ok());
        auto recs = lsxcommon::PinnedSchema::UnpackBatch(*b);
        REQUIRE(recs.ok());
        bool saw_embed = false, saw_logit = false, saw_head = false,
             saw_norm = false;
        for (const auto &r : *recs)
        {
            if (r.name == "tok_embeddings.weight")
            {
                saw_embed = true;
                CHECK(r.dtype == "BF16");
                CHECK(r.shape == std::vector<int64_t>{64, 64});
                CHECK(r.data.size() ==
                      static_cast<size_t>(64 * 64 * 2));
            }
            if (r.name == "output.weight") saw_head = true;
            if (r.name == "norm.weight") saw_norm = true;
            if (r.name == "wide_residual_readout.read_logit")
            {
                saw_logit = true;
                CHECK(r.dtype == "F32");
                CHECK(r.data.size() == 3 * 4);
            }
        }
        CHECK(saw_embed);
        CHECK(saw_head);
        CHECK(saw_norm);
        CHECK(saw_logit);
    }

    // Block 2 (linear, no ffn): raw GDP edges only, no nvfp4 file.
    {
        auto b = lsxcommon::ReadRecordBatchFromFile(out / "pinned" /
                                                    "layer_2.arrow");
        REQUIRE(b.ok());
        auto recs = lsxcommon::PinnedSchema::UnpackBatch(*b);
        REQUIRE(recs.ok());
        CHECK(recs->size() == 17);  // 1 norm + 3 logits + 13 GDP tensors
        CHECK(!fs::exists(out / "pinned" / "layer_2_nvfp4.arrow"));
    }

    // Block 3 (full attention + MoE): NVFP4 projections + raw indexer edges.
    {
        auto nb = lsxcommon::ReadRecordBatchFromFile(
            out / "pinned" / "layer_3_nvfp4.arrow");
        REQUIRE(nb.ok());
        auto recs = lsxcommon::DenseNvfp4Schema::UnpackBatch(*nb);
        REQUIRE(recs.ok());
        CHECK(recs->size() == 7);  // wq wk wv wo indexer.wq_b shared w1 w2
        bool saw_idx = false, saw_shared = false;
        for (const auto &r : *recs)
        {
            if (r.name == "attention.indexer.wq_b.weight") saw_idx = true;
            if (r.name == "shared_experts.w1.weight") saw_shared = true;
            CHECK(r.global_scale > 0.0f);
            CHECK(r.packed.size() ==
                  static_cast<size_t>(r.shape[0] * r.shape[1] / 2));
            CHECK(r.scales.size() ==
                  static_cast<size_t>(r.shape[0] * r.shape[1] / 16));
        }
        CHECK(saw_idx);
        CHECK(saw_shared);

        auto rb = lsxcommon::ReadRecordBatchFromFile(
            out / "pinned" / "layer_3.arrow");
        REQUIRE(rb.ok());
        auto raw = lsxcommon::PinnedSchema::UnpackBatch(*rb);
        REQUIRE(raw.ok());
        bool saw_qnorm = false, saw_shortcut = false;
        for (const auto &r : *raw)
        {
            if (r.name == "attention.indexer.q_input_norm.weight")
                saw_qnorm = true;
            if (r.name == "shortcut_moe_pre_norm.weight") saw_shortcut = true;
        }
        CHECK(saw_qnorm);
        CHECK(saw_shortcut);
    }

    // Block 0 (linear + dense): dense ffn NVFP4 w1/w2.
    {
        auto nb = lsxcommon::ReadRecordBatchFromFile(
            out / "pinned" / "layer_0_nvfp4.arrow");
        REQUIRE(nb.ok());
        auto recs = lsxcommon::DenseNvfp4Schema::UnpackBatch(*nb);
        REQUIRE(recs.ok());
        REQUIRE(recs->size() == 2);
        CHECK((*recs)[0].name == "ffn.ffn.w1.weight");
        CHECK((*recs)[1].name == "ffn.ffn.w2.weight");
    }

    // Routed experts: 3 MoE blocks x 4 experts, non-gated schema, NVFP4.
    for (int b : {3, 4, 5})
        for (int e = 0; e < g.num_experts; ++e)
        {
            const fs::path p = out / "experts" / ("layer_" + std::to_string(b)) /
                               ("exp_" + std::to_string(e) + ".arrow");
            INFO(p.string());
            REQUIRE(fs::exists(p));
            auto eb = lsxcommon::ReadRecordBatchFromFile(p);
            REQUIRE(eb.ok());
            auto pe = lsxcommon::ExpertSchema::UnpackBatch(*eb, 16);
            REQUIRE(pe.ok());
            CHECK(pe->dtype == "NVFP4");
            CHECK(pe->w1_packed.empty());
            CHECK(pe->w2_packed.size() ==
                  static_cast<size_t>(g.routed_latent * g.moe_inter / 2));
            CHECK(pe->w3_packed.size() ==
                  static_cast<size_t>(g.moe_inter * g.routed_latent / 2));
            CHECK(pe->w2_scales.size() ==
                  static_cast<size_t>(g.routed_latent * g.moe_inter / 16));
            CHECK(pe->w3_scales.size() ==
                  static_cast<size_t>(g.moe_inter * g.routed_latent / 16));
            CHECK(pe->w2_global_scale > 0.0f);
            CHECK(pe->w3_global_scale > 0.0f);
        }
    // No expert files on the non-MoE blocks.
    CHECK(!fs::exists(out / "experts" / "layer_0"));
    CHECK(!fs::exists(out / "experts" / "layer_2"));
    CHECK(!fs::exists(out / "experts" / "layer_6"));

    // Unknown tensor is a hard converter error, never a silent skip.
    {
        mistralflashtest::FakeTensor extra;
        extra.name = "layers.4.bogus.weight";
        extra.dtype = "BF16";
        extra.shape = {4};
        extra.data = mistralflashtest::Bf16(4);
        const fs::path bad_in = fs::temp_directory_path() / "mistral_flash_bad_in";
        const fs::path bad_out = fs::temp_directory_path() / "mistral_flash_bad_out";
        fs::remove_all(bad_in);
        fs::remove_all(bad_out);
        fs::create_directories(bad_in);
        for (auto &e : fs::directory_iterator(in))
            fs::copy_file(e.path(), bad_in / e.path().filename(),
                          fs::copy_options::overwrite_existing);
        synthtest::WriteSafetensors(bad_in, "zz-bogus.safetensors", {extra});
        const auto bst = ConvertMistralFlashModel(bad_in.string(),
                                                  bad_out.string());
        CHECK(!bst.ok());
        CHECK(bst.ToString().find("unrecognized tensor") !=
              std::string::npos);
    }
}

// The two Flash semantic deltas are refused when absent: a Nano-shaped source
// (score-space bias, no decay lower bound) is not this model.
TEST_CASE("Mistral 5 Flash converter refuses Nano-shaped params",
          "[mistral_flash][convert]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    mistralflashtest::FlashSynthGeom g;

    auto bad_params = [&](const std::string &from, const std::string &to,
                          const char *want) {
        const fs::path dir =
            fs::temp_directory_path() / "mistral_flash_bad_params";
        fs::remove_all(dir);
        mistralflashtest::WriteCheckpoint(dir, g);
        std::ifstream in(dir / "params.json", std::ios::binary);
        std::string s((std::istreambuf_iterator<char>(in)),
                      std::istreambuf_iterator<char>());
        const auto at = s.find(from);
        REQUIRE(at != std::string::npos);
        s.replace(at, from.size(), to);
        std::ofstream out(dir / "params.json", std::ios::binary);
        out << s;
        out.close();
        const fs::path outdir =
            fs::temp_directory_path() / "mistral_flash_bad_params_out";
        fs::remove_all(outdir);
        const auto st = ConvertMistralFlashModel(dir.string(), outdir.string());
        INFO(st.ToString());
        REQUIRE(!st.ok());
        CHECK(st.ToString().find(want) != std::string::npos);
    };
    bad_params("\"router_bias_space\": \"logit\"",
               "\"router_bias_space\": \"score\"", "router_bias_space");
    bad_params("\"lower_bound\": -20", "\"lower_bound\": null",
               "lower_bound");
    bad_params("\"lower_bound\": -20", "\"lower_bound\": -15",
               "lower_bound");
}

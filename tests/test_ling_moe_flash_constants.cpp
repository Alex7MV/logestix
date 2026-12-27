// Ling-3.3-flash frozen passport: identity, geometry, hybrid layer tables,
// sparse-MLA/indexer semantics and the constants that separate this sibling
// from Ling-3.1-flash (rope theta 20M, SwiGLU limits, no MTP, indexer).
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <string>
#include <type_traits>

#include "ling_moe_flash_constants.h"

using namespace lsxcommon::ling_flash;
using namespace lsxcommon::ling_flash::frozen;

TEST_CASE("ling-3.3-flash passport identity", "[ling-flash][constants]")
{
    CHECK(std::string(kType) == "ling-3.3-flash");
    CHECK(std::string(kModelName) == "Ling-3.3-flash");
    CHECK(std::string(kFormatTag) == "logestix-ling-flash-nvfp4");
    CHECK(kTokenizerKind == 5);
    CHECK(kVerificationKind == lsxcommon::VerificationKind::kGenerativeLlm);
}

TEST_CASE("ling-3.3-flash geometry matches the checkpoint config",
          "[ling-flash][constants]")
{
    CHECK(kHidden == 4096);
    CHECK(kLayers == 72);
    CHECK(kVocab == 157184);
    CHECK(kHeads == 64);
    CHECK(kKvHeads == 64);
    CHECK(kHeadDim == 128);
    CHECK(kQkHeadDim == 192);
    CHECK(kQkNope == 128);
    CHECK(kQkRope == 64);
    CHECK(kVHead == 128);
    CHECK(kQLora == 1536);
    CHECK(kKvLora == 512);
    CHECK(kConvKernel == 4);
    CHECK(kNumExperts == 512);
    CHECK(kTopK == 8);
    CHECK(kMoeIntermediate == 1280);
    CHECK(kSharedIntermediate == 1280);
    CHECK(kDenseIntermediate == 10240);
    CHECK(kFirstKDense == 4);
    CHECK(kMoeFirstLayer == 4);
    CHECK(kGroupCount == 8);
    CHECK(kTopkGroup == 4);
    CHECK(kMoeLayerCount == 68);
    CHECK(kMlaLayerCount == 9);
    CHECK(kKdaLayerCount == 63);
    const std::array<int, 9> want_mla{7, 15, 23, 31, 39, 47, 55, 63, 71};
    for (int i = 0; i < 9; ++i) CHECK(kMlaLayerIds[i] == want_mla[static_cast<size_t>(i)]);
    CHECK(std::string(kFormatTag) == "logestix-ling-flash-nvfp4");
    CHECK(IsMlaLayer(7));
    CHECK(IsMlaLayer(71));
    CHECK_FALSE(IsMlaLayer(0));
    CHECK_FALSE(IsMlaLayer(72));
    CHECK(IsKdaLayer(0));
    CHECK(IsKdaLayer(70));
    CHECK_FALSE(IsKdaLayer(7));
    CHECK(IsMoeLayer(4));
    CHECK(IsMoeLayer(71));
    CHECK_FALSE(IsMoeLayer(3));
}

TEST_CASE("ling-3.3-flash semantics that differ from Ling-3.1",
          "[ling-flash][constants]")
{
    CHECK(kRopeTheta == 20000000.0);
    CHECK(kRmsEps == 1e-6);
    CHECK(kRoutedScalingNum == 25);
    CHECK(kRoutedScalingDen == 10);
    CHECK(kKdaLowerBound == -5.0);

    // SwiGLU clamp 10.0 on layers 64..71 for both routed and shared experts.
    CHECK(kExpertSwiGLULimitLayer == 64);
    CHECK(SwiGLULimitForLayer(63) == 0.0f);
    CHECK(SwiGLULimitForLayer(64) == 10.0f);
    CHECK(SwiGLULimitForLayer(71) == 10.0f);

    // Sparse-MLA indexer geometry.
    CHECK(kIndexRatio == 4);
    CHECK(kIndexHeads == 32);
    CHECK(kIndexHeadDim == 128);
    CHECK(kIndexTopk == 2048);
    CHECK(kIndexBudget == kIndexTopk / kIndexRatio);
    CHECK(kIndexBudget == 512);
    CHECK(kIndexCutTokens == (kIndexBudget + 1) * kIndexRatio);
    CHECK(kIndexCutTokens == 2052);
    CHECK(kIndexRotaryDim == kQkRope);
    CHECK(kIndexKNormEps == 1e-6);
    CHECK(kIndexFeatureDim == kQkRope + 2 * kIndexHeadDim);
    CHECK(kMlaKeyDim == kKvLora + kQkRope);

    // Tokenizer ids.
    CHECK(kBosId == -1);
    CHECK(kEosId == 156895);
    CHECK(kPadId == 156892);
    CHECK(kStopIdAlt == 156892);
}

TEST_CASE("ling-3.3-flash tensor classification", "[ling-flash][constants]")
{
    using K = LingFlashTensorKind;
    auto cl = [](const std::string &n) { return classify_ling_flash_tensor(n); };
    CHECK(cl("model.word_embeddings.weight").kind == K::Embed);
    CHECK(cl("lm_head.weight").kind == K::LmHead);
    CHECK(cl("model.norm.weight").kind == K::FinalNorm);
    CHECK(cl("model.visual.blocks.0.attn.qkv.weight").kind == K::Visual);
    CHECK(cl("linear_proj.0.weight").kind == K::Visual);
    CHECK(cl("model.layers.0.attention.q_proj.weight").kind == K::KdaQ);
    CHECK(cl("model.layers.0.attention.f_proj.weight").kind == K::KdaF);
    CHECK(cl("model.layers.0.attention.g_proj.weight").kind == K::KdaG);
    CHECK(cl("model.layers.0.attention.q_conv1d.weight").kind == K::KdaConv);
    CHECK(cl("model.layers.0.attention.A_log").kind == K::KdaALog);
    CHECK(cl("model.layers.0.attention.dt_bias").kind == K::KdaDtBias);
    CHECK(cl("model.layers.0.attention.b_proj.weight").kind == K::KdaB);
    CHECK(cl("model.layers.0.attention.o_norm.weight").kind == K::KdaONorm);
    CHECK(cl("model.layers.7.attention.q_a_proj.weight").kind == K::MlaQa);
    CHECK(cl("model.layers.7.attention.q_b_proj.weight").kind == K::MlaQb);
    CHECK(cl("model.layers.7.attention.kv_a_proj_with_mqa.weight").kind ==
          K::MlaKvA);
    CHECK(cl("model.layers.7.attention.dense.weight").kind == K::MlaDense);
    CHECK(cl("model.layers.7.attention.g_proj.weight").kind == K::MlaG);
    CHECK(cl("model.layers.7.attention.q_a_layernorm.weight").kind ==
          K::MlaNorm);
    CHECK(cl("model.layers.7.attention.kv_a_layernorm.weight").kind ==
          K::MlaNorm);
    CHECK(cl("model.layers.7.attention.w_kc").kind == K::MlaWkc);
    CHECK(cl("model.layers.7.attention.w_vc").kind == K::MlaWvc);
    CHECK(cl("model.layers.7.attention.indexer.wq_b.weight").kind ==
          K::IndexerWqB);
    CHECK(cl("model.layers.7.attention.indexer.wk.weight").kind ==
          K::IndexerWk);
    CHECK(cl("model.layers.7.attention.indexer.wk_gate.weight").kind ==
          K::IndexerWkGate);
    CHECK(cl("model.layers.7.attention.indexer.wk_gate_ape").kind ==
          K::IndexerWkGateApe);
    CHECK(cl("model.layers.7.attention.indexer.weights_proj.weight").kind ==
          K::IndexerWeights);
    CHECK(cl("model.layers.7.attention.indexer.k_norm.weight").kind ==
          K::IndexerKNorm);
    CHECK(cl("model.layers.7.attention.indexer.k_norm.bias").kind ==
          K::IndexerKNorm);
    CHECK(cl("model.layers.4.mlp.gate.weight").kind == K::RouterGate);
    CHECK(cl("model.layers.4.mlp.gate.expert_bias").kind == K::RouterBias);
    CHECK(cl("model.layers.4.mlp.shared_experts.gate_proj.weight").kind ==
          K::SharedGate);
    CHECK(cl("model.layers.4.mlp.experts.17.gate_proj.weight").kind ==
          K::RoutedGate);
    CHECK(cl("model.layers.4.mlp.experts.17.down_proj.weight").kind ==
          K::RoutedDown);
    CHECK(cl("model.layers.4.mlp.experts.17.up_proj.weight").kind ==
          K::RoutedUp);
    CHECK(cl("model.layers.72.attention.q_proj.weight").kind == K::Mtp);
    CHECK(cl("something.else").kind == K::Unknown);
    CHECK(cl("model.layers.4.mlp.experts.17.gate_proj.weight_scale_inv").kind ==
          K::Unknown);
}

TEST_CASE("ling-3.3-flash quantization policy", "[ling-flash][constants]")
{
    using K = LingFlashTensorKind;
    CHECK(ling_flash_tensor_is_nvfp4(K::KdaQ));
    CHECK(ling_flash_tensor_is_nvfp4(K::KdaF));
    CHECK(ling_flash_tensor_is_nvfp4(K::KdaG));
    CHECK(ling_flash_tensor_is_nvfp4(K::MlaQa));
    CHECK(ling_flash_tensor_is_nvfp4(K::MlaQb));
    CHECK(ling_flash_tensor_is_nvfp4(K::MlaKvA));
    CHECK(ling_flash_tensor_is_nvfp4(K::MlaDense));
    CHECK(ling_flash_tensor_is_nvfp4(K::DenseMlpGate));
    CHECK(ling_flash_tensor_is_nvfp4(K::SharedDown));
    CHECK(ling_flash_tensor_is_nvfp4(K::RoutedUp));
    // Never quantized: norms, taps, router, MLA gate, absorbed/indexer weights.
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::KdaConv));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::KdaALog));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::KdaB));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::KdaONorm));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::MlaNorm));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::MlaG));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::MlaWkc));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::MlaWvc));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::IndexerWqB));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::IndexerWk));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::IndexerWkGate));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::IndexerWkGateApe));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::IndexerWeights));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::IndexerKNorm));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::RouterGate));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::RouterBias));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::Embed));
    CHECK_FALSE(ling_flash_tensor_is_nvfp4(K::LmHead));
    // Every resident NVFP4 tensor carries the second (residual) plane; routed
    // experts do not (their disk read volume is not doubled).
    CHECK(ling_flash_tensor_has_residual(K::KdaQ));
    CHECK(ling_flash_tensor_has_residual(K::MlaDense));
    CHECK(ling_flash_tensor_has_residual(K::DenseMlpUp));
    CHECK(ling_flash_tensor_has_residual(K::SharedGate));
    CHECK_FALSE(ling_flash_tensor_has_residual(K::RoutedGate));
    CHECK_FALSE(ling_flash_tensor_has_residual(K::RouterGate));
    CHECK_FALSE(ling_flash_tensor_has_residual(K::MlaWkc));
}

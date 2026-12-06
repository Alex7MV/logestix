// TDD — GigaChat3.5-Omni tensor classifier (Model Ingestion Protocol stage 1).
//
// The Omni checkpoint ships the GigaChat3.5 text tower under a
// `language_model.` prefix, surrounded by an InternViT vision tower, a GigaAM
// audio tower and their projectors. This engine consumes the text tower only, so
// the classifier must (a) strip exactly that prefix, (b) report the four towers
// as ballast THE CONVERTER CAN COUNT, and (c) never let an unknown language
// tensor through: "skip the unknown ones" is how a silently wrong token gets
// shipped.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/gigachat_moe_omni_convert.h"

using namespace lsxcommon::gigachat;

TEST_CASE("omni classifier strips the language_model prefix", "[gigachat][convert]")
{
    auto p = classify_gigachat_omni_tensor(
        "language_model.model.layers.3.self_attn.q_a_proj.weight");
    CHECK(p.kind == GigaChatTensorKind::QaProj);
    CHECK(p.layer == 3);

    p = classify_gigachat_omni_tensor(
        "language_model.model.layers.4.self_attn.in_proj_qkvz.weight");
    CHECK(p.kind == GigaChatTensorKind::GdnInProjQkvz);

    p = classify_gigachat_omni_tensor("language_model.lm_head.weight");
    CHECK(p.kind == GigaChatTensorKind::LmHead);

    p = classify_gigachat_omni_tensor(
        "language_model.model.layers.5.mlp.experts.200.up_proj.weight");
    CHECK(p.kind == GigaChatTensorKind::ExpertUp);
    CHECK(p.expert == 200);
}

TEST_CASE("omni classifier counts the four ballast towers", "[gigachat][convert]")
{
    CHECK(classify_gigachat_omni_tensor(
              "vision_tower.encoder.layers.0.mlp.fc1.weight")
              .kind == GigaChatTensorKind::Ballast);
    CHECK(classify_gigachat_omni_tensor(
              "audio_tower.layers.0.self_attn.q_proj.weight")
              .kind == GigaChatTensorKind::Ballast);
    CHECK(classify_gigachat_omni_tensor("vision_projector.0.weight")
              .kind == GigaChatTensorKind::Ballast);
    CHECK(classify_gigachat_omni_tensor("audio_projector.weight")
              .kind == GigaChatTensorKind::Ballast);

    // Each tower reports WHICH one, so the index can name them separately.
    CHECK(classify_gigachat_omni_tensor("vision_tower.embeddings.patch_embedding.weight")
              .ballast_root == 0);
    CHECK(classify_gigachat_omni_tensor("audio_tower.pre_encode.conv.weight")
              .ballast_root == 1);
    CHECK(classify_gigachat_omni_tensor("vision_projector.1.bias")
              .ballast_root == 2);
    CHECK(classify_gigachat_omni_tensor("audio_projector.bias").ballast_root == 3);

    // A name that merely CONTAINS a tower prefix is not ballast.
    CHECK(classify_gigachat_omni_tensor(
              "language_model.model.layers.3.vision_tower_hack.weight")
              .kind == GigaChatTensorKind::Unknown);
    CHECK(classify_gigachat_omni_tensor("somewhere.vision_tower.x.weight").kind ==
          GigaChatTensorKind::Unknown);
}

TEST_CASE("omni classifier never skips an unknown language tensor",
          "[gigachat][convert]")
{
    CHECK(classify_gigachat_omni_tensor(
              "language_model.model.layers.3.mlp.mystery_proj.weight")
              .kind == GigaChatTensorKind::Unknown);
    // An unprefixed reasoning name is NOT silently accepted by the omni path:
    // converting the sibling into the omni row would otherwise produce a tree
    // with no weights and no error.
    CHECK(classify_gigachat_omni_tensor(
              "model.layers.3.self_attn.q_a_proj.weight")
              .kind == GigaChatTensorKind::Unknown);
}

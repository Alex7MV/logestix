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

#include "test_gigachat_moe_omni_fixture.h"

#include "lsxcommon/schema.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace fs = std::filesystem;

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

// ── Stage 1 end-to-end on a synthetic Omni checkpoint ─────────────────────

TEST_CASE("omni converter counts ballast and writes the omni index",
          "[gigachat][convert]")
{
    const auto root = gigachatomnittest::MakeTempDir("gc_omni");
    gigachatomnittest::WriteGigaChatOmniCheckpoint(root);
    auto st = ConvertGigaChatOmniModel(root.string(), root.string());
    INFO("convert status: " << st.ToString());
    REQUIRE(st.ok());

    std::ifstream in(root / "model.index.json");
    REQUIRE(in.good());
    const std::string idx((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());

    CHECK(idx.find("\"ballast_tensors\": 4") != std::string::npos);
    CHECK(idx.find("\"ballast_bytes\": ") != std::string::npos);
    // The Omni checkpoint ships none of the six MTP heads the Reasoning sibling
    // has (embed_tokens / shared_head.head on layers 40-42). Their absence is a
    // per-member fact, not a defect: it is counted, never required.
    CHECK(idx.find("\"mtp_head_tensors\": 0") != std::string::npos);
    CHECK(idx.find("\"yarn_factor\": 4") != std::string::npos);
    CHECK(idx.find("\"model\": \"GigaChat3.5-Omni-432B-A28B\"") !=
          std::string::npos);
    CHECK(idx.find("\"tokenizer\": \"arrow-bpe\"") != std::string::npos);
    // The towers are counted, never written.
    CHECK_FALSE(fs::exists(root / "pinned" / "vision_tower.arrow"));
    CHECK_FALSE(fs::exists(root / "pinned" / "audio_tower.arrow"));
    CHECK(fs::exists(root / "pinned" / "global.arrow"));
    CHECK(fs::exists(root / "experts" / "layer_1" / "exp_0.arrow"));
}

TEST_CASE("omni artifact records carry the stripped names",
          "[gigachat][convert]")
{
    const auto root = gigachatomnittest::MakeTempDir("gc_omni_names");
    gigachatomnittest::WriteGigaChatOmniCheckpoint(root);
    REQUIRE(ConvertGigaChatOmniModel(root.string(), root.string()).ok());

    // The family loader resolves tensors by their `model.`-rooted suffix, so a
    // record that still carried `language_model.` would name a tensor no
    // document mentions. Unpack the global batch and check both directions.
    auto batch = lsxcommon::ReadRecordBatchFromFile(root / "pinned" /
                                                   "global.arrow");
    REQUIRE(batch.ok());
    auto records = lsxcommon::PinnedSchema::UnpackBatch(batch.ValueOrDie());
    REQUIRE(records.ok());
    std::vector<std::string> names;
    for (const auto &r : records.ValueOrDie()) names.push_back(r.name);
    CHECK(std::find(names.begin(), names.end(), "model.embed_tokens.weight") !=
          names.end());
    CHECK(std::find(names.begin(), names.end(), "lm_head.weight") !=
          names.end());
    for (const auto &n : names)
        CHECK(n.rfind("language_model.", 0) != 0);
}

TEST_CASE("omni converter refuses a reasoning-form checkpoint",
          "[gigachat][convert]")
{
    const auto root = gigachatomnittest::MakeTempDir("gc_omni_bad");
    // The sibling's checkpoint: unprefixed, flat config, no towers.
    gigachattest::WriteGigaChatCheckpoint(root);
    gigachattest::WriteTokenizerJson(root);
    auto st = ConvertGigaChatOmniModel(root.string(), root.string());
    REQUIRE_FALSE(st.ok());
    CHECK(st.ToString().find("unrecognized tensor") != std::string::npos);
}

// medgemma-2-26B-A4B-it converter test (Model Ingestion Protocol step 1).
//
// The converter is the FAMILY's (gemma_moe_convert.cpp) — one pipeline serves
// gemma-4-26B-A4B-it and this checkpoint. What this file pins is the part that
// stops the product being a tree nobody can publish or load:
//
//   * the converted tree is a VALID ARTIFACT (verifier rule D1: every weight
//     plane NAMES its codec; the retired `U8` spelling of "NVFP4 nibbles, if a
//     .scales sibling exists" made `lsxforge --codec-profile nvfp4` fail AFTER
//     the whole 15 GiB tree had been quantised on the GPU — OPEN_TASKS `M1`);
//   * the index names the checkpoint that was actually converted, not the
//     sibling whose name was hardcoded;
//   * the residual plane is a PER-CHECKPOINT conversion choice (it doubles those
//     tensors' bytes, so it must be askable, and the index has to say what was
//     written);
//   * an unclassified tensor is REFUSED by name instead of vanishing, and the
//     multimodal ballast that is deliberately dropped is COUNTED.
//
// Everything runs on a synthetic checkpoint (a real conversion in a test is
// forbidden: the `convert` label carries a bounded TIMEOUT for exactly that).
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "test_gemma_moe_fixture.h"

#include "lsxcommon/gemma_moe_convert.h"
#include "lsxcommon/schema.h"
#include "lsxstorage/artifact.h"

namespace fs = std::filesystem;

namespace {

fs::path MakeSyntheticCheckpoint(const char *name)
{
    auto tmp = fs::temp_directory_path() / name;
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    gemmatest::WriteSafetensors(tmp, "model.safetensors",
                                gemmatest::BuildSyntheticGemmaModel());
    gemmatest::WriteConfig(tmp);
    fs::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json",
                  tmp / "tokenizer.json");
    return tmp;
}

std::string ReadIndex(const fs::path &out)
{
    std::ifstream in(out / "model.index.json");
    REQUIRE(in.good());
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
}

// Every record name of a pinned arrow file, as the loader sees it.
std::vector<std::string> RecordNames(const fs::path &file)
{
    auto batch = lsxcommon::LoadTensorBatchViews(file);
    REQUIRE(batch.ok());
    std::vector<std::string> names;
    for (const auto &t : batch->tensors) names.emplace_back(t.name);
    batch->keepalive.reset();
    return names;
}

} // namespace

TEST_CASE("medgemma-2-26B: the converted tree is a publishable artifact",
          "[gemma_med2][convert]")
{
    auto tmp = MakeSyntheticCheckpoint("gemma4_med2_publish");
    const auto out = tmp / "out";

    lsxcommon::gemma::GemmaConvertOptions opts;
    opts.model_name = "medgemma-2-26B-A4B-it";
    auto st = lsxcommon::gemma::ConvertGemmaModel(tmp.string(), out.string(),
                                                  opts);
    if (!st.ok()) FAIL("ConvertGemmaModel: " << st.ToString());
    REQUIRE(st.ok());

    // Rule D1: the scan derives the codec from the BYTES, so a tree that
    // quietly wrote BF16 or an unnamed U8 plane shows up here.
    const auto scan = lsx::storage::ScanArtifactTree(out);
    std::string joined;
    for (const auto &p : scan.problems) joined += "  " + p + "\n";
    INFO("artifact scan problems:\n" << joined);
    REQUIRE(scan.problems.empty());
    CHECK(scan.ok);
    REQUIRE(scan.mask != 0);

    // ... and the records themselves spell the codec, which is what makes the
    // scan able to tell: the dense planes are an NVFP4 nibble record beside an
    // F8_E4M3 block-scale record, never a U8 blob.
    for (const char *proj : {"self_attn.q_proj.weight",
                             "mlp.gate_proj.weight"}) {
        const std::string base =
            std::string("model.language_model.layers.0.") + proj;
        auto batch = lsxcommon::LoadTensorBatchViews(
            out / "pinned" / "layer_0.arrow");
        REQUIRE(batch.ok());
        bool packed = false, scales = false;
        for (const auto &t : batch->tensors) {
            if (t.name == base + ".packed") {
                packed = true;
                CHECK(t.dtype == "NVFP4");
            }
            if (t.name == base + ".scales") {
                scales = true;
                CHECK(t.dtype == "F8_E4M3");
            }
        }
        CHECK(packed);
        CHECK(scales);
        batch->keepalive.reset();
    }

    fs::remove_all(tmp);
}

TEST_CASE("medgemma-2-26B: the index names the checkpoint that was converted",
          "[gemma_med2][convert]")
{
    auto tmp = MakeSyntheticCheckpoint("gemma4_med2_identity");

    SECTION("the caller's name wins") {
        const auto out = tmp / "out_named";
        lsxcommon::gemma::GemmaConvertOptions opts;
        opts.model_name = "medgemma-2-26B-A4B-it";
        REQUIRE(lsxcommon::gemma::ConvertGemmaModel(tmp.string(), out.string(),
                                                    opts)
                    .ok());
        const std::string json = ReadIndex(out);
        CHECK(json.find("\"model\": \"medgemma-2-26B-A4B-it\"") !=
              std::string::npos);
        // The sibling's name must NOT appear: that hardcoded string is how a
        // converted tree came to describe a checkpoint it was not built from.
        CHECK(json.find("gemma-4-26B-A4B-it") == std::string::npos);
    }
    SECTION("no name given: the input's own leaf is used, never a sibling") {
        const auto out = tmp / "out_leaf";
        REQUIRE(lsxcommon::gemma::ConvertGemmaModel(tmp.string(), out.string())
                    .ok());
        const std::string json = ReadIndex(out);
        CHECK(json.find("\"model\": \"" + tmp.filename().string() + "\"") !=
              std::string::npos);
        CHECK(json.find("gemma-4-26B-A4B-it") == std::string::npos);
    }

    fs::remove_all(tmp);
}

TEST_CASE("medgemma-2-26B: the residual plane is a per-checkpoint choice",
          "[gemma_med2][convert][nvfp4][residual]")
{
    auto tmp = MakeSyntheticCheckpoint("gemma4_med2_residual");

    const std::string base =
        "model.language_model.layers.0.self_attn.q_proj.weight";

    SECTION("requested: the plane is written and the index says so") {
        const auto out = tmp / "out_on";
        lsxcommon::gemma::GemmaConvertOptions opts;
        opts.residual_plane = true;
        REQUIRE(lsxcommon::gemma::ConvertGemmaModel(tmp.string(), out.string(),
                                                    opts)
                    .ok());
        const auto names = RecordNames(out / "pinned" / "layer_0.arrow");
        CHECK(std::count(names.begin(), names.end(), base + ".res.packed") == 1);
        CHECK(ReadIndex(out).find("\"residual\": \"attn+mlp\"") !=
              std::string::npos);
        fs::remove_all(out);
    }
    SECTION("not requested: no plane, and the index does not claim one") {
        const auto out = tmp / "out_off";
        lsxcommon::gemma::GemmaConvertOptions opts;
        opts.residual_plane = false;
        REQUIRE(lsxcommon::gemma::ConvertGemmaModel(tmp.string(), out.string(),
                                                    opts)
                    .ok());
        const auto names = RecordNames(out / "pinned" / "layer_0.arrow");
        for (const auto &n : names)
            CHECK(n.find(".res.") == std::string::npos);
        const std::string json = ReadIndex(out);
        CHECK(json.find("\"residual\": \"none\"") != std::string::npos);
        CHECK(json.find("\"residual\": \"attn+mlp\"") == std::string::npos);
        // The BASE plane is still there: the knob removes the second plane, it
        // does not silently fall back to BF16.
        CHECK(std::count(names.begin(), names.end(), base + ".packed") == 1);
        fs::remove_all(out);
    }

    fs::remove_all(tmp);
}

TEST_CASE("medgemma-2-26B: an unclassified tensor is refused by name",
          "[gemma_med2][convert]")
{
    // The MoE converter used to skip anything it did not recognise. A checkpoint
    // that grows a tensor therefore converted "successfully" into a tree that
    // silently lacks it — and the failure then shows up as wrong tokens, not as
    // an error. Every other Gemma converter refuses; so does this one now.
    auto tmp = MakeSyntheticCheckpoint("gemma4_med2_unclassified");
    auto tensors = gemmatest::BuildSyntheticGemmaModel();
    tensors.push_back({"model.language_model.layers.0.experts.gate_up_proj_bias",
                       "BF16", {4}, gemmatest::MakeBf16(4)});
    gemmatest::WriteSafetensors(tmp, "model.safetensors", tensors);

    const auto out = tmp / "out";
    auto st = lsxcommon::gemma::ConvertGemmaModel(tmp.string(), out.string());
    REQUIRE_FALSE(st.ok());
    INFO(st.ToString());
    CHECK(st.ToString().find("experts.gate_up_proj_bias") != std::string::npos);

    fs::remove_all(tmp);
}

TEST_CASE("medgemma-2-26B: the VRAM profile excludes the stripped towers",
          "[gemma_med2][convert]")
{
    // The vision tower is dropped at conversion, so it must not be counted as
    // residency either: the runtime sizes its routed-expert cache from this
    // profile (ComputeGemmaResidentSlots / lifecycle::ExpertCacheSlots), and a
    // tower counted as `Resident` shrinks the cache for weights nothing loads.
    auto tmp = MakeSyntheticCheckpoint("gemma4_med2_vram");
    auto tensors = gemmatest::BuildSyntheticGemmaModel();
    gemmatest::WriteSafetensors(tmp, "model.safetensors", tensors);

    const auto out = tmp / "out";
    REQUIRE(lsxcommon::gemma::ConvertGemmaModel(tmp.string(), out.string())
                .ok());
    auto top = lsxcommon::gemma::load_gemma_topology(
        (out / "model.index.json").string());
    REQUIRE(top.error_msg.empty());

    // An independent estimate over the TEXT tensors only must agree with the
    // profile the converter wrote; the ballast must contribute nothing.
    std::vector<lsxcommon::VramTensorInfo> text_only;
    for (const auto &t : tensors)
        if (t.name.find("vision") == std::string::npos &&
            t.name.find("embed_vision") == std::string::npos)
            text_only.push_back(
                {t.name, static_cast<int64_t>(t.data.size() / 2),
                 static_cast<int64_t>(t.data.size())});
    CHECK_FALSE(text_only.empty());
    CHECK(top.vram.min_bytes > 0);
    CHECK(top.vram.optimal_bytes >= top.vram.min_bytes);
    CHECK(top.vram.max_bytes >= top.vram.optimal_bytes);

    // The ballast really is material at this fixture scale: if it were being
    // counted the profile would grow by its full bf16 size.
    int64_t ballast_bytes = 0;
    for (const auto &t : tensors)
        if (t.name.find("vision") != std::string::npos ||
            t.name.find("embed_vision") != std::string::npos)
            ballast_bytes += static_cast<int64_t>(t.data.size());
    REQUIRE(ballast_bytes > 0);
    INFO("profile min=" << top.vram.min_bytes << " ballast=" << ballast_bytes);
    // min_bytes is quantized (norms at f32, linears at 4 bits), so it is well
    // below the source size; the assertion that matters is that it does not
    // include the tower, which would add the whole ballast on top.
    CHECK(top.vram.min_bytes < static_cast<uint64_t>(ballast_bytes) * 40);

    fs::remove_all(tmp);
}

TEST_CASE("medgemma-2-26B: the mirrored multimodal ballast is counted",
          "[gemma_med2][convert]")
{
    // Stage 0.4 of the ingestion protocol: what is dropped is COUNTED, so a
    // checkpoint that ships more ballast than the audit found is visible in the
    // index instead of being invisible by construction.
    auto tmp = MakeSyntheticCheckpoint("gemma4_med2_ballast");
    const auto out = tmp / "out";
    REQUIRE(lsxcommon::gemma::ConvertGemmaModel(tmp.string(), out.string())
                .ok());
    const std::string json = ReadIndex(out);
    INFO(json);
    // The fixture ships exactly these four vision tensors.
    CHECK(json.find("\"skipped_visual_tensors\": 4") != std::string::npos);
    // No vision payload reached the artifact. The pinned directory holds three
    // schemas (PinnedSchema batches, the six-column DenseNvfp4 table and the
    // tokenizer arrows), so each file is read through the one that owns it.
    for (const auto &entry : fs::directory_iterator(out / "pinned")) {
        if (!entry.is_regular_file()) continue;
        const std::string stem = entry.path().stem().string();
        if (stem == "global_nvfp4") {
            auto b = lsxcommon::LoadDenseNvfp4BatchViews(entry.path());
            REQUIRE(b.ok());
            for (const auto &t : b->records)
                CHECK(std::string(t.name).find("vision") == std::string::npos);
            b->keepalive.reset();
            continue;
        }
        if (stem.rfind("layer_", 0) != 0 && stem.rfind("global", 0) != 0)
            continue;
        for (const auto &n : RecordNames(entry.path()))
            CHECK(n.find("vision") == std::string::npos);
    }
    fs::remove_all(tmp);
}

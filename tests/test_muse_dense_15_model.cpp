// Muse-Glimmer-1.5-30B model-stage test (host+device): the sibling class, its
// frozen-geometry gate (1M context), the card-name identity refusal and a
// synthetic Infer round-trip. The factory/registry cases land with the manifest
// row; synthetic fixtures only - the real vault belongs to the gate suites.
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "test_muse_dense_fixture.h"

#include "lsxcommon/muse_dense_convert.h"
#include "lsxcommon/model_factory.h"
#include "muse_dense_model.h"

namespace fs = std::filesystem;

namespace {

// Convert the synthetic 4-layer fixture in a directory whose leaf is the card
// name, so the converter stamps the right identity into model.index.json.
fs::path MakeConvertedSynthetic(const char *card)
{
    ::setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    auto base = fs::temp_directory_path() /
                (std::string("muse_15_model_test_") + card);
    fs::remove_all(base);
    const auto in = base / card;
    fs::create_directories(in);
    synthtest::WriteSafetensors(in, "model.safetensors",
                                muse_dense_test::BuildSyntheticMuseDenseModel());
    muse_dense_test::WriteConfig(in);
    muse_dense_test::WriteTokenizerJson(in);
    auto out = base / "out";
    const auto st = lsxcommon::muse_dense::ConvertMuseDenseModel(in.string(),
                                                                 out.string());
    if (!st.ok()) FAIL("ConvertMuseDenseModel: " << st.ToString());
    return out;
}

// Rewrite model.index.json as a full 52-layer frozen-geometry index with the
// given card name and context length. The weight files stay the tiny synthetic
// set: Load reads them, then validates the INDEX geometry and identity.
void RewriteIndexFrozenGeometry(const fs::path &out, const std::string &card,
                                int maxpos)
{
    std::ofstream f(out / "model.index.json");
    f << "{\n  \"layout\": 2,\n  \"model\": \"" << card << "\",\n"
      << "  \"head_fp16\": true,\n  \"num_layers\": 52,\n  \"layer_types\": [";
    for (int l = 0; l < 52; ++l)
        f << (l ? "," : "") << "\""
          << (l % 4 == 3 ? "full_attention" : "sliding_attention") << "\"";
    f << "],\n  \"layer_rope_theta\": [";
    for (int l = 0; l < 52; ++l)
        f << (l ? "," : "") << (l % 4 == 3 ? "0" : "500000.0");
    f << "],\n"
      << "  \"hidden_size\": 6656,\n  \"intermediate_size\": 19968,\n"
      << "  \"vocab_size\": 202048,\n  \"num_attention_heads\": 32,\n"
      << "  \"num_key_value_heads\": 2,\n  \"head_dim\": 128,\n"
      << "  \"sliding_window\": 2048,\n"
      << "  \"max_position_embeddings\": " << maxpos << ",\n"
      << "  \"rms_norm_eps\": 1e-05,\n  \"post_norm_eps\": 1e-08,\n"
      << "  \"rope_theta\": 500000,\n  \"qk_scale_factor\": 3.87,\n"
      << "  \"output_multiplier\": 0.196116,\n"
      << "  \"final_logit_softcapping\": 20,\n"
      << "  \"bos_id\": 200000,\n  \"eos_ids\": [200001,200008],\n"
      << "  \"pad_id\": 200018,\n  \"total_pinned_tensors\": 0,\n"
      << "  \"skipped_visual_tensors\": 0,\n"
      << "  \"vram\": {\"min_bytes\": 1, \"optimal_bytes\": 2, "
         "\"max_bytes\": 3, \"context_tokens\": 1024}\n}\n";
}

} // namespace

TEST_CASE("registry: muse-glimmer-1.5-30b and its parent resolve factory",
          "[muse_dense][model]") {
    lsxcommon::EnsureModelRegistry();
    for (const char *type : {"muse-glimmer-1.5-30b", "muse-glimmer-30b"}) {
        lsxcommon::ModelInitConfig cfg;
        cfg.synthetic = true;
        cfg.model_type = type;
        auto model = lsxcommon::LsxModelFactory::Create(cfg);
        REQUIRE(model != nullptr);
        CHECK(model->Type() == type);
    }
}

TEST_CASE("muse 1.5 model loads a synthetic converted tree",
          "[muse_dense][model]") {
    ::setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    auto out = MakeConvertedSynthetic("Muse-Glimmer-1.5-30B");

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.synthetic = true;
    cfg.model_type = "muse-glimmer-1.5-30b";
    lsxcommon::MuseGlimmer15_30BModel model(cfg);
    REQUIRE(model.Type() == "muse-glimmer-1.5-30b");
    REQUIRE(model.Load());
    CHECK(model.ResidentWeightBytes() > 0);
    model.Unload();
    CHECK(model.ResidentWeightBytes() == 0);
    REQUIRE(model.Load());
    model.Unload();
    fs::remove_all(out.parent_path());
}

TEST_CASE("muse 1.5 model refuses a parent tree (card-name identity)",
          "[muse_dense][model]") {
    auto out = MakeConvertedSynthetic("Muse-Glimmer-30B");
    ::unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
    // Geometry is the sibling's (so the frozen-geometry gate passes); only the
    // stamped card name says the tree belongs to the parent checkpoint.
    RewriteIndexFrozenGeometry(out, "Muse-Glimmer-30B", 1048576);

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.synthetic = true;
    cfg.model_type = "muse-glimmer-1.5-30b";
    lsxcommon::MuseGlimmer15_30BModel model(cfg);
    CHECK_FALSE(model.Load());
    CHECK(model.ResidentWeightBytes() == 0);
    fs::remove_all(out.parent_path());
}

TEST_CASE("muse 1.5 model refuses a short-context tree (1M declared)",
          "[muse_dense][model]") {
    auto out = MakeConvertedSynthetic("Muse-Glimmer-1.5-30B");
    ::unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
    // Card name matches the sibling but max_position_embeddings is the
    // parent's 131072: the frozen-geometry gate must refuse it.
    RewriteIndexFrozenGeometry(out, "Muse-Glimmer-1.5-30B", 131072);

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.synthetic = true;
    cfg.model_type = "muse-glimmer-1.5-30b";
    lsxcommon::MuseGlimmer15_30BModel model(cfg);
    CHECK_FALSE(model.Load());
    CHECK(model.ResidentWeightBytes() == 0);

    // The same index with the 1M context passes the gate.
    RewriteIndexFrozenGeometry(out, "Muse-Glimmer-1.5-30B", 1048576);
    REQUIRE(model.Load());
    model.Unload();
    fs::remove_all(out.parent_path());
}

TEST_CASE("muse 1.5 parent class still refuses the sibling card",
          "[muse_dense][model]") {
    auto out = MakeConvertedSynthetic("Muse-Glimmer-1.5-30B");
    ::unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
    RewriteIndexFrozenGeometry(out, "Muse-Glimmer-1.5-30B", 1048576);

    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.synthetic = true;
    cfg.model_type = "muse-glimmer-30b";
    lsxcommon::MuseGlimmer30BModel model(cfg);
    CHECK_FALSE(model.Load());
    fs::remove_all(out.parent_path());
}

TEST_CASE("muse 1.5 model Infer generates deterministically + streams",
          "[muse_dense][model]") {
    ::setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    auto out = MakeConvertedSynthetic("Muse-Glimmer-1.5-30B");
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.synthetic = true;
    cfg.model_type = "muse-glimmer-1.5-30b";
    lsxcommon::MuseGlimmer15_30BModel model(cfg);
    REQUIRE(model.Load());

    lsxcommon::ModelRequest req;
    req.input_ids = {259, 5, 10, 20};
    req.max_gen_tokens = 3;
    auto r = model.Infer(req);
    if (!r.ok) FAIL("Infer failed: " << r.error_msg);
    CHECK(r.gen_tokens.size() >= 1);
    CHECK(r.gen_tokens.size() <= 3);
    CHECK_FALSE(r.output_text.empty());
    CHECK(r.weight_resident_bytes > 0);

    auto r2 = model.Infer(req);
    REQUIRE(r2.ok);
    CHECK(r2.gen_tokens == r.gen_tokens);
    REQUIRE(r.final_logits.size() == r2.final_logits.size());
    CHECK(std::memcmp(r.final_logits.data(), r2.final_logits.data(),
                      r.final_logits.size() * sizeof(float)) == 0);

    std::vector<uint32_t> emitted;
    lsxcommon::TokenCallback cb = [&](const lsxcommon::TokenChunk &c) {
        emitted.push_back(c.token_id);
    };
    lsxcommon::ModelRequest sreq = req;
    sreq.token_callback = cb;
    auto sr = model.Infer(sreq);
    REQUIRE(sr.ok);
    REQUIRE(emitted.size() == sr.gen_tokens.size());
    for (size_t i = 0; i < emitted.size(); ++i)
        CHECK(emitted[i] == static_cast<uint32_t>(sr.gen_tokens[i]));

    std::atomic<bool> abort{true};
    lsxcommon::ModelRequest areq = req;
    areq.max_gen_tokens = 8;
    areq.abort_flag = &abort;
    auto ar = model.Infer(areq);
    CHECK(ar.gen_tokens.size() <= 1);

    model.Unload();
    fs::remove_all(out.parent_path());
}

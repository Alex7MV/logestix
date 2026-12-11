// TDD — GigaChat3.5-Omni model contour (Model Ingestion Protocol stage 3/5).
//
// Synthetic converted fixture only; the frozen geometry gates are bypassed via
// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1 (runtime ENV, set by the row's ctest
// environment). This is the SAME decode body as the family sibling — what is
// pinned here is the member's own passport wiring: registry identity, the 4x YaRN
// factor reaching GcPipelineDims, and the refusal of a tree converted by the
// Reasoning pipeline.
#include <catch2/catch_test_macros.hpp>

#include "test_gigachat_moe_omni_fixture.h"
#include "test_streaming_assert.h"

#include "lsxcommon/gigachat_moe_convert.h"
#include "lsxcommon/gigachat_moe_omni_convert.h"
#include "lsxcommon/gigachat_moe_omni_model.h"
#include "lsxcommon/model_factory.h"

#include <cmath>

using namespace lsxcommon;

namespace {

ModelInitConfig MakeCfg(const std::string &root,
                        const char *type = "gigachat3.5-432b-a28b-omni")
{
    ModelInitConfig cfg;
    cfg.model_type = type;
    cfg.model_path = root;
    // The fixture tree was built by the family converter into a temp directory,
    // so it predates artifact.fb. The storage resolve and the codec gate are
    // skipped explicitly; the gate itself is covered by
    // tests/test_load_codec_gate.cpp.
    cfg.synthetic = true;
    return cfg;
}

// A converted omni tree plus the tokenizer the fixture writes.
std::filesystem::path ConvertedOmniTree(const char *tag)
{
    const auto root = gigachatomnittest::MakeTempDir(tag);
    gigachatomnittest::WriteGigaChatOmniCheckpoint(root);
    const auto st = gigachat::ConvertGigaChatOmniModel(root.string(),
                                                      root.string());
    REQUIRE(st.ok());
    return root;
}

} // namespace

TEST_CASE("omni model is registered under its own kType", "[gigachat][model]")
{
    const auto root = ConvertedOmniTree("gc_omni_reg");
    EnsureModelRegistry();
    auto m = LsxModelFactory::Create(MakeCfg(root.string()));
    REQUIRE(m != nullptr);
    CHECK(m->Type() == "gigachat3.5-432b-a28b-omni");

    // The sibling's identity is a different row: one type, one class.
    auto sibling = LsxModelFactory::Create(
        MakeCfg(root.string(), "gigachat3.5-432b-a28b-reasoning"));
    REQUIRE(sibling != nullptr);
    CHECK(sibling->Type() == "gigachat3.5-432b-a28b-reasoning");
}

TEST_CASE("omni model loads the synthetic tree with the omni pipeline dims",
          "[gigachat][model]")
{
    const auto root = ConvertedOmniTree("gc_omni_model");
    std::unique_ptr<IModel> m = std::make_unique<GigaChat35OmniModel>(
        MakeCfg(root.string()));
    REQUIRE(m->Load());

    const auto &dims = static_cast<GigaChat35OmniModel *>(m.get())
                           ->PipelineDimsForTest();
    // The one value that is NOT the sibling's, and the reason this class exists.
    CHECK(dims.yarn.factor == 4.0);
    CHECK(dims.yarn.orig == 32768.0);
    CHECK(dims.yarn.theta == 100000.0);
    // The rest of the 3.5 contour, restated: inheriting these is correct, and a
    // copy of the GigaChat4 knobs here would be silent nonsense.
    CHECK(dims.norm_w_offset == 1.0f);
    CHECK(dims.norm_gate_from_scaled == false);
    CHECK(dims.gdn_w_offset == 1.0f);
    CHECK(dims.gdn_sigmoid_gate_scale == 2.0f);
    CHECK(dims.logit_softcap == 0.0f);
    CHECK(dims.index_heads == 0);
    CHECK(dims.attn_scale == 0.0f);
    CHECK(dims.num_experts == 2);
    CHECK(dims.top_k == 1);
    // G11 re-measurement on the 80-thread pool (same Release binary, canonical
    // 2048-token protocol): automatic host split 11.6 t/s vs device 9.6 t/s.
    // The old 5.69 t/s figure came from the 64-thread cap, so the automatic
    // host path is NOT vetoed here; the cap was the defect.
    CHECK(dims.auto_host_experts);
    m->Unload();
}

TEST_CASE("omni model decodes the synthetic tree deterministically",
          "[gigachat][model]")
{
    const auto root = ConvertedOmniTree("gc_omni_infer");
    GigaChat35OmniModel m(MakeCfg(root.string()));
    REQUIRE(m.Load());

    ModelRequest req;
    req.input_ids = {1};
    req.max_gen_tokens = 1;
    auto r = m.Infer(req);
    INFO("infer error: " << r.error_msg);
    REQUIRE(r.ok);
    REQUIRE(r.gen_tokens.size() == 1);
    REQUIRE(r.final_logits.size() == gigachatomnittest::kTVocab);
    for (float f : r.final_logits) CHECK(std::isfinite(f));
    CHECK(r.weight_resident_bytes > 0);

    auto r2 = m.Infer(req);
    REQUIRE(r2.ok);
    CHECK(r2.gen_tokens == r.gen_tokens);
    ExpectStreamMatchesTokens(m, req);
    m.Unload();
}

TEST_CASE("omni model refuses a tree with the sibling's yarn factor",
          "[gigachat][model]")
{
    // The Reasoning pipeline's conversion of the SAME synthetic tower: no
    // `yarn_factor` key at all. Loading it as omni would build 8x rope tables
    // over a tower that trained at 4x, so Load must fail — not warn, not default.
    const auto root = gigachatomnittest::MakeTempDir("gc_omni_wrong_rope");
    gigachattest::WriteGigaChatCheckpoint(root);
    gigachattest::WriteTokenizerJson(root);
    REQUIRE(gigachat::ConvertGigaChatModel(root.string(), root.string()).ok());

    GigaChat35OmniModel m(MakeCfg(root.string()));
    CHECK_FALSE(m.Load());
}

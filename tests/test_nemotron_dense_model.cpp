#include <catch2/catch_all.hpp>

#include <lsxcommon/nemotron_dense_convert.h>
#include <lsxcommon/nemotron_dense_decision.h>
#include "nemotron_dense_model.h"
#include <lsxcommon/tokenizer_arrows.h>

#include "test_nemotron_dense_fixture.h"
#include "test_streaming_assert.h"

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace lsxcommon;

namespace {

namespace fs = std::filesystem;

fs::path BuildConvertedFixture(
    const std::string &tag,
    lsxcommon::CodecProfile profile = lsxcommon::CodecProfile::kNvFp4,
    bool residual_plane = false)
{
    auto tmp = fs::temp_directory_path() / ("nemotron_decision_model_" + tag);
    fs::remove_all(tmp);
    const fs::path src = tmp / "src";
    const fs::path out = tmp / "out";
    fs::create_directories(src);
    fs::create_directories(out);
    ndtest::WriteCheckpoint(src, TOKENIZER_TEST_DATA_DIR
                                     "/synthetic_nemotron_decision_tok.json");
    auto st = nemotron_decision::ConvertNemotronDecisionModel(
        src.string(), out.string(), profile, residual_plane);
    INFO("convert: " << st.ToString());
    REQUIRE(st.ok());
    return out;
}

ModelInitConfig FixtureConfig(const fs::path &tree)
{
    ModelInitConfig cfg;
    cfg.model_path = tree.string();
    cfg.model_type = NemotronDenseDecisionModel::kType;
    cfg.synthetic = true;
    cfg.fast_math_mode = FastMathMode::kOff;
    return cfg;
}

const char *kRequestJson =
    R"({"state": {"ticket": "The service is down."},)"
    R"("questions": {)"
    R"("team": {"type": "choice", "instructions": "Which team should handle this ticket?",)"
    R"("criteria": {"billing": "Payments and invoices", "operations": "Service outages"}},)"
    R"("urgent": {"type": "noul",)"
    R"("instructions": "Does the ticket need urgent attention?"}}})";

} // namespace

TEST_CASE("nemotron decision model loads the synthetic tree and reports geometry",
          "[nemotron][model]")
{
    auto tree = BuildConvertedFixture("load");
    NemotronDenseDecisionModel model(FixtureConfig(tree));
    std::string err;
    INFO(err);
    REQUIRE(model.Load());
    CHECK(model.Type() == "nemotron-3.5-decision-8b");
    CHECK(model.ResidentWeightBytes() > 0);
    CHECK(model.KvLayout() == KvCacheLayout::kPosMajor);
    CHECK(model.DecisionCfg().choice_labels.size() == 4);
    CHECK(model.DecisionCfg().readout_token_id == 100);
    const auto info = model.Inspect();
    CHECK(info.shards.empty());
    model.Unload();
    fs::remove_all(tree);
}

TEST_CASE("nemotron decision model answers a decision request deterministically",
          "[nemotron][model]")
{
    auto tree = BuildConvertedFixture("decide");
    NemotronDenseDecisionModel model(FixtureConfig(tree));
    REQUIRE(model.Load());

    std::string a1, e1, a2, e2;
    REQUIRE(model.DecideJson(kRequestJson, a1, e1));
    REQUIRE(model.DecideJson(kRequestJson, a2, e2));
    INFO(a1);
    CHECK(a1 == a2);
    CHECK(a1.rfind("{", 0) == 0);
    CHECK(a1.find(R"("team": {"type": "choice")") != std::string::npos);
    CHECK(a1.find(R"("urgent": {"type": "noul", "noul": )") !=
          std::string::npos);
    CHECK(a1.back() == '}');

    // Shared layouts also run end to end.
    nemotron_decision::DecisionRequest req;
    std::string perr;
    REQUIRE(nemotron_decision::ParseDecisionRequestJson(
        kRequestJson, model.DecisionCfg(), req, perr));
    std::string shared_no, shared_all;
    CHECK(model.Decide(req, "state_sees_no_questions", shared_no, e1));
    CHECK(model.Decide(req, "state_sees_all_questions", shared_all, e1));
    CHECK(shared_no != a1);   // a different mask must not silently match
    CHECK(shared_no != shared_all);

    model.Unload();
    fs::remove_all(tree);
}

TEST_CASE("nemotron decision model accumulates the residual NVFP4 planes",
          "[nemotron][model]")
{
    auto base_tree = BuildConvertedFixture("base_residual_off",
                                           lsxcommon::CodecProfile::kNvFp4,
                                           /*residual_plane=*/false);
    auto res_tree = BuildConvertedFixture("base_residual_on",
                                          lsxcommon::CodecProfile::kNvFp4,
                                          /*residual_plane=*/true);
    NemotronDenseDecisionModel base_model(FixtureConfig(base_tree));
    NemotronDenseDecisionModel res_model(FixtureConfig(res_tree));
    REQUIRE(base_model.Load());
    REQUIRE(res_model.Load());

    ArrowTokenizerDb tok;
    REQUIRE(LoadTokenizerArrows(res_tree.string(), tok));
    nemotron_decision::DecisionRequest req;
    std::string err;
    REQUIRE(nemotron_decision::ParseDecisionRequestJson(
        kRequestJson, res_model.DecisionCfg(), req, err));
    std::vector<nemotron_decision::DecisionPreparedRead> reads;
    REQUIRE(nemotron_decision::PrepareDecisionReads(
        tok, res_model.DecisionCfg(), req, "", reads, err));
    REQUIRE(!reads.empty());

    ModelRequest mreq;
    mreq.input_ids = reads[0].input_ids;
    mreq.max_gen_tokens = 1;
    auto base = base_model.Infer(mreq);
    auto residual = res_model.Infer(mreq);
    INFO(base.error_msg);
    INFO(residual.error_msg);
    REQUIRE(base.ok);
    REQUIRE(residual.ok);
    REQUIRE(base.final_logits.size() == residual.final_logits.size());
    bool changed = false;
    for (size_t i = 0; i < base.final_logits.size(); ++i)
        if (base.final_logits[i] != residual.final_logits[i]) changed = true;
    CHECK(changed);   // the second plane must reach the readout logits

    auto again = res_model.Infer(mreq);
    REQUIRE(again.ok);
    for (size_t i = 0; i < residual.final_logits.size(); ++i)
        REQUIRE(residual.final_logits[i] == again.final_logits[i]);

    base_model.Unload();
    res_model.Unload();
    fs::remove_all(base_tree);
    fs::remove_all(res_tree);
}

TEST_CASE("nemotron decision model Infer is a single bidirectional read",
          "[nemotron][model]")
{
    auto tree = BuildConvertedFixture("infer");
    NemotronDenseDecisionModel model(FixtureConfig(tree));
    REQUIRE(model.Load());

    ArrowTokenizerDb tok;
    REQUIRE(LoadTokenizerArrows(tree.string(), tok));
    nemotron_decision::DecisionRequest req;
    std::string err;
    REQUIRE(nemotron_decision::ParseDecisionRequestJson(
        kRequestJson, model.DecisionCfg(), req, err));
    std::vector<nemotron_decision::DecisionPreparedRead> reads;
    REQUIRE(nemotron_decision::PrepareDecisionReads(
        tok, model.DecisionCfg(), req, "", reads, err));
    REQUIRE(!reads.empty());

    ModelRequest mreq;
    mreq.input_ids = reads[0].input_ids;
    mreq.max_gen_tokens = 1;

    auto r1 = model.Infer(mreq);
    INFO(r1.error_msg);
    REQUIRE(r1.ok);
    REQUIRE(r1.gen_tokens.size() == 1);
    CHECK(r1.final_logits.size() ==
          static_cast<size_t>(ndtest::TestCfg().vocab_size));
    CHECK(r1.num_layers == ndtest::TestCfg().num_layers);
    CHECK(r1.weight_resident_bytes > 0);

    auto r2 = model.Infer(mreq);
    REQUIRE(r2.ok);
    CHECK(r1.gen_tokens == r2.gen_tokens);
    REQUIRE(r1.final_logits.size() == r2.final_logits.size());
    for (size_t i = 0; i < r1.final_logits.size(); ++i)
        REQUIRE(r1.final_logits[i] == r2.final_logits[i]);

    ExpectStreamMatchesTokens(model, mreq);

    // Pre-set abort stops before the pass.
    std::atomic<bool> abort{true};
    ModelRequest areq = mreq;
    areq.abort_flag = &abort;
    size_t chunks = 0;
    areq.token_callback = [&](const TokenChunk &) { ++chunks; };
    auto ar = model.Infer(areq);
    REQUIRE(ar.ok);
    CHECK(ar.gen_tokens.empty());
    CHECK(chunks == 0);

    model.Unload();
    fs::remove_all(tree);
}

TEST_CASE("nemotron decision model runs an int8-w8a16 tree end to end",
          "[nemotron][model]")
{
    auto tree = BuildConvertedFixture("int8",
                                      lsxcommon::CodecProfile::kInt8W8A16);
    NemotronDenseDecisionModel model(FixtureConfig(tree));
    std::string err;
    INFO(err);
    REQUIRE(model.Load());
    CHECK(model.Type() == "nemotron-3.5-decision-8b");
    CHECK(model.ResidentWeightBytes() > 0);
    CHECK(model.DecisionCfg().choice_labels.size() == 4);

    std::string a1, e1, a2, e2;
    REQUIRE(model.DecideJson(kRequestJson, a1, e1));
    REQUIRE(model.DecideJson(kRequestJson, a2, e2));
    INFO(a1);
    CHECK(a1 == a2);
    CHECK(a1.rfind("{", 0) == 0);
    CHECK(a1.find(R"("team": {"type": "choice")") != std::string::npos);
    CHECK(a1.find(R"("urgent": {"type": "noul", "noul": )") !=
          std::string::npos);

    // The neutral Infer surface reads the int8 projections through the same
    // dispatcher and stays deterministic and cancellable.
    ArrowTokenizerDb tok;
    REQUIRE(LoadTokenizerArrows(tree.string(), tok));
    nemotron_decision::DecisionRequest req;
    REQUIRE(nemotron_decision::ParseDecisionRequestJson(
        kRequestJson, model.DecisionCfg(), req, err));
    std::vector<nemotron_decision::DecisionPreparedRead> reads;
    REQUIRE(nemotron_decision::PrepareDecisionReads(
        tok, model.DecisionCfg(), req, "", reads, err));
    REQUIRE(!reads.empty());

    ModelRequest mreq;
    mreq.input_ids = reads[0].input_ids;
    mreq.max_gen_tokens = 1;
    auto r1 = model.Infer(mreq);
    INFO(r1.error_msg);
    REQUIRE(r1.ok);
    auto r2 = model.Infer(mreq);
    REQUIRE(r2.ok);
    CHECK(r1.gen_tokens == r2.gen_tokens);
    REQUIRE(r1.final_logits.size() == r2.final_logits.size());
    for (size_t i = 0; i < r1.final_logits.size(); ++i)
        REQUIRE(r1.final_logits[i] == r2.final_logits[i]);
    ExpectStreamMatchesTokens(model, mreq);

    // A single-token read exercises the seq == 1 decode GEMV path.
    ModelRequest one;
    one.input_ids = {10};
    one.max_gen_tokens = 1;
    auto s1 = model.Infer(one);
    INFO(s1.error_msg);
    REQUIRE(s1.ok);
    auto s2 = model.Infer(one);
    REQUIRE(s2.ok);
    CHECK(s1.gen_tokens == s2.gen_tokens);
    REQUIRE(s1.final_logits.size() == s2.final_logits.size());
    for (size_t i = 0; i < s1.final_logits.size(); ++i)
        REQUIRE(s1.final_logits[i] == s2.final_logits[i]);

    model.Unload();
    fs::remove_all(tree);
}

TEST_CASE("nemotron decision model rejects an unknown layout override",
          "[nemotron][model]")
{
    auto tree = BuildConvertedFixture("badlayout");
    NemotronDenseDecisionModel model(FixtureConfig(tree));
    REQUIRE(model.Load());
    nemotron_decision::DecisionRequest req;
    std::string err, ans;
    REQUIRE(nemotron_decision::ParseDecisionRequestJson(
        kRequestJson, model.DecisionCfg(), req, err));
    CHECK_FALSE(model.Decide(req, "bogus_layout", ans, err));
    CHECK(!err.empty());
    model.Unload();
    fs::remove_all(tree);
}


TEST_CASE("nemotron decision model runs a real converted artifact (opt-in)",
          "[nemotron][model]")
{
    const char *root = std::getenv("LSX_NEMOTRON_DECISION_SMOKE_ROOT");
    if (root == nullptr || *root == '\0')
        SKIP("LSX_NEMOTRON_DECISION_SMOKE_ROOT not set (real-weight smoke)");
    ModelInitConfig cfg;
    cfg.model_path = root;
    // Autodetected identity: the scratch conversion carries a path-derived
    // artifact.fb identity, so no explicit model_type claim is made here.
    cfg.model_type = "";
    cfg.fast_math_mode = FastMathMode::kOff;
    // Geometry is validated against the frozen passport: the real artifact
    // must match 34/4096/32/8/128/14336/131072/100/101.
    NemotronDenseDecisionModel model(cfg);
    REQUIRE(model.Load());
    std::string ans, err;
    REQUIRE(model.DecideJson(kRequestJson, ans, err));
    WARN("answers: " << ans);
    CHECK(ans.find("\"team\": {\"type\": \"choice\"") != std::string::npos);
    CHECK(ans.find("\"urgent\": {\"type\": \"noul\"") != std::string::npos);

    // Real-tokenizer prompt parity: byte-identical input ids to the reference
    // tokenizer + decision template (hash pinned from transformers).
    ArrowTokenizerDb tok;
    REQUIRE(LoadTokenizerArrows(root, tok));
    nemotron_decision::DecisionRequest req;
    REQUIRE(nemotron_decision::ParseDecisionRequestJson(
        kRequestJson, model.DecisionCfg(), req, err));
    std::vector<nemotron_decision::DecisionPreparedRead> reads;
    REQUIRE(nemotron_decision::PrepareDecisionReads(
        tok, model.DecisionCfg(), req, "", reads, err));
    REQUIRE(reads.size() == 2);
    auto hash_ids = [](const std::vector<int32_t> &ids) {
        uint64_t h = 0xcbf29ce484222325ULL;
        for (int32_t x : ids)
            for (int shift = 0; shift < 32; shift += 8) {
                h ^= static_cast<uint8_t>(
                    (static_cast<uint32_t>(x) >> shift) & 0xff);
                h *= 0x100000001b3ULL;
            }
        char buf[17];
        std::snprintf(buf, sizeof(buf), "%016llx",
                      static_cast<unsigned long long>(h));
        return std::string(buf);
    };
    CHECK(reads[0].input_ids.size() == 132);
    CHECK(hash_ids(reads[0].input_ids) == "d1a5ec1e3b15248d");
    CHECK(reads[1].input_ids.size() == 137);
    CHECK(hash_ids(reads[1].input_ids) == "9c21f6ae37e59183");
    int id101 = 0;
    for (int32_t id : reads[0].input_ids) id101 += (id == 101);
    CHECK(id101 == 1);
    CHECK(reads[0].input_ids.back() == 100);
    model.Unload();
}


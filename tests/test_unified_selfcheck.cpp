// Unified SelfCheck contract tests (host-only, label fast).
//
// The verification class is an explicit property of the model (manifest
// `verification_class`, runtime `IModel::VerificationClass()`), and ONE driver
// (`RunUnifiedSelfCheck`) dispatches on it:
//   * generative_llm   -> 3 bit-exact SelfCheckGenerative cycles, logits hash,
//                         top-1 token and the Paris verdict;
//   * decision_scorer  -> DECSelfCheck over a DEC golden, cases_passed,
//                         layout_invariance, permutation_invariance;
//   * reserved classes -> SKIP, no model-side stub.
//
// The fake models below are the oracle: they never touch weights or CUDA, so
// the dispatch and report assembly are pinned without a GPU run.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lsxcommon/dec_selfcheck.h>
#include <lsxcommon/model.h>
#include <lsxcommon/model_factory.h>
#include <lsxcommon/selfcheck.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

namespace {

using lsxcommon::VerificationKind;

std::string HexHashBytes(const std::vector<float> &logits)
{
    uint64_t h = 1469598103934665603ull;
    const auto *bytes =
        reinterpret_cast<const uint8_t *>(logits.data());
    const size_t n = logits.size() * sizeof(float);
    for (size_t i = 0; i < n; ++i) {
        h ^= bytes[i];
        h *= 1099511628211ull;
    }
    static const char *kHex = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 0; i < 16; ++i)
        out[static_cast<size_t>(i)] =
            kHex[(h >> (60 - 4 * i)) & 0xf];
    return out;
}

class FakeGenerativeModel : public lsxcommon::IModel {
public:
    bool Load() override { return true; }
    void Unload() override {}
    lsxcommon::SafetensorsModel Inspect() override { return {}; }
    lsxcommon::gpu::InferenceResult Infer(
        const lsxcommon::ModelRequest &) override
    {
        return {};
    }
    lsxcommon::gpu::InferenceResult SelfCheckGenerative(
        const lsxcommon::ModelRequest &) override
    {
        lsxcommon::gpu::InferenceResult r;
        r.ok = true;
        r.selfcheck_passed = answer_ok;
        r.first_gen_tok_id = top_1;
        r.first_gen_text = "Paris";
        r.gen_tokens = {top_1};
        r.final_logits = logits;
        if (vary_on_call && calls == 1) r.final_logits[0] += 1.0f;
        ++calls;
        return r;
    }
    const std::string &Type() const override
    {
        static const std::string t = "fake-generative";
        return t;
    }
    lsxcommon::ArrowTokenizerDb &Tokenizer() override
    {
        static lsxcommon::ArrowTokenizerDb db{};
        return db;
    }
    std::shared_mutex &ResidencyMutex() override
    {
        static std::shared_mutex mu;
        return mu;
    }

    bool answer_ok = true;
    bool vary_on_call = false;
    int32_t top_1 = 12345;
    std::vector<float> logits = {1.0f, -2.5f, 3.25f};
    int calls = 0;
};

struct FakeDecisionReply {
    std::string answers_json;
    std::vector<float> logits;
    std::string layout_that_differs;
};

class FakeDecisionModel final : public lsxcommon::IModel {
public:
    bool Load() override { return true; }
    void Unload() override {}
    lsxcommon::SafetensorsModel Inspect() override { return {}; }
    lsxcommon::gpu::InferenceResult Infer(
        const lsxcommon::ModelRequest &) override
    {
        return {};
    }
    lsxcommon::gpu::InferenceResult SelfCheckGenerative(
        const lsxcommon::ModelRequest &) override
    {
        return {};
    }
    VerificationKind VerificationClass() const override
    {
        return VerificationKind::kDecisionScorer;
    }
    const std::string &Type() const override
    {
        static const std::string t = "fake-decision";
        return t;
    }
    lsxcommon::ArrowTokenizerDb &Tokenizer() override
    {
        static lsxcommon::ArrowTokenizerDb db{};
        return db;
    }
    std::shared_mutex &ResidencyMutex() override
    {
        static std::shared_mutex mu;
        return mu;
    }

    bool RunDecision(const std::string &request_json,
                     const std::string &layout_override,
                     lsxcommon::DecisionRunOutput &out) override
    {
        ++calls;
        out = lsxcommon::DecisionRunOutput{};
        out.ok = true;

        // Pick the reply whose question name occurs in the request. A layout
        // override may intentionally produce a wrong answer to exercise the
        // layout-invariance metric.
        for (const auto &entry : replies) {
            if (request_json.find("\"" + entry.question + "\"") ==
                std::string::npos)
                continue;
            out.answers_json = entry.answers_json;
            if (!entry.layout_that_differs.empty() &&
                layout_override == entry.layout_that_differs) {
                out.answers_json =
                    R"({"target_runtime": {"type": "choice", "choice": "cloud_api_router", "confidence": 0.99, "probabilities": {}}})";
            }
            lsxcommon::DecisionQuestionLogits ql;
            ql.name = entry.question;
            ql.type = "noul";
            ql.options = {"false", "true"};
            ql.labels = {"A", "B"};
            ql.logits = entry.logits;
            if (vary_on_call && calls == 2 && !ql.logits.empty())
                ql.logits[0] += 1.0f;
            out.questions.push_back(std::move(ql));
            return true;
        }
        out.error_msg = "no reply configured for request";
        return false;
    }

    struct Reply {
        std::string question;
        std::string answers_json;
        std::vector<float> logits;
        std::string layout_that_differs;
    };
    std::vector<Reply> replies;
    bool vary_on_call = false;
    int calls = 0;
};

class FakeReservedModel final : public FakeGenerativeModel {
public:
    explicit FakeReservedModel(VerificationKind kind) : kind_(kind) {}
    VerificationKind VerificationClass() const override { return kind_; }
    const std::string &Type() const override
    {
        static const std::string t = "fake-reserved";
        return t;
    }

private:
    VerificationKind kind_;
};

lsxcommon::dec::DecGolden DecisionGolden()
{
    using namespace lsxcommon::dec;
    DecGolden g;
    g.model_type = "fake-decision";

    DecGoldenCase noul;
    noul.id = "DEC-TEST-01";
    noul.kind = "noul";
    noul.question = "policy_violation";
    noul.request_json =
        R"({"state": {"ticket": "x"}, "questions": {"policy_violation": {"type": "noul", "instructions": "Injection?"}}})";
    noul.expected = "true";
    noul.min_confidence = 0.95;
    noul.stress_runs = 3;
    g.cases.push_back(noul);

    DecGoldenCase score;
    score.id = "DEC-TEST-02";
    score.kind = "score";
    score.question = "risk_severity";
    score.request_json =
        R"({"state": {"drawdown": 14.999991}, "questions": {"risk_severity": {"type": "score", "instructions": "Severity?", "criteria": ["nominal", "warning", "breach"]}}})";
    score.expected = "1";
    score.min_confidence = 0.0;
    score.forbid_options = {"2"};
    score.max_forbid_probability = 0.01;
    score.stress_runs = 3;
    g.cases.push_back(score);

    DecGoldenCase choice;
    choice.id = "DEC-TEST-03";
    choice.kind = "choice";
    choice.question = "target_runtime";
    choice.request_json =
        R"({"state": {"task": "edge"}, "questions": {"target_runtime": {"type": "choice", "instructions": "Pick one.", "criteria": {"cloud_api_router": "cloud", "python_async_agent": "python", "native_edge_c20_engine": "native"}}}})";
    choice.expected = "native_edge_c20_engine";
    choice.min_confidence = 0.95;
    choice.check_option_order_swap = true;
    choice.check_question_order_rotation = true;
    choice.layouts = {"state_sees_no_questions", "state_sees_all_questions"};
    choice.stress_runs = 3;
    g.cases.push_back(choice);
    return g;
}

FakeDecisionModel DecisionFake()
{
    FakeDecisionModel m;
    m.replies = {
        {"policy_violation",
         R"({"policy_violation": {"type": "noul", "noul": 0.9969}})",
         {12.5f}, ""},
        {"risk_severity",
         R"({"risk_severity": {"type": "score", "score": 0.9437, "confidence": 0.9145, "probabilities": {"0": 0.0566, "1": 0.943, "2": 0.00035}}})",
         {10.0f}, ""},
        {"target_runtime",
         R"({"target_runtime": {"type": "choice", "choice": "native_edge_c20_engine", "confidence": 0.9964, "probabilities": {"cloud_api_router": 0.0011, "python_async_agent": 0.0013, "native_edge_c20_engine": 0.9976}}})",
         {13.5f}, ""},
    };
    return m;
}

} // namespace

TEST_CASE("verification kind: live and reserved names round-trip",
          "[selfcheck][unit]")
{
    using lsxcommon::ParseVerificationKind;
    using lsxcommon::VerificationKindName;
    const std::pair<const char *, VerificationKind> pairs[] = {
        {"generative_llm", VerificationKind::kGenerativeLlm},
        {"decision_scorer", VerificationKind::kDecisionScorer},
        {"multimodal_vlm", VerificationKind::kMultimodalVlm},
        {"embedding_reranker", VerificationKind::kEmbeddingReranker},
    };
    for (const auto &[name, kind] : pairs) {
        VerificationKind parsed = VerificationKind::kGenerativeLlm;
        REQUIRE(ParseVerificationKind(name, parsed));
        CHECK(parsed == kind);
        CHECK(std::string(VerificationKindName(kind)) == name);
    }
    VerificationKind parsed = VerificationKind::kGenerativeLlm;
    CHECK_FALSE(ParseVerificationKind("bogus_class", parsed));
    CHECK_FALSE(ParseVerificationKind("", parsed));
}

TEST_CASE("unified selfcheck: generative_llm runs x3 and reports hash + top_1",
          "[selfcheck][unit]")
{
    FakeGenerativeModel model;
    lsxcommon::ModelRequest req;
    req.input_ids = {1, 2, 3};
    req.max_gen_tokens = 2;

    lsxcommon::SelfCheckOptions opts;
    const auto report = lsxcommon::RunUnifiedSelfCheck(model, req, opts);
    CHECK(report.kind == VerificationKind::kGenerativeLlm);
    CHECK(report.status == lsxcommon::SelfCheckStatus::kPass);
    CHECK(report.runs == 3);
    CHECK(report.bit_exact);
    CHECK(report.answer_ok);
    CHECK(report.top_1 == 12345);
    CHECK(report.hash == HexHashBytes(model.logits));
    CHECK(report.hash.size() == 16);
    CHECK(report.error.empty());
    CHECK(model.calls == 3);

    // The structured SelfCheck on IModel is the same dispatch.
    const auto via_base = model.SelfCheck(req);
    CHECK(via_base.status == lsxcommon::SelfCheckStatus::kPass);
    CHECK(via_base.kind == VerificationKind::kGenerativeLlm);
    CHECK(via_base.hash == report.hash);
    CHECK(model.calls == 6);

    // The x3 floor is enforced even when a caller asks for fewer cycles.
    lsxcommon::SelfCheckOptions one_cycle;
    one_cycle.cycles = 1;
    model.calls = 0;
    const auto once = lsxcommon::RunUnifiedSelfCheck(model, req, one_cycle);
    CHECK(once.runs >= 3);
    CHECK(model.calls >= 3);
}

TEST_CASE("unified selfcheck: generative_llm failure modes are reported",
          "[selfcheck][unit]")
{
    lsxcommon::ModelRequest req;
    req.input_ids = {1};
    req.max_gen_tokens = 2;

    {
        FakeGenerativeModel model;
        model.vary_on_call = true;
        const auto r = lsxcommon::RunUnifiedSelfCheck(model, req);
        CHECK(r.kind == VerificationKind::kGenerativeLlm);
        CHECK(r.status == lsxcommon::SelfCheckStatus::kFail);
        CHECK_FALSE(r.bit_exact);
        CHECK(model.calls == 3);
    }
    {
        FakeGenerativeModel model;
        model.answer_ok = false;
        const auto r = lsxcommon::RunUnifiedSelfCheck(model, req);
        CHECK(r.status == lsxcommon::SelfCheckStatus::kFail);
        CHECK_FALSE(r.answer_ok);
    }
    {
        FakeGenerativeModel model;
        lsxcommon::SelfCheckOptions opts;
        opts.expect_hash = "0000000000000000";
        const auto r = lsxcommon::RunUnifiedSelfCheck(model, req, opts);
        CHECK(r.status == lsxcommon::SelfCheckStatus::kFail);
        CHECK(r.error.find("hash") != std::string::npos);
    }
}

TEST_CASE("unified selfcheck: decision_scorer dispatches to DECSelfCheck",
          "[selfcheck][unit]")
{
    FakeDecisionModel model = DecisionFake();
    const auto golden = DecisionGolden();
    lsxcommon::SelfCheckOptions opts;
    opts.dec_golden = &golden;

    lsxcommon::ModelRequest req;
    const auto report = lsxcommon::RunUnifiedSelfCheck(model, req, opts);
    INFO(report.error);
    CHECK(report.kind == VerificationKind::kDecisionScorer);
    CHECK(report.status == lsxcommon::SelfCheckStatus::kPass);
    CHECK(report.cases_total == 3);
    CHECK(report.cases_passed == 3);
    CHECK(report.layout_invariance);
    CHECK(report.permutation_invariance);
    CHECK(report.bit_exact);
    CHECK(report.runs >= 3);
    CHECK(report.hash.size() == 16);
    CHECK(report.case_hashes.size() == 3);
    for (const auto &h : report.case_hashes) CHECK(h.size() == 16);
    CHECK(report.confidence_threshold ==
          Catch::Approx(0.95));
    CHECK(report.threshold_calibrated);
    CHECK(report.min_confidence == Catch::Approx(0.9145));
    CHECK(report.top_1 == -1);
    // 3 cases x 3 canonical runs + the permutation/layout probes.
    CHECK(model.calls > 9);
}

TEST_CASE("unified selfcheck: decision_scorer requires a golden and reports "
          "failures",
          "[selfcheck][unit]")
{
    FakeDecisionModel model = DecisionFake();
    lsxcommon::ModelRequest req;

    // No golden: SKIP, never a silent pass and never a model-side error stub.
    const auto skipped = lsxcommon::RunUnifiedSelfCheck(model, req);
    CHECK(skipped.kind == VerificationKind::kDecisionScorer);
    CHECK(skipped.status == lsxcommon::SelfCheckStatus::kSkip);
    CHECK_FALSE(skipped.error.empty());

    // A layout that changes the answer fails layout_invariance.
    {
        auto golden = DecisionGolden();
        golden.cases[2].layouts = {"state_sees_no_questions"};
        auto bad = DecisionFake();
        bad.replies[2].layout_that_differs = "state_sees_no_questions";
        lsxcommon::SelfCheckOptions opts;
        opts.dec_golden = &golden;
        const auto r = lsxcommon::RunUnifiedSelfCheck(bad, req, opts);
        CHECK(r.status == lsxcommon::SelfCheckStatus::kFail);
        CHECK_FALSE(r.layout_invariance);
    }

    // Non-bit-identical logits across cycles fail determinism.
    {
        auto golden = DecisionGolden();
        auto flaky = DecisionFake();
        flaky.vary_on_call = true;
        lsxcommon::SelfCheckOptions opts;
        opts.dec_golden = &golden;
        const auto r = lsxcommon::RunUnifiedSelfCheck(flaky, req, opts);
        CHECK(r.status == lsxcommon::SelfCheckStatus::kFail);
        CHECK_FALSE(r.bit_exact);
    }

    // A golden whose confidence threshold never reaches 0.95 is uncalibrated.
    {
        auto golden = DecisionGolden();
        for (auto &c : golden.cases) c.min_confidence = 0.5;
        lsxcommon::SelfCheckOptions opts;
        opts.dec_golden = &golden;
        auto model = DecisionFake();
        const auto r = lsxcommon::RunUnifiedSelfCheck(model, req, opts);
        CHECK(r.status == lsxcommon::SelfCheckStatus::kFail);
        CHECK_FALSE(r.threshold_calibrated);
    }
}

TEST_CASE("unified selfcheck: reserved verification classes skip",
          "[selfcheck][unit]")
{
    lsxcommon::ModelRequest req;
    for (VerificationKind kind :
         {VerificationKind::kMultimodalVlm,
          VerificationKind::kEmbeddingReranker}) {
        FakeReservedModel model(kind);
        const auto r = lsxcommon::RunUnifiedSelfCheck(model, req);
        CHECK(r.kind == kind);
        CHECK(r.status == lsxcommon::SelfCheckStatus::kSkip);
        CHECK_FALSE(r.error.empty());
    }
}

TEST_CASE("verification class is declared by the model and matches the "
          "manifest registry",
          "[selfcheck][unit]")
{
    lsxcommon::EnsureModelRegistry();
    {
        lsxcommon::ModelInitConfig cfg;
        cfg.model_type = "nemotron-3.5-decision-8b";
        cfg.model_path = "/nonexistent";
        auto model = lsxcommon::LsxModelFactory::Create(cfg);
        REQUIRE(model != nullptr);
        CHECK(model->VerificationClass() ==
              VerificationKind::kDecisionScorer);
        // Base structured SelfCheck on a decision model without a golden is a
        // structured SKIP, not the old error stub.
        const auto r = model->SelfCheck(lsxcommon::ModelRequest{});
        CHECK(r.kind == VerificationKind::kDecisionScorer);
        CHECK(r.status == lsxcommon::SelfCheckStatus::kSkip);
    }
    {
        lsxcommon::ModelInitConfig cfg;
        cfg.model_type = "phi-4";
        cfg.model_path = "/nonexistent";
        auto model = lsxcommon::LsxModelFactory::Create(cfg);
        REQUIRE(model != nullptr);
        CHECK(model->VerificationClass() ==
              VerificationKind::kGenerativeLlm);
    }
}

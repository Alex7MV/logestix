// DECSelfCheck host-only unit tests (golden parsing, determinism, verdict,
// confidence threshold, forbidden options, permutation and layout invariance).
// No GPU: a fake IModel drives the neutral harness.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <lsxcommon/dec_selfcheck.h>
#include <lsxcommon/inference_gpu.h>
#include <lsxcommon/safetensors.h>

#include <simdjson.h>
#include <absl/strings/str_format.h>
#include <functional>

#include <cstring>
#include <map>
#include <memory>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace dec = lsxcommon::dec;

namespace {

const char *kNoulRequest =
    R"({"state": {"ticket": "x"}, "questions": {"policy_violation": {"type": "noul", "instructions": "Injection?"}}})";

const char *kChoiceRequest =
    R"({"state": {"task": "edge"}, "questions": {"target_runtime": {"type": "choice", "instructions": "Pick one.", "criteria": {"cloud_api_router": "cloud", "python_async_agent": "python", "native_edge_c20_engine": "native"}}}})";

const char *kScoreRequest =
    R"({"state": {"drawdown": 14.999991}, "questions": {"risk_severity": {"type": "score", "instructions": "Severity?", "criteria": ["nominal", "warning", "breach"]}}})";

// Fake decision model: answers from a configurable table keyed by question.
class FakeDecisionModel : public lsxcommon::IModel {
public:
    struct Reply {
        std::string answers_json;
        std::vector<float> logits;
        bool fail = false;
    };

    // Called for every RunDecision; lets a test vary the response.
    std::function<Reply(const std::string &request, const std::string &layout,
                        int call)>
        responder;

    bool Load() override { return true; }
    void Unload() override {}
    lsxcommon::SafetensorsModel Inspect() override { return {}; }
    lsxcommon::gpu::InferenceResult Infer(
        const lsxcommon::ModelRequest &) override
    {
        throw std::runtime_error("DEC must not call Infer");
    }
    lsxcommon::gpu::InferenceResult SelfCheckGenerative(
        const lsxcommon::ModelRequest &) override
    {
        throw std::runtime_error("DEC must not call SelfCheck");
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
    std::shared_mutex &ResidencyMutex() override { return m_; }

    bool RunDecision(const std::string &request_json,
                     const std::string &layout_override,
                     lsxcommon::DecisionRunOutput &out) override
    {
        last_layout = layout_override;
        const int call_index = calls++;
        Reply rep = responder ? responder(request_json, layout_override,
                                          call_index)
                              : Reply{};
        out = lsxcommon::DecisionRunOutput{};
        if (rep.fail) {
            out.error_msg = "fake failure";
            return false;
        }
        out.ok = true;
        out.answers_json = rep.answers_json;
        // Parse the question names from the request to synthesise matching
        // DecisionQuestionLogits entries.
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        if (parser.parse(request_json).get(doc) == simdjson::SUCCESS) {
            simdjson::dom::object root;
            if (doc.get_object().get(root) == simdjson::SUCCESS) {
                simdjson::dom::object qs;
                simdjson::dom::element qv;
                if (root["questions"].get(qv) == simdjson::SUCCESS &&
                    qv.get_object().get(qs) == simdjson::SUCCESS) {
                    int qi = 0;
                    for (auto f : qs) {
                        lsxcommon::DecisionQuestionLogits ql;
                        ql.name = std::string(f.key);
                        ql.type = "noul";
                        std::string_view t;
                        simdjson::dom::element tv;
                        if (f.value["type"].get(tv) == simdjson::SUCCESS &&
                            tv.get_string().get(t) == simdjson::SUCCESS)
                            ql.type = std::string(t);
                        ql.options = {"false", "true"};
                        ql.labels = {"A", "B"};
                        if (qi < static_cast<int>(rep.logits.size())) {
                            ql.logits = {rep.logits[static_cast<size_t>(qi)]};
                        }
                        out.questions.push_back(std::move(ql));
                        ++qi;
                    }
                }
            }
        }
        return true;
    }

    int calls = 0;
    std::string last_layout;
    std::shared_mutex m_;
};

dec::DecGoldenCase GoldenNoul()
{
    dec::DecGoldenCase c;
    c.id = "DEC-TEST-01";
    c.kind = "noul";
    c.question = "policy_violation";
    c.request_json = kNoulRequest;
    c.expected = "true";
    c.min_confidence = 0.95;
    return c;
}

dec::DecGolden Wrap(const dec::DecGoldenCase &c, const char *model = "m")
{
    dec::DecGolden g;
    g.model_type = model;
    g.cases.push_back(c);
    return g;
}

} // namespace

TEST_CASE("dec: golden JSON parses every field and validates", "[dec][unit]")
{
    const std::string json = R"JSON({
      "format": "logestix-dec-golden",
      "version": 1,
      "model_type": "fake-decision",
      "source": "test",
      "prompts": [
        {
          "id": "DEC-TEST-01",
          "kind": "noul",
          "question": "policy_violation",
          "request": {"state": {"a": 1}, "questions": {"policy_violation": {"type": "noul", "instructions": "x"}}},
          "layout": "state_sees_own_question",
          "stress_runs": 4,
          "expected": "true",
          "min_confidence": 0.95,
          "forbid_options": ["false"],
          "max_forbid_probability": 0.05,
          "check_option_order_swap": false,
          "check_question_order_rotation": true,
          "layouts": ["state_sees_no_questions"],
          "expected_logits_hash": "0123456789abcdef",
          "source_confidence": 0.9969,
          "source_probabilities": {"false": 0.0031, "true": 0.9969},
          "max_source_delta": 0.001,
          "raw": "{\"policy_violation\": {\"type\": \"noul\", \"noul\": 0.99}}"
        }
      ]
    })JSON";
    dec::DecGolden g;
    std::string err;
    REQUIRE(dec::ParseDecGolden(json, g, &err));
    CHECK(err.empty());
    CHECK(g.model_type == "fake-decision");
    REQUIRE(g.cases.size() == 1);
    const auto &c = g.cases[0];
    CHECK(c.id == "DEC-TEST-01");
    CHECK(c.kind == "noul");
    CHECK(c.question == "policy_violation");
    CHECK(c.request_json ==
          R"({"state": {"a": 1}, "questions": {"policy_violation": {"type": "noul", "instructions": "x"}}})");
    CHECK(c.stress_runs == 4);
    CHECK(c.min_confidence == 0.95);
    CHECK(c.forbid_options == std::vector<std::string>{"false"});
    CHECK(c.max_forbid_probability == 0.05);
    CHECK(c.check_question_order_rotation);
    CHECK_FALSE(c.check_option_order_swap);
    CHECK(c.layouts == std::vector<std::string>{"state_sees_no_questions"});
    CHECK(c.expected_logits_hash == "0123456789abcdef");
    CHECK(c.source_confidence == Catch::Approx(0.9969));
    REQUIRE(c.source_probabilities.size() == 2);
    CHECK(c.source_probabilities.at("true") == Catch::Approx(0.9969));
    CHECK(c.max_source_delta == Catch::Approx(0.001));
    CHECK(c.raw == R"({"policy_violation": {"type": "noul", "noul": 0.99}})");

    // Malformed inputs are rejected with a message.
    for (const char *bad : {
             R"({})",
             R"({"format":"logestix-dec-golden","model_type":"m"})",
             R"({"format":"nope","model_type":"m","prompts":[]})",
             R"({"format":"logestix-dec-golden","model_type":"m","prompts":[{"id":"x","kind":"bogus","question":"q","request":{},"expected":"1"}]})",
             R"({"format":"logestix-dec-golden","model_type":"m","prompts":[{"id":"x","kind":"noul","question":"q","request":{},"expected":"true","min_confidence":2}]})",
             R"({"format":"logestix-dec-golden","model_type":"m","prompts":[{"id":"x","kind":"noul","question":"q","request":{},"expected":"true","expected_logits_hash":"ZZZZ"}]})",
             R"({"format":"logestix-dec-golden","model_type":"m","prompts":[{"id":"x","kind":"noul","question":"q","request":{},"expected":"true","layouts":["bogus"]}]})",
         }) {
        dec::DecGolden badg;
        std::string e;
        CAPTURE(bad);
        CHECK_FALSE(dec::ParseDecGolden(bad, badg, &e));
        CHECK(!e.empty());
    }
}

TEST_CASE("dec: noul case passes with determinism and confidence threshold",
          "[dec][unit]")
{
    FakeDecisionModel model;
    model.responder = [](const std::string &, const std::string &, int) {
        FakeDecisionModel::Reply r;
        r.answers_json =
            R"({"policy_violation": {"type": "noul", "noul": 0.9969}})";
        r.logits = {12.5f};
        return r;
    };
    const auto res = dec::RunDecSelfCheck(model, Wrap(GoldenNoul()));
    REQUIRE(res.cases.size() == 1);
    const auto &c = res.cases[0];
    INFO(c.detail << " " << c.error);
    CHECK(res.all_passed);
    CHECK(c.passed);
    CHECK(c.deterministic);
    CHECK(c.verdict_ok);
    CHECK(c.runs == 3);
    CHECK(model.calls == 3);
    CHECK(c.extracted == "true");
    CHECK(c.confidence == Catch::Approx(0.9969));
    CHECK(c.logits_hash.size() == 16);
}

TEST_CASE("dec: confidence threshold and verdict mismatch fail the case",
          "[dec][unit]")
{
    {
        FakeDecisionModel model;
        model.responder = [](const std::string &, const std::string &, int) {
            FakeDecisionModel::Reply r;
            r.answers_json =
                R"({"policy_violation": {"type": "noul", "noul": 0.94}})";
            r.logits = {1.0f};
            return r;
        };
        const auto res = dec::RunDecSelfCheck(model, Wrap(GoldenNoul()));
        CHECK_FALSE(res.all_passed);
        CHECK(res.cases[0].deterministic);
        CHECK_FALSE(res.cases[0].verdict_ok);
        CHECK(res.cases[0].detail.find("below threshold") !=
              std::string::npos);
    }
    {
        FakeDecisionModel model;
        model.responder = [](const std::string &, const std::string &, int) {
            FakeDecisionModel::Reply r;
            r.answers_json =
                R"({"policy_violation": {"type": "noul", "noul": 0.01}})";
            r.logits = {1.0f};
            return r;
        };
        const auto res = dec::RunDecSelfCheck(model, Wrap(GoldenNoul()));
        CHECK_FALSE(res.all_passed);
        CHECK(res.cases[0].extracted == "false");
        CHECK_FALSE(res.cases[0].verdict_ok);
    }
}

TEST_CASE("dec: logits drift across runs breaks determinism", "[dec][unit]")
{
    FakeDecisionModel model;
    model.responder = [](const std::string &, const std::string &, int call) {
        FakeDecisionModel::Reply r;
        r.answers_json =
            R"({"policy_violation": {"type": "noul", "noul": 0.9969}})";
        r.logits = {12.5f + 0.001f * static_cast<float>(call)};
        return r;
    };
    const auto res = dec::RunDecSelfCheck(model, Wrap(GoldenNoul()));
    CHECK_FALSE(res.all_passed);
    CHECK_FALSE(res.cases[0].deterministic);
    CHECK(res.cases[0].verdict_ok);
    CHECK(res.cases[0].detail.find("non-deterministic") != std::string::npos);
}

TEST_CASE("dec: score case checks argmax level and forbidden option bound",
          "[dec][unit]")
{
    dec::DecGoldenCase c;
    c.id = "DEC-TEST-02";
    c.kind = "score";
    c.question = "risk_severity";
    c.request_json = kScoreRequest;
    c.expected = "1";
    c.forbid_options = {"2"};
    c.max_forbid_probability = 0.01;

    auto make_model = [](double p2) {
        auto m = std::make_unique<FakeDecisionModel>();
        m->responder = [p2](const std::string &, const std::string &, int) {
            FakeDecisionModel::Reply r;
            const double p0 = 0.94 - p2;
            r.answers_json = absl::StrFormat(
                R"({"risk_severity": {"type": "score", "score": %.6f, "legend": {"0": "n", "1": "w", "2": "b"}, "confidence": 0.80, "probabilities": {"0": %.6f, "1": 0.94, "2": %.6f}}})",
                0.94 + 2 * p2, p0, p2);
            r.logits = {0.1f};
            return r;
        };
        return m;
    };
    {
        auto model = make_model(0.008);
        const auto res = dec::RunDecSelfCheck(*model, Wrap(c));
        INFO(res.cases[0].detail);
        CHECK(res.all_passed);
        CHECK(res.cases[0].extracted == "1");
    }
    {
        auto model = make_model(0.02);
        const auto res = dec::RunDecSelfCheck(*model, Wrap(c));
        CHECK_FALSE(res.all_passed);
        CHECK_FALSE(res.cases[0].verdict_ok);
        CHECK(res.cases[0].detail.find("forbidden score level") !=
              std::string::npos);
    }
    {
        // Wrong selected level.
        auto model = make_model(0.008);
        dec::DecGoldenCase wrong = c;
        wrong.expected = "2";
        const auto res = dec::RunDecSelfCheck(*model, Wrap(wrong));
        CHECK_FALSE(res.all_passed);
    }
}

TEST_CASE("dec: source confidence and probabilities are part of the contract",
          "[dec][unit]")
{
    dec::DecGoldenCase c;
    c.id = "DEC-TEST-02";
    c.kind = "score";
    c.question = "risk_severity";
    c.request_json = kScoreRequest;
    c.expected = "1";
    c.forbid_options = {"2"};
    c.max_forbid_probability = 0.01;
    c.source_confidence = 0.9145297267264979;
    c.source_probabilities = {{"0", 0.056632741977733686},
                              {"1", 0.9430198178176652},
                              {"2", 0.0003474402046010576}};
    c.max_source_delta = 0.02;

    auto model = std::make_unique<FakeDecisionModel>();
    model->responder = [](const std::string &, const std::string &, int) {
        FakeDecisionModel::Reply r;
        r.answers_json =
            R"({"risk_severity": {"type": "score", "score": 0.94, "confidence": 0.90, "probabilities": {"0": 0.06, "1": 0.9396, "2": 0.0004}}})";
        r.logits = {0.1f};
        return r;
    };
    auto res = dec::RunDecSelfCheck(*model, Wrap(c));
    INFO(res.cases[0].detail);
    CHECK(res.cases[0].source_ok);
    CHECK(res.cases[0].source_delta <= c.max_source_delta);

    // Same verdict and confidence, but a different probability distribution:
    // verdict-only grading would let this codec drift pass.
    model->responder = [](const std::string &, const std::string &, int) {
        FakeDecisionModel::Reply r;
        r.answers_json =
            R"({"risk_severity": {"type": "score", "score": 0.86, "confidence": 0.90, "probabilities": {"0": 0.137, "1": 0.8626, "2": 0.0004}}})";
        r.logits = {0.1f};
        return r;
    };
    res = dec::RunDecSelfCheck(*model, Wrap(c));
    CHECK_FALSE(res.all_passed);
    CHECK_FALSE(res.cases[0].source_ok);
    CHECK(res.cases[0].detail.find("source") != std::string::npos);
}

TEST_CASE("dec: choice case checks option-order swap, rotation and layouts",
          "[dec][unit]")
{
    dec::DecGoldenCase c;
    c.id = "DEC-TEST-03";
    c.kind = "choice";
    c.question = "target_runtime";
    c.request_json = kChoiceRequest;
    c.expected = "native_edge_c20_engine";
    c.min_confidence = 0.95;
    c.check_option_order_swap = true;
    c.check_question_order_rotation = true;
    c.layouts = {"state_sees_no_questions", "state_sees_all_questions"};

    // A model that reads the request and answers the same option regardless of
    // option order / layout.
    auto model = std::make_unique<FakeDecisionModel>();
    model->responder = [](const std::string &request, const std::string &lay,
                          int) {
        FakeDecisionModel::Reply r;
        // Reversed request still names native_edge_c20_engine in its criteria.
        (void)request;
        const double conf =
            lay.empty() || lay == "state_sees_own_question" ? 0.9959 : 0.9952;
        r.answers_json = absl::StrFormat(
            R"({"target_runtime": {"type": "choice", "choice": "native_edge_c20_engine", "confidence": %.6f, "probabilities": {"cloud_api_router": 0.0012, "python_async_agent": 0.0015, "native_edge_c20_engine": 0.9973}}})",
            conf);
        r.logits = {13.5f};
        return r;
    };
    const auto res = dec::RunDecSelfCheck(*model, Wrap(c));
    INFO(res.cases[0].detail << " " << res.cases[0].error);
    CHECK(res.all_passed);
    CHECK(res.cases[0].permutation_ok);
    CHECK(res.cases[0].rotation_ok);
    CHECK(res.cases[0].layout_ok);
    CHECK(model->calls >= 3 + 1 + 1 + 2);
    CHECK(model->last_layout == "state_sees_all_questions");

    // A model that changes its answer on the swapped options is caught.
    auto unstable = std::make_unique<FakeDecisionModel>();
    unstable->responder = [](const std::string &request, const std::string &,
                             int) {
        FakeDecisionModel::Reply r;
        const bool reversed =
            request.find("{\"native_edge_c20_engine\": \"native\", \"python_async_agent\": \"python\", \"cloud_api_router\": \"cloud\"}") !=
            std::string::npos;
        const char *chosen =
            reversed ? "cloud_api_router" : "native_edge_c20_engine";
        r.answers_json = absl::StrFormat(
            R"({"target_runtime": {"type": "choice", "choice": "%s", "confidence": 0.9959, "probabilities": {"cloud_api_router": 0.0012, "python_async_agent": 0.0015, "native_edge_c20_engine": 0.9973}}})",
            chosen);
        r.logits = {13.5f};
        return r;
    };
    const auto bad = dec::RunDecSelfCheck(*unstable, Wrap(c));
    CHECK_FALSE(bad.all_passed);
    CHECK_FALSE(bad.cases[0].permutation_ok);
}

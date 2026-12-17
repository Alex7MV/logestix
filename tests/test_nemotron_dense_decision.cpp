#include <catch2/catch_all.hpp>

#include <lsxcommon/nemotron_dense_constants.h>
#include <lsxcommon/nemotron_dense_convert.h>
#include <lsxcommon/nemotron_dense_decision.h>
#include <lsxcommon/tokenizer_arrows.h>

#include "test_nemotron_dense_fixture.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

using namespace lsxcommon;
using namespace lsxcommon::nemotron_decision;

namespace {

uint64_t HashIds(const std::vector<int32_t> &ids)
{
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int32_t x : ids) {
        for (int shift = 0; shift < 32; shift += 8) {
            h ^= static_cast<uint8_t>((static_cast<uint32_t>(x) >> shift) & 0xff);
            h *= 0x100000001b3ULL;
        }
    }
    return h;
}

std::string HexHash(const std::vector<int32_t> &ids)
{
    static const char *kHex = "0123456789abcdef";
    char buf[17];
    uint64_t h = HashIds(ids);
    for (int i = 0; i < 16; ++i) {
        buf[i] = kHex[(h >> (60 - 4 * i)) & 0xf];
    }
    buf[16] = 0;
    return std::string(buf);
}

struct Fixture {
    std::filesystem::path dir;
    ArrowTokenizerDb tok;
};

Fixture BuildFixture()
{
    namespace fs = std::filesystem;
    auto tmp = fs::temp_directory_path() / "nemotron_decision_prep_test";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    ndtest::WriteCheckpoint(tmp, TOKENIZER_TEST_DATA_DIR
                                     "/synthetic_nemotron_decision_tok.json");
    auto st = ConvertNemotronDecisionModel(tmp.string(), tmp.string());
    INFO("convert: " << st.ToString());
    REQUIRE(st.ok());
    Fixture f;
    f.dir = tmp;
    REQUIRE(LoadTokenizerArrows(tmp.string(), f.tok));
    return f;
}

const char *kRequestJson =
    R"({"state": {"ticket": "The service is down."},)"
    R"("questions": {)"
    R"("team": {"type": "choice", "instructions": "Which team should handle this ticket?",)"
    R"("criteria": {"billing": "Payments and invoices", "operations": "Service outages"}},)"
    R"("urgent": {"type": "noul",)"
    R"("instructions": "Does the ticket need urgent attention?"}}})";

DecisionConfig FixtureConfig()
{
    DecisionConfig cfg;
    std::string err;
    const bool ok =
        ParseDecisionConfigJson(ndtest::DecisionJsonText(true), cfg, err);
    INFO("decision config parse: " << err);
    REQUIRE(ok);
    return cfg;
}

} // namespace

TEST_CASE("nemotron decision JSON helpers mirror Python json.dumps",
          "[nemotron][decision]")
{
    std::string s;
    AppendJsonString("a\"b\\c\n\t\x01", s);
    CHECK(s == "\"a\\\"b\\\\c\\n\\t\\u0001\"");
    s.clear();
    AppendJsonString("héllo — ünïcode", s);
    CHECK(s == "\"héllo — ünïcode\"");
    s.clear();
    AppendJsonDouble(1.0, s);
    CHECK(s == "1.0");
    s.clear();
    AppendJsonDouble(0.5, s);
    CHECK(s == "0.5");
    s.clear();
    AppendJsonDouble(0.4621171572600098, s);
    CHECK(s == "0.4621171572600098");

    DecisionConfig cfg;
    std::string err;
    REQUIRE(ParseDecisionConfigJson(ndtest::DecisionJsonText(true), cfg, err));
    CHECK(cfg.choice_labels.size() == 4);
    CHECK(cfg.score_labels.size() == 4);
    CHECK(cfg.noul_labels == std::vector<std::string>{"A", "B"});
    CHECK(cfg.noul_options == std::vector<std::string>{"false", "true"});
    CHECK(cfg.readout_token_id == 100);
    CHECK(cfg.state_end_token_id == 101);
    CHECK(cfg.default_layout == Layout::kStateSeesOwnQuestion);
    CHECK(cfg.temperature_choice == 1.0);
}

TEST_CASE("nemotron decision request parsing validates the schema",
          "[nemotron][decision]")
{
    const auto cfg = FixtureConfig();
    DecisionRequest req;
    std::string err;
    REQUIRE(ParseDecisionRequestJson(kRequestJson, cfg, req, err));
    REQUIRE(req.questions.size() == 2);
    CHECK(req.state_json == R"({"ticket": "The service is down."})");
    CHECK(req.questions[0].name == "team");
    CHECK(req.questions[0].type == QuestionType::kChoice);
    CHECK(req.questions[0].instructions_json ==
          R"("Which team should handle this ticket?")");
    REQUIRE(req.questions[0].options.size() == 2);
    CHECK(req.questions[0].options[0].code == "A");
    CHECK(req.questions[0].options[0].label == "billing");
    CHECK(req.questions[0].options[0].meaning_json ==
          R"("Payments and invoices")");
    CHECK(req.questions[0].options[1].code == "B");
    CHECK(req.questions[0].options[1].label == "operations");
    CHECK(req.questions[0].labels == std::vector<std::string>{"A", "B"});

    CHECK(req.questions[1].name == "urgent");
    CHECK(req.questions[1].type == QuestionType::kNoul);
    REQUIRE(req.questions[1].options.size() == 2);
    CHECK(req.questions[1].options[0].label == "false");
    CHECK(req.questions[1].options[1].label == "true");
    CHECK(req.questions[1].options[0].meaning_json ==
          R"("No, the condition does not hold.")");
    CHECK(req.questions[1].options[1].meaning_json ==
          R"("Yes, the condition holds.")");

    // Score question: options are zero-based level indices.
    {
        const char *body =
            R"({"state": "s", "questions": {"sev": {"type": "score",)"
            R"("instructions": "How severe?", "criteria": ["Low", "High"]}}})";
        DecisionRequest r2;
        std::string e2;
        REQUIRE(ParseDecisionRequestJson(body, cfg, r2, e2));
        REQUIRE(r2.questions.size() == 1);
        CHECK(r2.questions[0].type == QuestionType::kScore);
        REQUIRE(r2.questions[0].options.size() == 2);
        CHECK(r2.questions[0].options[0].label == "0");
        CHECK(r2.questions[0].options[1].label == "1");
        CHECK(r2.questions[0].options[0].meaning_json == "\"Low\"");
    }

    // Invalid shapes are rejected with a message.
    for (const char *bad : {
             R"({"questions": {"q": {"type": "noul", "instructions": "x"}}})",
             R"({"state": "s", "questions": {}})",
             R"({"state": "s", "questions": {"q": {"type": "bogus", "instructions": "x"}}})",
             R"({"state": "s", "questions": {"q": {"type": "noul"}}})",
             R"({"state": "s", "questions": {"q": {"type": "choice", "instructions": "x", "criteria": {"only": "one"}}}})",
             R"({"state": "s", "questions": {"q": {"type": "noul", "instructions": "x", "extra": 1}}})",
             R"({"state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}, "other": 1})",
             R"({"state": "s", "assets": {"a": 1}, "questions": {"q": {"type": "noul", "instructions": "x"}}})",
         }) {
        DecisionRequest r3;
        std::string e3;
        CAPTURE(bad);
        CHECK_FALSE(ParseDecisionRequestJson(bad, cfg, r3, e3));
        CHECK(!e3.empty());
    }
}

TEST_CASE("nemotron decision prompt ids match the checkpoint tokenizer",
          "[nemotron][decision]")
{
    auto f = BuildFixture();
    const auto cfg = FixtureConfig();
    DecisionRequest req;
    std::string err;
    REQUIRE(ParseDecisionRequestJson(kRequestJson, cfg, req, err));

    // Own-question layout: one read per question.
    std::vector<DecisionPreparedRead> reads;
    REQUIRE(PrepareDecisionReads(f.tok, cfg, req, "", reads, err));
    REQUIRE(reads.size() == 2);
    CHECK(reads[0].layout == Layout::kStateSeesOwnQuestion);
    CHECK(reads[0].state_length == 0);
    CHECK(reads[0].marks == std::vector<int32_t>{486});
    CHECK(HexHash(reads[0].input_ids) == "7da66b6e8729146e");
    CHECK(reads[0].input_ids.front() == 10);
    CHECK(reads[0].input_ids.back() == 100);
    // State separator id 101 appears exactly once, at the state end (263).
    CHECK(reads[0].input_ids[263] == 101);
    REQUIRE(reads[0].candidate_ids.size() == 1);
    CHECK(reads[0].candidate_ids[0] == std::vector<int32_t>{72, 73});
    CHECK(reads[0].question_names == std::vector<std::string>{"team"});
    CHECK(reads[0].question_types ==
          std::vector<QuestionType>{QuestionType::kChoice});

    CHECK(reads[1].marks == std::vector<int32_t>{497});
    CHECK(reads[1].input_ids.back() == 100);
    CHECK(reads[1].input_ids[263] == 101);
    REQUIRE(reads[1].candidate_ids.size() == 1);
    CHECK(reads[1].candidate_ids[0] == std::vector<int32_t>{72, 73});
    CHECK(reads[1].question_names == std::vector<std::string>{"urgent"});
    CHECK(reads[1].question_types ==
          std::vector<QuestionType>{QuestionType::kNoul});

    // Shared layout: one packed read; positions restart per question.
    for (const char *name : {"state_sees_no_questions",
                             "state_sees_all_questions"}) {
        CAPTURE(name);
        std::vector<DecisionPreparedRead> shared;
        REQUIRE(PrepareDecisionReads(f.tok, cfg, req, name, shared, err));
        REQUIRE(shared.size() == 1);
        const auto &r = shared[0];
        CHECK(r.layout == (std::string(name) == "state_sees_no_questions"
                               ? Layout::kStateSeesNoQuestions
                               : Layout::kStateSeesAllQuestions));
        CHECK(r.state_length == 264);
        CHECK(r.marks == std::vector<int32_t>{486, 719});
        CHECK(HexHash(r.input_ids) == "559f63bdfc647b02");
        REQUIRE(r.position_ids.size() == r.input_ids.size());
        // State positions 0..state_length-1.
        for (int i = 0; i < r.state_length; ++i)
            CHECK(r.position_ids[static_cast<size_t>(i)] == i);
        // Each question's positions restart at state_length.
        CHECK(r.position_ids[264] == 264);
        CHECK(r.position_ids[485] == 264 + 221);
        CHECK(r.position_ids[486] == 264);
        CHECK(r.position_ids[718] == 264 + 232);
        REQUIRE(r.candidate_ids.size() == 2);
        CHECK(r.question_names ==
              std::vector<std::string>{"team", "urgent"});
    }

    // No-separator full prompt path.
    {
        DecisionConfig no_sep = cfg;
        no_sep.state_end_token_id = -1;
        std::vector<DecisionPreparedRead> full;
        REQUIRE(PrepareDecisionReads(f.tok, no_sep, req, "", full, err));
        REQUIRE(full.size() == 2);
        CHECK(std::find(full[0].input_ids.begin(), full[0].input_ids.end(),
                        101) == full[0].input_ids.end());
        CHECK(full[0].input_ids.back() == 100);
        CHECK(full[0].marks ==
              std::vector<int32_t>{
                  static_cast<int32_t>(full[0].input_ids.size())});
        // Shared layout requires state_end_token_id.
        std::vector<DecisionPreparedRead> shared;
        CHECK_FALSE(PrepareDecisionReads(f.tok, no_sep, req,
                                         "state_sees_no_questions", shared,
                                         err));
        CHECK(err.find("state_end_token_id") != std::string::npos);
    }

    std::filesystem::remove_all(f.dir);
}

TEST_CASE("nemotron decision sanitises control markers in user text",
          "[nemotron][decision]")
{
    auto f = BuildFixture();
    const auto cfg = FixtureConfig();
    for (const char *bad_state : {
             R"("text with <think> inside")",
             R"("text with <|im_start|> inside")",
         }) {
        std::string body = std::string(R"({"state": )") + bad_state +
                           R"(, "questions": {"q": {"type": "noul", "instructions": "x"}}})";
        DecisionRequest req;
        std::string err;
        REQUIRE(ParseDecisionRequestJson(body, cfg, req, err));
        std::vector<DecisionPreparedRead> reads;
        CHECK_FALSE(PrepareDecisionReads(f.tok, cfg, req, "", reads, err));
        CHECK(err.find("control token") != std::string::npos);
    }
    {
        // state_end_token_id inside the state content is caught by the id scan.
        std::string body =
            R"({"state": "contains <SPECIAL_101>", "questions": {"q": {"type": "noul", "instructions": "x"}}})";
        DecisionRequest req;
        std::string err;
        REQUIRE(ParseDecisionRequestJson(body, cfg, req, err));
        std::vector<DecisionPreparedRead> reads;
        CHECK_FALSE(PrepareDecisionReads(f.tok, cfg, req, "", reads, err));
    }
    std::filesystem::remove_all(f.dir);
}

TEST_CASE("nemotron decision answer decode matches Question.answer",
          "[nemotron][decision]")
{
    DecisionConfig cfg = FixtureConfig();
    {
        DecisionScore s;
        s.options = {"billing", "operations"};
        s.descriptions_json = {R"("Payments and invoices")",
                               R"("Service outages")"};
        s.logits = {1.0, 2.0};
        const std::string ans =
            DecodeDecisionAnswer(QuestionType::kChoice, cfg, s);
        INFO(ans);
        CHECK(ans.find(R"("type": "choice")") != std::string::npos);
        CHECK(ans.find(R"("choice": "operations")") != std::string::npos);
        CHECK(ans.find("0.4621171572600098") != std::string::npos);
        CHECK(ans.find(R"("billing": 0.2689414213699951)") !=
              std::string::npos);
        CHECK(ans.find(R"("operations": 0.7310585786300049)") !=
              std::string::npos);
    }
    {
        DecisionScore s;
        s.options = {"false", "true"};
        s.descriptions_json = {R"("No, the condition does not hold.")",
                               R"("Yes, the condition holds.")"};
        s.logits = {-0.5, 0.25};
        const std::string ans =
            DecodeDecisionAnswer(QuestionType::kNoul, cfg, s);
        INFO(ans);
        CHECK(ans == R"({"type": "noul", "noul": 0.679178699175393})");
    }
    {
        DecisionScore s;
        s.options = {"0", "1", "2"};
        s.descriptions_json = {R"("Low impact")", R"("Degraded service")",
                               R"("Service unavailable")"};
        s.logits = {0.1, 0.2, 0.3};
        const std::string ans =
            DecodeDecisionAnswer(QuestionType::kScore, cfg, s);
        INFO(ans);
        CHECK(ans.find(R"("type": "score")") != std::string::npos);
        CHECK(ans.find(R"("legend": {"0": "Low impact", "1": "Degraded service", "2": "Service unavailable"})") !=
              std::string::npos);
        CHECK(ans.find(R"("score": 1.0665557957551983)") !=
              std::string::npos);
        CHECK(ans.find(R"("confidence": 0.0)") != std::string::npos);
    }
}



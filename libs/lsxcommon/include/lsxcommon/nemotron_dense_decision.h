#pragma once

// Nemotron-3.5-Decision-8B host decision bridge (Model Ingestion Protocol
// stage 4, decision-model form).
//
// A request is `{"state": <JSON value>, "questions": {name: question, ...}}`.
// Each question is rendered with the checkpoint's decision_template.jinja into
// a read that ends in the trained readout token `<SPECIAL_100>`; the hidden
// state at that position is projected through lm_head and the option-label
// logits (decision.json `labels`) are temperature-scaled and softmaxed into an
// answer object. Three attention layouts are supported:
//   * state_sees_own_question  - one fully bidirectional read per question
//   * state_sees_no_questions  - one packed read; state attends itself only,
//                                each question attends state + own block
//   * state_sees_all_questions - one packed read; state attends everything,
//                                each question attends state + own block.
//
// The JSON serialisation mirrors Python json.dumps(..., ensure_ascii=False)
// with its default separators (", " and ": ") because the prompt bytes are part
// of the model contract.

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/tokenizer.h"

namespace lsxcommon {
namespace nemotron_decision {

enum class Layout {
    kStateSeesOwnQuestion = 0,
    kStateSeesNoQuestions = 1,
    kStateSeesAllQuestions = 2,
};

enum class QuestionType { kNoul = 0, kChoice = 1, kScore = 2 };

struct DecisionConfig {
    std::vector<std::string> choice_labels;
    std::vector<std::string> score_labels;
    std::vector<std::string> noul_labels;
    std::vector<std::string> noul_options = {"false", "true"};
    double temperature_choice = 1.0;
    double temperature_score = 1.0;
    double temperature_noul = 1.0;
    int max_candidates_per_read = 1024;
    int max_questions = 512;
    int max_input_tokens = 131072;
    int readout_token_id = 100;
    int state_end_token_id = 101;
    Layout default_layout = Layout::kStateSeesOwnQuestion;
    std::string chat_template;
};

struct DecisionOption {
    std::string code;          // label code text ("A", "B", ...)
    std::string label;         // option key / index ("billing", "0", "false")
    std::string meaning_json;  // JSON value text of the description (or "null")
};

struct DecisionQuestion {
    std::string name;
    QuestionType type = QuestionType::kChoice;
    std::string instructions_json;   // JSON value text
    std::vector<DecisionOption> options;
    std::vector<std::string> labels; // label code strings, same order as options
};

struct DecisionRequest {
    std::string state_json;   // JSON value text of request["state"]
    std::vector<DecisionQuestion> questions;
};

// ── Config / JSON helpers ───────────────────────────────────────────────────

// Parses decision.json into `out`. Validates the label tables are non-empty.
bool ParseDecisionConfigJson(const std::string &json, DecisionConfig &out,
                             std::string &err);

// Parses a request JSON into `req` (validates schema like decision_utils
// _questions: state + questions, 1..max_questions named questions, type in
// {choice, noul, score}, instructions required, criteria shapes).
bool ParseDecisionRequestJson(const std::string &request_json,
                              const DecisionConfig &cfg, DecisionRequest &out,
                              std::string &err);

// Parses "layout" strings; returns false on an unknown spelling.
bool ParseLayoutName(const std::string &name, Layout &out);

// Serialises `s` as a JSON string literal, mirroring Python json.dumps with
// ensure_ascii=False (UTF-8 preserved, ", \\ and control chars escaped).
void AppendJsonString(const std::string &s, std::string &out);

// Serialises a double the way Python repr does (shortest round-trip, with a
// trailing ".0" for integral values).
void AppendJsonDouble(double v, std::string &out);

// ── Preparation ─────────────────────────────────────────────────────────────

// One rendered read ready for the forward pass.
struct DecisionPreparedRead {
    std::vector<int32_t> input_ids;
    std::vector<int32_t> position_ids;
    std::vector<int32_t> marks;   // 1-based positions of readout tokens
    std::vector<std::vector<int32_t>> candidate_ids;  // per question label ids
    std::vector<std::string> question_names;
    std::vector<QuestionType> question_types;
    std::vector<int> option_counts;
    Layout layout = Layout::kStateSeesOwnQuestion;
    int state_length = 0;   // 0 for a state_sees_own_question read
};

// Renders the decision template's literal parts for a question/state content;
// exposed for tests that pin prompt text.
void AppendDecisionPrefix(std::string &out);
void AppendDecisionSuffix(std::string &out);

// Prepares the reads for a request under `layout` (default: cfg.default_layout
// when `layout_override` is empty).
bool PrepareDecisionReads(const ArrowTokenizerDb &tok,
                          const DecisionConfig &cfg,
                          const DecisionRequest &request,
                          const std::string &layout_override,
                          std::vector<DecisionPreparedRead> &out_reads,
                          std::string &err);

// Encodes the literal decision parts with the token bridge (control markers
// resolved to their own ids via the vocab, free text BPE-encoded). Exposed for
// the host framing test.
bool EncodeDecisionText(const ArrowTokenizerDb &tok, const std::string &text,
                        std::vector<int32_t> &out_ids, std::string &err);

// Looks up the label token ids of a question (every label must encode to a
// single vocab token, like transformers' label_token_ids).
bool LabelTokenIds(const ArrowTokenizerDb &tok,
                   const std::vector<std::string> &labels,
                   std::vector<int32_t> &out_ids, std::string &err);

// ── Answer decode ───────────────────────────────────────────────────────────

struct DecisionScore {
    std::vector<std::string> options;        // option keys in order
    std::vector<std::string> descriptions_json;
    std::vector<double> logits;              // untempered option logits
};

// Decodes one question's scores into the answer JSON object text
// (`Question.answer` semantics: temperature -> softmax -> choice/noul/score).
std::string DecodeDecisionAnswer(QuestionType type, DecisionConfig &cfg,
                                 const DecisionScore &score);

} // namespace nemotron_decision
} // namespace lsxcommon

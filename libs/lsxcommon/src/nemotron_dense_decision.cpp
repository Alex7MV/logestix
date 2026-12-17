#include "lsxcommon/nemotron_dense_decision.h"

#include "lsxcommon/nemotron_dense_constants.h"

#include <simdjson.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

namespace lsxcommon {
namespace nemotron_decision {

// ── JSON helpers (Python json.dumps compatible) ─────────────────────────────

void AppendJsonString(const std::string &s, std::string &out)
{
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    out.push_back('"');
}

void AppendJsonDouble(double v, std::string &out)
{
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v);
    std::string s(buf, res.ptr);
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
        s.find('E') == std::string::npos)
        s += ".0";
    out += s;
}

namespace {

bool SerializeElement(simdjson::dom::element v, std::string &out,
                      std::string &err, int depth = 0)
{
    if (depth > 64) {
        err = "JSON nesting too deep";
        return false;
    }
    switch (v.type()) {
    case simdjson::dom::element_type::NULL_VALUE:
        out += "null";
        return true;
    case simdjson::dom::element_type::BOOL: {
        bool b = false;
        if (v.get_bool().get(b) != simdjson::SUCCESS) return false;
        out += b ? "true" : "false";
        return true;
    }
    case simdjson::dom::element_type::INT64: {
        int64_t x = 0;
        if (v.get_int64().get(x) != simdjson::SUCCESS) return false;
        out += std::to_string(x);
        return true;
    }
    case simdjson::dom::element_type::UINT64: {
        uint64_t x = 0;
        if (v.get_uint64().get(x) != simdjson::SUCCESS) return false;
        out += std::to_string(x);
        return true;
    }
    case simdjson::dom::element_type::DOUBLE: {
        double x = 0.0;
        if (v.get_double().get(x) != simdjson::SUCCESS) return false;
        if (!std::isfinite(x)) {
            err = "non-finite number in JSON";
            return false;
        }
        AppendJsonDouble(x, out);
        return true;
    }
    case simdjson::dom::element_type::STRING: {
        std::string_view sv;
        if (v.get_string().get(sv) != simdjson::SUCCESS) return false;
        AppendJsonString(std::string(sv), out);
        return true;
    }
    case simdjson::dom::element_type::ARRAY: {
        simdjson::dom::array a;
        if (v.get_array().get(a) != simdjson::SUCCESS) return false;
        out.push_back('[');
        bool first = true;
        for (auto e : a) {
            if (!first) out += ", ";
            first = false;
            if (!SerializeElement(e, out, err, depth + 1)) return false;
        }
        out.push_back(']');
        return true;
    }
    case simdjson::dom::element_type::OBJECT: {
        simdjson::dom::object o;
        if (v.get_object().get(o) != simdjson::SUCCESS) return false;
        out.push_back('{');
        bool first = true;
        for (auto f : o) {
            if (!first) out += ", ";
            first = false;
            AppendJsonString(std::string(f.key), out);
            out += ": ";
            if (!SerializeElement(f.value, out, err, depth + 1)) return false;
        }
        out.push_back('}');
        return true;
    }
    }
    err = "unsupported JSON element type";
    return false;
}

bool GetStringArray(simdjson::dom::element root, const char *key,
                    std::vector<std::string> &out, bool required,
                    std::string &err)
{
    simdjson::dom::element v;
    const auto e = root[key].get(v);
    if (e != simdjson::SUCCESS) {
        if (required) err = std::string("decision.json: missing ") + key;
        return !required;
    }
    simdjson::dom::array a;
    if (v.get_array().get(a) != simdjson::SUCCESS) {
        err = std::string("decision.json: ") + key + " must be an array";
        return false;
    }
    out.clear();
    for (auto item : a) {
        std::string_view sv;
        if (item.get_string().get(sv) != simdjson::SUCCESS) {
            err = std::string("decision.json: ") + key +
                  " entries must be strings";
            return false;
        }
        std::string s(sv);
        if (std::find(out.begin(), out.end(), s) != out.end()) {
            err = std::string("decision.json: duplicate label in ") + key;
            return false;
        }
        out.push_back(std::move(s));
    }
    if (out.empty()) {
        err = std::string("decision.json: ") + key + " is empty";
        return false;
    }
    return true;
}

bool GetIntOpt(simdjson::dom::element root, const char *key, int dflt,
               int &out)
{
    simdjson::dom::element v;
    if (root[key].get(v) != simdjson::SUCCESS) {
        out = dflt;
        return true;
    }
    if (v.type() == simdjson::dom::element_type::NULL_VALUE) {
        out = -1;
        return true;
    }
    int64_t x;
    if (v.get_int64().get(x) != simdjson::SUCCESS) return false;
    out = static_cast<int>(x);
    return true;
}

bool GetDoubleOpt(simdjson::dom::element root, const char *key, double dflt,
                  double &out)
{
    simdjson::dom::element v;
    if (root[key].get(v) != simdjson::SUCCESS) {
        out = dflt;
        return true;
    }
    if (v.get_double().get(out) == simdjson::SUCCESS) return true;
    int64_t x;
    if (v.get_int64().get(x) != simdjson::SUCCESS) return false;
    out = static_cast<double>(x);
    return true;
}

} // namespace

bool ParseDecisionConfigJson(const std::string &json, DecisionConfig &out,
                             std::string &err)
{
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(json).get(doc) != simdjson::SUCCESS) {
        err = "decision.json parse failed";
        return false;
    }
    simdjson::dom::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) {
        err = "decision.json root is not an object";
        return false;
    }
    simdjson::dom::element labels;
    if (root["labels"].get(labels) != simdjson::SUCCESS) {
        err = "decision.json: missing labels";
        return false;
    }
    if (!GetStringArray(labels, "choice", out.choice_labels, true, err))
        return false;
    if (!GetStringArray(labels, "score", out.score_labels, true, err))
        return false;
    if (!GetStringArray(labels, "noul", out.noul_labels, true, err))
        return false;

    if (simdjson::dom::element no; root["noul_options"].get(no) ==
                                       simdjson::SUCCESS) {
        simdjson::dom::array na;
        if (no.get_array().get(na) != simdjson::SUCCESS) {
            err = "decision.json: noul_options must be an array";
            return false;
        }
        out.noul_options.clear();
        for (auto item : na) {
            std::string_view sv;
            if (item.get_string().get(sv) != simdjson::SUCCESS) {
                err = "decision.json: noul_options entries must be strings";
                return false;
            }
            out.noul_options.emplace_back(sv);
        }
    }
    if (out.noul_options.size() != 2) {
        err = "decision.json: noul_options must list exactly two entries";
        return false;
    }
    {
        auto sorted = out.noul_options;
        std::sort(sorted.begin(), sorted.end());
        if (sorted != std::vector<std::string>{"false", "true"}) {
            err = "decision.json: noul_options must be 'false' then 'true'";
            return false;
        }
    }

    if (simdjson::dom::element temp; root["temperature"].get(temp) ==
                                        simdjson::SUCCESS) {
        if (temp.type() != simdjson::dom::element_type::OBJECT) {
            err = "decision.json: temperature must be an object";
            return false;
        }
        if (!GetDoubleOpt(temp, "choice", out.temperature_choice,
                          out.temperature_choice) ||
            !GetDoubleOpt(temp, "score", out.temperature_score,
                          out.temperature_score) ||
            !GetDoubleOpt(temp, "noul", out.temperature_noul,
                          out.temperature_noul)) {
            err = "decision.json: non-numeric temperature";
            return false;
        }
    }

    if (!GetIntOpt(root, "max_candidates_per_read",
                   out.max_candidates_per_read, out.max_candidates_per_read) ||
        !GetIntOpt(root, "max_questions", out.max_questions,
                   out.max_questions) ||
        !GetIntOpt(root, "max_input_tokens", out.max_input_tokens,
                   out.max_input_tokens) ||
        !GetIntOpt(root, "readout_token_id", out.readout_token_id,
                   out.readout_token_id) ||
        !GetIntOpt(root, "state_end_token_id", out.state_end_token_id,
                   out.state_end_token_id)) {
        err = "decision.json: non-integer numeric field";
        return false;
    }

    if (simdjson::dom::element dv; root["decision_attention_layout"].get(dv) ==
                                       simdjson::SUCCESS) {
        std::string_view sv;
        if (dv.get_string().get(sv) != simdjson::SUCCESS ||
            !ParseLayoutName(std::string(sv), out.default_layout)) {
            err = "decision.json: unknown decision_attention_layout";
            return false;
        }
    }
    return true;
}

bool ParseLayoutName(const std::string &name, Layout &out)
{
    if (name == "state_sees_own_question") {
        out = Layout::kStateSeesOwnQuestion;
        return true;
    }
    if (name == "state_sees_no_questions") {
        out = Layout::kStateSeesNoQuestions;
        return true;
    }
    if (name == "state_sees_all_questions") {
        out = Layout::kStateSeesAllQuestions;
        return true;
    }
    return false;
}

// ── Request parsing ─────────────────────────────────────────────────────────

namespace {

std::string DefaultNoulMeaning(const std::string &option)
{
    if (option == "false") return "\"No, the condition does not hold.\"";
    return "\"Yes, the condition holds.\"";
}

bool ParseOneQuestion(const std::string &name, simdjson::dom::element q,
                      const DecisionConfig &cfg, DecisionQuestion &out,
                      std::string &err)
{
    if (q.type() != simdjson::dom::element_type::OBJECT) {
        err = name + ": question must be an object";
        return false;
    }
    simdjson::dom::object o;
    if (q.get_object().get(o) != simdjson::SUCCESS) return false;
    out = DecisionQuestion{};
    out.name = name;

    std::string_view type_sv, inst_sv;
    simdjson::dom::element type_v, inst_v, crit_v;
    if (o["type"].get(type_v) != simdjson::SUCCESS ||
        type_v.get_string().get(type_sv) != simdjson::SUCCESS) {
        err = name + ": type must be choice, noul, or score";
        return false;
    }
    if (o["instructions"].get(inst_v) != simdjson::SUCCESS) {
        err = name + ": instructions is required";
        return false;
    }
    {
        std::string serr;
        if (!SerializeElement(inst_v, out.instructions_json, serr)) {
            err = name + ": " + serr;
            return false;
        }
    }

    // Reject unknown question fields (decision_utils allows type, instructions,
    // criteria only).
    for (auto f : o) {
        const std::string_view k = f.key;
        if (k != "type" && k != "instructions" && k != "criteria") {
            err = name + ": unsupported question fields";
            return false;
        }
    }

    const bool has_crit = o["criteria"].get(crit_v) == simdjson::SUCCESS &&
                          crit_v.type() != simdjson::dom::element_type::NULL_VALUE;

    const std::vector<std::string> *labels = nullptr;
    if (type_sv == "noul") {
        out.type = QuestionType::kNoul;
        labels = &cfg.noul_labels;
        if (has_crit) {
            if (crit_v.type() != simdjson::dom::element_type::OBJECT) {
                err = name + ": boolean criteria must be an object";
                return false;
            }
            simdjson::dom::object co;
            if (crit_v.get_object().get(co) != simdjson::SUCCESS)
                return false;
            for (auto f : co) {
                const std::string_view k = f.key;
                if (k != "false" && k != "true") {
                    err = name + ": boolean criteria may only contain false "
                                "and true";
                    return false;
                }
            }
        }
        // Options are cfg.noul_options in order (usually false, true).
        for (const auto &opt : cfg.noul_options) {
            DecisionOption d;
            d.label = opt;
            d.code.clear();
            d.meaning_json = DefaultNoulMeaning(opt);
            if (has_crit) {
                simdjson::dom::element mv;
                if (crit_v[std::string_view(opt)].get(mv) ==
                        simdjson::SUCCESS &&
                    mv.type() != simdjson::dom::element_type::NULL_VALUE) {
                    std::string serr;
                    if (!SerializeElement(mv, d.meaning_json, serr)) {
                        err = name + ": " + serr;
                        return false;
                    }
                }
            }
            out.options.push_back(std::move(d));
        }
    } else if (type_sv == "choice") {
        out.type = QuestionType::kChoice;
        labels = &cfg.choice_labels;
        if (!has_crit ||
            crit_v.type() != simdjson::dom::element_type::OBJECT) {
            err = name + ": criteria must contain at least two named choices";
            return false;
        }
        simdjson::dom::object co;
        if (crit_v.get_object().get(co) != simdjson::SUCCESS) return false;
        for (auto f : co) {
            const std::string_view k = f.key;
            if (k.empty()) {
                err = name + ": criteria keys must be non-empty strings";
                return false;
            }
            DecisionOption d;
            d.label = std::string(k);
            std::string serr;
            if (!SerializeElement(f.value, d.meaning_json, serr)) {
                err = name + ": " + serr;
                return false;
            }
            out.options.push_back(std::move(d));
        }
        if (out.options.size() < 2) {
            err = name + ": criteria must contain at least two named choices";
            return false;
        }
    } else if (type_sv == "score") {
        out.type = QuestionType::kScore;
        labels = &cfg.score_labels;
        if (!has_crit ||
            crit_v.type() != simdjson::dom::element_type::ARRAY) {
            err = name + ": criteria must contain at least two ordered levels";
            return false;
        }
        simdjson::dom::array ca;
        if (crit_v.get_array().get(ca) != simdjson::SUCCESS) return false;
        int idx = 0;
        for (auto lvl : ca) {
            DecisionOption d;
            d.label = std::to_string(idx++);
            std::string serr;
            if (!SerializeElement(lvl, d.meaning_json, serr)) {
                err = name + ": " + serr;
                return false;
            }
            out.options.push_back(std::move(d));
        }
        if (out.options.size() < 2) {
            err = name + ": criteria must contain at least two ordered levels";
            return false;
        }
    } else {
        err = name + ": type must be choice, noul, or score";
        return false;
    }

    if (out.options.size() > labels->size()) {
        err = name + ": at most " + std::to_string(labels->size()) +
              " options are supported";
        return false;
    }
    out.labels.assign(labels->begin(),
                      labels->begin() + static_cast<long>(out.options.size()));
    for (size_t i = 0; i < out.options.size(); ++i)
        out.options[i].code = out.labels[i];
    return true;
}

} // namespace

bool ParseDecisionRequestJson(const std::string &request_json,
                              const DecisionConfig &cfg, DecisionRequest &out,
                              std::string &err)
{
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(request_json).get(doc) != simdjson::SUCCESS) {
        err = "decision request is not valid JSON";
        return false;
    }
    if (doc.type() != simdjson::dom::element_type::OBJECT) {
        err = "a decision request must contain state and questions";
        return false;
    }
    simdjson::dom::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) return false;

    simdjson::dom::element state_v, questions_v, assets_v;
    if (root["state"].get(state_v) != simdjson::SUCCESS ||
        root["questions"].get(questions_v) != simdjson::SUCCESS) {
        err = "a decision request must contain state and questions";
        return false;
    }
    for (auto f : root) {
        const std::string_view k = f.key;
        if (k != "state" && k != "questions" && k != "assets") {
            err = "unsupported request fields";
            return false;
        }
    }
    if (root["assets"].get(assets_v) == simdjson::SUCCESS) {
        if (assets_v.type() != simdjson::dom::element_type::OBJECT) {
            err = "assets must be an empty object";
            return false;
        }
        simdjson::dom::object ao;
        if (assets_v.get_object().get(ao) != simdjson::SUCCESS) return false;
        bool empty = true;
        for (auto f : ao) {
            (void)f;
            empty = false;
            break;
        }
        if (!empty) {
            err = "assets must be an empty object; this checkpoint accepts "
                  "text decisions";
            return false;
        }
    }

    out = DecisionRequest{};
    {
        std::string serr;
        if (!SerializeElement(state_v, out.state_json, serr)) {
            err = std::string("state: ") + serr;
            return false;
        }
    }

    if (questions_v.type() != simdjson::dom::element_type::OBJECT) {
        err = "questions must contain 1-" +
              std::to_string(cfg.max_questions) + " named questions";
        return false;
    }
    simdjson::dom::object qo;
    if (questions_v.get_object().get(qo) != simdjson::SUCCESS) return false;
    int count = 0;
    for (auto f : qo) {
        ++count;
        if (count > cfg.max_questions) {
            err = "questions must contain 1-" +
                  std::to_string(cfg.max_questions) + " named questions";
            return false;
        }
        const std::string name(f.key);
        if (name.empty()) {
            err = "each question needs a nonempty string name";
            return false;
        }
        DecisionQuestion dq;
        if (!ParseOneQuestion(name, f.value, cfg, dq, err)) return false;
        out.questions.push_back(std::move(dq));
    }
    if (count < 1) {
        err = "questions must contain 1-" +
              std::to_string(cfg.max_questions) + " named questions";
        return false;
    }
    return true;
}

// ── Template rendering / preparation ────────────────────────────────────────

void AppendDecisionPrefix(std::string &out)
{
    out += "<|im_start|>";
    out += frozen::kSystemText;
    out += "<|im_end|>\n<|im_start|>user\n";
}

void AppendDecisionSuffix(std::string &out)
{
    out += "<|im_end|>\n<|im_start|>";
    out += frozen::kAssistantText;
    out += "<think></think><SPECIAL_100>";
}

namespace {

// The control markers the decision template writes itself. They are injected
// as their own vocab ids (arrow_tokenizer_lookup) and only the free text
// between them is BPE-encoded -- the tokenizer is pure BPE and does not resolve
// added tokens, and a marker glued to adjacent punctuation would otherwise be
// split into bytes.
const char *const kDecisionMarkers[] = {"<|im_start|>", "<|im_end|>",
                                        "<think>", "</think>",
                                        "<SPECIAL_100>"};

bool AppendEncodedFreeText(const ArrowTokenizerDb &tok,
                           std::string_view text, std::vector<int32_t> &out_ids,
                           std::string &err)
{
    if (text.empty()) return true;
    size_t cap = text.size() + 64;
    std::vector<int32_t> buf(cap);
    for (int attempt = 0; attempt < 8; ++attempt) {
        size_t n = buf.size();
        const int32_t rc =
            arrow_tokenizer_encode(tok, text.data(), text.size(), buf.data(),
                                   &n);
        if (rc == -2) {
            buf.resize(n + 16);
            continue;
        }
        if (rc < 0) {
            err = rc == -3 ? "tokenizer: word exceeds kMaxWordBytes"
                           : "tokenizer encode failed";
            return false;
        }
        out_ids.insert(out_ids.end(), buf.begin(), buf.begin() + n);
        return true;
    }
    err = "tokenizer encode capacity retry exhausted";
    return false;
}

} // namespace

bool EncodeDecisionText(const ArrowTokenizerDb &tok, const std::string &text,
                        std::vector<int32_t> &out_ids, std::string &err)
{
    out_ids.clear();
    if (!tok.valid()) {
        err = "tokenizer db is not valid";
        return false;
    }
    size_t i = 0;
    size_t run = 0;
    auto flush = [&](size_t end) -> bool {
        if (end > run &&
            !AppendEncodedFreeText(
                tok, std::string_view(text).substr(run, end - run), out_ids,
                err))
            return false;
        return true;
    };
    while (i < text.size()) {
        bool matched = false;
        for (const char *m : kDecisionMarkers) {
            const size_t n = std::strlen(m);
            if (text.compare(i, n, m) == 0) {
                if (!flush(i)) return false;
                const int32_t id = arrow_tokenizer_lookup(tok, m, n);
                if (id < 0) {
                    err = std::string("tokenizer has no marker ") + m;
                    return false;
                }
                out_ids.push_back(id);
                i += n;
                run = i;
                matched = true;
                break;
            }
        }
        if (!matched) ++i;
    }
    return flush(text.size());
}

bool LabelTokenIds(const ArrowTokenizerDb &tok,
                   const std::vector<std::string> &labels,
                   std::vector<int32_t> &out_ids, std::string &err)
{
    out_ids.clear();
    for (const auto &label : labels) {
        std::vector<int32_t> ids;
        if (!EncodeDecisionText(tok, label, ids, err)) return false;
        if (ids.size() != 1) {
            err = "label '" + label +
                  "' is not a single token for this model";
            return false;
        }
        if (std::find(out_ids.begin(), out_ids.end(), ids[0]) !=
            out_ids.end()) {
            err = "labels are not distinct single tokens";
            return false;
        }
        out_ids.push_back(ids[0]);
    }
    return true;
}

namespace {

// Control markers the decision template writes itself. The reference tokenizer
// marks them inside user text and raises when plain-text encoding reproduces
// their id; this tokenizer's vocab contains them as single tokens, so any
// occurrence in user text is a hard error (never silently reinterpreted).
bool ContainsControlMarker(const std::string &text)
{
    static const char *kMarkers[] = {"<|im_start|>", "<|im_end|>", "<think>",
                                     "</think>", "<SPECIAL_100>",
                                     "<SPECIAL_101>"};
    for (const char *m : kMarkers)
        if (text.find(m) != std::string::npos) return true;
    return false;
}

std::string QuestionFieldsJson(const DecisionQuestion &q)
{
    std::string s;
    s += "\"question\": ";
    s += q.instructions_json;
    s += ", \"options\": [";
    for (size_t i = 0; i < q.options.size(); ++i) {
        if (i) s += ", ";
        s += "{\"code\": ";
        AppendJsonString(q.options[i].code, s);
        s += ", \"label\": ";
        AppendJsonString(q.options[i].label, s);
        s += ", \"meaning\": ";
        s += q.options[i].meaning_json;
        s += "}";
    }
    s += "]}";
    return s;
}

} // namespace

bool PrepareDecisionReads(const ArrowTokenizerDb &tok,
                          const DecisionConfig &cfg,
                          const DecisionRequest &request,
                          const std::string &layout_override,
                          std::vector<DecisionPreparedRead> &out_reads,
                          std::string &err)
{
    out_reads.clear();
    Layout layout = cfg.default_layout;
    if (!layout_override.empty() &&
        !ParseLayoutName(layout_override, layout)) {
        err = "decision_attention_layout must be state_sees_own_question, "
              "state_sees_no_questions, or state_sees_all_questions";
        return false;
    }
    const bool shared = layout != Layout::kStateSeesOwnQuestion;
    const int readout = cfg.readout_token_id;
    const int separator = cfg.state_end_token_id;

    if (ContainsControlMarker(request.state_json)) {
        err = "state text contains a control token that cannot be sanitized";
        return false;
    }
    for (const auto &q : request.questions) {
        if (ContainsControlMarker(q.instructions_json)) {
            err = "instructions contain a control token that cannot be "
                  "sanitized";
            return false;
        }
        for (const auto &o : q.options) {
            if (ContainsControlMarker(o.label) ||
                ContainsControlMarker(o.meaning_json) ||
                ContainsControlMarker(o.code)) {
                err = "option text contains a control token that cannot be "
                      "sanitized";
                return false;
            }
        }
    }

    std::vector<int32_t> state_ids;
    if (separator >= 0) {
        std::string state_content = "{\"state\": ";
        state_content += request.state_json;
        std::string text;
        AppendDecisionPrefix(text);
        text += state_content;
        if (!EncodeDecisionText(tok, text, state_ids, err)) return false;
        if (std::find(state_ids.begin(), state_ids.end(), separator) !=
                state_ids.end() ||
            std::find(state_ids.begin(), state_ids.end(), readout) !=
                state_ids.end()) {
            err = "The rendered state already contains a reserved mask or "
                  "state_end_token_id";
            return false;
        }
        state_ids.push_back(separator);
    } else if (shared) {
        err = "shared attention layouts require state_end_token_id in "
              "decision.json";
        return false;
    }

    struct RenderedQuestion {
        std::vector<int32_t> ids;
        std::vector<int32_t> candidates;
        size_t length = 0;
    };
    std::vector<RenderedQuestion> rendered;
    rendered.reserve(request.questions.size());

    const int limit = cfg.max_input_tokens;
    for (const auto &q : request.questions) {
        std::vector<int32_t> ids;
        if (separator >= 0) {
            std::string content = ", " + QuestionFieldsJson(q);
            std::string text = content;
            AppendDecisionSuffix(text);
            if (!EncodeDecisionText(tok, text, ids, err)) return false;
            if (std::find(ids.begin(), ids.end(), separator) != ids.end()) {
                err = "The state separator must occur exactly once in the "
                      "rendered prompt";
                return false;
            }
        } else {
            std::string text;
            AppendDecisionPrefix(text);
            text += "{\"state\": ";
            text += request.state_json;
            text += ", ";
            text += QuestionFieldsJson(q);
            AppendDecisionSuffix(text);
            if (!EncodeDecisionText(tok, text, ids, err)) return false;
        }
        if (ids.empty() || ids.back() != readout ||
            std::count(ids.begin(), ids.end(), readout) != 1) {
            err = "The decision template must produce exactly one trailing "
                  "trained mask";
            return false;
        }
        std::vector<int32_t> candidates;
        if (!LabelTokenIds(tok, q.labels, candidates, err)) return false;
        const size_t length = state_ids.size() + ids.size();
        if (length > static_cast<size_t>(limit)) {
            err = q.name + ": " + std::to_string(length) +
                  " tokens exceed max_input_tokens=" +
                  std::to_string(limit) + "; input is not truncated";
            return false;
        }
        rendered.push_back({std::move(ids), std::move(candidates), length});
    }

    if (shared) {
        DecisionPreparedRead read;
        read.layout = layout;
        read.state_length = static_cast<int>(state_ids.size());
        read.input_ids = state_ids;
        read.position_ids.resize(state_ids.size());
        for (int i = 0; i < read.state_length; ++i) read.position_ids[i] = i;
        size_t total_candidates = 0;
        for (size_t qi = 0; qi < request.questions.size(); ++qi) {
            const auto &rq = rendered[qi];
            const int start =
                static_cast<int>(read.position_ids.size());
            for (int32_t id : rq.ids) read.input_ids.push_back(id);
            for (size_t i = 0; i < rq.ids.size(); ++i)
                read.position_ids.push_back(static_cast<int32_t>(
                    read.state_length + static_cast<int>(i)));
            read.marks.push_back(static_cast<int32_t>(read.input_ids.size()));
            read.candidate_ids.push_back(rq.candidates);
            read.question_names.push_back(request.questions[qi].name);
            read.question_types.push_back(request.questions[qi].type);
            read.option_counts.push_back(
                static_cast<int>(request.questions[qi].options.size()));
            total_candidates += rq.candidates.size();
            (void)start;
        }
        if (read.input_ids.size() > static_cast<size_t>(limit)) {
            err = "packed decision read exceeds the configured input limit";
            return false;
        }
        if (total_candidates >
            static_cast<size_t>(cfg.max_candidates_per_read)) {
            err = "request exceeds max_candidates_per_read";
            return false;
        }
        out_reads.push_back(std::move(read));
        return true;
    }

    for (size_t qi = 0; qi < request.questions.size(); ++qi) {
        const auto &rq = rendered[qi];
        DecisionPreparedRead read;
        read.layout = Layout::kStateSeesOwnQuestion;
        read.state_length = 0;
        read.input_ids = state_ids;
        read.input_ids.insert(read.input_ids.end(), rq.ids.begin(),
                              rq.ids.end());
        read.position_ids.resize(read.input_ids.size());
        for (size_t i = 0; i < read.position_ids.size(); ++i)
            read.position_ids[i] = static_cast<int32_t>(i);
        read.marks.push_back(static_cast<int32_t>(read.input_ids.size()));
        if (rq.candidates.size() >
            static_cast<size_t>(cfg.max_candidates_per_read)) {
            err = "A question exceeds max_candidates_per_read";
            return false;
        }
        read.candidate_ids.push_back(rq.candidates);
        read.question_names.push_back(request.questions[qi].name);
        read.question_types.push_back(request.questions[qi].type);
        read.option_counts.push_back(
            static_cast<int>(request.questions[qi].options.size()));
        out_reads.push_back(std::move(read));
    }
    return true;
}

// ── Answer decode ───────────────────────────────────────────────────────────

namespace {

void AppendProbMap(const std::vector<std::string> &options,
                   const std::vector<double> &probs, std::string &out)
{
    out.push_back('{');
    for (size_t i = 0; i < options.size(); ++i) {
        if (i) out += ", ";
        AppendJsonString(options[i], out);
        out += ": ";
        AppendJsonDouble(probs[i], out);
    }
    out.push_back('}');
}

} // namespace

std::string DecodeDecisionAnswer(QuestionType type, DecisionConfig &cfg,
                                 const DecisionScore &score)
{
    const size_t n = score.logits.size();
    const double temperature =
        type == QuestionType::kNoul
            ? cfg.temperature_noul
            : (type == QuestionType::kChoice ? cfg.temperature_choice
                                             : cfg.temperature_score);
    std::vector<double> probs(n, 0.0);
    if (n > 0 && temperature > 0.0) {
        double m = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; ++i) {
            const double x = score.logits[i] / temperature;
            if (x > m) m = x;
        }
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double x = score.logits[i] / temperature;
            probs[i] = std::exp(x - m);
            sum += probs[i];
        }
        if (sum > 0.0)
            for (size_t i = 0; i < n; ++i) probs[i] /= sum;
    }

    std::string out;
    if (type == QuestionType::kNoul) {
        // noul_options = {"false", "true"}; answer reports P(true).
        size_t true_idx = 1;
        for (size_t i = 0; i < score.options.size(); ++i)
            if (score.options[i] == "true") true_idx = i;
        const double p_true = true_idx < n ? probs[true_idx] : 0.0;
        out += "{\"type\": \"noul\", \"noul\": ";
        AppendJsonDouble(p_true, out);
        out += "}";
        return out;
    }

    size_t best = 0;
    for (size_t i = 1; i < n; ++i)
        if (probs[i] > probs[best]) best = i;

    if (type == QuestionType::kChoice) {
        double confidence = 1.0;
        if (n > 1) {
            const double p_best = probs[best];
            const double uniform = 1.0 / static_cast<double>(n);
            confidence =
                std::max(0.0, (p_best - uniform) / (1.0 - uniform));
        }
        out += "{\"type\": \"choice\", \"choice\": ";
        const std::string choice =
            best < score.options.size() ? score.options[best] : std::string();
        AppendJsonString(choice, out);
        out += ", \"confidence\": ";
        AppendJsonDouble(confidence, out);
        out += ", \"probabilities\": ";
        AppendProbMap(score.options, probs, out);
        out += "}";
        return out;
    }

    // score question
    double distance = 0.0;
    for (size_t i = 0; i < n; ++i)
        distance += probs[i] * std::fabs(static_cast<double>(i) -
                                         static_cast<double>(best));
    const double mid = static_cast<double>(n > 0 ? n - 1 : 0) / 2.0;
    double uniform_distance = 0.0;
    for (size_t i = 0; i < n; ++i)
        uniform_distance += std::fabs(static_cast<double>(i) - mid);
    if (n > 0) uniform_distance /= static_cast<double>(n);
    const double confidence =
        n > 1 && uniform_distance > 0.0
            ? std::max(0.0, 1.0 - distance / uniform_distance)
            : 1.0;
    double expected = 0.0;
    for (size_t i = 0; i < n; ++i)
        expected += static_cast<double>(i) * probs[i];

    out += "{\"type\": \"score\", \"score\": ";
    AppendJsonDouble(expected, out);
    out += ", \"legend\": {";
    for (size_t i = 0; i < score.options.size(); ++i) {
        if (i) out += ", ";
        AppendJsonString(score.options[i], out);
        out += ": ";
        const std::string &desc = i < score.descriptions_json.size()
                                      ? score.descriptions_json[i]
                                      : std::string("null");
        out += desc;
    }
    out += "}, \"confidence\": ";
    AppendJsonDouble(confidence, out);
    out += ", \"probabilities\": ";
    AppendProbMap(score.options, probs, out);
    out += "}";
    return out;
}

} // namespace nemotron_decision
} // namespace lsxcommon

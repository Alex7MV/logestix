#include "lsxcommon/dec_selfcheck.h"

#include <simdjson.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <absl/strings/str_format.h>

#include "lsxcommon/log.h"
#include "lsxcommon/selfcheck_common.h"

namespace lsxcommon {
namespace dec {
namespace {

using lsxcommon::selfcheck::EscapeForLog;

// ── Python-compatible JSON serialisation (default separators) ──────────────
// The request bytes are part of the decision prompt contract: Python
// json.dumps(..., ensure_ascii=False) emits ", " / ": " separators and keeps a
// ".0" on integral floats. The golden's `request` object is re-serialised with
// this writer so the replayed prompt equals the captured one.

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

bool WriteValue(simdjson::dom::element v, std::string &out, std::string &err,
                int depth = 0)
{
    if (depth > 64) {
        err = "JSON nesting too deep";
        return false;
    }
    using simdjson::dom::element_type;
    switch (v.type()) {
    case element_type::NULL_VALUE:
        out += "null";
        return true;
    case element_type::BOOL: {
        bool b = false;
        if (v.get_bool().get(b) != simdjson::SUCCESS) return false;
        out += b ? "true" : "false";
        return true;
    }
    case element_type::INT64: {
        int64_t x = 0;
        if (v.get_int64().get(x) != simdjson::SUCCESS) return false;
        out += std::to_string(x);
        return true;
    }
    case element_type::UINT64: {
        uint64_t x = 0;
        if (v.get_uint64().get(x) != simdjson::SUCCESS) return false;
        out += std::to_string(x);
        return true;
    }
    case element_type::DOUBLE: {
        double x = 0.0;
        if (v.get_double().get(x) != simdjson::SUCCESS) return false;
        if (!std::isfinite(x)) {
            err = "non-finite number in JSON";
            return false;
        }
        AppendJsonDouble(x, out);
        return true;
    }
    case element_type::STRING: {
        std::string_view sv;
        if (v.get_string().get(sv) != simdjson::SUCCESS) return false;
        AppendJsonString(std::string(sv), out);
        return true;
    }
    case element_type::ARRAY: {
        simdjson::dom::array a;
        if (v.get_array().get(a) != simdjson::SUCCESS) return false;
        out.push_back('[');
        bool first = true;
        for (auto e : a) {
            if (!first) out += ", ";
            first = false;
            if (!WriteValue(e, out, err, depth + 1)) return false;
        }
        out.push_back(']');
        return true;
    }
    case element_type::OBJECT: {
        simdjson::dom::object o;
        if (v.get_object().get(o) != simdjson::SUCCESS) return false;
        out.push_back('{');
        bool first = true;
        for (auto f : o) {
            if (!first) out += ", ";
            first = false;
            AppendJsonString(std::string(f.key), out);
            out += ": ";
            if (!WriteValue(f.value, out, err, depth + 1)) return false;
        }
        out.push_back('}');
        return true;
    }
    }
    err = "unsupported JSON element type";
    return false;
}

struct RequestMutation {
    bool reverse_choice_criteria = false;
    bool rotate_questions = false;
    std::string target_question;
    std::string target_kind;
};

bool WriteCriteriaObject(simdjson::dom::element e, std::string &out,
                         std::string &err, bool reverse, int depth)
{
    simdjson::dom::object o;
    if (e.get_object().get(o) != simdjson::SUCCESS) {
        err = "criteria is not an object";
        return false;
    }
    std::vector<std::pair<std::string, simdjson::dom::element>> kv;
    for (auto f : o) kv.emplace_back(std::string(f.key), f.value);
    if (reverse) std::reverse(kv.begin(), kv.end());
    out.push_back('{');
    for (size_t i = 0; i < kv.size(); ++i) {
        if (i) out += ", ";
        AppendJsonString(kv[i].first, out);
        out += ": ";
        if (!WriteValue(kv[i].second, out, err, depth + 1)) return false;
    }
    out.push_back('}');
    return true;
}

bool WriteQuestionObject(simdjson::dom::element e, const std::string &qname,
                         const RequestMutation &mut, std::string &out,
                         std::string &err, int depth)
{
    simdjson::dom::object o;
    if (e.get_object().get(o) != simdjson::SUCCESS) {
        err = "question is not an object";
        return false;
    }
    const bool reverse = mut.reverse_choice_criteria &&
                         qname == mut.target_question &&
                         (mut.target_kind.empty() ||
                          mut.target_kind == "choice");
    out.push_back('{');
    bool first = true;
    for (auto f : o) {
        if (!first) out += ", ";
        first = false;
        const std::string key(f.key);
        AppendJsonString(key, out);
        out += ": ";
        if (reverse && key == "criteria") {
            if (!WriteCriteriaObject(f.value, out, err, true, depth + 1))
                return false;
        } else if (!WriteValue(f.value, out, err, depth + 1)) {
            return false;
        }
    }
    out.push_back('}');
    return true;
}

bool WriteQuestionsObject(simdjson::dom::element e, const RequestMutation &mut,
                          std::string &out, std::string &err, int depth)
{
    simdjson::dom::object o;
    if (e.get_object().get(o) != simdjson::SUCCESS) {
        err = "questions is not an object";
        return false;
    }
    std::vector<std::pair<std::string, simdjson::dom::element>> kv;
    for (auto f : o) kv.emplace_back(std::string(f.key), f.value);
    if (mut.rotate_questions && kv.size() > 1)
        std::rotate(kv.begin(), kv.begin() + 1, kv.end());
    out.push_back('{');
    for (size_t i = 0; i < kv.size(); ++i) {
        if (i) out += ", ";
        AppendJsonString(kv[i].first, out);
        out += ": ";
        if (!WriteQuestionObject(kv[i].second, kv[i].first, mut, out, err,
                                 depth + 1))
            return false;
    }
    out.push_back('}');
    return true;
}

bool WriteRequestJson(simdjson::dom::element root,
                      const RequestMutation &mut, std::string &out,
                      std::string &err)
{
    simdjson::dom::object o;
    if (root.get_object().get(o) != simdjson::SUCCESS) {
        err = "request is not an object";
        return false;
    }
    out.push_back('{');
    bool first = true;
    for (auto f : o) {
        if (!first) out += ", ";
        first = false;
        const std::string key(f.key);
        AppendJsonString(key, out);
        out += ": ";
        if (key == "questions") {
            if (!WriteQuestionsObject(f.value, mut, out, err, 1)) return false;
        } else if (!WriteValue(f.value, out, err, 1)) {
            return false;
        }
    }
    out.push_back('}');
    return true;
}

// ── Golden parsing ──────────────────────────────────────────────────────────

bool GetStrings(simdjson::dom::element o, const char *key,
                std::vector<std::string> &out, bool required,
                std::string &err)
{
    simdjson::dom::element v;
    if (o[key].get(v) != simdjson::SUCCESS) {
        if (required) err = std::string("missing ") + key;
        return !required;
    }
    simdjson::dom::array a;
    if (v.get_array().get(a) != simdjson::SUCCESS) {
        err = std::string(key) + " must be an array";
        return false;
    }
    for (auto item : a) {
        std::string_view sv;
        if (item.get_string().get(sv) != simdjson::SUCCESS) {
            err = std::string(key) + " entries must be strings";
            return false;
        }
        out.emplace_back(sv);
    }
    return true;
}

bool ValidLayout(const std::string &name)
{
    return name == "state_sees_own_question" ||
           name == "state_sees_no_questions" ||
           name == "state_sees_all_questions";
}

bool ValidHash(const std::string &s)
{
    if (s.size() != 16) return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

uint64_t HashFloatBits(const std::vector<float> &v)
{
    uint64_t h = 0xcbf29ce484222325ULL;
    for (float f : v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        for (int shift = 0; shift < 32; shift += 8) {
            h ^= static_cast<uint8_t>((bits >> shift) & 0xff);
            h *= 0x100000001b3ULL;
        }
    }
    return h;
}

std::string HexHash(uint64_t h)
{
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx",
                  static_cast<unsigned long long>(h));
    return std::string(buf);
}

// ── Answers parsing / evaluation ────────────────────────────────────────────

struct AnswerView {
    bool has_noul = false;
    double noul = 0.0;
    std::string choice;
    bool has_choice = false;
    bool has_confidence = false;
    double confidence = 0.0;
    bool has_score = false;
    double score = 0.0;
    std::map<std::string, double> probs;
};

bool ParseAnswerView(const std::string &answers_json,
                     const std::string &question, AnswerView &out,
                     std::string &err)
{
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(answers_json).get(doc) != simdjson::SUCCESS) {
        err = "answers JSON parse failed";
        return false;
    }
    simdjson::dom::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) {
        err = "answers root is not an object";
        return false;
    }
    simdjson::dom::element qv;
    if (root[std::string_view(question)].get(qv) != simdjson::SUCCESS) {
        err = "answers missing question '" + question + "'";
        return false;
    }
    simdjson::dom::object qo;
    if (qv.get_object().get(qo) != simdjson::SUCCESS) {
        err = "answer for '" + question + "' is not an object";
        return false;
    }
    for (auto f : qo) {
        const std::string key(f.key);
        if (key == "noul") {
            if (f.value.get_double().get(out.noul) == simdjson::SUCCESS) {
                out.has_noul = true;
            } else {
                int64_t iv = 0;
                if (f.value.get_int64().get(iv) == simdjson::SUCCESS) {
                    out.noul = static_cast<double>(iv);
                    out.has_noul = true;
                }
            }
        } else if (key == "choice") {
            std::string_view sv;
            if (f.value.get_string().get(sv) == simdjson::SUCCESS) {
                out.choice = std::string(sv);
                out.has_choice = true;
            }
        } else if (key == "confidence") {
            if (f.value.get_double().get(out.confidence) ==
                simdjson::SUCCESS) {
                out.has_confidence = true;
            } else if (int64_t iv = 0;
                       f.value.get_int64().get(iv) == simdjson::SUCCESS) {
                out.confidence = static_cast<double>(iv);
                out.has_confidence = true;
            }
        } else if (key == "score") {
            if (f.value.get_double().get(out.score) == simdjson::SUCCESS) {
                out.has_score = true;
            } else if (int64_t iv = 0;
                       f.value.get_int64().get(iv) == simdjson::SUCCESS) {
                out.score = static_cast<double>(iv);
                out.has_score = true;
            }
        } else if (key == "probabilities") {
            simdjson::dom::object po;
            if (f.value.get_object().get(po) != simdjson::SUCCESS) {
                err = "probabilities is not an object";
                return false;
            }
            for (auto pf : po) {
                double dv = 0.0;
                if (pf.value.get_double().get(dv) == simdjson::SUCCESS) {
                    out.probs[std::string(pf.key)] = dv;
                } else if (int64_t iv = 0;
                           pf.value.get_int64().get(iv) == simdjson::SUCCESS) {
                    out.probs[std::string(pf.key)] = static_cast<double>(iv);
                }
            }
        }
    }
    return true;
}

// Extracts the canonical verdict, confidence and checks the golden contract.
bool EvaluateVerdict(const DecGoldenCase &c, const AnswerView &v,
                     std::string &extracted, double &confidence,
                     std::string &why)
{
    if (c.kind == "noul") {
        if (!v.has_noul) {
            why = "answer has no noul probability";
            return false;
        }
        extracted = v.noul >= 0.5 ? "true" : "false";
        confidence = c.expected == "true" ? v.noul : 1.0 - v.noul;
        if (extracted != c.expected) {
            why = "noul verdict '" + extracted + "' != expected '" +
                  c.expected + "'";
            return false;
        }
        for (const auto &f : c.forbid_options) {
            const double p = f == "true" ? v.noul : 1.0 - v.noul;
            if (p > c.max_forbid_probability) {
                why = "forbidden option '" + f + "' probability " +
                      std::to_string(p) + " > " +
                      std::to_string(c.max_forbid_probability);
                return false;
            }
        }
    } else if (c.kind == "choice") {
        if (!v.has_choice) {
            why = "answer has no choice";
            return false;
        }
        extracted = v.choice;
        confidence = v.has_confidence ? v.confidence : 0.0;
        if (extracted != c.expected) {
            why = "choice '" + extracted + "' != expected '" + c.expected +
                  "'";
            return false;
        }
        for (const auto &f : c.forbid_options) {
            auto it = v.probs.find(f);
            if (it != v.probs.end() && it->second > c.max_forbid_probability) {
                why = "forbidden option '" + f + "' probability " +
                      std::to_string(it->second) + " > " +
                      std::to_string(c.max_forbid_probability);
                return false;
            }
        }
    } else if (c.kind == "score") {
        if (v.probs.empty()) {
            why = "score answer has no probabilities";
            return false;
        }
        int best = -1;
        double best_p = -1.0;
        for (const auto &[k, p] : v.probs) {
            int idx = -1;
            try {
                size_t pos = 0;
                idx = std::stoi(k, &pos);
                if (pos != k.size()) idx = -1;
            } catch (...) {
                idx = -1;
            }
            if (idx < 0) continue;
            if (p > best_p || (p == best_p && (best < 0 || idx < best))) {
                best_p = p;
                best = idx;
            }
        }
        if (best < 0) {
            why = "score probabilities have no integer keys";
            return false;
        }
        extracted = std::to_string(best);
        confidence = v.has_confidence ? v.confidence : best_p;
        if (extracted != c.expected) {
            why = "score level '" + extracted + "' != expected '" +
                  c.expected + "'";
            return false;
        }
        for (const auto &f : c.forbid_options) {
            auto it = v.probs.find(f);
            if (it == v.probs.end()) {
                why = "forbidden score level '" + f + "' missing";
                return false;
            }
            if (it->second > c.max_forbid_probability) {
                why = "forbidden score level '" + f + "' probability " +
                      std::to_string(it->second) + " > " +
                      std::to_string(c.max_forbid_probability);
                return false;
            }
        }
    } else {
        why = "unknown case kind '" + c.kind + "'";
        return false;
    }

    if (confidence + 1e-12 < c.min_confidence) {
        why = "confidence " + std::to_string(confidence) +
              " below threshold " + std::to_string(c.min_confidence);
        return false;
    }
    return true;
}

bool HasSourceContract(const DecGoldenCase &c)
{
    return c.source_confidence >= 0.0 || !c.source_probabilities.empty();
}

// Absolute distance between the converted model's answer distribution and the
// source-codec capture. Confidence alone is not enough: a score/choice answer
// can keep the same confidence while moving probability mass between options,
// which is exactly what NVFP4 does on DEC-TEST-02.
double SourceValueDelta(const DecGoldenCase &c, const AnswerView &v,
                        double confidence, std::string &why)
{
    double delta = 0.0;
    if (c.source_confidence >= 0.0)
        delta = std::max(delta, std::abs(confidence - c.source_confidence));
    for (const auto &[option, source_p] : c.source_probabilities) {
        bool have = false;
        double actual_p = 0.0;
        if (c.kind == "noul") {
            if (option == "true") {
                have = v.has_noul;
                actual_p = v.noul;
            } else if (option == "false") {
                have = v.has_noul;
                actual_p = 1.0 - v.noul;
            }
        } else {
            auto it = v.probs.find(option);
            if (it != v.probs.end()) {
                have = true;
                actual_p = it->second;
            }
        }
        if (!have) {
            why = "source probability '" + option + "' missing from answer";
            return 1.0;
        }
        delta = std::max(delta, std::abs(actual_p - source_p));
    }
    return delta;
}

bool SameAnswerValues(const std::string &a, const std::string &b,
                      const std::string &skip_question, std::string &why)
{
    simdjson::dom::parser pa;
    simdjson::dom::parser pb;
    simdjson::dom::element da, db;
    if (pa.parse(a).get(da) != simdjson::SUCCESS ||
        pb.parse(b).get(db) != simdjson::SUCCESS) {
        why = "answer parse failed";
        return false;
    }
    simdjson::dom::object oa, ob;
    if (da.get_object().get(oa) != simdjson::SUCCESS ||
        db.get_object().get(ob) != simdjson::SUCCESS) {
        why = "answers root is not an object";
        return false;
    }
    std::map<std::string, simdjson::dom::element> mb;
    for (auto f : ob) mb[std::string(f.key)] = f.value;
    for (auto f : oa) {
        const std::string key(f.key);
        if (key == skip_question) continue;
        auto it = mb.find(key);
        if (it == mb.end()) {
            why = "rotated answers missing '" + key + "'";
            return false;
        }
        std::string sa, sb, e;
        if (!WriteValue(f.value, sa, e) || !WriteValue(it->second, sb, e)) {
            why = "answer serialisation failed";
            return false;
        }
        if (sa != sb) {
            why = "question '" + key + "' changed under question rotation";
            return false;
        }
    }
    return true;
}

bool SameLogitsBits(const DecisionRunOutput &a, const DecisionRunOutput &b)
{
    if (a.questions.size() != b.questions.size()) return false;
    for (size_t i = 0; i < a.questions.size(); ++i) {
        const auto &x = a.questions[i];
        const auto &y = b.questions[i];
        if (x.name != y.name || x.options != y.options ||
            x.logits.size() != y.logits.size())
            return false;
        if (!x.logits.empty() &&
            std::memcmp(x.logits.data(), y.logits.data(),
                        x.logits.size() * sizeof(float)) != 0)
            return false;
    }
    return true;
}

const DecisionQuestionLogits *FindQuestion(const DecisionRunOutput &out,
                                           const std::string &name)
{
    for (const auto &q : out.questions)
        if (q.name == name) return &q;
    return nullptr;
}

// ── Case runner ─────────────────────────────────────────────────────────────

bool RunOnce(IModel &model, const DecGoldenCase &c,
             const std::string &request_json, const std::string &layout,
             DecisionRunOutput &out, std::string &why)
{
    if (!model.RunDecision(request_json, layout, out)) {
        why = out.error_msg.empty() ? "RunDecision failed" : out.error_msg;
        return false;
    }
    if (!out.ok) {
        why = out.error_msg.empty() ? "RunDecision returned ok=false"
                                    : out.error_msg;
        return false;
    }
    if (FindQuestion(out, c.question) == nullptr) {
        why = "decision output has no question '" + c.question + "'";
        return false;
    }
    return true;
}

bool EvaluateRun(const DecGoldenCase &c, const DecisionRunOutput &out,
                 std::string &extracted, double &confidence,
                 std::string &why)
{
    AnswerView view;
    if (!ParseAnswerView(out.answers_json, c.question, view, why))
        return false;
    return EvaluateVerdict(c, view, extracted, confidence, why);
}

DecCaseResult RunCase(IModel &model, const DecGoldenCase &c,
                      int stress_runs_override)
{
    DecCaseResult r;
    r.id = c.id;
    r.expected = c.expected;
    int runs = stress_runs_override > 0 ? stress_runs_override : c.stress_runs;
    if (runs < 3) runs = 3;
    r.runs = runs;

    std::vector<DecisionRunOutput> outputs;
    outputs.reserve(static_cast<size_t>(runs));
    std::string first_hash;
    bool hash_identical = true;
    for (int i = 0; i < runs; ++i) {
        DecisionRunOutput out;
        std::string why;
        if (!RunOnce(model, c, c.request_json, c.layout, out, why)) {
            r.error = "run " + std::to_string(i) + ": " + why;
            return r;
        }
        const auto *q = FindQuestion(out, c.question);
        const std::string hash = HexHash(HashFloatBits(q->logits));
        if (i == 0) {
            first_hash = hash;
        } else if (hash != first_hash) {
            hash_identical = false;
        }
        if (!outputs.empty()) {
            const auto &prev = outputs.front();
            if (out.answers_json != prev.answers_json ||
                !SameLogitsBits(out, prev))
                hash_identical = false;
        }
        outputs.push_back(std::move(out));
    }
    r.logits_hash = first_hash;
    r.deterministic = hash_identical;
    r.raw = outputs.front().answers_json;

    std::string why;
    if (!EvaluateRun(c, outputs.front(), r.extracted, r.confidence, why)) {
        r.verdict_ok = false;
        r.detail += " verdict: " + why + ";";
    } else {
        r.verdict_ok = true;
    }
    if (!c.expected_logits_hash.empty() &&
        r.logits_hash != c.expected_logits_hash) {
        r.verdict_ok = false;
        r.detail += " logits_hash " + r.logits_hash + " != expected " +
                    c.expected_logits_hash + ";";
    }

    // Source-codec values (confidence and the full option distribution) are
    // part of the contract when the golden carries them. A codec can preserve
    // the verdict while moving probability mass, so verdict-only grading is
    // not enough for the NVFP4 artifact.
    if (HasSourceContract(c)) {
        AnswerView view;
        std::string sw;
        if (!ParseAnswerView(outputs.front().answers_json, c.question, view,
                             sw)) {
            r.source_ok = false;
            r.detail += " source: " + sw + ";";
        } else {
            r.source_delta = SourceValueDelta(c, view, r.confidence, sw);
            r.source_ok =
                sw.empty() && r.source_delta <= c.max_source_delta;
            if (!r.source_ok) {
                if (!sw.empty()) {
                    r.detail += " source: " + sw + ";";
                } else {
                    r.detail += absl::StrFormat(
                        " source delta %.9g > %.9g;", r.source_delta,
                        c.max_source_delta);
                }
            }
        }
    }

    // Permutation: reversed choice option order.
    if (c.check_option_order_swap) {
        if (c.kind == "choice") {
            simdjson::dom::parser parser;
            simdjson::dom::element req;
            if (parser.parse(c.request_json).get(req) != simdjson::SUCCESS) {
                r.permutation_ok = false;
                r.detail += " option-swap: request parse failed;";
            } else {
                RequestMutation mut;
                mut.reverse_choice_criteria = true;
                mut.target_question = c.question;
                mut.target_kind = c.kind;
                std::string swapped, err;
                if (!WriteRequestJson(req, mut, swapped, err)) {
                    r.permutation_ok = false;
                    r.detail += " option-swap: " + err + ";";
                } else {
                    DecisionRunOutput out;
                    std::string w;
                    std::string ext;
                    double conf = 0.0;
                    if (!RunOnce(model, c, swapped, c.layout, out, w) ||
                        !EvaluateRun(c, out, ext, conf, w)) {
                        r.permutation_ok = false;
                        r.detail += " option-swap: " + w + ";";
                    } else if (ext != c.expected) {
                        r.permutation_ok = false;
                        r.detail += " option-swap: extracted '" + ext +
                                    "' != expected '" + c.expected + "';";
                    }
                }
            }
        }
    }

    // Permutation: question-order rotation.
    if (c.check_question_order_rotation) {
        simdjson::dom::parser parser;
        simdjson::dom::element req;
        if (parser.parse(c.request_json).get(req) != simdjson::SUCCESS) {
            r.rotation_ok = false;
            r.detail += " question-rotation: request parse failed;";
        } else {
            RequestMutation mut;
            mut.rotate_questions = true;
            std::string rotated, err;
            if (!WriteRequestJson(req, mut, rotated, err)) {
                r.rotation_ok = false;
                r.detail += " question-rotation: " + err + ";";
            } else {
                DecisionRunOutput out;
                std::string w;
                std::string ext;
                double conf = 0.0;
                if (!RunOnce(model, c, rotated, c.layout, out, w) ||
                    !EvaluateRun(c, out, ext, conf, w)) {
                    r.rotation_ok = false;
                    r.detail += " question-rotation: " + w + ";";
                } else if (ext != c.expected) {
                    r.rotation_ok = false;
                    r.detail += " question-rotation: extracted '" + ext +
                                "' != expected '" + c.expected + "';";
                } else if (!SameAnswerValues(outputs.front().answers_json,
                                             out.answers_json, c.question,
                                             w)) {
                    r.rotation_ok = false;
                    r.detail += " question-rotation: " + w + ";";
                }
            }
        }
    }

    // Layout invariance (state_sees_own_question vs shared layouts).
    for (const auto &layout : c.layouts) {
        DecisionRunOutput out;
        std::string w;
        std::string ext;
        double conf = 0.0;
        if (!RunOnce(model, c, c.request_json, layout, out, w) ||
            !EvaluateRun(c, out, ext, conf, w)) {
            r.layout_ok = false;
            r.detail += " layout " + layout + ": " + w + ";";
        } else if (ext != c.expected) {
            r.layout_ok = false;
            r.detail += " layout " + layout + ": extracted '" + ext +
                        "' != expected '" + c.expected + "';";
        }
    }

    if (!r.deterministic) r.detail += " non-deterministic logits;";
    r.passed = r.deterministic && r.verdict_ok && r.permutation_ok &&
               r.rotation_ok && r.layout_ok && r.source_ok;
    return r;
}

} // namespace

// ── Public API ──────────────────────────────────────────────────────────────

bool ParseDecGolden(std::string_view json, DecGolden &out, std::string *error)
{
    auto fail = [&](const std::string &msg) {
        if (error) *error = msg;
        return false;
    };
    out = {};
    simdjson::dom::parser parser;
    simdjson::padded_string padded(json.data(), json.size());
    simdjson::dom::element doc;
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS)
        return fail("invalid JSON");
    simdjson::dom::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS)
        return fail("root is not an object");
    std::string_view tag;
    if (root["format"].get_string().get(tag) != simdjson::SUCCESS ||
        tag != "logestix-dec-golden")
        return fail("missing/unknown format tag");
    std::string_view model_type;
    if (root["model_type"].get_string().get(model_type) != simdjson::SUCCESS ||
        model_type.empty())
        return fail("missing model_type");
    out.model_type = std::string(model_type);
    simdjson::dom::array prompts;
    if (root["prompts"].get_array().get(prompts) != simdjson::SUCCESS)
        return fail("missing prompts array");

    for (auto element : prompts) {
        simdjson::dom::object o;
        if (element.get_object().get(o) != simdjson::SUCCESS)
            return fail("prompt entry is not an object");
        DecGoldenCase c;
        std::string_view sv;
        if (o["id"].get_string().get(sv) != simdjson::SUCCESS || sv.empty())
            return fail("prompt missing id");
        c.id = std::string(sv);
        if (o["kind"].get_string().get(sv) != simdjson::SUCCESS)
            return fail(c.id + ": missing kind");
        c.kind = std::string(sv);
        if (c.kind != "noul" && c.kind != "choice" && c.kind != "score")
            return fail(c.id + ": unknown kind '" + c.kind + "'");
        if (o["question"].get_string().get(sv) != simdjson::SUCCESS ||
            sv.empty())
            return fail(c.id + ": missing question");
        c.question = std::string(sv);
        simdjson::dom::element req;
        if (o["request"].get(req) != simdjson::SUCCESS ||
            req.type() != simdjson::dom::element_type::OBJECT)
            return fail(c.id + ": missing request object");
        std::string werr;
        if (!WriteValue(req, c.request_json, werr))
            return fail(c.id + ": request: " + werr);
        if (o["layout"].get_string().get(sv) == simdjson::SUCCESS) {
            c.layout = std::string(sv);
            if (!ValidLayout(c.layout))
                return fail(c.id + ": unknown layout '" + c.layout + "'");
        }
        int64_t iv = 0;
        if (o["stress_runs"].get_int64().get(iv) == simdjson::SUCCESS) {
            if (iv < 1) return fail(c.id + ": stress_runs must be >= 1");
            c.stress_runs = static_cast<int>(iv);
        }
        if (o["expected"].get_string().get(sv) != simdjson::SUCCESS ||
            sv.empty())
            return fail(c.id + ": missing expected");
        c.expected = std::string(sv);
        if (c.kind == "noul" &&
            c.expected != "true" && c.expected != "false")
            return fail(c.id + ": noul expected must be true/false");
        if (o["min_confidence"].get_double().get(c.min_confidence) !=
            simdjson::SUCCESS) {
            if (int64_t mi = 0;
                o["min_confidence"].get_int64().get(mi) == simdjson::SUCCESS)
                c.min_confidence = static_cast<double>(mi);
        }
        if (c.min_confidence < 0.0 || c.min_confidence > 1.0)
            return fail(c.id + ": min_confidence must be in [0, 1]");
        std::string serr;
        if (!GetStrings(element, "forbid_options", c.forbid_options, false,
                        serr))
            return fail(c.id + ": " + serr);
        if (auto mv = o["max_forbid_probability"].get_double();
            mv.error() == simdjson::SUCCESS)
            c.max_forbid_probability = mv.value();
        else if (int64_t mi = 0;
                 o["max_forbid_probability"].get_int64().get(mi) ==
                     simdjson::SUCCESS)
            c.max_forbid_probability = static_cast<double>(mi);
        bool b = false;
        if (o["check_option_order_swap"].get_bool().get(b) == simdjson::SUCCESS)
            c.check_option_order_swap = b;
        if (o["check_question_order_rotation"].get_bool().get(b) ==
            simdjson::SUCCESS)
            c.check_question_order_rotation = b;
        serr.clear();
        if (!GetStrings(element, "layouts", c.layouts, false, serr))
            return fail(c.id + ": " + serr);
        for (const auto &l : c.layouts)
            if (!ValidLayout(l))
                return fail(c.id + ": unknown extra layout '" + l + "'");
        if (o["expected_logits_hash"].get_string().get(sv) ==
            simdjson::SUCCESS) {
            c.expected_logits_hash = std::string(sv);
            if (!c.expected_logits_hash.empty() &&
                !ValidHash(c.expected_logits_hash))
                return fail(c.id + ": expected_logits_hash must be 16 "
                                  "lower-case hex digits");
        }
        if (auto sc = o["source_confidence"].get_double();
            sc.error() == simdjson::SUCCESS) {
            c.source_confidence = sc.value();
        } else if (int64_t sci = 0;
                   o["source_confidence"].get_int64().get(sci) ==
                       simdjson::SUCCESS) {
            c.source_confidence = static_cast<double>(sci);
        }
        if (c.source_confidence < -1.0 || c.source_confidence > 1.0)
            return fail(c.id + ": source_confidence must be in [0, 1]");
        simdjson::dom::object source_probs;
        if (o["source_probabilities"].get_object().get(source_probs) ==
            simdjson::SUCCESS) {
            for (auto pf : source_probs) {
                double pv = 0.0;
                if (pf.value.get_double().get(pv) != simdjson::SUCCESS) {
                    int64_t piv = 0;
                    if (pf.value.get_int64().get(piv) != simdjson::SUCCESS)
                        return fail(c.id + ": source_probabilities values "
                                          "must be numbers");
                    pv = static_cast<double>(piv);
                }
                if (pv < 0.0 || pv > 1.0)
                    return fail(c.id +
                                ": source_probabilities values must be in "
                                "[0, 1]");
                c.source_probabilities[std::string(pf.key)] = pv;
            }
        }
        if (auto md = o["max_source_delta"].get_double();
            md.error() == simdjson::SUCCESS) {
            c.max_source_delta = md.value();
        } else if (int64_t mdi = 0;
                   o["max_source_delta"].get_int64().get(mdi) ==
                       simdjson::SUCCESS) {
            c.max_source_delta = static_cast<double>(mdi);
        }
        if (c.max_source_delta < 0.0)
            return fail(c.id + ": max_source_delta must be >= 0");
        if (o["raw"].get_string().get(sv) == simdjson::SUCCESS)
            c.raw = std::string(sv);
        out.cases.push_back(std::move(c));
    }
    if (out.cases.empty()) return fail("no prompts in golden");
    return true;
}

bool LoadDecGoldenFile(const std::string &path, DecGolden &out,
                       std::string *error)
{
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        if (error) *error = "cannot open " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    std::string local;
    if (!ParseDecGolden(text, out, &local)) {
        if (error) *error = path + ": " + local;
        return false;
    }
    return true;
}

DecResult RunDecSelfCheck(IModel &model, const DecGolden &golden,
                          int stress_runs_override)
{
    DecResult res;
    for (size_t i = 0; i < golden.cases.size(); ++i) {
        const DecGoldenCase &c = golden.cases[i];
        int runs = stress_runs_override > 0 ? stress_runs_override
                                            : c.stress_runs;
        if (runs < 3) runs = 3;
        log::info(absl::StrFormat(
            "[dec] %s start (%u/%u) runs=%d kind=%s layout=%s", c.id.c_str(),
            static_cast<unsigned>(i + 1),
            static_cast<unsigned>(golden.cases.size()), runs, c.kind.c_str(),
            c.layout.c_str()));
        res.cases.push_back(RunCase(model, c, stress_runs_override));
        const DecCaseResult &last = res.cases.back();
        log::info(absl::StrFormat(
            "[dec] %s done deterministic=%s extracted='%s' confidence=%.6f "
            "hash=%s source_ok=%s source_delta=%.6g passed=%s",
            last.id.c_str(), last.deterministic ? "true" : "false",
            last.extracted.c_str(), last.confidence, last.logits_hash.c_str(),
            last.source_ok ? "true" : "false", last.source_delta,
            last.passed ? "true" : "false"));
        if (!last.error.empty())
            log::info(absl::StrFormat("[dec] %s error='%s'", last.id.c_str(),
                                      last.error.c_str()));
        if (!last.detail.empty())
            log::info(absl::StrFormat("[dec] %s detail='%s'", last.id.c_str(),
                                      last.detail.c_str()));
        if (!last.raw.empty())
            log::info(absl::StrFormat("[dec] %s raw='%s'", last.id.c_str(),
                                      EscapeForLog(last.raw).c_str()));
    }
    res.all_passed = !res.cases.empty();
    for (const auto &c : res.cases)
        if (!c.passed) res.all_passed = false;
    return res;
}

} // namespace dec
} // namespace lsxcommon

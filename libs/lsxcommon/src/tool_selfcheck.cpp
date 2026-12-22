#include "lsxcommon/tool_selfcheck.h"

#include <simdjson.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <absl/strings/str_format.h>

#include "lsxcommon/log.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/selfcheck_common.h"

namespace lsxcommon {
namespace tool {
namespace {

using lsxcommon::selfcheck::EscapeForLog;

const char *KindName(ToolCaseKind kind)
{
    switch (kind) {
        case ToolCaseKind::kSchemaDisambiguation:
            return "schema_disambiguation";
        case ToolCaseKind::kParameterTypeIsolation:
            return "parameter_type_isolation";
        case ToolCaseKind::kToolResultLoop:
            return "tool_result_loop";
    }
    return "unknown";
}

bool ParseKind(std::string_view text, ToolCaseKind *kind)
{
    if (text == "schema_disambiguation") {
        *kind = ToolCaseKind::kSchemaDisambiguation;
        return true;
    }
    if (text == "parameter_type_isolation") {
        *kind = ToolCaseKind::kParameterTypeIsolation;
        return true;
    }
    if (text == "tool_result_loop") {
        *kind = ToolCaseKind::kToolResultLoop;
        return true;
    }
    return false;
}

std::string JsonTypeName(simdjson::dom::element_type type)
{
    using simdjson::dom::element_type;
    switch (type) {
        case element_type::OBJECT: return "object";
        case element_type::ARRAY: return "array";
        case element_type::STRING: return "string";
        case element_type::INT64:
        case element_type::UINT64: return "integer";
        case element_type::DOUBLE: return "number";
        case element_type::BOOL: return "boolean";
        case element_type::NULL_VALUE: return "null";
        default: return "unknown";
    }
}

bool IsInteger(simdjson::dom::element_type type)
{
    return type == simdjson::dom::element_type::INT64 ||
           type == simdjson::dom::element_type::UINT64;
}

bool IntegerEquals(simdjson::dom::element a, simdjson::dom::element b)
{
    using simdjson::dom::element_type;
    const bool a_signed = a.type() == element_type::INT64;
    const bool b_signed = b.type() == element_type::INT64;
    int64_t ai = 0;
    int64_t bi = 0;
    uint64_t au = 0;
    uint64_t bu = 0;
    if (a_signed) {
        if (a.get_int64().get(ai) != simdjson::SUCCESS) return false;
        if (ai < 0) {
            if (!b_signed || b.get_int64().get(bi) != simdjson::SUCCESS)
                return false;
            return ai == bi;
        }
        au = static_cast<uint64_t>(ai);
    } else {
        if (a.get_uint64().get(au) != simdjson::SUCCESS) return false;
    }
    if (b_signed) {
        if (b.get_int64().get(bi) != simdjson::SUCCESS) return false;
        if (bi < 0) return false;
        bu = static_cast<uint64_t>(bi);
    } else {
        if (b.get_uint64().get(bu) != simdjson::SUCCESS) return false;
    }
    return au == bu;
}

bool CompareJson(simdjson::dom::element expected,
                 simdjson::dom::element actual, const std::string &path,
                 std::string *diff)
{
    using simdjson::dom::element_type;
    const element_type et = expected.type();
    const element_type at = actual.type();

    if (et == element_type::STRING) {
        if (at != element_type::STRING) {
            *diff = absl::StrFormat("%s: expected string, got %s",
                                    path.c_str(), JsonTypeName(at).c_str());
            return false;
        }
        std::string_view es;
        std::string_view as;
        if (expected.get_string().get(es) != simdjson::SUCCESS ||
            actual.get_string().get(as) != simdjson::SUCCESS) {
            *diff = path + ": unreadable string";
            return false;
        }
        if (es != as) {
            *diff = absl::StrFormat("%s: expected '%s', got '%s'", path.c_str(),
                                    std::string(es).c_str(),
                                    std::string(as).c_str());
            return false;
        }
        return true;
    }
    if (IsInteger(et)) {
        if (!IsInteger(at)) {
            *diff = absl::StrFormat("%s: expected integer, got %s",
                                    path.c_str(), JsonTypeName(at).c_str());
            return false;
        }
        if (!IntegerEquals(expected, actual)) {
            *diff = path + ": integer value differs";
            return false;
        }
        return true;
    }
    if (et == element_type::DOUBLE) {
        if (at != element_type::DOUBLE) {
            *diff = absl::StrFormat("%s: expected number, got %s",
                                    path.c_str(), JsonTypeName(at).c_str());
            return false;
        }
        double ed = 0.0;
        double ad = 0.0;
        if (expected.get_double().get(ed) != simdjson::SUCCESS ||
            actual.get_double().get(ad) != simdjson::SUCCESS || ed != ad) {
            *diff = path + ": number value differs";
            return false;
        }
        return true;
    }
    if (et == element_type::BOOL) {
        if (at != element_type::BOOL) {
            *diff = absl::StrFormat("%s: expected boolean, got %s",
                                    path.c_str(), JsonTypeName(at).c_str());
            return false;
        }
        bool eb = false;
        bool ab = false;
        if (expected.get_bool().get(eb) != simdjson::SUCCESS ||
            actual.get_bool().get(ab) != simdjson::SUCCESS || eb != ab) {
            *diff = path + ": boolean value differs";
            return false;
        }
        return true;
    }
    if (et == element_type::NULL_VALUE) {
        if (at != element_type::NULL_VALUE) {
            *diff = absl::StrFormat("%s: expected null, got %s",
                                    path.c_str(), JsonTypeName(at).c_str());
            return false;
        }
        return true;
    }
    if (et == element_type::ARRAY) {
        if (at != element_type::ARRAY) {
            *diff = absl::StrFormat("%s: expected array, got %s",
                                    path.c_str(), JsonTypeName(at).c_str());
            return false;
        }
        simdjson::dom::array ea;
        simdjson::dom::array aa;
        if (expected.get_array().get(ea) != simdjson::SUCCESS ||
            actual.get_array().get(aa) != simdjson::SUCCESS) {
            *diff = path + ": unreadable array";
            return false;
        }
        if (ea.size() != aa.size()) {
            *diff = absl::StrFormat("%s: expected %u element(s), got %u",
                                    path.c_str(),
                                    static_cast<unsigned>(ea.size()),
                                    static_cast<unsigned>(aa.size()));
            return false;
        }
        auto ei = ea.begin();
        auto ai = aa.begin();
        for (std::size_t i = 0; i < ea.size(); ++i, ++ei, ++ai) {
            if (!CompareJson(*ei, *ai,
                             absl::StrFormat("%s[%u]", path.c_str(),
                                             static_cast<unsigned>(i)),
                             diff))
                return false;
        }
        return true;
    }
    if (et == element_type::OBJECT) {
        if (at != element_type::OBJECT) {
            *diff = absl::StrFormat("%s: expected object, got %s",
                                    path.c_str(), JsonTypeName(at).c_str());
            return false;
        }
        simdjson::dom::object eo;
        simdjson::dom::object ao;
        if (expected.get_object().get(eo) != simdjson::SUCCESS ||
            actual.get_object().get(ao) != simdjson::SUCCESS) {
            *diff = path + ": unreadable object";
            return false;
        }
        std::map<std::string, simdjson::dom::element> em;
        std::map<std::string, simdjson::dom::element> am;
        for (auto field : eo) {
            const std::string key(field.key);
            if (!em.emplace(key, field.value).second) {
                *diff = path + ": duplicate key '" + key + "'";
                return false;
            }
        }
        for (auto field : ao) {
            const std::string key(field.key);
            if (!am.emplace(key, field.value).second) {
                *diff = path + ": duplicate key '" + key + "'";
                return false;
            }
        }
        for (const auto &[key, value] : em) {
            const auto it = am.find(key);
            if (it == am.end()) {
                *diff = path + ": missing key '" + key + "'";
                return false;
            }
            if (!CompareJson(value, it->second,
                             path.empty() ? key : path + "." + key, diff))
                return false;
        }
        for (const auto &[key, value] : am) {
            (void)value;
            if (!em.count(key)) {
                *diff = path + ": unexpected key '" + key + "'";
                return false;
            }
        }
        return true;
    }
    *diff = path + ": unsupported JSON type";
    return false;
}

bool ParseJsonObject(const simdjson::padded_string &pad,
                     simdjson::dom::parser *parser,
                     simdjson::dom::element *out, std::string *error)
{
    simdjson::dom::element doc;
    const simdjson::error_code rc = parser->parse(pad).get(doc);
    if (rc != simdjson::SUCCESS) {
        *error = std::string("invalid JSON: ") + simdjson::error_message(rc);
        return false;
    }
    if (!doc.is_object()) {
        *error = "expected a JSON object";
        return false;
    }
    *out = doc;
    return true;
}

std::string Trimmed(std::string_view text)
{
    std::size_t begin = 0;
    while (begin < text.size() &&
           std::isspace(static_cast<unsigned char>(text[begin])))
        ++begin;
    std::size_t end = text.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(text[end - 1])))
        --end;
    return std::string(text.substr(begin, end - begin));
}

std::string FormatCall(const std::string &name, const std::string &args)
{
    return name + "(" + args + ")";
}

}  // namespace

const char *ToolCaseKindName(ToolCaseKind kind) { return KindName(kind); }

bool ValidateToolArguments(std::string_view expected_json,
                           std::string_view actual_json, std::string *diff)
{
    if (diff) diff->clear();
    simdjson::dom::parser ep;
    simdjson::dom::parser ap;
    simdjson::dom::element expected;
    simdjson::dom::element actual;
    std::string error;
    const simdjson::padded_string expected_pad(expected_json.data(),
                                               expected_json.size());
    const simdjson::padded_string actual_pad(actual_json.data(),
                                             actual_json.size());
    if (!ParseJsonObject(expected_pad, &ep, &expected, &error)) {
        if (diff) *diff = "expected: " + error;
        return false;
    }
    if (!ParseJsonObject(actual_pad, &ap, &actual, &error)) {
        if (diff) *diff = "arguments: " + error;
        return false;
    }
    std::string local;
    const bool ok = CompareJson(expected, actual, "arguments", &local);
    if (!ok && diff) *diff = local;
    return ok;
}

bool ValidateToolCall(const ToolCall &call, std::string_view expected_name,
                      std::string_view expected_arguments_json,
                      std::string *diff)
{
    if (diff) diff->clear();
    if (call.name != expected_name) {
        if (diff)
            *diff = absl::StrFormat("name: expected '%s', got '%s'",
                                    std::string(expected_name).c_str(),
                                    call.name.c_str());
        return false;
    }
    return ValidateToolArguments(expected_arguments_json, call.arguments_json,
                                 diff);
}

bool ParseToolGolden(std::string_view json, ToolGolden &out,
                     std::string *error)
{
    out = {};
    if (error) error->clear();
    const simdjson::padded_string pad(json.data(), json.size());
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    const simdjson::error_code rc = parser.parse(pad).get(doc);
    if (rc != simdjson::SUCCESS) {
        if (error) *error = std::string("invalid JSON: ") +
                             simdjson::error_message(rc);
        return false;
    }
    simdjson::dom::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) {
        if (error) *error = "root is not an object";
        return false;
    }
    std::string_view tag;
    if (root["format"].get_string().get(tag) != simdjson::SUCCESS ||
        tag != "logestix-tool-golden") {
        if (error) *error = "missing/unknown format tag";
        return false;
    }
    std::string_view model_type;
    if (root["model_type"].get_string().get(model_type) !=
            simdjson::SUCCESS ||
        model_type.empty()) {
        if (error) *error = "missing model_type";
        return false;
    }
    out.model_type = std::string(model_type);

    std::string_view sv;
    if (root["source"].get_string().get(sv) == simdjson::SUCCESS)
        out.source = std::string(sv);
    if (root["runtime"].get_string().get(sv) == simdjson::SUCCESS)
        out.runtime = std::string(sv);
    if (root["system"].get_string().get(sv) == simdjson::SUCCESS)
        out.system = std::string(sv);

    simdjson::dom::array tools;
    if (root["tools"].get_array().get(tools) != simdjson::SUCCESS) {
        if (error) *error = "missing tools array";
        return false;
    }
    for (auto te : tools) {
        simdjson::dom::object to;
        if (te.get_object().get(to) != simdjson::SUCCESS) {
            if (error) *error = "tool entry is not an object";
            return false;
        }
        ToolSpec spec;
        std::string_view name;
        if (to["name"].get_string().get(name) != simdjson::SUCCESS ||
            name.empty()) {
            if (error) *error = "tool missing name";
            return false;
        }
        spec.name = std::string(name);
        std::string_view desc;
        if (to["description"].get_string().get(desc) == simdjson::SUCCESS)
            spec.description = std::string(desc);
        simdjson::dom::element params;
        if (to["parameters"].get(params) != simdjson::SUCCESS ||
            !params.is_object()) {
            if (error) *error = spec.name + ": missing parameters object";
            return false;
        }
        spec.parameters_json = simdjson::to_string(params);
        out.tools.push_back(std::move(spec));
    }
    if (out.tools.empty()) {
        if (error) *error = "no tools in golden";
        return false;
    }

    simdjson::dom::array prompts;
    if (root["prompts"].get_array().get(prompts) != simdjson::SUCCESS) {
        if (error) *error = "missing prompts array";
        return false;
    }
    for (auto pe : prompts) {
        simdjson::dom::object po;
        if (pe.get_object().get(po) != simdjson::SUCCESS) {
            if (error) *error = "prompt entry is not an object";
            return false;
        }
        ToolGoldenCase c;
        std::string_view id;
        if (po["id"].get_string().get(id) != simdjson::SUCCESS || id.empty()) {
            if (error) *error = "prompt missing id";
            return false;
        }
        c.id = std::string(id);
        std::string_view kind;
        if (po["kind"].get_string().get(kind) != simdjson::SUCCESS ||
            !ParseKind(kind, &c.kind)) {
            if (error) *error = c.id + ": unknown kind";
            return false;
        }
        simdjson::dom::array ids;
        if (po["input_ids"].get_array().get(ids) != simdjson::SUCCESS) {
            if (error) *error = c.id + ": missing input_ids";
            return false;
        }
        for (auto v : ids) {
            int64_t token = 0;
            if (v.get_int64().get(token) != simdjson::SUCCESS) {
                if (error) *error = c.id + ": non-integer input id";
                return false;
            }
            c.input_ids.push_back(static_cast<int32_t>(token));
        }
        if (c.input_ids.empty()) {
            if (error) *error = c.id + ": empty input_ids";
            return false;
        }
        int64_t max_tokens = 0;
        if (po["max_new_tokens"].get_int64().get(max_tokens) ==
                simdjson::SUCCESS &&
            max_tokens > 0)
            c.max_new_tokens = static_cast<int>(max_tokens);
        int64_t runs = 0;
        if (po["runs"].get_int64().get(runs) == simdjson::SUCCESS && runs > 0)
            c.runs = static_cast<int>(runs);
        std::string_view body;
        if (po["body"].get_string().get(body) == simdjson::SUCCESS)
            c.body = std::string(body);
        std::string_view expected_name;
        if (po["expected_name"].get_string().get(expected_name) !=
                simdjson::SUCCESS ||
            expected_name.empty()) {
            if (error) *error = c.id + ": missing expected_name";
            return false;
        }
        c.expected_name = std::string(expected_name);
        simdjson::dom::element expected_args;
        if (po["expected_arguments"].get(expected_args) != simdjson::SUCCESS ||
            !expected_args.is_object()) {
            if (error) *error = c.id + ": missing expected_arguments object";
            return false;
        }
        c.expected_arguments_json = simdjson::to_string(expected_args);
        std::string diff;
        if (!ValidateToolArguments(c.expected_arguments_json,
                                   c.expected_arguments_json, &diff)) {
            if (error) *error = c.id + ": invalid expected_arguments: " + diff;
            return false;
        }
        bool exact = true;
        if (po["exact_arguments"].get_bool().get(exact) == simdjson::SUCCESS)
            c.exact_arguments = exact;
        std::string_view tool_result;
        if (po["tool_result"].get_string().get(tool_result) ==
            simdjson::SUCCESS)
            c.tool_result = std::string(tool_result);
        std::string_view raw;
        if (po["raw"].get_string().get(raw) == simdjson::SUCCESS)
            c.raw = std::string(raw);
        if (c.kind == ToolCaseKind::kToolResultLoop &&
            (c.body.empty() || c.tool_result.empty())) {
            if (error) *error = c.id + ": tool_result_loop needs body and "
                                        "tool_result";
            return false;
        }
        out.cases.push_back(std::move(c));
    }
    if (out.cases.empty()) {
        if (error) *error = "no prompts in golden";
        return false;
    }
    return true;
}

bool LoadToolGoldenFile(const std::string &path, ToolGolden &out,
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
    if (!ParseToolGolden(text, out, &local)) {
        if (error) *error = path + ": " + local;
        return false;
    }
    return true;
}

namespace {

bool RunOneCase(IModel &model, const ToolGolden &golden,
                const ToolGoldenCase &c, const ToolDecodeFn &decode,
                int runs_override, ToolCaseResult *result)
{
    ToolCaseResult r;
    r.id = c.id;
    r.expected = FormatCall(c.expected_name, c.expected_arguments_json);
    if (c.kind == ToolCaseKind::kToolResultLoop) r.expected += " -> final";
    int runs = runs_override > 0 ? runs_override : c.runs;
    if (runs < 3) runs = 3;
    r.runs = runs;

    bool all_runs_ok = true;
    bool deterministic = true;
    bool completed = true;
    std::vector<int32_t> first_tokens;
    std::vector<int32_t> second_tokens;

    for (int run = 0; run < runs; ++run) {
        ModelRequest req;
        req.input_ids = c.input_ids;
        req.max_gen_tokens = c.max_new_tokens;
        const gpu::InferenceResult first = model.Infer(req);
        if (!first.ok) {
            r.error = first.error_msg.empty() ? "inference failed"
                                              : first.error_msg;
            all_runs_ok = false;
            completed = false;
            break;
        }
        if (run == 0)
            first_tokens = first.gen_tokens;
        else if (first.gen_tokens != first_tokens)
            deterministic = false;

        std::vector<ToolCall> calls;
        if (!model.ParseToolCalls(model.Tokenizer(), first.gen_tokens, calls)) {
            r.error = "ParseToolCalls failed";
            all_runs_ok = false;
            completed = false;
            break;
        }
        if (run == 0) {
            r.raw = decode(first.gen_tokens);
            if (!calls.empty())
                r.extracted = FormatCall(calls[0].name, calls[0].arguments_json);
        }
        if (calls.size() != 1) {
            r.diff = absl::StrFormat("expected exactly one tool call, got %u",
                                     static_cast<unsigned>(calls.size()));
            all_runs_ok = false;
        } else {
            std::string diff;
            const bool ok = c.exact_arguments
                                ? ValidateToolCall(calls[0], c.expected_name,
                                                   c.expected_arguments_json,
                                                   &diff)
                                : ValidateToolArguments(
                                      calls[0].arguments_json,
                                      calls[0].arguments_json, &diff);
            if (!ok) {
                r.diff = diff;
                all_runs_ok = false;
            } else if (!c.exact_arguments && calls[0].name != c.expected_name) {
                r.diff = absl::StrFormat("name: expected '%s', got '%s'",
                                         c.expected_name.c_str(),
                                         calls[0].name.c_str());
                all_runs_ok = false;
            }
        }

        if (c.kind == ToolCaseKind::kToolResultLoop) {
            if (calls.size() != 1) {
                completed = false;
                break;
            }
            ChatConversation conv;
            conv.tools = golden.tools;
            if (!golden.system.empty())
                conv.messages.push_back({"system", golden.system, "", {}});
            conv.messages.push_back({"user", c.body, "", {}});
            ChatMessage assistant;
            assistant.role = "assistant";
            assistant.tool_calls = calls;
            conv.messages.push_back(assistant);
            ChatMessage tool_message;
            tool_message.role = "tool";
            tool_message.content = c.tool_result;
            tool_message.tool_call_id = calls[0].id;
            conv.messages.push_back(tool_message);

            std::vector<int32_t> second_ids;
            if (!model.BuildConversationInputIds(model.Tokenizer(), conv,
                                                 second_ids) ||
                second_ids.empty()) {
                r.error = "tool-result conversation framing failed";
                all_runs_ok = false;
                completed = false;
                break;
            }
            ModelRequest second_req;
            second_req.input_ids = second_ids;
            second_req.max_gen_tokens = c.max_new_tokens;
            const gpu::InferenceResult second = model.Infer(second_req);
            if (!second.ok) {
                r.error = second.error_msg.empty()
                              ? "tool-result inference failed"
                              : second.error_msg;
                all_runs_ok = false;
                completed = false;
                break;
            }
            if (run == 0)
                second_tokens = second.gen_tokens;
            else if (second.gen_tokens != second_tokens)
                deterministic = false;

            std::vector<ToolCall> final_calls;
            if (!model.ParseToolCalls(model.Tokenizer(), second.gen_tokens,
                                      final_calls)) {
                r.error = "final ParseToolCalls failed";
                all_runs_ok = false;
                completed = false;
                break;
            }
            if (!final_calls.empty()) {
                r.diff = "final turn repeated tool_call '" +
                         final_calls[0].name + "'";
                all_runs_ok = false;
            }
            const std::string text = decode(second.gen_tokens);
            if (run == 0) {
                r.final_raw = text;
                r.extracted = text;
            }
            if (Trimmed(text).empty()) {
                r.diff = "final turn is empty";
                all_runs_ok = false;
            }
            if (!second.eos_terminated) {
                r.diff = "final turn did not terminate on EOS";
                all_runs_ok = false;
            }
        }
    }

    r.deterministic = deterministic && completed;
    r.passed = all_runs_ok && r.deterministic && r.error.empty();
    if (!r.passed && r.diff.empty() && r.error.empty())
        r.diff = "nondeterministic across runs";
    *result = std::move(r);
    return result->passed;
}

}  // namespace

ToolResult RunToolSelfCheck(IModel &model, const ToolGolden &golden,
                           const ToolDecodeFn &decode, int runs_override)
{
    ToolResult result;
    result.all_passed = !golden.cases.empty();
    for (std::size_t i = 0; i < golden.cases.size(); ++i) {
        const ToolGoldenCase &c = golden.cases[i];
        log::info(absl::StrFormat(
            "[tool] %s start (%u/%u) kind=%s max_new_tokens=%d",
            c.id.c_str(), static_cast<unsigned>(i + 1),
            static_cast<unsigned>(golden.cases.size()), KindName(c.kind),
            c.max_new_tokens));
        ToolCaseResult case_result;
        RunOneCase(model, golden, c, decode, runs_override, &case_result);
        log::info(absl::StrFormat(
            "[tool] %s runs=%d deterministic=%s passed=%s diff='%s' "
            "expected='%s' extracted='%s' raw='%s' final='%s' error='%s'",
            case_result.id.c_str(), case_result.runs,
            case_result.deterministic ? "true" : "false",
            case_result.passed ? "true" : "false",
            EscapeForLog(case_result.diff).c_str(),
            case_result.expected.c_str(),
            EscapeForLog(case_result.extracted).c_str(),
            EscapeForLog(case_result.raw).c_str(),
            EscapeForLog(case_result.final_raw).c_str(),
            case_result.error.c_str()));
        if (!case_result.passed) result.all_passed = false;
        result.cases.push_back(std::move(case_result));
    }
    return result;
}

ToolResult RunToolSelfCheck(IModel &model, const ToolGolden &golden)
{
    return RunToolSelfCheck(
        model, golden,
        [&model](const std::vector<int32_t> &ids) {
            return runtime::DecodeGeneratedText(model.Tokenizer(), ids);
        });
}

}  // namespace tool
}  // namespace lsxcommon

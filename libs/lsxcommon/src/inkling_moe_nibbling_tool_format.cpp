// Nibbling native conversation + tool-call codec (Model Ingestion Protocol
// step 4b). Host-only. Transcribed from baselabs/nibbling's
// chat_template.jinja; the expected frames in
// tests/test_inkling_moe_nibbling_tool_framing.cpp are literal template output.
#include "lsxcommon/inkling_moe_nibbling_tool_format.h"

#include "lsxcommon/tool_format.h"

#include <simdjson.h>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lsxcommon {
namespace {

constexpr char kUser[] = "<|message_user|>";
constexpr char kModel[] = "<|message_model|>";
constexpr char kSystem[] = "<|message_system|>";
constexpr char kTool[] = "<|message_tool|>";
constexpr char kText[] = "<|content_text|>";
constexpr char kThinking[] = "<|content_thinking|>";
constexpr char kEndMessage[] = "<|end_message|>";
constexpr char kEndSampling[] = "<|content_model_end_sampling|>";
constexpr char kXml[] = "<|content_xml|>";
constexpr char kToolError[] = "<|content_tool_error|>";
constexpr char kImage[] = "<|content_image|>";
constexpr char kInvokeJson[] = "<|content_invoke_tool_json|>";
constexpr char kEffortDefault[] = "Thinking effort level: 0.9";

void Control(std::vector<InklingSegment> &segs, const char *marker)
{
    segs.push_back({marker, true});
}

void Text(std::vector<InklingSegment> &segs, std::string text)
{
    if (text.empty()) return;
    segs.push_back({std::move(text), false});
}

std::string JsonString(std::string_view s)
{
    std::string out;
    tools::AppendJinjaString(out, s);
    return out;
}

// Jinja's `value | string` for a float, then the template's jnum spelling.
std::string FormatJinjaFloat(double value, bool declaration)
{
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof(buf), value);
    std::string text(buf, r.ptr);
    const size_t epos = text.find_first_of("eE");
    if (epos == std::string::npos) {
        if (text.find('.') == std::string::npos) text += ".0";
        return text;
    }
    const std::string mantissa = text.substr(0, epos);
    const int exponent = std::atoi(text.c_str() + epos + 1);
    if (exponent == -5) {
        const bool neg = !mantissa.empty() && mantissa[0] == '-';
        std::string digits;
        for (char c : mantissa)
            if (c != '-' && c != '.') digits += c;
        return std::string(neg ? "-" : "") + "0.0000" + digits;
    }
    return mantissa + "e" + ((declaration && exponent > 0) ? "+" : "") +
           std::to_string(exponent);
}

// jval(): declarations sort every object's keys (sort_all=true); call
// arguments sort only the top-level object (sort_top=true, sort_all=false).
void SerializeJson(const simdjson::dom::element &e, bool sort_top,
                   bool sort_all, std::string &out)
{
    using simdjson::dom::element_type;
    switch (e.type()) {
    case element_type::OBJECT: {
        std::vector<std::pair<std::string, simdjson::dom::element>> fields;
        for (auto [k, v] : e.get_object())
            fields.emplace_back(std::string(k), v);
        if (sort_top || sort_all)
            std::stable_sort(fields.begin(), fields.end(),
                             [](const auto &a, const auto &b) {
                                 return a.first < b.first;
                             });
        out += '{';
        for (size_t i = 0; i < fields.size(); ++i) {
            if (i) out += ',';
            out += JsonString(fields[i].first);
            out += ':';
            SerializeJson(fields[i].second, false, sort_all, out);
        }
        out += '}';
        break;
    }
    case element_type::ARRAY: {
        out += '[';
        bool first = true;
        for (auto v : e.get_array()) {
            if (!first) out += ',';
            first = false;
            SerializeJson(v, false, sort_all, out);
        }
        out += ']';
        break;
    }
    case element_type::STRING:
        out += JsonString(e.get_string().value_unsafe());
        break;
    case element_type::INT64:
        out += std::to_string(e.get_int64().value_unsafe());
        break;
    case element_type::UINT64:
        out += std::to_string(e.get_uint64().value_unsafe());
        break;
    case element_type::DOUBLE:
        out += FormatJinjaFloat(e.get_double().value_unsafe(), sort_all);
        break;
    case element_type::BOOL:
        out += e.get_bool().value_unsafe() ? "true" : "false";
        break;
    case element_type::NULL_VALUE:
        out += "null";
        break;
    default:
        out += "null";
        break;
    }
}

std::string CanonicalJson(std::string_view json, bool sort_top, bool sort_all)
{
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    simdjson::padded_string padded(json);
    if (parser.parse(padded).get(doc) != simdjson::SUCCESS)
        return std::string(json);
    std::string out;
    SerializeJson(doc, sort_top, sort_all, out);
    return out;
}

std::string ToolSpecJson(const ToolSpec &spec)
{
    std::string raw = "{\"description\":";
    raw += JsonString(spec.description);
    raw += ",\"name\":";
    raw += JsonString(spec.name);
    raw += ",\"parameters\":";
    raw += spec.parameters_json.empty() ? "{}" : spec.parameters_json;
    raw += ",\"type\":\"function\"}";
    return CanonicalJson(raw, /*sort_top=*/true, /*sort_all=*/true);
}

std::string ToolCallPayload(const ToolCall &call)
{
    std::string out = "{\"name\":";
    out += JsonString(call.name);
    out += ",\"args\":";
    out += CanonicalJson(call.arguments_json.empty() ? "{}"
                                                     : call.arguments_json,
                         /*sort_top=*/true, /*sort_all=*/false);
    out += '}';
    return out;
}

const char *RoleMarker(const std::string &role)
{
    if (role == "user") return kUser;
    if (role == "assistant") return kModel;
    if (role == "system") return kSystem;
    if (role == "tool") return kTool;
    return nullptr;
}

void EmitBlock(std::vector<InklingSegment> &out, const char *role,
               const char *kind, const std::string &body,
               const std::string &name = std::string())
{
    Control(out, role);
    Text(out, name);
    Control(out, kind);
    Text(out, body);
    Control(out, kEndMessage);
}

void EmitEffort(std::vector<InklingSegment> &out, const std::string &instruction)
{
    std::string body = kEffortDefault;
    if (!instruction.empty()) body += "\n\n" + instruction;
    EmitBlock(out, kSystem, kText, body);
}

struct CallRef {
    std::string id;
    std::string name;
};

std::string ResolveToolName(const ChatMessage &m,
                            const std::vector<CallRef> &calls)
{
    if (m.tool_call_id.empty()) return {};
    std::string found;
    for (const auto &c : calls)
        if (c.id == m.tool_call_id) found = c.name;
    return found;
}

}  // namespace

std::string NibblingSegmentsText(const std::vector<InklingSegment> &segs)
{
    return InklingSegmentsText(segs);
}

bool AppendNibblingIds(const ArrowTokenizerDb &tok,
                       const std::vector<InklingSegment> &segs,
                       std::vector<int32_t> &out_ids)
{
    return tools::AppendSegmentIds(tok, segs, out_ids);
}

int32_t NibblingMarkerId(const ArrowTokenizerDb &tok,
                         std::string_view spelling)
{
    return arrow_tokenizer_lookup(tok, spelling.data(), spelling.size());
}

bool RenderNibblingConversation(const ChatConversation &conv,
                                std::vector<InklingSegment> &out)
{
    out.clear();
    for (const auto &m : conv.messages) {
        const std::string role = m.role == "developer" ? "system" : m.role;
        if (RoleMarker(role) == nullptr) return false;
    }

    const std::string choice =
        conv.tool_choice.empty() ? "auto" : conv.tool_choice;
    const bool parallel = conv.parallel_tool_calls != 0;
    std::vector<ToolSpec> declared;
    std::string instruction;
    if (!conv.tools.empty() && choice != "none") {
        if (choice != "auto" && choice != "required") {
            for (const auto &t : conv.tools)
                if (t.name == choice) declared.push_back(t);
            if (declared.empty()) return false;
            instruction = "Call the function named " + JsonString(choice) +
                          (parallel ? " in your next response."
                                    : " exactly once in your next response.");
        } else {
            declared = conv.tools;
            if (choice == "required") {
                instruction = parallel
                                  ? "Call at least one of the provided functions "
                                    "in your next response."
                                  : "Call exactly one of the provided functions "
                                    "in your next response.";
            } else if (!parallel) {
                instruction =
                    "If you call a function, call at most one function in your "
                    "next response.";
            }
        }
    }
    if (!declared.empty()) {
        std::string specs = "[";
        for (size_t i = 0; i < declared.size(); ++i) {
            if (i) specs += ',';
            specs += ToolSpecJson(declared[i]);
        }
        specs += ']';
        EmitBlock(out, kSystem, kXml, specs, "tool_declare");
    }

    bool effort_done = false;
    std::vector<CallRef> calls;
    for (const auto &m : conv.messages) {
        const std::string role = m.role == "developer" ? "system" : m.role;
        if (role != "system" && !effort_done) {
            EmitEffort(out, instruction);
            instruction.clear();
            effort_done = true;
        }
        std::string name;
        if (role == "tool") name = ResolveToolName(m, calls);

        std::string content = m.content;
        if (role == "system" && !instruction.empty()) {
            content = content.empty() ? instruction
                                      : content + "\n\n" + instruction;
            instruction.clear();
        }

        const std::vector<ToolCall> tool_calls =
            role == "assistant" ? m.tool_calls : std::vector<ToolCall>();

        bool any = false;
        const bool skip_text = !tool_calls.empty() && content.empty();
        if (!skip_text) {
            EmitBlock(out, RoleMarker(role), kText, content, name);
            any = true;
        }
        for (const auto &call : tool_calls) {
            if (call.name.empty()) return false;
            EmitBlock(out, kModel, kInvokeJson, ToolCallPayload(call),
                      call.name);
            if (!call.id.empty()) calls.push_back({call.id, call.name});
            any = true;
        }
        if (role == "assistant" && any) Control(out, kEndSampling);
    }
    if (!effort_done) EmitEffort(out, instruction);
    return true;
}

std::size_t ParseNibblingToolCalls(std::string_view text,
                                   std::vector<ToolCall> &out_calls)
{
    return ParseInklingToolCalls(text, out_calls);
}

}  // namespace lsxcommon
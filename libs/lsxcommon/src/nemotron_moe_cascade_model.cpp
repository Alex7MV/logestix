#include "nemotron_moe_cascade_model.h"

#include "nemotron_moe_cascade_constants.h"

#include "lsxcommon/log.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/nemotron_moe_cascade_load.h"
#include "lsxcommon/prompt_framing.h"
#include "lsxcommon/qwen_tool_format.h"
#include "lsxcommon/tool_format.h"
#include "lsxnetwork/json_escape.h"

#include <simdjson.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

#include <charconv>
#include <string>
#include <string_view>
#include <vector>

namespace lsxcommon {

const std::string NemotronCascadeModel::kType =
    nemotron_cascade::frozen::kType;

NemotronCascadeModel::NemotronCascadeModel(ModelInitConfig cfg)
    : NemotronModelBase(std::move(cfg))
{
}

NemotronCascadeModel::~NemotronCascadeModel()
{
    Unload();
}

gpu::InferenceResult NemotronCascadeModel::Infer(const ModelRequest &req)
{
    // Model independence: this model's own kernel-routing policy for the
    // duration of the call.
    lsx_nvfp4::LsxFastMathScope scope(EffectiveFastMathMode(cfg_));
    return RunInferShared(req);
}

bool NemotronCascadeModel::LoadAndValidateIndex(std::string &error)
{
    if (!nemotron_cascade::LoadNemotronCascadeIndex(cfg_.model_path, idx_,
                                                   error))
        return false;
    return true;
}

namespace {

using lsxnetwork::json::JsonEscape;

std::string_view TrimAscii(std::string_view s)
{
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                          s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                          s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

// Python's str()/json.dumps() spelling for the non-string scalar branches of
// the Jinja template (`|string`). JSON uses lowercase true/false; Python's
// `str(True)` is capitalised, which is what the template emits for a bare
// tool-call argument.
void AppendPythonString(std::string &out, simdjson::dom::element e)
{
    using simdjson::dom::element_type;
    switch (e.type()) {
    case element_type::STRING:
        out += std::string(e.get_string().value_unsafe());
        return;
    case element_type::BOOL:
        out += e.get_bool().value_unsafe() ? "True" : "False";
        return;
    case element_type::INT64:
        out += std::to_string(e.get_int64().value_unsafe());
        return;
    case element_type::UINT64:
        out += std::to_string(e.get_uint64().value_unsafe());
        return;
    case element_type::DOUBLE: {
        const double v = e.get_double().value_unsafe();
        char buf[40];
        const auto res =
            std::to_chars(buf, buf + sizeof(buf), v,
                          std::chars_format::general);
        const std::string_view text(
            buf, static_cast<size_t>(res.ptr - buf));
        if (res.ec != std::errc() ||
            text.find_first_of(".eEn") != std::string_view::npos)
            out += text;
        else
            out += std::string(text) + ".0";
        return;
    }
    case element_type::NULL_VALUE:
        out += "None";
        return;
    default:
        // Mappings/arrays are handled by AppendJinjaJson by the caller.
        return;
    }
}

// Jinja `tojson`: json.dumps(obj, ensure_ascii=False), i.e. ", " / ": "
// separators and lowercase JSON booleans.
void AppendJinjaJson(std::string &out, simdjson::dom::element e)
{
    using simdjson::dom::element_type;
    switch (e.type()) {
    case element_type::OBJECT: {
        out += "{";
        bool first = true;
        for (auto [k, v] : e.get_object()) {
            if (!first) out += ", ";
            first = false;
            out += "\"" + JsonEscape(k) + "\": ";
            AppendJinjaJson(out, v);
        }
        out += "}";
        return;
    }
    case element_type::ARRAY: {
        out += "[";
        bool first = true;
        for (auto v : e.get_array()) {
            if (!first) out += ", ";
            first = false;
            AppendJinjaJson(out, v);
        }
        out += "]";
        return;
    }
    case element_type::STRING:
        out += "\"" +
               JsonEscape(std::string(e.get_string().value_unsafe())) + "\"";
        return;
    case element_type::BOOL:
        out += e.get_bool().value_unsafe() ? "true" : "false";
        return;
    case element_type::INT64:
        out += std::to_string(e.get_int64().value_unsafe());
        return;
    case element_type::UINT64:
        out += std::to_string(e.get_uint64().value_unsafe());
        return;
    case element_type::DOUBLE: {
        const double v = e.get_double().value_unsafe();
        char buf[40];
        const auto res =
            std::to_chars(buf, buf + sizeof(buf), v,
                          std::chars_format::general);
        const std::string_view text(
            buf, static_cast<size_t>(res.ptr - buf));
        if (res.ec != std::errc() ||
            text.find_first_of(".eEn") != std::string_view::npos)
            out += text;
        else
            out += std::string(text) + ".0";
        return;
    }
    case element_type::NULL_VALUE:
        out += "null";
        return;
    default:
        return;
    }
}

bool Handled(std::string_view key,
             const std::vector<std::string_view> &handled)
{
    for (auto h : handled)
        if (h == key) return true;
    return false;
}

// chat_template.jinja's render_extra_keys macro.
void RenderExtraKeys(std::string &out, simdjson::dom::object obj,
                     const std::vector<std::string_view> &handled)
{
    for (auto [k, v] : obj) {
        if (Handled(k, handled)) continue;
        out += "\n<" + std::string(k) + ">";
        if (v.type() == simdjson::dom::element_type::OBJECT ||
            v.type() == simdjson::dom::element_type::ARRAY)
            AppendJinjaJson(out, v);
        else
            AppendPythonString(out, v);
        out += "</" + std::string(k) + ">";
    }
}

std::string RenderToolDeclaration(const ToolSpec &t)
{
    std::string o = "\n<function>\n<name>" + t.name + "</name>";
    if (!t.description.empty())
        o += "\n<description>" +
             std::string(TrimAscii(t.description)) + "</description>";
    o += "\n<parameters>";
    simdjson::dom::parser parser;
    simdjson::dom::element params;
    const simdjson::padded_string padded(t.parameters_json);
    if (!t.parameters_json.empty() &&
        parser.parse(padded).get(params) == simdjson::SUCCESS &&
        params.type() == simdjson::dom::element_type::OBJECT) {
        simdjson::dom::element props;
        if (params["properties"].get(props) == simdjson::SUCCESS &&
            props.type() == simdjson::dom::element_type::OBJECT) {
            for (auto [name, fields] : props.get_object()) {
                o += "\n<parameter>\n<name>" + std::string(name) +
                     "</name>";
                std::string_view type;
                if (fields["type"].get_string().get(type) ==
                    simdjson::SUCCESS) {
                    o += "\n<type>" + std::string(type) + "</type>";
                }
                std::string_view desc;
                if (fields["description"].get_string().get(desc) ==
                    simdjson::SUCCESS) {
                    o += "\n<description>" +
                         std::string(TrimAscii(desc)) + "</description>";
                }
                simdjson::dom::element en;
                if (fields["enum"].get(en) == simdjson::SUCCESS) {
                    o += "\n<enum>";
                    AppendJinjaJson(o, en);
                    o += "</enum>";
                }
                if (fields.type() == simdjson::dom::element_type::OBJECT) {
                    RenderExtraKeys(
                        o, fields.get_object(),
                        {"name", "type", "description", "enum"});
                }
                o += "\n</parameter>";
            }
        }
        RenderExtraKeys(o, params.get_object(),
                        {"type", "properties", "required"});
        simdjson::dom::element req;
        if (params["required"].get(req) == simdjson::SUCCESS) {
            o += "\n<required>";
            AppendJinjaJson(o, req);
            o += "</required>";
        }
    }
    o += "\n</parameters>\n</function>";
    return o;
}

constexpr const char *kNemotronCascadeToolInstructions =
    "\n\nIf you choose to call a function ONLY reply in the following format "
    "with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second "
    "parameter\nthat can span\nmultiple lines\n</parameter>\n"
    "</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner "
    "<function=...></function> block must be nested within "
    "<tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural "
    "language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like "
    "normal with your current knowledge and do not tell the user about "
    "function calls\n"
    "</IMPORTANT>";

const std::vector<std::string_view> &CascadeMarkers()
{
    static const std::vector<std::string_view> kMarkers = {
        "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>", "<think>", "</think>",
    };
    return kMarkers;
}

std::string EscapeContent(std::string_view s)
{
    return tools::NeutralizeControlMarkers(s, CascadeMarkers());
}

// Assistant history legitimately contains the checkpoint's own
// `<think>…</think>` delimiters (the template renders them verbatim); only the
// ChatML/tool control markers are neutralized so a history turn cannot forge a
// new role or tool call.
std::string EscapeAssistantContent(std::string_view s)
{
    static const std::vector<std::string_view> kMarkers = {
        "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
    };
    return tools::NeutralizeControlMarkers(s, kMarkers);
}

}  // namespace

bool NemotronCascadeModel::RenderNemotronCascadeConversation(
    const ChatConversation &conv, std::string &out)
{
    out.clear();
    const bool first_system =
        !conv.messages.empty() && conv.messages[0].role == "system";
    const bool has_tools = !conv.tools.empty();

    // The template always defines system_message (empty when the caller did
    // not supply one) and therefore always opens a system turn.
    out += "<|im_start|>system\n";
    if (first_system) out += EscapeContent(conv.messages[0].content);
    if (has_tools) {
        if (first_system && !conv.messages[0].content.empty()) out += "\n\n";
        out += "# Tools\n\nYou have access to the following functions:\n\n"
               "<tools>";
        for (const ToolSpec &t : conv.tools) out += RenderToolDeclaration(t);
        out += "\n</tools>";
        out += kNemotronCascadeToolInstructions;
    }
    out += "<|im_end|>\n";

    simdjson::dom::parser parser;
    bool in_tool_turn = false;
    for (size_t i = first_system ? 1 : 0; i < conv.messages.size(); ++i) {
        const ChatMessage &m = conv.messages[i];
        if (m.role == "system") {
            out += "<|im_start|>system\n" + EscapeContent(m.content) +
                   "<|im_end|>\n";
        } else if (m.role == "user") {
            out += "<|im_start|>user\n" + EscapeContent(m.content) +
                   "<|im_end|>\n";
        } else if (m.role == "assistant") {
            const std::string raw = m.content;
            const bool has_think =
                raw.find("<think>") != std::string::npos ||
                raw.find("</think>") != std::string::npos;
            std::string content = EscapeAssistantContent(raw);
            if (!has_think) content = "<think></think>" + content;
            const std::string trimmed(TrimAscii(content));
            out += "<|im_start|>assistant\n";
            if (!m.tool_calls.empty()) {
                if (!trimmed.empty()) out += trimmed + "\n";
                else out += "<think></think>";
                for (const ToolCall &c : m.tool_calls) {
                    out += "<tool_call>\n<function=" + EscapeContent(c.name) +
                           ">\n";
                    if (!c.arguments_json.empty()) {
                        simdjson::dom::element args;
                        const simdjson::padded_string padded(c.arguments_json);
                        if (parser.parse(padded).get(args) ==
                                simdjson::SUCCESS &&
                            args.type() ==
                                simdjson::dom::element_type::OBJECT) {
                            for (auto [k, v] : args.get_object()) {
                                out += "<parameter=" + std::string(k) + ">\n";
                                if (v.type() ==
                                    simdjson::dom::element_type::STRING) {
                                    out += EscapeContent(std::string(
                                        v.get_string().value_unsafe()));
                                } else if (
                                    v.type() ==
                                        simdjson::dom::element_type::OBJECT ||
                                    v.type() ==
                                        simdjson::dom::element_type::ARRAY) {
                                    AppendJinjaJson(out, v);
                                } else {
                                    AppendPythonString(out, v);
                                }
                                out += "\n</parameter>\n";
                            }
                        }
                    }
                    out += "</function>\n</tool_call>\n";
                }
            } else {
                out += trimmed;
            }
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (!in_tool_turn) {
                out += "<|im_start|>tool\n";
                in_tool_turn = true;
            }
            out += "<tool_response>\n" + EscapeContent(m.content) +
                   "\n</tool_response>\n";
            const bool next_is_tool =
                i + 1 < conv.messages.size() &&
                conv.messages[i + 1].role == "tool";
            if (!next_is_tool) {
                out += "<|im_end|>\n";
                in_tool_turn = false;
            }
        } else {
            return false;
        }
    }

    // enable_thinking defaults to true; the Cascade template emits `<think>`
    // with NO trailing newline (the Lightning sibling emits "<think>\n").
    out += "<|im_start|>assistant\n<think>";
    return true;
}

bool NemotronCascadeModel::BuildPromptInputIds(
    const ArrowTokenizerDb &tok, std::string_view raw_prompt,
    std::vector<int32_t> &out_ids) const
{
    ChatConversation conv;
    conv.messages.push_back({"user", std::string(raw_prompt), "", {}});
    std::string frame;
    if (!RenderNemotronCascadeConversation(conv, frame)) return false;
    if (AppendQwenChatIds(tok, frame, out_ids, /*leading_bos=*/true))
        return true;
    return prompt::EncodeRawPrompt(tok, frame, out_ids);
}

bool NemotronCascadeModel::BuildConversationInputIds(
    const ArrowTokenizerDb &tok, const ChatConversation &conv,
    std::vector<int32_t> &out_ids) const
{
    std::string text;
    if (!RenderNemotronCascadeConversation(conv, text)) return false;
    if (AppendQwenChatIds(tok, text, out_ids, /*leading_bos=*/true))
        return true;
    return prompt::EncodeRawPrompt(tok, text, out_ids);
}

bool NemotronCascadeModel::ParseToolCalls(
    const ArrowTokenizerDb &tok, const std::vector<int32_t> &gen_tokens,
    std::vector<ToolCall> &out_calls) const
{
    return ParseQwenTokenCalls(tok, gen_tokens, out_calls);
}

}  // namespace lsxcommon
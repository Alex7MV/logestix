#include "lsxcommon/mellum_moe_tool_format.h"

#include "lsxcommon/log.h"
#include "lsxcommon/tool_format.h"

#include <absl/strings/str_cat.h>

#include <algorithm>
#include <cstring>

namespace lsxcommon {
namespace mellum {
namespace {

// Appends one control marker as its OWN vocabulary id. A marker the tokenizer
// cannot resolve is a broken artifact: every call site turns that into a false
// return rather than BPE-encoding the marker as text (which would produce a
// different id stream than the reference tokenizer and silently degrade the
// frame).
bool PushMarker(const ArrowTokenizerDb &tok, const char *text,
                std::vector<int32_t> &out)
{
    const int32_t id =
        arrow_tokenizer_lookup(tok, text, std::strlen(text));
    if (id < 0) {
        log::error(absl::StrCat("[mellum-tool] tokenizer has no marker '", text,
                                "'"));
        return false;
    }
    out.push_back(id);
    return true;
}

// BPE-encodes free text (markers are pushed by id, never through here).
bool PushText(const ArrowTokenizerDb &tok, std::string_view text,
              std::vector<int32_t> &out)
{
    if (text.empty()) return true;
    std::vector<int32_t> buf(text.size() + 16);
    size_t n = buf.size();
    for (int attempt = 0; attempt < 6; ++attempt) {
        const int32_t rc = arrow_tokenizer_encode(tok, text.data(), text.size(),
                                                 buf.data(), &n);
        if (rc >= 0) {
            out.insert(out.end(), buf.begin(), buf.begin() + n);
            return true;
        }
        if (rc != -2) return false;   // -1 malformed, -3 unknown byte
        buf.resize(n);
    }
    return false;
}

// The template's normalize_content: a string is used verbatim, a list of parts
// concatenates its text parts.
std::string ContentOf(const ChatMessage &m) { return m.content; }

std::string ToolCallsJson(const ChatMessage &m) { return {}; }

bool RenderToolCall(const ArrowTokenizerDb &tok, const ToolCall &call,
                    std::vector<int32_t> &out)
{
    if (!PushMarker(tok, "<tool_call>", out)) return false;
    if (!PushText(tok, "\n", out)) return false;
    // The template writes the object with the name double-quoted and the
    // arguments as JSON (a string is emitted verbatim, an object via tojson).
    std::string obj = "{\"name\": \"" + call.name + "\", \"arguments\": ";
    if (!call.arguments_json.empty() && call.arguments_json.front() == '"')
        obj += call.arguments_json;             // already a JSON string
    else if (!call.arguments_json.empty())
        obj += call.arguments_json;
    else
        obj += "{}";
    obj += "}";
    if (!PushText(tok, obj, out)) return false;
    if (!PushText(tok, "\n", out)) return false;
    return PushMarker(tok, "</tool_call>", out);
}

// The template's tool section, injected into the system turn. `<tools>` is
// ordinary text; the instruction paragraph is the template's own wording.
bool RenderToolsSection(const ArrowTokenizerDb &tok,
                        const std::vector<ToolSpec> &tools,
                        std::vector<int32_t> &out)
{
    const std::string head =
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML "
        "tags:\n<tools>";
    if (!PushText(tok, head, out)) return false;
    for (const ToolSpec &t : tools) {
        const std::string line =
            "\n{\"type\": \"function\", \"function\": {\"name\": \"" + t.name +
            "\", \"description\": \"" + t.description + "\", \"parameters\": " +
            (t.parameters_json.empty() ? std::string("{}") : t.parameters_json) +
            "}}";
        if (!PushText(tok, line, out)) return false;
    }
    const std::string tail =
        "\n</tools>\n\n"
        "For each function call, return a json object with function name and "
        "arguments within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n{\"name\": <function-name>, \"arguments\": "
        "<args-json-object>}\n</tool_call>";
    return PushText(tok, tail, out);
}

} // namespace

bool RenderMellumConversation(const ArrowTokenizerDb &tok,
                              const ChatConversation &conv,
                              bool enable_thinking,
                              std::vector<int32_t> &out_ids)
{
    out_ids.clear();
    if (conv.messages.empty()) return false;

    const bool has_tools = !conv.tools.empty();
    const bool first_is_system = conv.messages.front().role == "system";

    // ── System turn ──
    if (has_tools) {
        if (!PushMarker(tok, "<|im_start|>", out_ids)) return false;
        if (!PushText(tok, "system\n", out_ids)) return false;
        if (first_is_system) {
            if (!PushText(tok, ContentOf(conv.messages.front()), out_ids))
                return false;
            if (!PushText(tok, "\n\n", out_ids)) return false;
        }
        if (!RenderToolsSection(tok, conv.tools, out_ids)) return false;
        if (!PushMarker(tok, "<|im_end|>", out_ids)) return false;
        if (!PushText(tok, "\n", out_ids)) return false;
    } else if (first_is_system) {
        if (!PushMarker(tok, "<|im_start|>", out_ids)) return false;
        if (!PushText(tok, "system\n", out_ids)) return false;
        if (!PushText(tok, ContentOf(conv.messages.front()), out_ids))
            return false;
        if (!PushMarker(tok, "<|im_end|>", out_ids)) return false;
        if (!PushText(tok, "\n", out_ids)) return false;
    }

    // ── Turns ──
    bool prev_was_tool = false;
    for (size_t i = 0; i < conv.messages.size(); ++i) {
        const ChatMessage &m = conv.messages[i];
        // The system turn was emitted above.
        if (m.role == "system" && i == 0) continue;

        if (m.role == "tool") {
            const bool first_tool = !prev_was_tool;
            const bool last_tool =
                i + 1 >= conv.messages.size() || conv.messages[i + 1].role != "tool";
            if (first_tool) {
                if (!PushMarker(tok, "<|im_start|>", out_ids)) return false;
                if (!PushText(tok, "user", out_ids)) return false;
            }
            if (!PushText(tok, "\n", out_ids)) return false;
            if (!PushMarker(tok, "<tool_response>", out_ids)) return false;
            if (!PushText(tok, "\n", out_ids)) return false;
            if (!PushText(tok, ContentOf(m), out_ids)) return false;
            if (!PushText(tok, "\n", out_ids)) return false;
            if (!PushMarker(tok, "</tool_response>", out_ids)) return false;
            if (last_tool) {
                if (!PushMarker(tok, "<|im_end|>", out_ids)) return false;
                if (!PushText(tok, "\n", out_ids)) return false;
            }
            prev_was_tool = true;
            continue;
        }
        prev_was_tool = false;

        if (!PushMarker(tok, "<|im_start|>", out_ids)) return false;
        if (!PushText(tok, m.role + "\n", out_ids)) return false;

        if (m.role == "assistant") {
            // The template splits content on </think>: the prefix is reasoning
            // and is re-rendered inside the think block; the suffix is the
            // answer. A message with no think block renders as plain content.
            std::string reasoning, content = ContentOf(m);
            const auto close = content.find("</think>");
            if (close != std::string::npos) {
                std::string head = content.substr(0, close);
                const auto open = head.rfind("<think>");
                reasoning = open == std::string::npos
                                ? head
                                : head.substr(open + std::strlen("<think>"));
                // strip a leading '\n' and trailing '\n'
                if (!reasoning.empty() && reasoning.front() == '\n')
                    reasoning.erase(0, 1);
                while (!reasoning.empty() && reasoning.back() == '\n')
                    reasoning.pop_back();
                content = content.substr(close + std::strlen("</think>"));
                while (!content.empty() && content.front() == '\n')
                    content.erase(0, 1);
            }
            const bool last_turn = i + 1 >= conv.messages.size();
            if (!reasoning.empty() || (last_turn && !m.tool_calls.empty())) {
                if (!PushMarker(tok, "<think>", out_ids)) return false;
                if (!PushText(tok, "\n", out_ids)) return false;
                if (!PushText(tok, reasoning, out_ids)) return false;
                if (!PushText(tok, "\n", out_ids)) return false;
                if (!PushMarker(tok, "</think>", out_ids)) return false;
                if (!PushText(tok, "\n\n", out_ids)) return false;
                if (!PushText(tok, content, out_ids)) return false;
            } else {
                if (!PushText(tok, content, out_ids)) return false;
            }
            if (!m.tool_calls.empty()) {
                bool first = true;
                for (const ToolCall &c : m.tool_calls) {
                    if (!first || !content.empty()) {
                        if (!PushText(tok, "\n", out_ids)) return false;
                    }
                    first = false;
                    if (!RenderToolCall(tok, c, out_ids)) return false;
                }
            }
        } else {
            if (!PushText(tok, ContentOf(m), out_ids)) return false;
        }

        if (!PushMarker(tok, "<|im_end|>", out_ids)) return false;
        if (!PushText(tok, "\n", out_ids)) return false;
    }

    // ── Generation prompt ──
    if (!PushMarker(tok, "<|im_start|>", out_ids)) return false;
    if (!PushText(tok, "assistant\n", out_ids)) return false;
    if (!enable_thinking) {
        if (!PushMarker(tok, "<think>", out_ids)) return false;
        if (!PushText(tok, "\n\n", out_ids)) return false;
        if (!PushMarker(tok, "</think>", out_ids)) return false;
        if (!PushText(tok, "\n\n", out_ids)) return false;
    }
    return true;
}

std::vector<ToolCall> ParseMellumToolCalls(const ArrowTokenizerDb &tok,
                                           const std::vector<int32_t> &gen)
{
    std::vector<ToolCall> calls;
    if (gen.empty()) return calls;
    std::string text(4096, '\0');
    for (int attempt = 0; attempt < 8; ++attempt) {
        size_t cap = text.size();
        const int32_t rc = arrow_tokenizer_decode(tok, gen.data(), gen.size(),
                                                 text.data(), &cap);
        if (rc == 0) {
            text.resize(cap);
            calls = tools::ParseToolCallsText(text);
            if (calls.empty()) calls = tools::ParseBareToolCallJson(text);
            return calls;
        }
        if (rc == -2 && cap > text.size() && cap <= (1u << 20)) {
            text.resize(cap);
            continue;
        }
        break;
    }
    return calls;
}

} // namespace mellum
} // namespace lsxcommon

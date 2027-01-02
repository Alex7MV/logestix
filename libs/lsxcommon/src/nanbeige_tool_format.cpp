#include "lsxcommon/nanbeige_tool_format.h"

#include <lsxnetwork/json_escape.h>
#include <simdjson.h>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

#include "lsxcommon/log.h"
#include "lsxcommon/qwen_tool_format.h"
#include "lsxcommon/tool_format.h"

namespace lsxcommon {
namespace nanbeige {
namespace {

using lsxnetwork::json::JsonEscape;

constexpr const char *kMarkers[] = {
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>",
    "</think>",     "<tool_call>", "</tool_call>",
};

constexpr const char *kDefaultSystem =
    "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。";

constexpr const char *kToolSystem =
    "你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，"
    "你需要进行一个或多个函数/工具调用以实现目的，请尽量尝试探索通过工具解决问题。"
    "\n如果没有一个函数可以使用，请直接使用自然语言回复用户。\n如果给定的问题缺少"
    "函数所需的参数，请使用自然语言进行提问，向用户询问必要信息。\n如果调用结果已经"
    "足够回答用户问题，请对历史结果进行总结，使用自然语言回复用户。";

constexpr const char *kToolsInstructions =
    "# Tools\n\nYou may call one or more functions to assist with the user query."
    "\n\nYou are provided with function signatures within <tools></tools> XML tags:"
    "\n<tools>";

constexpr const char *kXmlExamples =
    "\n</tools>\n\nFor each function call, output the function name and arguments "
    "within the following XML format:\n"
    "<tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
    "that can span\nmultiple lines\n</parameter>\n"
    "</function>\n</tool_call><|im_end|>\n";

std::string_view Trim(std::string_view s)
{
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                          s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() &&
           (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' ||
            s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

const std::vector<std::string_view> &NeutralizeSet()
{
    static const std::vector<std::string_view> m = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
        "<tool_call>",  "</tool_call>", "<tool_response>", "</tool_response>",
    };
    return m;
}

std::string SafeRaw(std::string_view s)
{
    return tools::NeutralizeControlMarkers(s, NeutralizeSet());
}

void AppendJinjaJson(std::string &out, simdjson::dom::element e);

void AppendJinjaString(std::string &out, std::string_view s)
{
    out.push_back('"');
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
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
                out.push_back(ch);
            }
        }
    }
    out.push_back('"');
}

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
            AppendJinjaString(out, k);
            out += ": ";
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
        AppendJinjaString(out, e.get_string().value_unsafe());
        return;
    case element_type::BOOL:
        out += e.get_bool().value_unsafe() ? "true" : "false";
        return;
    case element_type::NULL_VALUE:
        out += "null";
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
            std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::general);
        std::string_view text(buf, static_cast<size_t>(res.ptr - buf));
        if (res.ec != std::errc() ||
            text.find_first_of(".eEn") != std::string_view::npos)
            out += text;
        else
            out += std::string(text) + ".0";
        return;
    }
    default:
        out += "null";
        return;
    }
}

// `{{ tool | tojson }}` with transformers' Jinja policy: insertion order
// preserved, ", " / ": " separators, UTF-8 unescaped.
void AppendToolJson(std::string &out, const ToolSpec &t, simdjson::dom::parser &p)
{
    out += "{\"type\": \"function\", \"function\": {\"name\": ";
    AppendJinjaString(out, SafeRaw(t.name));
    out += ", \"description\": ";
    AppendJinjaString(out, SafeRaw(t.description));
    out += ", \"parameters\": ";
    simdjson::dom::element params;
    const simdjson::padded_string padded(SafeRaw(t.parameters_json));
    if (t.parameters_json.empty() ||
        p.parse(padded).get(params) != simdjson::SUCCESS)
        out += "{}";
    else
        AppendJinjaJson(out, params);
    out += "}}";
}

struct AssistantParts {
    std::string content;
    std::string reasoning;
};

AssistantParts SplitAssistant(std::string_view raw)
{
    std::string content(raw);
    std::string reasoning;
    const size_t close = content.find("</think>");
    if (close != std::string::npos) {
        std::string before = content.substr(0, close);
        // rstrip('\n')
        while (!before.empty() && before.back() == '\n') before.pop_back();
        const size_t open = before.rfind("<think>");
        if (open != std::string::npos) before = before.substr(open + 7);
        while (!before.empty() && before.front() == '\n') before.erase(0, 1);
        reasoning = before;
        // split('</think>')[-1].lstrip('\n').rstrip('\n')
        const size_t last = content.rfind("</think>");
        content = content.substr(last + 8);
        while (!content.empty() && content.front() == '\n') content.erase(0, 1);
        while (!content.empty() && content.back() == '\n') content.pop_back();
    }
    AssistantParts out;
    out.content = std::string(Trim(content));
    out.reasoning = std::string(Trim(reasoning));
    return out;
}

void AppendAssistantCalls(std::string &out, const std::string &content,
                          const std::vector<ToolCall> &calls,
                          simdjson::dom::parser &parser)
{
    bool first = true;
    for (const ToolCall &c : calls) {
        if (first) {
            if (!content.empty())
                out += "\n\n<tool_call>\n<function=";
            else
                out += "<tool_call>\n<function=";
            first = false;
        } else {
            out += "\n<tool_call>\n<function=";
        }
        out += SafeRaw(c.name);
        out += ">\n";
        simdjson::dom::element args;
        const simdjson::padded_string padded(c.arguments_json);
        if (!c.arguments_json.empty() &&
            parser.parse(padded).get(args) == simdjson::SUCCESS &&
            args.type() == simdjson::dom::element_type::OBJECT) {
            for (auto [k, v] : args.get_object()) {
                out += "<parameter=";
                out += SafeRaw(k);
                out += ">\n";
                if (v.type() == simdjson::dom::element_type::STRING)
                    out += SafeRaw(v.get_string().value_unsafe());
                else
                    AppendJinjaJson(out, v);
                out += "\n</parameter>\n";
            }
        }
        out += "</function>\n</tool_call>";
    }
}

} // namespace

bool RenderConversation(const ChatConversation &conv, std::string &out,
                        const RenderPolicy &policy)
{
    out.clear();
    const bool has_tools = !conv.tools.empty();
    const bool first_system =
        !conv.messages.empty() && conv.messages[0].role == "system";

    // The template resolves the last user query index for preserve_thinking.
    int last_query_index = static_cast<int>(conv.messages.size()) - 1;
    for (int i = static_cast<int>(conv.messages.size()) - 1; i >= 0; --i) {
        const ChatMessage &m = conv.messages[static_cast<size_t>(i)];
        if (m.role == "user" && !m.content.empty()) {
            const bool tool_resp =
                m.content.rfind("<tool_response>", 0) == 0 &&
                m.content.size() >= 15 &&
                m.content.compare(m.content.size() - 15, 15,
                                  "</tool_response>") == 0;
            if (!tool_resp) {
                last_query_index = i;
                break;
            }
        }
    }

    simdjson::dom::parser parser;

    if (has_tools) {
        out += "<|im_start|>system\n";
        if (first_system)
            out += SafeRaw(conv.messages[0].content) + "\n\n";
        else
            out += kToolSystem;
        out += kToolsInstructions;
        for (const ToolSpec &t : conv.tools) {
            out += "\n";
            AppendToolJson(out, t, parser);
        }
        out += kXmlExamples;
    } else {
        if (first_system)
            out += "<|im_start|>system\n" +
                   SafeRaw(conv.messages[0].content) + "<|im_end|>\n";
        else
            out += std::string("<|im_start|>system\n") + kDefaultSystem +
                   "<|im_end|>\n";
    }

    for (size_t mi = 0; mi < conv.messages.size(); ++mi) {
        const ChatMessage &m = conv.messages[mi];
        if (m.role == "system") {
            if (mi != 0) return false;
            continue;
        }
        if (m.role == "assistant") {
            const AssistantParts parts = SplitAssistant(SafeRaw(m.content));
            const std::string &content = parts.content;
            out += "<|im_start|>assistant\n";
            if (!policy.preserve_thinking &&
                static_cast<int>(mi) < last_query_index) {
                out += "<think>\n\n</think>\n\n" + content;
            } else {
                out += "<think>\n" + parts.reasoning + "\n</think>\n\n" +
                       content;
            }
            AppendAssistantCalls(out, content, m.tool_calls, parser);
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (mi == 0 || conv.messages[mi - 1].role != "tool")
                out += "<|im_start|>user";
            out += "\n<tool_response>\n" + SafeRaw(m.content) +
                   "\n</tool_response>";
            const bool next_is_tool =
                mi + 1 < conv.messages.size() &&
                conv.messages[mi + 1].role == "tool";
            if (!next_is_tool) out += "<|im_end|>\n";
        } else if (!m.role.empty()) {
            out += "<|im_start|>" + m.role + "\n" + SafeRaw(m.content) +
                   "<|im_end|>\n";
        }
    }

    out += "<|im_start|>assistant\n";
    out += policy.enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
    return true;
}

bool AppendChatIds(const ArrowTokenizerDb &tok, const std::string &text,
                   std::vector<int32_t> &out_ids)
{
    out_ids.clear();
    std::vector<std::string_view> marks;
    for (const char *s : kMarkers) marks.emplace_back(s);
    for (const auto &s : marks) {
        if (arrow_tokenizer_lookup(tok, s.data(), s.size()) < 0) {
            log::error(std::string("nanbeige tokenizer missing marker ") +
                       std::string(s));
            return false;
        }
    }
    std::sort(marks.begin(), marks.end(),
              [](std::string_view a, std::string_view b) {
                  return a.size() > b.size();
              });

    auto flush = [&](size_t begin, size_t end) -> bool {
        if (end <= begin) return true;
        const std::string_view run(text.data() + begin, end - begin);
        for (size_t cap = run.size() * 4 + 64; cap <= (1u << 20); cap *= 2) {
            std::vector<int32_t> buf(cap, 0);
            size_t enc_cap = cap;
            const int32_t n = arrow_tokenizer_encode(
                tok, run.data(), run.size(), buf.data(), &enc_cap);
            if (n == -2) continue;
            if (n < 0) return false;
            // The SP encoder prepends the checkpoint BOS; the frame already
            // supplies its own <|im_start|> markers.
            const size_t skip =
                (tok.bos_id >= 0 && n > 0 && buf[0] == tok.bos_id) ? 1 : 0;
            out_ids.insert(out_ids.end(), buf.begin() + static_cast<long>(skip),
                           buf.begin() + n);
            return true;
        }
        return false;
    };

    size_t i = 0, run = 0;
    while (i < text.size()) {
        bool matched = false;
        for (const auto &s : marks) {
            if (s.empty() || text.compare(i, s.size(), s) != 0) continue;
            if (!flush(run, i)) return false;
            const int32_t id =
                arrow_tokenizer_lookup(tok, s.data(), s.size());
            if (id < 0) return false;
            out_ids.push_back(id);
            i += s.size();
            run = i;
            matched = true;
            break;
        }
        if (!matched) ++i;
    }
    return flush(run, text.size());
}

bool ParseToolCalls(const ArrowTokenizerDb &tok,
                    const std::vector<int32_t> &gen_tokens,
                    std::vector<ToolCall> &out_calls)
{
    out_calls.clear();
    if (gen_tokens.empty()) return true;
    std::size_t cap = 4096;
    std::string text(cap, '\0');
    bool decoded = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        const int rc = arrow_tokenizer_decode(tok, gen_tokens.data(),
                                              gen_tokens.size(), text.data(),
                                              &cap);
        if (rc == 0) {
            text.resize(cap);
            decoded = true;
            break;
        }
        if (rc == -2 && cap > text.size() && cap <= (1u << 20)) {
            text.resize(cap);
            continue;
        }
        break;
    }
    if (!decoded) return false;
    out_calls = ParseQwenToolCallText(text);
    if (out_calls.empty()) out_calls = tools::ParseToolCallsText(text);
    if (out_calls.empty()) out_calls = tools::ParseBareToolCallJson(text);
    return true;
}

} // namespace nanbeige
} // namespace lsxcommon

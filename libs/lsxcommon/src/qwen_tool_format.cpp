#include "lsxcommon/qwen_tool_format.h"
#include <lsxnetwork/json_escape.h>

#include <simdjson.h>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <string>

#include "lsxcommon/tool_format.h"

namespace lsxcommon {
using lsxnetwork::json::JsonEscape;
namespace {
// Dedup phase 4: BPE append (cap 65536) is the shared lsxcommon::tools body.
using lsxcommon::tools::AppendEncoded;
inline bool AppendQwenEncoded(const ArrowTokenizerDb &tok, std::string_view text,
                              std::vector<int32_t> &ids)
{
    return AppendEncoded(tok, text, ids);
}

// Dedup phase 4: Jinja tojson string escaping is the shared lsxcommon::tools body.
using lsxcommon::tools::AppendJinjaString;

// Control sentinels injected as their own vocab ids.
constexpr const char *kQwenSentinels[] = {
    "<|im_start|>",   "<|im_end|>",     "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>", "<think>",   "</think>",
};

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

std::string QwenSerialize(simdjson::dom::element e);

std::string QwenSerialize(simdjson::dom::element e)
{
    using simdjson::dom::element_type;
    switch (e.type()) {
        case element_type::OBJECT: {
            std::string out = "{";
            bool first = true;
            for (auto [k, v] : e.get_object()) {
                if (!first) out += ",";
                first = false;
                out += "\"" + JsonEscape(k) + "\":" + QwenSerialize(v);
            }
            out += "}";
            return out;
        }
        case element_type::ARRAY: {
            std::string out = "[";
            bool first = true;
            for (auto v : e.get_array()) {
                if (!first) out += ",";
                first = false;
                out += QwenSerialize(v);
            }
            out += "]";
            return out;
        }
        case element_type::STRING:
            return "\"" + JsonEscape(e.get_string().value_unsafe()) + "\"";
        case element_type::INT64:
            return std::to_string(e.get_int64().value_unsafe());
        case element_type::UINT64:
            return std::to_string(e.get_uint64().value_unsafe());
        case element_type::DOUBLE: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g",
                          e.get_double().value_unsafe());
            return std::string(buf);
        }
        case element_type::BOOL:
            return e.get_bool().value_unsafe() ? "true" : "false";
        default:
            return "null";
    }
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
        // Python repr: the shortest round-trip spelling, with ".0" kept on an
        // integral value (json.dumps(1e5) is "100000.0", not "100000").
        const double v = e.get_double().value_unsafe();
        char buf[40];
        const auto res =
            std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::general);
        std::string_view text(buf, static_cast<size_t>(res.ptr - buf));
        if (res.ec != std::errc() || text.find_first_of(".eEn") !=
                                         std::string_view::npos)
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

} // namespace

namespace {
bool RenderQwen4Conversation(const ChatConversation &conv, std::string &out,
                             const QwenRenderPolicy &policy);
} // namespace

bool RenderQwenConversation(const ChatConversation &conv, std::string &out,
                            bool enable_thinking)
{
    return RenderQwenConversation(
        conv, out, QwenRenderPolicy{.enable_thinking = enable_thinking});
}

bool RenderQwenConversation(const ChatConversation &conv, std::string &out,
                            const QwenRenderPolicy &policy)
{
    if (policy.qwen4_wire) return RenderQwen4Conversation(conv, out, policy);
    out.clear();
    const bool enable_thinking = policy.enable_thinking;
    const bool has_tools = !conv.tools.empty();
    const bool first_system =
        !conv.messages.empty() && conv.messages[0].role == "system";
    // Untrusted content must never forge a control marker (prompt injection):
    // break any marker occurrence with a zero-width space before assembly.
    static const std::vector<std::string_view> kMarkers = [] {
        std::vector<std::string_view> m;
        for (const char *s : kQwenSentinels) m.emplace_back(s);
        return m;
    }();
    const auto esc_content = [](std::string_view s) {
        // `render_content(message.content)|trim` -- message content only.
        return tools::NeutralizeControlMarkers(TrimAscii(s), kMarkers);
    };
    // Tool definitions (`{{- tool | tojson }}`), parameter names and argument
    // values are rendered verbatim by every qwen template -- they are never
    // passed through render_content, so no trimming applies to them.
    const auto esc_verbatim = [](std::string_view s) {
        return tools::NeutralizeControlMarkers(s, kMarkers);
    };

    if (has_tools) {
        out += "<|im_start|>system\n";
        out +=
            "# Tools\n\nYou have access to the following functions:\n\n"
            "<tools>";
        simdjson::dom::parser tool_json_parser;
        for (const ToolSpec &t : conv.tools) {
            // `{{- tool | tojson }}`: json.dumps(obj, ensure_ascii=False), i.e.
            // ", " / ": " separators, rendered verbatim (no content trimming).
            out += "\n{\"type\": \"function\", \"function\": {\"name\": ";
            AppendJinjaString(out, esc_verbatim(t.name));
            out += ", \"description\": ";
            AppendJinjaString(out, esc_verbatim(t.description));
            out += ", \"parameters\": ";
            simdjson::dom::element params;
            const simdjson::padded_string padded(esc_verbatim(t.parameters_json));
            if (t.parameters_json.empty() ||
                tool_json_parser.parse(padded).get(params) !=
                    simdjson::SUCCESS)
                out += "{}";
            else
                AppendJinjaJson(out, params);
            out += "}}";
        }
        out +=
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the "
            "following format with NO suffix:\n\n"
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
            "- You may provide optional reasoning for your function call in "
            "natural language BEFORE the function call, but NOT after\n"
            "- If there is no function call available, answer the question "
            "like normal with your current knowledge and do not tell the user "
            "about function calls\n</IMPORTANT>";
        if (first_system && !esc_content(conv.messages[0].content).empty())
            out += "\n\n" + esc_content(conv.messages[0].content);
        out += "<|im_end|>\n";
    } else if (first_system) {
        const std::string content = esc_content(conv.messages[0].content);
        // 3.8 wraps its (tool-less) system turn in `{%- if content %}`; 3.5/3.6
        // emit the empty turn.
        if (!content.empty() || !policy.suppress_empty_system)
            out += "<|im_start|>system\n" + content + "<|im_end|>\n";
    }

    simdjson::dom::parser parser;
    bool in_tool_turn = false;
    for (size_t mi = 0; mi < conv.messages.size(); ++mi) {
        const ChatMessage &m = conv.messages[mi];
        if (m.role == "system") {
            // The Qwen template only permits a leading system message.
            if (mi != 0) return false;
            continue;
        }
        if (m.role == "user") {
            in_tool_turn = false;
            out += "<|im_start|>user\n" + esc_content(m.content) +
                   "<|im_end|>\n";
        } else if (m.role == "assistant") {
            in_tool_turn = false;
            // `content|trim` decides both the rendered body and the separator
            // before the first <tool_call>: whitespace-only content is empty to
            // the template, so it must be empty here too.
            const std::string content = esc_content(m.content);
            if (policy.history_think_block) {
                // 3.8 template: `assistant\n<think>\n{reasoning}\n</think>\n\n
                // {content}`. The engine never receives a history turn's
                // reasoning trace, so the empty form is the one rendered.
                out += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
                out += content;
            } else {
                out += "<|im_start|>assistant\n" + content;
            }
            bool first = true;
            for (const ToolCall &c : m.tool_calls) {
                if (first) {
                    out += content.empty()
                               ? "<tool_call>\n<function="
                               : "\n\n<tool_call>\n<function=";
                    first = false;
                } else {
                    out += "\n<tool_call>\n<function=";
                }
                out += esc_verbatim(c.name) + ">\n";
                if (!c.arguments_json.empty()) {
                    simdjson::dom::element args;
                    simdjson::padded_string padded(c.arguments_json);
                    if (parser.parse(padded).get(args) == simdjson::SUCCESS &&
                        args.type() ==
                            simdjson::dom::element_type::OBJECT) {
                        for (auto [k, v] : args.get_object()) {
                            out += "<parameter=";
                            out += esc_verbatim(k);
                            out += ">\n";
                            if (v.type() ==
                                simdjson::dom::element_type::STRING)
                                out += esc_verbatim(
                                    v.get_string().value_unsafe());
                            else
                                AppendJinjaJson(out, v);
                            out += "\n</parameter>\n";
                        }
                    }
                }
                out += "</function>\n</tool_call>";
            }
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            // A run of consecutive tool messages shares one user turn; only the
            // first opens <|im_start|>user and only the last closes <|im_end|>.
            if (!in_tool_turn) {
                out += "<|im_start|>user";
                in_tool_turn = true;
            }
            out += "\n<tool_response>\n" + esc_content(m.content) +
                   "\n</tool_response>";
            const bool next_is_tool =
                mi + 1 < conv.messages.size() &&
                conv.messages[mi + 1].role == "tool";
            if (!next_is_tool) {
                out += "<|im_end|>\n";
                in_tool_turn = false;
            }
        } else {
            return false;
        }
    }

    out += "<|im_start|>assistant\n<think>";
    out += enable_thinking ? "\n" : "\n\n</think>\n\n";
    return true;
}

namespace {

// ── Qwen4 (qwen4_moe) wire ───────────────────────────────────────────────────
// Byte-exact port of the checkpoint's tokenizer-compat/chat_template.jinja. It
// shares the escaping, marker neutralisation and tojson serialisation with the
// 3.x wire; what differs is the transcript shape (see QwenRenderPolicy).
std::string_view Q4Trim(std::string_view s) { return TrimAscii(s); }

const std::vector<std::string_view> &Q4Markers()
{
    static const std::vector<std::string_view> m = [] {
        std::vector<std::string_view> v;
        for (const char *s : kQwenSentinels) v.emplace_back(s);
        return v;
    }();
    return m;
}

std::string Q4Content(std::string_view s)
{
    // `render_content(message.content)|trim`, with control markers broken.
    return tools::NeutralizeControlMarkers(Q4Trim(s), Q4Markers());
}

std::string Q4Verbatim(std::string_view s)
{
    // Tool names, parameter names and argument values are rendered verbatim.
    return tools::NeutralizeControlMarkers(s, Q4Markers());
}

// One tool definition, as the template's `tool | tojson` renders it:
// {"type": "function", "function": {...}} with json.dumps default separators.
void Q4AppendTool(std::string &out, const ToolSpec &t, simdjson::dom::parser &p)
{
    out += "{\"type\": \"function\", \"function\": {\"name\": ";
    AppendJinjaString(out, Q4Verbatim(t.name));
    out += ", \"description\": ";
    AppendJinjaString(out, Q4Verbatim(t.description));
    out += ", \"parameters\": ";
    simdjson::dom::element params;
    const simdjson::padded_string padded(Q4Verbatim(t.parameters_json));
    if (t.parameters_json.empty() ||
        p.parse(padded).get(params) != simdjson::SUCCESS)
        out += "{}";
    else
        AppendJinjaJson(out, params);
    out += "}}";
}

// One `<tool_call>` block. The 4.x template emits no separator before the
// first call and no newline between `</tool_call>` and the next `<tool_call>`.
void Q4AppendCall(std::string &out, const ToolCall &c, simdjson::dom::parser &p)
{
    out += "<tool_call>\n<function=";
    out += Q4Verbatim(c.name);
    out += ">\n";
    if (!c.arguments_json.empty()) {
        simdjson::dom::element args;
        simdjson::padded_string padded(c.arguments_json);
        if (p.parse(padded).get(args) == simdjson::SUCCESS &&
            args.type() == simdjson::dom::element_type::OBJECT) {
            for (auto [k, v] : args.get_object()) {
                out += "<parameter=";
                out += Q4Verbatim(k);
                out += ">\n";
                if (v.type() == simdjson::dom::element_type::STRING)
                    out += Q4Verbatim(v.get_string().value_unsafe());
                else
                    AppendJinjaJson(out, v);
                out += "\n</parameter>\n";
            }
        }
    }
    out += "</function>\n</tool_call>";
}

bool RenderQwen4Conversation(const ChatConversation &conv, std::string &out,
                             const QwenRenderPolicy &policy)
{
    out.clear();
    const std::string effort =
        policy.reasoning_effort ? policy.reasoning_effort : "high";
    const bool thinking_off = effort == "off";
    simdjson::dom::parser parser;

    // ── the unconditional system turn ──
    out += "<|im_start|>system\nReasoning effort is set to " + effort + ".";
    if (!conv.tools.empty()) {
        out += "\n\n# Tools\n\nYou may call one or more functions to "
               "assist with the user query.\n\nYou are provided with "
               "function signatures within <tools></tools> XML tags:\n"
               "<tools>\n";
        for (const ToolSpec &t : conv.tools) {
            Q4AppendTool(out, t, parser);
            out += "\n";
        }
        out += "</tools>\n\nIf you choose to call a function, use exactly "
               "this format:\n"
               "<tool_call>\n<function={function-name}>\n"
               "<parameter={parameter-name}>\n{parameter-value}\n"
               "</parameter>\n</function>\n</tool_call>";
    }
    // The 4.x template does NOT fold the first system message into this
    // preamble turn: the preamble is the effort line plus the tools block, and
    // the system message is then rendered as its OWN turn by the message loop
    // (the 3.8 template did fold it in — that delta is why this is a separate
    // wire rather than a policy flag).
    out += "<|im_end|>\n";

    // ── messages, with the tool-result run ordering ──
    // The template collects a run of consecutive `tool` messages and sorts it
    // by the preceding assistant's call ids -- but only when EVERY result in
    // the run resolves. One missing/unknown id and the whole run keeps input
    // order.
    std::vector<std::string> call_ids;  // the most recent assistant's ids
    size_t mi = 0;
    while (mi < conv.messages.size()) {
        const ChatMessage &m = conv.messages[mi];
        if (m.role == "system" || m.role == "developer") {
            // `role = 'system' if message.role == 'developer' else role`.
            const char *role = "system";
            out += "<|im_start|>" + std::string(role) + "\n" +
                   Q4Content(m.content) + "<|im_end|>\n";
            call_ids.clear();
            ++mi;
            continue;
        }
        if (m.role == "user") {
            out += "<|im_start|>user\n" + Q4Content(m.content) +
                   "<|im_end|>\n";
            call_ids.clear();
            ++mi;
            continue;
        }
        if (m.role == "assistant") {
            const std::string content = Q4Content(m.content);
            out += "<|im_start|>assistant\n<think>";
            // The engine receives no history reasoning trace, so the empty form
            // is the one rendered: `<think></think>{content}`.
            out += "</think>";
            out += content;
            for (const ToolCall &c : m.tool_calls) Q4AppendCall(out, c, parser);
            out += "<|im_end|>\n";
            call_ids.clear();
            for (const ToolCall &c : m.tool_calls) call_ids.push_back(c.id);
            ++mi;
            continue;
        }
        if (m.role == "tool") {
            // Gather the run.
            size_t end = mi;
            while (end < conv.messages.size() &&
                   conv.messages[end].role == "tool")
                ++end;
            std::vector<size_t> order;
            order.reserve(end - mi);
            bool resolved = !call_ids.empty();
            std::vector<std::pair<size_t, size_t>> keyed;  // (position, index)
            for (size_t k = mi; k < end; ++k) {
                const std::string &cid = conv.messages[k].tool_call_id;
                size_t pos = call_ids.size();
                for (size_t j = 0; j < call_ids.size(); ++j)
                    if (!cid.empty() && call_ids[j] == cid) {
                        pos = j;
                        break;
                    }
                if (pos == call_ids.size()) {
                    resolved = false;
                    break;
                }
                keyed.emplace_back(pos, k);
            }
            if (resolved) {
                std::sort(keyed.begin(), keyed.end(),
                          [](const auto &a, const auto &b) {
                              return a.first < b.first;
                          });
                for (const auto &kv : keyed) order.push_back(kv.second);
            } else {
                for (size_t k = mi; k < end; ++k) order.push_back(k);
            }
            for (size_t k : order) {
                out += "<|im_start|>tool\n" +
                       Q4Content(conv.messages[k].content) + "\n<|im_end|>\n";
            }
            mi = end;
            continue;
        }
        return false;
    }

    // ── generation prompt ──
    out += "<|im_start|>assistant\n<think>";
    if (thinking_off) out += "</think>";
    return true;
}

} // namespace

std::vector<ToolCall> ParseQwenToolCallText(std::string_view text)
{
    std::vector<ToolCall> calls;
    simdjson::dom::parser parser;
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    constexpr std::string_view kFn = "<function=";
    constexpr std::string_view kFnEnd = "</function>";
    constexpr std::string_view kParam = "<parameter=";
    constexpr std::string_view kParamEnd = "</parameter>";
    size_t pos = 0;
    while (true) {
        const size_t b = text.find(kOpen, pos);
        if (b == std::string_view::npos) break;
        const size_t e = text.find(kClose, b + kOpen.size());
        if (e == std::string_view::npos) break;
        const std::string_view body =
            text.substr(b + kOpen.size(), e - (b + kOpen.size()));
        pos = e + kClose.size();

        // Canonical `<function=NAME>`; some checkpoints drop the `function=`
        // prefix and emit a bare `<NAME>` tag.
        size_t name_start, name_end;
        const size_t fb = body.find(kFn);
        if (fb != std::string_view::npos) {
            name_start = fb + kFn.size();
            name_end = body.find('>', name_start);
        } else {
            const size_t lt = body.find('<');
            if (lt == std::string_view::npos) continue;
            if (lt + 1 < body.size() && body[lt + 1] == '/') continue;
            name_start = lt + 1;
            name_end = body.find('>', name_start);
        }
        if (name_end == std::string_view::npos) continue;
        const std::string name(
            TrimAscii(body.substr(name_start, name_end - name_start)));
        if (name.empty()) continue;
        const size_t fe = body.find(kFnEnd, name_end);
        const size_t args_end = (fe == std::string_view::npos) ? body.size() : fe;
        const std::string_view region =
            body.substr(name_end + 1,
                        args_end > name_end + 1 ? args_end - (name_end + 1) : 0);

        std::string args = "{";
        bool first = true;
        size_t ap = 0;
        while (true) {
            const size_t pb = region.find(kParam, ap);
            if (pb == std::string_view::npos) break;
            const size_t kstart = pb + kParam.size();
            const size_t kend = region.find('>', kstart);
            if (kend == std::string_view::npos) break;
            const std::string key(
                TrimAscii(region.substr(kstart, kend - kstart)));
            const size_t vstart = kend + 1;
            const size_t vend = region.find(kParamEnd, vstart);
            if (vend == std::string_view::npos) break;
            const std::string_view raw =
                TrimAscii(region.substr(vstart, vend - vstart));
            ap = vend + kParamEnd.size();
            if (!first) args += ",";
            first = false;
            args += "\"" + JsonEscape(key) + "\":";
            // Preserve JSON types (numbers/objects); otherwise a string.
            // The Qwen XML format carries no string flag, so a string value
            // that is itself valid JSON (e.g. "42") is inherently ambiguous and
            // round-trips as that JSON type.
            simdjson::dom::element ev;
            simdjson::padded_string padded(raw);
            if (parser.parse(padded).get(ev) == simdjson::SUCCESS)
                args += QwenSerialize(ev);
            else
                args += "\"" + JsonEscape(raw) + "\"";
        }
        args += "}";
        ToolCall call;
        call.name = name;
        call.arguments_json = std::move(args);
        call.id = "call_" + std::to_string(calls.size());
        calls.push_back(std::move(call));
    }
    return calls;
}

bool QwenChatSentinelsPresent(const ArrowTokenizerDb &tok)
{
    return arrow_tokenizer_lookup(tok, "<|im_start|>", 12) >= 0 &&
           arrow_tokenizer_lookup(tok, "<|im_end|>", 10) >= 0;
}

bool AppendQwenChatIds(const ArrowTokenizerDb &tok, const std::string &text,
                       std::vector<int32_t> &out_ids, bool leading_bos)
{
    out_ids.clear();
    if (!QwenChatSentinelsPresent(tok)) return false;
    if (leading_bos) {
        if (tok.bos_id < 0) return false;
        out_ids.push_back(tok.bos_id);
    }
    size_t i = 0;
    size_t run = 0;
    auto flush = [&](size_t end) -> bool {
        if (end > run &&
            !AppendQwenEncoded(tok,
                               std::string_view(text).substr(run, end - run),
                               out_ids))
            return false;
        return true;
    };
    while (i < text.size()) {
        bool matched = false;
        for (const char *s : kQwenSentinels) {
            const size_t n = std::strlen(s);
            if (text.compare(i, n, s) == 0) {
                if (!flush(i)) return false;
                const int32_t id = arrow_tokenizer_lookup(tok, s, n);
                if (id < 0) return false;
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

bool ParseQwenTokenCalls(const ArrowTokenizerDb &tok,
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

} // namespace lsxcommon

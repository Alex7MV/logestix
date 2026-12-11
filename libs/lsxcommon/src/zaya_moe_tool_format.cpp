#include "lsxcommon/zaya_moe_tool_format.h"

#include "lsxcommon/tool_format.h"

#include <simdjson.h>

#include <charconv>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <system_error>

namespace lsxcommon {
namespace zaya {
namespace {

// Control markers (chat_template.jinja literals).
constexpr const char *kBos = "<bos>";
constexpr const char *kImStart = "<|im_start|>";
constexpr const char *kImEnd = "<|im_end|>";
constexpr const char *kThinkBegin = "<think>";
constexpr const char *kThinkEnd = "</think>";
constexpr const char *kToolsBegin = "<tools>";
constexpr const char *kToolsEnd = "</tools>";
constexpr const char *kToolCallBegin = "<zyphra_tool_call>";
constexpr const char *kToolCallEnd = "</zyphra_tool_call>";
constexpr const char *kFunctionBegin = "<function=";
constexpr const char *kFunctionEnd = "</function>";
constexpr const char *kParameterBegin = "<parameter=";
constexpr const char *kParameterEnd = "</parameter>";
constexpr const char *kToolResponseBegin = "<zyphra_tool_response>";
constexpr const char *kToolResponseEnd = "</zyphra_tool_response>";
constexpr const char *kEndOfText = "<|endoftext|>";

// Markers the tokenizer may carry as single added tokens. Free text between
// them is BPE-encoded; every one of them must be present for the codec to run.
constexpr const char *kSentinels[] = {
    kBos, kImStart, kImEnd, kThinkBegin, kThinkEnd, kToolsBegin, kToolsEnd,
    kToolCallBegin, kToolCallEnd, kToolResponseBegin, kToolResponseEnd,
    kEndOfText,
};

constexpr const char *kRequiredSentinels[] = {kBos, kImStart, kImEnd,
                                             kThinkBegin, kThinkEnd};

// The template's instruction block, verbatim.
constexpr const char *kToolInstructions =
    "\n\nIf you choose to call a function ONLY reply in the following format "
    "with NO suffix:\n\n"
    "<zyphra_tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second "
    "parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n"
    "</zyphra_tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner "
    "<function=...></function> block must be nested within "
    "<zyphra_tool_call></zyphra_tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural "
    "language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal "
    "with your current knowledge and do not tell the user about function "
    "calls\n</IMPORTANT>";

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

bool StartsWith(std::string_view s, std::string_view prefix)
{
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

// Python `json.dumps(..., ensure_ascii=False)` string form: the quoting and
// escapes the template's `tojson` filter produces, non-ASCII kept raw.
void PyJsonString(std::string_view s, std::string &out)
{
    out += '"';
    for (char ch : s)
    {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c)
        {
        case '"': out += "\\\""; continue;
        case '\\': out += "\\\\"; continue;
        case '\b': out += "\\b"; continue;
        case '\f': out += "\\f"; continue;
        case '\n': out += "\\n"; continue;
        case '\r': out += "\\r"; continue;
        case '\t': out += "\\t"; continue;
        default: break;
        }
        if (c < 0x20)
        {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        }
        else
        {
            out += ch;
        }
    }
    out += '"';
}

// Python's repr(float), which json.dumps uses: shortest round-trip digits,
// fixed notation below 1e16 and down to 1e-4, scientific outside that band,
// and a trailing `.0` on a whole float. `std::to_chars(scientific)` supplies
// the shortest digits; the layout is Python's rule on top of them.
std::string PyFloat(double value)
{
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof(buf), value,
                                 std::chars_format::scientific);
    if (r.ec != std::errc()) return "0";
    const std::string sci(buf, r.ptr);
    const bool neg = !sci.empty() && sci.front() == '-';
    const size_t epos = sci.find('e');
    if (epos == std::string::npos) return sci;

    std::string digits;
    for (size_t i = neg ? 1 : 0; i < epos; ++i)
        if (sci[i] != '.') digits += sci[i];
    if (digits.empty()) digits = "0";

    int exp = 0;
    bool eneg = false;
    for (size_t i = epos + 1; i < sci.size(); ++i)
    {
        const char c = sci[i];
        if (c == '-') { eneg = true; continue; }
        if (c == '+') continue;
        exp = exp * 10 + (c - '0');
    }
    if (eneg) exp = -exp;

    std::string out;
    if (neg) out += '-';
    if (exp < -4 || exp >= 16)
    {
        out += digits.front();
        if (digits.size() > 1)
        {
            out += '.';
            out.append(digits, 1, std::string::npos);
        }
        char ebuf[8];
        std::snprintf(ebuf, sizeof(ebuf), "%+03d", exp);
        out += 'e';
        out += ebuf;
    }
    else if (exp < 0)
    {
        out += "0.";
        out.append(static_cast<size_t>(-exp - 1), '0');
        out += digits;
    }
    else
    {
        const size_t integer = static_cast<size_t>(exp) + 1;
        if (digits.size() <= integer)
        {
            out += digits;
            out.append(integer - digits.size(), '0');
            out += ".0";
        }
        else
        {
            out.append(digits, 0, integer);
            out += '.';
            out.append(digits, integer, std::string::npos);
        }
    }
    return out;
}

// jinja's `tojson`: Python json.dumps defaults, i.e. ", " between items and
// ": " after an object key.
void PyJson(const simdjson::dom::element &v, std::string &out)
{
    switch (v.type())
    {
    case simdjson::dom::element_type::OBJECT:
    {
        out += '{';
        bool first = true;
        for (auto [k, val] : v.get_object())
        {
            if (!first) out += ", ";
            first = false;
            PyJsonString(k, out);
            out += ": ";
            PyJson(val, out);
        }
        out += '}';
        return;
    }
    case simdjson::dom::element_type::ARRAY:
    {
        out += '[';
        bool first = true;
        for (auto e : v.get_array())
        {
            if (!first) out += ", ";
            first = false;
            PyJson(e, out);
        }
        out += ']';
        return;
    }
    case simdjson::dom::element_type::STRING:
    {
        std::string_view s;
        if (v.get_string().get(s) != simdjson::SUCCESS) s = {};
        PyJsonString(s, out);
        return;
    }
    case simdjson::dom::element_type::INT64:
    {
        int64_t x = 0;
        const auto rc = v.get_int64().get(x);
        (void)rc;
        out += std::to_string(x);
        return;
    }
    case simdjson::dom::element_type::UINT64:
    {
        uint64_t x = 0;
        const auto rc = v.get_uint64().get(x);
        (void)rc;
        out += std::to_string(x);
        return;
    }
    case simdjson::dom::element_type::DOUBLE:
    {
        double d = 0.0;
        const auto rc = v.get_double().get(d);
        (void)rc;
        out += PyFloat(d);
        return;
    }
    case simdjson::dom::element_type::BOOL:
    {
        bool b = false;
        const auto rc = v.get_bool().get(b);
        (void)rc;
        out += b ? "true" : "false";
        return;
    }
    default: out += "null"; return;
    }
}

// `{{ value | string }}` for the tool-schema extra keys: Python str().
void PyStr(const simdjson::dom::element &v, std::string &out)
{
    switch (v.type())
    {
    case simdjson::dom::element_type::BOOL:
    {
        bool b = false;
        const auto rc = v.get_bool().get(b);
        (void)rc;
        out += b ? "True" : "False";
        return;
    }
    case simdjson::dom::element_type::STRING:
    {
        std::string_view s;
        if (v.get_string().get(s) != simdjson::SUCCESS) s = {};
        out += s;
        return;
    }
    case simdjson::dom::element_type::OBJECT:
    case simdjson::dom::element_type::ARRAY: PyJson(v, out); return;
    default: PyJson(v, out); return; // numbers and null
    }
}

bool IsSequenceOrMapping(const simdjson::dom::element &v)
{
    return v.type() == simdjson::dom::element_type::OBJECT ||
           v.type() == simdjson::dom::element_type::ARRAY;
}

// The template's `render_extra_keys` macro: unknown schema keys become their
// own XML fields; mappings/sequences go through `tojson`, everything else
// through `string`.
void RenderExtraKeys(const simdjson::dom::element &obj,
                     const std::vector<std::string_view> &handled,
                     std::string &out)
{
    if (obj.type() != simdjson::dom::element_type::OBJECT) return;
    for (auto [k, val] : obj.get_object())
    {
        bool skip = false;
        for (auto h : handled)
            if (k == h) skip = true;
        if (skip) continue;
        out += "\n<";
        out += k;
        out += '>';
        if (IsSequenceOrMapping(val))
            PyJson(val, out);
        else
            PyStr(val, out);
        out += "</";
        out += k;
        out += '>';
    }
}

struct ZayaTool {
    std::string name;
    std::string description;
    std::string parameters_json;  // JSON object
};

bool LoadTools(const std::string &tools_json, const ChatConversation &conv,
               std::vector<ZayaTool> &tools)
{
    tools.clear();
    if (tools_json.empty())
    {
        for (const auto &t : conv.tools)
            tools.push_back({t.name, t.description, t.parameters_json});
        return true;
    }
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(tools_json).get(doc) != simdjson::SUCCESS ||
        doc.type() != simdjson::dom::element_type::ARRAY)
        return false;
    for (auto entry : doc.get_array())
    {
        simdjson::dom::element fn = entry;
        if (entry.type() == simdjson::dom::element_type::OBJECT)
        {
            simdjson::dom::element inner;
            if (entry["function"].get(inner) == simdjson::SUCCESS &&
                inner.type() == simdjson::dom::element_type::OBJECT)
                fn = inner;
        }
        if (fn.type() != simdjson::dom::element_type::OBJECT) return false;
        ZayaTool tool;
        std::string_view sv;
        if (fn["name"].get_string().get(sv) != simdjson::SUCCESS) return false;
        tool.name = std::string(sv);
        if (fn["description"].get_string().get(sv) == simdjson::SUCCESS)
            tool.description = std::string(TrimAscii(sv));
        simdjson::dom::element params;
        if (fn["parameters"].get(params) == simdjson::SUCCESS &&
            params.type() == simdjson::dom::element_type::OBJECT)
        {
            std::string compact;
            PyJson(params, compact);
            // Round-trippable through the same parser as conv.tools.
            tool.parameters_json = compact;
        }
        tools.push_back(std::move(tool));
    }
    return true;
}

void RenderToolSchema(const ZayaTool &tool, std::string &out)
{
    out += "\n<function>\n<name>";
    out += tool.name;
    out += "</name>";
    if (!tool.description.empty())
    {
        out += "\n<description>";
        out += tool.description;
        out += "</description>";
    }
    out += "\n<parameters>";
    simdjson::dom::parser parser;
    simdjson::dom::element params;
    const bool have_params =
        !tool.parameters_json.empty() &&
        parser.parse(tool.parameters_json).get(params) == simdjson::SUCCESS &&
        params.type() == simdjson::dom::element_type::OBJECT;
    if (have_params)
    {
        simdjson::dom::element props;
        if (params["properties"].get(props) == simdjson::SUCCESS &&
            props.type() == simdjson::dom::element_type::OBJECT)
        {
            for (auto [pname, fields] : props.get_object())
            {
                out += "\n<parameter>\n<name>";
                out += pname;
                out += "</name>";
                if (fields.type() != simdjson::dom::element_type::OBJECT)
                    continue;
                simdjson::dom::element f;
                if (fields["type"].get(f) == simdjson::SUCCESS)
                {
                    out += "\n<type>";
                    PyStr(f, out);
                    out += "</type>";
                }
                std::string_view sv;
                if (fields["description"].get_string().get(sv) ==
                    simdjson::SUCCESS)
                {
                    out += "\n<description>";
                    out += TrimAscii(sv);
                    out += "</description>";
                }
                if (fields["enum"].get(f) == simdjson::SUCCESS)
                {
                    out += "\n<enum>";
                    PyJson(f, out);
                    out += "</enum>";
                }
                RenderExtraKeys(fields,
                                {"name", "type", "description", "enum"}, out);
                out += "\n</parameter>";
            }
        }
        RenderExtraKeys(params, {"type", "properties", "required"}, out);
        simdjson::dom::element req;
        if (params["required"].get(req) == simdjson::SUCCESS)
        {
            out += "\n<required>";
            PyJson(req, out);
            out += "</required>";
        }
    }
    // The template also renders unknown keys of the TOOL object here; a
    // ToolSpec carries name/description/parameters only, so there are none.
    out += "\n</parameters>";
    out += "\n</function>";
}

// The assistant body the template builds from `content`: reasoning is already
// carried inside `content` (ChatMessage has no separate field), so a body
// without a closed thinking block gets an empty one prepended.
std::string AssistantBody(const std::string &content)
{
    std::string_view body(content);
    if (body.find(kThinkBegin) == std::string_view::npos &&
        body.find(kThinkEnd) == std::string_view::npos)
    {
        if (StartsWith(body, "\n\n")) body.remove_prefix(2);
        return std::string(kThinkBegin) + kThinkEnd + "\n\n" + std::string(body);
    }
    return std::string(body);
}

// Truthy when a tool call's arguments must be rendered as JSON rather than as
// their string form (template rule for tool-call values).
bool ArgumentsAsJson(const simdjson::dom::element &v)
{
    using et = simdjson::dom::element_type;
    return v.type() == et::OBJECT || v.type() == et::ARRAY ||
           v.type() == et::BOOL || v.type() == et::NULL_VALUE;
}

bool AppendToolCallText(const ToolCall &call, std::string &out)
{
    out += kToolCallBegin;
    out += "\n";
    out += kFunctionBegin;
    out += call.name;
    out += ">\n";
    if (!call.arguments_json.empty())
    {
        simdjson::dom::parser parser;
        simdjson::dom::element args;
        if (parser.parse(call.arguments_json).get(args) != simdjson::SUCCESS ||
            args.type() != simdjson::dom::element_type::OBJECT)
            return false;
        for (auto [k, val] : args.get_object())
        {
            out += kParameterBegin;
            out += k;
            out += ">\n";
            if (ArgumentsAsJson(val))
                PyJson(val, out);
            else
                PyStr(val, out);
            out += "\n";
            out += kParameterEnd;
            out += "\n";
        }
    }
    out += kFunctionEnd;
    out += "\n";
    out += kToolCallEnd;
    out += "\n";
    return true;
}

bool AppendEncoded(const ArrowTokenizerDb &tok, std::string_view text,
                   std::vector<int32_t> &ids)
{
    if (text.empty()) return true;
    for (size_t cap = 256; cap <= (1u << 24); cap *= 2)
    {
        std::vector<int32_t> buf(cap, 0);
        size_t enc_cap = cap;
        const int32_t n = arrow_tokenizer_encode(tok, text.data(), text.size(),
                                                buf.data(), &enc_cap);
        if (n == -2) continue;  // capacity too small
        if (n < 0) return false;
        // The converted tree's tokenizer has no auto-BOS (the template spells
        // <bos>), but a stock tokenizer.json post-processor prepends one; drop
        // it here so the rendered <bos> stays the only one.
        const size_t begin =
            (tok.bos_id >= 0 && n > 0 && buf[0] == tok.bos_id) ? 1 : 0;
        ids.insert(ids.end(), buf.begin() + begin, buf.begin() + n);
        return true;
    }
    return false;
}

} // namespace

bool ZayaChatSentinelsPresent(const ArrowTokenizerDb &tok)
{
    for (const char *s : kRequiredSentinels)
        if (arrow_tokenizer_lookup(tok, s, std::strlen(s)) < 0) return false;
    return true;
}

bool RenderZayaConversation(const ChatConversation &conv,
                            const std::string &tools_json,
                            const ZayaRenderOptions &opts, std::string &out)
{
    out.clear();
    std::vector<ZayaTool> tools;
    if (!LoadTools(tools_json, conv, tools)) return false;

    out += kBos;

    // A leading system turn is hoisted into the system frame (an empty one is
    // still framed, exactly as the template does).
    std::string system_message;
    size_t first = 0;
    if (!conv.messages.empty() && conv.messages.front().role == "system")
    {
        system_message = conv.messages.front().content;
        first = 1;
    }

    // Index of the last user turn inside the message loop, for
    // preserve_thinking = false.
    long last_user = -1;
    for (size_t i = first; i < conv.messages.size(); ++i)
        if (conv.messages[i].role == "user")
            last_user = static_cast<long>(i - first);

    out += kImStart;
    out += "system\n";
    out += system_message;
    if (!tools.empty())
    {
        if (!system_message.empty()) out += "\n\n";
        out += "# Tools\n\nYou have access to the following functions:\n\n";
        out += kToolsBegin;
        for (const auto &t : tools) RenderToolSchema(t, out);
        out += "\n";
        out += kToolsEnd;
        out += kToolInstructions;
    }
    out += kImEnd;
    out += "\n";

    const size_t n = conv.messages.size();
    for (size_t i = first; i < n; ++i)
    {
        const ChatMessage &m = conv.messages[i];
        const long idx = static_cast<long>(i - first);
        if (m.role == "assistant")
        {
            std::string content = AssistantBody(m.content);
            if (!m.tool_calls.empty())
            {
                out += kImStart;
                out += "assistant\n";
                const bool include = opts.preserve_thinking || idx >= last_user;
                if (!TrimAscii(content).empty())
                {
                    if (include)
                    {
                        out += TrimAscii(content);
                        out += "\n\n";
                    }
                    else
                    {
                        std::string_view c(content);
                        if (const size_t at = c.rfind(kThinkEnd);
                            at != std::string_view::npos)
                            c.remove_prefix(at + std::strlen(kThinkEnd));
                        out += kThinkBegin;
                        out += kThinkEnd;
                        out += "\n\n";
                        out += TrimAscii(c);
                        out += "\n";
                    }
                }
                else
                {
                    out += kThinkBegin;
                    out += kThinkEnd;
                    out += "\n\n";
                }
                for (const auto &call : m.tool_calls)
                    if (!AppendToolCallText(call, out)) return false;
                out += kImEnd;
                out += "\n";
            }
            else if (opts.preserve_thinking || idx >= last_user)
            {
                out += kImStart;
                out += "assistant\n";
                out += TrimAscii(content);
                out += kImEnd;
                out += "\n";
            }
            else
            {
                std::string_view c(content);
                std::string rendered;
                if (c.find(kThinkBegin) != std::string_view::npos &&
                    c.find(kThinkEnd) != std::string_view::npos)
                {
                    c.remove_prefix(c.rfind(kThinkEnd) + std::strlen(kThinkEnd));
                    rendered = std::string(kThinkBegin) + kThinkEnd + "\n\n" +
                               std::string(TrimAscii(c));
                }
                else
                {
                    rendered = std::string(TrimAscii(c));
                }
                out += kImStart;
                out += "assistant\n";
                out += rendered;
                out += kImEnd;
                out += "\n";
            }
        }
        else if (m.role == "user" || m.role == "system")
        {
            out += kImStart;
            out += m.role;
            out += "\n";
            out += m.content;
            out += kImEnd;
            out += "\n";
        }
        else if (m.role == "tool")
        {
            const bool prev_is_tool = i > first && conv.messages[i - 1].role == "tool";
            if (!prev_is_tool)
            {
                out += kImStart;
                out += "user\n";
            }
            out += kToolResponseBegin;
            out += "\n";
            out += m.content;
            out += "\n";
            out += kToolResponseEnd;
            out += "\n";
            const bool next_is_tool =
                i + 1 < n && conv.messages[i + 1].role == "tool";
            if (!next_is_tool)
            {
                out += kImEnd;
                out += "\n";
            }
        }
        else
        {
            out += kImStart;
            out += m.role;
            out += "\n";
            out += m.content;
            out += kImEnd;
            out += "\n";
        }
    }

    if (opts.add_generation_prompt)
    {
        out += kImStart;
        out += "assistant\n";
        if (opts.enable_thinking)
        {
            out += kThinkBegin;
        }
        else
        {
            out += kThinkBegin;
            out += kThinkEnd;
            out += "\n\n";
        }
    }
    return true;
}

bool RenderZayaConversationIds(const ArrowTokenizerDb &tok,
                               const ChatConversation &conv,
                               const std::string &tools_json,
                               const ZayaRenderOptions &opts,
                               std::vector<int32_t> &out_ids)
{
    out_ids.clear();
    if (!ZayaChatSentinelsPresent(tok)) return false;
    std::string text;
    if (!RenderZayaConversation(conv, tools_json, opts, text)) return false;

    size_t i = 0, run = 0;
    auto flush = [&](size_t end) -> bool {
        return AppendEncoded(tok, std::string_view(text).substr(run, end - run),
                             out_ids);
    };
    while (i < text.size())
    {
        bool matched = false;
        for (const char *s : kSentinels)
        {
            const size_t len = std::strlen(s);
            if (text.compare(i, len, s) != 0) continue;
            // A marker the tokenizer does NOT carry as an added token stays in
            // the free-text run and is BPE-encoded. That is what the source's
            // own `tok.encode(rendered_text)` does, so it is the faithful
            // behaviour: this checkpoint's `<tools>` / `</tools>` are plain
            // vocabulary text, while `<|im_start|>`, `<think>` and
            // `<zyphra_tool_call>` are added tokens. Treating an absent marker
            // as an error made the whole renderer return false whenever a tools
            // block was present, and the model then saw the generic Hermes
            // frame instead of its own.
            const int32_t id = arrow_tokenizer_lookup(tok, s, len);
            if (id < 0) continue;
            if (!flush(i)) return false;
            out_ids.push_back(id);
            i += len;
            run = i;
            matched = true;
            break;
        }
        if (!matched) ++i;
    }
    return flush(text.size());
}

bool ParseZayaToolCallText(const std::string &text,
                           std::vector<ToolCall> &out_calls)
{
    out_calls.clear();
    size_t pos = 0;
    while (true)
    {
        const size_t at = text.find(kToolCallBegin, pos);
        if (at == std::string::npos) break;
        const size_t body = at + std::strlen(kToolCallBegin);
        const size_t close = text.find(kToolCallEnd, body);
        if (close == std::string::npos) break;  // unterminated call: stop

        const size_t fb = text.find(kFunctionBegin, body);
        if (fb == std::string::npos || fb >= close)
        {
            pos = close + std::strlen(kToolCallEnd);
            continue;
        }
        const size_t name_b = fb + std::strlen(kFunctionBegin);
        const size_t name_e = text.find('>', name_b);
        if (name_e == std::string::npos || name_e >= close) break;
        ToolCall call;
        call.name = std::string(TrimAscii(
            std::string_view(text).substr(name_b, name_e - name_b)));
        if (call.name.empty())
        {
            pos = close + std::strlen(kToolCallEnd);
            continue;
        }
        const size_t fn_close = text.find(kFunctionEnd, name_e);
        const size_t limit =
            (fn_close == std::string::npos || fn_close > close) ? close
                                                                : fn_close;

        std::string args = "{";
        bool first = true;
        size_t p = name_e + 1;
        while (true)
        {
            const size_t pb = text.find(kParameterBegin, p);
            if (pb == std::string::npos || pb >= limit) break;
            const size_t key_b = pb + std::strlen(kParameterBegin);
            const size_t key_e = text.find('>', key_b);
            if (key_e == std::string::npos || key_e >= limit) break;
            const size_t value_b = key_e + 1;
            const size_t value_e = text.find(kParameterEnd, value_b);
            if (value_e == std::string::npos || value_e > limit) break;
            const std::string key(key_b != key_e
                                      ? TrimAscii(std::string_view(text).substr(
                                            key_b, key_e - key_b))
                                      : std::string_view{});
            std::string_view raw(text.data() + value_b, value_e - value_b);
            // The wire puts the value on its own line: strip exactly the one
            // newline the renderer adds on each side.
            if (!raw.empty() && raw.front() == '\n') raw.remove_prefix(1);
            if (!raw.empty() && raw.back() == '\n') raw.remove_suffix(1);
            if (!first) args += ",";
            first = false;
            std::string key_json, value_json;
            PyJsonString(key, key_json);
            PyJsonString(raw, value_json);
            args += key_json + ":" + value_json;
            p = value_e + std::strlen(kParameterEnd);
        }
        args += "}";
        call.arguments_json = std::move(args);
        out_calls.push_back(std::move(call));
        pos = close + std::strlen(kToolCallEnd);
    }
    for (size_t i = 0; i < out_calls.size(); ++i)
        if (out_calls[i].id.empty())
            out_calls[i].id = "call_" + std::to_string(i);
    return true;
}

bool ParseZayaToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls)
{
    out_calls.clear();
    if (gen_tokens.empty()) return false;
    std::string decoded;
    {
        decoded.assign(gen_tokens.size() * 8 + 64, '\0');
        bool ok = false;
        for (int attempt = 0; attempt < 8; ++attempt)
        {
            size_t cap = decoded.size();
            const int32_t rc = arrow_tokenizer_decode(
                tok, gen_tokens.data(), gen_tokens.size(), decoded.data(), &cap);
            if (rc == 0)
            {
                decoded.resize(cap);
                ok = true;
                break;
            }
            // Long tokens are normal in this vocabulary (the largest is 93
            // bytes): -2 carries the exact required capacity, so grow instead
            // of dropping a valid tool call.
            if (rc != -2 || cap <= decoded.size() ||
                cap > (size_t{1} << 26))
                return false;
            decoded.assign(cap, '\0');
        }
        if (!ok) return false;
    }
    ParseZayaToolCallText(decoded, out_calls);
    if (!out_calls.empty()) return true;
    // A model that wraps its call in the generic JSON shape still gets parsed;
    // a purely textual answer yields nothing, which is not an error.
    out_calls = tools::ParseToolCallsText(decoded);
    if (!out_calls.empty()) return true;
    out_calls = tools::ParseBareToolCallJson(decoded);
    return !out_calls.empty();
}

} // namespace zaya
} // namespace lsxcommon

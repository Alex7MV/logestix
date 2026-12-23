#include "zonos_moe_tool_format.h"

#include "lsxcommon/tool_format.h"
#include "lsxcommon/zonos_moe_constants.h"

#include <simdjson.h>

#include <cctype>
#include <cstdint>
#include <string>
#include <vector>

namespace lsxcommon::zonos {
namespace {

int32_t MarkerId(const ArrowTokenizerDb &tok, const char *text,
                 int32_t fallback)
{
    const int32_t id = arrow_tokenizer_lookup(tok, text, std::char_traits<char>::length(text));
    return id >= 0 ? id : fallback;
}

bool EncodeText(const ArrowTokenizerDb &tok, std::string_view text,
                std::vector<int32_t> &out)
{
    std::vector<int32_t> buf(text.size() * 4 + 32, 0);
    size_t cap = buf.size();
    int32_t n = arrow_tokenizer_encode(tok, text.data(), text.size(),
                                       buf.data(), &cap);
    if (n == -2 && cap > buf.size()) {
        buf.resize(cap);
        n = arrow_tokenizer_encode(tok, text.data(), text.size(), buf.data(),
                                   &cap);
    }
    if (n < 0) return false;
    out.insert(out.end(), buf.begin(), buf.begin() + n);
    return true;
}

std::string ToolInstruction(const ChatConversation &conv)
{
    std::string text =
        "You may call tools. To call one, output only a minified JSON object "
        "with the shape {\"name\":\"<tool>\",\"arguments\":{...}}. "
        "Include only required parameters and optional parameters the user "
        "explicitly supplied; never invent optional arguments.\n"
        "\n"
        "Example:\n"
        "User: What weather alerts are active in London?\n"
        "Assistant: <tool_call>[{\"name\":\"get_weather_alerts\","
        "\"arguments\":{\"city\":\"London\"}}]</tool_call>\n";
    text += tools::RenderToolsBlock(conv.tools);
    return text;
}

// ZONOS's native tool surface is an OpenAI-style call object (or an array of
// them) inside <tool_call> tags:
//   [{"id":"call_1","type":"function",
//     "function":{"name":"...","arguments":{...}}}]
// The shared Hermes parsers expect a top-level name and therefore see zero
// calls. Keep this fallback family-local: other checkpoints use the shared
// shapes and must keep their existing parser behavior.
void ParseNativeCall(simdjson::dom::element obj, std::vector<ToolCall> &out)
{
    if (obj.is_array()) {
        for (auto item : obj.get_array()) ParseNativeCall(item, out);
        return;
    }
    simdjson::dom::object call_obj;
    if (obj.get_object().get(call_obj) != simdjson::SUCCESS) return;
    simdjson::dom::object fn;
    if (call_obj["function"].get_object().get(fn) == simdjson::SUCCESS)
        call_obj = fn;
    std::string_view name;
    if (call_obj["name"].get_string().get(name) != simdjson::SUCCESS ||
        name.empty())
        return;
    ToolCall call;
    call.name = std::string(name);
    std::string_view id;
    call.id = call_obj["id"].get_string().get(id) == simdjson::SUCCESS
                  ? std::string(id)
                  : "call_" + std::to_string(out.size());
    simdjson::dom::element args;
    if (call_obj["arguments"].get(args) == simdjson::SUCCESS) {
        if (args.is_string()) {
            std::string_view text;
            if (args.get_string().get(text) == simdjson::SUCCESS)
                call.arguments_json = std::string(text);
        } else {
            call.arguments_json = simdjson::to_string(args);
        }
    }
    if (call.arguments_json.empty()) call.arguments_json = "{}";
    out.push_back(std::move(call));
}

void ParseNativeToolCalls(std::string_view text, std::vector<ToolCall> &out)
{
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    size_t pos = 0;
    bool found = false;
    while (true) {
        const size_t begin = text.find(kOpen, pos);
        if (begin == std::string_view::npos) break;
        const size_t end = text.find(kClose, begin + kOpen.size());
        if (end == std::string_view::npos) break;
        std::string_view inner = text.substr(begin + kOpen.size(),
                                             end - begin - kOpen.size());
        while (!inner.empty() &&
               std::isspace(static_cast<unsigned char>(inner.front())))
            inner.remove_prefix(1);
        while (!inner.empty() &&
               std::isspace(static_cast<unsigned char>(inner.back())))
            inner.remove_suffix(1);
        if (!inner.empty()) {
            simdjson::dom::parser parser;
            simdjson::dom::element doc;
            if (parser.parse(simdjson::padded_string(inner)).get(doc) ==
                simdjson::SUCCESS) {
                ParseNativeCall(doc, out);
                found = true;
            }
        }
        pos = end + kClose.size();
    }
    if (found || text.empty() || text.front() != '[') return;
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    if (parser.parse(simdjson::padded_string(text)).get(doc) ==
        simdjson::SUCCESS)
        ParseNativeCall(doc, out);
}

} // namespace

bool BuildZonosPromptIds(const ArrowTokenizerDb &tok, std::string_view raw,
                         std::vector<int32_t> &out_ids)
{
    out_ids.clear();
    out_ids.push_back(frozen::kBosId);
    return EncodeText(tok, raw, out_ids);
}

bool BuildZonosConversationIds(const ArrowTokenizerDb &tok,
                               const ChatConversation &conv,
                               std::vector<int32_t> &out_ids)
{
    out_ids.clear();
    const int32_t system = MarkerId(tok, "<|system|>", frozen::kChatSystemId);
    const int32_t user = MarkerId(tok, "<|user|>", frozen::kChatUserId);
    const int32_t assistant =
        MarkerId(tok, "<|assistant|>", frozen::kChatAssistantId);
    const int32_t end = MarkerId(tok, "<|end|>", frozen::kChatEndId);
    const int32_t chat = MarkerId(tok, "<|chat|>", frozen::kChatChatId);

    out_ids.push_back(system);
    out_ids.push_back(chat);
    for (const auto &m : conv.messages) {
        if (m.role == "system") {
            if (!m.content.empty() &&
                !EncodeText(tok, " " + m.content, out_ids))
                return false;
        }
    }
    if (!conv.tools.empty()) {
        if (!EncodeText(tok, " " + ToolInstruction(conv), out_ids)) return false;
    }
    for (const auto &m : conv.messages) {
        if (m.role == "system") {
            continue;
        } else if (m.role == "user") {
            out_ids.push_back(user);
            if (!EncodeText(tok, " " + m.content, out_ids)) return false;
        } else if (m.role == "assistant") {
            out_ids.push_back(assistant);
            if (!m.content.empty() && !EncodeText(tok, m.content, out_ids))
                return false;
            for (const auto &call : m.tool_calls) {
                std::string text = "{\"name\":";
                tools::PyJsonString(call.name, text);
                text += ",\"arguments\":"
                        + (call.arguments_json.empty()
                               ? std::string("{}")
                               : call.arguments_json)
                        + "}";
                if (!EncodeText(tok, text, out_ids)) return false;
            }
            out_ids.push_back(end);
        } else if (m.role == "tool") {
            out_ids.push_back(user);
            if (!EncodeText(tok, " " + m.content, out_ids)) return false;
        } else {
            return false;
        }
    }
    out_ids.push_back(assistant);
    return true;
}

bool ParseZonosToolCalls(const ArrowTokenizerDb &tok,
                         const std::vector<int32_t> &gen_tokens,
                         std::vector<ToolCall> &out_calls)
{
    out_calls.clear();
    if (gen_tokens.empty()) return true;
    size_t cap = 4096;
    std::string text(cap, '\0');
    for (int attempt = 0; attempt < 8; ++attempt) {
        const int rc = arrow_tokenizer_decode(tok, gen_tokens.data(),
                                              gen_tokens.size(), text.data(),
                                              &cap);
        if (rc == 0) {
            text.resize(cap);
            out_calls = tools::ParseBareToolCallJson(text);
            if (out_calls.empty()) out_calls = tools::ParseToolCallsText(text);
            if (out_calls.empty()) ParseNativeToolCalls(text, out_calls);
            return true;
        }
        if (rc == -2 && cap > text.size() && cap <= (1u << 20)) {
            text.resize(cap);
            continue;
        }
        return false;
    }
    return false;
}

} // namespace lsxcommon::zonos

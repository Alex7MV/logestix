#include "lsxcommon/ergo_tool_format.h"

#include "ergo_moe_constants.h"

#include "lsxcommon/log.h"
#include "lsxcommon/tool_format.h"
#include "lsxcommon/tool_format_simdjson.h"

#include <lsxnetwork/json_escape.h>

#include <simdjson.h>

#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace lsxcommon::ergo {
namespace {

// Control markers, spelled exactly as the checkpoint's chat_template.jinja
// spells them. All of them are `added_tokens` with special == true, so
// arrow_tokenizer_decode drops them: the renderer injects ids, and the parser
// scans token ids.
constexpr const char *kCtrl0 = "<ctrl0>";      // after the role label
constexpr const char *kCtrl1 = "<ctrl1>";      // reasoning open
constexpr const char *kCtrl2 = "<ctrl2>";      // reasoning close
constexpr const char *kCtrl3 = "<ctrl3>";      // tool call open
constexpr const char *kCtrl4 = "<ctrl4>";      // tool call close
constexpr const char *kCtrl100 = "<ctrl100>";  // turn terminator

constexpr const char *kSystemLabel = "System";
constexpr const char *kUserLabel = "User";
constexpr const char *kAssistantLabel = "Assistant";
constexpr const char *kToolLabel = "CodeExecutor";

// The template's default system prompt, injected when the caller supplies none.
constexpr const char *kDefaultSystem =
    "You are Ergo, a model built by Amazon. You are a helpful agent that is "
    "good at everything. Do not present yourself as a real human being; act as "
    "a helpful assistant.";

// Sentinel-matched segments: longest first so "<ctrl100>" never matches as
// "<ctrl1>" followed by "00".
const std::vector<std::string_view> kMarkers = {kCtrl100, kCtrl0, kCtrl1,
                                                kCtrl2,  kCtrl3,  kCtrl4};

bool AppendWithMarkers(const ArrowTokenizerDb &tok, const std::string &text,
                       std::vector<int32_t> &ids)
{
    return tools::AppendTextWithSentinels(tok, text, kMarkers, ids);
}

int MarkerId(const ArrowTokenizerDb &tok, const char *marker)
{
    return arrow_tokenizer_lookup(tok, marker, std::strlen(marker));
}

std::string LabelFor(const std::string &role)
{
    if (role == "system" || role == "developer") return kSystemLabel;
    if (role == "user") return kUserLabel;
    if (role == "assistant") return kAssistantLabel;
    if (role == "tool" || role == "function") return kToolLabel;
    return {};
}

// "\nThe tool definition is:\n\n```json\n[<defs>]\n```" — the template appends
// this to the FIRST system turn, with Python `tojson(separators=(",", ":"))`
// key order preserved and a `properties` floor added when the schema omits it.
void AppendToolDefinitions(const std::vector<ToolSpec> &tools, std::string &out)
{
    // `tojson(ensure_ascii=false, separators=(",", ":"), sort_keys=false)`:
    // compact separators, UTF-8 kept verbatim, client key order preserved.
    out += "\nThe tool definition is:\n\n```json\n[";
    bool first = true;
    for (const auto &t : tools) {
        if (!first) out += ",";
        first = false;
        out += "{\"type\":\"function\",\"function\":{\"name\":";
        tools::AppendJinjaString(out, t.name);
        out += ",\"description\":";
        tools::AppendJinjaString(out, t.description);
        out += ",\"parameters\":";
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        if (!t.parameters_json.empty() &&
            parser.parse(t.parameters_json).get(doc) == simdjson::SUCCESS &&
            doc.is_object())
            out += tools::SerializeJson(doc);
        else
            out += "{}";
        out += "}}";
    }
    out += "]\n```";
}

} // namespace

bool ErgoChatMarkersPresent(const ArrowTokenizerDb &tok)
{
    for (const char *m : {kCtrl0, kCtrl1, kCtrl2, kCtrl3, kCtrl4, kCtrl100})
        if (MarkerId(tok, m) < 0) return false;
    return true;
}

std::string RenderErgoToolCallText(const ToolCall &call)
{
    std::string out;
    out += kCtrl3;
    out += "{\"name\":";
    tools::PyJsonString(call.name, out);
    out += ",\"arguments\":";
    if (call.arguments_json.empty()) {
        out += "{}";
    } else {
        // Compact, key-order-preserving: exactly what the template's
        // tojson(separators=(",", ":")) writes for an object argument.
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        if (parser.parse(call.arguments_json).get(doc) == simdjson::SUCCESS)
            out += tools::SerializeJson(doc);
        else
            out += "{}";
    }
    out += "}";
    out += kCtrl4;
    return out;
}

std::vector<ToolCall> ParseErgoToolCallText(const std::string &text)
{
    std::vector<ToolCall> calls;
    size_t pos = 0;
    while (true) {
        const size_t at = text.find(kCtrl3, pos);
        if (at == std::string::npos) break;
        const size_t body = at + std::strlen(kCtrl3);
        const size_t close = text.find(kCtrl4, body);
        if (close == std::string::npos) break;
        const std::string_view json(text.data() + body, close - body);
        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        ToolCall call;
        if (parser.parse(json).get(doc) == simdjson::SUCCESS && doc.is_object()) {
            std::string_view name;
            if (doc["name"].get_string().get(name) == simdjson::SUCCESS)
                call.name = std::string(name);
            auto args = doc["arguments"];
            if (args.error() == simdjson::SUCCESS) {
                const auto &v = args.value();
                if (v.is_string()) {
                    std::string_view sv;
                    if (v.get_string().get(sv) == simdjson::SUCCESS)
                        call.arguments_json = std::string(sv);
                } else {
                    call.arguments_json = tools::SerializeJson(v);
                }
            }
        }
        if (!call.name.empty()) {
            if (call.arguments_json.empty()) call.arguments_json = "{}";
            calls.push_back(std::move(call));
        }
        pos = close + std::strlen(kCtrl4);
    }
    for (size_t i = 0; i < calls.size(); ++i)
        if (calls[i].id.empty()) calls[i].id = "call_" + std::to_string(i);
    return calls;
}

bool RenderErgoConversation(const ArrowTokenizerDb &tok,
                            const ChatConversation &conv,
                            std::vector<int32_t> &out_ids)
{
    out_ids.clear();
    if (!ErgoChatMarkersPresent(tok)) return false;

    // The template injects a default system turn when the caller supplies none.
    bool have_system = false;
    for (const auto &m : conv.messages)
        if (m.role == "system" || m.role == "developer") have_system = true;

    std::string text;
    bool started = false;
    bool tools_placed = false;
    auto begin_turn = [&](const char *label) {
        if (started) text += "\n";
        text += label;
        text += kCtrl0;
        started = true;
    };
    auto end_turn = [&]() { text += kCtrl100; };

    size_t i = 0;
    if (!have_system) {
        // The template injects its default system prompt whenever the caller
        // supplies no system/developer message; the tool definitions ride on
        // that first System turn.
        begin_turn(kSystemLabel);
        text += kDefaultSystem;
        if (!conv.tools.empty()) {
            AppendToolDefinitions(conv.tools, text);
            tools_placed = true;
        }
        end_turn();
    }

    while (i < conv.messages.size()) {
        const ChatMessage &m = conv.messages[i];
        const std::string label = LabelFor(m.role);
        if (label.empty()) {
            // An unsupported role is a hard error in the reference template.
            out_ids.clear();
            return false;
        }
        if (m.role == "tool" || m.role == "function") {
            // Results answer the n-th call of the preceding assistant turn; the
            // template writes them in call order, each as its own turn.
            begin_turn(kToolLabel);
            text += m.content;
            end_turn();
            ++i;
            continue;
        }
        begin_turn(label.c_str());
        if (m.role == "system" || m.role == "developer") {
            text += m.content;
            if (!tools_placed && !conv.tools.empty()) {
                AppendToolDefinitions(conv.tools, text);
                tools_placed = true;
            }
        } else if (m.role == "assistant") {
            // Every assistant turn carries a reasoning block, empty when the
            // message has none.
            text += kCtrl1;
            text += kCtrl2;
            text += m.content;
            for (const auto &call : m.tool_calls) {
                text += RenderErgoToolCallText(call);
            }
        } else {
            text += m.content;
        }
        end_turn();
        ++i;
    }

    // Generation prompt: "\nAssistant<ctrl0><ctrl1>". The template's
    // `enable_thinking=false` branch additionally closes the reasoning block
    // ("…<ctrl1><ctrl2>"); the engine renders the default, reasoning-open frame
    // only, because that is what the checkpoint's own config selects and what
    // the MCP golden pins.
    text += "\n";
    text += kAssistantLabel;
    text += kCtrl0;
    text += kCtrl1;
    return AppendWithMarkers(tok, text, out_ids);
}

bool ParseErgoToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls)
{
    out_calls.clear();
    const int id_open = MarkerId(tok, kCtrl3);
    const int id_close = MarkerId(tok, kCtrl4);
    if (id_open >= 0 && id_close >= 0) {
        // The markers are special tokens: they never survive decode, so the
        // call boundary is found in the ID stream and only the JSON span is
        // decoded.
        size_t i = 0;
        while (i < gen_tokens.size()) {
            if (gen_tokens[i] != id_open) {
                ++i;
                continue;
            }
            size_t j = i + 1;
            while (j < gen_tokens.size() && gen_tokens[j] != id_close) ++j;
            if (j >= gen_tokens.size()) break;
            std::vector<int32_t> span(gen_tokens.begin() +
                                          static_cast<std::ptrdiff_t>(i + 1),
                                      gen_tokens.begin() +
                                          static_cast<std::ptrdiff_t>(j));
            std::string decoded;
            {
                std::vector<char> buf(span.size() * 8 + 64);
                size_t cap = buf.size();
                if (arrow_tokenizer_decode(tok, span.data(), span.size(),
                                           buf.data(), &cap) == 0)
                    decoded.assign(buf.data(), cap);
            }
            auto calls = ParseErgoToolCallText(std::string(kCtrl3) + decoded +
                                               std::string(kCtrl4));
            for (auto &c : calls) out_calls.push_back(std::move(c));
            i = j + 1;
        }
    }
    if (!out_calls.empty()) {
        // Ids are assigned over the WHOLE stream: the per-span parser numbers
        // its own calls from 0, so two calls in one answer would both be
        // "call_0".
        for (size_t k = 0; k < out_calls.size(); ++k)
            out_calls[k].id = "call_" + std::to_string(k);
        return true;
    }
    // Fallbacks: the shared text parsers over the decoded tail.
    return tools::DecodeAndParseToolCalls(tok, gen_tokens, out_calls,
                                          +[](std::string_view text) {
                                              auto v = tools::ParseToolCallsText(
                                                  text);
                                              if (v.empty())
                                                  v = tools::ParseBareToolCallJson(
                                                      text);
                                              return v;
                                          });
}

} // namespace lsxcommon::ergo

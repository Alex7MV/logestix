#include "lsxcommon/selfcheck_common.h"

#include <absl/strings/ascii.h>
#include <absl/strings/str_format.h>
#include <absl/strings/strip.h>

#include <algorithm>
#include <cctype>

namespace lsxcommon {
namespace selfcheck {

std::string Unfence(std::string_view raw)
{
    std::string s(absl::StripAsciiWhitespace(raw));
    auto line_leading = [&](std::size_t p) {
        const std::size_t line_start =
            (p == 0) ? 0 : s.rfind('\n', p - 1);
        const std::size_t begin_line =
            (line_start == std::string::npos) ? 0 : line_start + 1;
        for (std::size_t i = begin_line; i < p; ++i)
            if (!std::isspace(static_cast<unsigned char>(s[i]))) return false;
        return true;
    };
    // Only a fence that wraps the final payload is a wrapper. A complete fence
    // embedded in the reasoning (an example) is content, and a ``` mentioned
    // mid-sentence is prose. Both used to discard the real final answer.
    std::size_t search = 0;
    while (true) {
        std::size_t open = std::string::npos;
        for (std::size_t p = s.find("```", search); p != std::string::npos;
             p = s.find("```", p + 3)) {
            if (line_leading(p)) {
                open = p;
                break;
            }
        }
        if (open == std::string::npos) return s;
        std::size_t begin = open + 3;
        const std::size_t line_end = s.find('\n', begin);
        if (line_end != std::string::npos) {
            const std::string first = s.substr(begin, line_end - begin);
            bool lang = !first.empty();
            for (char c : first)
                if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' ||
                      c == '+' || c == '-'))
                    lang = false;
            if (lang) begin = line_end + 1;
        }
        const std::size_t close = s.find("```", begin);
        if (close == std::string::npos)
            return std::string(absl::StripAsciiWhitespace(s.substr(begin)));
        bool trailing = false;
        for (std::size_t i = close + 3; i < s.size(); ++i) {
            if (!std::isspace(static_cast<unsigned char>(s[i]))) {
                trailing = true;
                break;
            }
        }
        if (!trailing)
            return std::string(
                absl::StripAsciiWhitespace(s.substr(begin, close - begin)));
        search = close + 3;
    }
}

namespace {

// Byte offset just past the last reasoning close, or npos when neither marker
// appears.
std::size_t AfterReasoningClose(const std::string &s)
{
    std::size_t after = std::string::npos;
    if (const std::size_t c = s.rfind("</think>"); c != std::string::npos)
        after = c + 8;
    if (const std::size_t c = s.rfind("[COT_END]");
        c != std::string::npos && (after == std::string::npos || c + 9 > after))
        after = c + 9;
    return after;
}

} // namespace

std::string StripBeforeFinalAnswer(std::string_view raw)
{
    std::string text = Unfence(raw);
    const std::size_t after = AfterReasoningClose(text);
    if (after != std::string::npos) text = text.substr(after);
    return text;
}

std::string CutPromptEcho(std::string_view text, std::string_view body)
{
    if (body.empty()) return std::string(text);
    std::string s(text);
    const std::size_t n = std::min<std::size_t>(32, body.size());
    const std::string_view needle = std::string_view(body).substr(0, n);
    // A prompt-echo occurrence that FOLLOWS a reasoning close is the
    // post-answer echo, even when the model later hallucinates another
    // reasoning close inside the echo (Feynman-0-Flash CODE-TEST-01,
    // 2026-12-14: the correct answer sat between the real close and the echo,
    // while a second, hallucinated close after the echo shadowed it). Cut at
    // that echo FIRST; an occurrence with no close before it is a mention
    // inside the reasoning and keeps the existing after-close rule below.
    for (std::size_t pos = s.find(needle); pos != std::string::npos;
         pos = s.find(needle, pos + 1)) {
        bool close_before = false;
        for (const char *marker : {"</think>", "[COT_END]"}) {
            if (s.rfind(marker, pos) != std::string::npos) {
                close_before = true;
                break;
            }
        }
        if (close_before) {
            s.resize(pos);
            break;
        }
    }
    const std::size_t after = AfterReasoningClose(s);
    if (after != std::string::npos) s = s.substr(after);
    const std::size_t pos = s.find(needle);
    if (pos != std::string::npos) s = s.substr(0, pos);
    return s;
}

std::string ExtractMinifiedJson(
    std::string_view text, std::string_view anchor,
    const std::function<bool(std::string_view)> &accept)
{
    // Balanced-brace scan with string-literal awareness. Every '{' is tried as
    // a candidate start; a candidate that never closes ends the search (there
    // is no later complete object either).
    for (std::size_t start = text.find('{'); start != std::string_view::npos;
         start = text.find('{', start + 1)) {
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        std::size_t end = std::string_view::npos;
        for (std::size_t i = start; i < text.size(); ++i) {
            const char c = text[i];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') { in_str = true; continue; }
            if (c == '{') { ++depth; continue; }
            if (c == '}') {
                --depth;
                if (depth == 0) { end = i + 1; break; }
            }
        }
        if (end == std::string_view::npos) return {};
        const std::string_view sub = text.substr(start, end - start);
        std::string out;
        out.reserve(sub.size());
        in_str = false;
        esc = false;
        for (char c : sub) {
            if (in_str) {
                out.push_back(c);
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') { in_str = true; out.push_back(c); }
            else if (!std::isspace(static_cast<unsigned char>(c)))
                out.push_back(c);
        }
        if (!anchor.empty() && out.find(anchor) == std::string::npos) continue;
        if (accept && !accept(out)) continue;
        return out;
    }
    return {};
}

std::string EscapeForLog(std::string_view in)
{
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\0': out += "\\0"; break;
            default:
                if (c < 0x20 || c == 0x7f) {
                    // absl::StrFormat, not a local hex table: the tree has one
                    // JSON escaper with its own table and test_json_escape
                    // forbids a second copy anywhere (measured: it caught this
                    // one on the commit that added MCP).
                    out += absl::StrFormat("\\x%02x", static_cast<unsigned>(c));
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

} // namespace selfcheck
} // namespace lsxcommon

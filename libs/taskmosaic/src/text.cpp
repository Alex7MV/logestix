#include "taskmosaic/advisory/text.h"

#include <cstdint>

namespace taskmosaic::advisory {
namespace {

struct Decoded
{
    std::uint32_t codepoint = 0;
    std::size_t length = 1;
};

Decoded DecodeAt(std::string_view text, std::size_t pos)
{
    const unsigned char c = static_cast<unsigned char>(text[pos]);
    Decoded d;
    d.codepoint = c;
    if (c < 0x80) return d;
    if ((c & 0xE0) == 0xC0 && pos + 1 < text.size())
    {
        d.codepoint = ((c & 0x1Fu) << 6) |
            (static_cast<unsigned char>(text[pos + 1]) & 0x3Fu);
        d.length = 2;
    }
    else if ((c & 0xF0) == 0xE0 && pos + 2 < text.size())
    {
        d.codepoint = ((c & 0x0Fu) << 12) |
            ((static_cast<unsigned char>(text[pos + 1]) & 0x3Fu) << 6) |
            (static_cast<unsigned char>(text[pos + 2]) & 0x3Fu);
        d.length = 3;
    }
    else if ((c & 0xF8) == 0xF0 && pos + 3 < text.size())
    {
        d.codepoint = ((c & 0x07u) << 18) |
            ((static_cast<unsigned char>(text[pos + 1]) & 0x3Fu) << 12) |
            ((static_cast<unsigned char>(text[pos + 2]) & 0x3Fu) << 6) |
            (static_cast<unsigned char>(text[pos + 3]) & 0x3Fu);
        d.length = 4;
    }
    return d;
}

bool IsWordCodepoint(std::uint32_t cp)
{
    if (cp >= '0' && cp <= '9') return true;
    if (cp >= 'a' && cp <= 'z') return true;
    if (cp >= 'A' && cp <= 'Z') return true;
    // Cyrillic block: the only scripts the phrase tables need, and the one
    // place where a byte-wise boundary test would be wrong.
    if (cp >= 0x0410 && cp <= 0x044F) return true;
    if (cp == 0x0401 || cp == 0x0451) return true;
    // Latin-1 letters (accented names in a second domain); × and ÷ are symbols.
    if (cp >= 0x00C0 && cp <= 0x00FF && cp != 0x00D7 && cp != 0x00F7) return true;
    return false;
}

bool IsWhitespace(unsigned char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
           c == '\v';
}

// Start offset of the character that ends at @p end (exclusive), or npos when
// there is none.
std::size_t PreviousCharStart(std::string_view text, std::size_t end)
{
    if (end == 0) return std::string_view::npos;
    std::size_t start = end - 1;
    while (start > 0 &&
           (static_cast<unsigned char>(text[start]) & 0xC0) == 0x80)
    {
        --start;
    }
    return start;
}

}  // namespace

std::string NormalizeUtf8(std::string_view in, bool fold_yo)
{
    std::string out;
    out.reserve(in.size());
    for (std::size_t i = 0; i < in.size();)
    {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        if (c < 0x80)
        {
            if (IsWhitespace(c))
            {
                // Collapse runs; the trailing space is trimmed on the way out.
                if (!out.empty() && out.back() != ' ') out.push_back(' ');
            }
            else if (c >= 'A' && c <= 'Z')
            {
                out.push_back(static_cast<char>(c + 0x20));
            }
            else
            {
                out.push_back(static_cast<char>(c));
            }
            ++i;
            continue;
        }

        // Cyrillic uppercase U+0410..U+042F -> lowercase U+0430..U+044F. The
        // range straddles two UTF-8 leads: U+0410..U+041F (D0 90..9F) ->
        // D0 B0..BF, and U+0420..U+042F (D0 A0..AF) -> D1 80..8F. A single
        // +0x20 on the trailing byte would produce invalid UTF-8 for the
        // second half.
        if (c == 0xD0 && i + 1 < in.size())
        {
            const unsigned char trail = static_cast<unsigned char>(in[i + 1]);
            if (trail >= 0x90 && trail <= 0x9F)
            {
                out.push_back(static_cast<char>(0xD0));
                out.push_back(static_cast<char>(trail + 0x20));
                i += 2;
                continue;
            }
            if (trail >= 0xA0 && trail <= 0xAF)
            {
                out.push_back(static_cast<char>(0xD1));
                out.push_back(static_cast<char>(trail - 0x20));
                i += 2;
                continue;
            }
            // U+0401 -> U+0451, folded further to U+0435 when asked.
            if (trail == 0x81)
            {
                if (fold_yo)
                {
                    out.push_back(static_cast<char>(0xD0));
                    out.push_back(static_cast<char>(0xB5));
                }
                else
                {
                    out.push_back(static_cast<char>(0xD1));
                    out.push_back(static_cast<char>(0x91));
                }
                i += 2;
                continue;
            }
        }
        // Optional U+0451 -> U+0435 folding.
        if (fold_yo && c == 0xD1 && i + 1 < in.size() &&
            static_cast<unsigned char>(in[i + 1]) == 0x91)
        {
            out.push_back(static_cast<char>(0xD0));
            out.push_back(static_cast<char>(0xB5));
            i += 2;
            continue;
        }

        const Decoded d = DecodeAt(in, i);
        out.append(in.substr(i, d.length));
        i += d.length;
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

bool IsWordByte(unsigned char c)
{
    if (c >= '0' && c <= '9') return true;
    if (c >= 'a' && c <= 'z') return true;
    if (c >= 'A' && c <= 'Z') return true;
    return c >= 0x80;
}

bool IsWordAt(std::string_view text, std::size_t pos)
{
    if (pos >= text.size()) return false;
    return IsWordCodepoint(DecodeAt(text, pos).codepoint);
}

std::size_t FindPhrase(std::string_view haystack, std::string_view phrase,
                       std::size_t from)
{
    if (phrase.empty()) return std::string_view::npos;
    std::size_t pos = from;
    while (pos < haystack.size())
    {
        const std::size_t hit = haystack.find(phrase, pos);
        if (hit == std::string_view::npos) return hit;
        const std::size_t before = PreviousCharStart(haystack, hit);
        const bool left_ok =
            before == std::string_view::npos || !IsWordAt(haystack, before);
        const std::size_t after = hit + phrase.size();
        const bool right_ok =
            after >= haystack.size() || !IsWordAt(haystack, after);
        if (left_ok && right_ok) return hit;
        pos = hit + 1;
    }
    return std::string_view::npos;
}

std::size_t CountPhrase(std::string_view haystack, std::string_view phrase)
{
    if (phrase.empty()) return 0;
    std::size_t count = 0;
    std::size_t pos = 0;
    while (pos < haystack.size())
    {
        const std::size_t hit = FindPhrase(haystack, phrase, pos);
        if (hit == std::string_view::npos) break;
        ++count;
        pos = hit + phrase.size();
    }
    return count;
}

}  // namespace taskmosaic::advisory

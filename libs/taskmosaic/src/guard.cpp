#include "taskmosaic/advisory/guard.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <regex>
#include <string>
#include <vector>

#include "taskmosaic/advisory/text.h"

namespace taskmosaic::advisory {
namespace {

constexpr std::int64_t kFull = 1000000;

struct Hit
{
    std::size_t pos = 0;
    std::size_t len = 0;
    std::string text;
};

bool IsTokenByte(char c)
{
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= '0' && u <= '9') || (u >= 'a' && u <= 'z') ||
           (u >= 'A' && u <= 'Z') || u == '_';
}

/// True when [pos, pos+len) is not glued to a longer alphanumeric run. The
/// identifier pattern is a prefix match, so "SU262071" must not be accepted as
/// "SU26207" with a stray digit after it.
bool Bounded(std::string_view text, std::size_t pos, std::size_t len)
{
    if (pos > 0 && IsTokenByte(text[pos - 1])) return false;
    if (pos + len < text.size() && IsTokenByte(text[pos + len])) return false;
    return true;
}

std::vector<Hit> FindAll(const std::string& pattern, std::string_view text)
{
    std::vector<Hit> hits;
    if (pattern.empty() || text.empty()) return hits;
    std::regex re;
    try
    {
        re = std::regex(pattern, std::regex::ECMAScript);
    }
    catch (const std::regex_error&)
    {
        return hits;  // config validation already reported it
    }
    std::string subject(text);
    for (auto it = std::sregex_iterator(subject.begin(), subject.end(), re);
         it != std::sregex_iterator(); ++it)
    {
        const std::smatch& m = *it;
        const std::size_t pos = static_cast<std::size_t>(m.position(0));
        const std::size_t len = static_cast<std::size_t>(m.length(0));
        if (len == 0) continue;
        hits.push_back(Hit{pos, len, m.str(0)});
    }
    return hits;
}

/// Number token -> micro-units. Both "0,45" and "0.45" mean the same value, so
/// a formatting change cannot be used to smuggle a number past the guard.
std::int64_t ParseNumberMicros(const std::string& token)
{
    std::string ascii;
    ascii.reserve(token.size());
    for (char c : token)
    {
        if (c == ',') ascii.push_back('.');
        else if (c != ' ') ascii.push_back(c);
    }
    return ToMicros(std::strtod(ascii.c_str(), nullptr));
}

std::int64_t MicrosOfValue(const AdvisoryValue& value)
{
    if (const auto* i = std::get_if<std::int64_t>(&value))
        return *i * kFull;
    if (const auto* d = std::get_if<double>(&value)) return ToMicros(*d);
    return 0;
}

/// The numeric values a reply may quote about one item.
std::vector<std::int64_t> ItemNumbers(const ScoredItem& item)
{
    std::vector<std::int64_t> out;
    for (const auto& [key, value] : item.item->fields)
    {
        (void)key;
        if (std::holds_alternative<std::int64_t>(value) ||
            std::holds_alternative<double>(value))
            out.push_back(MicrosOfValue(value));
    }
    out.push_back(static_cast<std::int64_t>(item.rank) * kFull);
    // The score is rendered as a whole percentage, so that integer is quotable.
    out.push_back((item.total_micros / 10000) * kFull);
    return out;
}

bool Contains(const std::vector<std::int64_t>& haystack, std::int64_t needle,
              std::int64_t tolerance)
{
    for (std::int64_t value : haystack)
    {
        const std::int64_t delta = value > needle ? value - needle : needle - value;
        if (delta <= tolerance) return true;
    }
    return false;
}

std::string Trimmed(std::string_view text)
{
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin])))
        ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])))
        --end;
    return std::string(text.substr(begin, end - begin));
}

void Add(std::vector<GuardViolation>& out, GuardCode code, std::string offender,
         std::string detail)
{
    out.push_back(GuardViolation{code, std::move(offender), std::move(detail)});
}

}  // namespace

const char* GuardCodeName(GuardCode code)
{
    switch (code)
    {
        case GuardCode::kEmptyReply: return "empty_reply";
        case GuardCode::kUnknownIdentifier: return "unknown_identifier";
        case GuardCode::kUnknownNumber: return "unknown_number";
        case GuardCode::kMisattributedNumber: return "misattributed_number";
        case GuardCode::kBannedPhrase: return "banned_phrase";
        case GuardCode::kMissingDisclaimer: return "missing_disclaimer";
        case GuardCode::kMissingEvidenceItem: return "missing_evidence_item";
    }
    return "unknown";
}

GuardVerdict CheckRenderedReply(std::string_view text,
                                const DecisionEvidence& evidence,
                                const SlotMap& slots,
                                const AdvisoryConfig& cfg)
{
    const auto started = std::chrono::steady_clock::now();
    GuardVerdict verdict;
    const std::string body = Trimmed(text);

    if (body.empty())
    {
        Add(verdict.violations, GuardCode::kEmptyReply, "", "reply is empty");
        verdict.ok = false;
        return verdict;
    }

    // ── identifiers ────────────────────────────────────────────────────────
    std::vector<std::string> allowed_identifiers = cfg.guard.extra_identifiers;
    for (const ScoredItem& item : evidence.top)
    {
        if (item.item == nullptr) continue;
        if (!item.item->token.empty()) allowed_identifiers.push_back(item.item->token);
        if (!item.item->id.empty()) allowed_identifiers.push_back(item.item->id);
    }
    const std::vector<Hit> identifiers = FindAll(cfg.guard.identifier_pattern,
                                                body);
    std::vector<char> masked(body.size(), 0);
    std::vector<Hit> unknown_identifiers;
    for (const Hit& hit : identifiers)
    {
        if (!Bounded(body, hit.pos, hit.len)) continue;
        for (std::size_t i = hit.pos; i < hit.pos + hit.len; ++i) masked[i] = 1;
        const bool known = std::find(allowed_identifiers.begin(),
                                     allowed_identifiers.end(),
                                     hit.text) != allowed_identifiers.end();
        if (!known) unknown_identifiers.push_back(hit);
    }
    for (const Hit& hit : unknown_identifiers)
        Add(verdict.violations, GuardCode::kUnknownIdentifier, hit.text,
            "identifier is not in the evidence");

    // ── numbers ────────────────────────────────────────────────────────────
    std::vector<std::int64_t> context_numbers;
    if (cfg.guard.numbers_from_slots)
        for (const auto& [key, value] : slots)
        {
            (void)key;
            if (std::holds_alternative<std::int64_t>(value) ||
                std::holds_alternative<double>(value))
                context_numbers.push_back(MicrosOfValue(value));
        }
    if (cfg.guard.numbers_from_top_k)
    {
        // Both counts are claims the evidence makes: how many items were
        // compared and how many were filtered out.
        context_numbers.push_back(
            static_cast<std::int64_t>(evidence.top.size()) * kFull);
        context_numbers.push_back(
            static_cast<std::int64_t>(evidence.rejected.size()) * kFull);
    }
    // Ranks 1..n are structural: a numbered list prints them before the item
    // they belong to, so they cannot be attributed to any single item's window.
    for (std::size_t i = 1; i <= evidence.top.size(); ++i)
        context_numbers.push_back(static_cast<std::int64_t>(i) * kFull);
    for (double extra : cfg.guard.extra_numbers)
        context_numbers.push_back(ToMicros(extra));

    std::vector<std::vector<std::int64_t>> item_numbers;
    item_numbers.reserve(evidence.top.size());
    for (const ScoredItem& item : evidence.top)
        item_numbers.push_back(ItemNumbers(item));

    std::vector<std::int64_t> universe = context_numbers;
    for (const std::vector<std::int64_t>& numbers : item_numbers)
        universe.insert(universe.end(), numbers.begin(), numbers.end());

    const std::int64_t tolerance = cfg.guard.number_tolerance_micros;
    std::vector<Hit> number_hits;
    for (const Hit& hit : FindAll(cfg.guard.number_pattern, body))
    {
        if (!Bounded(body, hit.pos, hit.len)) continue;
        bool masked_out = false;
        for (std::size_t i = hit.pos; i < hit.pos + hit.len; ++i)
            if (masked[i] != 0) masked_out = true;
        if (masked_out) continue;  // part of an identifier, already judged
        const std::int64_t micros = ParseNumberMicros(hit.text);
        if (!Contains(universe, micros, tolerance))
        {
            Add(verdict.violations, GuardCode::kUnknownNumber, hit.text,
                "number is not in the evidence");
            continue;
        }
        number_hits.push_back(hit);
    }

    // ── attribution ────────────────────────────────────────────────────────
    // Each item's mention opens a window that ends where the next item is
    // mentioned. Numbers inside it must belong to that item (or to the shared
    // context), which is what catches a swapped fee.
    struct Window
    {
        std::size_t begin = 0;
        std::size_t end = 0;
        std::size_t item = 0;
    };
    std::vector<Window> windows;
    for (std::size_t i = 0; i < evidence.top.size(); ++i)
    {
        const ScoredItem& item = evidence.top[i];
        if (item.item == nullptr || item.item->token.empty()) continue;
        const std::size_t pos = body.find(item.item->token);
        if (pos == std::string::npos) continue;
        windows.push_back(Window{pos, body.size(), i});
    }
    std::sort(windows.begin(), windows.end(),
              [](const Window& a, const Window& b) { return a.begin < b.begin; });
    for (std::size_t i = 0; i + 1 < windows.size(); ++i)
        windows[i].end = windows[i + 1].begin;

    for (const Hit& hit : number_hits)
    {
        for (const Window& window : windows)
        {
            if (hit.pos < window.begin || hit.pos >= window.end) continue;
            const std::int64_t micros = ParseNumberMicros(hit.text);
            if (Contains(context_numbers, micros, tolerance)) break;
            if (Contains(item_numbers[window.item], micros, tolerance)) break;
            Add(verdict.violations, GuardCode::kMisattributedNumber, hit.text,
                "number does not belong to " +
                    evidence.top[window.item].item->token);
            break;
        }
    }

    // ── banned phrases ─────────────────────────────────────────────────────
    const std::string folded = NormalizeUtf8(body, true);
    for (const std::string& phrase : cfg.guard.banned_phrases)
    {
        const std::string key = NormalizeUtf8(phrase, true);
        if (key.empty()) continue;
        if (folded.find(key) != std::string::npos)
            Add(verdict.violations, GuardCode::kBannedPhrase, phrase,
                "directive phrasing is not allowed");
    }

    // ── disclaimer ─────────────────────────────────────────────────────────
    // Both sides are folded the same way as the body; folding only one of them
    // made a disclaimer containing U+0451 unfindable in the reply.
    const std::string disclaimer = NormalizeUtf8(cfg.guard.required_disclaimer, true);
    if (!disclaimer.empty() && folded.find(disclaimer) == std::string::npos)
        Add(verdict.violations, GuardCode::kMissingDisclaimer, disclaimer,
            "the mandatory disclaimer is missing");

    // ── coverage ───────────────────────────────────────────────────────────
    if (cfg.guard.must_mention_all_evidence)
    {
        for (const ScoredItem& item : evidence.top)
        {
            if (item.item == nullptr) continue;
            if (!item.item->token.empty() &&
                body.find(item.item->token) == std::string::npos)
                Add(verdict.violations, GuardCode::kMissingEvidenceItem,
                    item.item->token, "a compared item is not mentioned");
        }
    }

    verdict.ok = verdict.violations.empty();
    const auto finished = std::chrono::steady_clock::now();
    verdict.micros = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(finished - started)
            .count());
    return verdict;
}

}  // namespace taskmosaic::advisory

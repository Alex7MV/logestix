#include "taskmosaic/advisory/extract.h"

#include <cmath>
#include <cstdlib>
#include <map>
#include <regex>

#include "taskmosaic/advisory/text.h"

namespace taskmosaic::advisory {
namespace {

/// Compiled declarative rules, cached per thread. Keyed by the pattern string
/// itself, so editing a rule invalidates its own entry: extraction runs on every
/// turn, and compiling an ECMAScript regex costs tens of microseconds — two
/// orders of magnitude more than the matching it guards.
const std::regex& CompiledRegex(const std::string& pattern)
{
    struct Cache
    {
        std::map<std::string, std::regex> by_pattern;
    };
    thread_local Cache cache;
    const auto it = cache.by_pattern.find(pattern);
    if (it != cache.by_pattern.end()) return it->second;
    // Bounded: a pathological config cannot grow this without limit.
    if (cache.by_pattern.size() >= 256) cache.by_pattern.clear();
    const auto inserted = cache.by_pattern.emplace(
        pattern, std::regex(pattern, std::regex::ECMAScript));
    return inserted.first->second;
}

bool IsNumericType(SlotType type)
{
    return type == SlotType::kInteger || type == SlotType::kFloat;
}

/// Matching is done on the yo-folded (U+0451 -> U+0435) normalisation of both
/// sides: a user who types the e-spelling and a config that declares the
/// yo-spelling are talking about the same phrase. Anything else (case,
/// whitespace, punctuation) is already folded by NormalizeUtf8.
std::string PhraseKey(std::string_view text)
{
    return NormalizeUtf8(text, true);
}

double ParseNumberToken(const std::string& token)
{
    std::string ascii;
    ascii.reserve(token.size());
    for (char c : token) ascii.push_back(c == ',' ? '.' : c);
    return std::strtod(ascii.c_str(), nullptr);
}

double NumericOf(const AdvisoryValue& value)
{
    if (const auto* i = std::get_if<std::int64_t>(&value))
        return static_cast<double>(*i);
    if (const auto* d = std::get_if<double>(&value)) return *d;
    return 0.0;
}

/// Value equality at the precision the pipeline actually keeps: numbers compare
/// in micro-units, so re-stating 20,50 after 20.5 is not a change.
bool SameValue(const AdvisoryValue& a, const AdvisoryValue& b)
{
    const bool a_num = std::holds_alternative<std::int64_t>(a) ||
        std::holds_alternative<double>(a);
    const bool b_num = std::holds_alternative<std::int64_t>(b) ||
        std::holds_alternative<double>(b);
    if (a_num && b_num) return ToMicros(NumericOf(a)) == ToMicros(NumericOf(b));
    if (std::holds_alternative<bool>(a) && std::holds_alternative<bool>(b))
        return std::get<bool>(a) == std::get<bool>(b);
    if (std::holds_alternative<std::string>(a) &&
        std::holds_alternative<std::string>(b))
        return std::get<std::string>(a) == std::get<std::string>(b);
    return false;
}

}  // namespace

std::vector<std::string> MissingRequired(const SlotMap& slots,
                                         const AdvisoryConfig& cfg)
{
    std::vector<std::string> missing;
    for (const SlotSchemaEntry& slot : cfg.slots)
    {
        if (!slot.required) continue;
        if (slots.find(slot.key) == slots.end()) missing.push_back(slot.key);
    }
    return missing;
}

ExtractionResult ExtractSlots(std::string_view utterance, SlotMap& slots,
                              const AdvisoryConfig& cfg,
                              bool& wants_explanation_sticky)
{
    ExtractionResult result;
    const std::string norm = PhraseKey(utterance);

    for (const SlotSchemaEntry& slot : cfg.slots)
    {
        const std::pair<std::string, AdvisoryValue>* best = nullptr;
        std::size_t best_len = 0;
        std::size_t best_pos = std::string::npos;
        for (const auto& phrase : slot.phrases)
        {
            const std::string key = PhraseKey(phrase.first);
            if (key.empty()) continue;
            const std::size_t pos = FindPhrase(norm, key);
            if (pos == std::string::npos) continue;
            if (best == nullptr || key.size() > best_len ||
                (key.size() == best_len && pos < best_pos))
            {
                best = &phrase;
                best_len = key.size();
                best_pos = pos;
            }
        }

        AdvisoryValue value{std::string{}};
        std::string matched_text;
        bool have = false;
        bool from_regex = false;
        if (best != nullptr)
        {
            value = best->second;
            matched_text = best->first;
            have = true;
        }

        // A numeric slot prefers a captured number over a phrase: a "5 years"
        // phrase is more precise than a phrase table could be. Every other type
        // keeps the phrase and only falls back to a regex rule.
        if (!slot.regex.empty() && (IsNumericType(slot.type) || !have))
        {
            for (const RegexRule& rule : slot.regex)
            {
                std::regex re;
                try
                {
                    re = CompiledRegex(rule.pattern);
                }
                catch (const std::regex_error&)
                {
                    continue;  // config validation already reported it
                }
                std::smatch match;
                if (!std::regex_search(norm, match, re)) continue;
                const int group = rule.capture_group;
                if (group <= 0 || group >= static_cast<int>(match.size()) ||
                    !match[group].matched)
                    continue;
                // The trace shows what the user said ("7 years"), the value comes
                // from the captured number.
                matched_text = match[0].str();
                const std::string number_text = match[group].str();
                const double raw = ParseNumberToken(number_text) *
                        rule.multiplier +
                    rule.offset;
                if (slot.type == SlotType::kInteger)
                    value = static_cast<std::int64_t>(std::llround(raw));
                else if (slot.type == SlotType::kFloat)
                    value = raw;
                else
                    value = matched_text;
                have = true;
                from_regex = true;
                break;
            }
        }

        if (!have) continue;

        bool clamped = false;
        double before_clamp = 0.0;
        if (IsNumericType(slot.type))
        {
            double numeric = NumericOf(value);
            before_clamp = numeric;
            if (slot.has_min && numeric < slot.min_value)
            {
                numeric = slot.min_value;
                clamped = true;
            }
            if (slot.has_max && numeric > slot.max_value)
            {
                numeric = slot.max_value;
                clamped = true;
            }
            if (clamped)
            {
                if (slot.type == SlotType::kInteger)
                    value = static_cast<std::int64_t>(std::llround(numeric));
                else
                    value = numeric;
            }
        }

        const auto previous = slots.find(slot.key);
        if (previous == slots.end() || !SameValue(previous->second, value))
        {
            slots[slot.key] = value;
            result.changed = true;
        }

        SlotMatch match;
        match.slot = slot.key;
        match.matched_text = matched_text;
        match.from_regex = from_regex;
        match.clamped = clamped;
        match.before_clamp = before_clamp;
        result.matches.push_back(std::move(match));
    }

    for (const std::string& phrase : cfg.explain.phrases)
    {
        const std::string key = PhraseKey(phrase);
        if (key.empty()) continue;
        if (FindPhrase(norm, key) != std::string::npos)
        {
            result.wants_explanation = true;
            break;
        }
    }
    wants_explanation_sticky = wants_explanation_sticky ||
        result.wants_explanation;
    result.wants_explanation = wants_explanation_sticky;

    for (const std::string& phrase : cfg.objection.phrases)
    {
        const std::string key = PhraseKey(phrase);
        if (key.empty()) continue;
        if (FindPhrase(norm, key) != std::string::npos)
        {
            result.objection = true;
            result.objection_answer = cfg.objection.answer;
            break;
        }
    }

    result.missing_required_slots = MissingRequired(slots, cfg);
    return result;
}

}  // namespace taskmosaic::advisory

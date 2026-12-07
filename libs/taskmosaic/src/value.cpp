#include "taskmosaic/advisory/value.h"

#include <cmath>
#include <cstdlib>

namespace taskmosaic::advisory {
namespace {

constexpr std::int64_t kMicrosPerUnit = 1000000;

// Rounding is half-up on the absolute value so negative and positive values
// render symmetrically; the guard compares magnitudes as well as signs.
std::int64_t RoundHalfUp(std::int64_t value, std::int64_t units)
{
    const std::int64_t magnitude = value < 0 ? -value : value;
    const std::int64_t scaled =
        (magnitude * units + kMicrosPerUnit / 2) / kMicrosPerUnit;
    return value < 0 ? -scaled : scaled;
}

}  // namespace

bool ParseSlotType(std::string_view name, SlotType& out)
{
    if (name == "integer") { out = SlotType::kInteger; return true; }
    if (name == "float") { out = SlotType::kFloat; return true; }
    if (name == "enum") { out = SlotType::kEnum; return true; }
    if (name == "boolean") { out = SlotType::kBoolean; return true; }
    if (name == "string") { out = SlotType::kString; return true; }
    return false;
}

const char* SlotTypeName(SlotType type)
{
    switch (type)
    {
        case SlotType::kInteger: return "integer";
        case SlotType::kFloat: return "float";
        case SlotType::kEnum: return "enum";
        case SlotType::kBoolean: return "boolean";
        case SlotType::kString: return "string";
    }
    return "string";
}

std::int64_t ToMicros(double value)
{
    return static_cast<std::int64_t>(std::llround(value * 1e6));
}

std::string FormatMicros(std::int64_t micros, int decimals, char separator)
{
    if (decimals < 0) decimals = 0;
    if (decimals > 6) decimals = 6;

    std::int64_t units = 1;
    for (int i = 0; i < decimals; ++i) units *= 10;

    const std::int64_t scaled = RoundHalfUp(micros, units);
    const std::int64_t magnitude = scaled < 0 ? -scaled : scaled;

    std::string digits = std::to_string(magnitude);
    std::string out;
    if (decimals > 0)
    {
        if (digits.size() <= static_cast<std::size_t>(decimals))
        {
            digits.insert(0, static_cast<std::size_t>(decimals) + 1 - digits.size(),
                          '0');
        }
        out = digits.substr(0, digits.size() - static_cast<std::size_t>(decimals));
        out += separator;
        out += digits.substr(digits.size() - static_cast<std::size_t>(decimals));
    }
    else
    {
        out = digits;
    }
    if (scaled < 0) out.insert(out.begin(), '-');
    return out;
}

std::string ToString(const AdvisoryValue& value)
{
    if (const auto* i = std::get_if<std::int64_t>(&value))
        return std::to_string(*i);
    if (const auto* d = std::get_if<double>(&value))
    {
        std::string s = FormatMicros(ToMicros(*d), 6, '.');
        if (s.find('.') != std::string::npos)
        {
            while (!s.empty() && s.back() == '0') s.pop_back();
            if (!s.empty() && s.back() == '.') s.pop_back();
        }
        if (s == "-0") s = "0";
        return s;
    }
    if (const auto* b = std::get_if<bool>(&value))
        return *b ? "true" : "false";
    return std::get<std::string>(value);
}

}  // namespace taskmosaic::advisory

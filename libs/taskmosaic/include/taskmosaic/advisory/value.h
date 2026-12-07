#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <variant>

namespace taskmosaic::advisory {

/// Declared type of one client slot or one catalogue field. The pipeline is
/// type-driven: extraction, scoring and the guard all dispatch on this, so a
/// second domain is a new JSON document rather than new C++.
enum class SlotType { kInteger, kFloat, kEnum, kBoolean, kString };

/// Parses the declarative spelling ("integer", "float", "enum", "boolean",
/// "string"). Returns false and leaves @p out untouched for anything else.
bool ParseSlotType(std::string_view name, SlotType& out);

/// The declarative spelling of @p type, stable enough to appear in trace output.
const char* SlotTypeName(SlotType type);

/// One typed value crossing a node boundary. Integers are months/points-sized,
/// doubles are percentages at the JSON boundary, booleans are flags, strings are
/// enum members and free text.
using AdvisoryValue = std::variant<std::int64_t, double, bool, std::string>;

/// Fixed-point encoding used by scoring and by the guard: 1e6 micro-units per
/// one. Rounding is half-away-from-zero via llround, so a value parsed twice
/// lands on the same integer.
std::int64_t ToMicros(double value);

/// Renders micro-units with exactly @p decimals digits and @p separator as the
/// decimal mark ('0.45' vs '0,45'). The value is rounded half-up at that
/// precision, so the guard (which compares values, not spellings) accepts both.
std::string FormatMicros(std::int64_t micros, int decimals, char separator);

/// Canonical textual form of a value: integers as-is, doubles without trailing
/// zeroes (up to 6 decimals), booleans as "true"/"false", strings verbatim.
std::string ToString(const AdvisoryValue& value);

}  // namespace taskmosaic::advisory

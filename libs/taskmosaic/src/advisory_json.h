// Private to libs/taskmosaic: the simdjson readers shared by the DAG config and
// the catalogue parser. Header-only and inline so both TUs stay simple; it is
// not installed and not part of the public include tree.
#pragma once

#include <simdjson.h>

#include <cstddef>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "taskmosaic/advisory/config.h"
#include "taskmosaic/advisory/value.h"

namespace taskmosaic::advisory::detail {

using simdjson::dom::array;
using simdjson::dom::element;
using simdjson::dom::element_type;

inline void Fail(std::vector<ConfigError>& errs, const std::string& path,
                 const std::string& message)
{
    errs.push_back(ConfigError{path, message});
}

inline std::string Index(const char* base, std::size_t i)
{
    return std::string(base) + "[" + std::to_string(i) + "]";
}

inline bool Field(const element& obj, std::string_view key, element& out)
{
    return obj[key].get(out) == simdjson::SUCCESS;
}

inline bool Str(const element& obj, std::string_view key, std::string& out)
{
    element v;
    if (!Field(obj, key, v)) return false;
    std::string_view sv;
    if (v.get_string().get(sv) != simdjson::SUCCESS) return false;
    out.assign(sv);
    return true;
}

inline bool Num(const element& obj, std::string_view key, double& out)
{
    element v;
    if (!Field(obj, key, v)) return false;
    if (v.get_double().get(out) == simdjson::SUCCESS) return true;
    std::int64_t i = 0;
    if (v.get_int64().get(i) == simdjson::SUCCESS)
    {
        out = static_cast<double>(i);
        return true;
    }
    return false;
}

inline bool Int(const element& obj, std::string_view key, std::int64_t& out)
{
    element v;
    if (!Field(obj, key, v)) return false;
    return v.get_int64().get(out) == simdjson::SUCCESS;
}

inline bool Bool(const element& obj, std::string_view key, bool& out)
{
    element v;
    if (!Field(obj, key, v)) return false;
    return v.get_bool().get(out) == simdjson::SUCCESS;
}

inline bool Arr(const element& obj, std::string_view key, array& out)
{
    element v;
    if (!Field(obj, key, v)) return false;
    return v.get_array().get(out) == simdjson::SUCCESS;
}

inline bool Obj(const element& obj, std::string_view key, element& out)
{
    if (!Field(obj, key, out)) return false;
    return out.type() == element_type::OBJECT;
}

inline bool IsNumeric(SlotType t)
{
    return t == SlotType::kInteger || t == SlotType::kFloat;
}

/// Reads one JSON value as the declared type. A numeric field accepts an integer
/// where the document wrote `0` instead of `0.0`.
inline bool ParseValue(const element& v, SlotType type, AdvisoryValue& out)
{
    switch (type)
    {
        case SlotType::kInteger:
        {
            std::int64_t i = 0;
            if (v.get_int64().get(i) != simdjson::SUCCESS) return false;
            out = i;
            return true;
        }
        case SlotType::kFloat:
        {
            double d = 0.0;
            if (v.get_double().get(d) == simdjson::SUCCESS)
            {
                out = d;
                return true;
            }
            std::int64_t i = 0;
            if (v.get_int64().get(i) != simdjson::SUCCESS) return false;
            out = static_cast<double>(i);
            return true;
        }
        case SlotType::kBoolean:
        {
            bool b = false;
            if (v.get_bool().get(b) != simdjson::SUCCESS) return false;
            out = b;
            return true;
        }
        case SlotType::kEnum:
        case SlotType::kString:
        {
            std::string_view sv;
            if (v.get_string().get(sv) != simdjson::SUCCESS) return false;
            out = std::string(sv);
            return true;
        }
    }
    return false;
}

inline bool Compiles(const std::string& pattern)
{
    try
    {
        const std::regex probe(pattern, std::regex::ECMAScript);
        (void)probe;
        return true;
    }
    catch (const std::regex_error&)
    {
        return false;
    }
}

inline bool ParseCriterionKind(std::string_view name, CriterionKind& out)
{
    if (name == "numeric_range") { out = CriterionKind::kNumericRange; return true; }
    if (name == "enum_rank") { out = CriterionKind::kEnumRank; return true; }
    if (name == "client_cap") { out = CriterionKind::kClientCap; return true; }
    if (name == "match") { out = CriterionKind::kMatch; return true; }
    return false;
}

inline bool ParseDirection(std::string_view name, Direction& out)
{
    if (name == "higher_better" || name == "higher_index_better")
    {
        out = Direction::kHigherBetter;
        return true;
    }
    if (name == "lower_better" || name == "lower_index_better")
    {
        out = Direction::kLowerBetter;
        return true;
    }
    return false;
}

inline bool KnownOp(const std::string& op)
{
    return op == "eq" || op == "ne" || op == "lt" || op == "le" || op == "gt" ||
           op == "ge" || op == "in";
}

}  // namespace taskmosaic::advisory::detail

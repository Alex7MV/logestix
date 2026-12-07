#include "taskmosaic/advisory/config.h"

#include <simdjson.h>

#include <fstream>
#include <regex>
#include <sstream>

#include "taskmosaic/advisory/text.h"

namespace taskmosaic::advisory {
namespace {

using simdjson::dom::array;
using simdjson::dom::element;
using simdjson::dom::element_type;

void Fail(std::vector<ConfigError>& errs, const std::string& path,
          const std::string& message)
{
    errs.push_back(ConfigError{path, message});
}

std::string Index(const char* base, std::size_t i)
{
    return std::string(base) + "[" + std::to_string(i) + "]";
}

bool Field(const element& obj, const char* key, element& out)
{
    return obj[key].get(out) == simdjson::SUCCESS;
}

bool Str(const element& obj, const char* key, std::string& out)
{
    element v;
    if (!Field(obj, key, v)) return false;
    std::string_view sv;
    if (v.get_string().get(sv) != simdjson::SUCCESS) return false;
    out.assign(sv);
    return true;
}

bool Num(const element& obj, const char* key, double& out)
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

bool Int(const element& obj, const char* key, std::int64_t& out)
{
    element v;
    if (!Field(obj, key, v)) return false;
    return v.get_int64().get(out) == simdjson::SUCCESS;
}

bool Bool(const element& obj, const char* key, bool& out)
{
    element v;
    if (!Field(obj, key, v)) return false;
    return v.get_bool().get(out) == simdjson::SUCCESS;
}

bool Arr(const element& obj, const char* key, array& out)
{
    element v;
    if (!Field(obj, key, v)) return false;
    return v.get_array().get(out) == simdjson::SUCCESS;
}

bool Obj(const element& obj, const char* key, element& out)
{
    if (!Field(obj, key, out)) return false;
    return out.type() == element_type::OBJECT;
}

bool IsNumeric(SlotType t)
{
    return t == SlotType::kInteger || t == SlotType::kFloat;
}

/// Reads one JSON value as the declared slot/catalogue type. Enums are strings
/// by construction; a numeric field accepts an integer where the document wrote
/// `0` instead of `0.0`.
bool ParseValue(const element& v, SlotType type, AdvisoryValue& out)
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

bool Compiles(const std::string& pattern)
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

bool ParseCriterionKind(std::string_view name, CriterionKind& out)
{
    if (name == "numeric_range") { out = CriterionKind::kNumericRange; return true; }
    if (name == "enum_rank") { out = CriterionKind::kEnumRank; return true; }
    if (name == "client_cap") { out = CriterionKind::kClientCap; return true; }
    if (name == "match") { out = CriterionKind::kMatch; return true; }
    return false;
}

bool ParseDirection(std::string_view name, Direction& out)
{
    if (name == "higher_better") { out = Direction::kHigherBetter; return true; }
    if (name == "lower_better") { out = Direction::kLowerBetter; return true; }
    return false;
}

bool KnownOp(const std::string& op)
{
    return op == "eq" || op == "ne" || op == "lt" || op == "le" || op == "gt" ||
           op == "ge" || op == "in";
}

// ── section parsers ────────────────────────────────────────────────────────

void ParseSlots(const element& root, AdvisoryConfig& cfg,
                std::vector<ConfigError>& errs)
{
    array slots;
    if (!Arr(root, "slots", slots))
    {
        Fail(errs, "slots", "slots must be an array");
        return;
    }
    std::size_t index = 0;
    for (element item : slots)
    {
        const std::string base = Index("slots", index);
        SlotSchemaEntry slot;
        if (!Str(item, "key", slot.key) || slot.key.empty())
            Fail(errs, base + ".key", "slot needs a non-empty key");
        else
            for (const SlotSchemaEntry& seen : cfg.slots)
                if (seen.key == slot.key)
                    Fail(errs, base + ".key",
                         "duplicate slot key '" + slot.key + "'");

        std::string type_name;
        if (!Str(item, "type", type_name) ||
            !ParseSlotType(type_name, slot.type))
        {
            Fail(errs, base + ".type",
                 "slot type must be integer|float|enum|boolean|string");
            // Skip the rest: a mistyped slot cannot be coerced, and reporting
            // every downstream consequence of one typo buries the cause.
            cfg.slots.push_back(std::move(slot));
            ++index;
            continue;
        }

        if (!Str(item, "label", slot.label) || slot.label.empty())
            Fail(errs, base + ".label", "slot needs a human label");

        Bool(item, "required", slot.required);
        Str(item, "help", slot.help);

        std::string question;
        if (!Str(item, "question", question) || question.empty())
        {
            if (slot.required)
                Fail(errs, base + ".question",
                     "a required slot must carry the question that fills it");
        }
        slot.question = question;

        double lo = 0.0, hi = 0.0;
        if (Num(item, "min", lo))
        {
            slot.has_min = true;
            slot.min_value = lo;
        }
        if (Num(item, "max", hi))
        {
            slot.has_max = true;
            slot.max_value = hi;
        }
        if (slot.has_min && slot.has_max && slot.min_value > slot.max_value)
            Fail(errs, base + ".min", "slot min must not exceed its max");

        array values;
        if (Arr(item, "values", values))
        {
            for (element v : values)
            {
                std::string_view sv;
                if (v.get_string().get(sv) == simdjson::SUCCESS)
                    slot.values.emplace_back(sv);
            }
        }
        if (slot.type == SlotType::kEnum && slot.values.empty())
            Fail(errs, base + ".values", "an enum slot needs its values");

        array phrases;
        if (Arr(item, "phrases", phrases))
        {
            std::size_t p = 0;
            for (element ph : phrases)
            {
                const std::string pbase = base + ".phrases[" +
                    std::to_string(p) + "]";
                std::string text;
                if (!Str(ph, "phrase", text) || text.empty())
                    Fail(errs, pbase + ".phrase", "phrase must be non-empty");
                element raw;
                AdvisoryValue value{std::string{}};
                if (!Field(ph, "value", raw) ||
                    !ParseValue(raw, slot.type, value))
                {
                    Fail(errs, pbase + ".value",
                         "phrase value does not match the slot type");
                }
                else if (slot.type == SlotType::kEnum)
                {
                    const auto* s = std::get_if<std::string>(&value);
                    const bool member = s != nullptr &&
                        std::find(slot.values.begin(), slot.values.end(), *s) !=
                        slot.values.end();
                    if (!member)
                        Fail(errs, pbase + ".value",
                             "phrase value is not one of the declared values");
                    else
                        slot.phrases.emplace_back(NormalizeUtf8(text), value);
                }
                else if (!text.empty())
                {
                    slot.phrases.emplace_back(NormalizeUtf8(text), value);
                }
                ++p;
            }
        }

        array regexes;
        if (Arr(item, "regex", regexes))
        {
            std::size_t r = 0;
            for (element re : regexes)
            {
                const std::string rbase = base + ".regex[" + std::to_string(r) + "]";
                RegexRule rule;
                if (!Str(re, "pattern", rule.pattern) || rule.pattern.empty())
                {
                    Fail(errs, rbase + ".pattern", "regex rule needs a pattern");
                }
                else if (!Compiles(rule.pattern))
                {
                    Fail(errs, rbase + ".pattern",
                         "regex rule does not compile: " + rule.pattern);
                }
                std::int64_t group = 1;
                if (Int(re, "capture_group", group))
                    rule.capture_group = static_cast<int>(group);
                if (rule.capture_group < 0)
                    Fail(errs, rbase + ".capture_group",
                         "capture_group must be 0 or positive");
                Num(re, "multiplier", rule.multiplier);
                Num(re, "offset", rule.offset);
                slot.regex.push_back(std::move(rule));
                ++r;
            }
        }

        cfg.slots.push_back(std::move(slot));
        ++index;
    }
}

void ParseCatalogSchema(const element& root, AdvisoryConfig& cfg,
                        std::vector<ConfigError>& errs)
{
    element cat;
    if (!Obj(root, "catalog", cat))
    {
        Fail(errs, "catalog", "catalog schema is required");
        return;
    }
    Str(cat, "id_field", cfg.catalog.id_field);
    Str(cat, "label_field", cfg.catalog.label_field);
    Str(cat, "token_field", cfg.catalog.token_field);
    Str(cat, "pros_field", cfg.catalog.pros_field);
    Str(cat, "cons_field", cfg.catalog.cons_field);

    array fields;
    if (!Arr(cat, "fields", fields) || fields.size() == 0)
    {
        Fail(errs, "catalog.fields", "catalog needs at least one field");
        return;
    }
    std::size_t index = 0;
    for (element f : fields)
    {
        const std::string base = Index("catalog.fields", index);
        CatalogFieldSchema field;
        if (!Str(f, "key", field.key) || field.key.empty())
            Fail(errs, base + ".key", "field needs a non-empty key");
        else
            for (const CatalogFieldSchema& seen : cfg.catalog.fields)
                if (seen.key == field.key)
                    Fail(errs, base + ".key",
                         "duplicate field key '" + field.key + "'");
        std::string type_name;
        if (!Str(f, "type", type_name) ||
            !ParseSlotType(type_name, field.type))
            Fail(errs, base + ".type", "field type must be integer|float|enum|boolean|string");
        Bool(f, "required", field.required);
        cfg.catalog.fields.push_back(std::move(field));
        ++index;
    }
}

void ParseIntents(const element& root, AdvisoryConfig& cfg,
                  std::vector<ConfigError>& errs)
{
    element intents;
    if (!Obj(root, "intents", intents)) return;
    for (const std::pair<const char*, IntentConfig*> which :
         {std::pair<const char*, IntentConfig*>{"explain_from_scratch", &cfg.explain},
          std::pair<const char*, IntentConfig*>{"objection", &cfg.objection}})
    {
        element node;
        if (!Obj(intents, which.first, node)) continue;
        const std::string base = std::string("intents.") + which.first;
        array phrases;
        if (!Arr(node, "phrases", phrases))
            Fail(errs, base + ".phrases", "intent needs a phrase list");
        for (element p : phrases)
        {
            std::string_view sv;
            if (p.get_string().get(sv) == simdjson::SUCCESS && !sv.empty())
                which.second->phrases.push_back(NormalizeUtf8(sv));
        }
        Str(node, "answer", which.second->answer);
    }
}

void ParseConstraints(const element& root, AdvisoryConfig& cfg,
                      std::vector<ConfigError>& errs)
{
    array constraints;
    if (!Arr(root, "hard_constraints", constraints)) return;
    std::size_t index = 0;
    for (element c : constraints)
    {
        const std::string base = Index("hard_constraints", index);
        HardConstraint hard;
        if (!Str(c, "id", hard.id) || hard.id.empty())
            Fail(errs, base + ".id", "constraint needs a non-empty id");
        if (!Str(c, "reason", hard.reason) || hard.reason.empty())
            Fail(errs, base + ".reason",
                 "constraint needs the reason shown to the user");

        element when;
        if (Obj(c, "when", when))
        {
            ConstraintWhen w;
            if (!Str(when, "slot", w.slot) || w.slot.empty())
                Fail(errs, base + ".when.slot", "when needs a slot");
            if (!Str(when, "op", w.op)) w.op = "eq";
            element v;
            bool ok = false;
            if (Field(when, "value", v))
            {
                if (const SlotSchemaEntry* s = cfg.FindSlot(w.slot))
                    ok = ParseValue(v, s->type == SlotType::kEnum
                                           ? SlotType::kEnum
                                           : s->type,
                                    w.value);
                else
                    ok = ParseValue(v, SlotType::kString, w.value);
            }
            if (!ok)
                Fail(errs, base + ".when.value",
                     "when.value must match the slot type");
            if (!KnownOp(w.op))
                Fail(errs, base + ".when.op", "unknown comparison operator");
            hard.when = w;
        }

        element check;
        if (!Obj(c, "check", check))
        {
            Fail(errs, base + ".check", "constraint needs a check");
            cfg.hard_constraints.push_back(std::move(hard));
            ++index;
            continue;
        }
        if (!Str(check, "field", hard.check.field) || hard.check.field.empty())
            Fail(errs, base + ".check.field", "check needs a field");
        if (!Str(check, "op", hard.check.op)) hard.check.op = "eq";
        if (!KnownOp(hard.check.op))
            Fail(errs, base + ".check.op", "unknown comparison operator");

        element value;
        const bool has_value = Field(check, "value", value);
        const bool has_slot = Str(check, "slot", hard.check.slot);
        if (has_value == has_slot)
            Fail(errs, base + ".check",
                 "check takes exactly one of value or slot");
        else if (has_value)
        {
            const CatalogFieldSchema* f =
                cfg.FindCatalogField(hard.check.field);
            const SlotType type = f ? f->type : SlotType::kString;
            if (value.type() == element_type::ARRAY && hard.check.op == "in")
            {
                array items;
                if (value.get_array().get(items) != simdjson::SUCCESS)
                    Fail(errs, base + ".check.value", "in needs an array");
                for (element v : items)
                {
                    AdvisoryValue parsed{std::string{}};
                    if (!ParseValue(v, type, parsed))
                    {
                        Fail(errs, base + ".check.value",
                             "in element does not match the field type");
                        break;
                    }
                    hard.check.in_values.push_back(std::move(parsed));
                }
            }
            else
            {
                AdvisoryValue parsed{std::string{}};
                if (!ParseValue(value, type, parsed))
                    Fail(errs, base + ".check.value",
                         "check.value does not match the field type");
                else
                    hard.check.literal = parsed;
            }
        }
        cfg.hard_constraints.push_back(std::move(hard));
        ++index;
    }
}

void ParseScoring(const element& root, AdvisoryConfig& cfg,
                  std::vector<ConfigError>& errs)
{
    element scoring;
    if (!Obj(root, "scoring", scoring))
    {
        Fail(errs, "scoring", "scoring is required");
        return;
    }
    std::int64_t top_k = cfg.scoring.top_k;
    if (Int(scoring, "top_k", top_k))
        cfg.scoring.top_k = static_cast<int>(top_k);

    element div;
    if (Obj(scoring, "diversification", div))
    {
        Str(div, "field", cfg.scoring.diversification.field);
        std::int64_t cap = 0;
        if (Int(div, "max_per_group", cap))
            cfg.scoring.diversification.max_per_group = static_cast<int>(cap);
    }

    array criteria;
    if (!Arr(scoring, "criteria", criteria) || criteria.size() == 0)
    {
        Fail(errs, "scoring.criteria", "scoring needs at least one criterion");
        return;
    }
    std::size_t index = 0;
    for (element c : criteria)
    {
        const std::string base = Index("scoring.criteria", index);
        Criterion crit;
        if (!Str(c, "id", crit.id) || crit.id.empty())
            Fail(errs, base + ".id", "criterion needs a non-empty id");
        Str(c, "label", crit.label);
        std::int64_t weight = 0;
        if (!Int(c, "weight", weight) || weight < 0)
            Fail(errs, base + ".weight", "weight must be a non-negative integer");
        crit.weight = static_cast<int>(weight);

        std::string kind;
        if (!Str(c, "kind", kind) || !ParseCriterionKind(kind, crit.kind))
        {
            Fail(errs, base + ".kind",
                 "kind must be numeric_range|enum_rank|client_cap|match");
        }
        if (!Str(c, "field", crit.field) || crit.field.empty())
            Fail(errs, base + ".field", "criterion needs a catalogue field");

        std::string direction;
        if (Str(c, "direction", direction) &&
            !ParseDirection(direction, crit.direction))
            Fail(errs, base + ".direction",
                 "direction must be higher_better|lower_better");

        array range;
        if (Arr(c, "range", range) && range.size() == 2)
        {
            double lo = 0.0, hi = 0.0;
            if (range.at(0).get_double().get(lo) != simdjson::SUCCESS ||
                range.at(1).get_double().get(hi) != simdjson::SUCCESS)
            {
                std::int64_t a = 0, b = 0;
                if (range.at(0).get_int64().get(a) == simdjson::SUCCESS &&
                    range.at(1).get_int64().get(b) == simdjson::SUCCESS)
                {
                    lo = static_cast<double>(a);
                    hi = static_cast<double>(b);
                }
            }
            crit.lo = lo;
            crit.hi = hi;
        }

        array ranks;
        if (Arr(c, "ranks", ranks))
            for (element r : ranks)
            {
                std::string_view sv;
                if (r.get_string().get(sv) == simdjson::SUCCESS)
                    crit.ranks.emplace_back(sv);
            }

        Str(c, "slot", crit.slot);
        Bool(c, "optional", crit.optional);
        Num(c, "cap_range", crit.cap_range);
        cfg.scoring.criteria.push_back(std::move(crit));
        ++index;
    }
}

void ParseGuard(const element& root, AdvisoryConfig& cfg,
                std::vector<ConfigError>& errs)
{
    element guard;
    if (!Obj(root, "guard", guard))
    {
        Fail(errs, "guard", "guard is required");
        return;
    }
    if (!Str(guard, "identifier_pattern", cfg.guard.identifier_pattern) ||
        cfg.guard.identifier_pattern.empty())
        Fail(errs, "guard.identifier_pattern",
             "an identifier pattern is required");
    else if (!Compiles(cfg.guard.identifier_pattern))
        Fail(errs, "guard.identifier_pattern",
             "identifier pattern does not compile");

    if (!Str(guard, "number_pattern", cfg.guard.number_pattern) ||
        cfg.guard.number_pattern.empty())
        Fail(errs, "guard.number_pattern", "a number pattern is required");
    else if (!Compiles(cfg.guard.number_pattern))
        Fail(errs, "guard.number_pattern", "number pattern does not compile");

    array extra;
    if (Arr(guard, "extra_identifiers", extra))
        for (element e : extra)
        {
            std::string_view sv;
            if (e.get_string().get(sv) == simdjson::SUCCESS)
                cfg.guard.extra_identifiers.emplace_back(sv);
        }

    std::int64_t tolerance = 0;
    if (Int(guard, "number_tolerance_micros", tolerance))
        cfg.guard.number_tolerance_micros = tolerance;
    Bool(guard, "numbers_from_slots", cfg.guard.numbers_from_slots);
    Bool(guard, "numbers_from_top_k", cfg.guard.numbers_from_top_k);
    element numbers;
    if (Field(guard, "extra_numbers", numbers) &&
        numbers.type() == element_type::ARRAY)
    {
        array extra_numbers;
        numbers.get_array().get(extra_numbers);
        for (element n : extra_numbers)
        {
            double d = 0.0;
            if (n.get_double().get(d) == simdjson::SUCCESS)
                cfg.guard.extra_numbers.push_back(d);
            else
            {
                std::int64_t i = 0;
                if (n.get_int64().get(i) == simdjson::SUCCESS)
                    cfg.guard.extra_numbers.push_back(static_cast<double>(i));
            }
        }
    }

    array banned;
    if (Arr(guard, "banned_phrases", banned))
        for (element b : banned)
        {
            std::string_view sv;
            if (b.get_string().get(sv) == simdjson::SUCCESS && !sv.empty())
                cfg.guard.banned_phrases.push_back(NormalizeUtf8(sv));
        }

    Str(guard, "required_disclaimer", cfg.guard.required_disclaimer);
    Bool(guard, "must_mention_all_evidence",
         cfg.guard.must_mention_all_evidence);
}

void ParseRender(const element& root, AdvisoryConfig& cfg,
                 std::vector<ConfigError>& errs)
{
    element render;
    if (!Obj(root, "render", render))
    {
        Fail(errs, "render", "render is required");
        return;
    }
    std::int64_t retries = cfg.render.max_retries;
    if (Int(render, "max_retries", retries))
        cfg.render.max_retries = static_cast<int>(retries);
    std::int64_t limit = cfg.render.clarifier_limit;
    if (Int(render, "clarifier_limit", limit))
        cfg.render.clarifier_limit = static_cast<int>(limit);

    Str(render, "brief", cfg.render.brief);
    Str(render, "reply_template", cfg.render.reply_template);
    Str(render, "objection_template", cfg.render.objection_template);
    Str(render, "fallback_template", cfg.render.fallback_template);

    std::string separator;
    if (Str(render, "decimal_separator", separator) && !separator.empty())
    {
        if (separator.size() != 1)
            Fail(errs, "render.decimal_separator",
                 "decimal separator must be one byte");
        else
            cfg.render.decimal_separator = separator[0];
    }
}

// ── cross-section validation ───────────────────────────────────────────────

void ValidateSemantics(AdvisoryConfig& cfg, std::vector<ConfigError>& errs)
{
    if (cfg.schema_version != 1)
        Fail(errs, "schema_version", "only schema_version 1 is understood");

    int weight_total = 0;
    for (std::size_t i = 0; i < cfg.scoring.criteria.size(); ++i)
    {
        const Criterion& c = cfg.scoring.criteria[i];
        const std::string base = Index("scoring.criteria", i);
        weight_total += c.weight;

        const CatalogFieldSchema* field = cfg.FindCatalogField(c.field);
        if (field == nullptr)
        {
            Fail(errs, base + ".field",
                 "criterion scores an undeclared catalogue field '" + c.field + "'");
            continue;
        }
        switch (c.kind)
        {
            case CriterionKind::kNumericRange:
                if (!IsNumeric(field->type))
                    Fail(errs, base + ".kind",
                         "numeric_range needs a numeric field");
                if (!(c.hi > c.lo))
                    Fail(errs, base + ".range",
                         "numeric_range needs range [lo, hi] with hi > lo");
                break;
            case CriterionKind::kEnumRank:
                if (field->type != SlotType::kEnum &&
                    field->type != SlotType::kString)
                    Fail(errs, base + ".kind",
                         "enum_rank needs an enum or string field");
                if (c.ranks.empty())
                    Fail(errs, base + ".ranks", "enum_rank needs its ranks");
                break;
            case CriterionKind::kClientCap:
            {
                if (!IsNumeric(field->type))
                    Fail(errs, base + ".kind",
                         "client_cap needs a numeric field");
                const SlotSchemaEntry* slot =
                    c.slot.empty() ? nullptr : cfg.FindSlot(c.slot);
                if (slot == nullptr)
                    Fail(errs, base + ".slot",
                         "client_cap needs a declared client slot");
                else if (!IsNumeric(slot->type))
                    Fail(errs, base + ".slot", "client_cap needs a numeric slot");
                break;
            }
            case CriterionKind::kMatch:
                if (c.slot.empty() || cfg.FindSlot(c.slot) == nullptr)
                    Fail(errs, base + ".slot",
                         "match needs a declared client slot");
                break;
        }
    }
    if (!cfg.scoring.criteria.empty() && weight_total != 100)
        Fail(errs, "scoring.criteria",
             "criterion weights must total 100 (got " +
                 std::to_string(weight_total) + ")");

    if (cfg.scoring.top_k < 1)
        Fail(errs, "scoring.top_k", "top_k must be at least 1");

    const Diversification& div = cfg.scoring.diversification;
    if (!div.field.empty() && cfg.FindCatalogField(div.field) == nullptr)
        Fail(errs, "scoring.diversification.field",
             "diversification names an undeclared field");
    if (!div.field.empty() && div.max_per_group < 1)
        Fail(errs, "scoring.diversification.max_per_group",
             "max_per_group must be at least 1");
    if (div.field.empty() && div.max_per_group > 0)
        Fail(errs, "scoring.diversification.field",
             "max_per_group needs a field to cap");

    for (std::size_t i = 0; i < cfg.hard_constraints.size(); ++i)
    {
        const HardConstraint& h = cfg.hard_constraints[i];
        const std::string base = Index("hard_constraints", i);
        if (!h.check.field.empty() &&
            cfg.FindCatalogField(h.check.field) == nullptr)
            Fail(errs, base + ".check.field",
                 "constraint compares an undeclared field '" + h.check.field + "'");
        if (!h.check.slot.empty() && cfg.FindSlot(h.check.slot) == nullptr)
            Fail(errs, base + ".check.slot",
                 "constraint compares an undeclared slot '" + h.check.slot + "'");
        if (h.check.op == "in" && h.check.in_values.empty() &&
            !h.check.literal.has_value())
            Fail(errs, base + ".check.value", "in needs a non-empty array");
        if (h.when.has_value() &&
            cfg.FindSlot(h.when->slot) == nullptr)
            Fail(errs, base + ".when.slot",
                 "when names an undeclared slot '" + h.when->slot + "'");
    }

    if (cfg.guard.banned_phrases.empty())
        Fail(errs, "guard.banned_phrases",
             "a guard without banned phrases can never fire");
    if (cfg.guard.required_disclaimer.empty())
        Fail(errs, "guard.required_disclaimer",
             "the disclaimer is mandatory and cannot be empty");

    if (cfg.render.max_retries < 0)
        Fail(errs, "render.max_retries", "max_retries cannot be negative");
    if (cfg.render.clarifier_limit < 1)
        Fail(errs, "render.clarifier_limit",
             "clarifier_limit must be at least 1");
    if (cfg.render.reply_template.empty())
        Fail(errs, "render.reply_template", "reply_template is required");
    if (cfg.render.objection_template.empty())
        Fail(errs, "render.objection_template", "objection_template is required");
    if (cfg.render.fallback_template.empty())
        Fail(errs, "render.fallback_template", "fallback_template is required");
}

}  // namespace

const CatalogFieldSchema* CatalogSchema::Find(std::string_view key) const
{
    for (const CatalogFieldSchema& f : fields)
        if (f.key == key) return &f;
    return nullptr;
}

const SlotSchemaEntry* AdvisoryConfig::FindSlot(std::string_view key) const
{
    for (const SlotSchemaEntry& s : slots)
        if (s.key == key) return &s;
    return nullptr;
}

const CatalogFieldSchema* AdvisoryConfig::FindCatalogField(
    std::string_view key) const
{
    return catalog.Find(key);
}

bool ParseAdvisoryConfig(std::string_view json, AdvisoryConfig& out,
                         std::vector<ConfigError>& errs)
{
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    if (parser.parse(json).get(root) != simdjson::SUCCESS ||
        root.type() != element_type::OBJECT)
    {
        Fail(errs, "json", "document is not a JSON object");
        return false;
    }

    AdvisoryConfig cfg;
    std::int64_t version = cfg.schema_version;
    if (Int(root, "schema_version", version))
        cfg.schema_version = static_cast<int>(version);

    element domain;
    if (Obj(root, "domain", domain))
    {
        Str(domain, "id", cfg.domain.id);
        Str(domain, "title", cfg.domain.title);
        Str(domain, "persona", cfg.domain.persona);
        Str(domain, "explanation_preamble", cfg.domain.explanation_preamble);
        Str(domain, "tone", cfg.domain.tone);
    }

    ParseCatalogSchema(root, cfg, errs);
    ParseSlots(root, cfg, errs);
    ParseIntents(root, cfg, errs);
    ParseConstraints(root, cfg, errs);
    ParseScoring(root, cfg, errs);
    ParseGuard(root, cfg, errs);
    ParseRender(root, cfg, errs);
    ValidateSemantics(cfg, errs);

    if (!errs.empty()) return false;
    out = std::move(cfg);
    return true;
}

bool LoadAdvisoryConfigFile(const std::string& path, AdvisoryConfig& out,
                            std::vector<ConfigError>& errs)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        Fail(errs, "file", "cannot open config file: " + path);
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ParseAdvisoryConfig(ss.str(), out, errs);
}

}  // namespace taskmosaic::advisory

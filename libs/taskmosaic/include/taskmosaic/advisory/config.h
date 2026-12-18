#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "taskmosaic/advisory/value.h"

namespace taskmosaic::advisory {

/// One declarative numeric rule: the first match in @p pattern (capture group
/// @p capture_group) is multiplied and offset before it becomes a slot value, so
/// a Russian "5 let" phrase -> 5 * 12 + 0 and "1.5 goda" -> 1.5 * 12 stays
/// expressible.
struct RegexRule {
    std::string pattern;
    int capture_group = 1;
    double multiplier = 1.0;
    double offset = 0.0;
};

/// One client slot the dialogue must fill. Phrase tables and regex rules are
/// data: a second domain declares its own words, the extractor does not change.
struct SlotSchemaEntry {
    std::string key;
    std::string label;
    std::string question;
    std::string help;
    SlotType type = SlotType::kString;
    bool required = false;
    bool has_min = false;
    bool has_max = false;
    double min_value = 0.0;
    double max_value = 0.0;
    std::vector<std::string> values;  // enum members, canonical spelling
    std::vector<std::pair<std::string, AdvisoryValue>> phrases;  // normalised
    std::vector<RegexRule> regex;
};

/// A user intent the DAG reacts to: "explain from scratch" and "objection" are
/// both just declared phrase lists (plus, for an objection, its answer body).
struct IntentConfig {
    std::vector<std::string> phrases;
    std::string answer;
};

struct CatalogFieldSchema {
    std::string key;
    SlotType type = SlotType::kString;
    bool required = false;
};

/// Which fields a catalogue item carries, and which one is its identity. The
/// solver and the guard read only what is declared here, so the same code reads
/// a different vertical by reading a different document.
struct CatalogSchema {
    std::string id_field = "id";
    std::string label_field = "name";
    std::string token_field = "ticker";
    std::string pros_field = "pros";
    std::string cons_field = "cons";
    std::vector<CatalogFieldSchema> fields;

    const CatalogFieldSchema* Find(std::string_view key) const;
};

/// One side of a hard constraint: an item field compared with a literal or with
/// a client slot.
struct Operand {
    std::string field;
    std::string op = "eq";  // eq|ne|lt|le|gt|ge|in
    std::string slot;       // when the right-hand side is a client slot
    std::optional<AdvisoryValue> literal;
    std::vector<AdvisoryValue> in_values;  // op == "in"
};

/// The condition under which a constraint applies at all.
struct ConstraintWhen {
    std::string slot;
    std::string op = "eq";
    AdvisoryValue value{};
};

struct HardConstraint {
    std::string id;
    std::string reason;  // shown to the user when the item is filtered out
    std::optional<ConstraintWhen> when;
    Operand check;
};

enum class CriterionKind { kNumericRange, kEnumRank, kClientCap, kMatch };
enum class Direction { kHigherBetter, kLowerBetter };

/// One scoring factor. Weights are integer points that must total 100 across the
/// whole criteria list, so a total score always reads as a percentage.
struct Criterion {
    std::string id;
    std::string label;
    int weight = 0;
    CriterionKind kind = CriterionKind::kNumericRange;
    std::string field;
    Direction direction = Direction::kHigherBetter;
    double lo = 0.0;
    double hi = 0.0;
    std::vector<std::string> ranks;  // enum_rank, best first
    std::string slot;
    bool optional = false;
    /// client_cap falloff width; 0 means a hard cut at the client value.
    double cap_range = 0.0;
};

struct Diversification {
    std::string field;
    int max_per_group = 0;
};

struct ScoringConfig {
    std::vector<Criterion> criteria;
    int top_k = 3;
    Diversification diversification;
};

struct GuardConfig {
    std::string identifier_pattern;
    std::string number_pattern;
    std::vector<std::string> extra_identifiers;
    std::int64_t number_tolerance_micros = 0;
    bool numbers_from_slots = true;
    bool numbers_from_top_k = true;
    std::vector<double> extra_numbers;
    std::vector<std::string> banned_phrases;  // stored normalised
    std::string required_disclaimer;
    bool must_mention_all_evidence = true;
};

struct RenderConfig {
    int max_retries = 2;
    int clarifier_limit = 2;
    std::string brief;
    std::string reply_template;
    std::string objection_template;
    std::string fallback_template;
    char decimal_separator = '.';
};

struct DomainConfig {
    std::string id;
    std::string title;
    std::string persona;
    std::string explanation_preamble;
    std::string tone;
};

struct AdvisoryConfig {
    int schema_version = 1;
    DomainConfig domain;
    std::vector<SlotSchemaEntry> slots;
    IntentConfig explain;
    IntentConfig objection;
    CatalogSchema catalog;
    std::vector<HardConstraint> hard_constraints;
    ScoringConfig scoring;
    GuardConfig guard;
    RenderConfig render;

    const SlotSchemaEntry* FindSlot(std::string_view key) const;
    const CatalogFieldSchema* FindCatalogField(std::string_view key) const;
};

/// One validation problem, addressed the way the document is written.
struct ConfigError {
    std::string path;
    std::string message;
};

/// Parses and validates a DAG document. Returns true only when @p errs is empty.
/// Structural problems stop the walk; semantic ones are collected, so one run
/// reports the whole list.
bool ParseAdvisoryConfig(std::string_view json, AdvisoryConfig& out,
                         std::vector<ConfigError>& errs);

bool LoadAdvisoryConfigFile(const std::string& path, AdvisoryConfig& out,
                            std::vector<ConfigError>& errs);

}  // namespace taskmosaic::advisory

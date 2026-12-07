#include "taskmosaic/advisory/solver.h"

#include <algorithm>
#include <chrono>
#include <string>

#include <absl/container/flat_hash_map.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

namespace taskmosaic::advisory {
namespace {

constexpr std::int64_t kFull = 1000000;      // one whole score, in micro-units
constexpr std::int64_t kWeightUnit = 10000;  // one weight point, in micro-units

bool IsNumeric(const AdvisoryValue& value)
{
    return std::holds_alternative<std::int64_t>(value) ||
           std::holds_alternative<double>(value);
}

std::int64_t MicrosOf(const AdvisoryValue& value)
{
    if (const auto* i = std::get_if<std::int64_t>(&value))
        return *i * kFull;
    if (const auto* d = std::get_if<double>(&value)) return ToMicros(*d);
    return 0;
}

std::string StringOf(const AdvisoryValue& value)
{
    if (const auto* s = std::get_if<std::string>(&value)) return *s;
    return ToString(value);
}

enum class Order { kLess, kEqual, kGreater };

Order Compare(const AdvisoryValue& left, const AdvisoryValue& right)
{
    if (IsNumeric(left) && IsNumeric(right))
    {
        const std::int64_t a = MicrosOf(left);
        const std::int64_t b = MicrosOf(right);
        if (a < b) return Order::kLess;
        if (a > b) return Order::kGreater;
        return Order::kEqual;
    }
    if (const auto* a = std::get_if<bool>(&left))
    {
        const auto* b = std::get_if<bool>(&right);
        if (b == nullptr) return Order::kGreater;
        if (*a == *b) return Order::kEqual;
        return *a ? Order::kGreater : Order::kLess;
    }
    const std::string a = StringOf(left);
    const std::string b = StringOf(right);
    if (a < b) return Order::kLess;
    if (a > b) return Order::kGreater;
    return Order::kEqual;
}

bool Satisfies(Order order, const std::string& op)
{
    if (op == "eq") return order == Order::kEqual;
    if (op == "ne") return order != Order::kEqual;
    if (op == "lt") return order == Order::kLess;
    if (op == "le") return order != Order::kGreater;
    if (op == "gt") return order == Order::kGreater;
    if (op == "ge") return order != Order::kLess;
    return false;
}

// ── constraint evaluation ──────────────────────────────────────────────────

/// The right-hand side of a comparison: a literal, or the client slot the
/// contract names. An absent slot means "this constraint does not apply yet".
struct RightHand
{
    bool present = false;
    AdvisoryValue value{std::string{}};
};

RightHand SlotOperand(const SlotMap& slots, const std::string& key)
{
    RightHand rhs;
    const auto it = slots.find(key);
    if (it == slots.end()) return rhs;
    rhs.present = true;
    rhs.value = it->second;
    return rhs;
}

/// Returns true when @p item passes @p constraint. @p applied is false when the
/// constraint could not be evaluated (a `when` slot or an operand slot is unset).
bool PassesConstraint(const CatalogItem& item, const HardConstraint& constraint,
                      const SlotMap& slots, bool& applied)
{
    applied = true;

    if (constraint.when.has_value())
    {
        const RightHand when = SlotOperand(slots, constraint.when->slot);
        if (!when.present)
        {
            applied = false;
            return true;
        }
        if (!Satisfies(Compare(when.value, constraint.when->value),
                       constraint.when->op))
        {
            applied = false;
            return true;
        }
    }

    const auto field = item.fields.find(constraint.check.field);
    if (field == item.fields.end())
    {
        applied = false;
        return true;
    }

    if (constraint.check.op == "in")
    {
        for (const AdvisoryValue& allowed : constraint.check.in_values)
            if (Compare(field->second, allowed) == Order::kEqual) return true;
        return false;
    }

    RightHand rhs;
    if (!constraint.check.slot.empty())
    {
        rhs = SlotOperand(slots, constraint.check.slot);
        if (!rhs.present)
        {
            applied = false;
            return true;
        }
    }
    else if (constraint.check.literal.has_value())
    {
        rhs.present = true;
        rhs.value = *constraint.check.literal;
    }
    else
    {
        applied = false;
        return true;
    }

    return Satisfies(Compare(field->second, rhs.value), constraint.check.op);
}

// ── scoring ────────────────────────────────────────────────────────────────

std::int64_t ClampNorm(std::int64_t value)
{
    if (value < 0) return 0;
    if (value > kFull) return kFull;
    return value;
}

/// 0..1e6 for one criterion, integer arithmetic only.
std::int64_t NormOf(const Criterion& criterion, const CatalogItem& item,
                    const SlotMap& slots)
{
    const auto field = item.fields.find(criterion.field);
    if (field == item.fields.end()) return 0;

    switch (criterion.kind)
    {
        case CriterionKind::kNumericRange:
        {
            const std::int64_t value = MicrosOf(field->second);
            const std::int64_t lo = ToMicros(criterion.lo);
            const std::int64_t hi = ToMicros(criterion.hi);
            if (hi <= lo) return 0;
            if (value <= lo) return criterion.direction == Direction::kHigherBetter
                    ? 0
                    : kFull;
            if (value >= hi) return criterion.direction == Direction::kHigherBetter
                    ? kFull
                    : 0;
            const std::int64_t fraction =
                ((value - lo) * kFull) / (hi - lo);
            return criterion.direction == Direction::kHigherBetter
                ? fraction
                : kFull - fraction;
        }
        case CriterionKind::kEnumRank:
        {
            const std::string value = StringOf(field->second);
            const std::size_t n = criterion.ranks.size();
            if (n == 0) return 0;
            std::size_t index = n;
            for (std::size_t i = 0; i < n; ++i)
                if (criterion.ranks[i] == value)
                {
                    index = i;
                    break;
                }
            if (index == n) return 0;  // an unknown member scores nothing
            if (n == 1) return kFull;
            const std::size_t from_best =
                criterion.direction == Direction::kHigherBetter ? n - 1 - index
                                                                : index;
            return (static_cast<std::int64_t>(n - 1 - from_best) * kFull) /
                static_cast<std::int64_t>(n - 1);
        }
        case CriterionKind::kClientCap:
        {
            const auto client = slots.find(criterion.slot);
            if (client == slots.end()) return 0;
            const std::int64_t value = MicrosOf(field->second);
            const std::int64_t cap = MicrosOf(client->second);
            if (value <= cap) return kFull;
            if (criterion.cap_range <= 0.0) return 0;
            const std::int64_t range = ToMicros(criterion.cap_range);
            if (range <= 0) return 0;
            return ClampNorm(kFull - ((value - cap) * kFull) / range);
        }
        case CriterionKind::kMatch:
        {
            const auto wanted = slots.find(criterion.slot);
            if (wanted == slots.end()) return 0;
            return Compare(field->second, wanted->second) == Order::kEqual
                ? kFull
                : 0;
        }
    }
    return 0;
}

/// A criterion whose slot is unset and which is optional does not participate;
/// its points are redistributed over the criteria that do, so a user who skips
/// an optional question is still scored out of a full hundred.
bool CriterionActive(const Criterion& criterion, const SlotMap& slots,
                     std::string* inactive_reason)
{
    const bool needs_slot =
        criterion.kind == CriterionKind::kClientCap ||
        criterion.kind == CriterionKind::kMatch || criterion.optional;
    if (!needs_slot) return true;
    if (criterion.slot.empty()) return true;
    if (slots.find(criterion.slot) != slots.end()) return true;
    if (inactive_reason != nullptr)
        *inactive_reason = absl::StrCat("criterion ", criterion.id,
                                        " inactive: slot ", criterion.slot,
                                        " unset");
    return false;
}

std::int64_t Contribution(std::int64_t weight_micros, std::int64_t norm_micros)
{
    return (weight_micros * norm_micros + kFull / 2) / kFull;
}

}  // namespace

DecisionEvidence Solve(const SlotMap& slots, const Catalog& catalog,
                       const AdvisoryConfig& cfg)
{
    const auto started = std::chrono::steady_clock::now();
    DecisionEvidence evidence;
    evidence.catalog_size = catalog.items.size();

    // Which criteria participate this turn.
    std::vector<const Criterion*> active;
    for (const Criterion& criterion : cfg.scoring.criteria)
    {
        std::string reason;
        if (CriterionActive(criterion, slots, &reason))
        {
            active.push_back(&criterion);
            evidence.active_weight_micros +=
                static_cast<std::int64_t>(criterion.weight) * kWeightUnit;
        }
        else
        {
            evidence.notes.push_back(std::move(reason));
        }
    }

    for (const CatalogItem& item : catalog.items)
    {
        bool eligible = true;
        for (const HardConstraint& constraint : cfg.hard_constraints)
        {
            bool applied = false;
            if (PassesConstraint(item, constraint, slots, applied)) continue;
            evidence.rejected.push_back(
                Rejection{item.id, constraint.id, constraint.reason});
            eligible = false;
            break;  // the first violated constraint explains the rejection
        }
        if (!eligible) continue;

        ScoredItem scored;
        scored.item_index = item.index;
        scored.item = &item;
        for (const Criterion* criterion : active)
        {
            CriterionScore score;
            score.criterion_id = criterion->id;
            score.weight_micros =
                static_cast<std::int64_t>(criterion->weight) * kWeightUnit;
            score.norm_micros = NormOf(*criterion, item, slots);
            score.contribution_micros =
                Contribution(score.weight_micros, score.norm_micros);
            scored.total_micros += score.contribution_micros;
            scored.breakdown.push_back(std::move(score));
        }
        if (evidence.active_weight_micros > 0)
        {
            scored.total_micros =
                (scored.total_micros * kFull +
                 evidence.active_weight_micros / 2) /
                evidence.active_weight_micros;
        }
        else
        {
            scored.total_micros = 0;
        }
        evidence.ranked.push_back(std::move(scored));
    }

    std::sort(evidence.ranked.begin(), evidence.ranked.end(),
              [](const ScoredItem& a, const ScoredItem& b) {
                  if (a.total_micros != b.total_micros)
                      return a.total_micros > b.total_micros;
                  return a.item->id < b.item->id;  // total order, no ties left
              });
    for (std::size_t i = 0; i < evidence.ranked.size(); ++i)
        evidence.ranked[i].rank = static_cast<int>(i + 1);

    if (evidence.ranked.empty())
    {
        evidence.notes.push_back("no_eligible_candidates");
    }
    else
    {
        const std::size_t want = static_cast<std::size_t>(
            std::max<int>(1, cfg.scoring.top_k));
        const Diversification& div = cfg.scoring.diversification;
        const int cap = div.max_per_group > 0 ? div.max_per_group : 0;

        std::vector<std::size_t> chosen;
        std::vector<std::size_t> skipped;
        if (cap == 0 || div.field.empty())
        {
            for (std::size_t i = 0; i < evidence.ranked.size() && chosen.size() < want;
                 ++i)
                chosen.push_back(i);
        }
        else
        {
            absl::flat_hash_map<std::string, int> per_group;
            for (std::size_t i = 0; i < evidence.ranked.size(); ++i)
            {
                if (chosen.size() >= want)
                {
                    skipped.push_back(i);
                    continue;
                }
                int& count = per_group[evidence.ranked[i].item->group];
                if (count >= cap)
                {
                    skipped.push_back(i);
                    continue;
                }
                ++count;
                chosen.push_back(i);
            }
            // The cap may leave the list short; a short list is a worse answer
            // than a capped one, so the remainder is appended in rank order and
            // the relaxation is recorded.
            bool relaxed = false;
            for (std::size_t i : skipped)
            {
                if (chosen.size() >= want) break;
                chosen.push_back(i);
                relaxed = true;
            }
            if (relaxed) evidence.notes.push_back("diversification relaxed");
            std::sort(chosen.begin(), chosen.end());
        }

        for (std::size_t i : chosen)
        {
            ScoredItem item = evidence.ranked[i];
            item.rank = static_cast<int>(evidence.top.size() + 1);
            evidence.top.push_back(std::move(item));
        }
    }

    const auto finished = std::chrono::steady_clock::now();
    evidence.solver_micros = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(finished - started)
            .count());
    return evidence;
}

std::string DescribeEvidence(const DecisionEvidence& evidence)
{
    std::string out;
    absl::StrAppendFormat(&out, "active_weight_micros=%d catalog_size=%u\n",
                          evidence.active_weight_micros,
                          static_cast<unsigned>(evidence.catalog_size));
    for (const ScoredItem& item : evidence.ranked)
    {
        absl::StrAppendFormat(&out, "#%d %s total=%d\n", item.rank,
                              item.item->id, item.total_micros);
        for (const CriterionScore& c : item.breakdown)
        {
            absl::StrAppendFormat(&out, "  %s w=%d n=%d c=%d\n",
                                  c.criterion_id, c.weight_micros,
                                  c.norm_micros, c.contribution_micros);
        }
    }
    for (const Rejection& rej : evidence.rejected)
    {
        absl::StrAppendFormat(&out, "rejected %s %s\n", rej.item_id,
                              rej.constraint_id);
    }
    for (const std::string& note : evidence.notes)
        absl::StrAppendFormat(&out, "note %s\n", note);
    return out;
}

}  // namespace taskmosaic::advisory

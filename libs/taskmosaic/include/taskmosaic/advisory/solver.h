#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "taskmosaic/advisory/catalog.h"
#include "taskmosaic/advisory/config.h"
#include "taskmosaic/advisory/extract.h"
#include "taskmosaic/advisory/value.h"

namespace taskmosaic::advisory {

/// One criterion's contribution to one item, in integer micro-units. The three
/// numbers are kept so the comparison can be audited instead of trusted.
struct CriterionScore {
    std::string criterion_id;
    std::int64_t weight_micros = 0;
    std::int64_t norm_micros = 0;  // 0..1_000_000
    std::int64_t contribution_micros = 0;
};

struct ScoredItem {
    std::size_t item_index = 0;
    /// Borrowed from the Catalog the evidence was computed against; the engine
    /// owns both, so the pointer stays valid for the turn.
    const CatalogItem* item = nullptr;
    std::int64_t total_micros = 0;  // weighted average of norms, 0..1_000_000
    std::vector<CriterionScore> breakdown;
    int rank = 0;
};

/// Why an item never reached the ranking. The reason is shown to the user, so a
/// filtered-out candidate is explained rather than silently dropped.
struct Rejection {
    std::string item_id;
    std::string constraint_id;
    std::string reason;
};

struct DecisionEvidence {
    std::vector<ScoredItem> top;     // diversified, rank 1..n
    std::vector<ScoredItem> ranked;  // every eligible item, sorted, pre-diversification
    std::vector<Rejection> rejected;  // catalogue order
    std::int64_t active_weight_micros = 0;
    std::size_t catalog_size = 0;
    std::vector<std::string> notes;
    std::uint64_t solver_micros = 0;
};

/// Node 3. Pure function: no LLM, no I/O, no allocation beyond the result.
/// Identical inputs produce identical evidence, bit for bit.
DecisionEvidence Solve(const SlotMap& slots, const Catalog& catalog,
                       const AdvisoryConfig& cfg);

/// The reproducibility oracle: ranks, norms, weights, contributions, totals,
/// rejections and notes as integers, one per line, in a fixed order.
std::string DescribeEvidence(const DecisionEvidence& evidence);

}  // namespace taskmosaic::advisory

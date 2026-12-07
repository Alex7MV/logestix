#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <absl/container/flat_hash_map.h>

#include "taskmosaic/advisory/config.h"
#include "taskmosaic/advisory/value.h"

namespace taskmosaic::advisory {

/// Everything the dialogue has collected so far, typed. This is the value that
/// crosses from the extractor to the solver and the renderer without a
/// serialisation step.
using SlotMap = absl::flat_hash_map<std::string, AdvisoryValue>;

/// One slot the current utterance filled, kept for the trace so a user can see
/// why the pipeline believes what it believes.
struct SlotMatch {
    std::string slot;
    std::string matched_text;
    bool from_regex = false;
    bool clamped = false;
    double before_clamp = 0.0;
};

struct ExtractionResult {
    std::vector<SlotMatch> matches;  // slot declaration order
    bool wants_explanation = false;
    bool objection = false;
    std::string objection_answer;
    bool changed = false;  // at least one slot value differs from before
    std::vector<std::string> missing_required_slots;  // declaration order
};

/// Node 1. Reads @p utterance against the declarative slot schema, merges what it
/// finds into @p inout (last write wins, so a correction replaces the earlier
/// value) and derives the intent flags.
///
/// @p wants_explanation_sticky is the session's memory of "this user asked for
/// the basics": it is set when the utterance says so and never cleared.
ExtractionResult ExtractSlots(std::string_view utterance, SlotMap& inout,
                              const AdvisoryConfig& cfg,
                              bool& wants_explanation_sticky);

/// Required slots absent from @p slots, in schema declaration order (never hash
/// order: the questions a user sees must be reproducible).
std::vector<std::string> MissingRequired(const SlotMap& slots,
                                         const AdvisoryConfig& cfg);

}  // namespace taskmosaic::advisory

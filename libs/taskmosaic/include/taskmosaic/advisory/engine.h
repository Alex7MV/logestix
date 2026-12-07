#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "taskmosaic/advisory/catalog.h"
#include "taskmosaic/advisory/config.h"
#include "taskmosaic/advisory/extract.h"
#include "taskmosaic/advisory/generator.h"
#include "taskmosaic/advisory/guard.h"
#include "taskmosaic/advisory/solver.h"
#include "taskmosaic/advisory/template_renderer.h"

namespace taskmosaic::advisory {

enum class TurnKind { kClarify, kRecommend, kObjection, kError };

/// One node's work in one turn. The library never logs; it reports, and the
/// caller decides what a trace looks like.
struct TraceEvent {
    std::string node;
    std::string action;
    std::string note;
    std::uint64_t micros = 0;
};

struct SessionState {
    SlotMap slots;
    bool wants_explanation = false;
    std::optional<DecisionEvidence> evidence;  // last recommendation, for objections
    int turn = 0;
};

struct AdvisoryTurn {
    TurnKind kind = TurnKind::kClarify;
    std::string reply;
    std::vector<std::string> missing;
    std::optional<DecisionEvidence> evidence;
    GuardVerdict guard;
    int attempts = 0;
    std::vector<TraceEvent> trace;
    std::uint64_t turn_micros = 0;
};

/// The 4-node pipeline over one session. Nodes run in process, on the caller's
/// thread, with no serialisation between them.
class AdvisoryEngine {
public:
    AdvisoryEngine(AdvisoryConfig cfg, Catalog catalog,
                   IGuidedTextGenerator& generator);

    /// One dialogue turn. Mutates the session; returns what to say and why.
    AdvisoryTurn Converse(std::string_view utterance);

    const SessionState& state() const noexcept { return session_; }

private:
    struct GenerationOutcome
    {
        std::string text;
        GuardVerdict guard;
        int attempts = 0;
        bool used_fallback = false;
        bool error = false;
    };

    GenerationOutcome GenerateGuarded(RenderKind kind, std::string_view utterance,
                                      const DecisionEvidence& evidence,
                                      std::vector<TraceEvent>& trace);

    std::string BuildClarification(const ExtractionResult& extraction,
                                   std::string& note) const;
    std::string ObjectionWithoutEvidence() const;

    AdvisoryConfig cfg_;
    /// The same config with `must_mention_all_evidence` off: an objection answer
    /// is not a comparison, so "name every compared item" does not apply to it.
    AdvisoryConfig objection_cfg_;
    Catalog catalog_;
    IGuidedTextGenerator& generator_;
    /// Renders the deterministic card when the generator cannot produce a
    /// passing answer. Built from the same config, so it cannot drift.
    TemplateTextGenerator fallback_;
    SessionState session_;
};

}  // namespace taskmosaic::advisory

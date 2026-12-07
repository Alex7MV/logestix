#include "taskmosaic/advisory/engine.h"

#include <algorithm>
#include <chrono>
#include <span>
#include <string>
#include <utility>

#include <absl/strings/str_cat.h>

#include "taskmosaic/advisory/text.h"

namespace taskmosaic::advisory {
namespace {

std::uint64_t MicrosSince(const std::chrono::steady_clock::time_point& start)
{
    const auto now = std::chrono::steady_clock::now();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now - start)
            .count());
}

std::string DescribeCodes(const GuardVerdict& verdict)
{
    std::string out;
    for (const GuardViolation& violation : verdict.violations)
        out = absl::StrCat(out, out.empty() ? "" : ",",
                           GuardCodeName(violation.code), ":", violation.offender);
    return out;
}

}  // namespace

AdvisoryEngine::AdvisoryEngine(AdvisoryConfig cfg, Catalog catalog,
                               IGuidedTextGenerator& generator)
    : cfg_(std::move(cfg)),
      catalog_(std::move(catalog)),
      generator_(generator),
      fallback_(cfg_)
{
    objection_cfg_ = cfg_;
    objection_cfg_.guard.must_mention_all_evidence = false;
}

std::string AdvisoryEngine::BuildClarification(
    const ExtractionResult& extraction, std::string& note) const
{
    std::string out;
    if (session_.wants_explanation && !cfg_.domain.explanation_preamble.empty())
        out += cfg_.domain.explanation_preamble + "\n";

    // Echo what was understood, so a mis-parse can be corrected by the user.
    for (const SlotSchemaEntry& slot : cfg_.slots)
    {
        const auto it = session_.slots.find(slot.key);
        if (it == session_.slots.end()) continue;
        out += absl::StrCat(slot.label, ": ", ToString(it->second), "\n");
    }

    const int limit = std::max(1, cfg_.render.clarifier_limit);
    std::vector<const SlotSchemaEntry*> asked;
    for (const std::string& key : extraction.missing_required_slots)
    {
        if (static_cast<int>(asked.size()) >= limit) break;
        const SlotSchemaEntry* slot = cfg_.FindSlot(key);
        if (slot == nullptr) continue;
        std::string question = slot->question;
        if (!question.empty() && question.back() != '?') question += '?';
        if (!question.empty()) out += question + "\n";
        asked.push_back(slot);
    }
    for (const SlotSchemaEntry* slot : asked)
        if (!slot->help.empty()) out += "— " + slot->help + "\n";

    while (!out.empty() && out.back() == '\n') out.pop_back();
    note = absl::StrCat("asked=", asked.size(), " of missing=",
                        extraction.missing_required_slots.size());
    return out;
}

std::string AdvisoryEngine::ObjectionWithoutEvidence() const
{
    if (!cfg_.objection.answer.empty()) return cfg_.objection.answer;
    return cfg_.guard.required_disclaimer;
}

AdvisoryEngine::GenerationOutcome AdvisoryEngine::GenerateGuarded(
    RenderKind kind, std::string_view utterance,
    const DecisionEvidence& evidence, std::vector<TraceEvent>& trace)
{
    GenerationOutcome outcome;
    std::vector<GuardViolation> diagnostics;
    const int max_attempts = 1 + std::max(0, cfg_.render.max_retries);
    const AdvisoryConfig& guard_cfg =
        kind == RenderKind::kObjection ? objection_cfg_ : cfg_;

    for (int attempt = 0; attempt < max_attempts; ++attempt)
    {
        RenderRequest request;
        request.evidence = &evidence;
        request.slots = &session_.slots;
        request.config = &cfg_;
        request.utterance = utterance;
        request.kind = kind;
        request.wants_explanation = session_.wants_explanation;
        request.retry_index = attempt;
        request.violations =
            std::span<const GuardViolation>(diagnostics.data(), diagnostics.size());

        const auto started = std::chrono::steady_clock::now();
        const RenderResult rendered = generator_.Generate(request);
        ++outcome.attempts;
        if (!rendered.ok)
        {
            trace.push_back(TraceEvent{"GroundedExplainer", "generate",
                                       absl::StrCat("attempt ", attempt,
                                                    " produced nothing: ",
                                                    rendered.error),
                                       MicrosSince(started)});
            diagnostics.assign(
                1, GuardViolation{GuardCode::kEmptyReply, "",
                                  rendered.error.empty() ? "empty" : rendered.error});
            continue;
        }

        const GuardVerdict verdict = CheckRenderedReply(
            rendered.text, evidence, session_.slots, guard_cfg);
        trace.push_back(TraceEvent{
            verdict.ok ? "PostRenderGuard" : "PostRenderGuard", "check",
            verdict.ok
                ? absl::StrCat("attempt ", attempt, " accepted")
                : absl::StrCat("attempt ", attempt, " rejected: ",
                               DescribeCodes(verdict)),
            MicrosSince(started)});
        if (verdict.ok)
        {
            outcome.text = rendered.text;
            outcome.guard = verdict;
            return outcome;
        }
        diagnostics = verdict.violations;
    }

    // Nothing the generator produced survived the guard: ship the deterministic
    // card, and only after it too passes. An unguarded answer is never emitted.
    const auto started = std::chrono::steady_clock::now();
    const std::string card =
        fallback_.RenderFallback(evidence, session_.slots,
                                 session_.wants_explanation);
    const GuardVerdict verdict =
        CheckRenderedReply(card, evidence, session_.slots, guard_cfg);
    trace.push_back(TraceEvent{"GroundedExplainer", "used_fallback",
                               verdict.ok ? "card passed the guard"
                                          : "card failed the guard",
                               MicrosSince(started)});
    outcome.used_fallback = true;
    outcome.guard = verdict;
    if (verdict.ok)
    {
        outcome.text = card;
        return outcome;
    }
    outcome.error = true;
    // The one text that makes no claim at all.
    outcome.text = cfg_.guard.required_disclaimer;
    return outcome;
}

AdvisoryTurn AdvisoryEngine::Converse(std::string_view utterance)
{
    const auto turn_started = std::chrono::steady_clock::now();
    AdvisoryTurn turn;
    ++session_.turn;

    const auto extract_started = std::chrono::steady_clock::now();
    const ExtractionResult extraction = ExtractSlots(
        utterance, session_.slots, cfg_, session_.wants_explanation);
    std::string extract_note = absl::StrCat("matched=", extraction.matches.size(),
                                            " missing=",
                                            extraction.missing_required_slots.size());
    if (!extraction.changed) extract_note += " no_slot_progress";
    if (extraction.objection) extract_note += " intent=objection";
    if (extraction.wants_explanation) extract_note += " intent=explain";
    turn.trace.push_back(TraceEvent{"SlotExtractor", "extract", extract_note,
                                    MicrosSince(extract_started)});
    turn.missing = extraction.missing_required_slots;

    if (extraction.objection)
    {
        turn.kind = TurnKind::kObjection;
        if (session_.evidence.has_value())
        {
            turn.evidence = *session_.evidence;  // same numbers as the comparison
            const GenerationOutcome outcome = GenerateGuarded(
                RenderKind::kObjection, utterance, *turn.evidence, turn.trace);
            turn.reply = outcome.text;
            turn.guard = outcome.guard;
            turn.attempts = outcome.attempts;
            if (outcome.error) turn.kind = TurnKind::kError;
        }
        else
        {
            // Answered from configuration, not from a model: there is nothing to
            // ground it against yet, so it is not run through the guard.
            const auto started = std::chrono::steady_clock::now();
            turn.reply = ObjectionWithoutEvidence();
            turn.trace.push_back(TraceEvent{
                "GroundedExplainer", "objection_without_evidence",
                "answered from config; no evidence yet", MicrosSince(started)});
            turn.guard.ok = true;
        }
        turn.turn_micros = MicrosSince(turn_started);
        return turn;
    }

    if (!extraction.missing_required_slots.empty())
    {
        const auto started = std::chrono::steady_clock::now();
        std::string note;
        turn.kind = TurnKind::kClarify;
        turn.reply = BuildClarification(extraction, note);
        turn.trace.push_back(
            TraceEvent{"Clarifier", "ask", note, MicrosSince(started)});
        turn.turn_micros = MicrosSince(turn_started);
        return turn;
    }

    const auto solve_started = std::chrono::steady_clock::now();
    DecisionEvidence evidence = Solve(session_.slots, catalog_, cfg_);
    turn.trace.push_back(TraceEvent{
        "Solver", "solve",
        absl::StrCat("catalog=", evidence.catalog_size,
                     " eligible=", evidence.ranked.size(),
                     " rejected=", evidence.rejected.size()),
        MicrosSince(solve_started)});
    session_.evidence = evidence;
    turn.evidence = evidence;

    const GenerationOutcome outcome =
        GenerateGuarded(RenderKind::kReply, utterance, evidence, turn.trace);
    turn.reply = outcome.text;
    turn.guard = outcome.guard;
    turn.attempts = outcome.attempts;
    turn.kind = outcome.error ? TurnKind::kError : TurnKind::kRecommend;
    turn.turn_micros = MicrosSince(turn_started);
    return turn;
}

}  // namespace taskmosaic::advisory

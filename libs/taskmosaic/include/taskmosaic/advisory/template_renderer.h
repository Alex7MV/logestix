#pragma once

#include <string>
#include <string_view>

#include "taskmosaic/advisory/config.h"
#include "taskmosaic/advisory/generator.h"

namespace taskmosaic::advisory {

/// Renders a reply from the declarative templates in the DAG config. Every value
/// it can print comes from DecisionEvidence or from the session's slots, so the
/// text it produces is guard-clean by construction — which is why it is also the
/// production fallback.
///
/// Placeholders: {{preamble}} {{brief}} {{disclaimer}} {{objection_answer}}
/// {{eligible_count}} {{rejected_count}} {{top_k}} {{slot.<key>}}
/// {{#each items}} ... {{/each}} with {{item.<field>}} {{item.id}}
/// {{item.ticker}} {{item.name}} {{item.rank}} {{item.score}}.
class TemplateTextGenerator final : public IGuidedTextGenerator {
public:
    explicit TemplateTextGenerator(const AdvisoryConfig& cfg) : cfg_(cfg) {}

    RenderResult Generate(const RenderRequest& request) override;

    /// The deterministic card used when the generator cannot produce a passing
    /// answer. It is rendered from the same evidence and is guarded by the
    /// caller like any other reply.
    std::string RenderFallback(const DecisionEvidence& evidence,
                               const SlotMap& slots,
                               bool wants_explanation) const;

private:
    struct RenderContext
    {
        const DecisionEvidence& evidence;
        const SlotMap& slots;
        bool wants_explanation = false;
        bool allow_objection_answer = false;
        const ScoredItem* item = nullptr;  // set inside {{#each items}}
    };

    std::string Expand(std::string_view tmpl, const RenderContext& ctx) const;
    std::string ResolveTag(std::string_view tag, const RenderContext& ctx) const;

    const AdvisoryConfig& cfg_;
};

}  // namespace taskmosaic::advisory

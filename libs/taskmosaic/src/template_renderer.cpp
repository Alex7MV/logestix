#include "taskmosaic/advisory/template_renderer.h"

#include <string>

#include <absl/strings/ascii.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/strip.h>

#include "taskmosaic/advisory/value.h"

namespace taskmosaic::advisory {
namespace {

constexpr std::string_view kEachOpen = "{{#each items}}";
constexpr std::string_view kEachClose = "{{/each}}";

std::string_view TrimTag(std::string_view tag)
{
    tag = absl::StripAsciiWhitespace(tag);
    return tag;
}

}  // namespace

std::string TemplateTextGenerator::ResolveTag(std::string_view tag,
                                              const RenderContext& ctx) const
{
    if (tag == "preamble")
    {
        // The preamble carries its own separator: a template may follow it with
        // any content, and two sentences must not be glued together.
        if (!ctx.wants_explanation || cfg_.domain.explanation_preamble.empty())
            return std::string();
        return cfg_.domain.explanation_preamble + "\n\n";
    }
    if (tag == "brief") return cfg_.render.brief;
    if (tag == "disclaimer") return cfg_.guard.required_disclaimer;
    if (tag == "objection_answer")
    {
        if (!ctx.allow_objection_answer) return std::string();
        // The configured answer is itself a template (it may cite the user's
        // own horizon). One nesting level, with the recursion guard closed.
        RenderContext inner = ctx;
        inner.allow_objection_answer = false;
        return Expand(cfg_.objection.answer, inner);
    }
    if (tag == "eligible_count")
        return std::to_string(ctx.evidence.ranked.size());
    if (tag == "rejected_count")
        return std::to_string(ctx.evidence.rejected.size());
    if (tag == "top_k")
        return std::to_string(
            static_cast<std::size_t>(cfg_.scoring.top_k));

    if (const auto key = absl::StripPrefix(tag, "slot."); key != tag)
    {
        const auto it = ctx.slots.find(std::string(key));
        if (it == ctx.slots.end()) return std::string();
        if (const auto* d = std::get_if<double>(&it->second))
            return FormatMicros(ToMicros(*d), 2, cfg_.render.decimal_separator);
        return ToString(it->second);
    }

    if (const auto name = absl::StripPrefix(tag, "item."); name != tag)
    {
        if (ctx.item == nullptr || ctx.item->item == nullptr)
            return std::string();
        if (name == "id") return ctx.item->item->id;
        if (name == "ticker") return ctx.item->item->token;
        if (name == "name") return ctx.item->item->label;
        if (name == "rank") return std::to_string(ctx.item->rank);
        if (name == "score")
            return std::to_string(ctx.item->total_micros / 10000);
        if (name == "pros" || name == "cons")
        {
            const std::vector<std::string>& list =
                name == "pros" ? ctx.item->item->pros : ctx.item->item->cons;
            std::string joined;
            for (const std::string& entry : list)
                joined = absl::StrCat(joined, joined.empty() ? "" : "; ", entry);
            return joined;
        }
        const auto field = ctx.item->item->fields.find(std::string(name));
        if (field == ctx.item->item->fields.end()) return std::string();
        if (const auto* i = std::get_if<std::int64_t>(&field->second))
            return std::to_string(*i);
        if (const auto* d = std::get_if<double>(&field->second))
            return FormatMicros(ToMicros(*d), 2, cfg_.render.decimal_separator);
        return ToString(field->second);
    }

    // An unknown placeholder renders as nothing: a typo in a template must not
    // be able to inject text the evidence does not support.
    return std::string();
}

std::string TemplateTextGenerator::Expand(std::string_view tmpl,
                                          const RenderContext& ctx) const
{
    std::string out;
    std::size_t cursor = 0;
    while (cursor < tmpl.size())
    {
        const std::size_t open = tmpl.find("{{", cursor);
        if (open == std::string_view::npos)
        {
            out.append(tmpl.substr(cursor));
            break;
        }
        out.append(tmpl.substr(cursor, open - cursor));
        const std::size_t close = tmpl.find("}}", open + 2);
        if (close == std::string_view::npos)
        {
            out.append(tmpl.substr(open));
            break;
        }
        const std::string_view tag =
            TrimTag(tmpl.substr(open + 2, close - open - 2));
        if (tag == "#each items")
        {
            const std::size_t end = tmpl.find(kEachClose, close + 2);
            if (end == std::string_view::npos) break;  // unclosed block
            const std::string_view inner =
                tmpl.substr(close + 2, end - close - 2);
            for (const ScoredItem& item : ctx.evidence.top)
            {
                RenderContext inner_ctx = ctx;
                inner_ctx.item = &item;
                out += Expand(inner, inner_ctx);
            }
            cursor = end + kEachClose.size();
            continue;
        }
        out += ResolveTag(tag, ctx);
        cursor = close + 2;
    }
    return out;
}

RenderResult TemplateTextGenerator::Generate(const RenderRequest& request)
{
    RenderResult result;
    if (request.evidence == nullptr || request.slots == nullptr ||
        request.config == nullptr)
    {
        result.error = "render request is incomplete";
        return result;
    }
    const std::string_view tmpl = request.kind == RenderKind::kObjection
        ? cfg_.render.objection_template
        : cfg_.render.reply_template;

    RenderContext ctx{*request.evidence, *request.slots,
                      request.wants_explanation,
                      request.kind == RenderKind::kObjection, nullptr};
    result.text = Expand(tmpl, ctx);
    result.ok = !result.text.empty();
    if (!result.ok) result.error = "template produced an empty reply";
    return result;
}

std::string TemplateTextGenerator::RenderFallback(
    const DecisionEvidence& evidence, const SlotMap& slots,
    bool wants_explanation) const
{
    RenderContext ctx{evidence, slots, wants_explanation, false, nullptr};
    return Expand(cfg_.render.fallback_template, ctx);
}

}  // namespace taskmosaic::advisory

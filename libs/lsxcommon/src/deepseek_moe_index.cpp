// The simdjson half of lsxcommon/deepseek_moe_index.h. Pure host TU: this is the one
// place the deepseek loaders' index parsing touches simdjson, which keeps the
// library out of `deepseek_moe_load.cu` / `deepseek_moe_pro_load.cu` (nvcc cannot
// parse `<arm_neon.h>` on aarch64 — see the header).
#include "lsxcommon/deepseek_moe_index.h"

#include <simdjson.h>

namespace lsxcommon {
namespace deepseek {

namespace {

// One parse for both entry points: the document, the root object, and whether
// the counts were readable. `root` is only valid while `doc` and `pad` are alive,
// so the parse cannot be factored into a helper that returns the object.
IndexParseStatus ParseRoot(const std::string &json, simdjson::ondemand::parser &parser,
                           simdjson::padded_string &pad,
                           simdjson::ondemand::document &doc,
                           simdjson::ondemand::object &root)
{
    // padded_string COPIES, so it must outlive `doc` — hence the caller-owned
    // parameter rather than a local.
    pad = simdjson::padded_string(json.data(), json.size());
    // EMPTY is the one failure ondemand reports this early; everything else it
    // defers to get_object().
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS)
        return IndexParseStatus::kInvalidJson;
    const auto err = doc.get_object().get(root);
    if (err == simdjson::SUCCESS) return IndexParseStatus::kOk;
    // INCORRECT_TYPE is the honest "valid JSON, but not an object" (null, an
    // array, a bare number). Anything else — TAPE_ERROR,
    // INCOMPLETE_ARRAY_OR_OBJECT — means the document is malformed, and ondemand
    // simply reports it here rather than at iterate(). Telling the two apart is
    // the whole reason the enum has both members; collapsing them would make
    // kInvalidJson dead code and mislabel a truncated index as "not an object".
    return err == simdjson::INCORRECT_TYPE ? IndexParseStatus::kNotAnObject
                                           : IndexParseStatus::kInvalidJson;
}

} // namespace

IndexParseStatus ParseIndexRouting(const std::string &json, IndexRouting &out)
{
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad;
    simdjson::ondemand::document doc;
    simdjson::ondemand::object root;
    const auto status = ParseRoot(json, parser, pad, doc, root);
    if (status != IndexParseStatus::kOk) return status;

    IndexRouting parsed;
    // Optional: an artifact that does not tag its layout keeps the default.
    std::int64_t layout_v = 0;
    if (root["layout"].get_int64().get(layout_v) == simdjson::SUCCESS)
        parsed.layout = layout_v;

    // Required: without these three the pipeline has no shape to run.
    if (root["num_layers"].get_int64().get(parsed.num_layers) != simdjson::SUCCESS ||
        root["experts_per_layer"].get_int64().get(parsed.experts_per_layer) !=
            simdjson::SUCCESS ||
        root["total_experts"].get_int64().get(parsed.total_experts) !=
            simdjson::SUCCESS)
        return IndexParseStatus::kMissingRoutingCounts;

    out = parsed;
    return IndexParseStatus::kOk;
}

std::string ParseIndexModelName(const std::string &json)
{
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad;
    simdjson::ondemand::document doc;
    simdjson::ondemand::object root;
    if (ParseRoot(json, parser, pad, doc, root) != IndexParseStatus::kOk)
        return {};

    std::string_view name;
    if (root["model"].get_string().get(name) != simdjson::SUCCESS) return {};

    // "DeepSeek-V4-Flash" -> "deepseek-v4-flash": the family dispatch keys off
    // this string, and the pre-facade code normalised it exactly this way.
    std::string raw(name);
    for (char &c : raw) {
        if (c == ' ') c = '-';
        else if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return raw;
}

} // namespace deepseek
} // namespace lsxcommon

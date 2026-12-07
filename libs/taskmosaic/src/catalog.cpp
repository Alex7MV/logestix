#include "taskmosaic/advisory/catalog.h"

#include <simdjson.h>

#include <fstream>
#include <sstream>

#include "advisory_json.h"

namespace taskmosaic::advisory {
namespace {

using namespace detail;

std::vector<std::string> ReadStringArray(const element& obj, const std::string& key,
                                         const std::string& path,
                                         std::vector<ConfigError>& errs)
{
    std::vector<std::string> out;
    element v;
    if (!Field(obj, key, v)) return out;
    array items;
    if (v.get_array().get(items) != simdjson::SUCCESS)
    {
        Fail(errs, path, "must be an array of strings");
        return out;
    }
    for (element e : items)
    {
        std::string_view sv;
        if (e.get_string().get(sv) != simdjson::SUCCESS)
        {
            Fail(errs, path, "must be an array of strings");
            return {};
        }
        out.emplace_back(sv);
    }
    return out;
}

}  // namespace

const AdvisoryValue* Catalog::Get(const CatalogItem& item,
                                  std::string_view field) const
{
    const auto it = item.fields.find(field);
    return it == item.fields.end() ? nullptr : &it->second;
}

const CatalogItem* Catalog::FindById(std::string_view id) const
{
    for (const CatalogItem& item : items)
        if (item.id == id) return &item;
    return nullptr;
}

const CatalogItem* Catalog::FindByToken(std::string_view token) const
{
    for (const CatalogItem& item : items)
        if (item.token == token) return &item;
    return nullptr;
}

bool ParseCatalog(std::string_view json, const AdvisoryConfig& cfg,
                  Catalog& out, std::vector<ConfigError>& errs)
{
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    if (parser.parse(json).get(root) != simdjson::SUCCESS ||
        root.type() != element_type::OBJECT)
    {
        Fail(errs, "json", "document is not a JSON object");
        return false;
    }

    array items;
    if (!Arr(root, "items", items) || items.size() == 0)
    {
        Fail(errs, "items", "catalogue needs a non-empty items array");
        return false;
    }

    const CatalogSchema& schema = cfg.catalog;
    Catalog catalog;
    std::size_t index = 0;
    for (element raw : items)
    {
        const std::string base = Index("items", index);
        CatalogItem item;
        item.index = index;

        if (!Str(raw, schema.id_field, item.id) || item.id.empty())
            Fail(errs, base + "." + schema.id_field,
                 "item needs a non-empty id");
        else if (catalog.FindById(item.id) != nullptr)
            Fail(errs, base + "." + schema.id_field,
                 "duplicate item id '" + item.id + "'");

        if (!Str(raw, schema.token_field, item.token) || item.token.empty())
            Fail(errs, base + "." + schema.token_field,
                 "item needs a non-empty token");
        else if (catalog.FindByToken(item.token) != nullptr)
            Fail(errs, base + "." + schema.token_field,
                 "duplicate item token '" + item.token + "'");

        Str(raw, schema.label_field, item.label);

        for (const CatalogFieldSchema& field : schema.fields)
        {
            element v;
            if (!Field(raw, field.key, v))
            {
                if (field.required)
                    Fail(errs, base + "." + field.key,
                         "required field is missing");
                continue;
            }
            AdvisoryValue value{std::string{}};
            if (!ParseValue(v, field.type, value))
            {
                Fail(errs, base + "." + field.key,
                     std::string("value does not match declared type ") +
                         SlotTypeName(field.type));
                continue;
            }
            item.fields.emplace(field.key, std::move(value));
        }

        item.pros = ReadStringArray(raw, schema.pros_field,
                                    base + "." + schema.pros_field, errs);
        item.cons = ReadStringArray(raw, schema.cons_field,
                                    base + "." + schema.cons_field, errs);

        const std::string& group_field = cfg.scoring.diversification.field;
        if (!group_field.empty())
        {
            const auto it = item.fields.find(group_field);
            if (it != item.fields.end()) item.group = ToString(it->second);
        }

        catalog.items.push_back(std::move(item));
        ++index;
    }

    if (!errs.empty()) return false;
    out = std::move(catalog);
    return true;
}

bool LoadCatalogFile(const std::string& path, const AdvisoryConfig& cfg,
                     Catalog& out, std::vector<ConfigError>& errs)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        Fail(errs, "file", "cannot open catalogue file: " + path);
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ParseCatalog(ss.str(), cfg, out, errs);
}

}  // namespace taskmosaic::advisory

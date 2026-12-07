#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <absl/container/flat_hash_map.h>

#include "taskmosaic/advisory/config.h"
#include "taskmosaic/advisory/value.h"

namespace taskmosaic::advisory {

/// One object the solver ranks. Only the fields the config declares are read, so
/// the same struct carries a loan, a tariff or a course without a code change.
struct CatalogItem {
    std::size_t index = 0;  // position in Catalog::items
    std::string id;
    std::string label;
    std::string token;
    std::string group;  // value of scoring.diversification.field, if declared
    std::vector<std::string> pros;
    std::vector<std::string> cons;
    absl::flat_hash_map<std::string, AdvisoryValue> fields;
};

struct Catalog {
    std::vector<CatalogItem> items;

    const AdvisoryValue* Get(const CatalogItem& item,
                             std::string_view field) const;
    const CatalogItem* FindById(std::string_view id) const;
    const CatalogItem* FindByToken(std::string_view token) const;
};

/// Parses a catalogue document against the schema the DAG config declares.
/// Every problem is reported as items[i].<field>.
bool ParseCatalog(std::string_view json, const AdvisoryConfig& cfg,
                  Catalog& out, std::vector<ConfigError>& errs);

bool LoadCatalogFile(const std::string& path, const AdvisoryConfig& cfg,
                     Catalog& out, std::vector<ConfigError>& errs);

}  // namespace taskmosaic::advisory

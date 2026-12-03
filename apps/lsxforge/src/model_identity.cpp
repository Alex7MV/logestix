#include "model_identity.h"

#include "lsxstorage/roots.h"

#include "model_manifest.h"

#include <simdjson.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string_view>

namespace fs = std::filesystem;

namespace lsxforge {

namespace {

// One row -> one identity. Shared by the model_type lookup and the vault-dir
// lookup so the two can never disagree about (org, model_dir, knobs, class).
std::optional<ModelIdentity> FillIdentity(const lsxmanifest::ModelRow &row,
                                          const char *vault_dir)
{
    ModelIdentity id;
    id.model_type = row.model_type;
    id.family = row.family;
    // Store coordinates come from the MANIFEST, never from the path that was
    // typed: the artifact mirrors `<org>/<model>`, and only the registry knows
    // which org owns the model. Deriving the org from the input's parent put the
    // artifact under whatever directory the input happened to sit in — a copy on
    // another disk, a scratch dir, a script's temp — and nothing downstream could
    // tell that from the real location.
    id.model_dir = std::string(vault_dir);
    id.org = row.vault_org != nullptr ? std::string(row.vault_org) : "";
    // Per-model conversion knobs travel with the identity: the conversion branch
    // asks the registry, never a hand-written table inside lsxforge.
    id.convert_residual_plane = row.convert_residual_plane;
    // The declared source class travels with the identity for the same reason:
    // the preflight asks the registry what the checkpoint should be, never a
    // table keyed by pipeline (one pipeline serves several classes).
    if (row.source_class_type != nullptr)
        id.source_class_type = row.source_class_type;
    if (row.source_class_arch != nullptr)
        id.source_class_arch = row.source_class_arch;
    if (row.forge_flag != nullptr) id.forge_flag = row.forge_flag;
    if (id.org.empty()) return std::nullopt;   // cannot place it honestly
    return id;
}

} // namespace

std::optional<ModelIdentity> ModelIdentityFor(const std::string &input_path)
{
    if (input_path.empty()) return std::nullopt;

    // Three candidates: the last path component (the common case,
    // ".../Qwen/Qwen3.5-9B"), the whole string (a bare model name typed on the
    // CLI), and the row's own `model_type` — every document in this tree scopes
    // work by that spelling, so it is what an operator already has on hand.
    const std::string leaf = fs::path(input_path).filename().string();
    const std::string whole = input_path;

    // A `model_type` is exact and unambiguous, so it is matched FIRST: a leaf can
    // collide with nothing today, but a copy of the checkpoint under a scratch
    // name matching some other row's vault dir would otherwise win silently.
    for (const auto &row : lsxmanifest::kModels) {
        if (row.model_type == nullptr || row.vault_dir == nullptr) continue;
        if (whole != row.model_type) continue;
        return FillIdentity(row, row.vault_dir);
    }

    for (const auto &row : lsxmanifest::kModels) {
        if (row.vault_dir == nullptr) continue;
        const std::string_view vault(row.vault_dir);
        if (vault != leaf && vault != whole) continue;
        return FillIdentity(row, row.vault_dir);
    }
    return std::nullopt;
}

std::string ArtifactProfileDir(const ModelIdentity &identity,
                               const std::string &profile)
{
    const auto root = lsx::storage::ArtifactRoot();
    if (!root.has_value()) return {};
    if (identity.org.empty() || identity.model_dir.empty() || profile.empty())
        return {};
    return (*root / identity.org / identity.model_dir / profile).string();
}

std::string ChatTemplateFromTokenizerConfig(const std::string &config_path)
{
    std::ifstream in(config_path, std::ios::binary);
    if (!in) return {};
    std::string json((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    if (json.empty()) return {};

    simdjson::ondemand::parser parser;
    simdjson::padded_string padded(json.data(), json.size());
    simdjson::ondemand::document doc;
    if (parser.iterate(padded).get(doc) != simdjson::SUCCESS) return {};
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) return {};
    std::string_view text;
    if (root["chat_template"].get_string().get(text) != simdjson::SUCCESS)
        return {};
    return std::string(text);
}

} // namespace lsxforge

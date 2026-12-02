// golden_profile.cpp — the per-profile parity-golden rule (plan Task 21).
//
// One function, called by every reader: `<dir>/<model_type>@<profile>.json` when
// it exists, else `<dir>/<model_type>.json`. The second name is not a mistake to
// be migrated away: it is what the historical nvfp4 goldens are called, so the
// fallback is what keeps every measured gate valid while the other profiles get
// their own captures (design §4 amendment).

#include "lsxcommon/golden_profile.h"

#include <cstdint>
#include <filesystem>

#include "model_manifest.h"

namespace lsxcommon {

namespace {

// The manifest's declared profile for a model: the profile a checkpoint is
// EXPECTED to be converted to while no artifact exists to ask. Empty when the
// model has no row — never a default, because a guessed profile would read
// another profile's golden.
std::string ManifestVaultProfile(const std::string &model_type)
{
    for (std::size_t i = 0; i < lsxmanifest::kModelCount; ++i) {
        const auto &row = lsxmanifest::kModels[i];
        if (row.model_type != nullptr && model_type == row.model_type) {
            return row.vault_profile != nullptr ? row.vault_profile : "";
        }
    }
    return "";
}

} // namespace

GoldenChoice ResolveGoldenPath(const std::string &model_type,
                               const std::string &profile,
                               const std::string &dir)
{
    namespace fs = std::filesystem;
    GoldenChoice out;
    out.profile = profile;
    const fs::path base = fs::path(dir);
    if (!profile.empty()) {
        const fs::path suffixed = base / (model_type + "@" + profile + ".json");
        std::error_code ec;
        if (fs::exists(suffixed, ec) && !ec) {
            out.path = suffixed.string();
            out.profile_specific = true;
            return out;
        }
    }
    out.path = (base / (model_type + ".json")).string();
    return out;
}

std::string GoldenProfileFor(const std::string &model_type,
                             const std::string &artifact_profile)
{
    if (!artifact_profile.empty()) return artifact_profile;
    return ManifestVaultProfile(model_type);
}

std::string GoldenFallbackNote(const GoldenChoice &choice)
{
    if (choice.profile_specific) return {};
    return ", no profile-specific file: using the historical golden";
}

bool ParseExpectedLogitsHash(const char *value, uint64_t *out, std::string *why)
{
    const std::string v = value != nullptr ? value : "";
    auto refuse = [&](const char *what) {
        if (why != nullptr)
            *why = "expected logits hash '" + v + "' is not " + what +
                   " (want exactly 16 lowercase hex digits, e.g. "
                   "4c91393c68d0b3e8)";
        return false;
    };
    if (v.size() != 16) return refuse("16 digits long");
    uint64_t h = 0;
    for (const char c : v)
    {
        int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else return refuse("hexadecimal");
        h = (h << 4) | static_cast<uint64_t>(d);
    }
    if (why != nullptr) why->clear();
    if (out != nullptr) *out = h;
    return true;
}

} // namespace lsxcommon

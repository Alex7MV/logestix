// Per-profile parity goldens (plan Task 21, design §4 amendment).
//
// A parity golden (FSI / CODE / DET / MCP) is captured on ONE codec profile, so
// its answers belong to `(model_type, profile)`. Two readers needed the same
// answer — `lsxbenchmark --*-selfcheck` (model_runtime.cpp) and the ctest driver
// (tests/test_parity_gate.cpp) — and when they disagree, one of them reads a
// golden the other never saw and a red gate means nothing.
//
// The rule, in one place:
//
//   <dir>/<model_type>@<profile>.json   when that file exists
//   <dir>/<model_type>.json             otherwise (the historical nvfp4 name)
//
// The un-suffixed name deliberately keeps meaning `nvfp4`: every golden captured
// before this change keeps working, and no existing file had to move. A profile
// with no golden of its own therefore falls back to the historical file — which
// is why `GoldenChoice::profile_specific` is reported: a caller can log (and a
// test can assert) that a run used the shared file rather than the profile's own.
//
// Profile discovery is the caller's job and has exactly one order: the loaded
// artifact's `profile` when there is an artifact, else the manifest's
// `vault_profile` (a model that is not converted yet has no artifact to ask).
//
// Host-only (std::filesystem), never reachable from a `.cu`.

#pragma once

#include <cstdint>
#include <string>

namespace lsxcommon {

struct GoldenChoice {
    std::string path;               // <dir>/<model_type>[@<profile>].json
    bool profile_specific = false;  // true: the @<profile> file was used
    std::string profile;            // the profile asked for (may be empty)
};

// Resolves the golden path for one gate. Never touches a loadable model: this is
// a path question, and a gate that has to load the model before it knows which
// file to read cannot report "the golden is missing" cheaply.
GoldenChoice ResolveGoldenPath(const std::string &model_type,
                               const std::string &profile,
                               const std::string &dir);

// The sentence a reader of the log needs when the gate graded another profile's
// golden: empty when `choice.profile_specific`, otherwise the note naming the
// fallback. ONE spelling, because the CLI (`model_runtime.cpp`) and the ctest
// driver (`tests/test_parity_gate.cpp`) log the same resolution, and two
// paragraphs for one fact is how a log stops being evidence.
std::string GoldenFallbackNote(const GoldenChoice &choice);

// Parses a recorded `logits_hash` (`LSX_SELFCHECK_EXPECT_HASH`'s value). True only
// for exactly 16 lowercase hex digits; on refusal `*why` names the offending
// value. `std::strtoull` accepts trailing garbage and an empty string as 0, which
// would turn a manifest typo into an unreadable "hash mismatch" — the one thing a
// bit-exactness gate must never be ambiguous about.
bool ParseExpectedLogitsHash(const char *value, uint64_t *out, std::string *why);

// The profile a model's parity goldens should be read with: the loaded
// artifact's own profile when it has one, else the manifest's `vault_profile`.
// `artifact_profile` is what the caller already has (IModel::ArtifactProfile());
// pass an empty string when no artifact was opened.
std::string GoldenProfileFor(const std::string &model_type,
                             const std::string &artifact_profile);

} // namespace lsxcommon

// Task 21 — one golden-resolution rule for the four parity gates.
//
// The two readers that must agree are `model_runtime.cpp` (the CLI) and
// `tests/test_parity_gate.cpp` (the ctest driver); this file pins the rule they
// both call, and pins that a profile without its own golden is REPORTED as the
// historical fallback rather than silently mistaken for a profile-specific pass.
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

#include "lsxcommon/golden_profile.h"

namespace fs = std::filesystem;

namespace {

fs::path MakeDir(const std::string &name)
{
    const fs::path d = fs::temp_directory_path() / name;
    fs::remove_all(d);
    fs::create_directories(d);
    return d;
}

void Touch(const fs::path &p)
{
    std::ofstream f(p);
    f << "{}";
}

} // namespace

TEST_CASE("a profile-suffixed golden is preferred and the bare name still "
          "resolves")
{
    const fs::path dir = MakeDir("lsx_golden_profile");
    Touch(dir / "phi-4.json");
    Touch(dir / "phi-4@bf16.json");

    const auto bf16 = lsxcommon::ResolveGoldenPath("phi-4", "bf16", dir.string());
    CHECK(fs::path(bf16.path).filename() == "phi-4@bf16.json");
    CHECK(bf16.profile_specific);
    CHECK(bf16.profile == "bf16");

    // The historical profile has no suffixed file and must keep resolving to the
    // file every existing gate was measured against.
    const auto nvfp4 = lsxcommon::ResolveGoldenPath("phi-4", "nvfp4", dir.string());
    CHECK(fs::path(nvfp4.path).filename() == "phi-4.json");
    CHECK_FALSE(nvfp4.profile_specific);

    // An empty profile is "the caller does not know": bare name, not a guess.
    const auto unknown = lsxcommon::ResolveGoldenPath("phi-4", "", dir.string());
    CHECK(fs::path(unknown.path).filename() == "phi-4.json");
    CHECK_FALSE(unknown.profile_specific);

    fs::remove_all(dir);
}

TEST_CASE("the int8 profile reads the bf16 golden only as an explicit fallback")
{
    const fs::path dir = MakeDir("lsx_golden_profile_fallback");
    Touch(dir / "phi-4.json");
    Touch(dir / "phi-4@bf16.json");

    // No `phi-4@int8-w8a16.json`: the gate still runs, against the bare file,
    // and says so. That is the difference between "this profile was validated"
    // and "this profile ran the other profile's golden".
    const auto int8 =
        lsxcommon::ResolveGoldenPath("phi-4", "int8-w8a16", dir.string());
    CHECK(fs::path(int8.path).filename() == "phi-4.json");
    CHECK_FALSE(int8.profile_specific);
    CHECK(int8.profile == "int8-w8a16");

    fs::remove_all(dir);
}

TEST_CASE("an absent golden is reported by path, never invented")
{
    const fs::path dir = MakeDir("lsx_golden_profile_absent");
    const auto none = lsxcommon::ResolveGoldenPath("phi-4", "bf16", dir.string());
    CHECK_FALSE(fs::exists(none.path));
    CHECK(fs::path(none.path).filename() == "phi-4.json");
    fs::remove_all(dir);
}

TEST_CASE("the profile comes from the artifact, else from the manifest")
{
    // An artifact's own profile wins: that is the profile the bits belong to.
    CHECK(lsxcommon::GoldenProfileFor("phi-4", "bf16") == "bf16");
    CHECK(lsxcommon::GoldenProfileFor("phi-4", "int8-w8a16") == "int8-w8a16");
    // No artifact yet: the manifest's vault_profile is the declared intent, not
    // a measurement — but it is the only profile the model has.
    const std::string from_manifest = lsxcommon::GoldenProfileFor("phi-4", "");
    CHECK_FALSE(from_manifest.empty());
    // An unknown model type has no manifest row either; empty, never "nvfp4".
    CHECK(lsxcommon::GoldenProfileFor("no-such-model", "").empty());
}

TEST_CASE("golden_profile: the fallback note names the file and the profile")
{
    // The CLI and the ctest gate must produce the SAME sentence, or a reader
    // comparing two logs of the same gate cannot tell whether they graded the
    // same file. One function, both readers.
    const lsxcommon::GoldenChoice specific{
        "/g/qwen3.5-9b@bf16.json", true, "bf16"};
    CHECK(lsxcommon::GoldenFallbackNote(specific).empty());

    const lsxcommon::GoldenChoice shared{"/g/qwen3.5-9b.json", false, "nvfp4"};
    const std::string note = lsxcommon::GoldenFallbackNote(shared);
    CHECK(note.find("historical golden") != std::string::npos);
    CHECK(note.find("no profile-specific file") != std::string::npos);
}

TEST_CASE("golden_profile: an expected hash must be exactly 16 hex digits")
{
    // std::strtoull("deadbeefzz", 16) happily returns a number, so a typo in a
    // manifest would surface as an unreadable "hash mismatch" instead of "this
    // string is not a hash". The parser is the place to say which.
    uint64_t h = 0;
    std::string why;
    CHECK(lsxcommon::ParseExpectedLogitsHash("4c91393c68d0b3e8", &h, &why));
    CHECK(h == 0x4c91393c68d0b3e8ull);
    CHECK(why.empty());

    for (const char *bad : {"", "4c91393c68d0b3e", "4c91393c68d0b3e8f",
                            "4c91393c68d0b3ez", "4C91393C68D0B3E8 ", "0x4c91"}) {
        h = 0;
        why.clear();
        INFO("input: '" << bad << "'");
        CHECK_FALSE(lsxcommon::ParseExpectedLogitsHash(bad, &h, &why));
        CHECK_FALSE(why.empty());
    }
}

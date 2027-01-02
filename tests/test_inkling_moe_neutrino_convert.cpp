// Neutrino-2 synthetic end-to-end converter test (label convert).
// Runs ConvertNeutrinoModel on a legal tiny BF16-expert fixture and asserts the
// logestix-neutrino-2 int8-w8a16 layout: card name normalizing to the factory
// key, int8 dense projections, BF16 expert source decoded and re-encoded at
// int8 with the row-interleaved gate/up de-interleave preserved, and the
// profile-only refusal for bf16.
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <simdjson.h>

#include "lsxcommon/index_layout.h"
#include "lsxcommon/inkling_moe_neutrino_convert.h"
#include "lsxcommon/schema.h"
#include "lsxstorage/artifact.h"

#include "test_inkling_moe_loop_fixture.h"

namespace fs = std::filesystem;
using namespace inklinglooptest;

namespace {

std::string ReadFile(const fs::path &p)
{
    std::ifstream f(p);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

bool PinnedHasName(const fs::path &path, const std::string &name)
{
    if (!fs::exists(path)) return false;
    auto batch = lsxcommon::ReadRecordBatchFromFile(path);
    if (!batch.ok()) return false;
    auto rows = lsxcommon::PinnedSchema::UnpackBatch(*batch);
    if (!rows.ok()) return false;
    for (const auto &r : *rows)
        if (r.name == name) return true;
    return false;
}

}  // namespace

TEST_CASE("neutrino synthetic convert emits the int8-w8a16 BF16-expert tree",
          "[neutrino][convert]")
{
    REQUIRE(std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY") != nullptr);
    const fs::path in = fs::temp_directory_path() / "neutrino_synth_in";
    const fs::path out = fs::temp_directory_path() / "neutrino_synth_out";
    fs::remove_all(in);
    fs::remove_all(out);
    fs::create_directories(in);
    WriteCheckpoint(in, /*sane=*/false, /*varloop=*/false,
                    /*bf16_experts=*/true);

    // Only the int8-w8a16 profile is implemented; bf16 is refused.
    {
        auto st = lsxcommon::inkling::ConvertNeutrinoModel(
            in.string(), out.string(), lsxcommon::CodecProfile::kBf16);
        CHECK_FALSE(st.ok());
    }
    fs::remove_all(out);

    auto st = lsxcommon::inkling::ConvertNeutrinoModel(
        in.string(), out.string(), lsxcommon::CodecProfile::kInt8W8A16);
    if (!st.ok()) FAIL(st.ToString());
    REQUIRE(st.ok());

    const fs::path base = out;
    const std::string json = ReadFile(base / "model.index.json");
    REQUIRE_FALSE(json.empty());
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json);
    auto doc = parser.iterate(pad);

    int64_t layout = 0;
    REQUIRE(doc["layout"].get_int64().get(layout) == simdjson::SUCCESS);
    REQUIRE(layout == lsxcommon::kIndexLayout);

    std::string_view card;
    REQUIRE(doc["model"].get_string().get(card) == simdjson::SUCCESS);
    REQUIRE(card == "Neutrino-2");
    {
        std::string normalized(card);
        for (char &c : normalized)
            if (c == ' ') c = '-';
            else if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        REQUIRE(normalized == "neutrino-2");
    }

    std::string_view profile;
    REQUIRE(doc["profile"].get_string().get(profile) == simdjson::SUCCESS);
    REQUIRE(profile == "int8-w8a16");
    int64_t int8_count = 0;
    REQUIRE(doc["int8_tensor_count"].get_int64().get(int8_count) ==
            simdjson::SUCCESS);
    REQUIRE(int8_count > 0);

    int64_t experts = 0;
    REQUIRE(doc["total_experts"].get_int64().get(experts) == simdjson::SUCCESS);
    REQUIRE(experts == kExperts * kLayers);

    // Dense projections quantized (I8 + F32 per-row scale).
    REQUIRE(PinnedHasName(base / "pinned" / "layer_0.arrow",
                          Layer(0, "attn.wq_du.weight")));
    REQUIRE(PinnedHasName(base / "pinned" / "layer_0.arrow",
                          Layer(0, "attn.wq_du.weight.scale")));

    // BF16 expert source: decoded, de-interleaved, re-encoded as I8.
    // Fixture rows are constants: even w13 rows (gate) 0.5, odd (up) 0.25, w2
    // 0.125; the per-row scale is max_abs/127 and all codes clamp to 127.
    for (int l : {0, kLayers - 1}) {
        const fs::path f = base / "experts" / ("layer_" + std::to_string(l)) /
                           "exp_2.arrow";
        REQUIRE(fs::exists(f));
        auto batch = lsxcommon::ReadRecordBatchFromFile(f);
        REQUIRE(batch.ok());
        auto pe_res = lsxcommon::ExpertSchema::UnpackBatch(*batch, 0);
        if (!pe_res.ok()) FAIL(pe_res.status().ToString());
        const lsxcommon::PackedExpert &pe = *pe_res;
        REQUIRE(pe.dtype == "I8");
        REQUIRE(pe.w1_packed.size() ==
                static_cast<std::size_t>(kMoeInter) * kHidden);
        REQUIRE(pe.w3_packed.size() ==
                static_cast<std::size_t>(kMoeInter) * kHidden);
        REQUIRE(pe.w2_packed.size() ==
                static_cast<std::size_t>(kHidden) * kMoeInter);
        REQUIRE(pe.w1_scales.size() == static_cast<std::size_t>(kMoeInter) * 4);
        REQUIRE(pe.w3_scales.size() == static_cast<std::size_t>(kMoeInter) * 4);
        REQUIRE(pe.w2_scales.size() == static_cast<std::size_t>(kHidden) * 4);
        const float *w1s = reinterpret_cast<const float *>(pe.w1_scales.data());
        const float *w3s = reinterpret_cast<const float *>(pe.w3_scales.data());
        const float *w2s = reinterpret_cast<const float *>(pe.w2_scales.data());
        for (int r = 0; r < kMoeInter; ++r) {
            CHECK(std::fabs(w1s[r] - (0.5f / 127.0f)) < 1e-7f);
            CHECK(std::fabs(w3s[r] - (0.25f / 127.0f)) < 1e-7f);
        }
        for (int r = 0; r < kHidden; ++r)
            CHECK(std::fabs(w2s[r] - (0.125f / 127.0f)) < 1e-7f);
        for (uint8_t q : pe.w1_packed) CHECK(static_cast<int8_t>(q) == 127);
        for (uint8_t q : pe.w3_packed) CHECK(static_cast<int8_t>(q) == 127);
        for (uint8_t q : pe.w2_packed) CHECK(static_cast<int8_t>(q) == 127);
    }
    fs::remove_all(in);
    fs::remove_all(out);
}

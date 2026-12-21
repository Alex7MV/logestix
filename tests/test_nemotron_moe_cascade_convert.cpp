// TDD — Nemotron-Labs-Cascade-3-30B-A3B converter (Model Ingestion Protocol
// stages 1-2). Synthetic checkpoint only: the real 63 GB checkpoint is never
// converted in a test.
#include <catch2/catch_test_macros.hpp>

#include "test_nemotron_moe_cascade_fixture.h"
#include "test_manifest_query_root.h"

#include "lsxcommon/nemotron_moe_cascade_convert.h"
#include "lsxcommon/nemotron_moe_convert.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace fs = std::filesystem;

TEST_CASE("cascade converter emits its own model name and stop set",
          "[nemotron][cascade][convert]")
{
    const auto src = nemotroncascadetest::MakeTempDir("nmc_src");
    const auto dst = nemotroncascadetest::MakeTempDir("nmc_dst");
    nemotroncascadetest::WriteCascadeCheckpoint(src);

    auto st = lsxcommon::nemotron_cascade::ConvertNemotronCascadeModel(
        src.string(), dst.string());
    INFO(st.ToString());
    REQUIRE(st.ok());

    std::ifstream in(dst / "model.index.json");
    REQUIRE(in.good());
    const std::string json((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    CHECK(json.find("\"model\": \"Nemotron-Labs-Cascade-3-30B-A3B\"") !=
          std::string::npos);
    CHECK(json.find("\"layer_types\": [\"mamba\",\"moe\",\"attention\"]") !=
          std::string::npos);
    CHECK(json.find("\"eos_token_id\": [2, 11]") != std::string::npos);
    CHECK(json.find("\"attn_layer_idx\": [2]") != std::string::npos);
    CHECK(fs::exists(dst / "pinned" / "global.arrow"));
    CHECK(fs::exists(dst / "experts" / "layer_1" / "exp_0.arrow"));
}

TEST_CASE("cascade real config parses the hybrid pattern and stop set",
          "[nemotron][cascade][convert]")
{
    manifest_query::RequireSourceRoot();
    const auto src =
        manifest_query::SourceDirFor("nemotron-labs-cascade-3-30b-a3b");
    if (!fs::exists(src / "config.json"))
        SKIP(std::string("vault Cascade config not present: ") + src.string());

    const auto top = lsxcommon::nemotron_moe::ParseNemotronConfig(
        src.string());
    REQUIRE(top.error_msg.empty());
    CHECK(top.num_layers == 52);
    REQUIRE(top.layer_types.size() == 52);
    int mamba = 0, moe = 0, attn = 0;
    int first_attn = -1;
    for (int i = 0; i < 52; ++i) {
        if (top.layer_types[i] == "mamba") ++mamba;
        else if (top.layer_types[i] == "moe") ++moe;
        else if (top.layer_types[i] == "attention") {
            ++attn;
            if (first_attn < 0) first_attn = i;
        }
    }
    CHECK(mamba == 23);
    CHECK(moe == 23);
    CHECK(attn == 6);
    CHECK(first_attn == 5);
    CHECK(lsxcommon::nemotron_moe::ParseNemotronGenerationEosIds(
              src.string()) == std::vector<int32_t>{2, 11});
}
// TDD — Nemotron-Labs-Cascade loader/frozen passport (Model Ingestion
// Protocol step 3). Synthetic index only: never opens the source vault.
#include <catch2/catch_test_macros.hpp>

#include "test_nemotron_moe_cascade_fixture.h"

#include "lsxcommon/nemotron_moe_cascade_load.h"

#include <cstdlib>
#include <filesystem>
#include <string>

namespace {

void DisableSyntheticGeometry()
{
#ifdef _WIN32
    _putenv_s("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "0");
#else
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "0", 1);
#endif
}

}  // namespace

TEST_CASE("cascade index loads and matches its own frozen passport",
          "[nemotron][cascade][load]")
{
    DisableSyntheticGeometry();
    const auto root = nemotroncascadetest::MakeTempDir("nmc_idx_ok");
    nemotroncascadetest::WriteCascadeIndex(root);

    lsxcommon::nemotron_moe::NemotronIndex idx;
    std::string err;
    REQUIRE(lsxcommon::nemotron_cascade::LoadNemotronCascadeIndex(
        root.string(), idx, err));
    CHECK(err.empty());
    CHECK(idx.model == "Nemotron-Labs-Cascade-3-30B-A3B");
    CHECK(idx.num_layers == 52);
    CHECK(idx.num_experts == 128);
    CHECK(idx.num_experts_per_tok == 6);
    CHECK(idx.attn_layer_idx == std::vector<int>{5, 12, 19, 26, 33, 42});
}

TEST_CASE("cascade loader rejects a frozen-geometry mismatch",
          "[nemotron][cascade][load]")
{
    DisableSyntheticGeometry();
    const auto root = nemotroncascadetest::MakeTempDir("nmc_idx_geo");
    nemotroncascadetest::WriteCascadeIndex(root, /*hidden_override=*/4096);

    lsxcommon::nemotron_moe::NemotronIndex idx;
    std::string err;
    CHECK_FALSE(lsxcommon::nemotron_cascade::LoadNemotronCascadeIndex(
        root.string(), idx, err));
    CHECK(err.find("hidden_size") != std::string::npos);
}

TEST_CASE("cascade stop set contains both generation_config EOS ids",
          "[nemotron][cascade][load]")
{
    lsxcommon::nemotron_moe::NemotronIndex idx;
    idx.eos_token_id = 2;
    idx.eos_token_ids = {2, 11};
    CHECK(lsxcommon::nemotron_moe::NemotronIsEos(idx, 2));
    CHECK(lsxcommon::nemotron_moe::NemotronIsEos(idx, 11));
    CHECK_FALSE(lsxcommon::nemotron_moe::NemotronIsEos(idx, 3));

    // Legacy trees with only the scalar field still stop on it.
    lsxcommon::nemotron_moe::NemotronIndex legacy;
    legacy.eos_token_id = 2;
    CHECK(lsxcommon::nemotron_moe::NemotronIsEos(legacy, 2));
    CHECK_FALSE(lsxcommon::nemotron_moe::NemotronIsEos(legacy, 11));
}
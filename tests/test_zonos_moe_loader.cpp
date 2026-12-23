// ZONOS3-Small loader stage on a synthetic converted tree.
#include <catch2/catch_test_macros.hpp>

#include "test_zonos_moe_fixture.h"

#include "lsxcommon/zonos_moe_convert.h"
#include "zonos_moe_load.h"

#include <filesystem>
#include <string>

TEST_CASE("zonos loader reads geometry and every weight class",
          "[zonos][loader]")
{
    const auto root = std::filesystem::temp_directory_path() / "zonos_loader_src";
    const auto out = std::filesystem::temp_directory_path() / "zonos_loader_artifact";
    std::filesystem::remove_all(out);
    zonostest::MakeSynthetic(root);
    auto st = lsxcommon::zonos::ConvertZonosMoeModel(root.string(), out);
    REQUIRE(st.ok());

    std::string error;
    const auto cfg = lsxcommon::zonos::ParseZonosIndex(out.string(), true, error);
    REQUIRE(error.empty());
    CHECK(cfg.synthetic);
    CHECK(cfg.num_layers == 4);
    CHECK(cfg.hidden == 64);
    CHECK(cfg.gdn_qk_heads == 2);
    CHECK(cfg.gdn_v_heads == 4);
    CHECK(cfg.moe_experts == 4);
    CHECK(cfg.moe_topk == 2);
    CHECK(cfg.moe_latent_dim == 16);
    CHECK(cfg.moe_expert_hidden == 64);
    CHECK(cfg.dense_ffn_hidden == 128);
    CHECK(cfg.attnres_blocks == 1);
    CHECK(cfg.attnres_layers_per_block == 4);

    lsxcommon::zonos::ZonosWeights weights;
    REQUIRE(lsxcommon::zonos::LoadZonosMoeWeights(out.string(), true, weights,
                                                  error));
    REQUIRE(weights.layers.size() == 4);
    CHECK(weights.layers[0].is_gdn);
    CHECK_FALSE(weights.layers[0].is_moe);
    CHECK(weights.layers[1].is_gdn);
    CHECK(weights.layers[1].is_moe);
    CHECK_FALSE(weights.layers[3].is_gdn);
    CHECK(weights.layers[3].is_moe);
    CHECK(weights.layers[0].attn.mlp_gate.d_packed != nullptr);
    CHECK(weights.layers[1].attn.qkv.d_packed != nullptr);
    CHECK(weights.layers[1].latent_down.d_packed != nullptr);
    CHECK(weights.layers[1].router.d_packed != nullptr);
    CHECK(weights.layers[1].latent_up.d_packed != nullptr);
    CHECK(weights.layers[3].attn.q.d_packed != nullptr);
    CHECK(weights.layers[3].attn.k.d_packed != nullptr);
    CHECK(weights.layers[3].attn.v.d_packed != nullptr);
    CHECK(weights.layers[3].attn.o.d_packed != nullptr);
    CHECK(weights.d_emb_text != nullptr);
    CHECK(weights.d_head_text != nullptr);
    CHECK(weights.d_queries != nullptr);
    CHECK(weights.d_out_norm != nullptr);
    CHECK(weights.expert_slots > 0);
    CHECK(weights.resident_bytes > 0);
    weights.Free();
}

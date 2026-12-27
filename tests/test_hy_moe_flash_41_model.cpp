// Hy4.1-flash model stage: sibling identity through the factory, the card-name
// fold and the index/frozen-geometry gates — host-only (label `fast`).
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "lsxcommon/index_layout.h"
#include "lsxcommon/model.h"
#include "lsxcommon/model_factory.h"
#include "hy_moe_flash_load.h"

namespace fs = std::filesystem;

namespace {

fs::path WriteIndex(int layers, const std::string &format,
                    const std::string &model)
{
    const fs::path root =
        fs::temp_directory_path() /
        fs::path("hy41-model-" + std::to_string(::getpid()) + "-" +
                 std::to_string(layers) + "-" + std::to_string(format.size()));
    fs::remove_all(root);
    fs::create_directories(root / "pinned");
    std::ofstream f(root / "model.index.json");
    f << "{\"layout\": " << lsxcommon::kIndexLayout << ", \"model\": \"" << model
      << "\", \"num_layers\": " << layers
      << ", \"experts_per_layer\": 512, \"total_experts\": 20992,"
      << " \"total_pinned_tensors\": 0, \"hidden_size\": 3072,"
      << " \"vocab_size\": 120832, \"num_experts_per_tok\": 16,"
      << " \"moe_intermediate_size\": 1536, \"latent_size\": 1536,"
      << " \"shared_intermediate_size\": 1536, \"dense_intermediate_size\": 13824,"
      << " \"num_attention_heads\": 32, \"swa_num_attention_heads\": 64,"
      << " \"q_lora_rank\": 1024, \"kv_lora_rank\": 512,"
      << " \"qk_nope_head_dim\": 192, \"qk_rope_head_dim\": 64,"
      << " \"v_head_dim\": 256, \"sliding_window\": 512, \"hc_mult\": 4,"
      << " \"index_n_heads\": 16, \"index_head_dim\": 128, \"index_topk\": 2048,"
      << " \"bos_token_id\": 120000, \"eos_token_id\": 120025,"
      << " \"pad_token_id\": 120002, \"residual\": true, \"residual_planes\": 538,"
      << " \"vram\": {\"min_bytes\": 1024, \"optimal_bytes\": 2048,"
      << " \"max_bytes\": 4096, \"context_tokens\": 8192},"
      << " \"deferred\": {\"engram\": 28, \"vision\": 266, \"dfly\": 74},"
      << " \"layers\": [";
    for (int l = 0; l < layers; ++l) {
        const bool dsa = l <= 1 || l % 4 == 1;
        f << "{\"is_dsa\": " << (dsa ? "true" : "false") << ", \"heads\": "
          << (dsa ? 32 : 64) << ", \"is_moe\": " << (l > 0 ? "true" : "false")
          << ", \"has_engram\": false}";
        if (l + 1 < layers) f << ",";
    }
    f << "]}\n";
    return root;
}

} // namespace

TEST_CASE("hy4.1 sibling: the factory resolves its own registry id",
          "[hy41][fast]")
{
    // Stage 0 proved Hy4.1-flash is a sibling of Hy4-flash (same geometry,
    // re-trained weights), so it reuses the pipeline but must resolve through
    // its own class and kType.
    lsxcommon::ModelInitConfig cfg;
    cfg.model_type = "hy4.1-flash";
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK(model->Type() == "hy4.1-flash");
    CHECK(model->KvLayout() == lsxcommon::KvCacheLayout::kPosMajor);

    lsxcommon::ModelInitConfig parent_cfg;
    parent_cfg.model_type = "hy4-flash";
    auto parent = lsxcommon::LsxModelFactory::Create(parent_cfg);
    REQUIRE(parent != nullptr);
    CHECK(parent->Type() == "hy4-flash");
    CHECK(parent->Type() != model->Type());
}

TEST_CASE("hy4.1 sibling: Infer before Load is refused, not crashed",
          "[hy41][fast]")
{
    lsxcommon::ModelInitConfig cfg;
    cfg.model_type = "hy4.1-flash";
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    lsxcommon::ModelRequest req;
    req.input_ids = {1, 2, 3};
    const auto r = model->Infer(req);
    CHECK(!r.ok);
    CHECK(!r.error_msg.empty());
}

TEST_CASE("hy4.1 sibling: the card-name fold and index gates are exact",
          "[hy41][fast]")
{
    CHECK(lsxcommon::hy4::gpu::NormalizeCardName("Hy4.1-flash") ==
          "hy4.1-flash");
    const fs::path root = WriteIndex(42, "logestix-hy4-nvfp4", "Hy4.1-flash");
    const auto topo = lsxcommon::hy4::gpu::LoadTopology(root.string());
    CHECK(topo.error_msg.empty());
    CHECK(lsxcommon::hy4::gpu::MatchesModelType(topo, "hy4.1-flash"));
    CHECK(!lsxcommon::hy4::gpu::MatchesModelType(topo, "hy4-flash"));
    std::string why;
    CHECK(lsxcommon::hy4::gpu::ValidateGeometry(topo, &why));
    fs::remove_all(root);

    // A Hy4.1 tree must not load as the parent, and vice versa.
    lsxcommon::ModelInitConfig cfg;
    cfg.model_type = "hy4.1-flash";
    const fs::path wrong_card = WriteIndex(42, "logestix-hy4-nvfp4", "Hy4-flash");
    cfg.model_path = wrong_card.string();
    auto m = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(m != nullptr);
    CHECK(!m->Load());
    fs::remove_all(wrong_card);
}


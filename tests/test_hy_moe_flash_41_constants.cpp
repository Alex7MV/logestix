// Hy4.1-flash passport (Model Ingestion Protocol stage 0/3): the frozen
// geometry in hy_moe_flash_41_constants.h must equal the checkpoint's own
// config.json field by field, and must stay pinned to its parent hy4-flash's
// passport (the two checkpoints share one architecture).
//
// Host-only and cheap: reads one 11 KB file. Absent checkpoint -> SKIP.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <simdjson.h>

#include "test_manifest_query_root.h"
#include "lsxcommon/config_json.h"
#include "hy_moe_flash_constants.h"
#include "hy_moe_flash_41_constants.h"

namespace {

namespace parent = lsxcommon::hy4;
namespace hy41 = lsxcommon::hy41;

std::filesystem::path VaultRoot()
{
    if (const char *env = std::getenv("LSX_TEST_HY4_1_FLASH_ROOT"))
        return std::filesystem::path(env);
    return std::filesystem::path(manifest_query::SourceDirFor("hy4.1-flash"));
}

struct TextConfig {
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    simdjson::dom::object text;

    TextConfig(const std::string &json)
    {
        REQUIRE(parser.parse(simdjson::padded_string(json)).get(doc) ==
                simdjson::SUCCESS);
        REQUIRE(doc["text_config"].get_object().get(text) == simdjson::SUCCESS);
    }
};

std::string ReadText(const std::filesystem::path &p)
{
    std::ifstream f(p);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

std::vector<int> IntArray(simdjson::dom::object &o, const char *key)
{
    std::vector<int> out;
    simdjson::dom::array arr;
    if (o[key].get_array().get(arr) != simdjson::SUCCESS) return out;
    for (auto e : arr) {
        int64_t v = 0;
        if (e.get_int64().get(v) == simdjson::SUCCESS)
            out.push_back(static_cast<int>(v));
    }
    return out;
}

std::vector<std::string> StrArray(simdjson::dom::object &o, const char *key)
{
    std::vector<std::string> out;
    simdjson::dom::array arr;
    if (o[key].get_array().get(arr) != simdjson::SUCCESS) return out;
    for (auto e : arr) {
        std::string_view sv;
        if (e.get_string().get(sv) == simdjson::SUCCESS)
            out.emplace_back(sv);
    }
    return out;
}

int Int(simdjson::dom::object &o, const char *key, int dflt)
{
    int64_t v = 0;
    if (o[key].get_int64().get(v) != simdjson::SUCCESS) return dflt;
    return static_cast<int>(v);
}

bool Dbl(simdjson::dom::object &o, const char *key, double &out)
{
    return o[key].get_double().get(out) == simdjson::SUCCESS;
}

bool GetBool(simdjson::dom::object &o, const char *key)
{
    bool b = false;
    if (o[key].get_bool().get(b) != simdjson::SUCCESS) return false;
    return b;
}

} // namespace

TEST_CASE("hy4.1 passport: identity and geometry pin to the parent",
          "[hy41][fast]")
{
    CHECK(std::string(hy41::kType) == "hy4.1-flash");
    CHECK(std::string(hy41::kModelName) == "Hy4.1-flash");
    CHECK(std::string(hy41::kFormatTag) == std::string(parent::kFormatTag));

    // One architecture, two checkpoints: every frozen number is equal to the
    // parent's passport. A drift here means the sibling stopped being a sibling.
    CHECK(hy41::kHidden == parent::kHidden);
    CHECK(hy41::kLayers == parent::kLayers);
    CHECK(hy41::kVocab == parent::kVocab);
    CHECK(hy41::kDenseIntermediate == parent::kDenseIntermediate);
    CHECK(hy41::kMoeIntermediate == parent::kMoeIntermediate);
    CHECK(hy41::kLatent == parent::kLatent);
    CHECK(hy41::kSharedIntermediate == parent::kSharedIntermediate);
    CHECK(hy41::kNumRouted == parent::kNumRouted);
    CHECK(hy41::kTopK == parent::kTopK);
    CHECK(hy41::kQLora == parent::kQLora);
    CHECK(hy41::kKvLora == parent::kKvLora);
    CHECK(hy41::kQkNope == parent::kQkNope);
    CHECK(hy41::kQkRope == parent::kQkRope);
    CHECK(hy41::kVHead == parent::kVHead);
    CHECK(hy41::kQkHead == parent::kQkHead);
    CHECK(hy41::kHeadsDsa == parent::kHeadsDsa);
    CHECK(hy41::kHeadsSwa == parent::kHeadsSwa);
    CHECK(hy41::kSwaWindow == parent::kSwaWindow);
    CHECK(hy41::kIndexNHeads == parent::kIndexNHeads);
    CHECK(hy41::kIndexHeadDim == parent::kIndexHeadDim);
    CHECK(hy41::kPoolRatio == parent::kPoolRatio);
    CHECK(hy41::kGroupTopk == parent::kGroupTopk);
    CHECK(hy41::kIndexTopk == parent::kIndexTopk);
    CHECK(hy41::kHcMult == parent::kHcMult);
    CHECK(hy41::kHcRows == parent::kHcRows);
    CHECK(hy41::kHcDim == parent::kHcDim);
    CHECK(hy41::kRmsEps == parent::kRmsEps);
    CHECK(hy41::kHcEps == parent::kHcEps);
    CHECK(hy41::kHcMagnitude == parent::kHcMagnitude);
    CHECK(hy41::kRouteScale == parent::kRouteScale);
    CHECK(hy41::kSwigluLimit == parent::kSwigluLimit);
    CHECK(hy41::kRopeThetaDsa == parent::kRopeThetaDsa);
    CHECK(hy41::kRopeThetaSwa == parent::kRopeThetaSwa);
    CHECK(hy41::kMropeSectionT == parent::kMropeSectionT);
    CHECK(hy41::kMropeSectionH == parent::kMropeSectionH);
    CHECK(hy41::kMropeSectionW == parent::kMropeSectionW);
    CHECK(hy41::kRopePairs == parent::kRopePairs);
    CHECK(hy41::kBosId == parent::kBosId);
    CHECK(hy41::kEosId == parent::kEosId);
    CHECK(hy41::kPadId == parent::kPadId);
    CHECK(hy41::kMaxPosition == parent::kMaxPosition);
    for (int l = 0; l < hy41::kLayers; ++l) {
        CHECK(hy41::IsDsa(l) == parent::IsDsa(l));
        CHECK(hy41::IsSwa(l) == parent::IsSwa(l));
        CHECK(hy41::Heads(l) == parent::Heads(l));
        CHECK(hy41::IsMoeLayer(l) == parent::IsMoeLayer(l));
        CHECK(hy41::IsEngramCut(l) == parent::IsEngramCut(l));
    }
    CHECK(hy41::DsaLayerCount() == parent::DsaLayerCount());
    CHECK(hy41::MoeLayerCount() == parent::MoeLayerCount());
    CHECK(hy41::KvBytesPerToken() == parent::KvBytesPerToken());
}

TEST_CASE("hy4.1 passport: geometry equals the checkpoint config", "[hy41][fast]")
{
    manifest_query::RequireSourceRoot();
    const auto model_dir = VaultRoot();
    const auto cfg_path = model_dir / "config.json";
    if (!std::filesystem::exists(cfg_path))
        SKIP("Hy4.1-flash checkpoint not present at " + model_dir.string());

    TextConfig tc{ReadText(cfg_path)};
    auto &t = tc.text;

    CHECK(Int(t, "hidden_size", -1) == hy41::kHidden);
    CHECK(Int(t, "num_hidden_layers", -1) == hy41::kLayers);
    CHECK(Int(t, "vocab_size", -1) == hy41::kVocab);
    CHECK(Int(t, "intermediate_size", -1) == hy41::kDenseIntermediate);
    CHECK(Int(t, "moe_intermediate_size", -1) == hy41::kMoeIntermediate);
    CHECK(Int(t, "routed_expert_hidden_size", -1) == hy41::kLatent);
    CHECK(Int(t, "n_routed_experts", -1) == hy41::kNumRouted);
    CHECK(Int(t, "num_experts_per_tok", -1) == hy41::kTopK);
    CHECK(Int(t, "n_shared_experts", -1) == 1);
    CHECK(Int(t, "q_lora_rank", -1) == hy41::kQLora);
    CHECK(Int(t, "kv_lora_rank", -1) == hy41::kKvLora);
    CHECK(Int(t, "qk_nope_head_dim", -1) == hy41::kQkNope);
    CHECK(Int(t, "qk_rope_head_dim", -1) == hy41::kQkRope);
    CHECK(Int(t, "v_head_dim", -1) == hy41::kVHead);
    CHECK(Int(t, "num_attention_heads", -1) == hy41::kHeadsDsa);
    CHECK(Int(t, "swa_num_attention_heads", -1) == hy41::kHeadsSwa);
    CHECK(Int(t, "sliding_window", -1) == hy41::kSwaWindow);
    CHECK(Int(t, "hc_mult", -1) == hy41::kHcMult);
    CHECK(Int(t, "index_n_heads", -1) == hy41::kIndexNHeads);
    CHECK(Int(t, "index_head_dim", -1) == hy41::kIndexHeadDim);
    CHECK(Int(t, "index_topk", -1) == hy41::kIndexTopk);
    CHECK(Int(t, "compressed_indexer_compress_ratio", -1) == hy41::kPoolRatio);
    CHECK(Int(t, "compressed_indexer_group_topk", -1) == hy41::kGroupTopk);
    CHECK(Int(t, "bos_token_id", -1) == hy41::kBosId);
    CHECK(Int(t, "eos_token_id", -1) == hy41::kEosId);
    CHECK(Int(t, "pad_token_id", -1) == hy41::kPadId);

    double d = 0.0;
    REQUIRE(Dbl(t, "rms_norm_eps", d));
    CHECK(static_cast<float>(d) == hy41::kRmsEps);
    REQUIRE(Dbl(t, "hc_eps", d));
    CHECK(static_cast<float>(d) == hy41::kHcEps);
    REQUIRE(Dbl(t, "hc_magnitude", d));
    CHECK(static_cast<float>(d) == hy41::kHcMagnitude);
    REQUIRE(Dbl(t, "routed_scaling_factor", d));
    CHECK(static_cast<float>(d) == hy41::kRouteScale);
    REQUIRE(Dbl(t, "swiglu_limit", d));
    CHECK(static_cast<float>(d) == hy41::kSwigluLimit);

    const auto layer_types = StrArray(t, "layer_types");
    REQUIRE(layer_types.size() == static_cast<size_t>(hy41::kLayers));
    for (int l = 0; l < hy41::kLayers; ++l) {
        const bool dsa = layer_types[static_cast<size_t>(l)] ==
                         "deepseek_sparse_attention";
        const bool swa = layer_types[static_cast<size_t>(l)] ==
                         "sliding_attention";
        CHECK((dsa || swa));
        CHECK(dsa == hy41::IsDsa(l));
        CHECK(swa == hy41::IsSwa(l));
    }
    const auto mlp_types = StrArray(t, "mlp_layer_types");
    REQUIRE(mlp_types.size() == static_cast<size_t>(hy41::kLayers));
    for (int l = 0; l < hy41::kLayers; ++l)
        CHECK((mlp_types[static_cast<size_t>(l)] == "sparse") ==
              hy41::IsMoeLayer(l));

    // 1-based config ids [2,12,22,32] vs the tensors' 0-based 1/11/21/31.
    const auto engram_layers = IntArray(t, "engram_layer_ids");
    std::vector<int> expected_engram;
    for (int l = 0; l < hy41::kLayers; ++l)
        if (hy41::IsEngramCut(l)) expected_engram.push_back(l);
    std::vector<int> shifted = expected_engram;
    for (int &v : shifted) ++v;
    CHECK(shifted == engram_layers);

    simdjson::dom::object rp, swa_rp, dsa_rp;
    REQUIRE(t["rope_parameters"].get_object().get(rp) == simdjson::SUCCESS);
    REQUIRE(rp["sliding_attention"].get_object().get(swa_rp) ==
            simdjson::SUCCESS);
    REQUIRE(rp["deepseek_sparse_attention"].get_object().get(dsa_rp) ==
            simdjson::SUCCESS);
    double swa_theta = 0.0, dsa_theta = 0.0;
    REQUIRE(swa_rp["rope_theta"].get_double().get(swa_theta) ==
            simdjson::SUCCESS);
    REQUIRE(dsa_rp["rope_theta"].get_double().get(dsa_theta) ==
            simdjson::SUCCESS);
    CHECK(swa_theta == static_cast<double>(hy41::kRopeThetaSwa));
    CHECK(dsa_theta == static_cast<double>(hy41::kRopeThetaDsa));
    const auto sections = IntArray(dsa_rp, "mrope_section");
    REQUIRE(sections.size() == 3);
    CHECK(sections[0] == hy41::kMropeSectionT);
    CHECK(sections[1] == hy41::kMropeSectionH);
    CHECK(sections[2] == hy41::kMropeSectionW);
}

TEST_CASE("hy4.1 passport: no rope scaling, untied head, fp32 head flag",
          "[hy41][fast]")
{
    manifest_query::RequireSourceRoot();
    const auto model_dir = VaultRoot();
    const auto cfg_path = model_dir / "config.json";
    if (!std::filesystem::exists(cfg_path))
        SKIP("Hy4.1-flash checkpoint not present at " + model_dir.string());

    TextConfig tc{ReadText(cfg_path)};
    using namespace lsxcommon::config;
    double d = 0.0;
    CHECK_FALSE(Dbl(tc.text, "rope_theta", d));
    CHECK_FALSE(GetBool(tc.text, "tie_word_embeddings"));
    CHECK(GetBool(tc.text, "enable_lm_head_fp32"));
    CHECK(Int(tc.text, "num_nextn_predict_layers", -1) == 0);
    CHECK(GetBool(tc.text, "gated_mla"));
    CHECK(GetBool(tc.text, "learnable_sink"));
    CHECK(GetBool(tc.text, "sandwich_norm"));
    CHECK(GetBool(tc.text, "use_mla"));
    CHECK(Int(tc.text, "o_groups", 0) == 1);
}

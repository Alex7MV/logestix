// Cosmos3-Edge converter (label `convert`, synthetic checkpoint only).
//
// The point of this file is the SPLIT: the checkpoint is an omni-modal pipeline
// whose text tower is one pathway of a joint transformer, so a converter can
// look correct on "a token comes out" while having silently taken (or dropped)
// the wrong tensors. Every case below pins one half of that split.
#include <catch2/catch_all.hpp>

#include <lsxcommon/cosmos_dense_convert.h>
#include <lsxcommon/schema.h>

#include "test_cosmos_dense_fixture.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace lsxcommon;

namespace {

namespace fs = std::filesystem;

std::string Slurp(const fs::path &p)
{
    std::ifstream f(p);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

// Reads a scalar field out of model.index.json without pulling a JSON parser
// into the test: the index is machine-written, one key per line.
int IndexInt(const std::string &json, const std::string &key, int dflt = -999)
{
    const std::string pat = "\"" + key + "\": ";
    const auto pos = json.find(pat);
    if (pos == std::string::npos) return dflt;
    return std::atoi(json.c_str() + pos + pat.size());
}

std::string IndexString(const std::string &json, const std::string &key)
{
    const std::string pat = "\"" + key + "\": \"";
    const auto pos = json.find(pat);
    if (pos == std::string::npos) return {};
    const auto start = pos + pat.size();
    const auto end = json.find('"', start);
    return json.substr(start, end - start);
}

// A fresh output directory per case: the converter creates its own tree only
// when the parent exists, and a stale tree would mask a missing write.
fs::path FreshOut(const std::string &tag)
{
    const fs::path out = fs::temp_directory_path() /
                         ("cosmos_out_" + std::to_string(::getpid()) + "_" + tag);
    fs::remove_all(out);
    fs::create_directories(out);
    return out;
}

std::vector<std::string> RawNamesIn(const fs::path &p)
{
    auto batch = ReadRecordBatchFromFile(p);
    if (!batch.ok()) return {};
    auto recs = PinnedSchema::UnpackBatch(*batch);
    if (!recs.ok()) return {};
    std::vector<std::string> names;
    for (const auto &r : *recs) names.push_back(r.name);
    return names;
}

bool Contains(const std::vector<std::string> &v, const std::string &s)
{
    return std::find(v.begin(), v.end(), s) != v.end();
}

int CountByNamePrefix(const std::vector<std::string> &v, const std::string &p)
{
    int n = 0;
    for (const auto &s : v)
        if (s.rfind(p, 0) == 0) ++n;
    return n;
}

} // namespace

TEST_CASE("cosmos converter emits the text pathway and counts every ballast tower",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto &c = cosmotest::TestCfg();
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(/*num_layers=*/2);
    const auto out = FreshOut("full");

    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kBf16);
    INFO(st.ToString());
    REQUIRE(st.ok());

    const std::string idx = Slurp(out / "model.index.json");
    REQUIRE_FALSE(idx.empty());
    CHECK(IndexInt(idx, "layout") == 2);
    CHECK(IndexString(idx, "model") == "Cosmos3-Edge");
    CHECK(IndexString(idx, "hidden_act") == "relu2");
    CHECK(IndexInt(idx, "num_layers") == 2);
    CHECK(IndexInt(idx, "hidden_size") == c.hidden_size);
    CHECK(IndexInt(idx, "vocab_size") == c.vocab_size);
    CHECK(IndexInt(idx, "head_dim") == c.head_dim);
    // The reference tokenizer emits no BOS (add_bos_token: false), so the
    // passport id for it is -1, not 1.
    CHECK(IndexInt(idx, "bos_id") == -1);
    CHECK(IndexInt(idx, "eos_id") == c.eos_id);
    CHECK(IndexInt(idx, "pad_id") == c.pad_id);

    // Ballast is COUNTED, per group. Two layers of gen pathway, one transformer
    // view each (add_q_proj, k_norm_und_for_gen, input_layernorm_moe_gen,
    // mlp_moe_gen.up_proj) plus norm_moe_gen and proj_in/out = 2*4 + 1 + 4.
    CHECK(IndexInt(idx, "gen_pathway") == 2 * 4 + 1 + 4);
    CHECK(IndexInt(idx, "vision_encoder") == 2);
    CHECK(IndexInt(idx, "vae") == 3);
    CHECK(IndexInt(idx, "time_embedder") == 2);
    CHECK(IndexInt(idx, "action_head") == 2);

    // Globals: embed + lm_head + final norm, and the head must be its OWN
    // record (an alias would decode plausible, wrong logits).
    const auto gnames = RawNamesIn(out / "pinned" / "global.arrow");
    CHECK(Contains(gnames, "embed_tokens.weight"));
    CHECK(Contains(gnames, "lm_head.weight"));
    CHECK(Contains(gnames, "norm.weight"));

    // One layer batch per layer: fused q|k|v + o + up + down + 2 norms.
    for (int l = 0; l < 2; ++l) {
        const auto lnames =
            RawNamesIn(out / "pinned" / ("layer_" + std::to_string(l) + ".arrow"));
        INFO("layer " << l << " tensors: " << lnames.size());
        CHECK(Contains(lnames, "self_attn.qkv_proj.weight"));
        CHECK(Contains(lnames, "self_attn.o_proj.weight"));
        CHECK(Contains(lnames, "mlp.up_proj.weight"));
        CHECK(Contains(lnames, "mlp.down_proj.weight"));
        CHECK(Contains(lnames, "input_layernorm.weight"));
        CHECK(Contains(lnames, "post_attention_layernorm.weight"));
        // No generation tensor may reach the artifact.
        CHECK(CountByNamePrefix(lnames, "self_attn.add_") == 0);
        CHECK(CountByNamePrefix(lnames, "mlp_moe_gen") == 0);
        CHECK(CountByNamePrefix(lnames, "input_layernorm_moe_gen") == 0);
        CHECK(CountByNamePrefix(lnames, "self_attn.k_norm_und_for_gen") == 0);
    }

    // The tokenizer arrows the loader needs.
    CHECK(fs::exists(out / "pinned" / "tokenizer_vocab.arrow"));
}

TEST_CASE("cosmos converter refuses an unrecognised transformer tensor",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(
        /*num_layers=*/1, /*extra_tensor=*/"layers.0.sound_fc.weight");
    const auto out = FreshOut("unknown");

    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kBf16);
    REQUIRE_FALSE(st.ok());
    INFO(st.ToString());
    CHECK(st.ToString().find("layers.0.sound_fc.weight") != std::string::npos);
}

TEST_CASE("cosmos converter refuses a root text_config that disagrees with the transformer",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(
        /*num_layers=*/1, /*extra_tensor=*/"", /*text_config_agrees=*/false);
    const auto out = FreshOut("disagree");

    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kBf16);
    REQUIRE_FALSE(st.ok());
    INFO(st.ToString());
    CHECK(st.ToString().find("hidden_size") != std::string::npos);
    CHECK(st.ToString().find("config.json") != std::string::npos);
}

TEST_CASE("cosmos converter refuses a checkpoint without transformer/", "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto root = fs::temp_directory_path() /
                      ("cosmos_empty_" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
    { std::ofstream f(root / "config.json"); f << "{}\n"; }

    const auto st = cosmos::ConvertCosmosModel(root.string(), FreshOut("empty").string(),
                                               CodecProfile::kBf16);
    REQUIRE_FALSE(st.ok());
    CHECK(st.ToString().find("transformer") != std::string::npos);
}

TEST_CASE("cosmos converter refuses a non-relu2 backbone and a text qk-norm",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);

    const auto silu = cosmotest::MakeCosmosCheckpoint(1, "", true, false, "silu");
    auto st = cosmos::ConvertCosmosModel(silu.string(), FreshOut("silu").string(),
                                         CodecProfile::kBf16);
    REQUIRE_FALSE(st.ok());
    CHECK(st.ToString().find("relu2") != std::string::npos);

    const auto qknorm = cosmotest::MakeCosmosCheckpoint(1, "", true, /*qk_norm=*/true);
    st = cosmos::ConvertCosmosModel(qknorm.string(), FreshOut("qknorm").string(),
                                    CodecProfile::kBf16);
    REQUIRE_FALSE(st.ok());
    CHECK(st.ToString().find("qk_norm_for_text") != std::string::npos);
}

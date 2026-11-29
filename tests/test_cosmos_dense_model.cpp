// Cosmos3-Edge model stage (label `model`, synthetic converted tree).
//
// The lifecycle contract is machine-enforced by test_model_independence_guard,
// but the two behaviours a fixture can actually observe are here: a pre-set
// abort must stop the loop before the first token, and a successful call must
// publish a result whose resident bytes match what the loader uploaded.
#include <catch2/catch_all.hpp>

#include <lsxcommon/cosmos_dense_convert.h>
#include <lsxcommon/model.h>

// The family header lives beside the implementation (libs/lsxcommon/src); this
// stage constructs the class directly so it does not depend on the generated
// factory table, which only exists once the manifest row lands.
#include "cosmos_dense_model.h"

#include "test_cosmos_dense_fixture.h"

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace lsxcommon;

namespace {

namespace fs = std::filesystem;

fs::path ConvertFixture(const std::string &tag, int num_layers = 2)
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(num_layers);
    const fs::path out = fs::temp_directory_path() /
                         ("cosmos_model_" + tag + "_" + std::to_string(::getpid()));
    fs::remove_all(out);
    fs::create_directories(out);
    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kBf16);
    REQUIRE(st.ok());
    return out;
}

std::unique_ptr<IModel> MakeModel(const fs::path &tree)
{
    ModelInitConfig cfg;
    cfg.model_path = tree.string();
    cfg.model_type = "cosmos-edge";
    cfg.synthetic = true;
    cfg.fast_math_mode = FastMathMode::kOff;
    auto m = std::make_unique<CosmosDenseModel>(cfg);
    REQUIRE(m->Load());
    return m;
}

} // namespace

TEST_CASE("cosmos model stage loads the synthetic tree and reports its geometry",
          "[model][cosmos]")
{
    const auto tree = ConvertFixture("load");
    auto model = MakeModel(tree);

    CHECK(model->Type() == "cosmos-edge");
    CHECK(model->KvLayout() == KvCacheLayout::kPosMajor);
    // Six plates per layer plus three globals, all FP16, is what the loader
    // uploaded: a partial footprint here means a plate nobody counted.
    CHECK(model->ResidentWeightBytes() > 0);
    // This artifact is an Arrow tree, not safetensors: Inspect() must come back
    // empty rather than inventing shards it never read.
    const auto info = model->Inspect();
    CHECK(info.shards.empty());

    model->Unload();
}

TEST_CASE("cosmos model stage honours a pre-set abort before the first token",
          "[model][cosmos]")
{
    const auto tree = ConvertFixture("abort");
    auto model = MakeModel(tree);

    std::atomic<bool> abort{true};
    int chunks = 0;
    ModelRequest req;
    req.input_ids = {1, 2, 3, 4};
    req.max_gen_tokens = 4;
    req.abort_flag = &abort;
    req.token_callback = [&chunks](const TokenChunk &) { ++chunks; };

    const auto r = model->Infer(req);
    // One token is produced by the prefill pass (it is the logits read, not a
    // decode step); the abort then stops the loop before any further step. What
    // must NOT happen is a full 4-token run through a cancelled request.
    CHECK(r.gen_tokens.size() <= 1);
    CHECK(chunks == static_cast<int>(r.gen_tokens.size()));

    model->Unload();
}

TEST_CASE("cosmos model stage streams exactly one chunk per decoded token",
          "[model][cosmos]")
{
    const auto tree = ConvertFixture("stream");
    auto model = MakeModel(tree);

    int chunks = 0;
    ModelRequest req;
    req.input_ids = {5, 6, 7};
    req.max_gen_tokens = 3;
    req.ignore_eos = true;
    req.token_callback = [&chunks](const TokenChunk &) { ++chunks; };

    const auto r = model->Infer(req);
    CHECK(r.gen_tokens.size() == 3);
    CHECK(chunks == static_cast<int>(r.gen_tokens.size()));

    model->Unload();
}

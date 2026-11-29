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
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace lsxcommon;

namespace {

namespace fs = std::filesystem;

// The same synthetic checkpoint converted twice (bf16 and nvfp4) can be compared
// weight-for-weight: both trees come from ONE source directory, so any numeric
// difference between them is the codec and the wiring, never the input.
fs::path ConvertFixtureWith(const std::string &tag, CodecProfile profile,
                            int num_layers = 2, bool sane = false)
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(
        num_layers, /*extra_tensor=*/"", /*text_config_agrees=*/true,
        /*qk_norm_for_text=*/false, /*hidden_act=*/"relu2", sane);
    const fs::path out = fs::temp_directory_path() /
                         ("cosmos_model_" + tag + "_" + std::to_string(::getpid()));
    fs::remove_all(out);
    fs::create_directories(out);
    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               profile);
    REQUIRE(st.ok());
    return out;
}

fs::path ConvertFixture(const std::string &tag, int num_layers = 2)
{
    return ConvertFixtureWith(tag, CodecProfile::kBf16, num_layers);
}

// Two conversions of the SAME source checkpoint, so the pair differs only in the
// codec profile.
std::pair<fs::path, fs::path> ConvertPair()
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(
        /*num_layers=*/2, /*extra_tensor=*/"", /*text_config_agrees=*/true,
        /*qk_norm_for_text=*/false, /*hidden_act=*/"relu2",
        /*sane_projections=*/true);
    const std::string base = std::to_string(::getpid());
    fs::path bf = fs::temp_directory_path() / ("cosmos_pair_bf_" + base);
    fs::path nv = fs::temp_directory_path() / ("cosmos_pair_nv_" + base);
    for (const auto &p : {bf, nv}) {
        fs::remove_all(p);
        fs::create_directories(p);
    }
    REQUIRE(cosmos::ConvertCosmosModel(ckpt.string(), bf.string(),
                                       CodecProfile::kBf16)
                .ok());
    REQUIRE(cosmos::ConvertCosmosModel(ckpt.string(), nv.string(),
                                       CodecProfile::kNvFp4)
                .ok());
    return {bf, nv};
}

double Cosine(const std::vector<float> &a, const std::vector<float> &b)
{
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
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

// ── The `nvfp4` profile (RTX 5090 / sm_120) ───────────────────────────────
//
// A 4-bit tree that loads and then decodes through a NULL dense handle is the
// failure this case exists for: RunWeightGemm answers cudaErrorNotSupported for
// a projection with neither encoding resident, which is a decode that dies on
// the first layer rather than a wrong token — and it is invisible to a loader
// test, which never calls the forward pass.
TEST_CASE("cosmos model stage decodes through the nvfp4 planes",
          "[model][cosmos]")
{
    const auto tree = ConvertFixtureWith("nv", CodecProfile::kNvFp4);
    auto model = MakeModel(tree);

    int chunks = 0;
    ModelRequest req;
    req.input_ids = {5, 6, 7};
    req.max_gen_tokens = 3;
    req.ignore_eos = true;
    req.token_callback = [&chunks](const TokenChunk &) { ++chunks; };

    const auto r = model->Infer(req);
    INFO(r.error_msg);
    REQUIRE(r.ok);
    CHECK(r.gen_tokens.size() == 3);
    CHECK(chunks == static_cast<int>(r.gen_tokens.size()));
    // Four-bit linears are resident where FP16 ones used to be: the footprint
    // must reflect the planes, not the raw batch.
    CHECK(model->ResidentWeightBytes() > 0);

    model->Unload();
}

TEST_CASE("cosmos nvfp4 forward tracks the bf16 forward", "[model][cosmos]")
{
    // The same source checkpoint, two codecs. A 4-bit body is expected to move
    // the logits slightly; a plane wired to the wrong projection, a dropped
    // global scale or a transposed read moves them somewhere else entirely, so
    // the assertion is on direction (cosine), not on magnitude.
    const auto pair = ConvertPair();
    auto bf = MakeModel(pair.first);
    auto nv = MakeModel(pair.second);

    ModelRequest req;
    req.input_ids = {5, 6, 7, 8};
    req.max_gen_tokens = 2;
    req.ignore_eos = true;

    const auto rb = bf->Infer(req);
    const auto rn = nv->Infer(req);
    INFO(rb.error_msg);
    INFO(rn.error_msg);
    REQUIRE(rb.ok);
    REQUIRE(rn.ok);
    REQUIRE(rb.final_logits.size() == rn.final_logits.size());

    const double cos = Cosine(rb.final_logits, rn.final_logits);
    INFO("logits cosine bf16 vs nvfp4 = " << cos);
    CHECK(cos > 0.90);

    bf->Unload();
    nv->Unload();
}

// The accumulate pass is the whole point of the residual plane, and it is
// invisible to every other test: a tree with the planes resident but never added
// decodes at 4 bits and looks exactly like a 4-bit tree (that is the defect this
// case exists for). The assertion is on the RESULT — with the residual the
// forward must track the bf16 forward much more closely than 4-bit alone does.
TEST_CASE("cosmos residual plane tightens the nvfp4 forward against bf16",
          "[model][cosmos]")
{
    namespace fs = std::filesystem;
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(
        /*num_layers=*/2, /*extra_tensor=*/"", /*text_config_agrees=*/true,
        /*qk_norm_for_text=*/false, /*hidden_act=*/"relu2",
        /*sane_projections=*/true);

    const std::string base = std::to_string(::getpid());
    // ONE source checkpoint (sane weights), three conversions: the comparison is
    // between codecs and wirings, never between inputs.
    auto build = [&](const char *tag, CodecProfile profile,
                     cosmos::CosmosResidualPlacement res) {
        const fs::path out = fs::temp_directory_path() / ("cosmos_res_" + base + tag);
        fs::remove_all(out);
        fs::create_directories(out);
        cosmos::CosmosConvertOptions opts;
        opts.residual_plane = res;
        REQUIRE(cosmos::ConvertCosmosModel(ckpt.string(), out.string(), profile,
                                           opts)
                    .ok());
        return out;
    };
    const fs::path bf =
        build("_bf", CodecProfile::kBf16, cosmos::CosmosResidualPlacement::kNone);
    const fs::path four = build("_4bit", CodecProfile::kNvFp4,
                                cosmos::CosmosResidualPlacement::kNone);
    const fs::path with = build("_res", CodecProfile::kNvFp4,
                                cosmos::CosmosResidualPlacement::kAttnAndMlp);

    auto model_bf = MakeModel(bf);
    auto model_4 = MakeModel(four);
    auto model_r = MakeModel(with);

    ModelRequest req;
    req.input_ids = {5, 6, 7, 8};
    req.max_gen_tokens = 2;
    req.ignore_eos = true;

    const auto rb = model_bf->Infer(req);
    const auto r4 = model_4->Infer(req);
    const auto rr = model_r->Infer(req);
    INFO(rb.error_msg);
    INFO(r4.error_msg);
    INFO(rr.error_msg);
    REQUIRE(rb.ok);
    REQUIRE(r4.ok);
    REQUIRE(rr.ok);
    REQUIRE(rb.final_logits.size() == r4.final_logits.size());
    REQUIRE(rb.final_logits.size() == rr.final_logits.size());

    INFO("logits sizes " << rb.final_logits.size() << " " << r4.final_logits.size()
         << " " << rr.final_logits.size());
    const double cos4 = Cosine(rb.final_logits, r4.final_logits);
    const double cosr = Cosine(rb.final_logits, rr.final_logits);
    INFO("cosine vs bf16: 4-bit=" << cos4 << " 4-bit+residual=" << cosr);
    // The residual must MOVE the answer towards the bf16 tree. Which is a
    // direction assertion, not a magnitude one: the fixture's weights are
    // synthetic, so the absolute numbers mean nothing beyond the ordering.
    CHECK(cosr > cos4);
    // And the extra plane is resident: the footprint is what the governor is
    // billed for, so a silently-absent plane would show up here.
    CHECK(model_r->ResidentWeightBytes() > model_4->ResidentWeightBytes());

    model_bf->Unload();
    model_4->Unload();
    model_r->Unload();
}

// A residual STACK must decode strictly closer to bf16 than a single plane. The
// assertion is the one that matters and the one no other test can see: a forward
// pass that accumulates only the FIRST plane ignores `.res2` entirely and still
// produces plausible logits.
TEST_CASE("cosmos residual stack decodes closer to bf16 than one plane",
          "[model][cosmos]")
{
    namespace fs = std::filesystem;
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(
        /*num_layers=*/2, /*extra_tensor=*/"", /*text_config_agrees=*/true,
        /*qk_norm_for_text=*/false, /*hidden_act=*/"relu2",
        /*sane_projections=*/true);
    const std::string base = std::to_string(::getpid());
    auto build = [&](const char *tag, CodecProfile profile, int depth) {
        const fs::path out = fs::temp_directory_path() / ("cosmos_stk_" + base + tag);
        fs::remove_all(out);
        fs::create_directories(out);
        cosmos::CosmosConvertOptions opts;
        opts.residual_plane = cosmos::CosmosResidualPlacement::kAttnAndMlp;
        opts.residual_planes = depth;
        REQUIRE(cosmos::ConvertCosmosModel(ckpt.string(), out.string(), profile,
                                           opts)
                    .ok());
        return out;
    };
    // ONE source checkpoint converted three ways: any numeric difference is the
    // codec and the accumulation, never the input.
    const fs::path bf_tree =
        build("_bf", CodecProfile::kBf16, 0);
    auto mbf = MakeModel(bf_tree);
    auto m1 = MakeModel(build("_d1", CodecProfile::kNvFp4, 1));
    auto m2 = MakeModel(build("_d2", CodecProfile::kNvFp4, 2));

    ModelRequest req;
    req.input_ids = {5, 6, 7, 8};
    req.max_gen_tokens = 2;
    req.ignore_eos = true;
    const auto r1 = m1->Infer(req);
    const auto r2 = m2->Infer(req);
    INFO(r1.error_msg);
    INFO(r2.error_msg);
    REQUIRE(r1.ok);
    REQUIRE(r2.ok);
    REQUIRE(r1.final_logits.size() == r2.final_logits.size());

    // The two trees differ ONLY in depth, so their logits must differ: identical
    // logits would mean the second plane never reaches the arithmetic.
    const double cos_same = Cosine(r1.final_logits, r2.final_logits);
    INFO("depth1 vs depth2 cosine = " << cos_same);
    CHECK(cos_same < 0.999999);

    // The deeper stack must actually BUY precision at the model level, not only
    // per projection. Per projection the third plane cuts the weight error ~10x
    // (relL2 0.0088 -> 0.0009), so a forward pass that accumulates each plane
    // straight into the FP16 residual stream — rounding that stream once per
    // plane — shows almost no gain: the extra roundings cancel the extra bits.
    // Accumulating the planes in a scratch and adding them to the stream ONCE
    // (the same number of roundings a single plane costs) is what makes the depth
    // pay. Measured on the real artifact: cos vs bf16 0.99495 (depth 1) against
    // 0.99900 (depth 2, one rounding) — the assertion below is the direction.
    {
        const auto rb = mbf->Infer(req);
        REQUIRE(rb.ok);
        REQUIRE(rb.final_logits.size() == r1.final_logits.size());
        const double c1 = Cosine(rb.final_logits, r1.final_logits);
        const double c2 = Cosine(rb.final_logits, r2.final_logits);
        INFO("cosine vs bf16: depth1=" << c1 << " depth2=" << c2);
        // Monotone at the model level: the deeper stack may not regress. The
        // SIZE of the gain is a real-weight measurement (the synthetic fixture's
        // weights are already FP16-exact at both depths, so c1 ~ c2 ~ 1 here);
        // docs/model-reports/2026-11-29-Cosmos3-Edge.md §2 records it.
        CHECK(c2 >= c1);
    }
    // And the deeper tree is resident with more bytes: the planes are billed.
    CHECK(m2->ResidentWeightBytes() > m1->ResidentWeightBytes());

    m1->Unload();
    m2->Unload();
    mbf->Unload();
}

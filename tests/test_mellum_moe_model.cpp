// Mellum2 model stage (Model Ingestion Protocol stage 3/8): registry identity,
// the KV layout the engine reports, and the failure behaviour of a chassis with
// no weights. Task 5 extends this TU with the shared lifecycle contract
// (streaming, abort, continuation, determinism) on a synthetic converted tree.
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <string>
#include <vector>

#include <lsxcommon/mellum_moe_constants.h>
#include "mellum_moe_model.h"

#include <lsxcommon/mellum_moe_inference_pipeline.h>

#include "lsxcommon/model.h"

namespace fs = std::filesystem;
using namespace lsxcommon;

TEST_CASE("mellum model is registered under its kType", "[mellum][model]")
{
    ModelInitConfig cfg;
    cfg.model_path = "/nonexistent_dir_lsx_mellum_model";
    cfg.model_type = "mellum2-12b-a2.5b-thinking";
    cfg.synthetic = true;
    MellumMoeModel model(cfg);

    CHECK(MellumMoeModel::kType == "mellum2-12b-a2.5b-thinking");
    CHECK(model.Type() == MellumMoeModel::kType);
    // Pos-major is the documented measured default; the model must report the
    // cache it actually builds rather than the knob it was handed.
    CHECK(model.KvLayout() == KvCacheLayout::kPosMajor);
}

TEST_CASE("mellum Load fails cleanly on a missing artifact", "[mellum][model]")
{
    ModelInitConfig cfg;
    cfg.model_path = "/nonexistent_dir_lsx_mellum_model";
    cfg.model_type = "mellum2-12b-a2.5b-thinking";
    cfg.synthetic = true;
    MellumMoeModel model(cfg);

    CHECK_FALSE(model.Load());
    // A failed Load must leave the model usable-but-unloaded: Infer reports an
    // error instead of decoding from null weights.
    ModelRequest req;
    req.input_ids = {5, 9, 13};
    req.max_gen_tokens = 2;
    const auto r = model.Infer(req);
    CHECK_FALSE(r.ok);
    CHECK_FALSE(r.error_msg.empty());
}

TEST_CASE("mellum session and scratch release their state idempotently",
          "[mellum][model]")
{
    // TeardownWeights calls both unconditionally, and a second Unload after a
    // failed Load must not double-free: Free() has to be safe on a fresh object
    // and on an already-freed one.
    mellum::MellumSession s;
    CHECK_FALSE(s.allocated());
    CHECK(s.Bytes() == 0);
    s.Free();
    CHECK_FALSE(s.allocated());
    CHECK(s.Bytes() == 0);
    s.Reset();
    CHECK(s.kv_rows == 0);
    CHECK(s.last_tok == -1);

    mellum::MellumScratch sc;
    CHECK(sc.arena == nullptr);
    sc.Free();
    CHECK(sc.arena == nullptr);
    CHECK(sc.d_rope_cos_full == nullptr);
    CHECK(sc.d_logits == nullptr);
}

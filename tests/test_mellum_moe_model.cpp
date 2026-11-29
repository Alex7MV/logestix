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

// ── Generation pipeline + lifecycle contract (Task 5) ──────────────────────
//
// Runs on the synthetic converted tree, never the vault: convert -> load ->
// decode -> stream -> abort -> continuation, on a 4-layer 64-wide stand-in.
#include "test_mellum_moe_fixture.h"

#include <lsxcommon/mellum_moe_convert.h>
#include <lsxcommon/mellum_moe_inference_pipeline.h>
#include <lsxcommon/model_factory.h>

#include <atomic>
#include <cuda_runtime.h>

namespace {

namespace fs2 = std::filesystem;

// One converted + loaded model per test case; the model owns its weights.
struct Fixture {
    fs2::path in;
    fs2::path out;
};

Fixture BuildConverted()
{
    Fixture f;
    f.in = fs2::temp_directory_path() / "lsx_mellum_model_in";
    f.out = fs2::temp_directory_path() / "lsx_mellum_model_out";
    std::error_code ec;
    fs2::remove_all(f.in, ec);
    fs2::remove_all(f.out, ec);
    REQUIRE(mellum_test::BuildSyntheticCheckpoint(f.in) > 0);
    auto st = mellum::ConvertMellumModel(f.in.string(), f.out.string());
    INFO(st.ToString());
    REQUIRE(st.ok());
    return f;
}

// Direct driver access: the lifecycle contract lives in the pipeline, so its
// tests drive the pipeline rather than the IModel wrapper (which adds only the
// tokenizer decode and the governor accounting).
struct Driver {
    mellum::MellumPinnedWeights pw;
    mellum::MellumSession session;
    mellum::MellumScratch scratch;

    ~Driver()
    {
        scratch.Free();
        session.Free();
        pw.Free();
    }
};

bool LoadDriver(const Fixture &f, Driver &d)
{
    std::string error;
    const bool ok = mellum::LoadMellumWeights(f.out.string(), d.pw, nullptr, error);
    if (!ok) UNSCOPED_INFO("load error: " << error);
    return ok;
}

std::vector<int32_t> PromptIds()
{
    // Four in-vocabulary ids, well inside the fixture's 64-token vocabulary.
    return {5, 9, 13, 21};
}

} // namespace

TEST_CASE("mellum generation streams one token per step and is deterministic",
          "[mellum][model]")
{
    const auto f = BuildConverted();
    Driver d;
    REQUIRE(LoadDriver(f, d));

    struct Count {
        int n = 0;
        std::vector<int32_t> ids;
    } count;
    lsxcommon::TokenCallback cb = [&count](const lsxcommon::TokenChunk &c) {
        ++count.n;
        count.ids.push_back(static_cast<int32_t>(c.token_id));
    };
    lsxcommon::GenerationStream gs;
    gs.on_token = &cb;

    auto sampler = lsxcommon::sample::GreedySampler();
    const auto r1 = mellum::RunMellumInference(
        f.out.string(), PromptIds(), /*max_gen=*/4, {28}, d.pw, d.session,
        d.scratch, sampler, nullptr, /*ignore_eos=*/true, &gs);
    INFO(r1.error_msg);
    REQUIRE(r1.ok);

    // Exactly one Emit per decoded token, and the emitted ids ARE the result.
    CHECK(count.n == static_cast<int>(r1.gen_tokens.size()));
    CHECK(count.ids == r1.gen_tokens);
    CHECK_FALSE(r1.gen_tokens.empty());
    CHECK(r1.gen_tokens.size() == 4);
    for (int32_t t : r1.gen_tokens) {
        CHECK(t >= 0);
        CHECK(t < mellum_test::TestCfg().vocab);
    }
    CHECK(r1.final_logits.size() ==
          static_cast<size_t>(mellum_test::TestCfg().vocab));
    CHECK(r1.ttft_ms > 0.0);

    // Session state was published: the cache grew and the tail is the output.
    CHECK(d.session.kv_rows == static_cast<int64_t>(PromptIds().size()) + 4 - 1);
    CHECK(d.session.gen_tail == r1.gen_tokens);
    CHECK(d.session.last_tok == r1.gen_tokens.back());

    // Run-to-run determinism on the same machine state: a fresh session and the
    // same prompt must reproduce the same tokens AND the same final logits.
    d.session.Reset();
    int emitted_again = 0;
    lsxcommon::TokenCallback cb2 = [&emitted_again](const lsxcommon::TokenChunk &) {
        ++emitted_again;
    };
    lsxcommon::GenerationStream gs2;
    gs2.on_token = &cb2;
    const auto r2 = mellum::RunMellumInference(
        f.out.string(), PromptIds(), 4, {28}, d.pw, d.session, d.scratch,
        sampler, nullptr, true, &gs2);
    REQUIRE(r2.ok);
    CHECK(r2.gen_tokens == r1.gen_tokens);
    CHECK(emitted_again == count.n);
    REQUIRE(r2.final_logits.size() == r1.final_logits.size());
    for (size_t i = 0; i < r1.final_logits.size(); ++i)
        CHECK(r2.final_logits[i] == r1.final_logits[i]);

    std::error_code ec;
    fs2::remove_all(f.in, ec);
    fs2::remove_all(f.out, ec);
}

TEST_CASE("mellum generation honours a pre-set abort and emits nothing",
          "[mellum][model]")
{
    const auto f = BuildConverted();
    Driver d;
    REQUIRE(LoadDriver(f, d));

    int emitted = 0;
    lsxcommon::TokenCallback cb = [&emitted](const lsxcommon::TokenChunk &) {
        ++emitted;
    };
    std::atomic<bool> abort{true};
    lsxcommon::GenerationStream gs;
    gs.on_token = &cb;
    gs.abort_flag = &abort;

    auto sampler = lsxcommon::sample::GreedySampler();
    const auto r = mellum::RunMellumInference(
        f.out.string(), PromptIds(), 8, {28}, d.pw, d.session, d.scratch,
        sampler, nullptr, true, &gs);
    CHECK(r.ok);
    CHECK(r.gen_tokens.empty());
    CHECK(emitted == 0);

    std::error_code ec;
    fs2::remove_all(f.in, ec);
    fs2::remove_all(f.out, ec);
}

TEST_CASE("mellum generation continues a session from its published tail",
          "[mellum][model]")
{
    const auto f = BuildConverted();
    Driver d;
    REQUIRE(LoadDriver(f, d));

    auto sampler = lsxcommon::sample::GreedySampler();
    const auto r1 = mellum::RunMellumInference(
        f.out.string(), PromptIds(), 3, {28}, d.pw, d.session, d.scratch,
        sampler, nullptr, true, nullptr);
    REQUIRE(r1.ok);
    const int64_t rows_after_first = d.session.kv_rows;

    // Feeding back EXACTLY the previous tail continues the cache: only the new
    // tokens cost rows, not the whole prompt again.
    const auto r2 = mellum::RunMellumInference(
        f.out.string(), r1.gen_tokens, 2, {28}, d.pw, d.session, d.scratch, sampler,
        nullptr, true, nullptr);
    INFO("continuation error: " << r2.error_msg);
    REQUIRE(r2.ok);
    // A continuation prefill is ONE row (the previous last token) and then
    // max_gen - 1 more steps: the prompt is never re-fed. max_gen 2 -> 2 rows,
    // versus 4 + 2 - 1 = 5 for a fresh session.
    const int64_t grew = d.session.kv_rows - rows_after_first;
    CHECK(grew == 2);
    CHECK(d.session.gen_tail == r2.gen_tokens);

    // A prompt that is NOT the tail starts a fresh session instead of aliasing
    // the old cache.
    const auto r3 = mellum::RunMellumInference(
        f.out.string(), PromptIds(), 2, {28}, d.pw, d.session, d.scratch,
        sampler, nullptr, true, nullptr);
    REQUIRE(r3.ok);
    CHECK(d.session.kv_rows ==
          static_cast<int64_t>(PromptIds().size()) + 2 - 1);

    std::error_code ec;
    fs2::remove_all(f.in, ec);
    fs2::remove_all(f.out, ec);
}

TEST_CASE("mellum generation grows the cache for a long prompt", "[mellum][model]")
{
    const auto f = BuildConverted();
    Driver d;
    REQUIRE(LoadDriver(f, d));

    // A prompt longer than any previous capacity, plus generation: the session
    // must grow rather than write past max_total.
    std::vector<int32_t> long_prompt(200);
    for (size_t i = 0; i < long_prompt.size(); ++i)
        long_prompt[i] = static_cast<int32_t>(3 + (i % 50));
    const int64_t need = static_cast<int64_t>(long_prompt.size()) + 8;

    auto sampler = lsxcommon::sample::GreedySampler();
    const auto r = mellum::RunMellumInference(
        f.out.string(), long_prompt, 4, {28}, d.pw, d.session, d.scratch, sampler,
        nullptr, true, nullptr);
    INFO(r.error_msg);
    REQUIRE(r.ok);
    CHECK(d.session.capacity >= need);
    CHECK(d.session.kv_rows == static_cast<int64_t>(long_prompt.size()) + 4 - 1);
    CHECK(r.gen_tokens.size() == 4);

    std::error_code ec;
    fs2::remove_all(f.in, ec);
    fs2::remove_all(f.out, ec);
}

TEST_CASE("mellum model round-trips through the factory and fills its result",
          "[mellum][model]")
{
    const auto f = BuildConverted();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = f.out.string();
    cfg.model_type = "mellum2-12b-a2.5b-thinking";
    cfg.synthetic = true;   // no artifact.fb in a fixture tree

    lsxcommon::EnsureModelRegistry();
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK(model->Type() == "mellum2-12b-a2.5b-thinking");
    REQUIRE(model->Load());

    lsxcommon::ModelRequest req;
    req.input_ids = PromptIds();
    req.max_gen_tokens = 3;
    req.ignore_eos = true;
    std::vector<int32_t> streamed;
    req.token_callback = [&streamed](const lsxcommon::TokenChunk &c) {
        streamed.push_back(static_cast<int32_t>(c.token_id));
    };
    const auto r = model->Infer(req);
    INFO(r.error_msg);
    REQUIRE(r.ok);
    CHECK(r.gen_tokens.size() == 3);
    CHECK(streamed == r.gen_tokens);
    // Result fill (the guard's contract): layers, resident bytes, output text.
    CHECK(r.num_layers == mellum_test::TestCfg().layers);
    CHECK(r.weight_resident_bytes > 0);
    CHECK(model->KvLayout() == lsxcommon::KvCacheLayout::kPosMajor);

    model->Unload();
    std::error_code ec;
    fs2::remove_all(f.in, ec);
    fs2::remove_all(f.out, ec);
}

TEST_CASE("mellum session keeps sliding-layer KV to the window, not the context",
          "[mellum][model]")
{
    // R2: the 21 sliding layers only read the last `window` positions, so their
    // storage must not grow with the session. The fixture has 4 layers of which
    // 1 is full-attention, so a 131 072-token session must cost ONE full-length
    // cache plus ONE window-sized ring — not four full-length caches.
    const auto f = BuildConverted();
    Driver d;
    REQUIRE(LoadDriver(f, d));

    const auto &cfg = mellum_test::TestCfg();
    const int64_t big = 131072;
    REQUIRE(d.session.EnsureCapacity(d.pw.top, big, nullptr) == cudaSuccess);

    // The slot count the ring holds, and the row count the absolute cache holds.
    CHECK(d.session.ring_rows == cfg.window);
    CHECK(d.session.capacity == big);

    int n_sliding = 0, n_full = 0;
    for (const auto &lw : d.pw.layers)
        if (lw.is_full_attn) ++n_full; else ++n_sliding;
    CHECK(n_sliding == 3);
    CHECK(n_full == 1);

    const int64_t row_bytes = int64_t{cfg.kv_heads} * cfg.head_dim * 2 * 2;

    // What a full-length cache for EVERY layer would have cost.
    const int64_t full_length_everywhere =
        int64_t{cfg.layers} * big * row_bytes;
    // What this session actually holds.
    const int64_t expected = int64_t{n_full} * big * row_bytes +
                             int64_t{n_sliding} * cfg.window * row_bytes;
    CHECK(d.session.Bytes() == expected);
    CHECK(d.session.Bytes() < full_length_everywhere / 3);

    // And the ring is not a rounding error in the accounting: it is the small
    // term, which is the whole point.
    const int64_t ring_bytes = int64_t{n_sliding} * cfg.window * row_bytes;
    CHECK(ring_bytes * 100 < d.session.Bytes());

    d.session.Free();
    std::error_code ec;
    fs2::remove_all(f.in, ec);
    fs2::remove_all(f.out, ec);
}

// Amazon-FMR/Ergo model stage (Model Ingestion Protocol stages 3-5): the
// registry entry, the frozen passport gate, and an end-to-end generation over
// the SYNTHETIC converted fixture — including the streaming and cooperative-
// cancel contract, which a `GenerationStream*` that is accepted and discarded
// would fail.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/ergo_moe_convert.h"
#include "lsxcommon/model.h"
#include "lsxcommon/model_factory.h"
#include "test_ergo_moe_fixture.h"

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path dir;
    explicit TempDir(const char *name)
    {
        dir = fs::temp_directory_path() / name;
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(dir, ec); }
};

struct SyntheticScope {
    std::string prev;
    bool had = false;
    SyntheticScope()
    {
        const char *p = std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
        had = p != nullptr;
        if (had) prev = p;
        setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    }
    ~SyntheticScope()
    {
        if (had) setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", prev.c_str(), 1);
        else unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
    }
};

const fs::path &ConvertedFixture()
{
    static const fs::path out = [] {
        SyntheticScope synth;
        fs::path in = fs::temp_directory_path() / "lsx_ergo_model_in";
        fs::path o = fs::temp_directory_path() / "lsx_ergo_model_out";
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(o, ec);
        // WITH a tokenizer: a model cannot load without its arrows, and the
        // fixture vocabulary carries the checkpoint's real shape (raw-text
        // pieces, byte fallback, control markers as special tokens).
        ergo_test::BuildSyntheticCheckpoint(
            in, /*with_tokenizer=*/true,
            TOKENIZER_TEST_DATA_DIR "/synthetic_ergo_tok.json");
        auto st = lsxcommon::ergo::ConvertErgoModel(in.string(), o.string());
        REQUIRE(st.ok());
        fs::remove_all(in, ec);
        return o;
    }();
    return out;
}

// Constructs the model through the REGISTRY, which is the path a vault
// directory takes (a class that exists but is not registered is unreachable).
std::unique_ptr<lsxcommon::IModel> MakeModel(const std::string &path)
{
    lsxcommon::EnsureModelRegistry();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = path;
    cfg.model_type = "ergo-1.0";
    // The fixture tree was written by the family converter into a temporary
    // directory, so it carries no artifact.fb: the storage resolve and the codec
    // gate are skipped explicitly (they are covered by
    // tests/test_load_codec_gate.cpp).
    cfg.synthetic = true;
    return lsxcommon::LsxModelFactory::Create(cfg);
}

} // namespace

TEST_CASE("ErgoModel resolves through LsxModelFactory", "[ergo-moe-model]")
{
    // The registry is generated from the manifest, so this also proves the row
    // and the class agree on kType.
    lsxcommon::EnsureModelRegistry();
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = "/nonexistent_lsx_ergo";
    cfg.model_type = "ergo-1.0";
    cfg.synthetic = true;
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK(model->Type() == "ergo-1.0");
    CHECK(model->KvLayout() == lsxcommon::KvCacheLayout::kPosMajor);
}

TEST_CASE("ErgoModel Load/Infer streams one token per step and honours cancel",
          "[ergo-moe-model]")
{
    SyntheticScope synth;
    const fs::path &dir = ConvertedFixture();

    auto model = MakeModel(dir.string());
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());

    const auto &c = ergo_test::TestCfg();
    lsxcommon::ModelRequest req;
    req.input_ids = {1, 2, 3, 4, 5};
    req.max_gen_tokens = 6;
    req.ignore_eos = true;

    // Streaming: one callback per decoded token, and the callback count must
    // equal the emitted token count.
    std::atomic<int> emitted{0};
    req.token_callback = [&emitted](const lsxcommon::TokenChunk &chunk) {
        CHECK(chunk.is_special == false);
        ++emitted;
    };
    auto r = model->Infer(req);
    INFO(r.error_msg);
    REQUIRE(r.ok);
    CHECK(r.num_tokens == 6);
    CHECK(emitted.load() == r.num_tokens);
    CHECK(r.gen_tokens.size() == static_cast<size_t>(r.num_tokens));
    CHECK(r.num_layers == c.layers);
    CHECK(r.weight_resident_bytes > 0);
    // The last decode step's logits over the whole vocabulary.
    CHECK(r.final_logits.size() == static_cast<size_t>(c.vocab));

    // Determinism: a second identical call (a fresh session, because the prompt
    // is not the previous call's tail) reproduces the same tokens bit for bit.
    req.token_callback = nullptr;
    auto r2 = model->Infer(req);
    REQUIRE(r2.ok);
    CHECK(r2.gen_tokens == r.gen_tokens);

    // Cooperative cancel: a flag already set stops the request before it can
    // publish a first decoded token.
    std::atomic<bool> abort{true};
    lsxcommon::ModelRequest cancelled;
    cancelled.input_ids = {7, 8, 9};
    cancelled.max_gen_tokens = 8;
    cancelled.ignore_eos = true;
    cancelled.abort_flag = &abort;
    std::atomic<int> emitted2{0};
    cancelled.token_callback = [&emitted2](const lsxcommon::TokenChunk &) {
        ++emitted2;
    };
    auto r3 = model->Infer(cancelled);
    INFO(r3.error_msg);
    CHECK(r3.num_tokens == 0);
    CHECK(emitted2.load() == 0);

    CHECK(model->ResidentWeightBytes() > 0);
    model->Unload();
}

TEST_CASE("ErgoModel refuses an unloadable tree instead of loading it partially",
          "[ergo-moe-model]")
{
    TempDir tmp("lsx_ergo_model_bad");
    {
        // A tree with an index but no weights: Load must fail cleanly (and must
        // not leave the instance in a half-loaded state).
        std::ofstream f(tmp.dir / "model.index.json");
        f << R"({"layout":2,"model_type":"ergo-1.0","num_layers":4,)"
          << R"("hidden_size":256,"vocab_size":128,"num_attention_heads":4,)"
          << R"("num_key_value_heads":1,"head_dim":64,"num_experts":8,)"
          << R"("num_experts_per_tok":2,"moe_intermediate_size":32,)"
          << R"("shared_intermediate_size":32,)"
          << R"("mlp_layer_types":["dense","sparse","sparse","sparse"],)"
          << R"("full_attention":[false,false,false,true]})";
    }
    auto model = MakeModel(tmp.dir.string());
    REQUIRE(model != nullptr);
    CHECK_FALSE(model->Load());
    CHECK(model->ResidentWeightBytes() == 0);
}

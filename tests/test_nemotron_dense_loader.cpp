#include <catch2/catch_all.hpp>

#include <lsxcommon/nemotron_dense_convert.h>
#include <lsxcommon/nemotron_dense_load.h>

#include "test_nemotron_dense_fixture.h"

#include <cuda_runtime.h>
#include <filesystem>

using namespace lsxcommon::nemotron_decision;

namespace {

std::filesystem::path BuildConvertedFixture()
{
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "nemotron_decision_loader_test";
    remove_all(tmp);
    create_directories(tmp);
    ndtest::WriteCheckpoint(tmp, TOKENIZER_TEST_DATA_DIR
                                     "/synthetic_nemotron_decision_tok.json");
    auto st = ConvertNemotronDecisionModel(tmp.string(), tmp.string());
    INFO("convert: " << st.ToString());
    REQUIRE(st.ok());
    return tmp;
}

} // namespace

TEST_CASE("nemotron decision loader uploads edges, norms and NVFP4 planes",
          "[nemotron][loader]")
{
    auto tmp = BuildConvertedFixture();
    const auto &c = ndtest::TestCfg();

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);

    NemotronDecisionPinnedWeights pw;
    std::string err;
    REQUIRE(LoadNemotronDecisionPinnedWeights(tmp.string(), pw, stream, &err));
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    CHECK(pw.layers.size() == static_cast<size_t>(c.num_layers));
    CHECK(pw.resident_bytes > 0);

    // FP16 edges + final norm.
    CHECK(pw.d_embed_f16 != nullptr);
    CHECK(pw.embed_rows == c.vocab_size);
    CHECK(pw.embed_cols == c.hidden_size);
    CHECK(pw.d_head_f16 != nullptr);
    CHECK(pw.head_rows == c.vocab_size);
    CHECK(pw.head_cols == c.hidden_size);
    CHECK(pw.d_final_norm != nullptr);
    CHECK(pw.final_norm_size == c.hidden_size);

    const int Q = ndtest::QSize();
    const int KV = ndtest::KvSize();
    for (int l = 0; l < c.num_layers; ++l) {
        const auto &lw = pw.layers[static_cast<size_t>(l)];
        INFO("layer " << l);
        CHECK(lw.loaded);
        CHECK(lw.d_input_norm != nullptr);
        CHECK(lw.d_post_norm != nullptr);
        CHECK(lw.norm_size == c.hidden_size);
        CHECK(lw.q.d_packed != nullptr);
        CHECK((lw.q.rows == Q && lw.q.cols == c.hidden_size));
        CHECK(lw.k.d_packed != nullptr);
        CHECK((lw.k.rows == KV && lw.k.cols == c.hidden_size));
        CHECK(lw.v.d_packed != nullptr);
        CHECK((lw.v.rows == KV && lw.v.cols == c.hidden_size));
        CHECK(lw.o.d_packed != nullptr);
        CHECK((lw.o.rows == c.hidden_size && lw.o.cols == Q));
        CHECK(lw.gate.d_packed != nullptr);
        CHECK((lw.gate.rows == c.intermediate_size &&
               lw.gate.cols == c.hidden_size));
        CHECK(lw.up.d_packed != nullptr);
        CHECK((lw.up.rows == c.intermediate_size &&
               lw.up.cols == c.hidden_size));
        CHECK(lw.down.d_packed != nullptr);
        CHECK((lw.down.rows == c.hidden_size &&
               lw.down.cols == c.intermediate_size));
    }

    pw.Free();
    CHECK(pw.layers.empty());
    CHECK(pw.d_embed_f16 == nullptr);
    CHECK(pw.d_head_f16 == nullptr);
    CHECK(pw.d_final_norm == nullptr);
    CHECK(pw.resident_bytes == 0);

    cudaStreamDestroy(stream);
    std::filesystem::remove_all(tmp);
}

TEST_CASE("nemotron decision loader refuses a tree without the global plane",
          "[nemotron][loader]")
{
    auto tmp = BuildConvertedFixture();
    std::filesystem::remove(tmp / "pinned" / "global.arrow");

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    NemotronDecisionPinnedWeights pw;
    std::string err;
    CHECK_FALSE(
        LoadNemotronDecisionPinnedWeights(tmp.string(), pw, stream, &err));
    CHECK(!err.empty());
    cudaStreamDestroy(stream);
    std::filesystem::remove_all(tmp);
}

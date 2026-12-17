#include <catch2/catch_all.hpp>

#include <lsxcommon/nemotron_dense_convert.h>
#include <lsxcommon/nemotron_dense_load.h>

#include "test_nemotron_dense_fixture.h"

#include <cuda_runtime.h>
#include <filesystem>

using namespace lsxcommon::nemotron_decision;

namespace {

std::filesystem::path BuildConvertedFixture(
    const std::string &tag = "",
    lsxcommon::CodecProfile profile = lsxcommon::CodecProfile::kNvFp4)
{
    using namespace std::filesystem;
    auto tmp = temp_directory_path() /
               ("nemotron_decision_loader_test" +
                (tag.empty() ? std::string() : "_" + tag));
    remove_all(tmp);
    create_directories(tmp);
    ndtest::WriteCheckpoint(tmp, TOKENIZER_TEST_DATA_DIR
                                     "/synthetic_nemotron_decision_tok.json");
    auto st = ConvertNemotronDecisionModel(tmp.string(), tmp.string(), profile);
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

TEST_CASE("nemotron decision loader uploads an int8-w8a16 tree",
          "[nemotron][loader]")
{
    auto tmp = BuildConvertedFixture("int8",
                                     lsxcommon::CodecProfile::kInt8W8A16);
    const auto &c = ndtest::TestCfg();

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);

    NemotronDecisionPinnedWeights pw;
    std::string err;
    REQUIRE(LoadNemotronDecisionPinnedWeights(tmp.string(), pw, stream, &err));
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    CHECK(pw.top.codec_profile == "int8-w8a16");
    CHECK(pw.layers.size() == static_cast<size_t>(c.num_layers));
    CHECK(pw.resident_bytes > 0);
    CHECK(pw.d_embed_f16 != nullptr);
    CHECK(pw.d_head_f16 != nullptr);
    CHECK(pw.d_final_norm != nullptr);

    const int Q = ndtest::QSize();
    const int KV = ndtest::KvSize();
    for (int l = 0; l < c.num_layers; ++l) {
        const auto &lw = pw.layers[static_cast<size_t>(l)];
        INFO("layer " << l);
        CHECK(lw.loaded);
        CHECK(lw.d_input_norm != nullptr);
        CHECK(lw.d_post_norm != nullptr);
        // int8 codes + scales uploaded; NVFP4 handles absent.
        for (const auto *w : {&lw.q, &lw.k, &lw.v, &lw.o, &lw.gate, &lw.up,
                              &lw.down})
            CHECK(w->d_packed == nullptr);
        REQUIRE(lw.q_dense.valid());
        REQUIRE(lw.k_dense.valid());
        REQUIRE(lw.v_dense.valid());
        REQUIRE(lw.o_dense.valid());
        REQUIRE(lw.gate_dense.valid());
        REQUIRE(lw.up_dense.valid());
        REQUIRE(lw.down_dense.valid());
        for (const auto *w : {&lw.q_dense, &lw.k_dense, &lw.v_dense,
                              &lw.o_dense, &lw.gate_dense, &lw.up_dense,
                              &lw.down_dense}) {
            CHECK(w->is_int8());
            CHECK(w->d_scale != nullptr);
        }
        CHECK((lw.q_dense.rows == Q && lw.q_dense.cols == c.hidden_size));
        CHECK((lw.k_dense.rows == KV && lw.k_dense.cols == c.hidden_size));
        CHECK((lw.v_dense.rows == KV && lw.v_dense.cols == c.hidden_size));
        CHECK((lw.o_dense.rows == c.hidden_size && lw.o_dense.cols == Q));
        CHECK((lw.gate_dense.rows == c.intermediate_size &&
               lw.gate_dense.cols == c.hidden_size));
        CHECK((lw.up_dense.rows == c.intermediate_size &&
               lw.up_dense.cols == c.hidden_size));
        CHECK((lw.down_dense.rows == c.hidden_size &&
               lw.down_dense.cols == c.intermediate_size));
    }

    pw.Free();
    CHECK(pw.layers.empty());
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

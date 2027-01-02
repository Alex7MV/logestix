#include <catch2/catch_all.hpp>

#include <lsxcommon/codec_profile.h>
#include <lsxcommon/nanbeige_dense_convert.h>
#include <lsxcommon/nanbeige_dense_load.h>
#include <lsxcommon/schema.h>

#include "test_nanbeige_dense_fixture.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <filesystem>
#include <utility>

using namespace lsxcommon::nanbeige;

namespace {

std::filesystem::path BuildConvertedFixture(const char *name)
{
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / name;
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    nbtest::WriteSyntheticCheckpoint(tmp);
    auto st = ConvertNanbeigeModel(tmp.string(), tmp.string(),
                                   lsxcommon::CodecProfile::kInt8W8A16);
    INFO(st.ToString());
    REQUIRE(st.ok());
    return tmp;
}

} // namespace

TEST_CASE("nanbeige topology parses the index", "[nanbeige][loader]")
{
    const auto tmp = BuildConvertedFixture("nanbeige_loader_topo_test");
    auto top = load_nanbeige_topology((tmp / "model.index.json").string());
    CHECK(top.error_msg.empty());
    CHECK(top.num_layers == 2);
    CHECK(top.num_loops == 2);
    CHECK(top.hidden_size == 64);
    CHECK(top.num_attention_heads == 6);
    CHECK(top.num_key_value_heads == 2);
    CHECK(top.head_dim == 16);
    CHECK(top.attention_scale > 0.0);
    CHECK(top.codec_profile == "int8-w8a16");
    std::filesystem::remove_all(tmp);
}

TEST_CASE("nanbeige pinned weights upload as FP16 edges/norms and INT8 planes",
          "[nanbeige][loader]")
{
    const auto tmp = BuildConvertedFixture("nanbeige_loader_test");
    const auto &c = nbtest::TestCfg();

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);

    NanbeigePinnedWeights pw;
    REQUIRE(LoadNanbeigePinnedWeights(tmp.string(), pw, stream));
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    CHECK(pw.layers.size() == static_cast<size_t>(c.num_layers));
    CHECK(pw.resident_bytes > 0);
    CHECK(pw.d_final_norm != nullptr);
    CHECK(pw.final_norm_size == c.hidden_size);
    CHECK(pw.d_embed_f16 != nullptr);
    CHECK(pw.d_head_f16 != nullptr);
    CHECK(pw.d_embed_f16 != pw.d_head_f16);
    CHECK(pw.embed_rows == c.vocab_size);
    CHECK(pw.embed_cols == c.hidden_size);
    CHECK(pw.head_rows == c.vocab_size);
    CHECK(pw.head_cols == c.hidden_size);

    for (int l = 0; l < c.num_layers; ++l) {
        const auto &lw = pw.layers[static_cast<size_t>(l)];
        INFO("layer " << l);
        CHECK(lw.loaded);
        CHECK(lw.d_input_norm != nullptr);
        CHECK(lw.d_post_norm != nullptr);
        CHECK(lw.norm_size == c.hidden_size);
        const std::pair<const lsxcommon::gemv::DenseWeight *,
                        std::pair<int, int>> planes[] = {
            {&lw.q, {nbtest::QSize(), c.hidden_size}},
            {&lw.k, {nbtest::KVSize(), c.hidden_size}},
            {&lw.v, {nbtest::KVSize(), c.hidden_size}},
            {&lw.o, {c.hidden_size, nbtest::QSize()}},
            {&lw.gate, {c.intermediate_size, c.hidden_size}},
            {&lw.up, {c.intermediate_size, c.hidden_size}},
            {&lw.down, {c.hidden_size, c.intermediate_size}},
        };
        for (const auto &p : planes) {
            CHECK(p.first->valid());
            CHECK(p.first->is_int8());
            CHECK(p.first->rows == p.second.first);
            CHECK(p.first->cols == p.second.second);
            CHECK(p.first->d_scale != nullptr);
        }
    }

    pw.Free();
    CHECK(pw.layers.empty());
    CHECK(pw.resident_bytes == 0);
    cudaStreamDestroy(stream);
    std::filesystem::remove_all(tmp);
}

TEST_CASE("nanbeige loader refuses an I8 plane with no scale companion",
          "[nanbeige][loader]")
{
    namespace fs = std::filesystem;
    const auto tmp = BuildConvertedFixture("nanbeige_loader_missing_scale_test");
    const fs::path layer0 = tmp / "pinned" / "layer_0.arrow";
    auto batch = lsxcommon::ReadRecordBatchFromFile(layer0);
    REQUIRE(batch.ok());
    auto recs = lsxcommon::PinnedSchema::UnpackBatch(*batch);
    REQUIRE(recs.ok());
    const auto before = recs->size();
    recs->erase(std::remove_if(recs->begin(), recs->end(),
                               [](const lsxcommon::TensorRecord &r) {
                                   return r.name ==
                                          "model.layers.0.self_attn.q_proj.weight.scale";
                               }),
                recs->end());
    REQUIRE(recs->size() + 1 == before);
    auto nb = lsxcommon::PinnedSchema::MakeBatch(*recs);
    REQUIRE(nb.ok());
    REQUIRE(lsxcommon::WriteRecordBatchToFile(*nb, layer0).ok());

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    NanbeigePinnedWeights pw;
    std::string error;
    CHECK_FALSE(LoadNanbeigePinnedWeights(tmp.string(), pw, stream, &error));
    CHECK_FALSE(error.empty());
    cudaStreamDestroy(stream);
    fs::remove_all(tmp);
}

#include <catch2/catch_all.hpp>

#include <lsxcommon/granite_dense_switch_convert.h>
#include <lsxcommon/granite_dense_switch_load.h>

#include "test_granite_switch_fixture.h"

#include <cuda_runtime.h>

#include <filesystem>

using namespace lsxcommon::granite_switch;

TEST_CASE("granite-switch loader uploads base and adapters",
          "[granite_switch][inference]")
{
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "granite_switch_load_test";
    remove_all(tmp);
    create_directories(tmp);

    gswtest::BuildConverted(tmp);
    copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
              tmp / "tokenizer.json");
    REQUIRE(ConvertGraniteSwitchModel(tmp.string(), tmp.string()).ok());

    GraniteSwitchPinnedWeights pw;
    REQUIRE(LoadGraniteSwitchPinnedWeights(tmp.string(), pw, 0));
    CHECK(pw.layers.size() == 2);
    CHECK(pw.embed.d_packed != nullptr);
    CHECK(pw.head.d_packed == pw.embed.d_packed);
    CHECK(pw.head.global_scale ==
          Catch::Approx(pw.embed.global_scale / 16.0f));
    CHECK(pw.head.view_only);

    CHECK(pw.layers[0].qkv.lora.size() == 2);
    CHECK(pw.layers[0].qkv.lora[0].size() == 3);
    CHECK(pw.layers[0].qkv.lora[0][0].rank == 4);
    CHECK(pw.layers[0].qkv.lora[1][0].rank == 8);
    CHECK(pw.layers[0].qkv.lora[1][0].d_A != nullptr);
    CHECK(pw.layers[0].qkv.lora[1][0].d_B != nullptr);

    // guardian-core targets attention only.
    CHECK(pw.layers[0].down.lora[0][0].d_A == nullptr);
    CHECK(pw.layers[0].gate_up.lora[0][0].d_A == nullptr);
    CHECK(pw.layers[0].down.lora[1][0].d_A != nullptr);
    CHECK(pw.layers[0].gate_up.lora[1][1].d_A != nullptr);

    CHECK(pw.layers[0].qkv.base.d_packed != nullptr);
    CHECK(pw.layers[0].gate_up.base.d_packed != nullptr);
    CHECK(pw.resident_bytes > 0);

    const std::uint64_t resident = pw.resident_bytes;
    pw.Free();
    CHECK(pw.embed.d_packed == nullptr);
    CHECK(pw.head.d_packed == nullptr);
    CHECK(pw.layers.empty());
    CHECK(pw.resident_bytes == 0);
    CHECK(resident > 0);

    remove_all(tmp);
}

TEST_CASE("granite-switch loader reads an int8-w8a16 tree",
          "[granite_switch][inference]")
{
    // The `int8-w8a16` tree holds I8 projections plus a f32 scale per output row
    // in the RAW batch and no `*_nvfp4.arrow` at all, so a loader that only knows
    // how to upload nibbles marks every layer incomplete while the weights are in
    // fact resident — the same defect class (A3.13) that once made a bf16 tree
    // load empty. What this case pins: the encoding the tree holds is the one the
    // handles carry, and the layer says it is loaded.
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "granite_switch_load_int8";
    remove_all(tmp);
    create_directories(tmp);

    gswtest::BuildConverted(tmp);
    copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
              tmp / "tokenizer.json");
    REQUIRE(ConvertGraniteSwitchModel(tmp.string(), tmp.string(),
                                      lsxcommon::CodecProfile::kInt8W8A16)
                .ok());

    GraniteSwitchPinnedWeights pw;
    REQUIRE(LoadGraniteSwitchPinnedWeights(tmp.string(), pw, 0));

    // The index says what it holds, so nothing has to be inferred from filenames.
    CHECK(pw.top.codec_profile == "int8-w8a16");
    CHECK(pw.top.residual == "none");

    for (size_t l = 0; l < pw.layers.size(); ++l) {
        INFO("layer " << l);
        const auto &lw = pw.layers[l];
        REQUIRE(lw.loaded);
        for (const auto *proj : {&lw.qkv, &lw.o, &lw.gate_up, &lw.down}) {
            // int8 codes + scales present, nibbles absent.
            CHECK(proj->base.d_packed == nullptr);
            CHECK(proj->base.d_scales == nullptr);
            REQUIRE(proj->dense.valid());
            CHECK(proj->dense.is_int8());
            CHECK(proj->dense.d_scale != nullptr);
            CHECK(proj->dense.rows > 0);
            CHECK(proj->dense.cols > 0);
            // No residual plane on an int8 tree, and the accumulator pass must
            // therefore be skipped rather than run against a null plane.
            CHECK(proj->res.d_packed == nullptr);
        }
    }

    // The tied embedding is a BF16 dense table and the head is a non-owning view
    // of it. The logits scaling cannot be folded into a `global_scale` here — an
    // int8/bf16 tree has none — so it is applied to the logits row instead.
    REQUIRE(pw.head_dense.valid());
    CHECK(pw.head_dense.dtype == lsxcommon::gemv::LxDtype::kBF16);
    CHECK(pw.head_dense.d_data == pw.embed_dense.d_data);
    CHECK(pw.head_dense.rows == gswtest::Cfg().vocab_size);
    CHECK(pw.head_dense.cols == gswtest::Cfg().hidden_size);
    CHECK(pw.embed.d_packed == nullptr);

    CHECK(pw.resident_bytes > 0);
    // Every projection is one byte per weight instead of two: the whole point of
    // the profile. The synthetic tree's weights are tiny, so assert the SHAPE of
    // the saving (int8 codes + 4 B/row) rather than a fixed total.
    const std::uint64_t one_layer_bf16 =
        (static_cast<std::uint64_t>(gswtest::QOut() + 2 * gswtest::KVOut()) +
         gswtest::QOut() + 2ull * gswtest::Cfg().intermediate_size +
         gswtest::Cfg().intermediate_size) *
        gswtest::Cfg().hidden_size * 2;
    CHECK(pw.resident_bytes < one_layer_bf16 * pw.layers.size());

    pw.Free();
    CHECK(pw.layers.empty());
    CHECK(pw.resident_bytes == 0);

    remove_all(tmp);
}

TEST_CASE("granite-switch loader still reads a legacy nvfp4 tree",
          "[granite_switch][inference]")
{
    // The profile branch must not move the historical one: every artifact and gate
    // this family measured before the flag existed was written that way.
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "granite_switch_load_nvfp4";
    remove_all(tmp);
    create_directories(tmp);
    gswtest::BuildConverted(tmp);
    copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
              tmp / "tokenizer.json");
    REQUIRE(ConvertGraniteSwitchModel(tmp.string(), tmp.string()).ok());

    GraniteSwitchPinnedWeights pw;
    REQUIRE(LoadGraniteSwitchPinnedWeights(tmp.string(), pw, 0));
    CHECK(pw.top.codec_profile == "nvfp4");
    CHECK(pw.top.residual == "attn");
    REQUIRE(pw.embed.d_packed != nullptr);
    for (size_t l = 0; l < pw.layers.size(); ++l) {
        INFO("layer " << l);
        const auto &lw = pw.layers[l];
        REQUIRE(lw.loaded);
        CHECK(lw.qkv.base.d_packed != nullptr);
        CHECK_FALSE(lw.qkv.dense.valid());
        // The measured placement puts the residual on the attention projections.
        CHECK(lw.qkv.res.d_packed != nullptr);
        CHECK(lw.o.res.d_packed != nullptr);
        CHECK(lw.gate_up.res.d_packed == nullptr);
        CHECK(lw.down.res.d_packed == nullptr);
    }
    pw.Free();
    remove_all(tmp);
}

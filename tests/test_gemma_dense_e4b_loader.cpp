// medgemma-2-E4B-it (Gemma-4 "E4B" dense variant) loader test: the Per-Layer
// Embedding planes, the KV-shared layers' absent attention projections, the
// per-layer KV cache geometry of a shared tree, and Free() releasing everything.
// Synthetic converted fixture only — the real vault belongs to the
// selfcheck/perf suites.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <filesystem>

#include "test_gemma_dense_e4b_fixture.h"

#include "lsxcommon/gemma_dense_convert.h"
#include "lsxcommon/gemma_dense_load.h"

namespace {

std::filesystem::path MakeConvertedSynthetic(bool residual_plane = false)
{
    namespace fs = std::filesystem;
    auto tmp = fs::temp_directory_path() / "gemma4e4b_loader_test";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    synthtest::WriteSafetensors(
        tmp, "model.safetensors",
        gemma_e4b_test::BuildSyntheticGemmaE4BModel());
    gemma_e4b_test::WriteConfig(tmp);
    fs::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json",
                  tmp / "tokenizer.json");
    auto out = tmp / "out";
    const auto st = lsxcommon::gemma_dense::ConvertGemmaDenseModel(
        tmp.string(), out.string(),
        lsxcommon::gemma_dense::GemmaDenseConvertOptions{
            .residual_plane = residual_plane});
    REQUIRE(st.ok());
    return out;
}

} // namespace

TEST_CASE("e4b loader: the PLE planes are uploaded from their own records",
          "[gemma_e4b][loader]")
{
    const auto out = MakeConvertedSynthetic();
    lsxcommon::gemma_dense::GemmaDensePinnedWeights pw;
    REQUIRE(lsxcommon::gemma_dense::LoadGemmaDensePinnedWeights(
                out.string(), pw, nullptr) == cudaSuccess);

    const auto &top = pw.top;
    CHECK(top.HasPle());
    CHECK(pw.has_ple);

    // The packed table is [vocab_ple, layers*ple] — a SECOND embedding, not the
    // tied head. Rows/cols swapped here is the failure that makes the PLE
    // signal silently read the wrong token.
    REQUIRE(pw.ple.embed.d_packed != nullptr);
    CHECK(pw.ple.embed.rows == top.vocab_size_per_layer_input);
    CHECK(pw.ple.embed.cols ==
          top.num_layers * top.hidden_size_per_layer_input);
    // The context projection is [layers*ple, hidden]: it consumes the MAIN
    // hidden state (2560 wide in the checkpoint), so its cols must be the
    // hidden size and never the PLE width.
    REQUIRE(pw.ple.model_proj.d_packed != nullptr);
    CHECK(pw.ple.model_proj.rows ==
          top.num_layers * top.hidden_size_per_layer_input);
    CHECK(pw.ple.model_proj.cols == top.hidden_size);
    CHECK(pw.ple.d_proj_norm != nullptr);

    // The three scales PLE needs, and the reason each is its own field:
    // bf16(sqrt(256)) == 16 exactly, while the main table's scale is 50.5 at
    // the real width. Sharing one constant is a silent 3x on the PLE signal.
    CHECK(pw.ple_embed_scale ==
          lsxcommon::gemma_dense::GemmaDenseEmbedScale(
              top.hidden_size_per_layer_input));
    // ... and it is NOT the main table's: bf16(sqrt(8)) = 2.828125 here while
    // bf16(sqrt(64)) = 8.0. One shared constant is a silent 3x on the signal.
    CHECK(pw.ple_embed_scale == 2.828125f);
    CHECK(pw.ple_embed_scale != pw.embed_scale);
    CHECK(pw.ple_context_scale ==
          Catch::Approx(1.0f / std::sqrt(static_cast<float>(top.hidden_size)))
              .epsilon(1e-6));
    CHECK(pw.ple_combine_scale ==
          Catch::Approx(0.70710678118654752f).epsilon(1e-6));
    // The main embedding keeps its OWN scale.
    CHECK(pw.embed_scale ==
          lsxcommon::gemma_dense::GemmaDenseEmbedScale(top.hidden_size));

    // Every layer carries the PLE triple, shared layers included.
    for (size_t l = 0; l < pw.layers.size(); ++l) {
        INFO("layer " << l);
        CHECK(pw.layers[l].ple_gate.d_packed != nullptr);
        CHECK(pw.layers[l].ple_gate.rows == top.hidden_size_per_layer_input);
        CHECK(pw.layers[l].ple_gate.cols == top.hidden_size);
        CHECK(pw.layers[l].ple_proj.d_packed != nullptr);
        CHECK(pw.layers[l].ple_proj.rows == top.hidden_size);
        CHECK(pw.layers[l].ple_proj.cols == top.hidden_size_per_layer_input);
        CHECK(pw.layers[l].d_ple_post_norm != nullptr);
    }

    pw.Free();
    CHECK(pw.ple.embed.d_packed == nullptr);
    CHECK(pw.ple.model_proj.d_packed == nullptr);
    CHECK(pw.ple.d_proj_norm == nullptr);
    for (const auto &lw : pw.layers) {
        CHECK(lw.ple_gate.d_packed == nullptr);
        CHECK(lw.ple_proj.d_packed == nullptr);
        CHECK(lw.d_ple_post_norm == nullptr);
        CHECK(lw.ple_gate_res.d_packed == nullptr);
        CHECK(lw.ple_proj_res.d_packed == nullptr);
    }
    CHECK(pw.layers.empty());
}

TEST_CASE("e4b loader: a KV-shared layer has no k/v projection at all",
          "[gemma_e4b][loader]")
{
    const auto out = MakeConvertedSynthetic();
    lsxcommon::gemma_dense::GemmaDensePinnedWeights pw;
    REQUIRE(lsxcommon::gemma_dense::LoadGemmaDensePinnedWeights(
                out.string(), pw, nullptr) == cudaSuccess);

    const auto &top = pw.top;
    const int first_shared = top.FirstKvSharedLayer();
    REQUIRE(first_shared > 0);

    for (int l = 0; l < top.num_layers; ++l) {
        INFO("layer " << l);
        const auto &lw = pw.layers[static_cast<size_t>(l)];
        // Every layer — shared or not — owns its own query / output path.
        CHECK(lw.attn_q.d_packed != nullptr);
        CHECK(lw.attn_o.d_packed != nullptr);
        CHECK(lw.d_q_norm != nullptr);
        if (top.IsKvShared(l)) {
            // Transported K/V: nothing to project, nothing to norm, and V is
            // NOT tied to K either (this checkpoint sets k_eq_v false).
            CHECK(lw.attn_k.d_packed == nullptr);
            CHECK(lw.attn_v.d_packed == nullptr);
            CHECK(lw.d_k_norm == nullptr);
            CHECK_FALSE(lw.HasV());
        } else {
            CHECK(lw.attn_k.d_packed != nullptr);
            CHECK(lw.d_k_norm != nullptr);
            // attention_k_eq_v == false: even the full-attention layers ship
            // their own v_proj (the 31B's "V is raw K" branch must not fire).
            CHECK(lw.HasV());
        }
    }

    pw.Free();
}

TEST_CASE("e4b loader: the KV cache skips shared layers and keeps their geometry",
          "[gemma_e4b][loader]")
{
    const auto out = MakeConvertedSynthetic();
    lsxcommon::gemma_dense::GemmaDensePinnedWeights pw;
    REQUIRE(lsxcommon::gemma_dense::LoadGemmaDensePinnedWeights(
                out.string(), pw, nullptr) == cudaSuccess);

    lsxcommon::gemma_dense::GemmaDenseKvCache kv;
    REQUIRE(kv.Allocate(pw, 32) == cudaSuccess);
    REQUIRE(kv.dk.size() == static_cast<size_t>(pw.top.num_layers));

    for (int l = 0; l < pw.top.num_layers; ++l) {
        INFO("layer " << l);
        const auto &geo = kv.geo[static_cast<size_t>(l)];
        // Geometry is reported for EVERY layer (the runtime needs it to size
        // the attention span), but only producers own storage.
        CHECK(geo.kv_heads == pw.top.KvHeads(l));
        CHECK(geo.head_dim == pw.top.HeadDim(l));
        if (pw.top.IsKvShared(l)) {
            CHECK(kv.dk[static_cast<size_t>(l)] == nullptr);
            CHECK(kv.dv[static_cast<size_t>(l)] == nullptr);
        } else {
            CHECK(kv.dk[static_cast<size_t>(l)] != nullptr);
            CHECK(kv.dv[static_cast<size_t>(l)] != nullptr);
        }
    }
    // The shared layers MOVE the byte count the wrong way if they are
    // allocated anyway: 18 of 42 layers at the real geometry.
    CHECK(kv.cache_bytes > 0);

    kv.Free();
    pw.Free();
}

TEST_CASE("e4b loader: residual planes reach the PLE projections too",
          "[gemma_e4b][loader]")
{
    const auto out = MakeConvertedSynthetic(/*residual_plane=*/true);
    lsxcommon::gemma_dense::GemmaDensePinnedWeights pw;
    REQUIRE(lsxcommon::gemma_dense::LoadGemmaDensePinnedWeights(
                out.string(), pw, nullptr) == cudaSuccess);
    for (const auto &lw : pw.layers) {
        CHECK(lw.ple_gate_res.d_packed != nullptr);
        CHECK(lw.ple_proj_res.d_packed != nullptr);
        // Shape contract of the second plane: identical to its base.
        CHECK(lw.ple_gate_res.rows == lw.ple_gate.rows);
        CHECK(lw.ple_gate_res.cols == lw.ple_gate.cols);
    }
    pw.Free();

    // A 4-bit-only tree leaves every PLE plane null and still loads.
    const auto out4 = MakeConvertedSynthetic(/*residual_plane=*/false);
    lsxcommon::gemma_dense::GemmaDensePinnedWeights pw4;
    REQUIRE(lsxcommon::gemma_dense::LoadGemmaDensePinnedWeights(
                out4.string(), pw4, nullptr) == cudaSuccess);
    for (const auto &lw : pw4.layers) {
        CHECK(lw.ple_gate.d_packed != nullptr);
        CHECK(lw.ple_gate_res.d_packed == nullptr);
        CHECK(lw.ple_proj_res.d_packed == nullptr);
    }
    pw4.Free();
}

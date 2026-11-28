// Mellum2 passport + device math (Model Ingestion Protocol stages 0/5).
//
// The passport asserts the frozen geometry of
// JetBrains/Mellum2-12B-A2.5B-Thinking; the device math asserts the TWO RoPE
// tables the config demands (plain theta=500000 on the 21 sliding layers, YaRN
// with attention_factor on the 7 full layers) and the inclusive sliding window.
//
// Every numeric expectation is the value transformers itself computes
// (modeling_rope_utils._compute_yarn_parameters) for this checkpoint's
// rope_parameters block, printed once and frozen here.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

#include "lsxcommon/mellum_moe_device_math.h"
#include <lsxcommon/mellum_moe_constants.h>

using namespace lsxcommon::mellum;
namespace frozen = lsxcommon::mellum::frozen;

TEST_CASE("mellum passport pins the checkpoint geometry", "[mellum][kernels]")
{
    CHECK(frozen::kHidden == 2304);
    CHECK(frozen::kLayers == 28);
    CHECK(frozen::kHeads == 32);
    CHECK(frozen::kKvHeads == 4);
    CHECK(frozen::kHeadDim == 128);
    CHECK(frozen::kVocab == 98304);
    CHECK(frozen::kNumExperts == 64);
    CHECK(frozen::kTopK == 8);
    CHECK(frozen::kMoeIntermediate == 896);
    CHECK(frozen::kWindow == 1024);
    CHECK(frozen::kNumFullAttnLayers == 7);

    for (int l : {3, 7, 11, 15, 19, 23, 27}) CHECK(frozen::IsFullAttn(l));
    for (int l : {0, 1, 2, 4, 5, 6, 26}) CHECK_FALSE(frozen::IsFullAttn(l));

    CHECK(frozen::kEosId == 28);
    CHECK(frozen::kPadId == 0);
    // The reference tokenizer prepends NO bos (add_special_tokens=True on
    // "Hello" is [7995]); the chat frame spells <|im_start|> itself.
    CHECK(frozen::kBosId == -1);
    CHECK(frozen::kImStartId == 27);
    CHECK(frozen::kImEndId == 28);
    CHECK(frozen::kThinkBeginId == 23);
    CHECK(frozen::kToolCallBeginId == 29);
    CHECK(frozen::kToolResponseBeginId == 31);
    CHECK(frozen::kAttnScale == Catch::Approx(0.08838834764831845));
}

TEST_CASE("mellum sliding window includes the current token",
          "[mellum][kernels]")
{
    // HF create_sliding_window_causal_mask gives query at `pos` the keys
    // [pos+1-window, pos] — 1024 keys including the query's own.
    CHECK(WindowStart(0, 1024) == 0);
    CHECK(WindowStart(1, 1024) == 0);
    CHECK(WindowStart(1023, 1024) == 0);
    CHECK(WindowStart(1024, 1024) == 1);
    CHECK(WindowStart(1025, 1024) == 2);
    CHECK(WindowStart(5000, 1024) == 3977);
    // window 0 = full attention (the full_attention layers).
    CHECK(WindowStart(0, 0) == 0);
    CHECK(WindowStart(5000, 0) == 0);
}

TEST_CASE("mellum sliding rope table is plain theta=500000",
          "[mellum][kernels]")
{
    const MellumRopeParams p = SlidingRopeParams();
    CHECK(p.yarn == false);
    CHECK(p.theta == Catch::Approx(500000.0));
    CHECK(p.rotary_dim == 128);
    CHECK(p.attention_factor == Catch::Approx(1.0));
    // 1 / 500000^(2i/128)
    CHECK(MellumInvFreq(0, p) == Catch::Approx(1.0).epsilon(1e-7));
    CHECK(MellumInvFreq(1, p) ==
          Catch::Approx(0.8146172165870667).epsilon(1e-6));
    CHECK(MellumInvFreq(63, p) ==
          Catch::Approx(2.4551407022954663e-06).epsilon(1e-6));
}

TEST_CASE("mellum full rope table is YaRN with the config's attention factor",
          "[mellum][kernels]")
{
    const MellumRopeParams p = FullRopeParams();
    CHECK(p.yarn == true);
    CHECK(p.factor == Catch::Approx(16.0));
    CHECK(p.original_max_position_embeddings == 8192);
    CHECK(p.beta_fast == Catch::Approx(32.0));
    CHECK(p.beta_slow == Catch::Approx(1.0));
    CHECK(p.attention_factor == Catch::Approx(1.2772588722239782));
    CHECK(p.rotary_dim == 128);

    int low = -1, high = -1;
    MellumYarnBounds(p, &low, &high);
    CHECK(low == 18);
    CHECK(high == 35);

    // i <= 18 extrapolates (identical to plain RoPE), i >= 35 interpolates
    // (plain / factor), 19..34 blend linearly.
    CHECK(MellumInvFreq(0, p) == Catch::Approx(1.0).epsilon(1e-6));
    CHECK(MellumInvFreq(18, p) ==
          Catch::Approx(0.02495540864765644).epsilon(1e-6));
    CHECK(MellumInvFreq(19, p) ==
          Catch::Approx(0.019208014011383057).epsilon(1e-5));
    CHECK(MellumInvFreq(27, p) ==
          Catch::Approx(0.0019856314174830914).epsilon(1e-5));
    CHECK(MellumInvFreq(34, p) ==
          Catch::Approx(0.00011040868412237614).epsilon(1e-5));
    CHECK(MellumInvFreq(35, p) ==
          Catch::Approx(4.778106085723266e-05).epsilon(1e-5));
    CHECK(MellumInvFreq(63, p) ==
          Catch::Approx(1.5344629389346665e-07).epsilon(1e-5));
    // The pure-interpolation tail is exactly plain/factor.
    CHECK(MellumInvFreq(36, p) == Catch::Approx(0.0006227724370546639 / 16.0)
                                      .epsilon(1e-5));
}

TEST_CASE("mellum rope table scales cos AND sin by attention_factor",
          "[mellum][kernels]")
{
    const int positions = 5;
    std::vector<float> cos(static_cast<size_t>(positions) * 128);
    std::vector<float> sin(cos.size());
    BuildMellumRopeTable(FullRopeParams(), positions, cos.data(), sin.data());

    for (int pos = 0; pos < positions; ++pos) {
        for (int i = 0; i < 64; ++i) {
            const double w = MellumInvFreq(i, FullRopeParams()) * pos;
            const double ref_cos = std::cos(w) * 1.2772588722239782;
            const double ref_sin = std::sin(w) * 1.2772588722239782;
            // rotate-half pairing: dim i and dim i+64 share one frequency.
            CHECK(cos[static_cast<size_t>(pos) * 128 + i] ==
                  Catch::Approx(ref_cos).margin(2e-4));
            CHECK(cos[static_cast<size_t>(pos) * 128 + i + 64] ==
                  Catch::Approx(ref_cos).margin(2e-4));
            CHECK(sin[static_cast<size_t>(pos) * 128 + i] ==
                  Catch::Approx(ref_sin).margin(2e-4));
        }
    }

    // pos 0 is (factor, 0) — the check that catches a table built without the
    // scaling (which would be (1, 0)).
    CHECK(cos[0] == Catch::Approx(1.2772588722239782).margin(2e-5));
    CHECK(sin[0] == Catch::Approx(0.0).margin(2e-5));

    // And the sliding table is UNSCALED at the same position.
    std::vector<float> scos(cos.size()), ssin(cos.size());
    BuildMellumRopeTable(SlidingRopeParams(), positions, scos.data(), ssin.data());
    CHECK(scos[0] == Catch::Approx(1.0).margin(2e-5));
}

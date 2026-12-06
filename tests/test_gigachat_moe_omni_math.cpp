// TDD — GigaChat3.5-Omni YaRN wiring (Model Ingestion Protocol stage 5/6,
// "kernels" stage). Host-only: it builds the SAME rope tables the decode pipeline
// builds and checks them against the formula the checkpoint was trained with.
//
// The failure this pins is silent: the omni text tower trained at a 4x YaRN factor
// while its Reasoning sibling trained at 8x. GcPipelineDims' defaults are the
// sibling's, so a model that forgets to set them builds tables that are wrong for
// every position beyond the trained window — and nothing errors.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "gigachat_moe_omni_constants.h"
#include "lsxcommon/gigachat_moe_inference_pipeline.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace frozen = lsxcommon::gigachat_omni::frozen;
using lsxcommon::gigachat::GcBuildYarnTables;
using lsxcommon::gigachat::GcYarnParams;

namespace {

// The reference: transformers' YaRN frequency schedule, spelled out here so the
// expectation does not come from the code under test.
double RefFreq(int j, int rope_dim, double theta, double factor, double orig,
               double beta_fast, double beta_slow, double &smooth_out)
{
    const double base_freq =
        1.0 / std::pow(theta, static_cast<double>(2 * j) / rope_dim);
    const double ln_base = std::log(theta);
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    auto corrected = [&](double rotations) {
        return rope_dim * std::log(orig / (rotations * kTwoPi)) /
               (2.0 * ln_base);
    };
    const int low = std::max(
        static_cast<int>(std::floor(corrected(beta_fast))), 0);
    const int high = std::min(
        static_cast<int>(std::ceil(corrected(beta_slow))), rope_dim - 1);
    const double span = std::max(high - low, 1);
    const double ramp = std::clamp((j - low) / span, 0.0, 1.0);
    const double smooth = 1.0 - ramp;
    smooth_out = smooth;
    return base_freq / factor * (1.0 - smooth) + base_freq * smooth;
}

} // namespace

TEST_CASE("omni passport pins the 4x yarn factor", "[gigachat][fast]")
{
    CHECK(frozen::kYarnFactor == 4.0);
    CHECK(frozen::kYarnOrig == 32768.0);
    CHECK(frozen::kMaxPosition == 131072);

    // transformers' yarn_get_mscale: 0.1 * ln(factor) + 1, squared into the
    // attention scale mscale^2 / sqrt(head_dim).
    const double mscale4 = 0.1 * std::log(4.0) + 1.0;
    const double mscale8 = 0.1 * std::log(8.0) + 1.0;
    CHECK(mscale4 == Catch::Approx(1.138629).margin(1e-5));
    const double scale4 = std::pow(192.0, -0.5) * mscale4 * mscale4;
    const double scale8 = std::pow(192.0, -0.5) * mscale8 * mscale8;
    CHECK(scale4 == Catch::Approx(0.0935652).margin(1e-5));
    // The sibling's value, which must NOT be what this model uses.
    CHECK(scale8 == Catch::Approx(0.1053036).margin(1e-5));
    CHECK(std::abs(scale4 - scale8) > 1e-3);
}

TEST_CASE("the 4x schedule builds tables the sibling's 8x cannot",
          "[gigachat][fast]")
{
    // The pipeline's own table builder, fed the PASSPORT's values. The model's
    // wiring (its dims carrying these values rather than the family defaults) is
    // pinned by test_gigachat_moe_omni_model, where the dims are read after Load.
    GcYarnParams omni;
    omni.theta = frozen::kRopeTheta;
    omni.factor = frozen::kYarnFactor;
    omni.orig = frozen::kYarnOrig;
    omni.beta_fast = frozen::kYarnBetaFast;
    omni.beta_slow = frozen::kYarnBetaSlow;

    GcYarnParams sibling = omni;
    sibling.factor = 8.0;   // the Reasoning checkpoint's schedule

    constexpr int kCapacity = 64;
    constexpr int kRopeDim = 64;   // qk_rope_head_dim
    std::vector<float> c4, s4, c8, s8;
    REQUIRE(GcBuildYarnTables(omni, kCapacity, kRopeDim, c4, s4));
    REQUIRE(GcBuildYarnTables(sibling, kCapacity, kRopeDim, c8, s8));

    // Position 0 is identical (cos 1, sin 0) — that is why a fixture that only
    // decodes position 0 cannot see this defect.
    CHECK(c4[0] == Catch::Approx(1.0f));
    CHECK(s4[0] == Catch::Approx(0.0f).margin(1e-7));

    // Beyond the interpolated band the two schedules differ, and the 4x table must
    // match the reference formula at 4x.
    const int half = kRopeDim / 2;
    const int pos = 40;
    bool differs = false;
    for (int j = 0; j < half; ++j)
    {
        double smooth = 0.0;
        const double f = RefFreq(j, kRopeDim, frozen::kRopeTheta,
                                 frozen::kYarnFactor, frozen::kYarnOrig,
                                 frozen::kYarnBetaFast, frozen::kYarnBetaSlow,
                                 smooth);
        const double angle = static_cast<double>(pos) * f;
        const float got = c4[static_cast<std::size_t>(pos) * half + j];
        CHECK(got == Catch::Approx(static_cast<float>(std::cos(angle)))
                         .margin(1e-5));
        if (std::abs(c4[static_cast<std::size_t>(pos) * half + j] -
                     c8[static_cast<std::size_t>(pos) * half + j]) > 1e-6f)
            differs = true;
    }
    CHECK(differs);
}

TEST_CASE("omni passport keeps the sibling geometry restated",
          "[gigachat][fast]")
{
    CHECK(frozen::kHidden == 7168);
    CHECK(frozen::kLayers == 40);
    CHECK(frozen::kQkHeadDim == 192);
    CHECK(frozen::kLinearQkvzDim == 24576);
    CHECK(frozen::kNumFullAttn == 10);
    CHECK(frozen::kTopK == 8);
    CHECK(frozen::kNumRouted == 256);
    CHECK(frozen::kThinkId == 128014);
    CHECK(frozen::kThinkEndId == 128015);
    CHECK(frozen::kBosId == 1);
    CHECK(frozen::kEosId == 2);
}

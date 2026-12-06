// TDD — GigaChat3.5-Omni loader-stage passport (Model Ingestion Protocol
// stages 3/6). Host-only: no CUDA, no weights.
//
// The Omni member's geometry is the GigaChat3.5 text tower's, with two values that
// are NOT the sibling's and that fail silently if inherited: the 4x YaRN factor
// (the Reasoning checkpoint trained at 8x) and the 131072 position ceiling. The
// gate exists so a reasoning index cannot be loaded by the omni model — a wrong
// rope factor does not error, it produces confident garbage.
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>

#include "lsxcommon/gigachat_moe_omni_load.h"
#include "lsxcommon/index_layout.h"

#include "gigachat_moe_omni_constants.h"

using lsxcommon::gigachat::GigaChatIndex;
namespace omni = lsxcommon::gigachat_omni;
namespace frozen = lsxcommon::gigachat_omni::frozen;

namespace {

// This suite validates the REAL passport, so the synthetic escape hatch is forced
// off whatever the surrounding ctest environment says (the row's `load` stage sets
// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1 for the fixture tests).
void DisableSyntheticGeometry()
{
#ifdef _WIN32
    _putenv_s("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "0");
#else
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "0", 1);
#endif
}

// The Omni text tower's passport, as model.index.json reports it.
GigaChatIndex OmniIndex()
{
    GigaChatIndex idx;
    idx.layout = lsxcommon::kIndexLayout;
    idx.model = "GigaChat3.5-Omni-432B-A28B";
    idx.num_layers = 40;
    idx.hidden_size = 7168;
    idx.vocab_size = 128256;
    idx.num_attention_heads = 64;
    idx.num_key_value_heads = 64;
    idx.num_experts = 256;
    idx.num_experts_per_tok = 8;
    idx.moe_intermediate_size = 2048;
    idx.first_k_dense_replace = 3;
    idx.rms_norm_eps = 1e-6;
    idx.router_scaling_factor = 2.5;
    idx.swiglu_limit = 10.0;
    idx.bos_token_id = 1;
    idx.eos_token_id = 2;
    idx.pad_token_id = 2;
    idx.yarn_factor = 4.0;
    idx.full_attention_layers = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
    return idx;
}

} // namespace

TEST_CASE("omni geometry validator accepts the omni index", "[gigachat][load]")
{
    DisableSyntheticGeometry();
    const auto idx = OmniIndex();
    std::string err;
    CHECK(omni::ValidateOmniGeometryAgainst(idx, err));
    CHECK(err.empty());
}

TEST_CASE("omni geometry validator refuses the reasoning yarn factor",
          "[gigachat][load]")
{
    DisableSyntheticGeometry();
    auto idx = OmniIndex();
    idx.yarn_factor = 8.0;   // the sibling's factor
    std::string err;
    CHECK_FALSE(omni::ValidateOmniGeometryAgainst(idx, err));
    CHECK(err.find("yarn") != std::string::npos);
}

TEST_CASE("omni geometry validator refuses a missing yarn factor",
          "[gigachat][load]")
{
    DisableSyntheticGeometry();
    // A pre-spec index (or a Reasoning tree) carries no yarn_factor at all.
    auto idx = OmniIndex();
    idx.yarn_factor = 0.0;
    std::string err;
    CHECK_FALSE(omni::ValidateOmniGeometryAgainst(idx, err));
    CHECK(err.find("yarn") != std::string::npos);
}

TEST_CASE("omni geometry validator refuses a wrong frozen field",
          "[gigachat][load]")
{
    DisableSyntheticGeometry();
    for (int which = 0; which < 6; ++which)
    {
        auto idx = OmniIndex();
        switch (which)
        {
        case 0: idx.num_layers = 39; break;
        case 1: idx.hidden_size = 4096; break;
        case 2: idx.num_experts = 128; break;
        case 3: idx.num_experts_per_tok = 4; break;
        case 4: idx.vocab_size = 154880; break;
        case 5: idx.first_k_dense_replace = 0; break;
        }
        std::string err;
        CAPTURE(which);
        CHECK_FALSE(omni::ValidateOmniGeometryAgainst(idx, err));
        CHECK_FALSE(err.empty());
    }
}

TEST_CASE("omni passport pins the omni-only values", "[gigachat][load]")
{
    CHECK(std::string(frozen::kType) == "gigachat3.5-432b-a28b-omni");
    CHECK(frozen::kYarnFactor == 4.0);
    CHECK(frozen::kYarnOrig == 32768.0);
    CHECK(frozen::kMaxPosition == 131072);
    // Special markers the sibling leaves non-special.
    CHECK(frozen::kThinkId == 128014);
    CHECK(frozen::kThinkEndId == 128015);
    // The geometry it shares with the sibling, restated so a copy-paste slip in
    // the passport is a compile error rather than a decode defect.
    CHECK(frozen::kHidden == 7168);
    CHECK(frozen::kLayers == 40);
    CHECK(frozen::kNumRouted == 256);
    CHECK(frozen::kTopK == 8);
    CHECK(frozen::kQkHeadDim == 192);
    CHECK(frozen::kLinearQkvzDim == 24576);
    CHECK(frozen::kNumFullAttn == 10);
}

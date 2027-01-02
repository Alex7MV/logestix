#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/nanbeige_dense_constants.h"

using namespace lsxcommon::nanbeige::frozen;

TEST_CASE("nanbeige frozen passport is locked", "[nanbeige][constants]")
{
    STATIC_REQUIRE(kHiddenSize == 3072);
    STATIC_REQUIRE(kNumLayers == 22);
    STATIC_REQUIRE(kNumLoops == 2);
    STATIC_REQUIRE(kKvSlots == 44);
    STATIC_REQUIRE(kNumHeads == 48);
    STATIC_REQUIRE(kNumKVHeads == 8);
    STATIC_REQUIRE(kHeadDim == 128);
    STATIC_REQUIRE(kQSize == 6144);
    STATIC_REQUIRE(kKvSize == 1024);
    STATIC_REQUIRE(kIntermediateSize == 10752);
    STATIC_REQUIRE(kVocabSize == 166144);
    STATIC_REQUIRE(kBosId == 166100);
    STATIC_REQUIRE(kEosId == 166101);
    STATIC_REQUIRE(kPadId == 0);
    STATIC_REQUIRE(kMaxPositionEmbeddings == 524288);
    STATIC_REQUIRE(!kSkipLoopFinalNorm);
    CHECK(kVerificationKind == lsxcommon::VerificationKind::kGenerativeLlm);
    CHECK(kRopeTheta == 120000000.0);
    CHECK(kAttentionScale > 0.088f);
    CHECK(kAttentionScale < 0.089f);
}

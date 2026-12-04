// Qwen4-35B-A3B passport + model-surface tests. Host-only: the passport cases
// need no weights and no GPU, which is what makes them runnable on every host
// the tree builds on.
#include <catch2/catch_test_macros.hpp>

#include "qwen_moe_v4_constants.h"

namespace F = lsxcommon::qwen_moe_v4::frozen;

TEST_CASE("qwen4 passport pins the checkpoint geometry", "[qwen-v4][independence]")
{
    STATIC_REQUIRE(F::kHidden == 2048);
    STATIC_REQUIRE(F::kLayers == 40);
    STATIC_REQUIRE(F::kFullAttnInterval == 4);
    STATIC_REQUIRE(F::kHeads == 16);
    STATIC_REQUIRE(F::kKVHeads == 2);
    STATIC_REQUIRE(F::kHeadDim == 256);
    STATIC_REQUIRE(F::kRotaryDim == 64);
    STATIC_REQUIRE(F::kLinearNumKeyHeads == 16);
    STATIC_REQUIRE(F::kLinearNumValueHeads == 32);
    STATIC_REQUIRE(F::kLinearKeyHeadDim == 128);
    STATIC_REQUIRE(F::kLinearValueHeadDim == 128);
    STATIC_REQUIRE(F::kIndexerNHeads == 4);
    STATIC_REQUIRE(F::kIndexerKVHeads == 1);
    STATIC_REQUIRE(F::kIndexerHeadDim == 128);
    STATIC_REQUIRE(F::kIndexerBudget == 2048);
    STATIC_REQUIRE(F::kIndexerCompress == 4);
    STATIC_REQUIRE(F::kHcCount == 4);
    STATIC_REQUIRE(F::kHcLowrank == 256);
    STATIC_REQUIRE(F::kNumExperts == 256);
    STATIC_REQUIRE(F::kTopK == 8);
    STATIC_REQUIRE(F::kMoeIntermediate == 512);
    STATIC_REQUIRE(F::kSharedIntermediate == 512);
    STATIC_REQUIRE(F::kVocab == 248320);
    STATIC_REQUIRE(F::kPleNgramSize == 3);
    STATIC_REQUIRE(F::kPleHeads == 16);
    STATIC_REQUIRE(F::kPleHeadDim == 128);
    STATIC_REQUIRE(F::kPleEmbedDim == 2048);
    STATIC_REQUIRE(F::kPleSplitParts == 128);
    STATIC_REQUIRE(F::kPleRowDivisor == 512);      // NOT the sibling's 128
    STATIC_REQUIRE(F::kPleNgramVocabBase == 10000000);
    STATIC_REQUIRE(F::kPlePaddedRows == 160003584);
    STATIC_REQUIRE(F::kPleRowsPerShard == 1250028);
    STATIC_REQUIRE(F::kPleLayerIdx == 1);
    STATIC_REQUIRE(F::kEosPrimary == 248046);
    STATIC_REQUIRE(F::kEosSecondary == 248044);
    STATIC_REQUIRE(F::kPadId == 248044);
}

TEST_CASE("qwen4 passport is a distinct identity from the 3.8 sibling",
          "[qwen-v4][independence]")
{
    // The independence guard requires a unique passport per model; these are
    // the fields that make the two qwen4 members different models rather than
    // one passport serving both.
    REQUIRE(F::kHidden != 2560);          // qwen3.8-flash-next
    REQUIRE(F::kLayers != 48);
    REQUIRE(F::kNumExperts != 512);
    REQUIRE(F::kTopK != 10);
    REQUIRE(F::kHcLowrank != 320);
    REQUIRE(F::kLinearNumValueHeads != 48);
    REQUIRE(F::kPleHeadDim != 160);
    REQUIRE(F::kPleRowDivisor != 128);
    REQUIRE(F::kPleNgramVocabBase != 20000000);
}

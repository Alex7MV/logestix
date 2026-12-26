// Frozen passport guard for Nibbling (baselabs/nibbling).
//
// Nibbling is an Inkling-2-Small post-train: the tower geometry is identical,
// but the registry identity and the full-attention log-scaling floor are not.
// These values are read from the checkpoint's config.json and safetensors
// headers; Load re-derives them from the converted index.
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <string>

#include "../libs/lsxcommon/src/inkling_moe_nibbling_constants.h"

using namespace lsxcommon::inkling::nibbling::frozen;

TEST_CASE("nibbling passport identity and semantic delta",
          "[nibbling][constants]")
{
    CHECK(std::string(kModelType) == "nibbling");
    CHECK(std::string(kFormatTag) == "logestix-nibbling-nvfp4");
    CHECK(std::string(kSourceModelType) == "inkling2_mm_model");
    CHECK(kTokenizerKind == 2);
    CHECK(kLogScaleFloor == 8192);
    CHECK(kLogScaleAlpha == 0.1);
}

TEST_CASE("nibbling passport keeps the Inkling-2 tower geometry",
          "[nibbling][constants]")
{
    CHECK(kHidden == 4608);
    CHECK(kLayers == 48);
    CHECK(kHeads == 48);
    CHECK(kKvHeads == 8);
    CHECK(kHeadDim == 128);
    CHECK(kExperts == 384);
    CHECK(kTopK == 8);
    CHECK(kMoeIntermediate == 2304);
    CHECK(kFullLayers == std::array<int, 8>{5, 11, 17, 23, 29, 35, 41, 47});
    CHECK(kEosId == 200006);
    CHECK(kStopIdAlt == 199999);
    CHECK(kMarkerInvokeJson == 200049);
}
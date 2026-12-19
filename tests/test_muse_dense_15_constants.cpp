// Frozen passport guard for Muse-Glimmer-1.5-30B (sibling variant of
// muse-glimmer-30b). Host-only, no CUDA deps.
//
// Values are read off the released checkpoint
// (/mnt/fast_storage/lsx_model/meta-models/Muse-Glimmer-1.5-30B: config.json
// text_config, tokenizer.json added_tokens and the safetensors headers, audited
// 2026-12-19) and compared field by field with the parent's passport: the
// geometry is the parent's, the context length moved 131072 -> 1048576, and the
// ATEM chat template is a new revision.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <set>
#include <string>

#include "lsxcommon/muse_dense_15_constants.h"
#include "lsxcommon/muse_dense_constants.h"

using namespace lsxcommon::muse_dense_15::frozen;

TEST_CASE("muse 1.5 passport: registry and format identity",
          "[muse_dense][constants]")
{
    CHECK(std::string(kModelType) == "muse-glimmer-1.5-30b");
    CHECK(std::string(kSourceModelType) == "muse_glimmer");
    CHECK(kTokenizerKind == 3);
}

TEST_CASE("muse 1.5 passport: geometry equals the parent checkpoint",
          "[muse_dense][constants]")
{
    namespace parent = lsxcommon::muse_dense::frozen;
    CHECK(kHiddenSize == 6656);
    CHECK(kNumLayers == 52);
    CHECK(kIntermediateSize == 19968);
    CHECK(kVocabSize == 202048);
    CHECK(kBaseVocabSize == 200000);
    CHECK(kNumHeads == 32);
    CHECK(kNumKVHeads == 2);
    CHECK(kHeadDim == 128);
    CHECK(kQRows == 4096);
    CHECK(kKvRows == 256);
    CHECK(kSlidingWindow == 2048);

    CHECK(kHiddenSize == parent::kHiddenSize);
    CHECK(kNumLayers == parent::kNumLayers);
    CHECK(kIntermediateSize == parent::kIntermediateSize);
    CHECK(kVocabSize == parent::kVocabSize);
    CHECK(kBaseVocabSize == parent::kBaseVocabSize);
    CHECK(kNumHeads == parent::kNumHeads);
    CHECK(kNumKVHeads == parent::kNumKVHeads);
    CHECK(kHeadDim == parent::kHeadDim);
    CHECK(kSlidingWindow == parent::kSlidingWindow);
    CHECK(kNumFullLayers == parent::kNumFullLayers);
    CHECK(kNumSlidingLayers == parent::kNumSlidingLayers);
}

TEST_CASE("muse 1.5 passport: the ONLY config delta is the context length",
          "[muse_dense][constants]")
{
    namespace parent = lsxcommon::muse_dense::frozen;
    // 1.5-30B declares max_position_embeddings 1048576 (1M); the parent 131072.
    CHECK(kMaxPositionEmbeddings == 1048576);
    CHECK(parent::kMaxPositionEmbeddings == 131072);
    CHECK(kMaxPositionEmbeddings != parent::kMaxPositionEmbeddings);
    CHECK(kRopeTheta == parent::kRopeTheta);
    CHECK(kQkScaleFactor == parent::kQkScaleFactor);
    CHECK(kAttentionScale == parent::kAttentionScale);
    CHECK(kRmsNormEps == parent::kRmsNormEps);
    CHECK(kPostNormEps == parent::kPostNormEps);
    CHECK(kFinalLogitSoftcap == parent::kFinalLogitSoftcap);
    CHECK(kOutputMultiplier == parent::kOutputMultiplier);
}

TEST_CASE("muse 1.5 passport: layer pattern and RoPE are the parent's",
          "[muse_dense][constants]")
{
    CHECK(kNumFullLayers == 13);
    CHECK(kNumSlidingLayers == 39);
    for (int l = 0; l < kNumLayers; ++l) {
        CHECK(IsFullLayer(l) == (l % 4 == 3));
        CHECK(RopeThetaForLayer(l) == (IsFullLayer(l) ? 0.0 : 500000.0));
        CHECK(WindowForLayer(l) == (IsFullLayer(l) ? 0 : 2048));
    }
}

TEST_CASE("muse 1.5 passport: attention, norms, logits and special ids",
          "[muse_dense][constants]")
{
    CHECK(kQkScaleFactor == Catch::Approx(3.87f));
    CHECK(kAttentionScale == Catch::Approx(1.0f / std::sqrt(128.0f)).epsilon(1e-7));
    CHECK(kRmsNormEps == 1e-5);
    CHECK(kPostNormEps == 1e-8);
    CHECK(kFinalLogitSoftcap == 20.0f);
    CHECK(kOutputMultiplier == Catch::Approx(0.19611613513818404f).epsilon(1e-9));
    CHECK(kBosId == 200000);
    CHECK(kEosIdText == 200001);
    CHECK(kEosIdTurn == 200008);
    CHECK(kPadId == 200018);
    CHECK(kMarkerEom == 200007);
    CHECK(kMarkerStart == 200022);
    CHECK(kMarkerMessage == 200023);
    const std::set<int> markers = {kBosId, kEosIdText, kEosIdTurn, kPadId,
                                   kMarkerEom, kMarkerStart, kMarkerMessage};
    CHECK(markers.size() == 7);
    for (int m : markers) CHECK((m >= kBaseVocabSize && m < kVocabSize));
}

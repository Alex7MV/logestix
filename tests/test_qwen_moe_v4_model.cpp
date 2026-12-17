// Qwen4-35B-A3B passport + model-surface tests. Host-only: the passport cases
// need no weights and no GPU, which is what makes them runnable on every host
// the tree builds on.
#include <catch2/catch_test_macros.hpp>

#include <memory>
#include <shared_mutex>
#include <stdexcept>

#include "qwen_moe_v4_constants.h"
#include "test_loaded_model.h"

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

// The selfcheck driver's RAII handle, pinned.
//
// A test case that asserts BEFORE calling `Unload()` used to leak the whole
// model: `REQUIRE` throws, the trailing `model->Unload()` never runs, and for a
// family whose expert set is device-resident that is 17.7 GiB (10 240 slots x
// 1 728 KiB) still held when the NEXT case loads. The next Load then sizes from
// free VRAM, collapses to the 4-slot floor and OOMs inside the decode with a
// message that names a KV layer — i.e. a test-ordering leak that reads exactly
// like a kernel bug. Measured 2026-12-04 on qwen4-35b-a3b.
//
// This case holds the contract, not the number: a throwing body must still run
// the handle's destructor. It uses a counting stub rather than a real model so
// it is host-only and runs in the fast suite.
namespace {

// Minimal IModel whose only interesting behaviour is counting Unload calls.
struct CountingModel : lsxcommon::IModel {
    int *unloads = nullptr;
    explicit CountingModel(int *n) : unloads(n) {}
    bool Load() override { return true; }
    void Unload() override { ++*unloads; }
    lsxcommon::gpu::InferenceResult Infer(
        const lsxcommon::ModelRequest &) override
    {
        return {};
    }
    lsxcommon::gpu::InferenceResult SelfCheckGenerative(
        const lsxcommon::ModelRequest &) override
    {
        return {};
    }
    lsxcommon::SafetensorsModel Inspect() override { return {}; }
    const std::string &Type() const override { return type_; }
    lsxcommon::ArrowTokenizerDb &Tokenizer() override { return tok_; }
    std::shared_mutex &ResidencyMutex() override { return mutex_; }

    const std::string type_ = "counting-stub";
    lsxcommon::ArrowTokenizerDb tok_{};
    std::shared_mutex mutex_{};
};

} // namespace

TEST_CASE("a failing assertion cannot leak a loaded model", "[qwen-v4][lifecycle]")
{
    int unloads = 0;
    try {
        lsxcommon_test::LoadedModel model{
            std::make_unique<CountingModel>(&unloads)};
        // Stand in for any REQUIRE that fails mid-case.
        throw std::runtime_error("assertion failed");
    } catch (const std::runtime_error &) {
        // swallowed, as Catch2 does for a REQUIRE
    }
    REQUIRE(unloads == 1);
}

// Mistral 5 Flash model-stage test (synthetic converted tree). Exercises the
// full pipeline: Load -> Infer -> streaming/abort -> deterministic repeat.
// No vault access.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/mistral_moe_flash_convert.h"
#include "mistral_moe_flash_model.h"
#include "test_mistral_moe_flash_fixture.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

namespace fs = std::filesystem;
using namespace lsxcommon;

namespace {
bool GpuAvailable()
{
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}
} // namespace

TEST_CASE("Mistral 5 Flash synthetic model decodes deterministically and streams",
          "[mistral_flash][model]")
{
    if (!GpuAvailable()) std::exit(4);
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    setenv("LSX_MISTRAL_FLASH_EXPERT_CACHE_SLOTS", "2", 1);
    const fs::path in = fs::temp_directory_path() / "mistral_flash_model_in";
    const fs::path out = fs::temp_directory_path() / "mistral_flash_model_out";
    fs::remove_all(out);
    mistralflashtest::FlashSynthGeom g;
    mistralflashtest::WriteCheckpoint(in, g);
    REQUIRE(mistral_flash::ConvertMistralFlashModel(in.string(), out.string())
                .ok());

    ModelInitConfig cfg;
    cfg.model_path = out.string();
    cfg.model_type = "mistral-5-flash-422b";
    cfg.synthetic = true;
    cfg.fast_math_mode = FastMathMode::kOff;
    Mistral5FlashMoeModel model(cfg);
    REQUIRE(model.Load());
    CHECK(model.Type() == "mistral-5-flash-422b");
    CHECK(model.KvLayout() == KvCacheLayout::kPosMajor);

    ModelRequest req;
    req.input_ids = {1, 2, 3};
    req.max_gen_tokens = 3;
    const auto r1 = model.Infer(req);
    INFO("err=" << r1.error_msg);
    REQUIRE(r1.ok);
    REQUIRE(r1.gen_tokens.size() == 3);
    REQUIRE(r1.final_logits.size() ==
            static_cast<size_t>(g.vocab));
    REQUIRE(r1.num_layers == g.layers);
    REQUIRE(r1.expert_cache_slots == 2);

    // Deterministic repeat (fresh session state each Infer).
    const auto r2 = model.Infer(req);
    REQUIRE(r2.ok);
    CHECK(r1.gen_tokens == r2.gen_tokens);
    REQUIRE(r1.final_logits.size() == r2.final_logits.size());
    CHECK(std::memcmp(r1.final_logits.data(), r2.final_logits.data(),
                      r1.final_logits.size() * sizeof(float)) == 0);

    // Streaming: one callback per generated token in order.
    req.token_callback = [](const TokenChunk &) {};
    std::vector<int32_t> seen;
    req.token_callback = [&](const TokenChunk &ch) {
        seen.push_back(static_cast<int32_t>(ch.token_id));
    };
    const auto r3 = model.Infer(req);
    REQUIRE(r3.ok);
    CHECK(seen == r3.gen_tokens);

    // Pre-set abort stops before generating.
    std::atomic<bool> flag{true};
    ModelRequest aborted = req;
    aborted.max_gen_tokens = 8;
    aborted.abort_flag = &flag;
    aborted.token_callback = nullptr;
    const auto r4 = model.Infer(aborted);
    REQUIRE(r4.ok);
    CHECK(r4.gen_tokens.size() < 8);

    model.Unload();
    REQUIRE(model.ResidentWeightBytes() == 0);
}

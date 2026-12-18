// Mistral 5 Flash model-stage test (synthetic converted tree). Exercises the
// full pipeline: Load -> Infer -> streaming/abort -> deterministic repeat.
// No vault access.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/mistral_moe_flash_convert.h"
#include "lsxcommon/exec_dispatch.h"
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

// Host-CPU routed experts (the neutral hybrid seam, numeric-contract §1.2 class
// R1): with LSX_CPU_MOE unset the automatic placement runs the routed-expert FFN
// on the host out of the pinned expert store. The synthetic model must still
// decode deterministically — bit-identical across repeats AND across host pool
// sizes — and stay within the R1 tolerance of the device placement.
TEST_CASE("Mistral 5 Flash synthetic model routes experts on the host and stays deterministic",
          "[mistral_flash][model]")
{
    if (!GpuAvailable()) std::exit(4);
    if (!lsxcommon::exec::ActiveExecPlan().cpu_avx512_expert_gemv)
        SKIP("no AVX-512 expert path on this host");
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    setenv("LSX_MISTRAL_FLASH_EXPERT_CACHE_SLOTS", "2", 1);
    const fs::path in = fs::temp_directory_path() / "mistral_flash_hybrid_in";
    const fs::path out = fs::temp_directory_path() / "mistral_flash_hybrid_out";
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
    ModelRequest req;
    req.input_ids = {1, 2, 3};
    req.max_gen_tokens = 3;

    // Device placement reference (LSX_CPU_MOE=off).
    setenv("LSX_CPU_MOE", "off", 1);
    std::vector<float> device_logits;
    {
        Mistral5FlashMoeModel model(cfg);
        REQUIRE(model.Load());
        const auto r = model.Infer(req);
        INFO("err=" << r.error_msg);
        REQUIRE(r.ok);
        device_logits = r.final_logits;
        model.Unload();
    }

    // Automatic placement with an explicit pool cap, twice with different caps.
    setenv("LSX_CPU_MOE", "", 1);
    std::vector<std::vector<float>> runs;
    for (const char *threads : {"2", "8"}) {
        setenv("LSX_CPU_MOE_THREADS", threads, 1);
        Mistral5FlashMoeModel model(cfg);
        REQUIRE(model.Load());
        const auto r = model.Infer(req);
        INFO("threads=" << threads << " err=" << r.error_msg);
        REQUIRE(r.ok);
        runs.push_back(r.final_logits);
        model.Unload();
    }
    unsetenv("LSX_CPU_MOE_THREADS");
    // Pool-size independence: a row is owned by one thread, so the host path is
    // bit-identical for any pool size.
    REQUIRE(runs[0].size() == runs[1].size());
    REQUIRE(std::memcmp(runs[0].data(), runs[1].data(),
                        runs[0].size() * sizeof(float)) == 0);
    // R1 tolerance against the device placement (§1.2 bound is 5e-3).
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < device_logits.size(); ++i) {
        const double d = static_cast<double>(runs[0][i]) - device_logits[i];
        num += d * d;
        den += static_cast<double>(device_logits[i]) * device_logits[i];
    }
    const double rel = std::sqrt(num / std::max(den, 1e-300));
    INFO("relL2(host vs device)=" << rel);
    REQUIRE(rel <= 5e-3);
}

// The model-level test above can pass with the hybrid silently off, so this
// drives the session contract directly: the hybrid context must exist under the
// automatic placement and the experts must actually be counted as CPU.
TEST_CASE("Mistral 5 Flash session starts the hybrid context and counts CPU experts",
          "[mistral_flash][model]")
{
    if (!GpuAvailable()) std::exit(4);
    if (!lsxcommon::exec::ActiveExecPlan().cpu_avx512_expert_gemv)
        SKIP("no AVX-512 expert path on this host");
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    setenv("LSX_MISTRAL_FLASH_EXPERT_CACHE_SLOTS", "2", 1);
    const fs::path in = fs::temp_directory_path() / "mistral_flash_hybrid_sess_in";
    const fs::path out = fs::temp_directory_path() / "mistral_flash_hybrid_sess_out";
    fs::remove_all(out);
    mistralflashtest::FlashSynthGeom g;
    mistralflashtest::WriteCheckpoint(in, g);
    REQUIRE(mistral_flash::ConvertMistralFlashModel(in.string(), out.string())
                .ok());

    mistral_flash::FlashPinnedWeights pw;
    std::string err;
    REQUIRE(mistral_flash::LoadMistralFlashWeights(out.string(), pw, nullptr, err) ==
            cudaSuccess);
    setenv("LSX_CPU_MOE", "", 1);
    mistral_flash::FlashSession s;
    const cudaError_t ae = mistral_flash::AllocateFlashSession(pw, 8, s);
    INFO("alloc err=" << cudaGetErrorString(ae));
    REQUIRE(ae == cudaSuccess);
    REQUIRE(s.hybrid != nullptr);
    std::string step_err;
    REQUIRE(mistral_flash::MistralFlashDecodeStep(pw, s, 1, 0, nullptr, step_err) ==
            cudaSuccess);
    const auto &st = lsxcommon::cpu::moe::HybridStats(s.hybrid);
    INFO("cpu=" << st.experts_cpu << " gpu=" << st.experts_gpu
                << " dropped=" << st.experts_dropped);
    REQUIRE(st.layers == 3);          // the synthetic pattern has 3 MoE blocks
    REQUIRE(st.experts_cpu > 0);
    REQUIRE(st.experts_dropped == 0);
    s.Free();
    mistral_flash::FreeMistralFlashWeights(pw);

    // LSX_CPU_MOE=off keeps the canonical device path (no hybrid context).
    setenv("LSX_CPU_MOE", "off", 1);
    mistral_flash::FlashPinnedWeights pw2;
    REQUIRE(mistral_flash::LoadMistralFlashWeights(out.string(), pw2, nullptr, err) ==
            cudaSuccess);
    mistral_flash::FlashSession s2;
    REQUIRE(mistral_flash::AllocateFlashSession(pw2, 8, s2) == cudaSuccess);
    REQUIRE(s2.hybrid == nullptr);
    s2.Free();
    mistral_flash::FreeMistralFlashWeights(pw2);

    // all-gpu also keeps the canonical device path (no hybrid context): the
    // hybrid's GPU subset needs staged slots the device path has not warmed.
    setenv("LSX_CPU_MOE", "all-gpu", 1);
    mistral_flash::FlashPinnedWeights pw3;
    REQUIRE(mistral_flash::LoadMistralFlashWeights(out.string(), pw3, nullptr, err) ==
            cudaSuccess);
    mistral_flash::FlashSession s3;
    REQUIRE(mistral_flash::AllocateFlashSession(pw3, 8, s3) == cudaSuccess);
    REQUIRE(s3.hybrid == nullptr);
    s3.Free();
    mistral_flash::FreeMistralFlashWeights(pw3);
    unsetenv("LSX_CPU_MOE");
}

// A session owns a hybrid context (80 worker threads + pinned handoff) when the
// host path is on: destroying the session must release it, or every Unload leaks
// a thread pool. Observable on Linux through /proc/self/task.
#if defined(__linux__)
#include <filesystem>
namespace {
int ThreadCount()
{
    int n = 0;
    std::error_code ec;
    for (auto &e : std::filesystem::directory_iterator("/proc/self/task", ec))
        if (!ec) ++n;
    return n;
}
} // namespace
TEST_CASE("Mistral 5 Flash session destruction releases the hybrid context",
          "[mistral_flash][model]")
{
    if (!GpuAvailable()) std::exit(4);
    if (!lsxcommon::exec::ActiveExecPlan().cpu_avx512_expert_gemv)
        SKIP("no AVX-512 expert path on this host");
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    setenv("LSX_MISTRAL_FLASH_EXPERT_CACHE_SLOTS", "2", 1);
    setenv("LSX_CPU_MOE", "", 1);
    const fs::path in = fs::temp_directory_path() / "mistral_flash_dtor_in";
    const fs::path out = fs::temp_directory_path() / "mistral_flash_dtor_out";
    fs::remove_all(out);
    mistralflashtest::FlashSynthGeom g;
    mistralflashtest::WriteCheckpoint(in, g);
    REQUIRE(mistral_flash::ConvertMistralFlashModel(in.string(), out.string())
                .ok());
    mistral_flash::FlashPinnedWeights pw;
    std::string err;
    REQUIRE(mistral_flash::LoadMistralFlashWeights(out.string(), pw, nullptr, err) ==
            cudaSuccess);
    const int baseline = ThreadCount();
    {
        auto *s = new mistral_flash::FlashSession();
        REQUIRE(mistral_flash::AllocateFlashSession(pw, 8, *s) == cudaSuccess);
        REQUIRE(s->hybrid != nullptr);
        const int with_hybrid = ThreadCount();
        INFO("baseline=" << baseline << " with_hybrid=" << with_hybrid);
        REQUIRE(with_hybrid > baseline);
        delete s;   // ~FlashSession must call Free()
    }
    const int after = ThreadCount();
    INFO("baseline=" << baseline << " after=" << after);
    REQUIRE(after <= baseline + 2);
    mistral_flash::FreeMistralFlashWeights(pw);
    unsetenv("LSX_CPU_MOE");
}
#endif

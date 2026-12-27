// Hy4.1-flash (shared Hy4 pipeline) EOS termination contract: a generation that
// stops on an EOS id must report `eos_terminated = true`, and one that stops on
// the token budget must report false (TOOL-TEST-03's loop closure checks this).
//
// TOOL-TEST-03 measured the defect on real weights: the pipeline broke out of
// the decode loop on an eos id but never assigned `result.eos_terminated`, so
// the gate read "final turn did not terminate on EOS" for a turn that did.
// The decision is pinned as a pure helper here, and the wiring (the assignment
// inside the loop) is pinned by the source scan below.
#include <catch2/catch_test_macros.hpp>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "lsxcommon/hy_moe_flash_inference_pipeline.h"

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace {

std::string ReadSource(const std::string &name)
{
    std::ifstream f(std::string(LSX_SOURCE_DIR) + "/libs/lsxcommon/src/" + name);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

} // namespace

TEST_CASE("hy4 pipeline: the EOS stop predicate honours ignore_eos",
          "[hy41][fast]")
{
    const std::vector<int32_t> eos = {120025, 120002};
    CHECK(lsxcommon::hy4::gpu::Hy4StopsOnEos(120025, eos, false));
    CHECK(lsxcommon::hy4::gpu::Hy4StopsOnEos(120002, eos, false));
    CHECK_FALSE(lsxcommon::hy4::gpu::Hy4StopsOnEos(802, eos, false));
    CHECK_FALSE(lsxcommon::hy4::gpu::Hy4StopsOnEos(120025, eos, true));
    CHECK_FALSE(lsxcommon::hy4::gpu::Hy4StopsOnEos(802, {}, false));
}

TEST_CASE("hy4 pipeline: an EOS break sets result.eos_terminated",
          "[hy41][fast]")
{
    const std::string src =
        ReadSource("hy_moe_flash_inference_pipeline.cu");
    REQUIRE_FALSE(src.empty());
    // The decode loop must CALL the predicate and assign the result flag on the
    // same branch, before the break.
    const auto pred_at = src.find("Hy4StopsOnEos(next, eos_ids, ignore_eos)");
    REQUIRE(pred_at != std::string::npos);
    const auto assign_at = src.find("result.eos_terminated = true;");
    REQUIRE(assign_at != std::string::npos);
    CHECK(assign_at > pred_at);
    const auto brk = src.find("break;", assign_at);
    REQUIRE(brk != std::string::npos);
    CHECK(brk - pred_at < 200);
}

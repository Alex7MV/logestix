// GLM-5.4 loader stage: synthetic converted fixture -> device weights.
#include <catch2/catch_test_macros.hpp>

#include "test_glm_moe_loop_fixture.h"

#include "lsxcommon/glm_moe_loop_convert.h"
#include "lsxcommon/glm_moe_loop_load.h"

#include <cuda_runtime.h>

#include <filesystem>
#include <string>

namespace fs = std::filesystem;

TEST_CASE("glm-5.4 loader uploads resident planes and geometry",
          "[loader][glm_loop]")
{
    const fs::path src = fs::temp_directory_path() / "glm_loop_loader_src";
    const fs::path out = fs::temp_directory_path() / "glm_loop_loader_out";
    fs::remove_all(src);
    fs::remove_all(out);
    glmlooptest::BuildSyntheticCheckpoint(src);
    auto st = lsxcommon::glm_moe_loop::ConvertGlmLoopModel(src.string(), out);
    INFO(st.ToString());
    REQUIRE(st.ok());

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    lsxcommon::glm_moe_loop::LoopPinnedWeights pw;
    std::string error;
    const bool ok = lsxcommon::glm_moe_loop::LoadGlmLoopDenseWeights(
        out.string(), pw, stream, error);
    INFO(error);
    REQUIRE(ok);
    REQUIRE(pw.layers.size() == 3);
    CHECK(pw.top.loop_prelude == 1);
    CHECK(pw.top.loop_layers == 1);
    CHECK(pw.top.loop_cycles == 2);
    CHECK(pw.top.loop_coda == 1);
    CHECK(pw.d_embed != nullptr);
    CHECK(pw.d_head != nullptr);
    CHECK(pw.d_final_norm != nullptr);

    const auto &l0 = pw.layers[0];
    CHECK(l0.q_a.d_packed != nullptr);
    CHECK(l0.q_a_res.d_packed != nullptr);
    CHECK(l0.wk_t.d_packed != nullptr);
    CHECK(l0.wk_t_res.d_packed != nullptr);
    CHECK(l0.wv.d_packed != nullptr);
    CHECK(l0.wv_res.d_packed != nullptr);
    CHECK(l0.mlp_gate.d_packed != nullptr);
    CHECK(l0.mlp_gate.d_packed != nullptr);
    CHECK(l0.mlp_gate_res.d_packed != nullptr);
    CHECK(l0.has_indexer);

    const auto &l1 = pw.layers[1];
    CHECK(l1.d_router_gate != nullptr);
    CHECK(l1.d_router_bias != nullptr);
    CHECK(l1.sh_gate.d_packed != nullptr);
    CHECK(l1.sh_gate_res.d_packed != nullptr);
    CHECK_FALSE(l1.has_indexer);

    const auto &l2 = pw.layers[2];
    CHECK(l2.has_indexer);
    CHECK(l2.idx_wq_b.d_packed != nullptr);
    CHECK(l2.idx_wk.d_packed != nullptr);
    CHECK(l2.d_idx_weights_proj != nullptr);
    CHECK(l2.d_idx_k_norm_w != nullptr);
    CHECK(l2.d_idx_k_norm_b != nullptr);

    pw.Free();
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}
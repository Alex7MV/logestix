// Ling-3.3-flash loader stage (Model Ingestion Protocol step 3): converts a
// synthetic checkpoint, uploads the dense graph (NVFP4 base + residual planes,
// sparse-MLA absorbed/indexer raw weights) and the expert-store geometry, and
// proves Free() releases every allocation (a second load succeeds).
#include <catch2/catch_test_macros.hpp>

#include "ling_moe_flash_constants.h"
#include "lsxcommon/index_layout.h"
#include "lsxcommon/ling_moe_flash_convert.h"
#include "lsxcommon/ling_moe_flash_load.h"
#include "test_ling_moe_flash_fixture.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <filesystem>

using namespace lsxcommon::ling_flash;
namespace fs = std::filesystem;

namespace {

bool HasCuda()
{
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

struct Tree {
    fs::path in;
    fs::path out;
    Tree(bool residual = true)
    {
        in = fs::temp_directory_path() / "lsx_ling_flash_loader_in";
        out = fs::temp_directory_path() / "lsx_ling_flash_loader_out";
        fs::remove_all(in);
        fs::remove_all(out);
        lingflash_test::WriteCheckpoint(in);
        LingFlashConvertOptions opts;
        opts.residual_plane = residual;
        auto st = ConvertLingFlashModel(in.string(), out.string(), opts);
        REQUIRE(st.ok());
    }
    ~Tree()
    {
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(out, ec);
    }
};

} // namespace

TEST_CASE("LoadLingFlashIndex reads the produced manifest", "[ling-flash-loader]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    Tree t;
    LingFlashIndex top = LoadLingFlashIndex(t.out.string());
    INFO(top.error_msg);
    REQUIRE(top.error_msg.empty());
    CHECK(top.layout == lsxcommon::kIndexLayout);
    CHECK(top.num_layers == lingflash_test::TestCfg().layers);
    CHECK(top.num_experts == lingflash_test::TestCfg().experts);
    CHECK(top.hidden == lingflash_test::TestCfg().hidden);
    REQUIRE(top.mla_layers.size() == 1);
    CHECK(top.mla_layers[0] == 7);
    CHECK(top.kda_layers.size() == 7);
    CHECK(top.moe_layers.size() == 7);
    CHECK(top.dense_layers.size() == 1);
    CHECK(top.first_moe_layer == 1);
    CHECK(top.eos_token_id == lingflash_test::TestCfg().eos);
    CHECK(top.pad_token_id == lingflash_test::TestCfg().pad);
    CHECK(top.total_experts == 56);
    CHECK(top.has_residual);
    CHECK(top.residual_planes > 0);
    CHECK(top.index_ratio == lingflash_test::TestCfg().index_ratio);
    CHECK(top.index_heads == lingflash_test::TestCfg().index_heads);
    CHECK(top.index_head_dim == lingflash_test::TestCfg().index_head_dim);
    CHECK(top.index_topk == lingflash_test::TestCfg().index_topk);
    CHECK(top.index_k_norm_eps == 1e-6);
    CHECK(top.kda_lower_bound == -5.0);
}

TEST_CASE("LoadLingFlashDenseWeights uploads base+residual and frees it",
          "[ling-flash-loader]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    Tree t;
    LingFlashPinnedWeights pw;
    std::string error;
    REQUIRE(LoadLingFlashDenseWeights(t.out.string(), pw, nullptr, error));
    const auto &c = lingflash_test::TestCfg();
    const int KD = c.heads * c.head_dim;

    REQUIRE(pw.layers.size() == static_cast<size_t>(c.layers));
    CHECK(pw.d_embed != nullptr);
    CHECK(pw.d_head != nullptr);
    CHECK(pw.d_final_norm != nullptr);

    // KDA layer 0: base AND residual planes uploaded for every projection.
    const auto &kda = pw.layers[0];
    CHECK_FALSE(kda.is_mla);
    REQUIRE(kda.kda_q.d_packed != nullptr);
    CHECK(kda.kda_q.rows == KD);
    CHECK(kda.kda_q.cols == c.hidden);
    CHECK(kda.kda_q_res.d_packed != nullptr);
    CHECK(kda.kda_q_res.rows == KD);
    CHECK(kda.kda_q_res.global_scale != 1.0f);
    CHECK(kda.kda_k_res.d_packed != nullptr);
    CHECK(kda.kda_v_res.d_packed != nullptr);
    CHECK(kda.kda_o_res.d_packed != nullptr);
    CHECK(kda.kda_f_res.d_packed != nullptr);
    CHECK(kda.kda_g_res.d_packed != nullptr);
    CHECK(kda.d_conv_q != nullptr);
    CHECK(kda.d_a_log != nullptr);
    CHECK(kda.d_dt_bias != nullptr);
    CHECK(kda.d_kda_o_norm != nullptr);
    CHECK(kda.dense_gate.d_packed != nullptr);
    CHECK(kda.dense_gate_res.d_packed != nullptr);
    CHECK(kda.dense_gate.rows == c.dense_inter);

    // Sparse-MLA layer 7: absorbed projections + residual, raw w_kc/w_vc and
    // indexer weights present, no kv_b_proj member exists.
    const auto &mla = pw.layers[7];
    CHECK(mla.is_mla);
    REQUIRE(mla.mla_q_a.d_packed != nullptr);
    CHECK(mla.mla_q_a.rows == c.q_lora);
    CHECK(mla.mla_q_a.cols == c.hidden);
    CHECK(mla.mla_q_a_res.d_packed != nullptr);
    CHECK(mla.mla_q_b.rows == c.heads * (c.qk_nope + c.qk_rope));
    CHECK(mla.mla_q_b.cols == c.q_lora);
    CHECK(mla.mla_q_b_res.d_packed != nullptr);
    CHECK(mla.mla_kv_a.rows == c.kv_lora + c.qk_rope);
    CHECK(mla.mla_kv_a.cols == c.hidden);
    CHECK(mla.mla_dense.rows == c.hidden);
    CHECK(mla.mla_dense.cols == c.heads * c.v_head);
    CHECK(mla.mla_dense_res.d_packed != nullptr);
    CHECK(mla.d_q_a_norm != nullptr);
    CHECK(mla.d_kv_a_norm != nullptr);
    CHECK(mla.d_mla_g != nullptr);
    CHECK(mla.d_w_kc != nullptr);
    CHECK(mla.d_w_vc != nullptr);
    CHECK(mla.d_idx_wq_b != nullptr);
    CHECK(mla.d_idx_wk != nullptr);
    CHECK(mla.d_idx_wk_gate != nullptr);
    CHECK(mla.d_idx_wk_gate_ape != nullptr);
    CHECK(mla.d_idx_weights != nullptr);
    CHECK(mla.d_idx_k_norm_w != nullptr);
    CHECK(mla.d_idx_k_norm_b != nullptr);

    const auto &moe = pw.layers[1];
    CHECK(moe.is_moe);
    CHECK(moe.d_router != nullptr);
    CHECK(moe.router_bytes == static_cast<int64_t>(c.experts) * c.hidden * 2);
    CHECK(moe.d_router_bias != nullptr);
    CHECK(moe.shared_gate.rows == c.shared_inter);
    CHECK(moe.shared_gate.cols == c.hidden);
    CHECK(moe.shared_gate_res.d_packed != nullptr);
    CHECK(moe.shared_up.rows == c.shared_inter);
    CHECK(moe.shared_down.rows == c.hidden);
    CHECK(moe.shared_down.cols == c.shared_inter);
    CHECK(moe.shared_down_res.d_packed != nullptr);
    // SwiGLU limit list: tail layer gets 10.0, earlier layers 0.
    CHECK(moe.expert_swiglu_limit == 0.0f);
    CHECK(pw.layers[c.layers - 1].expert_swiglu_limit == 10.0f);
    CHECK(pw.layers[c.layers - 1].shared_swiglu_limit == 10.0f);

    auto &store = pw.expert_store;
    CHECK(store.num_layers == c.layers);
    CHECK(store.num_experts == c.experts);
    REQUIRE(store.records.size() == static_cast<size_t>(c.layers));
    const auto &r = store.records[1][0];
    CHECK(r.w1_bytes == static_cast<int64_t>(c.moe_inter) * c.hidden / 2);
    CHECK(r.w2_bytes == static_cast<int64_t>(c.moe_inter) * c.hidden / 2);
    CHECK(r.w3_bytes == static_cast<int64_t>(c.moe_inter) * c.hidden / 2);
    CHECK(r.gs1 != 1.0f);
    CHECK(store.d_seg_wgs != nullptr);

    // The MLA layers cache ONE 576-dim latent key per position.
    const lsxcommon::KvCacheGeometry kv = LingFlashKvGeometry(pw.top, 16);
    CHECK(kv.layers == 1);
    CHECK(kv.kv_heads == 1);
    CHECK(kv.head_dim == c.kv_lora + c.qk_rope);
    CHECK(kv.Elements() == 1 * 1 * 16 * (c.kv_lora + c.qk_rope));

    pw.Free();
    CHECK(pw.layers.empty());
    CHECK(pw.expert_store.num_layers == 0);

    // Second load in the same process: a leak shows up as OOM here.
    REQUIRE(LoadLingFlashDenseWeights(t.out.string(), pw, nullptr, error));
    pw.Free();
}

TEST_CASE("LoadLingFlashDenseWeights leaves residual planes null on a legacy tree",
          "[ling-flash-loader]")
{
    if (!HasCuda()) SKIP("no CUDA device");
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    Tree t(/*residual=*/false);
    LingFlashPinnedWeights pw;
    std::string error;
    REQUIRE(LoadLingFlashDenseWeights(t.out.string(), pw, nullptr, error));
    CHECK(pw.top.has_residual == false);
    CHECK(pw.top.residual_planes == 0);
    const auto &kda = pw.layers[0];
    CHECK(kda.kda_q.d_packed != nullptr);
    CHECK(kda.kda_q_res.d_packed == nullptr);
    CHECK(kda.kda_q_res.d_scales == nullptr);
    CHECK(kda.kda_q_res.rows == 0);
    const auto &mla = pw.layers[7];
    CHECK(mla.mla_q_a.d_packed != nullptr);
    CHECK(mla.mla_q_a_res.d_packed == nullptr);
    CHECK(pw.layers[1].shared_gate.d_packed != nullptr);
    CHECK(pw.layers[1].shared_gate_res.d_packed == nullptr);
    pw.Free();
}

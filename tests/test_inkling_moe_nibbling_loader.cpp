// Nibbling loader-stage test. Converts the synthetic per-expert checkpoint
// and verifies the resident NVFP4 base + residual planes are uploaded and
// released, and that the Nibbling passport rejects Inkling-2-Small's
// log-scaling floor.
#include <catch2/catch_test_macros.hpp>

#include <cuda_runtime.h>

#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include <lsxcommon/index_layout.h>
#include <lsxcommon/inkling_moe_convert.h>
#include <lsxcommon/inkling_moe_load.h>

#include "../libs/lsxcommon/src/inkling_moe_nibbling_constants.h"
#include "test_inkling_moe_nibbling_fixture.h"

namespace fs = std::filesystem;
using namespace nibblingtest;

namespace {

lsxcommon::inkling::InklingTopology NibblingSyntheticTopology()
{
    namespace frozen = lsxcommon::inkling::nibbling::frozen;
    lsxcommon::inkling::InklingTopology top;
    top.layout = lsxcommon::kIndexLayout;
    top.source_model_type = frozen::kSourceModelType;
    top.num_layers = frozen::kLayers;
    top.hidden = frozen::kHidden;
    top.vocab = frozen::kVocab;
    top.unpadded_vocab = frozen::kBaseVocab;
    top.num_heads = frozen::kHeads;
    top.num_kv_heads = frozen::kKvHeads;
    top.head_dim = frozen::kHeadDim;
    top.d_rel = frozen::kDRel;
    top.rel_extent = frozen::kRelExtent;
    top.sliding_window = frozen::kSlidingWindow;
    top.conv_kernel = frozen::kConvKernel;
    top.attn_res_block = frozen::kAttnResBlock;
    top.num_experts = frozen::kExperts;
    top.top_k = frozen::kTopK;
    top.moe_intermediate = frozen::kMoeIntermediate;
    top.shared_experts = frozen::kSharedExperts;
    top.log_scaling_n_floor = frozen::kLogScaleFloor;
    top.full_layers.assign(frozen::kFullLayers.begin(),
                           frozen::kFullLayers.end());
    for (int l = 0; l < frozen::kLayers; ++l)
        if (!frozen::IsFullLayer(l)) top.sliding_layers.push_back(l);
    return top;
}

}  // namespace

TEST_CASE("nibbling loader uploads both resident NVFP4 planes",
          "[nibbling][load]")
{
    REQUIRE(std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY") != nullptr);
    const fs::path in = fs::temp_directory_path() / "nibbling_load_in";
    const fs::path out = fs::temp_directory_path() / "nibbling_load_out";
    fs::remove_all(in);
    fs::remove_all(out);
    fs::create_directories(in);
    WriteCheckpoint(in);
    auto st = lsxcommon::inkling::ConvertNibblingModel(in.string(),
                                                       out.string());
    if (!st.ok()) FAIL(st.ToString());

    lsxcommon::inkling::InklingTopology top;
    auto ts = lsxcommon::inkling::LoadInklingTopology(out.string(), top);
    if (!ts.ok()) FAIL(ts.ToString());
    CHECK(top.source_model_type == "inkling2_mm_model");
    CHECK(top.log_scaling_n_floor == 8192);
    CHECK(lsxcommon::inkling::NibblingTopologyMatchesFrozen(top));

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    lsxcommon::inkling::InklingPinnedWeights pw;
    pw.top = top;
    REQUIRE(lsxcommon::inkling::LoadInklingPinnedWeights(out.string(), pw,
                                                         stream));
    REQUIRE(pw.layers.size() == static_cast<size_t>(kLayers));
    for (int l = 0; l < kLayers; ++l) {
        const auto &lw = pw.layers[static_cast<size_t>(l)];
        CHECK(lw.wq_nvfp4.d_packed != nullptr);
        CHECK(lw.wq_res.d_packed != nullptr);
        CHECK(lw.wq.d == nullptr);
        CHECK(lw.wq_nvfp4.rows == kQDim);
        CHECK(lw.wq_nvfp4.cols == kHidden);
        CHECK(lw.wq_res.rows == lw.wq_nvfp4.rows);
        CHECK(lw.wq_res.cols == lw.wq_nvfp4.cols);
        CHECK(lw.wo_nvfp4.d_packed != nullptr);
        CHECK(lw.wo_res.d_packed != nullptr);
        CHECK(lw.attn_gate_nvfp4.d_packed != nullptr);
        CHECK(lw.attn_gate_res.d_packed != nullptr);
        if (lw.full) {
            CHECK(lw.ksconv_proj_nvfp4.d_packed != nullptr);
            CHECK(lw.ksconv_proj_res.d_packed != nullptr);
            CHECK(lw.vsconv_proj_nvfp4.d_packed != nullptr);
            CHECK(lw.vsconv_proj_res.d_packed != nullptr);
        }
    }
    const void *base_ptr = pw.layers[0].wq_nvfp4.d_packed;
    const void *res_ptr = pw.layers[0].wq_res.d_packed;
    lsxcommon::inkling::FreeInklingPinnedWeights(pw);
    CHECK(pw.layers.empty());
    CHECK(pw.resident_bytes == 0);
    cudaPointerAttributes attr{};
    const int base_rc = cudaPointerGetAttributes(&attr, base_ptr);
    const int base_type = attr.type;
    attr = cudaPointerAttributes{};
    const int res_rc = cudaPointerGetAttributes(&attr, res_ptr);
    const int res_type = attr.type;
    CHECK((base_rc == cudaErrorInvalidValue ||
           (base_rc == cudaSuccess && base_type == cudaMemoryTypeUnregistered)));
    CHECK((res_rc == cudaErrorInvalidValue ||
           (res_rc == cudaSuccess && res_type == cudaMemoryTypeUnregistered)));
    (void)cudaGetLastError();  // clear the expected invalid-pointer error
    cudaStreamDestroy(stream);
}

TEST_CASE("nibbling loader rejects a small-log-floor passport mismatch",
          "[nibbling][load]")
{
    auto top = NibblingSyntheticTopology();
    top.log_scaling_n_floor = 128000;
    CHECK_FALSE(lsxcommon::inkling::NibblingTopologyMatchesFrozen(top));
}
// GLM-5.4 converter E2E on a synthetic MXFP8 checkpoint.
#include <catch2/catch_test_macros.hpp>

#include "test_glm_moe_loop_fixture.h"

#include "lsxcommon/glm_moe_loop_convert.h"

#include "lsxcommon/schema.h"
#include "nvfp4_scale.h"

#include <simdjson.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace lsxcommon;

namespace {

float E2m1(int nib)
{
    static const float k[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                               2.0f, 3.0f, 4.0f, 6.0f};
    const float v = k[nib & 7];
    return (nib & 8) ? -v : v;
}

std::vector<float> DecodeNvfp4(const DenseNvfp4Record &r)
{
    int64_t n = 1;
    for (int64_t d : r.shape) n *= d;
    std::vector<float> out(static_cast<size_t>(n));
    const int64_t nb = (n + 15) / 16;
    for (int64_t b = 0; b < nb; ++b) {
        const float s = nvfp4::E4m3ToFloat(r.scales[static_cast<size_t>(b)]) *
                        r.global_scale;
        const int64_t base = b * 16;
        for (int64_t j = 0; j < 16 && base + j < n; ++j) {
            const int64_t i = base + j;
            const uint8_t byte = r.packed[static_cast<size_t>(i / 2)];
            const int nib = (i & 1) ? (byte >> 4) : (byte & 0xF);
            out[static_cast<size_t>(i)] = E2m1(nib) * s;
        }
    }
    return out;
}

float RelL2(const std::vector<float> &a, const std::vector<float> &b)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        num += d * d;
        den += static_cast<double>(b[i]) * b[i];
    }
    return den > 0.0 ? static_cast<float>(std::sqrt(num / den)) : 0.0f;
}

const DenseNvfp4Record *Find(const std::vector<DenseNvfp4Record> &recs,
                             const std::string &name)
{
    for (const auto &r : recs) {
        if (r.name == name) return &r;
        if (r.name.size() > name.size() &&
            r.name.compare(r.name.size() - name.size(), name.size(), name) ==
                0)
            return &r;
    }
    return nullptr;
}

std::string ReadText(const fs::path &p)
{
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

}  // namespace

TEST_CASE("glm-5.4 classifier recognizes the real tensor vocabulary",
          "[convert][glm_loop]")
{
    using lsxcommon::glm_moe_loop::ClassifyGlmLoopTensor;
    using lsxcommon::glm_moe_loop::LoopTensorKind;
    CHECK(ClassifyGlmLoopTensor("model.language_model.embed_tokens.weight").kind ==
          LoopTensorKind::Embed);
    CHECK(ClassifyGlmLoopTensor("model.language_model.layers.3.mlp.experts.7."
                                "down_proj.weight").kind ==
          LoopTensorKind::RoutedExpert);
    CHECK(ClassifyGlmLoopTensor("model.language_model.layers.78.eh_proj.weight")
              .kind == LoopTensorKind::Mtp);
    CHECK(ClassifyGlmLoopTensor("model.visual.blocks.0.attn.qkv.weight").kind ==
          LoopTensorKind::Visual);
    CHECK(ClassifyGlmLoopTensor("loop_region_gate_1_1.weight").kind ==
          LoopTensorKind::LoopGate);
    CHECK(ClassifyGlmLoopTensor("model.language_model.layers.26.self_attn."
                                "kv_b_proj.weight_scale_inv").kind ==
          LoopTensorKind::ScaleCompanion);
}

TEST_CASE("glm-5.4 converter writes the loop NVFP4 tree with residual planes",
          "[convert][glm_loop]")
{
    const fs::path src = fs::temp_directory_path() / "glm_loop_convert_src";
    const fs::path out = fs::temp_directory_path() / "glm_loop_convert_out";
    fs::remove_all(src);
    fs::remove_all(out);
    glmlooptest::BuildSyntheticCheckpoint(src);

    auto st = lsxcommon::glm_moe_loop::ConvertGlmLoopModel(src.string(), out);
    INFO(st.ToString());
    REQUIRE(st.ok());

    REQUIRE(fs::exists(out / "model.index.json"));
    REQUIRE(fs::exists(out / "pinned" / "global.arrow"));
    REQUIRE(fs::exists(out / "pinned" / "layer_0.arrow"));
    REQUIRE(fs::exists(out / "pinned" / "layer_0_nvfp4.arrow"));
    const auto raw0 = synthtest::TensorNamesIn(out / "pinned" / "layer_0.arrow");
    const auto has = [&](const std::string &n) {
        return std::find(raw0.begin(), raw0.end(), n) != raw0.end();
    };
    CHECK(has("model.language_model.layers.0.input_layernorm.weight"));
    CHECK(has("model.language_model.layers.0.self_attn.q_a_layernorm.weight"));
    CHECK(has("model.language_model.layers.0.self_attn.kv_a_layernorm.weight"));
    CHECK(has("model.language_model.layers.0.post_attention_layernorm.weight"));
    REQUIRE(fs::exists(out / "experts" / "layer_1" / "exp_0.arrow"));
    REQUIRE(fs::exists(out / "experts" / "layer_2" / "exp_3.arrow"));
    // Dense layer 0 and the MTP layer 3 have no routed experts.
    CHECK_FALSE(fs::exists(out / "experts" / "layer_0"));
    CHECK_FALSE(fs::exists(out / "experts" / "layer_3"));

    const std::string idx = ReadText(out / "model.index.json");
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(idx);
    simdjson::ondemand::document doc;
    REQUIRE(parser.iterate(pad).get(doc) == simdjson::SUCCESS);
    int64_t v = 0;
    REQUIRE(doc["layout"].get_int64().get(v) == simdjson::SUCCESS);
    CHECK(v == 2);
    REQUIRE(doc["num_layers"].get_int64().get(v) == simdjson::SUCCESS);
    CHECK(v == 3);
    REQUIRE(doc["num_experts_per_tok"].get_int64().get(v) ==
            simdjson::SUCCESS);
    CHECK(v == 2);
    REQUIRE(doc["effective_layers"].get_int64().get(v) == simdjson::SUCCESS);
    CHECK(v == 4);
    REQUIRE(doc["loop_prelude_layers"].get_int64().get(v) == simdjson::SUCCESS);
    CHECK(v == 1);
    REQUIRE(doc["loop_layers"].get_int64().get(v) == simdjson::SUCCESS);
    CHECK(v == 1);
    REQUIRE(doc["loop_cycles"].get_int64().get(v) == simdjson::SUCCESS);
    CHECK(v == 2);
    REQUIRE(doc["loop_coda_layers"].get_int64().get(v) == simdjson::SUCCESS);
    CHECK(v == 1);
    REQUIRE(doc["mtp_layer"].get_int64().get(v) == simdjson::SUCCESS);
    CHECK(v == 3);
    REQUIRE(doc["skipped_visual_tensors"].get_int64().get(v) ==
            simdjson::SUCCESS);
    CHECK(v == 1);

    auto batch = ReadRecordBatchFromFile(out / "pinned" / "layer_0_nvfp4.arrow");
    REQUIRE(batch.ok());
    auto recs = DenseNvfp4Schema::UnpackBatch(*batch);
    REQUIRE(recs.ok());
    const auto *base = Find(*recs, "self_attn.q_a_proj.weight");
    const auto *res = Find(*recs, "self_attn.q_a_proj.weight.res");
    REQUIRE(base != nullptr);
    REQUIRE(res != nullptr);
    CHECK(base->shape == std::vector<int64_t>{64, 64});
    CHECK(res->shape == base->shape);
    // The residual is a second NVFP4 plane, not a copy of the base.
    CHECK(res->packed != base->packed);

    // Source q_a values (the MXFP8 fixture is exact BF16-derived) must be
    // reconstructed better by base+res than by base alone.
    auto src_vals = glmlooptest::DecodeBf16(
        synthtest::MakeBf16Values(64 * 64, [](int64_t i) {
            const int64_t k = (i * 7 + 50 * 13) % 29;
            return static_cast<float>(k - 14) * 0.017f;
        }),
        64 * 64);
    // The fixture's q_a uses seed 50 + layer (50), as above.
    const auto dq_base = DecodeNvfp4(*base);
    const auto dq_res = DecodeNvfp4(*res);
    REQUIRE(dq_base.size() == src_vals.size());
    std::vector<float> sum(src_vals.size());
    for (size_t i = 0; i < src_vals.size(); ++i) sum[i] = dq_base[i] + dq_res[i];
    const float e0 = RelL2(dq_base, src_vals);
    const float e1 = RelL2(sum, src_vals);
    INFO("base relL2=" << e0 << " base+res=" << e1);
    CHECK(e0 > 0.0f);
    CHECK(e1 < e0 * 0.5f);

    // The derived kv_b split exists, so the loader never has to transpose on
    // the GPU: Wk^T for the absorbed query and Wv for the value projection.
    CHECK(Find(*recs, "self_attn.kv_b_proj.wk_t") != nullptr);
    CHECK(Find(*recs, "self_attn.kv_b_proj.wv") != nullptr);
    CHECK(Find(*recs, "self_attn.kv_b_proj.wk_t.res") != nullptr);
    CHECK(Find(*recs, "self_attn.kv_b_proj.wv.res") != nullptr);
}
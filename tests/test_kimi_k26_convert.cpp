// Kimi-K2.6 converter test (Model Ingestion Protocol steps 1-2).
//
// The converter is the family's (kimi_moe_convert.cpp). What this file pins is
// the K2.6 conversion contract:
//   * the resident MLA projections carry a real second NVFP4 plane
//     (w - dequant(base)), not a copy and not a renamed base;
//   * norms, router, dense MLP and the routed experts carry NO residual plane;
//   * the index records the choice, so a loader/VRAM estimate can tell a
//     base+residual tree from a legacy 4-bit-only one.
//
// Everything runs on a synthetic checkpoint (a real conversion in a test is
// forbidden: the `convert` label carries a bounded TIMEOUT).
#include <catch2/catch_test_macros.hpp>

#include <simdjson.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "test_kimi_moe_fixture.h"
#include "lsxcommon/kimi_moe_convert.h"
#include "nvfp4_scale.h"
#include "lsxcommon/schema.h"
#include "lsxstorage/artifact.h"

namespace fs = std::filesystem;

namespace {

using lsxcommon::TensorView;

const TensorView *Find(const std::vector<TensorView> &ts,
                       const std::string &name)
{
    for (const auto &t : ts)
        if (t.name == name) return &t;
    return nullptr;
}

float RelL2(const std::vector<float> &a, const std::vector<float> &b)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < b.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        num += d * d;
        den += static_cast<double>(b[i]) * b[i];
    }
    return den > 0.0 ? static_cast<float>(std::sqrt(num / den)) : 0.0f;
}

double IndexGlobalScale(const fs::path &index, const std::string &section,
                        int layer, const std::string &base)
{
    std::ifstream f(index);
    if (!f) return -1.0;
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(json);
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS) return -1.0;
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) return -1.0;
    simdjson::ondemand::object sec;
    if (root[section].get_object().get(sec) != simdjson::SUCCESS) return -1.0;
    const std::string want_layer = std::to_string(layer);
    for (auto lf : sec) {
        std::string_view lk;
        if (lf.unescaped_key().get(lk) != simdjson::SUCCESS) continue;
        if (lk != want_layer) continue;
        simdjson::ondemand::object bases;
        if (lf.value().get_object().get(bases) != simdjson::SUCCESS)
            return -1.0;
        for (auto bf : bases) {
            std::string_view bk;
            if (bf.unescaped_key().get(bk) != simdjson::SUCCESS) continue;
            if (bk != base) continue;
            double gs = -1.0;
            if (bf.value().get_double().get(gs) != simdjson::SUCCESS)
                return -1.0;
            return gs;
        }
    }
    return -1.0;
}

// Host decode of one Kimi plane (packed/scale records + index global scale).
std::vector<float> DecodePlane(const std::vector<TensorView> &ts,
                               const std::string &base,
                               const std::string &suffix, float gs)
{
    static const float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const TensorView *pk = Find(ts, base + suffix + "_packed");
    const TensorView *sc = Find(ts, base + suffix + "_scale");
    if (!pk || !sc || gs <= 0.0f) return {};
    const auto *pbytes = static_cast<const uint8_t *>(pk->data);
    const auto *sbytes = static_cast<const uint8_t *>(sc->data);
    const int64_t n = static_cast<int64_t>(pk->bytes) * 2;
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t byte = pbytes[i >> 1];
        const int nib = (i & 1) ? (byte >> 4) : (byte & 0x0F);
        const float mag = kMag[nib & 7] * ((nib & 8) ? -1.0f : 1.0f);
        const float scale =
            lsxcommon::nvfp4::E4m3ToFloat(sbytes[i >> 4]);
        out[static_cast<size_t>(i)] = mag * scale * gs;
    }
    return out;
}

// Smooth, NVFP4-imperfect source signal: base-only and base+residual must be
// distinguishable, otherwise the reconstruction assertion proves nothing.
float SourceValue(int64_t i)
{
    return 0.3f * std::sin(0.37f * static_cast<float>(i)) +
           0.15f * std::sin(1.9f * static_cast<float>(i));
}

} // namespace

TEST_CASE("Kimi-K2.6 conversion emits resident MLA base+residual planes",
          "[kimi_k26][convert][residual]")
{
    const fs::path in = fs::temp_directory_path() / "kimi_k26_conv_in";
    const fs::path out = fs::temp_directory_path() / "kimi_k26_conv_out";
    fs::remove_all(in);
    fs::remove_all(out);
    fs::create_directories(in);

    auto tensors = kimitest::BuildSyntheticKimiModel(3);
    // Re-seed the MLA projections with a smooth signal; the fixture's raw
    // 16-bit patterns are NaN/Inf-heavy and quantize to a flat plane.
    for (auto &t : tensors) {
        if (t.name.find(".self_attn.") == std::string::npos) continue;
        if (t.name.find("layernorm") != std::string::npos) continue;
        if (t.name.size() < 7 ||
            t.name.compare(t.name.size() - 7, 7, ".weight") != 0)
            continue;
        const int64_t n = static_cast<int64_t>(t.data.size() / 2);
        t.data = synthtest::MakeBf16Values(n, SourceValue);
    }
    kimitest::WriteKimiConfig(in);
    kimitest::WriteSafetensors(in, "model-00001-of-00001.safetensors",
                               tensors);
    kimitest::WriteKimiTokenizerFiles(in);

    lsxcommon::kimi::KimiConvertOptions opts;
    opts.residual_plane = true;
    const auto st = lsxcommon::kimi::ConvertKimiModel(in.string(), out, opts);
    INFO(st.ToString());
    REQUIRE(st.ok());

    // The codec-profile publish path runs ScanArtifactTree before it writes
    // artifact.fb; a tree that fails it is discarded after a full conversion.
    // Pin the same verdict here so a dtype/shape regression is caught on the
    // synthetic fixture, not after an hour of real quantization.
    const auto scan = lsx::storage::ScanArtifactTree(out, nullptr);
    for (const auto &problem : scan.problems) INFO(problem);
    CHECK(scan.ok);

    auto batch = lsxcommon::LoadTensorBatchViews(out / "pinned" /
                                                 "layer_1.arrow");
    REQUIRE(batch.ok());
    const auto &ts = batch->tensors;

    std::ifstream f(out / "model.index.json");
    const std::string index((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
    CHECK(index.find("\"residual\": true") != std::string::npos);
    CHECK(index.find("\"mla_nvfp4_res\"") != std::string::npos);

    const std::string p = "language_model.model.layers.1.";
    const std::vector<std::string> projs = {
        "self_attn.q_a_proj.weight", "self_attn.q_b_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_b_proj.weight",
        "self_attn.o_proj.weight"};
    for (const auto &base : projs) {
        const std::string full = p + base;
        INFO(full);
        REQUIRE(Find(ts, full + "_packed") != nullptr);
        REQUIRE(Find(ts, full + ".res_packed") != nullptr);
        REQUIRE(Find(ts, full + ".res_scale") != nullptr);
        CHECK(Find(ts, full + "_packed")->dtype == "NVFP4");
        CHECK(Find(ts, full + "_scale")->dtype == "F8_E4M3");
        CHECK(Find(ts, full + ".res_packed")->dtype == "NVFP4");
        CHECK(Find(ts, full + ".res_scale")->dtype == "F8_E4M3");

        // Index keys are classifier bases: "q_a_proj" (no self_attn. prefix,
        // no .weight suffix).
        std::string key = base.substr(std::string("self_attn.").size());
        if (key.size() > 7 &&
            key.compare(key.size() - 7, 7, ".weight") == 0)
            key.resize(key.size() - 7);
        const float gs_base = static_cast<float>(IndexGlobalScale(
            out / "model.index.json", "mla_nvfp4", 1, key));
        const float gs_res = static_cast<float>(IndexGlobalScale(
            out / "model.index.json", "mla_nvfp4_res", 1, key));
        REQUIRE(gs_base > 0.0f);
        REQUIRE(gs_res > 0.0f);
        const auto dq_base = DecodePlane(ts, full, "", gs_base);
        const auto dq_res = DecodePlane(ts, full, ".res", gs_res);
        REQUIRE(dq_base.size() == dq_res.size());
        std::vector<float> sum(dq_base.size());
        for (size_t i = 0; i < sum.size(); ++i)
            sum[i] = dq_base[i] + dq_res[i];
        std::vector<float> src(dq_base.size());
        for (size_t i = 0; i < src.size(); ++i)
            src[i] = SourceValue(static_cast<int64_t>(i));
        const float e_base = RelL2(dq_base, src);
        const float e_res = RelL2(sum, src);
        INFO("base relL2=" << e_base << " base+res=" << e_res);
        CHECK(e_base > 0.0f);
        CHECK(e_res < e_base * 0.5f);
    }

    // The residual plane is for the resident MLA projections only.
    for (const auto &t : ts) {
        INFO(t.name);
        CHECK(t.name.find("layernorm.weight.res") == std::string::npos);
        CHECK(t.name.find("mlp.gate.weight.res") == std::string::npos);
        CHECK(t.name.find("mlp.gate_proj.weight.res") == std::string::npos);
        CHECK(t.name.find("mlp.up_proj.weight.res") == std::string::npos);
        CHECK(t.name.find("mlp.down_proj.weight.res") == std::string::npos);
    }
    batch->keepalive.reset();
    fs::remove_all(in);
    fs::remove_all(out);
}

TEST_CASE("Kimi-K2.6 conversion without the option keeps the legacy layout",
          "[kimi_k26][convert][residual]")
{
    const fs::path in = fs::temp_directory_path() / "kimi_k26_legacy_in";
    const fs::path out = fs::temp_directory_path() / "kimi_k26_legacy_out";
    fs::remove_all(in);
    fs::remove_all(out);
    fs::create_directories(in);
    kimitest::WriteKimiConfig(in);
    kimitest::WriteSafetensors(in, "model-00001-of-00001.safetensors",
                               kimitest::BuildSyntheticKimiModel(3));
    kimitest::WriteKimiTokenizerFiles(in);

    const auto st = lsxcommon::kimi::ConvertKimiModel(in.string(), out);
    INFO(st.ToString());
    REQUIRE(st.ok());

    auto batch = lsxcommon::LoadTensorBatchViews(out / "pinned" /
                                                 "layer_1.arrow");
    REQUIRE(batch.ok());
    for (const auto &t : batch->tensors) {
        INFO(t.name);
        CHECK(t.name.find(".res_packed") == std::string::npos);
        CHECK(t.name.find(".res_scale") == std::string::npos);
    }
    std::ifstream f(out / "model.index.json");
    const std::string index((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
    CHECK(index.find("\"residual\": false") != std::string::npos);
    batch->keepalive.reset();
    fs::remove_all(in);
    fs::remove_all(out);
}

// Nibbling synthetic end-to-end converter test. Runs the full converter on a
// tiny legal per-expert checkpoint (LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1) and
// pins the Nibbling-specific layout: identity + 8192 log-scaling floor, dense
// NVFP4 base+residual planes, all-NVFP4 routed experts (including the MXFP8
// source layers), and w3 inheriting w1's global scale.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <lsxcommon/inkling_moe_convert.h>
#include <lsxcommon/schema.h>
#include <simdjson.h>

#include "../libs/lsxcommon/src/nvfp4_codec.h"
#include "../libs/lsxcommon/src/nvfp4_scale.h"
#include "test_inkling_moe_nibbling_fixture.h"

namespace fs = std::filesystem;
using namespace nibblingtest;

namespace {

std::string ReadFile(const fs::path &p)
{
    std::ifstream f(p);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

const lsxcommon::DenseNvfp4View *FindNvfp4(
    const lsxcommon::DenseNvfp4BatchViews &nv, const std::string &name)
{
    for (const auto &r : nv.records)
        if (r.name == name) return &r;
    return nullptr;
}

std::vector<float> DecodeNvfp4(const lsxcommon::DenseNvfp4View &v)
{
    size_t n = 1;
    for (int64_t i = 0; i < v.rank; ++i) n *= static_cast<size_t>(v.shape[i]);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        const int nib = (v.packed[i / 2] >> ((i & 1u) * 4)) & 0xF;
        const float scale =
            lsxcommon::nvfp4::E4m3ToFloat(v.scales[i / 16]);
        out[i] = lsxcommon::gpu::nvfp4::E2M1Value(nib) * scale *
                 v.global_scale;
    }
    return out;
}

double RelL2(const std::vector<float> &want,
             const std::vector<float> &got)
{
    REQUIRE(want.size() == got.size());
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = static_cast<double>(want[i]) - got[i];
        num += d * d;
        den += static_cast<double>(want[i]) * want[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

lsxcommon::PackedExpert ReadExpert(const fs::path &path)
{
    auto batch = lsxcommon::ReadRecordBatchFromFile(path);
    if (!batch.ok()) FAIL(batch.status().ToString());
    auto pe = lsxcommon::ExpertSchema::UnpackBatch(*batch, 16);
    if (!pe.ok()) FAIL(pe.status().ToString());
    return *pe;
}

}  // namespace

TEST_CASE("nibbling synthetic convert emits nvfp4 base+residual and all-nvfp4 experts",
          "[nibbling][convert]")
{
    // The MTP escape is an explicit allowlist of the release's root-level
    // MTP names; an unknown root tensor must still be an error, not ballast.
    CHECK(lsxcommon::inkling::ClassifyInklingTensor("fuse_weight").kind ==
          lsxcommon::inkling::InklingTensorKind::Mtp);
    CHECK(lsxcommon::inkling::ClassifyInklingTensor("layers.0.mlp.down_proj.weight")
              .kind == lsxcommon::inkling::InklingTensorKind::Mtp);
    CHECK(lsxcommon::inkling::ClassifyInklingTensor("markov_head.rnn_proj.weight")
              .kind == lsxcommon::inkling::InklingTensorKind::Mtp);
    CHECK(lsxcommon::inkling::ClassifyInklingTensor("mask_embed").kind ==
          lsxcommon::inkling::InklingTensorKind::Mtp);
    CHECK(lsxcommon::inkling::ClassifyInklingTensor("norm.weight").kind ==
          lsxcommon::inkling::InklingTensorKind::Mtp);
    CHECK(lsxcommon::inkling::ClassifyInklingTensor("mystery.weight").kind ==
          lsxcommon::inkling::InklingTensorKind::Unknown);

    REQUIRE(std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY") != nullptr);
    const fs::path in = fs::temp_directory_path() / "nibbling_synth_in";
    const fs::path out = fs::temp_directory_path() / "nibbling_synth_out";
    fs::remove_all(in);
    fs::remove_all(out);
    fs::create_directories(in);
    WriteCheckpoint(in);

    auto st = lsxcommon::inkling::ConvertNibblingModel(in.string(), out.string());
    if (!st.ok()) FAIL(st.ToString());

    // ── identity and the semantic delta survive into the index ───────────
    const std::string json = ReadFile(out / "model.index.json");
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(json).get(doc) == simdjson::SUCCESS);
    std::string_view model;
    REQUIRE(doc["model"].get_string().get(model) == simdjson::SUCCESS);
    CHECK(model == "Nibbling");
    std::string_view source_type;
    REQUIRE(doc["source_model_type"].get_string().get(source_type) ==
            simdjson::SUCCESS);
    CHECK(source_type == "inkling2_mm_model");
    int64_t log_floor = 0;
    REQUIRE(doc["log_scaling_n_floor"].get_int64().get(log_floor) ==
            simdjson::SUCCESS);
    CHECK(log_floor == 8192);
    bool residual = false;
    REQUIRE(doc["residual"].get_bool().get(residual) == simdjson::SUCCESS);
    CHECK(residual);

    int64_t skipped_mtp = 0;
    REQUIRE(doc["skipped_mtp_tensors"].get_int64().get(skipped_mtp) ==
            simdjson::SUCCESS);
    CHECK(skipped_mtp == 1);

    // ── every dense projection has base + residual; exclusions have neither ─
    auto nv = lsxcommon::LoadDenseNvfp4BatchViews(
        out / "pinned" / "layer_0_nvfp4.arrow");
    REQUIRE(nv.ok());
    for (const char *base : {"attn.wq_du.weight", "attn.wk_dv.weight",
                             "attn.wv_dv.weight", "attn.wo_ud.weight",
                             "attn.wr_du.weight", "attn.gate_attn.weight"}) {
        const std::string full = Layer(0, base);
        CHECK(FindNvfp4(*nv, full) != nullptr);
        CHECK(FindNvfp4(*nv, full + ".res") != nullptr);
    }
    CHECK(FindNvfp4(*nv, Layer(0, "mlp.gate.weight")) == nullptr);
    CHECK(FindNvfp4(*nv, Layer(0, "mlp.gate.weight.res")) == nullptr);
    CHECK(FindNvfp4(*nv, Layer(0, "attn.q_l2_clip.scale")) == nullptr);

    // ── residual is a real second plane, not a copy ───────────────────────
    const std::string wq = Layer(0, "attn.wq_du.weight");
    const auto *base = FindNvfp4(*nv, wq);
    const auto *res = FindNvfp4(*nv, wq + ".res");
    REQUIRE(base != nullptr);
    REQUIRE(res != nullptr);
    REQUIRE(base->rank == res->rank);
    for (int64_t i = 0; i < base->rank; ++i) CHECK(base->shape[i] == res->shape[i]);
    REQUIRE(base->packed_bytes == res->packed_bytes);
    CHECK_FALSE(std::equal(base->packed, base->packed + base->packed_bytes,
                           res->packed));

    const std::vector<float> raw = SourceDenseF32(0, wq);
    REQUIRE(raw.size() == static_cast<size_t>(kQDim) * kHidden);
    const std::vector<float> base_v = DecodeNvfp4(*base);
    const std::vector<float> res_v = DecodeNvfp4(*res);
    std::vector<float> both(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) both[i] = base_v[i] + res_v[i];
    const double base_err = RelL2(raw, base_v);
    const double both_err = RelL2(raw, both);
    INFO("base relL2=" << base_err << " base+res relL2=" << both_err);
    CHECK(both_err * 2.0 < base_err);

    // ── w3 has no amax: it inherits w1's global scale, and it is not zero ──
    const auto expert = ReadExpert(out / "experts" / "layer_0" / "exp_0.arrow");
    CHECK(expert.w3_global_scale == expert.w1_global_scale);
    CHECK(expert.w3_global_scale > 0.0f);
    CHECK(expert.w1_global_scale > 0.0f);
    CHECK(expert.w2_global_scale > 0.0f);

    // ── MXFP8 source layers 4-5 are NVFP4 in the artifact ──────────────────
    for (int layer : {4, 5}) {
        const auto pe = ReadExpert(out / "experts" /
                                   ("layer_" + std::to_string(layer)) /
                                   "exp_0.arrow");
        CHECK(pe.dtype == "NVFP4");
        CHECK(pe.w1_packed.size() == static_cast<size_t>(kMoeInter) * kHidden / 2);
        CHECK(pe.w3_packed.size() == static_cast<size_t>(kMoeInter) * kHidden / 2);
        CHECK(pe.w2_packed.size() == static_cast<size_t>(kHidden) * kMoeInter / 2);
        CHECK(pe.w1_scales.size() ==
              static_cast<size_t>(kMoeInter) * (kHidden / 16));
        CHECK(pe.w2_scales.size() ==
              static_cast<size_t>(kHidden) * (kMoeInter / 16));
    }
}
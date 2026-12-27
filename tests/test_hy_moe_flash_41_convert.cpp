// Hy4.1-flash converter stage (Model Ingestion Protocol stages 1/2): the
// sibling checkpoint's real tensor inventory plus a synthetic end-to-end
// conversion exercising BF16 -> NVFP4, split kv_b, packed experts, and the
// second resident NVFP4 residual plane (`<name>.res`).
#include <catch2/catch_test_macros.hpp>

#include "hy_moe_flash_41_constants.h"
#include "lsxcommon/hy_moe_flash_convert.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/synthetic_geometry.h"
#include "test_hy_moe_flash_fixture.h"
#include "test_manifest_query_root.h"

#include "../libs/lsxcommon/src/nvfp4_codec.h"
#include "../libs/lsxcommon/src/nvfp4_scale.h"

#include <simdjson.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace hy4 = lsxcommon::hy4;
namespace hy41 = lsxcommon::hy41;

namespace {

std::string ReadAll(const fs::path &p)
{
    std::ifstream f(p, std::ios::binary);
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
        const float scale = lsxcommon::nvfp4::E4m3ToFloat(v.scales[i / 16]);
        out[i] = lsxcommon::gpu::nvfp4::E2M1Value(nib) * scale *
                 v.global_scale;
    }
    return out;
}

std::vector<float> SourceBf16F32(const fs::path &in, const std::string &name)
{
    auto model = lsxcommon::scan_directory(in.string());
    for (const auto &sh : model.shards)
        for (const auto &t : sh.tensors) {
            if (t.name != name) continue;
            REQUIRE(t.dtype == "BF16");
            auto raw = lsxcommon::ReadTensorData(in.string(), sh, t);
            REQUIRE(raw.size() == static_cast<size_t>(t.byte_size()));
            std::vector<float> out(raw.size() / 2);
            for (size_t i = 0; i < out.size(); ++i) {
                const uint16_t b = static_cast<uint16_t>(raw[i * 2]) |
                                   (static_cast<uint16_t>(raw[i * 2 + 1])
                                    << 8);
                const uint32_t u = static_cast<uint32_t>(b) << 16;
                std::memcpy(&out[i], &u, sizeof(float));
            }
            return out;
        }
    FAIL("source tensor absent: " << name);
    return {};
}

double RelL2(const std::vector<float> &want, const std::vector<float> &got)
{
    REQUIRE(want.size() == got.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = static_cast<double>(want[i]) - got[i];
        num += d * d;
        den += static_cast<double>(want[i]) * want[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

} // namespace

TEST_CASE("hy4.1 convert: the classifier covers every real tensor name",
          "[hy41][convert]")
{
    manifest_query::RequireSourceRoot();
    const fs::path index =
        manifest_query::SourceDirFor("hy4.1-flash") /
        "model.safetensors.index.json";
    if (!fs::exists(index))
        SKIP("Hy4.1-flash index not present at " + index.string());

    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(ReadAll(index)).get(doc) == simdjson::SUCCESS);
    simdjson::dom::object weight_map;
    REQUIRE(doc["weight_map"].get_object().get(weight_map) ==
            simdjson::SUCCESS);

    int unknown = 0, engram = 0, vision = 0, dfly = 0, experts = 0, dense = 0,
        raw = 0, globals = 0, total = 0, kv_b = 0;
    std::set<int> engram_layers, moe_layers;
    for (auto [name, file] : weight_map) {
        ++total;
        const auto p = hy4::ParseHy4Tensor(name);
        switch (p.kind) {
        case hy4::TensorKind::kUnknown: ++unknown; break;
        case hy4::TensorKind::kCutEngram:
            ++engram;
            engram_layers.insert(p.layer);
            break;
        case hy4::TensorKind::kCutVision: ++vision; break;
        case hy4::TensorKind::kCutDfly: ++dfly; break;
        case hy4::TensorKind::kExpertGateUp:
        case hy4::TensorKind::kExpertDown:
            ++experts;
            moe_layers.insert(p.layer);
            break;
        case hy4::TensorKind::kDenseNvfp4: ++dense; break;
        case hy4::TensorKind::kLayerRaw: ++raw; break;
        case hy4::TensorKind::kGlobalRaw: ++globals; break;
        }
        if (std::string_view(name).rfind("model.dfly_layers.", 0) != 0 &&
            std::string_view(name).find("kv_b_proj.weight") !=
                std::string_view::npos)
            ++kv_b;
    }
    CHECK(unknown == 0);
    CHECK(total == 1968);
    CHECK(engram_layers == std::set<int>{1, 11, 21, 31});
    CHECK(experts == 2 * 41);
    CHECK(moe_layers.size() == 41);
    CHECK(moe_layers.count(0) == 0);
    CHECK(kv_b == 42);
    CHECK(globals == 6);
    CHECK(vision == 441);
    // DFly2.1 grew the stripped drafter from 87 to 91 tensors.
    CHECK(dfly == 91);
    CHECK(engram == 164);
    CHECK(dense + raw == 1184);
}

TEST_CASE("hy4.1 convert: layer shapes come from the real config lists",
          "[hy41][convert]")
{
    manifest_query::RequireSourceRoot();
    const fs::path root = manifest_query::SourceDirFor("hy4.1-flash");
    if (!fs::exists(root / "config.json"))
        SKIP("Hy4.1-flash config not present at " + root.string());
    std::vector<hy4::LayerShape> shapes;
    std::string why;
    REQUIRE(hy4::ReadHy4LayerShapes(root.string(), shapes, why).ok());
    REQUIRE(shapes.size() == 42);
    int dsa = 0, moe = 0, engram = 0;
    for (int l = 0; l < 42; ++l) {
        const auto &s = shapes[static_cast<size_t>(l)];
        CHECK(s.is_dsa == hy41::IsDsa(l));
        CHECK(s.is_moe == hy41::IsMoeLayer(l));
        CHECK(s.heads == hy41::Heads(l));
        if (s.is_dsa) ++dsa;
        if (s.is_moe) ++moe;
        if (s.has_engram) ++engram;
    }
    CHECK(dsa == 12);
    CHECK(moe == 41);
    CHECK(engram == 4);
}

TEST_CASE("hy4.1 convert: synthetic E2E writes base + residual planes",
          "[hy41][convert]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const fs::path in = fs::temp_directory_path() / "lsx_hy41_convert_in";
    const fs::path out = fs::temp_directory_path() / "lsx_hy41_convert_out";
    fs::remove_all(in);
    fs::remove_all(out);
    hy4flash_test::WriteCheckpoint(in);

    hy4::Hy4ConvertOptions opts;
    opts.residual_plane = true;
    opts.model_name = "Hy4.1-flash";
    opts.model_type = "hy4.1-flash";
    auto st = hy4::ConvertHy4FlashModel(in.string(), out.string(), opts);
    INFO(st.ToString());
    REQUIRE(st.ok());

    const std::string idx = ReadAll(out / "model.index.json");
    simdjson::dom::parser parser;
    simdjson::dom::element doc;
    REQUIRE(parser.parse(idx).get(doc) == simdjson::SUCCESS);
    std::string_view model, mt;
    REQUIRE(doc["model"].get_string().get(model) == simdjson::SUCCESS);
    CHECK(model == "Hy4.1-flash");
    REQUIRE(doc["model_type"].get_string().get(mt) == simdjson::SUCCESS);
    CHECK(mt == "hy4.1-flash");
    bool residual = false;
    REQUIRE(doc["residual"].get_bool().get(residual) == simdjson::SUCCESS);
    CHECK(residual);
    int64_t residual_planes = 0;
    REQUIRE(doc["residual_planes"].get_int64().get(residual_planes) ==
            simdjson::SUCCESS);
    // 25 resident dense base records: layer 0 = 6 attn (kv_b split -> 7) + 3
    // dense FFN = 10; layer 1 = 7 attn + 3 indexer + 3 shared + 2 latent = 15.
    CHECK(residual_planes == 25);
    int64_t total_experts = 0;
    REQUIRE(doc["total_experts"].get_int64().get(total_experts) ==
            simdjson::SUCCESS);
    CHECK(total_experts == 4);

    // Layer 0 (SWA dense): every dense projection has a `.res` sibling.
    auto d0 = lsxcommon::LoadDenseNvfp4BatchViews(out / "pinned" /
                                                  "layer_000_nvfp4.arrow");
    REQUIRE(d0.ok());
    for (const char *n : {"self_attn.q_a_proj.weight",
                          "self_attn.q_b_proj.weight",
                          "self_attn.kv_a_proj_with_mqa.weight",
                          "self_attn.kv_b_proj.weight",
                          "self_attn.kv_b_proj.weight.value",
                          "self_attn.o_proj.weight",
                          "self_attn.linear_gate.weight",
                          "mlp.gate_proj.weight", "mlp.up_proj.weight",
                          "mlp.down_proj.weight"}) {
        const std::string full = std::string("model.layers.0.") + n;
        INFO(full);
        const auto *base_v = FindNvfp4(*d0, full);
        const auto *res_v = FindNvfp4(*d0, full + ".res");
        REQUIRE(base_v != nullptr);
        REQUIRE(res_v != nullptr);
        CHECK(base_v->packed_bytes == res_v->packed_bytes);
        CHECK(base_v->scale_bytes == res_v->scale_bytes);
        CHECK(res_v->global_scale != 0.0f);
    }
    // Raw tensors never gain a residual record.
    auto raw0 = synthtest::TensorNamesIn(out / "pinned" / "layer_000.arrow");
    CHECK(std::find(raw0.begin(), raw0.end(),
                    "model.layers.0.input_layernorm.weight") != raw0.end());
    for (const auto &r : raw0)
        CHECK(r.find(".res") == std::string::npos);

    // Layer 1 (DSA MoE): indexer + shared + latent projections all carry the
    // second plane; the split kv_b carries both.
    auto d1 = lsxcommon::LoadDenseNvfp4BatchViews(out / "pinned" /
                                                  "layer_001_nvfp4.arrow");
    REQUIRE(d1.ok());
    for (const char *n : {
             "self_attn.kv_b_proj.weight",
             "self_attn.kv_b_proj.weight.value",
             "self_attn.compressed_indexer.query_projection.weight",
             "self_attn.compressed_indexer.token_key_projection.weight",
             "self_attn.compressed_indexer.head_weight_projection.weight",
             "mlp.shared_experts.gate_proj.weight",
             "mlp.shared_experts.up_proj.weight",
             "mlp.shared_experts.down_proj.weight",
             "mlp.routed_expert_down_proj.weight",
             "mlp.routed_expert_up_proj.weight"}) {
        const std::string full = std::string("model.layers.1.") + n;
        INFO(full);
        CHECK(FindNvfp4(*d1, full) != nullptr);
        CHECK(FindNvfp4(*d1, full + ".res") != nullptr);
    }

    // Routed experts are single-plane NVFP4, never doubled.
    const fs::path exp0 = out / "experts" / "layer_1" / "exp_0.arrow";
    REQUIRE(fs::exists(exp0));
    auto pe_batch = lsxcommon::ReadRecordBatchFromFile(exp0);
    REQUIRE(pe_batch.ok());
    auto pe = lsxcommon::ExpertSchema::UnpackBatch(*pe_batch, 16);
    REQUIRE(pe.ok());
    CHECK(pe->dtype == "NVFP4");
    CHECK(pe->w1_packed.size() ==
          static_cast<size_t>(hy4flash_test::TestCfg().moe_inter *
                              hy4flash_test::TestCfg().latent / 2));
    CHECK(pe->w1_scales.size() ==
          static_cast<size_t>(hy4flash_test::TestCfg().moe_inter *
                              hy4flash_test::TestCfg().latent / 16));

    // The residual is a real second plane: base+res reconstructs the BF16
    // source at least 2x better than base alone.
    const std::string wq = "model.layers.0.self_attn.q_b_proj.weight";
    const auto *base_v = FindNvfp4(*d0, wq);
    const auto *res_v = FindNvfp4(*d0, wq + ".res");
    REQUIRE(base_v != nullptr);
    REQUIRE(res_v != nullptr);
    CHECK_FALSE(std::equal(base_v->packed,
                           base_v->packed + base_v->packed_bytes,
                           res_v->packed));
    const auto src = SourceBf16F32(in, wq);
    const auto bv = DecodeNvfp4(*base_v);
    const auto rv = DecodeNvfp4(*res_v);
    REQUIRE(src.size() == bv.size());
    std::vector<float> both(src.size());
    for (size_t i = 0; i < src.size(); ++i) both[i] = bv[i] + rv[i];
    const double base_err = RelL2(src, bv);
    const double both_err = RelL2(src, both);
    INFO("base relL2=" << base_err << " base+res relL2=" << both_err);
    CHECK(both_err * 2.0 < base_err);
    CHECK(base_err > 1e-3);

    // Ballast counted and absent from the pinned graph.
    int64_t eng = 0, vis = 0, df = 0;
    REQUIRE(doc["deferred"]["engram"].get_int64().get(eng) == simdjson::SUCCESS);
    REQUIRE(doc["deferred"]["vision"].get_int64().get(vis) == simdjson::SUCCESS);
    REQUIRE(doc["deferred"]["dfly"].get_int64().get(df) == simdjson::SUCCESS);
    CHECK(eng == 1);
    CHECK(vis == 1);
    CHECK(df == 1);
    auto global = synthtest::TensorNamesIn(out / "pinned" / "global.arrow");
    for (const auto &n : global)
        CHECK(n.rfind("vit.", 0) != 0);

    // Residual OFF: legacy 4-bit-only tree, no `.res` record anywhere.
    const fs::path out2 = fs::temp_directory_path() / "lsx_hy41_convert_out2";
    fs::remove_all(out2);
    hy4::Hy4ConvertOptions off;
    off.model_name = "Hy4.1-flash";
    off.model_type = "hy4.1-flash";
    auto st2 = hy4::ConvertHy4FlashModel(in.string(), out2.string(), off);
    INFO(st2.ToString());
    REQUIRE(st2.ok());
    const std::string idx2 = ReadAll(out2 / "model.index.json");
    CHECK(idx2.find("\"residual\": false") != std::string::npos);
    CHECK(idx2.find("\"residual_planes\": 0") != std::string::npos);
    auto nv2 = lsxcommon::LoadDenseNvfp4BatchViews(out2 / "pinned" /
                                                   "layer_000_nvfp4.arrow");
    REQUIRE(nv2.ok());
    for (const auto &r : nv2->records)
        CHECK(r.name.find(".res") == std::string::npos);

    std::error_code ec;
    fs::remove_all(in, ec);
    fs::remove_all(out, ec);
    fs::remove_all(out2, ec);
}

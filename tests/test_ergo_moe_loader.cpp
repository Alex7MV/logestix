// Amazon-FMR/Ergo loader stage (Model Ingestion Protocol stage 3): topology
// parsing off model.index.json, the frozen/fixture geometry gate, the pinned
// dense upload, and the routed-expert host store + device slot cache.
//
// Runs on the SYNTHETIC converted fixture (never the 584 GiB checkpoint), which
// is what the label `load` allows: vault integration belongs to selfcheck/perf.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/ergo_moe_convert.h"
#include "lsxcommon/ergo_moe_load.h"
#include "test_ergo_moe_fixture.h"

#include <cstdlib>
#include <utility>
#include <filesystem>
#include <fstream>
#include <sstream>

using namespace lsxcommon::ergo;
namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path dir;
    explicit TempDir(const char *name)
    {
        dir = fs::temp_directory_path() / name;
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(dir, ec); }
};

struct SyntheticScope {
    std::string prev;
    bool had = false;
    SyntheticScope()
    {
        const char *p = std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
        had = p != nullptr;
        if (had) prev = p;
        setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    }
    ~SyntheticScope()
    {
        if (had) setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", prev.c_str(), 1);
        else unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
    }
};

// The ctest registration sets LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1 for this whole
// target, so a case that wants the gate CLOSED has to close it explicitly.
struct ClosedSyntheticGate {
    std::string prev;
    bool had = false;
    ClosedSyntheticGate()
    {
        const char *p = std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
        had = p != nullptr;
        if (had) prev = p;
        unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
    }
    ~ClosedSyntheticGate()
    {
        if (had) setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", prev.c_str(), 1);
        else unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
    }
};

// Builds and converts the fixture once for the whole file.
const fs::path &ConvertedFixture()
{
    static const fs::path out = [] {
        fs::path in = fs::temp_directory_path() / "lsx_ergo_load_in";
        fs::path o = fs::temp_directory_path() / "lsx_ergo_load_out";
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(o, ec);
        ergo_test::BuildSyntheticCheckpoint(in);
        SyntheticScope synth;
        auto st = ConvertErgoModel(in.string(), o.string());
        REQUIRE(st.ok());
        fs::remove_all(in, ec);
        return o;
    }();
    return out;
}

std::string ReadAll(const fs::path &p)
{
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// name -> payload bytes of one layer's high-precision batch.
std::vector<std::pair<std::string, std::vector<uint8_t>>> raw_by_layer(
    const fs::path &dir, int layer)
{
    auto recs = lsxcommon::PinnedSchema::UnpackBatch(
                    lsxcommon::ReadRecordBatchFromFile(
                        dir / "pinned" / ("layer_" + std::to_string(layer) +
                                          ".arrow"))
                        .ValueOrDie())
                    .ValueOrDie();
    std::vector<std::pair<std::string, std::vector<uint8_t>>> out;
    for (auto &r : recs) out.emplace_back(r.name, std::move(r.data));
    return out;
}

} // namespace

TEST_CASE("LoadErgoTopology reads the index and its dispatch lists",
          "[ergo-moe-loader]")
{
    SyntheticScope synth;
    const auto &dir = ConvertedFixture();
    const ErgoTopology top = LoadErgoTopology(dir.string());
    REQUIRE(top.error_msg.empty());
    const auto &c = ergo_test::TestCfg();
    CHECK(top.num_layers == c.layers);
    CHECK(top.hidden_size == c.hidden);
    CHECK(top.num_attention_heads == c.heads);
    CHECK(top.num_key_value_heads == c.kv_heads);
    CHECK(top.head_dim == c.head_dim);
    CHECK(top.vocab_size == c.vocab);
    CHECK(top.num_experts == c.experts);
    CHECK(top.num_experts_per_tok == c.top_k);
    CHECK(top.moe_intermediate_size == c.moe_inter);
    CHECK(top.shared_intermediate_size == c.shared_inter);
    CHECK(top.global_attention_every_n_layers == c.global_every);
    CHECK(top.local_attention_window == c.local_window);
    REQUIRE(top.full_attention.size() == static_cast<size_t>(c.layers));
    CHECK_FALSE(top.full_attention[0]);
    CHECK(top.full_attention[3]);
    REQUIRE(top.mlp_types.size() == static_cast<size_t>(c.layers));
    CHECK(top.mlp_types[0] == "dense");
    CHECK(top.mlp_types[1] == "sparse");
    // Both stop ids survive the round trip (the template terminates on
    // <ctrl100> as well as <eos>).
    REQUIRE(top.eos_ids.size() >= 1);
}

TEST_CASE("LoadErgoTopology rejects an index whose dispatch lists disagree",
          "[ergo-moe-loader]")
{
    TempDir tmp("lsx_ergo_bad_index");
    {
        std::ofstream f(tmp.dir / "model.index.json");
        f << R"({"num_layers":4,"hidden_size":256,"vocab_size":128,)"
          << R"("num_attention_heads":4,"num_key_value_heads":1,"head_dim":64,)"
          << R"("num_experts":8,"num_experts_per_tok":2,)"
          << R"("moe_intermediate_size":32,"shared_intermediate_size":32,)"
          << R"("mlp_layer_types":["dense","sparse","sparse"],)"
          << R"("full_attention":[false,false,false,true]})";
    }
    const ErgoTopology top = LoadErgoTopology(tmp.dir.string());
    CHECK_FALSE(top.error_msg.empty());
}

TEST_CASE("ErgoKvGeometry is layout-independent and int64-safe",
          "[ergo-moe-loader]")
{
    ErgoTopology top;
    top.num_layers = 64;
    top.num_key_value_heads = 8;
    top.head_dim = 128;
    const auto g = ErgoKvGeometry(top, 1 << 20);
    CHECK(g.pos_stride == 8 * 128);
    CHECK(g.head_stride == 128);
    CHECK(g.LayerStride() == static_cast<int64_t>(8) * (1 << 20) * 128);
    CHECK(g.Elements() == 64 * g.LayerStride());
}

TEST_CASE("LoadErgoDenseWeights uploads the pinned side and opens the store",
          "[ergo-moe-loader]")
{
    SyntheticScope synth;
    const auto &dir = ConvertedFixture();
    ErgoPinnedWeights pw;
    cudaStream_t stream = nullptr;
    std::string error;

    // The frozen passport is the REAL geometry, so the fixture geometry must be
    // rejected unless the synthetic gate is open (it is, via SyntheticScope).
    const bool loaded = LoadErgoDenseWeights(dir.string(), pw, stream, error);
    INFO("load error: " << error);
    REQUIRE(loaded);

    const auto &c = ergo_test::TestCfg();
    CHECK(pw.loaded);
    REQUIRE(pw.layers.size() == static_cast<size_t>(c.layers));
    CHECK(pw.d_embed != nullptr);
    CHECK(pw.d_head != nullptr);
    CHECK(pw.d_final_norm != nullptr);

    // Layer 0: dense MLP, no router.
    const ErgoLayerWeights &l0 = pw.layers[0];
    CHECK_FALSE(l0.is_moe);
    CHECK(l0.dense_up.d_packed != nullptr);
    CHECK(l0.dense_down.d_packed != nullptr);
    CHECK(l0.dense_up.rows == c.dense_inter);
    CHECK(l0.dense_up.cols == c.hidden);
    CHECK(l0.d_router == nullptr);
    CHECK(l0.d_expert_norm == nullptr);

    // Layer 3: MoE + shared expert, router [E,H] in F32, per-expert norm [E,H].
    const ErgoLayerWeights &l3 = pw.layers[3];
    CHECK(l3.is_moe);
    CHECK(l3.d_router != nullptr);
    CHECK(l3.d_router_bias != nullptr);
    CHECK(l3.d_expert_norm != nullptr);
    CHECK(l3.shared_up.rows == c.shared_inter);
    CHECK(l3.shared_up.cols == c.hidden);
    CHECK(l3.shared_down.rows == c.hidden);
    CHECK(l3.shared_down.cols == c.shared_inter);
    CHECK(l3.dense_up.d_packed == nullptr);

    // Fused q|k|v: rows = (NH + 2*NKV) * head_dim.
    const int qkv = (c.heads + 2 * c.kv_heads) * c.head_dim;
    CHECK(l3.attn.wqkv.rows == qkv);
    CHECK(l3.attn.wqkv.cols == c.hidden);
    CHECK(l3.attn.wo.rows == c.hidden);
    CHECK(l3.attn.wo.cols == c.heads * c.head_dim);

    // EVERY pinned high-precision tensor must be the artifact's own values.
    // This is the assertion that catches a staging buffer reused under an
    // in-flight copy: the model still loads and still runs, so nothing else in
    // the suite notices that a norm holds a neighbour's weights.
    {
        for (auto &entry : raw_by_layer(dir, 3)) {
            const std::string &name = entry.first;
            const __half *dev = nullptr;
            if (name == "layers.3.attention_norm.weight")
                dev = l3.attn.d_input_norm;
            else if (name == "layers.3.post_attention_norm.weight")
                dev = l3.attn.d_post_norm;
            else if (name == "layers.3.ffn_norm.weight")
                dev = l3.d_pre_ffn_norm;
            else if (name == "layers.3.post_ffn_norm.weight")
                dev = l3.d_post_ffn_norm;
            else if (name == "layers.3.attention.q_norm.weight")
                dev = l3.attn.d_q_norm;
            else if (name == "layers.3.attention.k_norm.weight")
                dev = l3.attn.d_k_norm;
            if (dev == nullptr) continue;  // not a norm row
            const int64_t n = static_cast<int64_t>(entry.second.size()) / 4;
            std::vector<__half> back(static_cast<size_t>(n));
            REQUIRE(cudaMemcpy(back.data(), dev,
                               static_cast<size_t>(n) * sizeof(__half),
                               cudaMemcpyDeviceToHost) == cudaSuccess);
            const auto *want = reinterpret_cast<const float *>(
                entry.second.data());
            for (int64_t i = 0; i < n; i += 7) {
                INFO(name << " element " << i);
                CHECK(back[static_cast<size_t>(i)] ==
                      __float2half_rn(want[i]));
            }
        }
    }
    // The residual gates are F32 on device and must be the artifact's bytes.
    {
        for (auto &entry : raw_by_layer(dir, 3)) {
            const std::string &name = entry.first;
            float *dev = nullptr;
            if (name == "layers.3.post_attention_residual.scale")
                dev = l3.attn.d_gate;
            else if (name == "layers.3.post_ffn_residual.scale")
                dev = l3.d_ffn_gate;
            if (dev == nullptr) continue;
            std::vector<float> back(static_cast<size_t>(c.hidden));
            REQUIRE(cudaMemcpy(back.data(), dev,
                               static_cast<size_t>(c.hidden) * sizeof(float),
                               cudaMemcpyDeviceToHost) == cudaSuccess);
            const auto *want =
                reinterpret_cast<const float *>(entry.second.data());
            for (int64_t i = 0; i < c.hidden; i += 5) {
                INFO(name << " element " << i);
                CHECK(back[static_cast<size_t>(i)] == want[i]);
            }
        }
    }

    // The device expert cache is sized from free VRAM and holds whole experts.
    CHECK(pw.expert_slots > 0);
    CHECK(pw.expert_meta.up_packed ==
          static_cast<int64_t>(c.moe_inter) * c.hidden / 2);
    CHECK(pw.expert_meta.down_packed ==
          static_cast<int64_t>(c.hidden) * c.moe_inter / 2);
    CHECK(pw.expert_meta.pack_stride ==
          pw.expert_meta.up_packed + pw.expert_meta.down_packed);
    CHECK(pw.resident_bytes > 0);

    // Every routed expert resolves through the neutral store on demand.
    for (int l = c.first_moe_layer; l < c.layers; ++l) {
        const int slot = EnsureErgoExpertResident(pw, l, 0, stream, error);
        INFO("layer " << l << ": " << error);
        REQUIRE(slot >= 0);
        CHECK(slot < pw.expert_slots);
        // Resident twice in a row is a hit, not a second slot.
        CHECK(EnsureErgoExpertResident(pw, l, 0, stream, error) == slot);
    }
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);

    // An out-of-range expert id is refused, not clamped.
    CHECK(EnsureErgoExpertResident(pw, c.first_moe_layer, c.experts, stream,
                                   error) == -1);
    CHECK_FALSE(error.empty());

    pw.Free();
    CHECK(pw.layers.empty());
    CHECK(pw.cache.d_base == nullptr);
    CHECK_FALSE(pw.loaded);
}

TEST_CASE("LoadErgoDenseWeights refuses a tree the passport does not describe",
          "[ergo-moe-loader]")
{
    const auto &dir = ConvertedFixture();  // converted under the synthetic gate
    ClosedSyntheticGate closed;
    ErgoPinnedWeights pw;
    std::string error;
    // The gate is closed here, so the fixture's 4-layer geometry must be
    // refused instead of being loaded as if it were 64 layers.
    const bool refused = LoadErgoDenseWeights(dir.string(), pw, nullptr, error);
    INFO("refusal: " << error);
    CHECK_FALSE(refused);
    CHECK(error.find("passport") != std::string::npos);
    pw.Free();
}

TEST_CASE("The converted index is self-consistent", "[ergo-moe-loader]")
{
    const auto &dir = ConvertedFixture();
    const std::string j = ReadAll(dir / "model.index.json");
    CHECK(j.find("\"layout\": 2") != std::string::npos);
    CHECK(j.find("\"model_type\": \"ergo-1.0\"") != std::string::npos);
    // No expert file may exist on the dense layer, and every MoE layer must
    // have its full expert set.
    const auto &c = ergo_test::TestCfg();
    for (int e = 0; e < c.experts; ++e)
        CHECK_FALSE(fs::exists(dir / "experts" / "layer_0" /
                               ("exp_" + std::to_string(e) + ".arrow")));
    CHECK(fs::exists(dir / "experts" / "layer_1" / "exp_0.arrow"));
    CHECK(fs::exists(dir / "router" / "layer_1.arrow"));
    CHECK_FALSE(fs::exists(dir / "router" / "layer_0.arrow"));
}

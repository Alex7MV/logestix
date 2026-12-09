// Amazon-FMR/Ergo converter stage (Model Ingestion Protocol stages 1-2):
// config parsing, tensor classification, quantization policy, the exact
// MXFP4 -> NVFP4 repack, and a synthetic end-to-end conversion (label
// `convert`, bounded TIMEOUT — the frozen geometry gate is relaxed with
// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY so the fixture never touches the real
// 584 GiB checkpoint).
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/converter.h"
#include "lsxcommon/ergo_moe_convert.h"
#include "lsxcommon/safetensors_gpu.h"
#include "lsxcommon/schema.h"
#include "test_ergo_moe_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

using namespace lsxcommon::ergo;
namespace fs = std::filesystem;

namespace {

std::string ReadAll(const fs::path &p)
{
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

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

// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY for the scope of one test case.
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

// One record's bytes by suffix, from a DenseNvfp4 batch.
const lsxcommon::DenseNvfp4Record *FindNvfp4(
    const std::vector<lsxcommon::DenseNvfp4Record> &recs, const char *suffix)
{
    for (const auto &r : recs) {
        if (r.name.size() >= std::string(suffix).size() &&
            r.name.compare(r.name.size() - std::string(suffix).size(),
                           std::string(suffix).size(), suffix) == 0)
            return &r;
    }
    return nullptr;
}

const lsxcommon::TensorRecord *FindRaw(
    const std::vector<lsxcommon::TensorRecord> &recs, const char *suffix)
{
    for (const auto &r : recs) {
        if (r.name.size() >= std::string(suffix).size() &&
            r.name.compare(r.name.size() - std::string(suffix).size(),
                           std::string(suffix).size(), suffix) == 0)
            return &r;
    }
    return nullptr;
}

std::vector<float> DecodeNvfp4(const lsxcommon::DenseNvfp4Record &r)
{
    const int64_t n = r.shape[0] * r.shape[1];
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t byte = r.packed[static_cast<size_t>(i >> 1)];
        const int nib = (i & 1) ? (byte >> 4) : (byte & 0x0F);
        const float scale = lsxcommon::e4m3_to_float(
            r.scales[static_cast<size_t>(i >> 4)]) * r.global_scale;
        out[static_cast<size_t>(i)] = ergo_test::E2M1Value(nib) * scale;
    }
    return out;
}

// The fixture's `bf16(name, shape, seed)` maps flat element i to this value.
float Bf16PatternValue(int seed, int64_t i)
{
    const int64_t k = (i * 7 + seed * 13) % 23;
    return static_cast<float>(k - 11) * 0.011f;
}

double RelL2(const std::vector<float> &a, const std::vector<float> &b)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        num += d * d;
        den += static_cast<double>(b[i]) * b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

}  // namespace

TEST_CASE("ParseErgoConfig reads the Ergo fields and derives the hybrid pattern",
          "[ergo-moe-convert]")
{
    TempDir tmp("lsx_ergo_cfg");
    ergo_test::WriteConfig(tmp.dir);
    const auto top = ParseErgoConfig(tmp.dir.string());
    REQUIRE(top.error_msg.empty());
    const auto &c = ergo_test::TestCfg();
    CHECK(top.hidden_size == c.hidden);
    CHECK(top.num_layers == c.layers);
    CHECK(top.num_attention_heads == c.heads);
    CHECK(top.num_key_value_heads == c.kv_heads);
    CHECK(top.head_dim == c.head_dim);
    CHECK(top.rotary_dim == c.head_dim);  // no partial_rotary_factor
    CHECK(top.vocab_size == c.vocab);
    CHECK(top.moe_intermediate_size == c.moe_inter);
    CHECK(top.shared_intermediate_size == c.shared_inter);
    CHECK(top.dense_intermediate_size == c.dense_inter);
    CHECK(top.num_experts == c.experts);
    CHECK(top.num_experts_per_tok == c.top_k);
    CHECK(top.rms_norm_eps == Catch::Approx(1e-12));
    CHECK(top.rope_theta == Catch::Approx(1000000.0));
    CHECK(top.router_scaling_factor == Catch::Approx(c.router_scaling));
    CHECK(top.global_attention_every_n_layers == c.global_every);
    CHECK(top.local_attention_window == c.local_window);
    CHECK(top.first_moe_layer == c.first_moe_layer);
    CHECK(top.bos_token_id == 2);
    CHECK(top.eos_token_id == 1);
    CHECK(top.pad_token_id == 0);
    // generation_config.json adds <ctrl100> (248) as a second stop id.
    REQUIRE(top.eos_ids.size() == 2);
    CHECK(top.eos_ids[0] == 1);
    CHECK(top.eos_ids[1] == 248);

    // MLP dispatch: layer 0 dense, the rest sparse.
    REQUIRE(top.mlp_types.size() == static_cast<size_t>(c.layers));
    CHECK(top.mlp_types[0] == "dense");
    for (int l = 1; l < c.layers; ++l)
        CHECK(top.mlp_types[static_cast<size_t>(l)] == "sparse");

    // Hybrid attention: (l+1) % 4 == 0 -> full, no RoPE.
    REQUIRE(top.full_attention.size() == static_cast<size_t>(c.layers));
    for (int l = 0; l < c.layers; ++l)
        CHECK(top.full_attention[static_cast<size_t>(l)] ==
              ergo_test::IsFullAttention(l, c.global_every));
    CHECK_FALSE(top.full_attention[0]);
    CHECK_FALSE(top.full_attention[1]);
    CHECK_FALSE(top.full_attention[2]);
    CHECK(top.full_attention[3]);
}

TEST_CASE("ParseErgoConfig fails on a missing config", "[ergo-moe-convert]")
{
    const auto top = ParseErgoConfig("/nonexistent_dir_lsx_ergo");
    REQUIRE_FALSE(top.error_msg.empty());
}

TEST_CASE("ParseErgoConfig rejects a config whose num_dense_blocks exceeds the stack",
          "[ergo-moe-convert]")
{
    TempDir tmp("lsx_ergo_cfg_bad");
    {
        std::ofstream f(tmp.dir / "config.json");
        f << R"({"model_type":"ergo","hidden_size":256,"num_hidden_layers":4,)"
          << R"("num_attention_heads":4,"num_key_value_heads":1,"head_dim":64,)"
          << R"("vocab_size":128,"intermediate_size":32,"num_experts":8,)"
          << R"("num_experts_per_tok":2,"num_dense_blocks":9})"
          << "\n";
    }
    const auto top = ParseErgoConfig(tmp.dir.string());
    CHECK_FALSE(top.error_msg.empty());
}

TEST_CASE("Ergo tensor classification covers the checkpoint's real names",
          "[ergo-moe-convert]")
{
    using K = ErgoTensorKind;
    auto cl = [](const std::string &n) { return classify_ergo_tensor(n); };

    CHECK(cl("tok_embeddings.weight").kind == K::Embed);
    CHECK(cl("output.weight").kind == K::LmHead);
    CHECK(cl("norm.weight").kind == K::FinalNorm);

    // Every name below is spelled exactly as the shipped checkpoint spells it.
    CHECK(cl("layers.0.attention_norm.weight").kind == K::InputNorm);
    CHECK(cl("layers.7.post_attention_norm.weight").kind == K::PostAttnNorm);
    CHECK(cl("layers.7.ffn_norm.weight").kind == K::PreFfnNorm);
    CHECK(cl("layers.7.post_ffn_norm.weight").kind == K::PostFfnNorm);
    CHECK(cl("layers.7.post_attention_residual.scale").kind ==
          K::AttnResidualGate);
    CHECK(cl("layers.7.post_ffn_residual.scale").kind == K::FfnResidualGate);
    CHECK(cl("layers.7.attention.q_norm.weight").kind == K::AttnQNorm);
    CHECK(cl("layers.7.attention.k_norm.weight").kind == K::AttnKNorm);
    CHECK(cl("layers.7.attention.wqkv.weight").kind == K::AttnQkv);
    CHECK(cl("layers.7.attention.wo.weight").kind == K::AttnO);
    CHECK(cl("layers.7.attention.wqkv.weight").layer == 7);

    CHECK(cl("layers.0.feed_forward.up.weight").kind == K::DenseUp);
    CHECK(cl("layers.0.feed_forward.down.weight").kind == K::DenseDown);
    // The classifier is NAME-only (it does not know which layers are dense in
    // this config): the converter is what rejects a dense-MLP tensor on a
    // sparse layer, and its test covers that.
    CHECK(cl("layers.7.feed_forward.up.weight").kind == K::DenseUp);
    CHECK(cl("layers.7.feed_forward.gate_kernel").kind == K::RouterGate);
    CHECK(cl("layers.7.feed_forward.router_bias").kind == K::RouterBias);
    CHECK(cl("layers.7.feed_forward.shared_up_proj").kind == K::SharedUp);
    CHECK(cl("layers.7.feed_forward.shared_down_proj").kind == K::SharedDown);
    CHECK(cl("layers.7.feed_forward.shared_expert_output_norm.scale").kind ==
          K::SharedOutNorm);
    CHECK(cl("layers.7.feed_forward.expert_output_norm.scale").kind ==
          K::ExpertOutNorm);
    CHECK(cl("layers.7.feed_forward.up_proj").kind == K::ExpertUp);
    CHECK(cl("layers.7.feed_forward.up_proj_scale").kind == K::ExpertUpScale);
    CHECK(cl("layers.7.feed_forward.down_proj").kind == K::ExpertDown);
    CHECK(cl("layers.7.feed_forward.down_proj_scale").kind == K::ExpertDownScale);
    CHECK(cl("layers.7.feed_forward.up_proj").layer == 7);

    // The dense-MLP leaf and the MXFP4 expert leaf share no suffix confusion.
    CHECK(cl("layers.7.feed_forward.up_proj_scale").kind != K::ExpertUp);
    CHECK(cl("mtp.0.whatever.weight").kind == K::Unknown);
    CHECK(cl("totally.unknown.name").kind == K::Unknown);
}

TEST_CASE("Ergo quantization policy keeps norms, router and gates exact",
          "[ergo-moe-convert]")
{
    using K = ErgoTensorKind;
    for (K k : {K::AttnQkv, K::AttnO, K::DenseUp, K::DenseDown, K::SharedUp,
                K::SharedDown, K::ExpertUp, K::ExpertDown})
        CHECK(ergo_tensor_is_nvfp4(k));
    // Embed/head stay FP16 on purpose (phi-4 / gemma-4 rule: the head's row
    // error multiplies every logit).
    CHECK_FALSE(ergo_tensor_is_nvfp4(K::Embed));
    CHECK_FALSE(ergo_tensor_is_nvfp4(K::LmHead));
    // A 4-bit router swaps the expert set; the residual gate is a nonlinear mix
    // of the whole stream; the per-expert norm scale is applied in F32.
    for (K k : {K::FinalNorm, K::InputNorm, K::PostAttnNorm, K::PreFfnNorm,
                K::PostFfnNorm, K::AttnQNorm, K::AttnKNorm, K::RouterGate,
                K::RouterBias, K::AttnResidualGate, K::FfnResidualGate,
                K::ExpertOutNorm, K::SharedOutNorm, K::ExpertUpScale,
                K::ExpertDownScale, K::Unknown})
        CHECK_FALSE(ergo_tensor_is_nvfp4(k));

    for (K k : {K::ExpertUp, K::ExpertDown, K::ExpertUpScale, K::ExpertDownScale})
        CHECK(ergo_tensor_is_routed_expert(k));
    CHECK_FALSE(ergo_tensor_is_routed_expert(K::SharedUp));
    CHECK_FALSE(ergo_tensor_is_routed_expert(K::AttnQkv));
}

TEST_CASE("ErgoPassport matches the frozen constants header",
          "[ergo-moe-convert]")
{
    const auto g = ErgoPassport();
    CHECK(g.layers == 64);
    CHECK(g.hidden == 8192);
    CHECK(g.heads == 64);
    CHECK(g.kv_heads == 8);
    CHECK(g.head_dim == 128);
    CHECK(g.rotary_dim == 128);
    CHECK(g.vocab == 262144);
    CHECK(g.dense_intermediate == 32768);
    CHECK(g.moe_intermediate == 4096);
    CHECK(g.shared_intermediate == 8192);
    CHECK(g.num_experts == 256);
    CHECK(g.top_k == 8);
    CHECK(g.first_moe_layer == 1);
    CHECK(g.global_attention_every == 4);
    CHECK(g.local_window == 512);
    CHECK(g.rms_norm_eps == Catch::Approx(1e-12));
    CHECK(g.rope_theta == Catch::Approx(1000000.0));
    CHECK(g.routed_scaling_factor == Catch::Approx(2.8284271247461903));
}

TEST_CASE("ConvertErgoModel converts a synthetic checkpoint",
          "[ergo-moe-convert]")
{
    SyntheticScope synth;
    TempDir in("lsx_ergo_in");
    TempDir out("lsx_ergo_out");
    REQUIRE(ergo_test::BuildSyntheticCheckpoint(in.dir) > 0);

    auto st = ConvertErgoModel(in.dir.string(), out.dir.string());
    if (!st.ok()) WARN(st.ToString());
    REQUIRE(st.ok());

    const fs::path base = out.dir;
    const auto &c = ergo_test::TestCfg();

    // 1) Index: layout generation, identity, hybrid pattern, dispatch.
    {
        REQUIRE(fs::exists(base / "model.index.json"));
        const std::string j = ReadAll(base / "model.index.json");
        CHECK(j.find("\"model_type\": \"ergo-1.0\"") != std::string::npos);
        CHECK(j.find("\"num_experts\": " + std::to_string(c.experts)) !=
              std::string::npos);
        CHECK(j.find("\"hidden_size\": " + std::to_string(c.hidden)) !=
              std::string::npos);
        CHECK(j.find("\"global_attention_every_n_layers\": " +
                     std::to_string(c.global_every)) != std::string::npos);
        CHECK(j.find("\"local_attention_window\": " +
                     std::to_string(c.local_window)) != std::string::npos);
        CHECK(j.find("\"first_moe_layer\": 1") != std::string::npos);
        CHECK(j.find("\"bos_token_id\": 2") != std::string::npos);
        CHECK(j.find("\"eos_token_id\": 1") != std::string::npos);
        // The full-attention layer list is written out, not re-derived by the
        // loader: a single `layer_types` assumption is how a hybrid decodes
        // garbage.
        CHECK(j.find("\"full_attention\": [false,false,false,true]") !=
              std::string::npos);
        CHECK(j.find("\"vram\"") != std::string::npos);
    }

    // 2) Attention projections NVFP4 (one fused wqkv including k and v).
    {
        auto recs = lsxcommon::DenseNvfp4Schema::UnpackBatch(
                        lsxcommon::ReadRecordBatchFromFile(
                            base / "pinned" / "layer_3_nvfp4.arrow")
                            .ValueOrDie())
                        .ValueOrDie();
        const auto *qkv = FindNvfp4(recs, "attention.wqkv.weight");
        REQUIRE(qkv != nullptr);
        const int64_t rows = (c.heads + 2 * c.kv_heads) * c.head_dim;
        CHECK(qkv->shape == std::vector<int64_t>{rows, c.hidden});
        CHECK(static_cast<int64_t>(qkv->packed.size()) == rows * c.hidden / 2);
        CHECK(static_cast<int64_t>(qkv->scales.size()) ==
              rows * c.hidden / 16);
        const auto *wo = FindNvfp4(recs, "attention.wo.weight");
        REQUIRE(wo != nullptr);
        CHECK(wo->shape == std::vector<int64_t>{c.hidden, c.heads * c.head_dim});
    }

    // 3) Dense-MLP layer 0 carries up/down; MoE layers carry the shared pair.
    {
        auto dense = lsxcommon::DenseNvfp4Schema::UnpackBatch(
                         lsxcommon::ReadRecordBatchFromFile(
                             base / "pinned" / "layer_0_nvfp4.arrow")
                             .ValueOrDie())
                         .ValueOrDie();
        REQUIRE(FindNvfp4(dense, "feed_forward.up.weight") != nullptr);
        REQUIRE(FindNvfp4(dense, "feed_forward.down.weight") != nullptr);
        CHECK(FindNvfp4(dense, "feed_forward.shared_up_proj") == nullptr);

        auto moe = lsxcommon::DenseNvfp4Schema::UnpackBatch(
                       lsxcommon::ReadRecordBatchFromFile(
                           base / "pinned" / "layer_3_nvfp4.arrow")
                           .ValueOrDie())
                       .ValueOrDie();
        CHECK(FindNvfp4(moe, "feed_forward.up.weight") == nullptr);
        const auto *shared_up =
            FindNvfp4(moe, "feed_forward.shared_up_proj");
        const auto *shared_down =
            FindNvfp4(moe, "feed_forward.shared_down_proj");
        REQUIRE(shared_up != nullptr);
        REQUIRE(shared_down != nullptr);
        // The source tensors are [in, out] (vLLM `_transpose_in_out`), while
        // RunLsxNvfp4Gemm consumes [N=out, K=in]. Merely quantizing the
        // checkpoint bytes would keep [in,out] and silently transpose the
        // matrix product; the fixture dimensions make the two differ.
        CHECK(shared_up->shape == std::vector<int64_t>{c.shared_inter, c.hidden});
        CHECK(shared_down->shape == std::vector<int64_t>{c.hidden, c.shared_inter});

        // Shape alone would not catch a transpose that only rewrites the shape
        // metadata; compare the dequantized values against the transpose too.
        const auto up = DecodeNvfp4(*shared_up);
        const auto down = DecodeNvfp4(*shared_down);
        std::vector<float> up_t(static_cast<size_t>(c.shared_inter) * c.hidden);
        std::vector<float> down_t(static_cast<size_t>(c.hidden) *
                                  c.shared_inter);
        std::vector<float> up_flat(up_t.size()), down_flat(down_t.size());
        for (int in = 0; in < c.hidden; ++in) {
            for (int out = 0; out < c.shared_inter; ++out) {
                up_t[static_cast<size_t>(out) * c.hidden + in] =
                    Bf16PatternValue(140 + 3, in * c.shared_inter + out);
            }
        }
        for (int in = 0; in < c.shared_inter; ++in) {
            for (int out = 0; out < c.hidden; ++out) {
                down_t[static_cast<size_t>(out) * c.shared_inter + in] =
                    Bf16PatternValue(150 + 3, in * c.hidden + out);
            }
        }
        for (size_t i = 0; i < up_flat.size(); ++i)
            up_flat[i] = Bf16PatternValue(140 + 3, static_cast<int64_t>(i));
        for (size_t i = 0; i < down_flat.size(); ++i)
            down_flat[i] = Bf16PatternValue(150 + 3, static_cast<int64_t>(i));
        const double up_err = RelL2(up, up_t);
        const double down_err = RelL2(down, down_t);
        INFO("shared up transpose relL2 " << up_err);
        INFO("shared down transpose relL2 " << down_err);
        CHECK(up_err < 0.15);
        CHECK(down_err < 0.15);
        CHECK(up_err * 2.0 < RelL2(up, up_flat));
        CHECK(down_err * 2.0 < RelL2(down, down_flat));
    }

    // 4) High-precision per-layer tensors stay raw, with their own dtypes.
    {
        auto recs = lsxcommon::PinnedSchema::UnpackBatch(
                        lsxcommon::ReadRecordBatchFromFile(
                            base / "pinned" / "layer_3.arrow")
                            .ValueOrDie())
                        .ValueOrDie();
        // 4 norms + q/k norm + 2 residual gates + shared/expert out-norm.
        CHECK(recs.size() == 10);
        const auto *gate = FindRaw(recs, "post_attention_residual.scale");
        REQUIRE(gate != nullptr);
        CHECK(gate->dtype == "F32");
        CHECK(static_cast<int64_t>(gate->data.size()) ==
              static_cast<int64_t>(c.hidden) * 4);
        // The suffix lookup must be the EXACT name: "expert_output_norm.scale"
        // is also the tail of "shared_expert_output_norm.scale" (which is
        // [H], not [E,H]) — a suffix match silently compares the wrong tensor.
        const lsxcommon::TensorRecord *eon = nullptr;
        for (const auto &r : recs)
            if (r.name == "layers.3.feed_forward.expert_output_norm.scale")
                eon = &r;
        REQUIRE(eon != nullptr);
        CHECK(eon->dtype == "F32");
        CHECK(eon->shape == std::vector<int64_t>{c.experts, c.hidden});
        CHECK(static_cast<int64_t>(eon->data.size()) ==
              static_cast<int64_t>(c.experts) * c.hidden * 4);
        CHECK(FindRaw(recs, "attention.q_norm.weight") != nullptr);
        CHECK(FindRaw(recs, "post_ffn_residual.scale") != nullptr);
    }

    // 5) Router: the (in, out) source becomes an [E, H] F32 record — the
    // transpose is the one thing a reader cannot recover from the shape, so it
    // is compared element by element — plus the F32 bias.
    {
        auto recs = lsxcommon::PinnedSchema::UnpackBatch(
                        lsxcommon::ReadRecordBatchFromFile(
                            base / "router" / "layer_3.arrow")
                            .ValueOrDie())
                        .ValueOrDie();
        REQUIRE(recs.size() == 2);
        const auto *g = FindRaw(recs, "gate_kernel");
        REQUIRE(g != nullptr);
        CHECK(g->dtype == "F32");
        CHECK(g->shape == std::vector<int64_t>{c.experts, c.hidden});
        REQUIRE(static_cast<int64_t>(g->data.size()) ==
                static_cast<int64_t>(c.experts) * c.hidden * 4);
        const float *v = reinterpret_cast<const float *>(g->data.data());
        for (int e = 0; e < c.experts; ++e)
            for (int i = 0; i < c.hidden; i += 7)
                CHECK(v[e * c.hidden + i] ==
                      Catch::Approx(ergo_test::RouterKernelValue(i, e))
                          .margin(1e-3));
        const auto *b = FindRaw(recs, "router_bias");
        REQUIRE(b != nullptr);
        CHECK(b->dtype == "F32");
        CHECK(static_cast<int64_t>(b->data.size()) ==
              static_cast<int64_t>(c.experts) * 4);
    }

    // 6) Routed experts: w1 EMPTY (no gate projection), w2 = down, w3 = up,
    // MXFP4 nibbles copied verbatim and the E8M0 per-32 scales repacked into
    // two identical per-16 E4M3 bytes with the shift folded into global_scale.
    {
        for (int l = 0; l < c.layers; ++l) {
            const bool want = l >= c.first_moe_layer;
            for (int e = 0; e < c.experts; ++e)
                CHECK(fs::exists(base / "experts" /
                                 ("layer_" + std::to_string(l)) /
                                 ("exp_" + std::to_string(e) + ".arrow")) == want);
        }
        auto batch = lsxcommon::ReadRecordBatchFromFile(
                         base / "experts" / "layer_1" / "exp_0.arrow")
                         .ValueOrDie();
        auto pe = lsxcommon::ExpertSchema::UnpackBatch(batch).ValueOrDie();
        const int64_t up_numel =
            static_cast<int64_t>(c.moe_inter) * c.hidden;
        const int64_t down_numel = up_numel;
        // ExpertSchema carries no shape columns: the byte counts pin the
        // geometry the loader derives from the passport, and an EMPTY w1 is how
        // a non-gated relu^2 expert avoids paying for a gate plane it has no
        // weights for.
        CHECK(pe.w1_packed.empty());
        CHECK(pe.w1_scales.empty());
        REQUIRE(static_cast<int64_t>(pe.w3_packed.size()) == up_numel / 2);
        REQUIRE(static_cast<int64_t>(pe.w2_packed.size()) == down_numel / 2);
        REQUIRE(static_cast<int64_t>(pe.w3_scales.size()) == up_numel / 16);
        REQUIRE(static_cast<int64_t>(pe.w2_scales.size()) == down_numel / 16);

        // The fixture's E8M0 window is [120, 123] — a 4-step spread — so this
        // tensor takes the EXACT repack: nibbles verbatim, each per-32 exponent
        // remapped onto two identical per-16 E4M3 bytes with the shift folded
        // into global_scale (m = b_min - 121 = -1, so global_scale = 2^-1).
        CHECK(pe.w3_global_scale == Catch::Approx(0.5f));
        CHECK(pe.w2_global_scale == Catch::Approx(0.5f));
        for (int64_t i = 0; i < up_numel / 2; i += 97)
            CHECK(pe.w3_packed[static_cast<size_t>(i)] ==
                  ergo_test::Mxfp4NibbleByte(i));
        for (int64_t i = 0; i < down_numel / 2; i += 89)
            CHECK(pe.w2_packed[static_cast<size_t>(i)] ==
                  ergo_test::Mxfp4NibbleByte(i));
        for (int64_t blk = 0; blk < up_numel / 32; ++blk) {
            const uint8_t src = ergo_test::Mxfp4ScaleByte(blk);
            const uint8_t want = static_cast<uint8_t>((src - 119) << 3);
            CHECK(pe.w3_scales[static_cast<size_t>(2 * blk)] == want);
            CHECK(pe.w3_scales[static_cast<size_t>(2 * blk + 1)] == want);
        }
        // Value-level check of the exact path: dequantizing the converted
        // record reproduces the source element bit-for-bit.
        {
            std::vector<uint8_t> e8m0(static_cast<size_t>(up_numel / 32));
            for (size_t i = 0; i < e8m0.size(); ++i)
                e8m0[i] = ergo_test::Mxfp4ScaleByte(static_cast<int64_t>(i));
            for (int64_t j = 0; j < up_numel; j += 4099) {
                const uint8_t nib = ergo_test::Mxfp4NibbleAt(j);
                const float scale =
                    lsxcommon::e4m3_to_float(
                        pe.w3_scales[static_cast<size_t>(j / 16)]) *
                    pe.w3_global_scale;
                const double got =
                    static_cast<double>(ergo_test::E2M1Value(nib)) * scale;
                INFO("element " << j);
                CHECK(got == Catch::Approx(ergo_test::Mxfp4ValueAt(
                                               std::vector<uint8_t>(),
                                               e8m0, j))
                                  .margin(1e-30));
            }
        }
    }

    // 7) Embed + head + final norm carry the PROFILE's planes, not an ad-hoc
    //    dtype: "dense.residual" is BF16 and "norm" is F32. A tree that spelled
    //    either as FP16 fails the artifact emitter's codec-mask cross-check
    //    (`the tree holds more planes than the profile declares`), which is how
    //    this was caught on the real 586 GB conversion.
    {
        auto recs = lsxcommon::PinnedSchema::UnpackBatch(
                        lsxcommon::ReadRecordBatchFromFile(
                            base / "pinned" / "global.arrow")
                            .ValueOrDie())
                        .ValueOrDie();
        REQUIRE(recs.size() == 3);
        for (const auto &r : recs) {
            if (r.name == "tok_embeddings.weight" ||
                r.name == "output.weight") {
                INFO(r.name);
                CHECK(r.dtype == "BF16");
                CHECK(static_cast<int64_t>(r.data.size()) ==
                      static_cast<int64_t>(c.vocab) * c.hidden * 2);
            } else {
                CHECK(r.name == "norm.weight");
                CHECK(r.dtype == "F32");
                CHECK(static_cast<int64_t>(r.data.size()) ==
                      static_cast<int64_t>(c.hidden) * 4);
            }
        }
        // The BF16 narrowing of the F32 embedding must be the nearest BF16:
        // compared against an independent round-to-nearest-even, not against
        // itself.
        const lsxcommon::TensorRecord *emb = nullptr;
        for (const auto &r : recs)
            if (r.name == "tok_embeddings.weight") emb = &r;
        REQUIRE(emb != nullptr);
        const uint16_t *bits = reinterpret_cast<const uint16_t *>(emb->data.data());
        for (int64_t i = 0; i < 64; ++i) {
            const float src = (static_cast<int64_t>(i * 5 + 3) % 17 - 8) * 0.004f;
            INFO("element " << i);
            CHECK(bits[i] == synthtest::FloatToBf16(src));
        }
    }

    // 8) Determinism: a second conversion produces a byte-identical index.
    {
        TempDir out2("lsx_ergo_out2");
        REQUIRE(ConvertErgoModel(in.dir.string(), out2.dir.string()).ok());
        CHECK(ReadAll(base / "model.index.json") ==
              ReadAll(out2.dir / "model.index.json"));
    }
}

TEST_CASE("A wide E8M0 spread falls back to requantize instead of shifting",
          "[ergo-moe-convert]")
{
    // THIS IS THE REAL CHECKPOINT'S CASE. Its routed experts carry E8M0
    // exponents over a 20-step window (bytes 102..122), which the pow2-E4M3 grid
    // an NVFP4 per-16 scale can express (13 steps) cannot represent exactly. The
    // failure mode this test exists to prevent is subtle and silent: an
    // "exact-looking" repack that shifts a whole 32-element block by a power of
    // two still produces plausible weights, plausible logits and fluent text.
    //
    // So: build a wide-spread expert, convert it, and assert the CONVERTED
    // values match the SOURCE values within the 4-bit error class — and that the
    // exact helper refuses it in the first place.
    using namespace lsxcommon;
    {
        // The helper's contract: false, outputs untouched, for a wide spread.
        std::vector<uint8_t> scales;
        float gs = -1.0f;
        // One scale byte per 32 elements == 16 packed bytes, so a 32-byte
        // payload carries two blocks and can express a SPREAD.
        std::vector<uint8_t> packed(32, 0x21);
        const std::vector<uint8_t> wide = {102, 122};   // 20-step spread
        const std::vector<uint8_t> narrow = {120, 123};  // 4-step spread
        auto wide_res = RepackMxfp4ToNvfp4(packed.data(), 32, wide.data(),
                                           wide.size(), scales, gs);
        REQUIRE(wide_res.ok());
        CHECK_FALSE(wide_res.ValueUnsafe());
        CHECK(scales.empty());
        CHECK(gs == -1.0f);
        auto narrow_res = RepackMxfp4ToNvfp4(packed.data(), 32, narrow.data(),
                                            narrow.size(), scales, gs);
        REQUIRE(narrow_res.ok());
        CHECK(narrow_res.ValueUnsafe());
        CHECK_FALSE(scales.empty());
        CHECK(gs > 0.0f);
        // A malformed payload (wrong scale count) is an ERROR, not a "false".
        CHECK_FALSE(RepackMxfp4ToNvfp4(packed.data(), 32, wide.data(), 7, scales,
                                       gs)
                        .ok());
    }

    // End to end: a fixture whose expert exponents span 21 steps.
    const auto &c = ergo_test::TestCfg();
    const int64_t up_numel = static_cast<int64_t>(c.moe_inter) * c.hidden;
    // Written directly rather than through ConvertErgoModel so the source bytes
    // stay in hand for the comparison below.
    std::vector<uint8_t> up_packed(static_cast<size_t>(up_numel / 2));
    std::vector<uint8_t> up_scales(static_cast<size_t>(up_numel / 32));
    for (size_t i = 0; i < up_packed.size(); ++i)
        up_packed[i] = ergo_test::Mxfp4NibbleByte(static_cast<int64_t>(i));
    for (size_t i = 0; i < up_scales.size(); ++i)
        up_scales[i] = ergo_test::Mxfp4WideScaleByte(static_cast<int64_t>(i));

    std::vector<uint8_t> out_packed, out_scales;
    float out_gs = 1.0f;
    // The converter's own choice: exact first, GPU requantize when refused.
    auto exact = RepackMxfp4ToNvfp4(up_packed.data(),
                                   static_cast<int64_t>(up_packed.size()),
                                   up_scales.data(),
                                   static_cast<int64_t>(up_scales.size()),
                                   out_scales, out_gs);
    REQUIRE(exact.ok());
    REQUIRE_FALSE(exact.ValueUnsafe());
    REQUIRE(lsxcommon::gpu::quantize_tensor_gpu(
        up_packed.data(), up_numel, "MXFP4", up_scales.data(),
        {c.moe_inter, c.hidden}, {c.moe_inter, c.hidden / 32}, out_packed,
        out_scales, out_gs));
    constexpr int64_t kBlock = 16;
    REQUIRE(static_cast<int64_t>(out_scales.size()) == up_numel / kBlock);
    REQUIRE(static_cast<int64_t>(out_packed.size()) == up_numel / 2);

    // Dequantize both sides and compare.
    double err2 = 0.0, src2 = 0.0, worst_rel = 0.0;
    std::vector<double> ratios;
    for (int64_t j = 0; j < up_numel; ++j) {
        const double want = ergo_test::Mxfp4ValueAt(up_packed, up_scales, j);
        const uint8_t byte = out_packed[static_cast<size_t>(j / 2)];
        const uint8_t nib = (j % 2) ? static_cast<uint8_t>(byte >> 4)
                                    : static_cast<uint8_t>(byte & 0x0F);
        const double got = static_cast<double>(ergo_test::E2M1Value(nib)) *
                           lsxcommon::e4m3_to_float(
                               out_scales[static_cast<size_t>(j / kBlock)]) *
                           out_gs;
        const double d = got - want;
        err2 += d * d;
        src2 += want * want;
        if (std::fabs(want) > 1e-3) {
            ratios.push_back(std::fabs(got / want));
            worst_rel = std::max(worst_rel, std::fabs(d / want));
        }
    }
    const double rel_l2 = std::sqrt(err2 / std::max(src2, 1e-30));
    INFO("rel L2 " << rel_l2 << ", worst relative error " << worst_rel);
    // 4-bit class: per-16 E4M3 scales + E2M1 levels. ~0.09 is the canonical
    // NVFP4 reconstruction error; anything near 1.0 would mean the plane is
    // mis-scaled, and a factor-of-two block shift would show up as a MEDIAN
    // ratio near 0.5 or 2.0 below.
    CHECK(rel_l2 < 0.12);
    CHECK(worst_rel < 0.65);
    // No systematic power-of-two shift: the median magnitude ratio is ~1.
    std::sort(ratios.begin(), ratios.end());
    const double median = ratios[ratios.size() / 2];
    INFO("median magnitude ratio " << median);
    CHECK(median > 0.9);
    CHECK(median < 1.1);
}

TEST_CASE("ConvertErgoModel rejects an unrecognised tensor",
          "[ergo-moe-convert]")
{
    SyntheticScope synth;
    TempDir in("lsx_ergo_bad");
    TempDir out("lsx_ergo_bad_out");
    ergo_test::BuildSyntheticCheckpoint(in.dir);
    // A tensor nobody classified is a hard error, never a silent skip.
    auto extra = synthtest::FakeTensor{
        "layers.1.mtp_head.weight", "BF16", {8, 8},
        synthtest::MakeBf16(64)};
    synthtest::WriteSafetensors(in.dir, "model-00003.safetensors", {extra});
    const auto st = ConvertErgoModel(in.dir.string(), out.dir.string());
    CHECK_FALSE(st.ok());
    CHECK(st.ToString().find("mtp_head") != std::string::npos);
}

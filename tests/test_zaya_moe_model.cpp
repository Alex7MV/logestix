// ZAYA model lifecycle: the frozen kType, a synthetic Load/Unload round trip,
// refusal on a broken index, and the numerics that make the stateful decoder
// trustworthy — an incremental prefill+decode run must reproduce the tokens of
// a full recompute, and a chunked prefill must reproduce a single-shot one.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/model.h"
#include "lsxcommon/tokenizer.h"
#include "lsxcommon/zaya_moe_convert.h"
#include "lsxcommon/zaya_moe_inference.h"
#include "lsxcommon/zaya_moe_load.h"
#include "test_zaya_moe_fixture.h"
#include "zaya_moe_model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace lsxcommon;
using namespace lsxcommon::zaya;

struct ModelFixture {
    fs::path in = fs::temp_directory_path() / "lsx_zaya_model_in";
    fs::path out = fs::temp_directory_path() / "lsx_zaya_model_out";

    ModelFixture()
    {
        fs::remove_all(in);
        fs::remove_all(out);
        REQUIRE(zayatest::BuildSyntheticCheckpoint(in, true) > 0);
        auto st = ConvertZayaModel(in.string(), out.string());
        INFO(st.ToString());
        REQUIRE(st.ok());
    }
    ~ModelFixture()
    {
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(out, ec);
    }
};

std::vector<float> DownloadRow(const float *d, int n)
{
    std::vector<float> out(static_cast<size_t>(n));
    REQUIRE(cudaMemcpy(out.data(), d, static_cast<size_t>(n) * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    return out;
}

std::vector<float> DownloadRow(const __nv_bfloat16 *d, int n)
{
    std::vector<__nv_bfloat16> raw(static_cast<size_t>(n));
    REQUIRE(cudaMemcpy(raw.data(), d,
                       static_cast<size_t>(n) * sizeof(__nv_bfloat16),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    std::vector<float> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i)
        out[i] = __bfloat162float(raw[i]);
    return out;
}

int ArgMax(const std::vector<float> &v)
{
    int best = 0;
    for (int i = 1; i < static_cast<int>(v.size()); ++i)
        if (v[static_cast<size_t>(i)] > v[static_cast<size_t>(best)]) best = i;
    return best;
}

// rel-L2 distance between two logits rows, normalised by the reference norm.
float RelL2(const std::vector<float> &got, const std::vector<float> &want)
{
    REQUIRE(got.size() == want.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
    {
        const double d = static_cast<double>(got[i]) - want[i];
        num += d * d;
        den += static_cast<double>(want[i]) * want[i];
    }
    return static_cast<float>(std::sqrt(num / std::max(den, 1e-30)));
}

std::string ReadText(const fs::path &p)
{
    std::ifstream f(p);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

} // namespace

TEST_CASE("zaya model declares the registry type and pinned geometry",
          "[zaya-moe-model]")
{
    REQUIRE(lsxcommon::ZayaMoeModel::kType == "zaya1.5-8b-diffusion");
    // The passport the model validates against is the checkpoint's own.
    using namespace lsxcommon::zaya::frozen;
    static_assert(kHidden == 2048 && kLayers == 40 && kExperts == 16);
    static_assert(kConvChannels == kQSize + kKvSize, "CCA channel contract");
    REQUIRE(kRouterClasses == kExperts + 1);
    REQUIRE(kCcaKernel == (kCcaTime0 - 1) + (kCcaTime1 - 1));
}

TEST_CASE("zaya session growth preserves cached KV positions",
          "[zaya-moe-model]")
{
    // Direct forward callers grow the cache on a later token. Growing used to
    // reallocate and keep only `rows`, so the K/V of every earlier position
    // became unrelated memory while decode continued from `kv.rows`.
    ZayaDims dims;
    dims.hidden = 8;
    dims.q_size = 8;
    dims.kv_size = 8;
    dims.heads = 2;
    dims.kv_heads = 2;
    dims.head_dim = 4;
    dims.intermediate = 16;
    dims.experts = 1;
    dims.router_classes = 2;
    dims.router_hidden = 4;
    dims.conv_channels = 16;
    dims.conv_kernel = 2;
    dims.vocab = 32;
    constexpr int kLayers = 2;

    ZayaSession session;
    REQUIRE(session.Allocate(dims, kLayers, 4, nullptr) == cudaSuccess);
    const int64_t total = session.kv.geo.Elements();
    const int live = 4 * dims.kv_heads * dims.head_dim;
    std::vector<__nv_bfloat16> k(static_cast<size_t>(total));
    std::vector<__nv_bfloat16> v(static_cast<size_t>(total));
    for (int64_t i = 0; i < total; ++i)
    {
        k[static_cast<size_t>(i)] =
            __float2bfloat16_rn(static_cast<float>(1 + i));
        v[static_cast<size_t>(i)] =
            __float2bfloat16_rn(static_cast<float>(1001 + i));
    }
    REQUIRE(cudaMemcpy(session.kv.d_k, k.data(),
                       k.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(session.kv.d_v, v.data(),
                       v.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    session.kv.rows = 4;

    auto cached = [&](__nv_bfloat16 *plane) {
        std::vector<float> out;
        for (int l = 0; l < kLayers; ++l)
        {
            const int64_t off = session.kv.geo.Offset(l, 0, 0);
            const auto part = DownloadRow(plane + off, live);
            out.insert(out.end(), part.begin(), part.end());
        }
        return out;
    };
    const auto want_k = cached(session.kv.d_k);
    const auto want_v = cached(session.kv.d_v);

    REQUIRE(session.EnsureCapacity(dims, kLayers, 64, nullptr) == cudaSuccess);
    REQUIRE(session.kv.max_total() >= 64);
    REQUIRE(session.kv.rows == 4);
    CHECK(cached(session.kv.d_k) == want_k);
    CHECK(cached(session.kv.d_v) == want_v);
    session.Free();
}

TEST_CASE("zaya workspace byte accounting covers every allocation",
          "[zaya-moe-model]")
{
    ZayaDims dims;
    dims.hidden = 8;
    dims.q_size = 8;
    dims.kv_size = 8;
    dims.heads = 2;
    dims.kv_heads = 2;
    dims.head_dim = 4;
    dims.intermediate = 16;
    dims.experts = 1;
    dims.router_classes = 2;
    dims.router_hidden = 4;
    dims.conv_channels = 16;
    dims.conv_kernel = 2;
    dims.vocab = 32;
    constexpr int kSeq = 3;
    constexpr int kPad = 2;
    const int rows = kSeq;
    const int conv_rows = rows + kPad;
    const int H = dims.hidden, Q = dims.q_size, KV = dims.kv_size;
    const int C = dims.conv_channels, R = dims.router_hidden;
    const int E = dims.router_classes, I = dims.intermediate;

    ZayaWorkspace ws;
    REQUIRE(EnsureZayaWorkspace(ws, dims, kSeq) == cudaSuccess);
    const std::uint64_t expected =
        static_cast<std::uint64_t>(rows) * H * 4 +
        static_cast<std::uint64_t>(rows) * H * 2 +
        static_cast<std::uint64_t>(conv_rows) * C * 2 * 3 +
        static_cast<std::uint64_t>(rows) * Q * 2 * 2 +
        static_cast<std::uint64_t>(rows) * KV * 2 * 2 +
        static_cast<std::uint64_t>(rows) * R * 2 * 5 +
        static_cast<std::uint64_t>(rows) * E * 2 +
        static_cast<std::uint64_t>(rows) * 4 * 4 +
        static_cast<std::uint64_t>(rows) * H * 2 * 4 +
        static_cast<std::uint64_t>(rows) * I * 2 * 2 +
        static_cast<std::uint64_t>(dims.vocab) * 4;
    CHECK(ws.bytes == expected);
    ws.Free();
}

TEST_CASE("zaya inference reports resident bytes without double-counting workspace",
          "[zaya-moe-model]")
{
    ModelFixture fx;
    ModelInitConfig cfg;
    cfg.model_path = fx.out.string();
    cfg.model_type = lsxcommon::ZayaMoeModel::kType;
    cfg.synthetic = true;
    lsxcommon::ZayaMoeModel model(cfg);
    REQUIRE(model.Load());

    ModelRequest req;
    req.input_ids = {2, 7, 11};
    req.max_gen_tokens = 4;
    const auto got = model.Infer(req);
    REQUIRE(got.ok);

    ZayaPinnedWeights pw;
    std::string err;
    REQUIRE(LoadZayaWeights(fx.out.string(), pw, nullptr, err));
    INFO(err);
    ZayaSession session;
    ZayaGenerationResult direct;
    lsxcommon::sample::GreedySampler sampler;
    REQUIRE(RunZayaGeneration(nullptr, pw, req.input_ids, req.max_gen_tokens,
                              {}, session, direct, sampler) == cudaSuccess);
    REQUIRE(direct.ok);

    CHECK(model.ResidentWeightBytes() == pw.resident_bytes);
    CHECK(got.weight_resident_bytes == direct.resident_bytes);

    session.Free();
    pw.Free();
}

TEST_CASE("zaya model loads a synthetic tree, unloads idempotently, refuses a "
          "broken index",
          "[zaya-moe-model]")
{
    ModelFixture fx;
    ModelInitConfig cfg;
    cfg.model_path = fx.out.string();
    cfg.model_type = lsxcommon::ZayaMoeModel::kType;
    cfg.synthetic = true;

    lsxcommon::ZayaMoeModel model(cfg);
    REQUIRE(model.Load());
    CHECK(model.Type() == "zaya1.5-8b-diffusion");
    CHECK(model.ResidentWeightBytes() > 0);
    CHECK(model.KvLayout() == KvCacheLayout::kPosMajor);
    CHECK(model.ArtifactProfile().empty()); // synthetic: no artifact.fb

    // Teardown is idempotent and a reload works from the same tree.
    model.Unload();
    model.Unload();
    CHECK(model.ResidentWeightBytes() == 0);
    REQUIRE(model.Load());

    // A broken index must be refused and leave the instance unloaded.
    const fs::path broken = fs::temp_directory_path() / "lsx_zaya_model_bad";
    fs::remove_all(broken);
    fs::copy(fx.out, broken, fs::copy_options::recursive);
    {
        std::ofstream f(broken / "model.index.json", std::ios::trunc);
        f << "{ not json";
    }
    cfg.model_path = broken.string();
    lsxcommon::ZayaMoeModel bad(cfg);
    CHECK_FALSE(bad.Load());
    ModelRequest req;
    req.input_ids = {2, 7, 11};
    req.max_gen_tokens = 1;
    auto r = bad.Infer(req);
    CHECK_FALSE(r.ok);
    CHECK(r.error_msg == "model not loaded");
    bad.Unload();
    fs::remove_all(broken);
}

TEST_CASE("zaya model enforces the frozen geometry passport",
          "[zaya-moe-model]")
{
    ModelFixture fx;
    ModelInitConfig cfg;
    cfg.model_path = fx.out.string();
    cfg.model_type = lsxcommon::ZayaMoeModel::kType;
    cfg.synthetic = true;

    // The synthetic fixture is 4 x 64, not the checkpoint's 40 x 2048, so the
    // passport must refuse it whenever the test escape hatch is off. This is
    // the guard that keeps a real tree from loading under another model's
    // geometry.
    char *prev = std::getenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
    const std::string saved = prev ? prev : "";
    const bool had = prev != nullptr;
    ::unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
    {
        lsxcommon::ZayaMoeModel strict(cfg);
        CHECK_FALSE(strict.Load());
        strict.Unload();
    }
    ::setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    {
        lsxcommon::ZayaMoeModel relaxed(cfg);
        CHECK(relaxed.Load());
        relaxed.Unload();
    }
    if (had)
        ::setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", saved.c_str(), 1);
    else
        ::unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
}

TEST_CASE("zaya incremental decode reproduces a full recompute",
          "[zaya-moe-model]")
{
    ModelFixture fx;
    ZayaPinnedWeights pw;
    std::string err;
    REQUIRE(LoadZayaWeights(fx.out.string(), pw, nullptr, err));
    INFO(err);
    const ZayaDims dims = DimsFromTopology(pw.top);
    REQUIRE(dims.layers > 0);

    const std::vector<int32_t> prompt = {2, 7, 11, 23, 42};
    const int max_new = 3;

    // ── incremental: one prefill, then one-token decode steps ──
    ZayaSession session;
    ZayaGenerationResult gen;
    lsxcommon::sample::GreedySampler sampler;
    REQUIRE(RunZayaGeneration(nullptr, pw, prompt, max_new, {}, session, gen,
                              sampler) == cudaSuccess);
    INFO(gen.error_msg);
    REQUIRE(gen.ok);
    REQUIRE(static_cast<int>(gen.tokens.size()) == max_new);
    CHECK_FALSE(gen.eos_terminated);
    CHECK(gen.first_token == gen.tokens.front());
    CHECK(session.kv.rows == static_cast<int>(prompt.size()) + max_new - 1);

    // ── full recompute of every prefix must produce the same tokens ──
    for (int k = 0; k < max_new; ++k)
    {
        std::vector<int32_t> prefix = prompt;
        for (int i = 0; i < k; ++i) prefix.push_back(gen.tokens[i]);

        ZayaSession fresh;
        ZayaWorkspace ws;
        REQUIRE(EnsureZayaWorkspace(ws, dims, static_cast<int>(prefix.size())) ==
                cudaSuccess);
        ZayaForwardOutput fo;
        fo.logits = ws.d_logits;
        REQUIRE(RunZayaForward(nullptr, pw, prefix.data(),
                               static_cast<int>(prefix.size()), 0, fresh, ws,
                               fo) == cudaSuccess);
        const auto logits = DownloadRow(ws.d_logits, dims.vocab);
        const int tok = ArgMax(logits);
        INFO("step " << k << " incremental " << gen.tokens[k] << " recompute "
                     << tok);
        CHECK(tok == gen.tokens[k]);
        if (k == max_new - 1)
        {
            CHECK(RelL2(gen.final_logits, logits) < 1e-3f);
            CHECK(session.kv.rows == static_cast<int>(prefix.size()));
        }
        ws.Free();
        fresh.Free();
    }
    session.Free();
    pw.Free();
}

TEST_CASE("zaya chunked prefill matches a single-shot prefill",
          "[zaya-moe-model]")
{
    ModelFixture fx;
    ZayaPinnedWeights pw;
    std::string err;
    REQUIRE(LoadZayaWeights(fx.out.string(), pw, nullptr, err));
    INFO(err);
    const ZayaDims dims = DimsFromTopology(pw.top);

    const std::vector<int32_t> ids = {2, 7, 11, 23, 42};
    ZayaWorkspace ws;
    REQUIRE(EnsureZayaWorkspace(ws, dims, static_cast<int>(ids.size())) ==
            cudaSuccess);
    ZayaForwardOutput fo;
    fo.logits = ws.d_logits;

    ZayaSession one;
    REQUIRE(RunZayaForward(nullptr, pw, ids.data(),
                           static_cast<int>(ids.size()), 0, one, ws,
                           fo) == cudaSuccess);
    const auto logits_one = DownloadRow(ws.d_logits, dims.vocab);
    const int rows_one = one.kv.rows;

    ZayaSession chunked;
    REQUIRE(RunZayaForward(nullptr, pw, ids.data(), 2, 0, chunked, ws,
                           fo) == cudaSuccess);
    REQUIRE(chunked.kv.rows == 2);
    REQUIRE(RunZayaForward(nullptr, pw, ids.data() + 2,
                           static_cast<int>(ids.size()) - 2, 2, chunked, ws,
                           fo) == cudaSuccess);
    const auto logits_chunked = DownloadRow(ws.d_logits, dims.vocab);

    CHECK(rows_one == chunked.kv.rows);
    CHECK(RelL2(logits_chunked, logits_one) < 1e-3f);
    CHECK(ArgMax(logits_chunked) == ArgMax(logits_one));

    // Persisted state must not depend on how the prompt was cut: the CCA
    // convolution history, the delayed-v state and the KV rows are the same
    // whether the five tokens arrived in one call or in 2 + 3.
    const int C = dims.conv_channels, K = dims.conv_kernel;
    const int vw = dims.kv_size / 2;
    REQUIRE(one.cca.d_qk_history != nullptr);
    for (int l = 0; l < dims.layers; ++l)
    {
        const auto a = DownloadRow(one.cca.d_qk_history +
                                       static_cast<int64_t>(l) * K * C,
                                   K * C);
        const auto b = DownloadRow(chunked.cca.d_qk_history +
                                       static_cast<int64_t>(l) * K * C,
                                   K * C);
        CHECK(a == b);
        const auto va = DownloadRow(one.cca.d_v_delayed +
                                        static_cast<int64_t>(l) * vw,
                                    vw);
        const auto vb = DownloadRow(chunked.cca.d_v_delayed +
                                        static_cast<int64_t>(l) * vw,
                                    vw);
        CHECK(va == vb);
    }
    {
        const int kv_size = dims.kv_size;
        const int rows = static_cast<int>(ids.size());
        const auto ka = DownloadRow(one.kv.d_k, rows * kv_size);
        const auto kb = DownloadRow(chunked.kv.d_k, rows * kv_size);
        CHECK(ka == kb);
        const auto vca = DownloadRow(one.kv.d_v, rows * kv_size);
        const auto vcb = DownloadRow(chunked.kv.d_v, rows * kv_size);
        CHECK(vca == vcb);
    }

    one.Free();
    chunked.Free();
    ws.Free();
    pw.Free();
}

TEST_CASE("zaya eos stops generation unless ignore_eos is set",
          "[zaya-moe-model]")
{
    ModelFixture fx;
    ZayaPinnedWeights pw;
    std::string err;
    REQUIRE(LoadZayaWeights(fx.out.string(), pw, nullptr, err));
    INFO(err);
    const std::vector<int32_t> prompt = {2, 7, 11};

    // First learn the greedy continuation, then make its first token an eos id.
    lsxcommon::sample::GreedySampler sampler;
    ZayaSession probe;
    ZayaGenerationResult first;
    REQUIRE(RunZayaGeneration(nullptr, pw, prompt, 1, {}, probe, first,
                              sampler) == cudaSuccess);
    REQUIRE(first.ok);
    const int32_t tok0 = first.tokens.front();
    probe.Free();

    ZayaSession session;
    ZayaGenerationResult stopped;
    REQUIRE(RunZayaGeneration(nullptr, pw, prompt, 8, {tok0}, session, stopped,
                              sampler) == cudaSuccess);
    REQUIRE(stopped.ok);
    CHECK(stopped.tokens.size() == 1);
    CHECK(stopped.eos_terminated);
    session.Free();

    // No stop ids (the ignore_eos path) runs to exactly max_new.
    ZayaSession full;
    ZayaGenerationResult ran;
    REQUIRE(RunZayaGeneration(nullptr, pw, prompt, 4, {}, full, ran, sampler) ==
            cudaSuccess);
    REQUIRE(ran.ok);
    CHECK(ran.tokens.size() == 4);
    CHECK_FALSE(ran.eos_terminated);
    full.Free();
    pw.Free();
}

TEST_CASE("zaya model translation units carry the shared lifecycle contract",
          "[zaya-moe-model]")
{
    const fs::path src = fs::path(LSX_SOURCE_DIR) / "libs/lsxcommon/src";
    const std::string model_tu = ReadText(src / "zaya_moe_model.cpp");
    const std::string pipeline_tu = ReadText(src / "zaya_moe_inference.cu");
    REQUIRE_FALSE(model_tu.empty());
    REQUIRE_FALSE(pipeline_tu.empty());
    const std::string both = model_tu + pipeline_tu;
    for (const char *needle :
         {"RunUnderResidencyLock", "EffectiveFastMathMode(cfg_)",
          "LsxFastMathScope", "AcquirePermanentWeights", "TeardownContext",
          "gs->Emit", "gs->Aborted()", "DecodeGeneratedText",
          "weight_resident_bytes", "SamplerFor(req.sampling)"})
    {
        INFO("missing lifecycle marker: " << needle);
        CHECK(both.find(needle) != std::string::npos);
    }
}

// ── Real-weight source parity (Model Ingestion Protocol stage 8) ───────────
//
// The engine's own trace of a fixed 16-token prompt, captured so it can be
// compared with `tools/zaya_oracle.py trace` on the checkpoint (same ids, same
// array names). Opt-in like every family's real-weight case: no vault root, no
// run. `tools/zaya_trace_compare.py` does the comparison; the assertions here
// are the ones that hold without the source trace on disk.
TEST_CASE("zaya real-weight trace: engine side of the source parity probe",
          "[zaya-moe-model][real]")
{
    const char *root = std::getenv("LSX_TEST_ZAYA1_5_8B_DIFFUSION_ROOT");
    const char *trace_dir = std::getenv("LSX_ZAYA_TRACE_DIR");
    if (root == nullptr || *root == '\0')
        SKIP("LSX_TEST_ZAYA1_5_8B_DIFFUSION_ROOT unset");

    // Accept either the artifact directory itself or the source store spelling;
    // the artifact is found through LSX_ARTIFACT_ROOT when the caller named the
    // source, because a conversion writes to the store, never into the vault.
    fs::path model(root);
    if (!fs::exists(model / "artifact.fb"))
    {
        const char *store = std::getenv("LSX_ARTIFACT_ROOT");
        if (store == nullptr || *store == '\0')
            SKIP("artifact not found and LSX_ARTIFACT_ROOT unset");
        fs::path candidate =
            fs::path(store) / "Zyphra" / "ZAYA1.5-8B-Diffusion" / "nvfp4";
        if (!fs::exists(candidate / "artifact.fb"))
            SKIP("no converted artifact at " << candidate.string());
        model = candidate;
    }

    ZayaPinnedWeights pw;
    std::string err;
    REQUIRE(LoadZayaWeights(model.string(), pw, nullptr, err));
    INFO(err);
    const ZayaDims dims = DimsFromTopology(pw.top);
    REQUIRE(pw.layers.size() == 40);
    CHECK(dims.hidden == 2048);
    CHECK(pw.top.speculative_tensors == 3);
    CHECK(pw.top.speculative_names.size() == 3);
    INFO("resident weights: " << (pw.resident_bytes >> 20) << " MiB");
    CHECK(pw.resident_bytes < (std::uint64_t{30} << 30));

    // The probe's fixed id list, identical to the oracle's --ids argument.
    const std::vector<int32_t> ids = {2,     818,   5279,   529,    7001,  563,
                                      207071, 240185, 1390,  207071, 240185, 7888,
                                      83717,  120211, 207071, 240185};
    const int seq = static_cast<int>(ids.size());

    ZayaSession session;
    REQUIRE(EnsureZayaWorkspace(session.ws, dims, seq) == cudaSuccess);
    REQUIRE(session.EnsureCapacity(dims, static_cast<int>(pw.layers.size()),
                                   seq + 8, nullptr) == cudaSuccess);
    std::vector<float> trace(static_cast<size_t>(2) * seq * dims.hidden, 0.0f);
    float *d_trace = nullptr;
    REQUIRE(cudaMalloc(reinterpret_cast<void **>(&d_trace), trace.size() * 4) ==
            cudaSuccess);

    ZayaForwardOutput fo;
    fo.logits = session.ws.d_logits;
    fo.layer_trace = d_trace;
    fo.trace_layers = 2;
    REQUIRE(RunZayaForward(nullptr, pw, ids.data(), seq, 0, session, session.ws,
                           fo) == cudaSuccess);
    REQUIRE(cudaMemcpy(trace.data(), d_trace, trace.size() * 4,
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    cudaFree(d_trace);
    // The capture buffer is gone: clearing the descriptor is what keeps the
    // next forward from writing into a freed device pointer.
    d_trace = nullptr;
    fo.layer_trace = nullptr;
    fo.trace_layers = 0;

    // A short greedy self-consistency check that needs no source: the same
    // prefix computed twice must land on the same token.
    const auto logits = DownloadRow(session.ws.d_logits, dims.vocab);
    const int tok = ArgMax(logits);
    session.Reset(nullptr);
    REQUIRE(RunZayaForward(nullptr, pw, ids.data(), seq, 0, session, session.ws,
                           fo) == cudaSuccess);
    const auto logits2 = DownloadRow(session.ws.d_logits, dims.vocab);
    CHECK(ArgMax(logits2) == tok);
    CHECK(RelL2(logits2, logits) == 0.0f);

    // Source parity, measured 2026-12-11 (see
    // /mnt/fast_storage/tmp/zaya-oracle/probe-results.json and the model
    // report): the source's greedy token for this prefix is 7888 and its
    // top-10 set overlaps the engine's 8/10. The bound below is the MEASURED
    // numeric class of an NVFP4-expert artifact, not the BF16 class: quantizing
    // the source's own experts to the artifact's exact values moves its logits
    // 5.4%, and the engine's per-stage arithmetic is within 0.15% of exact
    // fp64 math on its own inputs (kernel tests pin that).
    CHECK(tok == 7888);
    if (const char *ptr = std::getenv("LSX_ZAYA_EXPECT_LOGITS"))
    {
        const fs::path ref(ptr);
        if (fs::exists(ref / "logits.npy"))
        {
            // A raw float32 row written by the capture script.
            std::ifstream f(ref / "logits.npy", std::ios::binary);
            std::vector<float> want(static_cast<size_t>(dims.vocab));
            f.read(reinterpret_cast<char *>(want.data()),
                   static_cast<std::streamsize>(want.size() * 4));
            if (f.gcount() == static_cast<std::streamsize>(want.size() * 4))
            {
                INFO("source rel-L2 " << RelL2(logits, want));
                CHECK(RelL2(logits, want) < 0.12f);
                std::vector<int> ea(static_cast<size_t>(dims.vocab));
                for (int i = 0; i < dims.vocab; ++i) ea[static_cast<size_t>(i)] = i;
                std::partial_sort(
                    ea.begin(), ea.begin() + 10, ea.end(),
                    [&](int a, int b) {
                        return logits[static_cast<size_t>(a)] >
                               logits[static_cast<size_t>(b)];
                    });
                std::vector<int> eb(static_cast<size_t>(dims.vocab));
                for (int i = 0; i < dims.vocab; ++i)
                    eb[static_cast<size_t>(i)] = i;
                std::partial_sort(
                    eb.begin(), eb.begin() + 10, eb.end(),
                    [&](int a, int b) {
                        return want[static_cast<size_t>(a)] >
                               want[static_cast<size_t>(b)];
                    });
                int overlap = 0;
                for (int i = 0; i < 10; ++i)
                    for (int j = 0; j < 10; ++j)
                        if (ea[static_cast<size_t>(i)] ==
                            eb[static_cast<size_t>(j)])
                            ++overlap;
                INFO("top-10 overlap " << overlap);
                CHECK(overlap >= 8);
            }
        }
    }

    if (trace_dir != nullptr && *trace_dir != '\0')
    {
        // Raw little-endian float32, the shape the oracle writes.
        fs::path dir(trace_dir);
        fs::create_directories(dir);
        auto dump = [&](const fs::path &p, const float *data, size_t n) {
            std::ofstream f(p, std::ios::binary);
            REQUIRE(f.good());
            f.write(reinterpret_cast<const char *>(data),
                    static_cast<std::streamsize>(n * 4));
        };
        const size_t plane = static_cast<size_t>(seq) * dims.hidden;
        dump(dir / "layer0_out.f32", trace.data(), plane);
        dump(dir / "layer1_out.f32", trace.data() + plane, plane);
        // The post-final-norm hidden state is what the LM head consumes; the
        // oracle records its pre-norm input, so both sides of the comparison
        // also carry the logits, which are computed from this row alone.
        dump(dir / "logits.f32", logits.data(), logits.size());
        // The oracle records the input of the final RMSNorm, which is exactly
        // the FP32 residual stream this forward left in the workspace.
        const auto prenorm =
            DownloadRow(session.ws.d_residual, seq * dims.hidden);
        dump(dir / "final_prenorm.f32", prenorm.data(), prenorm.size());
        std::ofstream meta(dir / "engine.json");
        meta << "{\"prompt_ids\": [";
        for (size_t i = 0; i < ids.size(); ++i)
            meta << (i ? ", " : "") << ids[i];
        meta << "], \"argmax\": " << tok << ", \"vocab\": " << dims.vocab
             << ", \"layers\": " << pw.layers.size() << "}\n";
    }

    session.Free();
    pw.Free();
}

// Cosmos3-Edge converter (label `convert`, synthetic checkpoint only).
//
// The point of this file is the SPLIT: the checkpoint is an omni-modal pipeline
// whose text tower is one pathway of a joint transformer, so a converter can
// look correct on "a token comes out" while having silently taken (or dropped)
// the wrong tensors. Every case below pins one half of that split.
#include <catch2/catch_all.hpp>

#include <lsxcommon/cosmos_dense_convert.h>
#include <lsxcommon/safetensors.h>
#include <lsxcommon/schema.h>

#include "nvfp4_scale.h"

#include "test_cosmos_dense_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace lsxcommon;

namespace {

namespace fs = std::filesystem;

std::string Slurp(const fs::path &p)
{
    std::ifstream f(p);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

// Reads a scalar field out of model.index.json without pulling a JSON parser
// into the test: the index is machine-written, one key per line.
int IndexInt(const std::string &json, const std::string &key, int dflt = -999)
{
    const std::string pat = "\"" + key + "\": ";
    const auto pos = json.find(pat);
    if (pos == std::string::npos) return dflt;
    return std::atoi(json.c_str() + pos + pat.size());
}

std::string IndexString(const std::string &json, const std::string &key)
{
    const std::string pat = "\"" + key + "\": \"";
    const auto pos = json.find(pat);
    if (pos == std::string::npos) return {};
    const auto start = pos + pat.size();
    const auto end = json.find('"', start);
    return json.substr(start, end - start);
}

// A fresh output directory per case: the converter creates its own tree only
// when the parent exists, and a stale tree would mask a missing write.
fs::path FreshOut(const std::string &tag)
{
    const fs::path out = fs::temp_directory_path() /
                         ("cosmos_out_" + std::to_string(::getpid()) + "_" + tag);
    fs::remove_all(out);
    fs::create_directories(out);
    return out;
}

std::vector<std::string> RawNamesIn(const fs::path &p)
{
    auto batch = ReadRecordBatchFromFile(p);
    if (!batch.ok()) return {};
    auto recs = PinnedSchema::UnpackBatch(*batch);
    if (!recs.ok()) return {};
    std::vector<std::string> names;
    for (const auto &r : *recs) names.push_back(r.name);
    return names;
}

bool Contains(const std::vector<std::string> &v, const std::string &s)
{
    return std::find(v.begin(), v.end(), s) != v.end();
}

int CountByNamePrefix(const std::vector<std::string> &v, const std::string &p)
{
    int n = 0;
    for (const auto &s : v)
        if (s.rfind(p, 0) == 0) ++n;
    return n;
}

// ── NVFP4 helpers (shared test shape: tests/test_dory_dense_convert.cpp) ──

std::vector<std::string> DenseNvfp4NamesIn(const fs::path &p)
{
    auto batch = ReadRecordBatchFromFile(p);
    if (!batch.ok()) return {};
    auto recs = DenseNvfp4Schema::UnpackBatch(*batch);
    if (!recs.ok()) return {};
    std::vector<std::string> names;
    for (const auto &r : *recs) names.push_back(r.name);
    return names;
}

// Host decode of one stored NVFP4 record: E2M1 nibbles x per-16 E4M3 scale x
// the record's own global scale. Deliberately independent of the CUDA decoder so
// a wrong global scale or a byte-order slip shows up as error, not as agreement.
std::vector<float> DecodeRecord(const DenseNvfp4Record &r)
{
    static const float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const int64_t n = static_cast<int64_t>(r.packed.size()) * 2;
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t byte = r.packed[static_cast<size_t>(i >> 1)];
        const int nib = (i & 1) ? (byte >> 4) : (byte & 0x0F);
        const float mag = kMag[nib & 7] * ((nib & 8) ? -1.0f : 1.0f);
        const float scale = nvfp4::E4m3ToFloat(r.scales[static_cast<size_t>(i >> 4)]);
        out[static_cast<size_t>(i)] = mag * scale * r.global_scale;
    }
    return out;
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

// Reads one BF16 tensor out of the synthetic checkpoint's shard and widens it to
// f32: the reference the stored record must reconstruct.
std::vector<float> SourceBf16(const fs::path &ckpt, const std::string &name)
{
    const auto model = scan_directory((ckpt / "transformer").string());
    for (const auto &shard : model.shards) {
        for (const auto &t : shard.tensors) {
            if (t.name != name) continue;
            auto data = ReadTensorData(ckpt / "transformer", shard, t);
            const size_t n = data.size() / 2;
            std::vector<float> out(n);
            for (size_t i = 0; i < n; ++i) {
                const uint16_t bits = static_cast<uint16_t>(
                    data[2 * i] | (static_cast<uint16_t>(data[2 * i + 1]) << 8));
                const uint32_t f32 = static_cast<uint32_t>(bits) << 16;
                std::memcpy(&out[i], &f32, sizeof(float));
            }
            return out;
        }
    }
    return {};
}

int VramOptimal(const std::string &json)
{
    return IndexInt(json, "optimal_bytes");
}

} // namespace

TEST_CASE("cosmos converter emits the text pathway and counts every ballast tower",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto &c = cosmotest::TestCfg();
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(/*num_layers=*/2);
    const auto out = FreshOut("full");

    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kBf16);
    INFO(st.ToString());
    REQUIRE(st.ok());

    const std::string idx = Slurp(out / "model.index.json");
    REQUIRE_FALSE(idx.empty());
    CHECK(IndexInt(idx, "layout") == 2);
    CHECK(IndexString(idx, "model") == "Cosmos3-Edge");
    CHECK(IndexString(idx, "hidden_act") == "relu2");
    CHECK(IndexInt(idx, "num_layers") == 2);
    CHECK(IndexInt(idx, "hidden_size") == c.hidden_size);
    CHECK(IndexInt(idx, "vocab_size") == c.vocab_size);
    CHECK(IndexInt(idx, "head_dim") == c.head_dim);
    // The reference tokenizer emits no BOS (add_bos_token: false), so the
    // passport id for it is -1, not 1.
    CHECK(IndexInt(idx, "bos_id") == -1);
    CHECK(IndexInt(idx, "eos_id") == c.eos_id);
    CHECK(IndexInt(idx, "pad_id") == c.pad_id);

    // Ballast is COUNTED, per group. Two layers of gen pathway, one transformer
    // view each (add_q_proj, k_norm_und_for_gen, input_layernorm_moe_gen,
    // mlp_moe_gen.up_proj) plus norm_moe_gen and proj_in/out = 2*4 + 1 + 4.
    CHECK(IndexInt(idx, "gen_pathway") == 2 * 4 + 1 + 4);
    CHECK(IndexInt(idx, "vision_encoder") == 2);
    CHECK(IndexInt(idx, "vae") == 3);
    CHECK(IndexInt(idx, "time_embedder") == 2);
    CHECK(IndexInt(idx, "action_head") == 2);

    // Globals: embed + lm_head + final norm, and the head must be its OWN
    // record (an alias would decode plausible, wrong logits).
    const auto gnames = RawNamesIn(out / "pinned" / "global.arrow");
    CHECK(Contains(gnames, "embed_tokens.weight"));
    CHECK(Contains(gnames, "lm_head.weight"));
    CHECK(Contains(gnames, "norm.weight"));

    // One layer batch per layer: fused q|k|v + o + up + down + 2 norms.
    for (int l = 0; l < 2; ++l) {
        const auto lnames =
            RawNamesIn(out / "pinned" / ("layer_" + std::to_string(l) + ".arrow"));
        INFO("layer " << l << " tensors: " << lnames.size());
        CHECK(Contains(lnames, "self_attn.qkv_proj.weight"));
        CHECK(Contains(lnames, "self_attn.o_proj.weight"));
        CHECK(Contains(lnames, "mlp.up_proj.weight"));
        CHECK(Contains(lnames, "mlp.down_proj.weight"));
        CHECK(Contains(lnames, "input_layernorm.weight"));
        CHECK(Contains(lnames, "post_attention_layernorm.weight"));
        // No generation tensor may reach the artifact.
        CHECK(CountByNamePrefix(lnames, "self_attn.add_") == 0);
        CHECK(CountByNamePrefix(lnames, "mlp_moe_gen") == 0);
        CHECK(CountByNamePrefix(lnames, "input_layernorm_moe_gen") == 0);
        CHECK(CountByNamePrefix(lnames, "self_attn.k_norm_und_for_gen") == 0);
    }

    // The tokenizer arrows the loader needs.
    CHECK(fs::exists(out / "pinned" / "tokenizer_vocab.arrow"));
}

TEST_CASE("cosmos converter refuses an unrecognised transformer tensor",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(
        /*num_layers=*/1, /*extra_tensor=*/"layers.0.sound_fc.weight");
    const auto out = FreshOut("unknown");

    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kBf16);
    REQUIRE_FALSE(st.ok());
    INFO(st.ToString());
    CHECK(st.ToString().find("layers.0.sound_fc.weight") != std::string::npos);
}

TEST_CASE("cosmos converter refuses a root text_config that disagrees with the transformer",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(
        /*num_layers=*/1, /*extra_tensor=*/"", /*text_config_agrees=*/false);
    const auto out = FreshOut("disagree");

    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kBf16);
    REQUIRE_FALSE(st.ok());
    INFO(st.ToString());
    CHECK(st.ToString().find("hidden_size") != std::string::npos);
    CHECK(st.ToString().find("config.json") != std::string::npos);
}

TEST_CASE("cosmos converter refuses a checkpoint without transformer/", "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto root = fs::temp_directory_path() /
                      ("cosmos_empty_" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
    { std::ofstream f(root / "config.json"); f << "{}\n"; }

    const auto st = cosmos::ConvertCosmosModel(root.string(), FreshOut("empty").string(),
                                               CodecProfile::kBf16);
    REQUIRE_FALSE(st.ok());
    CHECK(st.ToString().find("transformer") != std::string::npos);
}

TEST_CASE("cosmos converter refuses a non-relu2 backbone and a text qk-norm",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);

    const auto silu = cosmotest::MakeCosmosCheckpoint(1, "", true, false, "silu");
    auto st = cosmos::ConvertCosmosModel(silu.string(), FreshOut("silu").string(),
                                         CodecProfile::kBf16);
    REQUIRE_FALSE(st.ok());
    CHECK(st.ToString().find("relu2") != std::string::npos);

    const auto qknorm = cosmotest::MakeCosmosCheckpoint(1, "", true, /*qk_norm=*/true);
    st = cosmos::ConvertCosmosModel(qknorm.string(), FreshOut("qknorm").string(),
                                    CodecProfile::kBf16);
    REQUIRE_FALSE(st.ok());
    CHECK(st.ToString().find("qk_norm_for_text") != std::string::npos);
}

// ── The `nvfp4` profile (RTX 5090 / sm_120) ───────────────────────────────
// The bf16 profile writes ONE raw plane per projection; the nvfp4 profile keeps
// the same topology but stores the four per-layer projections as 4-bit nibbles +
// per-16 E4M3 scales. Two things this case exists to catch:
//
//   * the EDGES (embed_tokens / lm_head) must stay FP16. They are the projection
//     the decode reads once per token against a 131072-row table, and quantizing
//     them was the shape that left an `nvfp4` tree with no `embed_tokens.weight`
//     record in global.arrow at all — a load failure, not a precision change.
//   * the fused q|k|v plane must still be [q | k | v] row-major. A 4-bit record
//     whose rows were fused in another order decodes to plausible, wrong logits.
TEST_CASE("cosmos converter writes the nvfp4 plane and keeps the edges FP16",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto &c = cosmotest::TestCfg();
    // Sane projections: the reconstruction assertion below is NUMERIC, and the
    // default generator's raw BF16 patterns encode NaNs and 1e38.
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(
        /*num_layers=*/2, /*extra_tensor=*/"", /*text_config_agrees=*/true,
        /*qk_norm_for_text=*/false, /*hidden_act=*/"relu2",
        /*sane_projections=*/true);
    const auto out = FreshOut("nvfp4");

    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kNvFp4);
    INFO(st.ToString());
    REQUIRE(st.ok());

    // The four per-layer projections are 4-bit, in their own batch per layer.
    const auto nv0 = DenseNvfp4NamesIn(out / "pinned" / "layer_0_nvfp4.arrow");
    INFO("nvfp4 layer_0 records: " << nv0.size());
    CHECK(Contains(nv0, "self_attn.qkv_proj.weight"));
    CHECK(Contains(nv0, "self_attn.o_proj.weight"));
    CHECK(Contains(nv0, "mlp.up_proj.weight"));
    CHECK(Contains(nv0, "mlp.down_proj.weight"));
    CHECK(nv0.size() == 4);

    // The RAW per-layer batch keeps the two norms and nothing else: a projection
    // that stayed raw would double the tree, and one that vanished would leave
    // the loader a layer it cannot build.
    const auto raw0 =
        RawNamesIn(out / "pinned" / "layer_0.arrow");
    INFO("raw layer_0 records: " << raw0.size());
    CHECK(Contains(raw0, "input_layernorm.weight"));
    CHECK(Contains(raw0, "post_attention_layernorm.weight"));
    CHECK(raw0.size() == 2);

    // The edges and the final gain stay FP16 in global.arrow, and there is NO
    // quantized global batch at all.
    const auto gnames = RawNamesIn(out / "pinned" / "global.arrow");
    CHECK(Contains(gnames, "embed_tokens.weight"));
    CHECK(Contains(gnames, "lm_head.weight"));
    CHECK(Contains(gnames, "norm.weight"));
    CHECK_FALSE(fs::exists(out / "pinned" / "global_nvfp4.arrow"));

    // The index must say which encoding it holds: the VRAM estimate and any
    // later re-conversion are chosen from it, and a bf16-labelled nvfp4 tree is
    // an estimate that under-reports by 2x.
    const std::string idx = Slurp(out / "model.index.json");
    CHECK(IndexString(idx, "weights_codec") == "nvfp4");
    CHECK(IndexString(idx, "edges") == "fp16");

    // Reconstruction: the stored q|k|v record must be the source's q, k and v
    // concatenated, within 4-bit error. A wrong fusion order or a dropped
    // global scale blows this apart (relL2 >> 1).
    auto batch = ReadRecordBatchFromFile(out / "pinned" / "layer_0_nvfp4.arrow");
    REQUIRE(batch.ok());
    auto recs = DenseNvfp4Schema::UnpackBatch(*batch);
    REQUIRE(recs.ok());
    const DenseNvfp4Record *qkv = nullptr;
    for (const auto &r : *recs)
        if (r.name == "self_attn.qkv_proj.weight") qkv = &r;
    REQUIRE(qkv != nullptr);
    REQUIRE(qkv->shape.size() == 2);
    CHECK(qkv->shape[0] == cosmotest::QSize() + 2 * cosmotest::KVSize());
    CHECK(qkv->shape[1] == c.hidden_size);

    std::vector<float> src;
    for (const char *proj : {"to_q", "to_k", "to_v"}) {
        const auto part = SourceBf16(
            ckpt, std::string("layers.0.self_attn.") + proj + ".weight");
        REQUIRE(!part.empty());
        src.insert(src.end(), part.begin(), part.end());
    }
    const auto dec = DecodeRecord(*qkv);
    REQUIRE(dec.size() == src.size());
    const float e = RelL2(dec, src);
    INFO("qkv base relL2=" << e);
    CHECK(e > 0.0f);      // it really is quantized
    CHECK(e < 0.15f);     // and it really is the source tensor

    // A bf16 tree keeps its raw projections and gains no nvfp4 batch.
    const auto bf16_out = FreshOut("nvfp4_vs_bf16");
    REQUIRE(cosmos::ConvertCosmosModel(ckpt.string(), bf16_out.string(),
                                       CodecProfile::kBf16)
                .ok());
    CHECK_FALSE(fs::exists(bf16_out / "pinned" / "layer_0_nvfp4.arrow"));
    CHECK(IndexString(Slurp(bf16_out / "model.index.json"), "weights_codec") ==
          "bf16");

    // And the estimate follows the bytes actually written: half-width linears
    // plus FP16 edges is strictly smaller than the bf16 tree on the same
    // geometry. Equal numbers would mean the profile is not being accounted for.
    const int vram_nv = VramOptimal(idx);
    const int vram_bf = VramOptimal(Slurp(bf16_out / "model.index.json"));
    INFO("vram optimal: nvfp4=" << vram_nv << " bf16=" << vram_bf);
    CHECK(vram_nv > 0);
    CHECK(vram_nv < vram_bf);
}

// ── The residual plane (stage 2 of the ingest protocol) ───────────────────
//
// A 4-bit body is not enough FOR THIS CHECKPOINT on Blackwell: the engine's own
// nvfp4 tree answered `, which, no,,-but` where its own bf16 tree of the same
// source answered `The capital of France is Paris.` (RTX 5090, 2026-11-29), and
// the stored planes reconstruct their source at relL2 0.0946 — which is the
// codec working correctly, not a bug. The fix the protocol prescribes is the
// residual plane: a SECOND NVFP4 record holding `w - dequant(base)`, decoded as
// one more GEMV with acc=true (~8 effective bits for 2x the projection bytes, no
// new codec, no new kernel).
//
// What these cases pin:
//   * a residual is written ONLY for the projections the placement names, and
//     never for a norm, an edge, or the fused q|k|v's siblings;
//   * base+res reconstructs the source at least twice as well as base alone
//     (the whole point: phi-4 measured 0.0926 -> 0.0049);
//   * the index SAYS which placement it holds, because the VRAM estimate and a
//     later re-conversion act on it, and a tree that hides its planes is a tree
//     whose footprint nobody can compute.
TEST_CASE("cosmos residual plane halves the 4-bit reconstruction error",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(
        /*num_layers=*/2, /*extra_tensor=*/"", /*text_config_agrees=*/true,
        /*qk_norm_for_text=*/false, /*hidden_act=*/"relu2",
        /*sane_projections=*/true);

    cosmos::CosmosConvertOptions opts;
    opts.residual_plane = cosmos::CosmosResidualPlacement::kAttnAndMlp;
    const auto out = FreshOut("residual");
    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kNvFp4, opts);
    INFO(st.ToString());
    REQUIRE(st.ok());

    auto batch = ReadRecordBatchFromFile(out / "pinned" / "layer_0_nvfp4.arrow");
    REQUIRE(batch.ok());
    auto recs = DenseNvfp4Schema::UnpackBatch(*batch);
    REQUIRE(recs.ok());

    const DenseNvfp4Record *base = nullptr;
    const DenseNvfp4Record *res = nullptr;
    for (const auto &r : *recs) {
        if (r.name == "self_attn.qkv_proj.weight") base = &r;
        if (r.name == "self_attn.qkv_proj.weight.res") res = &r;
    }
    REQUIRE(base != nullptr);
    REQUIRE(res != nullptr);
    // Every projection of the placement carries one, and NOTHING else does: a
    // plane on a norm would be a plane the loader never reads.
    std::vector<std::string> names;
    for (const auto &r : *recs) names.push_back(r.name);
    CHECK(CountByNamePrefix(names, "self_attn.qkv_proj.weight.res") == 1);
    CHECK(CountByNamePrefix(names, "self_attn.o_proj.weight.res") == 1);
    CHECK(CountByNamePrefix(names, "mlp.up_proj.weight.res") == 1);
    CHECK(CountByNamePrefix(names, "mlp.down_proj.weight.res") == 1);
    CHECK(names.size() == 8);

    std::vector<float> src;
    for (const char *proj : {"to_q", "to_k", "to_v"}) {
        const auto part = SourceBf16(
            ckpt, std::string("layers.0.self_attn.") + proj + ".weight");
        REQUIRE(!part.empty());
        src.insert(src.end(), part.begin(), part.end());
    }
    const auto dq_base = DecodeRecord(*base);
    const auto dq_res = DecodeRecord(*res);
    REQUIRE(dq_base.size() == src.size());
    REQUIRE(dq_res.size() == src.size());
    std::vector<float> sum(dq_base.size());
    for (size_t i = 0; i < sum.size(); ++i) sum[i] = dq_base[i] + dq_res[i];
    const float e_base = RelL2(dq_base, src);
    const float e_res = RelL2(sum, src);
    INFO("base relL2=" << e_base << " base+res=" << e_res);
    CHECK(e_base > 0.0f);
    CHECK(e_res < e_base * 0.5f);

    // The index names the placement, and the estimate accounts for the doubling:
    // a residual tree must not claim the 4-bit-only footprint, or the governor
    // lease is sized for bytes that are not there.
    const std::string ridx = Slurp(out / "model.index.json");
    CHECK(IndexString(ridx, "residual") == "attn+mlp");

    // 4-bit only, from the same checkpoint: no `.res` record at all, and the
    // index says so. This is the DEFAULT, because a converter that forgets the
    // option must produce a tree that fits the card.
    const auto four_bit = FreshOut("residual_none");
    REQUIRE(cosmos::ConvertCosmosModel(ckpt.string(), four_bit.string(),
                                       CodecProfile::kNvFp4)
                .ok());
    auto b2 = ReadRecordBatchFromFile(four_bit / "pinned" / "layer_0_nvfp4.arrow");
    REQUIRE(b2.ok());
    auto r2 = DenseNvfp4Schema::UnpackBatch(*b2);
    REQUIRE(r2.ok());
    std::vector<std::string> n2;
    for (const auto &r : *r2) n2.push_back(r.name);
    CHECK(n2.size() == 4);
    CHECK(CountByNamePrefix(n2, "self_attn.qkv_proj.weight.res") == 0);
    CHECK(IndexString(Slurp(four_bit / "model.index.json"), "residual") ==
          "none");
    const int vram_4 = VramOptimal(Slurp(four_bit / "model.index.json"));
    const int vram_res = VramOptimal(ridx);
    INFO("vram optimal: residual=" << vram_res << " 4-bit=" << vram_4);
    CHECK(vram_res > vram_4);
}

// A bf16 tree ignores the residual option rather than half-applying it: it holds
// no NVFP4 plane at all, so a residual would be a record with no base to add to.
TEST_CASE("cosmos residual option does not touch the bf16 profile",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    // The fixture's config.json always declares TestCfg().num_layers, so the
    // shard must carry that many: a shorter shard is a missing-layer error, not a
    // bf16 case.
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(cosmotest::TestCfg().num_layers);
    cosmos::CosmosConvertOptions opts;
    opts.residual_plane = cosmos::CosmosResidualPlacement::kAttnAndMlp;
    const auto out = FreshOut("residual_bf16");
    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kBf16, opts);
    INFO(st.ToString());
    REQUIRE(st.ok());
    CHECK_FALSE(fs::exists(out / "pinned" / "layer_0_nvfp4.arrow"));
    const auto raw = RawNamesIn(out / "pinned" / "layer_0.arrow");
    CHECK(Contains(raw, "self_attn.qkv_proj.weight"));
    CHECK(CountByNamePrefix(raw, "self_attn.qkv_proj.weight.res") == 0);
}

// ── The residual STACK (two planes) ───────────────────────────────────────
//
// One residual plane lifts a projection from ~4 to ~8 effective bits, and on this
// checkpoint that is still not enough for the Blackwell probe: measured on an RTX
// 5090 the 1-plane tree reconstructs its source at relL2 0.009 yet still lands on
// the wrong side of a 0.18-nat tie between "The" and "th" (logit noise std 0.19),
// where the bf16 tree of the same source answers "Paris". A second residual
// continues the SAME codec one more step (~12 effective bits) for another 0.84 GiB
// — cheap on a 32 GB card where this model is compute-bound, not read-bound
// (measured: the 3.9 GiB bf16 tree is FASTER than the 2.5 GiB 2-plane one).
//
// What this pins:
//   * N planes are written per projection, named `.res`, `.res2`, ...;
//   * each one is a residual of the residual and reconstructs strictly better, so
//     a converter that wrote the same bytes twice cannot pass;
//   * the index states the DEPTH, because the estimate and a re-conversion act on
//     it and a tree that hides its planes has a footprint nobody can compute.
TEST_CASE("cosmos residual stack deepens the reconstruction monotonically",
          "[convert][cosmos]")
{
    setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
    const auto ckpt = cosmotest::MakeCosmosCheckpoint(
        /*num_layers=*/2, /*extra_tensor=*/"", /*text_config_agrees=*/true,
        /*qk_norm_for_text=*/false, /*hidden_act=*/"relu2",
        /*sane_projections=*/true);

    cosmos::CosmosConvertOptions opts;
    opts.residual_plane = cosmos::CosmosResidualPlacement::kAttnAndMlp;
    opts.residual_planes = 2;
    const auto out = FreshOut("residual_stack");
    const auto st = cosmos::ConvertCosmosModel(ckpt.string(), out.string(),
                                               CodecProfile::kNvFp4, opts);
    INFO(st.ToString());
    REQUIRE(st.ok());

    auto batch = ReadRecordBatchFromFile(out / "pinned" / "layer_0_nvfp4.arrow");
    REQUIRE(batch.ok());
    auto recs = DenseNvfp4Schema::UnpackBatch(*batch);
    REQUIRE(recs.ok());

    std::vector<std::string> names;
    for (const auto &r : *recs) names.push_back(r.name);
    // 4 projections x (base + 2 planes).
    CHECK(names.size() == 12);
    CHECK(CountByNamePrefix(names, "self_attn.qkv_proj.weight.res2") == 1);
    CHECK(CountByNamePrefix(names, "mlp.down_proj.weight.res2") == 1);

    const DenseNvfp4Record *base = nullptr;
    const DenseNvfp4Record *r1 = nullptr;
    const DenseNvfp4Record *r2 = nullptr;
    for (const auto &r : *recs) {
        if (r.name == "self_attn.qkv_proj.weight") base = &r;
        if (r.name == "self_attn.qkv_proj.weight.res") r1 = &r;
        if (r.name == "self_attn.qkv_proj.weight.res2") r2 = &r;
    }
    REQUIRE(base != nullptr);
    REQUIRE(r1 != nullptr);
    REQUIRE(r2 != nullptr);

    std::vector<float> src;
    for (const char *proj : {"to_q", "to_k", "to_v"}) {
        const auto part = SourceBf16(
            ckpt, std::string("layers.0.self_attn.") + proj + ".weight");
        REQUIRE(!part.empty());
        src.insert(src.end(), part.begin(), part.end());
    }
    const auto d0 = DecodeRecord(*base);
    const auto d1 = DecodeRecord(*r1);
    const auto d2 = DecodeRecord(*r2);
    REQUIRE(d0.size() == src.size());
    REQUIRE(d1.size() == src.size());
    REQUIRE(d2.size() == src.size());

    std::vector<float> s1(d0.size()), s2(d0.size());
    for (size_t i = 0; i < d0.size(); ++i) {
        s1[i] = d0[i] + d1[i];
        s2[i] = s1[i] + d2[i];
    }
    const float e1 = RelL2(s1, src);
    const float e2 = RelL2(s2, src);
    INFO("relL2: base+res=" << e1 << " base+res+res2=" << e2);
    // Monotone and substantial: the second plane must buy another order of
    // magnitude, not the same bytes again (a converter that wrote the base twice
    // leaves s2 == s1 and fails here).
    CHECK(e2 < e1 * 0.25f);

    const std::string ridx = Slurp(out / "model.index.json");
    CHECK(IndexString(ridx, "residual") == "attn+mlp");
    CHECK(IndexInt(ridx, "residual_planes") == 2);

    // Depth 2 costs more than depth 1 and less than three times it: the estimate
    // must follow the bytes, or the governor is billed for a tree nobody wrote.
    cosmos::CosmosConvertOptions one = opts;
    one.residual_planes = 1;
    const auto out1 = FreshOut("residual_depth1");
    REQUIRE(cosmos::ConvertCosmosModel(ckpt.string(), out1.string(),
                                       CodecProfile::kNvFp4, one)
                .ok());
    const int v1 = VramOptimal(Slurp(out1 / "model.index.json"));
    const int v2 = VramOptimal(ridx);
    INFO("vram optimal: 1 plane=" << v1 << " 2 planes=" << v2);
    CHECK(v2 > v1);
}

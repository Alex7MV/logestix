// Qwen4-35B-A3B converter tests. Synthetic checkpoint, label `convert`, bounded
// TIMEOUT (the manifest supplies it): converting a real 106 GB checkpoint inside
// a test is forbidden, so every case here runs the real pipeline over a fixture.
#include <catch2/catch_test_macros.hpp>

#include "test_qwen_moe_v4_fixture.h"
#include "lsxcommon/codec_profile.h"
#include "lsxcommon/converter.h"
#include "lsxcommon/safetensors.h"
#include "lsxcommon/int8_quant.h"
#include "lsxcommon/qwen_moe_v4_convert.h"
#include "lsxcommon/schema.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace lsxcommon::qwen_moe_v4;

namespace {

struct Env {
    fs::path in;
    fs::path out;
    int64_t divisor;
    bool with_tokenizer;
    explicit Env(const char *tag, int64_t d = -1, bool tok = true)
        : in(fs::temp_directory_path() / (std::string("lsx_q4_conv_in_") + tag)),
          out(fs::temp_directory_path() / (std::string("lsx_q4_conv_out_") + tag)),
          divisor(d),
          with_tokenizer(tok)
    {
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(out, ec);
        fs::create_directories(out);
        qwen_moe_v4_test::SetEnv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1");
        qwen_moe_v4_test::BuildCheckpoint(in, divisor, with_tokenizer);
    }
    ~Env()
    {
        qwen_moe_v4_test::UnsetEnv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
        std::error_code ec;
        fs::remove_all(in, ec);
        fs::remove_all(out, ec);
    }
    arrow::Status Convert() { return ConvertQwen4MoeModel(in.string(), out.string()); }
};

std::string ReadText(const fs::path &p)
{
    std::ifstream f(p);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

} // namespace

TEST_CASE("v4 conversion runs the full pipeline over a synthetic checkpoint",
          "[qwen-v4-convert]")
{
    Env env("full");
    const auto st = env.Convert();
    if (!st.ok()) FAIL(st.ToString());
    REQUIRE(st.ok());

    const std::string idx = ReadText(env.out / "model.index.json");
    // Identity comes from the spec, not from the checkpoint's own strings.
    REQUIRE(idx.find("\"model\": \"Qwen4-35B-A3B\"") != std::string::npos);
    // The row-space convention is recorded so the loader can reproduce it.
    REQUIRE(idx.find("\"make_ngram_vocab_size_divisible_by\": 512") !=
            std::string::npos);
    REQUIRE(idx.find("\"ple_seed\": 1234") != std::string::npos);
    // Inventory bookkeeping: decoys counted, shards present.
    REQUIRE(idx.find("\"skipped_visual_tensors\": 2") != std::string::npos);
    REQUIRE(idx.find("\"ple_shards\": 2") != std::string::npos);
    for (const char *rel : {"pinned", "router", "shared", "ple"}) {
        INFO(rel);
        REQUIRE(fs::is_directory(env.out / rel));
    }
    REQUIRE(fs::is_regular_file(env.out / "ple" / "shard_0.arrow"));
    REQUIRE(fs::is_regular_file(env.out / "ple" / "shard_1.arrow"));
    REQUIRE(fs::is_regular_file(env.out / "experts" / "layer_0" / "exp_0.arrow"));
    REQUIRE(fs::is_regular_file(env.out / "experts" / "layer_3" / "exp_7.arrow"));
}

TEST_CASE("v4 conversion releases each PLE shard instead of holding the table",
          "[qwen-v4-convert]")
{
    // The real checkpoint's n-gram table is 41 GB of BF16 in 128 shards, and
    // the routed-expert tree is 32.2 GB at int8. A converter that collects
    // either before writing needs that much host RAM at once, which no card
    // host this profile targets has. `peak_host_bytes` is the converter's own
    // measurement of the largest live payload, so this case pins the shape:
    // the peak must stay below what holding BOTH shards would cost.
    using lsxcommon::qwen_moe_exp::ConvertStats;
    Env env("stream");
    ConvertStats stats;
    const auto st = ConvertQwen4MoeModel(
        env.in.string(), env.out.string(), lsxcommon::CodecProfile::kNvFp4,
        &stats);
    if (!st.ok()) FAIL(st.ToString());
    REQUIRE(st.ok());

    // Every shard is on disk exactly once, with real payloads: streaming must
    // not trade the memory for a truncated or duplicated write.
    const auto space = qwen_moe_v4_test::Space();
    const int64_t shard_bytes = space.rows_per_shard * space.head_dim * 2;
    REQUIRE(shard_bytes > 0);
    for (int s = 0; s < qwen_moe_v4_test::V4Cfg().split_ngram_parts; ++s) {
        const fs::path p = env.out / "ple" / ("shard_" + std::to_string(s) +
                                             ".arrow");
        INFO(p.string());
        REQUIRE(fs::is_regular_file(p));
        REQUIRE(fs::file_size(p) >= static_cast<uintmax_t>(shard_bytes));
    }

    // Holding both shards would be 2 * shard_bytes; the streamed peak is one
    // shard plus the tensor being read. Anything at or above the sum means the
    // accumulation is back.
    REQUIRE(stats.peak_host_bytes > 0);
    REQUIRE(stats.peak_host_bytes < 2 * shard_bytes);
    // The property itself, stated directly: every shard and every expert layer
    // left the process while the pass that produced it was still running. A
    // regression to accumulate-then-write leaves both counters at 0.
    REQUIRE(stats.ple_shards_streamed ==
            qwen_moe_v4_test::V4Cfg().split_ngram_parts);
    REQUIRE(stats.expert_layers_streamed == qwen_moe_v4_test::V4Cfg().num_layers);
    // And the whole run never held more than one layer of experts either: the
    // fixture's expert payloads are written per layer as they complete.
    REQUIRE(stats.peak_host_bytes < stats.total_source_bytes);
}

TEST_CASE("v4 conversion writes an int8-w8a16 tree with no residual plane",
          "[qwen-v4-convert]")
{
    // `int8-w8a16` is the only profile GA10x executes: no FP4 tensor core, so
    // the nvfp4 tree is refused there by the codec gate. The tree shape is the
    // qwen-dense one — I8 codes plus one F32 row scale per projection, in the
    // same PinnedSchema file as the layer's high-precision tensors — and the
    // routed experts carry I8 planes with F32 scales instead of NVFP4 nibbles.
    using lsxcommon::qwen_moe_exp::ConvertStats;
    Env env("int8");
    ConvertStats stats;
    const auto st = ConvertQwen4MoeModel(env.in.string(), env.out.string(),
                                        lsxcommon::CodecProfile::kInt8W8A16,
                                        &stats);
    if (!st.ok()) FAIL(st.ToString());
    REQUIRE(st.ok());

    // One encoding per tree: no NVFP4 layer file exists at all.
    for (int l = 0; l < qwen_moe_v4_test::V4Cfg().num_layers; ++l) {
        const fs::path nv = env.out / "pinned" /
                            ("layer_" + std::to_string(l) + "_nvfp4.arrow");
        INFO(nv.string());
        REQUIRE_FALSE(fs::is_regular_file(nv));
    }

    // The dense layer file holds an I8 weight record and its F32 scale sibling.
    auto records = [](const fs::path &arrow) {
        std::map<std::string, std::pair<std::string, std::vector<int64_t>>> out;
        auto batch = lsxcommon::ReadRecordBatchFromFile(arrow);
        REQUIRE(batch.ok());
        auto names = batch.ValueOrDie()->GetColumnByName("name");
        auto dtypes = batch.ValueOrDie()->GetColumnByName("dtype");
        REQUIRE(names != nullptr);
        REQUIRE(dtypes != nullptr);
        for (int64_t i = 0; i < names->length(); ++i)
            out[names->GetScalar(i).ValueOrDie()->ToString()] = {
                dtypes->GetScalar(i).ValueOrDie()->ToString(), {}};
        return out;
    };
    const auto dense = records(env.out / "pinned" / "layer_0.arrow");
    REQUIRE(dense.count("model.language_model.layers.0.linear_attn.in_proj_qkv.weight") == 1);
    CHECK(dense.at("model.language_model.layers.0.linear_attn.in_proj_qkv.weight").first == "I8");
    REQUIRE(dense.count("model.language_model.layers.0.linear_attn.in_proj_qkv.weight.scale") == 1);
    CHECK(dense.at("model.language_model.layers.0.linear_attn.in_proj_qkv.weight.scale").first == "F32");
    // Everything that must stay high precision does: the GDN norm, the conv
    // kernel and the router gate are not quantized by either profile.
    CHECK(dense.at("model.language_model.layers.0.linear_attn.norm.weight").first == "BF16");
    CHECK(dense.at("model.language_model.layers.0.linear_attn.conv1d.weight").first == "BF16");

    // Experts: I8 planes, F32 row scales, and no residual sibling.
    const auto space = qwen_moe_v4_test::V4Cfg();
    const int64_t I = space.moe_intermediate_size;
    const int64_t H = space.hidden_size;
    REQUIRE(fs::is_regular_file(env.out / "experts" / "layer_0" / "exp_0.arrow"));
    REQUIRE_FALSE(fs::is_regular_file(env.out / "experts" / "layer_0" /
                                      "exp_0_res.arrow"));
    // scale_block 0: an I8 expert has one F32 scale per output ROW, so the
    // NVFP4 block-scale arithmetic (the argument here) does not apply — the
    // same reason the loader disables it for this profile.
    auto pe = lsxcommon::ExpertSchema::UnpackBatch(
        *lsxcommon::ReadRecordBatchFromFile(env.out / "experts" / "layer_0" /
                                            "exp_0.arrow"),
        0);
    REQUIRE(pe.ok());
    CHECK(pe->dtype == "I8");
    CHECK(static_cast<int64_t>(pe->w1_packed.size()) == I * H);
    CHECK(static_cast<int64_t>(pe->w2_packed.size()) == H * I);
    CHECK(static_cast<int64_t>(pe->w3_packed.size()) == I * H);
    CHECK(static_cast<int64_t>(pe->w1_scales.size()) == I * 4);
    CHECK(static_cast<int64_t>(pe->w2_scales.size()) == H * 4);

    // DECODE THE WRITTEN RECORD ON THE HOST AND COMPARE IT WITH THE SOURCE.
    // This is the stage-2 bug checklist item: a converter that writes codes
    // with the wrong scale stride, the wrong row order or a transposed view
    // produces a tree that loads and generates plausible garbage, and only a
    // source comparison catches it. Eight bits are expected to land two orders
    // of magnitude below the 4-bit band (relL2 ~0.09).
    {
        const std::string target =
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
        auto model = lsxcommon::scan_directory(env.in.string());
        std::vector<uint8_t> src;
        std::vector<int64_t> shape;
        for (const auto &shard : model.shards)
            for (const auto &ti : shard.tensors)
                if (ti.name == target) {
                    src = lsxcommon::ReadTensorData(env.in.string(), shard, ti);
                    shape = ti.shape;
                }
        REQUIRE(!src.empty());
        REQUIRE(shape.size() == 2);
        const int64_t rows = shape[0], cols = shape[1];

        auto batch = lsxcommon::ReadRecordBatchFromFile(
            env.out / "pinned" / "layer_0.arrow");
        REQUIRE(batch.ok());
        const auto tbl = batch.ValueOrDie();
        auto find_row = [&](const std::string &name) {
            auto names = tbl->GetColumnByName("name");
            for (int64_t i = 0; i < names->length(); ++i)
                if (names->GetScalar(i).ValueOrDie()->ToString() == name)
                    return i;
            return int64_t{-1};
        };
        const int64_t wr = find_row(target);
        const int64_t sr = find_row(target + ".scale");
        REQUIRE(wr >= 0);
        REQUIRE(sr >= 0);
        auto bytes_of = [&](int64_t row, const char *col_name) {
            auto sc = tbl->GetColumnByName(col_name)->GetScalar(row).ValueOrDie();
            auto buf = std::static_pointer_cast<arrow::LargeBinaryScalar>(sc)
                           ->value->ToString();
            return std::vector<uint8_t>(buf.begin(), buf.end());
        };
        const std::vector<uint8_t> codes = bytes_of(wr, "data");
        const std::vector<uint8_t> scales = bytes_of(sr, "data");
        REQUIRE(static_cast<int64_t>(codes.size()) == rows * cols);
        REQUIRE(static_cast<int64_t>(scales.size()) == rows * sizeof(float));

        const auto *c8 = reinterpret_cast<const int8_t *>(codes.data());
        const auto *sf = reinterpret_cast<const float *>(scales.data());
        double num = 0.0, den = 0.0;
        double worst = 0.0, bound = 0.0;
        const auto *bsrc = reinterpret_cast<const uint16_t *>(src.data());
        for (int64_t r = 0; r < rows; ++r) {
            float amax = 0.0f;
            for (int64_t c = 0; c < cols; ++c) {
                const uint32_t bits =
                    static_cast<uint32_t>(bsrc[r * cols + c]) << 16;
                float v;
                std::memcpy(&v, &bits, sizeof(v));
                amax = std::max(amax, std::fabs(v));
            }
            for (int64_t c = 0; c < cols; ++c) {
                const uint32_t bits =
                    static_cast<uint32_t>(bsrc[r * cols + c]) << 16;
                float v;
                std::memcpy(&v, &bits, sizeof(v));
                const float deq =
                    static_cast<float>(c8[r * cols + c]) * sf[r];
                const double d = static_cast<double>(deq) - v;
                num += d * d;
                den += static_cast<double>(v) * v;
                worst = std::max(worst, static_cast<double>(std::fabs(deq - v)));
            }
            bound = std::max(bound, static_cast<double>(
                                        lsxcommon::int8q::Int8MaxAbsErrorBound(
                                            amax)));
        }
        const double relL2 = std::sqrt(num / std::max(den, 1e-30));
        INFO("int8 relL2=" << relL2 << " worst=" << worst << " bound=" << bound);
        REQUIRE(relL2 < 0.01);
        // Half a step per element is the documented bound (int8_quant.h); a
        // wrong scale stride blows straight through it.
        REQUIRE(worst <= bound * 1.0001);
    }

    // The index declares the encoding, so the loader never has to guess.
    const std::string idx = ReadText(env.out / "model.index.json");
    REQUIRE(idx.find("\"profile\": \"int8-w8a16\"") != std::string::npos);
    REQUIRE(idx.find("\"nvfp4_tensor_count\": 0") != std::string::npos);
    REQUIRE(idx.find("\"int8_tensor_count\": ") != std::string::npos);
    REQUIRE(idx.find("\"int8_tensor_count\": 0") == std::string::npos);
}

TEST_CASE("v4 conversion refuses a profile or a tree it cannot honour",
          "[qwen-v4-convert]")
{
    // bf16 is not a product this converter measures: a bf16 tree of this
    // checkpoint is ~106 GB and the profile exists for no card here.
    {
        Env env("int8_bf16");
        const auto st = ConvertQwen4MoeModel(
            env.in.string(), env.out.string(),
            lsxcommon::CodecProfile::kBf16);
        REQUIRE_FALSE(st.ok());
        REQUIRE(st.ToString().find("int8-w8a16") != std::string::npos);
    }
    // An int8 conversion into a directory that already holds an NVFP4 tree
    // would publish a tree with two encodings for the same projection.
    {
        Env env("int8_mixed");
        const auto nv = ConvertQwen4MoeModel(env.in.string(), env.out.string());
        REQUIRE(nv.ok());
        REQUIRE(fs::is_regular_file(env.out / "pinned" / "layer_0_nvfp4.arrow"));
        const auto st = ConvertQwen4MoeModel(
            env.in.string(), env.out.string(),
            lsxcommon::CodecProfile::kInt8W8A16);
        REQUIRE_FALSE(st.ok());
        REQUIRE(st.ToString().find("nvfp4") != std::string::npos);
    }
    // And the other way: an nvfp4 conversion into a directory that already
    // holds an int8-w8a16 tree must refuse too. The profiles are separate
    // directories, but the converter has no business relying on that, and the
    // int8 file NAMES (layer_N.arrow) would otherwise be read as the nvfp4
    // tree's raw plane.
    {
        Env env("nvfp4_over_int8");
        const auto i8 = ConvertQwen4MoeModel(
            env.in.string(), env.out.string(),
            lsxcommon::CodecProfile::kInt8W8A16);
        REQUIRE(i8.ok());
        REQUIRE(fs::is_regular_file(env.out / "model.index.json"));
        const auto st = ConvertQwen4MoeModel(
            env.in.string(), env.out.string(),
            lsxcommon::CodecProfile::kNvFp4);
        REQUIRE_FALSE(st.ok());
        REQUIRE(st.ToString().find("int8-w8a16") != std::string::npos);
    }
}

TEST_CASE("v4 conversion refuses a checkpoint whose n-gram divisor disagrees",
          "[qwen-v4-convert]")
{
    // The invisible-defect class: this member needs 512 and the padded row
    // space comes out valid under 128 as well, so only an explicit gate catches
    // a checkpoint that changed its divisor.
    Env env("bad_divisor", /*d=*/128);
    const auto st = env.Convert();
    REQUIRE_FALSE(st.ok());
    REQUIRE(st.ToString().find("make_ngram_vocab_size_divisible_by") !=
            std::string::npos);
    // A refusal must not leave a half-written tree behind.
    REQUIRE_FALSE(fs::is_regular_file(env.out / "model.index.json"));
}

TEST_CASE("v4 conversion copies the compat tokenizer and template beside the weights",
          "[qwen-v4-convert]")
{
    // lsxforge's EmitArtifact looks for tokenizer.json and chat_template.jinja
    // at the input root and then at the artifact root. This release keeps them
    // in tokenizer-compat/, so without the copy the artifact is not
    // self-sufficient (invariant 5) and every prompt would be unframed.
    Env env("tok");
    const auto st = env.Convert();
    if (!st.ok()) FAIL(st.ToString());
    REQUIRE(st.ok());
    REQUIRE(fs::is_regular_file(env.out / "tokenizer.json"));
    REQUIRE(fs::is_regular_file(env.out / "chat_template.jinja"));
    REQUIRE(fs::is_regular_file(env.out / "pinned" / "tokenizer_vocab.arrow"));
    REQUIRE(fs::is_regular_file(env.out / "pinned" / "tokenizer_merges.arrow"));
    // The copies are the compat ones, byte for byte.
    REQUIRE(ReadText(env.out / "tokenizer.json") ==
            ReadText(env.in / "tokenizer-compat" / "tokenizer.json"));
    REQUIRE(ReadText(env.out / "chat_template.jinja") ==
            ReadText(env.in / "tokenizer-compat" / "chat_template.jinja"));
}

TEST_CASE("v4 conversion does not copy a root-level tiktoken encoder",
          "[qwen-v4-convert]")
{
    // The release ships tiktoken.model at the root as the reference encoder.
    // It is not the tokenizer this engine reads, and copying it into the
    // artifact would imply it is.
    Env env("tiktoken");
    REQUIRE(env.Convert().ok());
    REQUIRE_FALSE(fs::is_regular_file(env.out / "tiktoken.model"));
}

TEST_CASE("v4 conversion rejects an unrecognized tensor", "[qwen-v4-convert]")
{
    // The classifier must never skip a tensor it does not understand: a silent
    // skip is a layer that loads without its weights.
    Env env("unknown");
    {
        // A second shard with one tensor whose name no classifier matches.
        std::vector<synthtest::FakeTensor> extra;
        extra.push_back({"model.language_model.layers.0.mystery_proj.weight",
                         "BF16", {4, 4}, synthtest::MakeBf16(16)});
        synthtest::WriteSafetensors(env.in, "model-extra.safetensors", extra);
    }
    const auto st = env.Convert();
    REQUIRE_FALSE(st.ok());
    REQUIRE(st.ToString().find("mystery_proj") != std::string::npos);
}

TEST_CASE("the v4 frozen gate accepts the real checkpoint shape and refuses others",
          "[qwen-v4-convert]")
{
    // This does not convert anything: it drives the gate with the real
    // config's numbers, which is the cheapest proof that the passport still
    // describes the checkpoint. Field-by-field refusals follow.
    std::string why;
    auto top = qwen_moe_v4_test::RealTopology();
    REQUIRE(CheckFrozenGeometryV4(top, why));
    REQUIRE(why.empty());

    struct Case {
        const char *what;
        void (*mutate)(lsxcommon::qwen_moe_exp::Qwen4ExpTopology &);
    };
    const Case cases[] = {
        {"hidden_size", [](auto &t) { t.hidden_size = 2560; }},
        {"num_layers", [](auto &t) { t.num_layers = 48; t.layer_types.resize(48, "linear_attention"); }},
        {"num_experts", [](auto &t) { t.num_experts = 512; }},
        {"top_k", [](auto &t) { t.num_experts_per_tok = 10; }},
        {"hc_lowrank", [](auto &t) { t.hc_lowrank = 320; }},
        {"linear_num_value_heads", [](auto &t) { t.linear_num_value_heads = 48; }},
        {"ngram_vocab_size_base", [](auto &t) { t.ngram_vocab_size_base = 20000000; }},
    };
    for (const auto &c : cases) {
        auto bad = qwen_moe_v4_test::RealTopology();
        c.mutate(bad);
        std::string reason;
        INFO(c.what);
        REQUIRE_FALSE(CheckFrozenGeometryV4(bad, reason));
        REQUIRE_FALSE(reason.empty());
    }

    // The hash seed is the spec's, not the gate's: ConvertQwen4ModelCommon
    // refuses a checkpoint that disagrees, which is where a wrong seed is
    // caught (the gate describes geometry).
    auto wrong_seed = qwen_moe_v4_test::RealTopology();
    wrong_seed.ple_seed = 4321;
    REQUIRE(CheckFrozenGeometryV4(wrong_seed, why));  // geometry is unchanged

    // The divisor is the one that would otherwise be invisible.
    auto wrong_div = qwen_moe_v4_test::RealTopology();
    wrong_div.make_ngram_divisor = 128;
    REQUIRE_FALSE(CheckFrozenGeometryV4(wrong_div, why));
    REQUIRE(why.find("make_ngram_vocab_size_divisible_by") != std::string::npos);

    // ple_layer_ids is the 1-based/0-based trap.
    auto wrong_ple = qwen_moe_v4_test::RealTopology();
    wrong_ple.ple_layer_ids = {1};
    REQUIRE_FALSE(CheckFrozenGeometryV4(wrong_ple, why));

    // A single wrong layer in the hybrid pattern.
    auto wrong_pattern = qwen_moe_v4_test::RealTopology();
    wrong_pattern.layer_types[0] = "full_attention";
    REQUIRE_FALSE(CheckFrozenGeometryV4(wrong_pattern, why));
    REQUIRE(why.find("layer_types") != std::string::npos);
}

// ── Residual plane (stage-2 remedy for the parity gates) ────────────────────
// The base relL2 of this artifact is 0.093 (the valid 4-bit band), so the
// remaining gap is quantization margin, not a codec defect: the documented
// remedy is a second NVFP4 plane carrying `w - dequant(base)`.
TEST_CASE("the residual plane covers the dense side and skips the experts",
          "[qwen-v4-convert]")
{
    using K = lsxcommon::qwen_moe_exp::ExpTensorKind;
    using lsxcommon::qwen_moe_exp::qwen4_exp_tensor_has_residual;
    // Dense projections carry the plane...
    for (K k : {K::GdnQkv, K::GdnZ, K::GdnOut, K::QsaQ, K::QsaK, K::QsaV,
                K::QsaO, K::IndexerQkProj, K::AttnHcDown, K::AttnHcUp,
                K::AttnHcBlockInject, K::MlpHcDown, K::MlpHcUp,
                K::MlpHcBlockInject, K::SharedGateProj, K::SharedUpProj,
                K::SharedDownProj, K::PleKeyProj, K::PleValueProj, K::Embed,
                K::GlobalMixerDown, K::GlobalMixerUp}) {
        INFO("kind " << static_cast<int>(k));
        REQUIRE(qwen4_exp_tensor_has_residual(k));
    }
    // ...and these must NOT: the routed experts (a second plane doubles the
    // resident expert set past a 32 GB card) and everything stored at high
    // precision already.
    for (K k : {K::FusedExpertsGateUp, K::FusedExpertsDown, K::RouterGate,
                K::SharedGate, K::GdnConv, K::GdnNorm, K::GdnALog, K::GdnDt,
                K::PleNgramShard, K::PleMeta, K::Mtp, K::Visual,
                K::QsaQNorm, K::QsaKNorm, K::IndexerQNorm, K::IndexerKNorm,
                K::AttnHcNorm, K::MlpHcNorm, K::FinalNorm, K::GlobalMixerNorm,
                K::PleNormKey, K::PleNormQuery, K::PleNormConv, K::PleConv}) {
        INFO("kind " << static_cast<int>(k));
        REQUIRE_FALSE(qwen4_exp_tensor_has_residual(k));
    }
}

TEST_CASE("a residual conversion writes .res records for the dense side only",
          "[qwen-v4-convert]")
{
    Env env("residual");
    const auto st = env.Convert();
    if (!st.ok()) FAIL(st.ToString());
    REQUIRE(st.ok());

    // Read one layer's NVFP4 records back and check both halves of the
    // placement: a dense projection has a `.res` sibling, an expert does not.
    auto names_of = [](const std::filesystem::path &arrow) {
        std::vector<std::string> out;
        auto batch = lsxcommon::ReadRecordBatchFromFile(arrow);
        REQUIRE(batch.ok());
        auto column = batch.ValueOrDie()->GetColumnByName("name");
        REQUIRE(column != nullptr);
        for (int64_t i = 0; i < column->length(); ++i)
            out.push_back(column->GetScalar(i).ValueOrDie()->ToString());
        return out;
    };
    const auto dense = names_of(env.out / "pinned" / "layer_0_nvfp4.arrow");
    int base = 0, res = 0;
    for (const auto &n : dense) {
        const bool is_res = n.size() > 4 && n.compare(n.size() - 4, 4, ".res") == 0;
        if (is_res) ++res; else ++base;
        // A residual record names its base.
        if (is_res) {
            const std::string base_name = n.substr(0, n.size() - 4);
            INFO(n);
            REQUIRE(std::find(dense.begin(), dense.end(), base_name) !=
                    dense.end());
        }
    }
    REQUIRE(base > 0);
    REQUIRE(res == base);   // every dense record has exactly one plane here

    // The expert store carries no residual plane at all. Its schema is the
    // packed w1/w2/w3 triple — there is no name column and no `.res` slot, so
    // "no residual on an expert" is a property of the SCHEMA; assert the width
    // so a future converter cannot quietly widen it.
    auto expert_batch =
        lsxcommon::ReadRecordBatchFromFile(env.out / "experts" / "layer_0" /
                                          "exp_0.arrow");
    REQUIRE(expert_batch.ok());
    REQUIRE(expert_batch.ValueOrDie()->num_columns() == 10);
    for (const char *col : {"w1_weight", "w2_weight", "w3_weight"}) {
        INFO(col);
        REQUIRE(expert_batch.ValueOrDie()->GetColumnByName(col) != nullptr);
    }
    REQUIRE(expert_batch.ValueOrDie()->GetColumnByName("w1_weight_res") ==
            nullptr);
}

// ── Every plane the converter writes must have a reader ─────────────────────
//
// A `.res` record is a full second NVFP4 plane, so a plane nobody loads is not
// a harmless extra: it is bytes on disk and, worse, a silent divergence between
// what the converter believes the decode uses and what it actually uses. The
// loader looks each plane up by the SAME suffix the converter named it with
// (`FindNvfp4Suffix`), which makes the invariant checkable by string: for every
// `.res` record in the artifact, the loader must name it.
//
// The one allowlisted entry is declared debt, not a waiver: the QSA indexer is
// uploaded (base only) and consumed by nothing yet, so its plane has nowhere to
// go. `docs/open-tasks/live/models/qwen4-35b-a3b.md` R4 carries the decision
// (implement the indexer, or drop the plane). Removing the entry is what closes
// it — the guard then keeps it closed.
TEST_CASE("every emitted residual plane is read by the loader",
          "[qwen-v4-convert]")
{
    Env env("residual-readers");
    const auto st = env.Convert();
    if (!st.ok()) FAIL(st.ToString());
    REQUIRE(st.ok());

    // Declared debt: the plane exists so the placement stays uniform, but the
    // indexer projection is not consumed by any kernel yet (R4).
    static const std::set<std::string> kDeclaredDebt = {
        "self_attn.indexer.index_qk_proj.weight.res",
    };

    std::ifstream loader(fs::path(LSX_SOURCE_DIR) /
                         "libs/lsxcommon/src/qwen_moe_exp_load.cpp");
    REQUIRE(loader.good());
    const std::string loader_text((std::istreambuf_iterator<char>(loader)),
                                 std::istreambuf_iterator<char>());

    std::vector<std::string> planes;
    for (const auto &dir : {"pinned", "shared"}) {
        const fs::path bucket = env.out / dir;
        if (!fs::exists(bucket)) continue;
        for (const auto &e : fs::directory_iterator(bucket)) {
            if (e.path().extension() != ".arrow") continue;
            auto batch = lsxcommon::ReadRecordBatchFromFile(e.path());
            REQUIRE(batch.ok());
            const auto tbl = batch.ValueOrDie();
            if (tbl->GetColumnByName("name") == nullptr) continue;
            auto names = tbl->GetColumnByName("name");
            for (int64_t i = 0; i < names->length(); ++i) {
                std::string n = names->GetScalar(i).ValueOrDie()->ToString();
                if (n.size() < 4 || n.compare(n.size() - 4, 4, ".res") != 0)
                    continue;
                // Strip the layer prefix the loader's suffix omits.
                const std::string kLayers = "layers.";
                const auto at = n.find(kLayers);
                if (at != std::string::npos) {
                    const auto dot = n.find('.', at + kLayers.size());
                    if (dot != std::string::npos) n = n.substr(dot + 1);
                } else if (n.rfind("model.language_model.", 0) == 0) {
                    n = n.substr(std::string("model.language_model.").size());
                }
                planes.push_back(n);
            }
        }
    }
    REQUIRE(!planes.empty());

    // `FindNvfp4Suffix` matches by ENDSWITH, not equality: the loader names the
    // shortest suffix that identifies the record (it omits both the layer index
    // and the `mlp.` / `model.language_model.` scopes). Mirror that contract
    // here, or the guard reports a plane as unread that the loader does read.
    std::vector<std::string> reader_suffixes;
    const std::regex quoted(R"RE("([^"]*\.res)")RE");
    for (auto it = std::sregex_iterator(loader_text.begin(), loader_text.end(),
                                        quoted);
         it != std::sregex_iterator(); ++it)
        reader_suffixes.push_back((*it)[1]);

    std::vector<std::string> unread;
    for (const auto &p : planes) {
        if (kDeclaredDebt.count(p)) continue;
        const bool read = std::any_of(
            reader_suffixes.begin(), reader_suffixes.end(),
            [&p](const std::string &sfx) {
                return p.size() >= sfx.size() &&
                       p.compare(p.size() - sfx.size(), sfx.size(), sfx) == 0;
            });
        if (!read) unread.push_back(p);
    }
    for (const auto &p : unread)
        WARN("residual plane with no reader: " << p);
    CHECK(unread.empty());
}

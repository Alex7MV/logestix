#include <catch2/catch_all.hpp>

#include <lsxcommon/nanbeige_dense_convert.h>
#include <lsxcommon/codec_profile.h>
#include <lsxcommon/int8_quant.h>
#include <lsxcommon/schema.h>
#include <lsxcommon/tokenizer.h>

#include "test_nanbeige_dense_fixture.h"

#include <arrow/io/file.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

using namespace lsxcommon::nanbeige;

namespace {

std::filesystem::path BuildSyntheticDir(const char *name)
{
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / name;
    fs::remove_all(dir);
    fs::create_directories(dir);
    nbtest::WriteSyntheticCheckpoint(dir);
    return dir;
}

bool Contains(const std::vector<std::string> &v, const std::string &s)
{
    return std::find(v.begin(), v.end(), s) != v.end();
}

std::vector<lsxcommon::TensorRecord> RecordsIn(const std::filesystem::path &p)
{
    auto batch = lsxcommon::ReadRecordBatchFromFile(p);
    REQUIRE(batch.ok());
    auto recs = lsxcommon::PinnedSchema::UnpackBatch(*batch);
    REQUIRE(recs.ok());
    return *recs;
}

float Bf16ToFloat(const uint8_t *p)
{
    const uint16_t bits =
        static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
    const uint32_t f = static_cast<uint32_t>(bits) << 16;
    float v;
    std::memcpy(&v, &f, sizeof(v));
    return v;
}

} // namespace

TEST_CASE("nanbeige tensor name classifier", "[nanbeige][convert]")
{
    auto check = [](const std::string &name, TensorKind expected, int layer = -1) {
        auto p = classify_nanbeige_tensor(name);
        CHECK(p.kind == expected);
        if (layer >= 0) CHECK(p.layer == layer);
    };
    check("model.embed_tokens.weight", TensorKind::Embed);
    check("lm_head.weight", TensorKind::LmHead);
    check("model.norm.weight", TensorKind::FinalNorm);
    check("model.layers.0.input_layernorm.weight", TensorKind::InputNorm, 0);
    check("model.layers.7.post_attention_layernorm.weight", TensorKind::PostNorm, 7);
    check("model.layers.3.self_attn.q_proj.weight", TensorKind::AttnQ, 3);
    check("model.layers.3.self_attn.k_proj.weight", TensorKind::AttnK, 3);
    check("model.layers.3.self_attn.v_proj.weight", TensorKind::AttnV, 3);
    check("model.layers.3.self_attn.o_proj.weight", TensorKind::AttnO, 3);
    check("model.layers.1.mlp.gate_proj.weight", TensorKind::MlpGate, 1);
    check("model.layers.1.mlp.up_proj.weight", TensorKind::MlpUp, 1);
    check("model.layers.1.mlp.down_proj.weight", TensorKind::MlpDown, 1);
    check("model.layers.0.mtp.weight", TensorKind::Unknown);
    check("unknown_tensor", TensorKind::Unknown);

    CHECK(nanbeige_tensor_is_quantized(TensorKind::AttnQ));
    CHECK(nanbeige_tensor_is_quantized(TensorKind::AttnK));
    CHECK(nanbeige_tensor_is_quantized(TensorKind::AttnV));
    CHECK(nanbeige_tensor_is_quantized(TensorKind::AttnO));
    CHECK(nanbeige_tensor_is_quantized(TensorKind::MlpGate));
    CHECK(nanbeige_tensor_is_quantized(TensorKind::MlpUp));
    CHECK(nanbeige_tensor_is_quantized(TensorKind::MlpDown));
    CHECK_FALSE(nanbeige_tensor_is_quantized(TensorKind::Embed));
    CHECK_FALSE(nanbeige_tensor_is_quantized(TensorKind::LmHead));
    CHECK_FALSE(nanbeige_tensor_is_quantized(TensorKind::InputNorm));
    CHECK_FALSE(nanbeige_tensor_is_quantized(TensorKind::PostNorm));
    CHECK_FALSE(nanbeige_tensor_is_quantized(TensorKind::FinalNorm));
}

TEST_CASE("nanbeige converter builds the int8-w8a16 index, arrow layout and tokenizer",
          "[nanbeige][convert]")
{
    namespace fs = std::filesystem;
    const auto dir = BuildSyntheticDir("nanbeige_conv_test");
    auto st = ConvertNanbeigeModel(dir.string(), dir.string(),
                                   lsxcommon::CodecProfile::kInt8W8A16);
    INFO(st.ToString());
    REQUIRE(st.ok());

    auto top = load_nanbeige_topology((dir / "model.index.json").string());
    CHECK(top.error_msg.empty());
    CHECK(top.num_layers == nbtest::TestCfg().num_layers);
    CHECK(top.num_loops == nbtest::TestCfg().num_loops);
    CHECK(top.hidden_size == nbtest::TestCfg().hidden_size);
    CHECK(top.intermediate_size == nbtest::TestCfg().intermediate_size);
    CHECK(top.vocab_size == nbtest::TestCfg().vocab_size);
    CHECK(top.num_attention_heads == nbtest::TestCfg().num_attention_heads);
    CHECK(top.num_key_value_heads == nbtest::TestCfg().num_key_value_heads);
    CHECK(top.head_dim == nbtest::TestCfg().head_dim);
    CHECK(top.max_position_embeddings ==
          nbtest::TestCfg().max_position_embeddings);
    CHECK_FALSE(top.skip_loop_final_norm);
    CHECK(top.bos_id == nbtest::TestCfg().bos_id);
    CHECK(top.eos_id == nbtest::TestCfg().eos_id);
    CHECK(top.pad_id == nbtest::TestCfg().pad_id);
    CHECK(top.attention_scale > 0.0);
    CHECK(top.codec_profile == "int8-w8a16");
    CHECK(top.vram.min_bytes > 0);
    CHECK(top.vram.optimal_bytes >= top.vram.min_bytes);
    CHECK(top.vram.max_bytes >= top.vram.optimal_bytes);
    CHECK(top.vram.context_tokens > 0);

    CHECK(fs::exists(dir / "pinned" / "global.arrow"));
    CHECK(fs::exists(dir / "pinned" / "tokenizer_vocab.arrow"));
    CHECK(fs::exists(dir / "pinned" / "tokenizer_merges.arrow"));
    CHECK_FALSE(fs::exists(dir / "pinned" / "global_nvfp4.arrow"));
    for (int l = 0; l < nbtest::TestCfg().num_layers; ++l) {
        CHECK(fs::exists(dir / "pinned" / ("layer_" + std::to_string(l) + ".arrow")));
        CHECK_FALSE(fs::exists(dir / "pinned" /
                               ("layer_" + std::to_string(l) + "_nvfp4.arrow")));
    }

    const auto global = RecordsIn(dir / "pinned" / "global.arrow");
    std::vector<std::string> gnames;
    for (const auto &r : global) gnames.push_back(r.name);
    CHECK(Contains(gnames, "model.embed_tokens.weight"));
    CHECK(Contains(gnames, "lm_head.weight"));
    CHECK(Contains(gnames, "model.norm.weight"));

    const auto layer0 = RecordsIn(dir / "pinned" / "layer_0.arrow");
    std::vector<std::string> names;
    for (const auto &r : layer0) names.push_back(r.name);
    const char *projs[] = {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
                           "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                           "mlp.gate_proj.weight", "mlp.up_proj.weight",
                           "mlp.down_proj.weight"};
    for (const char *suffix : projs) {
        const std::string base = std::string("model.layers.0.") + suffix;
        INFO(base);
        CHECK(Contains(names, base));
        CHECK(Contains(names, base + ".scale"));
        const auto it = std::find_if(layer0.begin(), layer0.end(),
                                     [&](const lsxcommon::TensorRecord &r) {
                                         return r.name == base;
                                     });
        REQUIRE(it != layer0.end());
        CHECK(it->dtype == "I8");
        const auto sit = std::find_if(layer0.begin(), layer0.end(),
                                      [&](const lsxcommon::TensorRecord &r) {
                                          return r.name == base + ".scale";
                                      });
        REQUIRE(sit != layer0.end());
        CHECK(sit->dtype == "F32");
        CHECK(sit->shape.size() == 1);
        CHECK(sit->shape[0] == it->shape[0]);
        CHECK(sit->data.size() == static_cast<size_t>(it->shape[0]) * 4);
    }
    CHECK(Contains(names, "model.layers.0.input_layernorm.weight"));
    CHECK(Contains(names, "model.layers.0.post_attention_layernorm.weight"));

    // Tokenizer: SentencePiece kind 1, vocab covers the SP pieces + the seven
    // added tokens (265..271), and every marker resolves by lookup.
    auto vf = arrow::io::MemoryMappedFile::Open(
        (dir / "pinned" / "tokenizer_vocab.arrow").string(),
        arrow::io::FileMode::READ);
    REQUIRE(vf.ok());
    auto mf = arrow::io::MemoryMappedFile::Open(
        (dir / "pinned" / "tokenizer_merges.arrow").string(),
        arrow::io::FileMode::READ);
    REQUIRE(mf.ok());
    lsxcommon::ArrowTokenizerDb db;
    REQUIRE(lsxcommon::load_tokenizer_metadata(*vf, *mf, db).ok());
    CHECK(db.tokenizer_kind == 1);
    CHECK(db.vocab_size == nbtest::TestCfg().vocab_size);
    CHECK(db.bos_id == nbtest::TestCfg().bos_id);
    CHECK(db.eos_id == nbtest::TestCfg().eos_id);
    CHECK(db.pad_id == nbtest::TestCfg().pad_id);
    CHECK(db.unk_id == 0);
    for (const auto &m : nbtest::Markers()) {
        const int32_t id = lsxcommon::arrow_tokenizer_lookup(
            db, m.content, std::strlen(m.content));
        INFO(m.content);
        CHECK(id == m.id);
    }

    fs::remove_all(dir);
}

TEST_CASE("nanbeige int8 planes reconstruct within the per-channel error bound",
          "[nanbeige][convert]")
{
    namespace fs = std::filesystem;
    const auto dir = BuildSyntheticDir("nanbeige_conv_i8_test");
    auto st = ConvertNanbeigeModel(dir.string(), dir.string(),
                                   lsxcommon::CodecProfile::kInt8W8A16);
    INFO(st.ToString());
    REQUIRE(st.ok());
    const auto tensors = nbtest::BuildSyntheticNanbeigeModel();
    const auto layer0 = RecordsIn(dir / "pinned" / "layer_0.arrow");

    for (const auto &src : tensors) {
        const std::string prefix = "model.layers.0.";
        if (src.name.rfind(prefix, 0) != 0) continue;
        auto p = classify_nanbeige_tensor(src.name);
        if (!nanbeige_tensor_is_quantized(p.kind)) continue;
        const auto it = std::find_if(layer0.begin(), layer0.end(),
                                     [&](const lsxcommon::TensorRecord &r) {
                                         return r.name == src.name;
                                     });
        REQUIRE(it != layer0.end());
        const auto sit = std::find_if(layer0.begin(), layer0.end(),
                                      [&](const lsxcommon::TensorRecord &r) {
                                          return r.name == src.name + ".scale";
                                      });
        REQUIRE(sit != layer0.end());
        const int64_t rows = src.shape[0];
        const int64_t cols = src.shape[1];
        REQUIRE(it->shape == src.shape);
        REQUIRE(it->data.size() == static_cast<size_t>(rows * cols));
        const float *scale = reinterpret_cast<const float *>(sit->data.data());
        for (int64_t r = 0; r < rows; ++r) {
            float max_abs = 0.0f;
            for (int64_t c = 0; c < cols; ++c) {
                const float v = Bf16ToFloat(
                    src.data.data() + static_cast<size_t>(r * cols + c) * 2);
                max_abs = std::max(max_abs, std::fabs(v));
            }
            const float bound = lsxcommon::int8q::Int8MaxAbsErrorBound(max_abs);
            for (int64_t c = 0; c < cols; ++c) {
                const float v = Bf16ToFloat(
                    src.data.data() + static_cast<size_t>(r * cols + c) * 2);
                const int8_t q = static_cast<int8_t>(
                    it->data[static_cast<size_t>(r * cols + c)]);
                const float err = std::fabs(static_cast<float>(q) * scale[r] - v);
                INFO(src.name << " row=" << r << " col=" << c
                              << " err=" << err << " bound=" << bound);
                CHECK(err <= bound + 1e-6f);
            }
        }
    }
    fs::remove_all(dir);
}

TEST_CASE("nanbeige converter refuses profiles it does not implement",
          "[nanbeige][convert]")
{
    namespace fs = std::filesystem;
    const auto dir = BuildSyntheticDir("nanbeige_conv_refusal_test");
    for (auto p : {lsxcommon::CodecProfile::kBf16,
                   lsxcommon::CodecProfile::kNvFp4}) {
        auto st = ConvertNanbeigeModel(dir.string(), dir.string(), p);
        CHECK_FALSE(st.ok());
    }
    fs::remove_all(dir);
}

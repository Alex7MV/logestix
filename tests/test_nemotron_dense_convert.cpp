#include <catch2/catch_all.hpp>

#include <lsxcommon/nemotron_dense_constants.h>
#include <lsxcommon/nemotron_dense_convert.h>
#include <lsxcommon/int8_quant.h>
#include <lsxcommon/schema.h>

#include "nvfp4_scale.h"

#include "test_nemotron_dense_fixture.h"

#include <arrow/io/file.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>

using namespace lsxcommon::nemotron_decision;

namespace {

std::vector<std::string> DenseNamesIn(const std::filesystem::path &p)
{
    auto batch = lsxcommon::ReadRecordBatchFromFile(p);
    if (!batch.ok()) return {};
    auto recs = lsxcommon::DenseNvfp4Schema::UnpackBatch(*batch);
    if (!recs.ok()) return {};
    std::vector<std::string> names;
    for (auto &r : *recs) names.push_back(r.name);
    return names;
}

bool Contains(const std::vector<std::string> &v, const std::string &s)
{
    return std::find(v.begin(), v.end(), s) != v.end();
}

std::string ReadText(const std::filesystem::path &p)
{
    std::ifstream f(p);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

std::vector<float> DecodeRecord(const lsxcommon::DenseNvfp4Record &r)
{
    static const float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const int64_t n = static_cast<int64_t>(r.packed.size()) * 2;
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t byte = r.packed[static_cast<size_t>(i >> 1)];
        const int nib = (i & 1) ? (byte >> 4) : (byte & 0x0F);
        const float mag = kMag[nib & 7] * ((nib & 8) ? -1.0f : 1.0f);
        const float scale = lsxcommon::nvfp4::E4m3ToFloat(
            r.scales[static_cast<size_t>(i >> 4)]);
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

std::vector<float> SourceBf16(const std::vector<ndtest::FakeTensor> &ts,
                              const std::string &name)
{
    for (const auto &t : ts) {
        if (t.name != name) continue;
        std::vector<float> out(static_cast<size_t>(t.data.size() / 2));
        for (size_t i = 0; i < out.size(); ++i) {
            const uint16_t bits = static_cast<uint16_t>(
                t.data[2 * i] | (static_cast<uint16_t>(t.data[2 * i + 1]) << 8));
            const uint32_t f32 = static_cast<uint32_t>(bits) << 16;
            float v;
            std::memcpy(&v, &f32, sizeof(v));
            out[i] = v;
        }
        return out;
    }
    return {};
}

std::filesystem::path BuildConvertedFixture(
    const std::string &tag, lsxcommon::CodecProfile profile =
                                lsxcommon::CodecProfile::kNvFp4,
    bool residual_plane = false)
{
    namespace fs = std::filesystem;
    auto tmp = fs::temp_directory_path() / ("nemotron_decision_conv_" + tag);
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    ndtest::WriteCheckpoint(tmp, TOKENIZER_TEST_DATA_DIR
                                     "/synthetic_nemotron_decision_tok.json");
    auto st = ConvertNemotronDecisionModel(tmp.string(), tmp.string(), profile,
                                           residual_plane);
    INFO("convert: " << st.ToString());
    REQUIRE(st.ok());
    return tmp;
}

} // namespace

TEST_CASE("nemotron decision tensor name classifier", "[nemotron][convert]")
{
    auto check = [](const std::string &name, TensorKind expected,
                    int layer = -1) {
        const auto p = classify_nemotron_dense_tensor(name);
        CHECK(p.kind == expected);
        if (layer >= 0) CHECK(p.layer == layer);
    };
    check("model.embed_tokens.weight", TensorKind::Embed);
    check("lm_head.weight", TensorKind::LmHead);
    check("model.norm.weight", TensorKind::FinalNorm);
    check("model.layers.0.input_layernorm.weight", TensorKind::InputNorm, 0);
    check("model.layers.33.post_attention_layernorm.weight",
          TensorKind::PostNorm, 33);
    check("model.layers.0.self_attn.q_proj.weight", TensorKind::AttnQ, 0);
    check("model.layers.5.self_attn.k_proj.weight", TensorKind::AttnK, 5);
    check("model.layers.6.self_attn.v_proj.weight", TensorKind::AttnV, 6);
    check("model.layers.7.self_attn.o_proj.weight", TensorKind::AttnO, 7);
    check("model.layers.8.mlp.gate_proj.weight", TensorKind::MlpGate, 8);
    check("model.layers.9.mlp.up_proj.weight", TensorKind::MlpUp, 9);
    check("model.layers.10.mlp.down_proj.weight", TensorKind::MlpDown, 10);
    check("model.layers.0.self_attn.q_norm.weight", TensorKind::Unknown);
    check("model.layers.0.mlp.gate_proj.bias", TensorKind::Unknown);
    check("unknown_tensor", TensorKind::Unknown);

    // NVFP4 covers the 7 projections per layer; edges stay FP16 and norms are
    // never quantized.
    CHECK(nemotron_dense_tensor_is_nvfp4(TensorKind::AttnQ));
    CHECK(nemotron_dense_tensor_is_nvfp4(TensorKind::AttnK));
    CHECK(nemotron_dense_tensor_is_nvfp4(TensorKind::AttnV));
    CHECK(nemotron_dense_tensor_is_nvfp4(TensorKind::AttnO));
    CHECK(nemotron_dense_tensor_is_nvfp4(TensorKind::MlpGate));
    CHECK(nemotron_dense_tensor_is_nvfp4(TensorKind::MlpUp));
    CHECK(nemotron_dense_tensor_is_nvfp4(TensorKind::MlpDown));
    CHECK_FALSE(nemotron_dense_tensor_is_nvfp4(TensorKind::Embed));
    CHECK_FALSE(nemotron_dense_tensor_is_nvfp4(TensorKind::LmHead));
    CHECK_FALSE(nemotron_dense_tensor_is_nvfp4(TensorKind::FinalNorm));
    CHECK_FALSE(nemotron_dense_tensor_is_nvfp4(TensorKind::InputNorm));
    CHECK_FALSE(nemotron_dense_tensor_is_nvfp4(TensorKind::PostNorm));
}

TEST_CASE("nemotron decision converter builds the arrow layout and index",
          "[nemotron][convert]")
{
    namespace fs = std::filesystem;
    auto tmp = BuildConvertedFixture("layout",
                                   lsxcommon::CodecProfile::kNvFp4,
                                   /*residual_plane=*/true);
    const auto &c = ndtest::TestCfg();

    // Topology parse round-trip.
    const auto top = load_nemotron_decision_topology(
        (tmp / "model.index.json").string());
    INFO(top.error_msg);
    CHECK(top.error_msg.empty());
    CHECK(top.num_layers == c.num_layers);
    CHECK(top.hidden_size == c.hidden_size);
    CHECK(top.intermediate_size == c.intermediate_size);
    CHECK(top.vocab_size == c.vocab_size);
    CHECK(top.num_attention_heads == c.num_attention_heads);
    CHECK(top.num_key_value_heads == c.num_key_value_heads);
    CHECK(top.head_dim == c.head_dim);
    CHECK(top.rms_norm_eps == Catch::Approx(c.rms_norm_eps));
    CHECK(top.rope_theta == Catch::Approx(c.rope_theta));
    CHECK(top.rope_factor == Catch::Approx(c.rope_factor));
    CHECK(top.rope_original_max_position_embeddings == c.rope_original_max);
    CHECK(top.rope_beta_fast == Catch::Approx(c.rope_beta_fast));
    CHECK(top.rope_beta_slow == Catch::Approx(c.rope_beta_slow));
    CHECK(top.rope_mscale == Catch::Approx(c.rope_mscale));
    CHECK(top.rope_mscale_all_dim == Catch::Approx(c.rope_mscale_all_dim));
    CHECK(top.llama_4_scaling_beta == Catch::Approx(c.llama_4_scaling_beta));
    CHECK(top.attention_scale == Catch::Approx(1.0 / std::sqrt(c.head_dim)));
    CHECK(top.bos_id == -1);   // reference tokenizer emits no BOS
    CHECK(top.eos_id == c.eos_id);
    CHECK(top.pad_id == -1);
    CHECK(top.readout_token_id == c.readout_token_id);
    CHECK(top.state_end_token_id == c.state_end_token_id);
    CHECK(top.vram.min_bytes > 0);
    CHECK(top.vram.context_tokens > 0);

    CHECK(fs::exists(tmp / "pinned" / "tokenizer_vocab.arrow"));
    CHECK(fs::exists(tmp / "pinned" / "tokenizer_merges.arrow"));
    CHECK(fs::exists(tmp / "pinned" / "global.arrow"));
    CHECK(fs::exists(tmp / "pinned" / "layer_0.arrow"));
    CHECK(fs::exists(tmp / "pinned" / "layer_0_nvfp4.arrow"));
    CHECK(fs::exists(tmp / "pinned" / "layer_1_nvfp4.arrow"));

    // Edges + final norm stay raw BF16.
    const auto rnames = synthtest::TensorNamesIn(tmp / "pinned" / "global.arrow");
    CHECK(Contains(rnames, "model.embed_tokens.weight"));
    CHECK(Contains(rnames, "lm_head.weight"));
    CHECK(Contains(rnames, "model.norm.weight"));

    // Seven projections per layer, each with its residual plane.
    for (int l = 0; l < c.num_layers; ++l) {
        const auto names = DenseNamesIn(
            tmp / "pinned" / ("layer_" + std::to_string(l) + "_nvfp4.arrow"));
        CHECK(names.size() == 14);
        for (const char *t : {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
                              "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                              "mlp.gate_proj.weight", "mlp.up_proj.weight",
                              "mlp.down_proj.weight"}) {
            const std::string base =
                "model.layers." + std::to_string(l) + "." + t;
            CHECK(Contains(names, base));
            CHECK(Contains(names, base + ".res"));
        }
        const auto ln = synthtest::TensorNamesIn(
            tmp / "pinned" / ("layer_" + std::to_string(l) + ".arrow"));
        CHECK(Contains(ln, "model.layers." + std::to_string(l) +
                               ".input_layernorm.weight"));
        CHECK(Contains(ln, "model.layers." + std::to_string(l) +
                               ".post_attention_layernorm.weight"));
    }

    // The index embeds the decision config and template text.
    const std::string index = ReadText(tmp / "model.index.json");
    CHECK(index.find("\"model\": \"Nemotron-3.5-Decision-8B\"") !=
          std::string::npos);
    CHECK(index.find("\"readout_token_id\": 100") != std::string::npos);
    CHECK(index.find("\"labels\"") != std::string::npos);
    CHECK(index.find("decision_template") != std::string::npos);
    CHECK(index.find("SPECIAL_100") != std::string::npos);
    CHECK(index.find("\"residual\": \"attn+mlp\"") != std::string::npos);

    // Every base projection carries a residual plane. The residual is not a
    // second copy: base+res reconstructs the BF16 source substantially better
    // than base alone.
    const auto tensors = ndtest::BuildSyntheticNemotronDecisionModel();
    auto batch = lsxcommon::ReadRecordBatchFromFile(
        tmp / "pinned" / "layer_0_nvfp4.arrow");
    REQUIRE(batch.ok());
    auto recs = lsxcommon::DenseNvfp4Schema::UnpackBatch(*batch);
    REQUIRE(recs.ok());
    for (const auto &r : *recs) {
        if (r.name.size() >= 4 &&
            r.name.compare(r.name.size() - 4, 4, ".res") == 0)
            continue;
        const auto src = SourceBf16(tensors, r.name);
        REQUIRE(!src.empty());
        const auto base = DecodeRecord(r);
        REQUIRE(base.size() == src.size());
        const lsxcommon::DenseNvfp4Record *rr = nullptr;
        for (const auto &cand : *recs)
            if (cand.name == r.name + ".res") rr = &cand;
        REQUIRE(rr != nullptr);
        const auto res = DecodeRecord(*rr);
        REQUIRE(res.size() == src.size());
        std::vector<float> combined(src.size());
        for (size_t i = 0; i < src.size(); ++i)
            combined[i] = base[i] + res[i];
        const float base_err = RelL2(base, src);
        const float combined_err = RelL2(combined, src);
        INFO(r.name << " base=" << base_err
                    << " base+res=" << combined_err);
        CHECK(base_err > 0.0f);
        CHECK(base_err < 0.30f);
        CHECK(combined_err < base_err * 0.5f);
    }

    fs::remove_all(tmp);
}

TEST_CASE("nemotron decision converter rejects an unclassified tensor",
          "[nemotron][convert]")
{
    namespace fs = std::filesystem;
    auto tmp = fs::temp_directory_path() / "nemotron_decision_conv_bad";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    auto tensors = ndtest::BuildSyntheticNemotronDecisionModel();
    tensors.push_back({"model.layers.0.self_attn.rotary_emb.inv_freq", "BF16",
                       {8}, ndtest::MakeBf16(8)});
    ndtest::WriteSafetensors(tmp, "model.safetensors", tensors);
    ndtest::WriteConfig(tmp);
    {
        std::ofstream d(tmp / "decision.json");
        d << ndtest::DecisionJsonText(true);
    }
    {
        std::ofstream t(tmp / "decision_template.jinja");
        t << ndtest::kDecisionTemplateText;
    }
    fs::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_nemotron_decision_tok.json",
                  tmp / "tokenizer.json");
    auto st = ConvertNemotronDecisionModel(tmp.string(), tmp.string());
    CHECK_FALSE(st.ok());
    CHECK(st.ToString().find("unclassified") != std::string::npos);
    fs::remove_all(tmp);
}

TEST_CASE("nemotron decision converter builds an int8-w8a16 tree",
          "[nemotron][convert]")
{
    namespace fs = std::filesystem;
    auto tmp = fs::temp_directory_path() / "nemotron_decision_conv_int8";
    auto src = tmp / "src";
    auto out = tmp / "out";
    fs::remove_all(tmp);
    fs::create_directories(src);
    fs::create_directories(out);
    ndtest::WriteCheckpoint(src, TOKENIZER_TEST_DATA_DIR
                                     "/synthetic_nemotron_decision_tok.json");
    auto st = ConvertNemotronDecisionModel(
        src.string(), out.string(), lsxcommon::CodecProfile::kInt8W8A16,
        /*residual_plane=*/true);
    INFO("convert: " << st.ToString());
    REQUIRE(st.ok());

    const auto &c = ndtest::TestCfg();
    const auto top = load_nemotron_decision_topology(
        (out / "model.index.json").string());
    INFO(top.error_msg);
    CHECK(top.error_msg.empty());
    CHECK(top.codec_profile == "int8-w8a16");
    const std::string index = ReadText(out / "model.index.json");
    CHECK(index.find("\"codec_profile\": \"int8-w8a16\"") !=
          std::string::npos);

    // No NVFP4 plane anywhere: the int8 tree must not carry nibbles.
    for (const auto &e : fs::recursive_directory_iterator(out)) {
        if (!e.is_regular_file()) continue;
        INFO("file: " << e.path().string());
        CHECK(e.path().filename().string().find("nvfp4") ==
              std::string::npos);
    }

    // Globals stay raw BF16 (edges + final norm).
    const auto rnames = synthtest::TensorNamesIn(out / "pinned" / "global.arrow");
    CHECK(Contains(rnames, "model.embed_tokens.weight"));
    CHECK(Contains(rnames, "lm_head.weight"));
    CHECK(Contains(rnames, "model.norm.weight"));

    const auto source = ndtest::BuildSyntheticNemotronDecisionModel();
    const struct {
        const char *suffix;
        int rows;
        int cols;
    } want[] = {
        {"self_attn.q_proj.weight", ndtest::QSize(), c.hidden_size},
        {"self_attn.k_proj.weight", ndtest::KvSize(), c.hidden_size},
        {"self_attn.v_proj.weight", ndtest::KvSize(), c.hidden_size},
        {"self_attn.o_proj.weight", c.hidden_size, ndtest::QSize()},
        {"mlp.gate_proj.weight", c.intermediate_size, c.hidden_size},
        {"mlp.up_proj.weight", c.intermediate_size, c.hidden_size},
        {"mlp.down_proj.weight", c.hidden_size, c.intermediate_size},
    };
    for (int l = 0; l < c.num_layers; ++l) {
        const std::string raw_file =
            "pinned/layer_" + std::to_string(l) + ".arrow";
        auto batch = lsxcommon::ReadRecordBatchFromFile(out / raw_file);
        REQUIRE(batch.ok());
        auto recs = lsxcommon::PinnedSchema::UnpackBatch(*batch);
        REQUIRE(recs.ok());
        for (const auto &w : want) {
            const std::string base =
                "model.layers." + std::to_string(l) + "." + w.suffix;
            const lsxcommon::TensorRecord *q = nullptr;
            const lsxcommon::TensorRecord *s = nullptr;
            for (const auto &r : *recs) {
                if (r.name == base) q = &r;
                if (r.name == base + ".scale") s = &r;
            }
            INFO(base);
            REQUIRE(q != nullptr);
            REQUIRE(s != nullptr);
            CHECK(q->dtype == "I8");
            REQUIRE(q->shape.size() == 2);
            CHECK(q->shape[0] == w.rows);
            CHECK(q->shape[1] == w.cols);
            CHECK(static_cast<int64_t>(q->data.size()) ==
                  static_cast<int64_t>(w.rows) * w.cols);
            CHECK(s->dtype == "F32");
            REQUIRE(s->shape.size() == 1);
            CHECK(s->shape[0] == w.rows);
            CHECK(static_cast<int64_t>(s->data.size()) ==
                  static_cast<int64_t>(w.rows) * 4);

            // Symmetric codes never emit -128, and every dequantised value
            // stays inside the quantizer's documented bound.
            for (uint8_t b : q->data)
                REQUIRE(static_cast<int8_t>(b) != -128);
            const auto srcv = SourceBf16(source, base);
            REQUIRE(srcv.size() == q->data.size());
            const auto *scales =
                reinterpret_cast<const float *>(s->data.data());
            const int64_t rows = w.rows, cols = w.cols;
            for (int64_t r = 0; r < rows; ++r) {
                float max_abs = 0.0f;
                for (int64_t k = 0; k < cols; ++k)
                    max_abs = std::max(
                        max_abs,
                        std::fabs(srcv[static_cast<size_t>(r * cols + k)]));
                const float bound =
                    lsxcommon::int8q::Int8MaxAbsErrorBound(max_abs);
                for (int64_t k = 0; k < cols; ++k) {
                    const int64_t i = r * cols + k;
                    const double deq =
                        static_cast<double>(
                            static_cast<int8_t>(q->data[static_cast<size_t>(i)])) *
                        static_cast<double>(scales[r]);
                    CHECK(std::fabs(deq - srcv[static_cast<size_t>(i)]) <=
                          static_cast<double>(bound) + 1e-6);
                }
            }
        }
        // Norms stay BF16 and live beside the int8 projections in the raw plane;
        // there is no residual plane.
        CHECK(Contains(synthtest::TensorNamesIn(out / raw_file),
                       "model.layers." + std::to_string(l) +
                           ".input_layernorm.weight"));
        for (const auto &r : *recs)
            CHECK(r.name.find(".res") == std::string::npos);
        CHECK_FALSE(fs::exists(out / "pinned" /
                               ("layer_" + std::to_string(l) + "_nvfp4.arrow")));
    }
    fs::remove_all(tmp);
}

TEST_CASE("nemotron decision converter refuses bf16 profile",
          "[nemotron][convert]")
{
    namespace fs = std::filesystem;
    auto tmp = fs::temp_directory_path() / "nemotron_decision_conv_bf16";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    ndtest::WriteCheckpoint(tmp, TOKENIZER_TEST_DATA_DIR
                                     "/synthetic_nemotron_decision_tok.json");
    auto st = ConvertNemotronDecisionModel(tmp.string(), tmp.string(),
                                           lsxcommon::CodecProfile::kBf16);
    CHECK_FALSE(st.ok());
    fs::remove_all(tmp);
}

// ZAYA1.5-8B-Diffusion stage-1 TDD: frozen geometry + classifier.
// These tests are deliberately written before the converter implementation.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/int8_quant.h"
#include "lsxcommon/schema.h"
#include "lsxcommon/zaya_moe_convert.h"

#include "nvfp4_scale.h"

#include "test_zaya_moe_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

using namespace lsxcommon::zaya;

TEST_CASE("zaya frozen passport matches the checkpoint", "[zaya-moe-convert]")
{
    using namespace lsxcommon::zaya::frozen;
    CHECK(kHidden == 2048);
    CHECK(kLayers == 40);
    CHECK(kHeads == 8);
    CHECK(kKvHeads == 2);
    CHECK(kHeadDim == 128);
    CHECK(kQSize == 1024);
    CHECK(kKvSize == 256);
    CHECK(kIntermediate == 2048);
    CHECK(kExperts == 16);
    CHECK(kTopK == 1);
    CHECK(kRouterClasses == 17);
    CHECK(kRouterHidden == 256);
    CHECK(kCcaTime0 == 2);
    CHECK(kCcaTime1 == 2);
    CHECK(kCcaKernel == 2);
    CHECK(kConvChannels == 1280);
    CHECK(kRotaryDim == 64);
    CHECK(kVocab == 262272);
    CHECK(kMaxPositionEmbeddings == 131072);
    CHECK(kBosId == 2);
    CHECK(kPadId == 0);
    CHECK(kEosPrimary == 106);
    CHECK(kEosSecondary == 1);
    // Measured from the checkpoint's own model.safetensors.index.json: 1286
    // keys in total, of which the three diffusion draft heads are inactive.
    CHECK(kSourceActiveTensors == 1283);
    CHECK(kSpeculativeTensors == 3);
    CHECK(kSourceTotalTensors == 1286);
    CHECK(kLayers * kPerLayerTensors - 1 + kGlobalTensors ==
          kSourceActiveTensors);
    CHECK(IsEos(1));
    CHECK(IsEos(106));
    CHECK_FALSE(IsEos(2));
}

TEST_CASE("zaya tensor classifier covers active and speculative tensors",
          "[zaya-moe-convert]")
{
    using K = ZayaTensorKind;
    auto cl = [](const std::string &name) { return classify_zaya_tensor(name); };

    CHECK(cl("model.embed_tokens.weight").kind == K::Embed);
    CHECK(cl("model.norm.weight").kind == K::FinalNorm);
    CHECK(cl("model.input_hidden_states_scale").kind == K::InputScale);
    CHECK(cl("model.input_hidden_states_bias").kind == K::InputBias);

    CHECK(cl("model.layers.3.input_layernorm.weight").kind == K::InputNorm);
    CHECK(cl("model.layers.3.post_attention_layernorm.weight").kind == K::PostAttentionNorm);
    CHECK(cl("model.layers.3.self_attn.qkv_proj.q_proj.weight").kind == K::AttnQ);
    CHECK(cl("model.layers.3.self_attn.qkv_proj.k_proj.weight").kind == K::AttnK);
    CHECK(cl("model.layers.3.self_attn.qkv_proj.v_proj_current.weight").kind == K::AttnVCurrent);
    CHECK(cl("model.layers.3.self_attn.qkv_proj.v_proj_delayed.weight").kind == K::AttnVDelayed);
    CHECK(cl("model.layers.3.self_attn.o_proj.weight").kind == K::AttnO);
    CHECK(cl("model.layers.3.self_attn.qkv_proj.conv_qk_depthwise.weight").kind
          == K::AttnCcaDepthwise);
    CHECK(cl("model.layers.3.self_attn.qkv_proj.conv_qk_depthwise.bias").kind
          == K::AttnCcaDepthwiseBias);
    CHECK(cl("model.layers.3.self_attn.qkv_proj.conv_qk_grouped.weight").kind
          == K::AttnCcaGrouped);
    CHECK(cl("model.layers.3.self_attn.qkv_proj.conv_qk_grouped.bias").kind
          == K::AttnCcaGroupedBias);
    CHECK(cl("model.layers.3.self_attn.qk_norm.temp").kind == K::AttnQkTemp);

    CHECK(cl("model.layers.3.mlp.gate.down_proj.weight").kind == K::RouterDown);
    CHECK(cl("model.layers.3.mlp.gate.down_proj.bias").kind == K::RouterDownBias);
    CHECK(cl("model.layers.3.mlp.gate.router_states_scale").kind == K::RouterStateScale);
    CHECK(cl("model.layers.3.mlp.gate.router_mlp.norm.weight").kind == K::RouterNorm);
    CHECK(cl("model.layers.3.mlp.gate.router_mlp.fc1.weight").kind == K::RouterFc1);
    CHECK(cl("model.layers.3.mlp.gate.router_mlp.fc1.bias").kind == K::RouterFc1Bias);
    CHECK(cl("model.layers.3.mlp.gate.router_mlp.fc2.weight").kind == K::RouterFc2);
    CHECK(cl("model.layers.3.mlp.gate.router_mlp.fc2.bias").kind == K::RouterFc2Bias);
    CHECK(cl("model.layers.3.mlp.gate.router_mlp.out_proj.weight").kind == K::RouterOut);
    CHECK(cl("model.layers.3.mlp.gate.balancing_biases").kind == K::RouterBalancing);
    CHECK(cl("model.layers.3.mlp.experts.gate_up_proj").kind == K::ExpertsGateUp);
    CHECK(cl("model.layers.3.mlp.experts.down_proj").kind == K::ExpertsDown);

    CHECK(cl("model.layers.3.post_attention_residual_scale.hidden_states_scale").kind
          == K::PostAttnHiddenScale);
    CHECK(cl("model.layers.3.post_attention_residual_scale.residual_bias").kind
          == K::PostAttnResidualBias);
    CHECK(cl("model.layers.3.post_mlp_residual_scale.hidden_states_scale").kind
          == K::PostMlpHiddenScale);
    CHECK(cl("model.layers.3.post_mlp_residual_scale.residual_bias").kind
          == K::PostMlpResidualBias);

    const auto expert = cl("model.layers.3.mlp.experts.gate_up_proj");
    CHECK(expert.layer == 3);
    CHECK(cl("model.layers.39.mlp.experts.down_proj").layer == 39);
    CHECK(cl("model.layers.1.mlp.gate.router_states_scale").layer == 1);
    CHECK(cl("model.layers.0.mlp.gate.router_states_scale").kind == K::Unknown);

    CHECK(cl("diffusion_output_layer.weight").kind == K::Speculative);
    CHECK(cl("diffusion_markov_head.w1").kind == K::Speculative);
    CHECK(cl("diffusion_markov_head.w2").kind == K::Speculative);
    CHECK(cl("totally.unknown.name").kind == K::Unknown);
    CHECK(cl("").kind == K::Unknown);

    CHECK(zaya_tensor_is_nvfp4(K::ExpertsGateUp));
    CHECK(zaya_tensor_is_nvfp4(K::ExpertsDown));
    CHECK_FALSE(zaya_tensor_is_nvfp4(K::AttnQ));
    CHECK_FALSE(zaya_tensor_is_nvfp4(K::RouterDown));
    CHECK_FALSE(zaya_tensor_is_nvfp4(K::Embed));
    CHECK_FALSE(zaya_tensor_is_nvfp4(K::Speculative));
    CHECK(zaya_tensor_is_routed_expert(K::ExpertsGateUp));
    CHECK(zaya_tensor_is_routed_expert(K::ExpertsDown));
    CHECK_FALSE(zaya_tensor_is_routed_expert(K::AttnQ));
}

TEST_CASE("zaya synthetic fixture covers every source tensor class",
          "[zaya-moe-convert]")
{
    const auto &c = zayatest::TestCfg();
    CHECK(c.q_size == 64);
    CHECK(c.kv_size == 32);
    CHECK(c.experts == 4);
    CHECK(c.router_classes == 5);
    // 4 globals; layer 0 has 31 tensors, the other three layers have 32
    // each (they add the cross-layer router_states_scale).
    CHECK(zayatest::ActiveTensorCount() == 131);
    CHECK(zayatest::DraftTensors().size() == 3);
}

namespace {

std::string ReadText(const std::filesystem::path &p)
{
    std::ifstream f(p);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

bool HasTensor(const std::vector<lsxcommon::TensorRecord> &records,
               const std::string &name)
{
    for (const auto &r : records)
        if (r.name == name) return true;
    return false;
}

float E2M1Host(int nib)
{
    static constexpr float k[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                                   2.0f, 3.0f, 4.0f, 6.0f};
    const float v = k[nib & 7];
    return (nib & 8) ? -v : v;
}

float Bf16At(const std::vector<uint8_t> &bytes, size_t index)
{
    const uint16_t u = static_cast<uint16_t>(bytes[index * 2]) |
                       (static_cast<uint16_t>(bytes[index * 2 + 1]) << 8);
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

std::vector<float> Dequant(const std::vector<uint8_t> &packed,
                           const std::vector<uint8_t> &scales, float gs,
                           int64_t n)
{
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t byte = packed[static_cast<size_t>(i) >> 1];
        const int nib = (i & 1) ? (byte >> 4) : (byte & 0xF);
        out[static_cast<size_t>(i)] =
            E2M1Host(nib) * lsxcommon::nvfp4::E4m3ToFloat(
                                scales[static_cast<size_t>(i) >> 4]) *
            gs;
    }
    return out;
}

double RelL2(const std::vector<float> &a, const std::vector<float> &b)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        num += d * d;
        den += static_cast<double>(b[i]) * b[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

const synthtest::FakeTensor &FindFake(
    const std::vector<synthtest::FakeTensor> &ts, const std::string &name)
{
    for (const auto &t : ts)
        if (t.name == name) return t;
    REQUIRE(false);
    return ts.front();
}

std::vector<float> SourceSlice(const std::vector<synthtest::FakeTensor> &ts,
                               const std::string &name, int64_t offset,
                               int64_t count)
{
    const auto &t = FindFake(ts, name);
    std::vector<float> out(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i)
        out[static_cast<size_t>(i)] = Bf16At(t.data, offset + i);
    return out;
}

void CheckResidualImproves(const std::vector<uint8_t> &bp,
                           const std::vector<uint8_t> &bs, float bgs,
                           const std::vector<uint8_t> &rp,
                           const std::vector<uint8_t> &rs, float rgs,
                           const std::vector<float> &source, int64_t n)
{
    const auto base = Dequant(bp, bs, bgs, n);
    const auto res = Dequant(rp, rs, rgs, n);
    std::vector<float> combined(base.size());
    for (size_t i = 0; i < base.size(); ++i) combined[i] = base[i] + res[i];
    const double base_err = RelL2(base, source);
    const double res_err = RelL2(combined, source);
    INFO("base rel-L2 " << base_err << " base+res " << res_err);
    CHECK(res_err < base_err * 0.5);
}

} // namespace

TEST_CASE("ParseZayaConfig reads the complete synthetic geometry",
          "[zaya-moe-convert]")
{
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "lsx_zaya_cfg";
    fs::remove_all(dir);
    fs::create_directories(dir);
    zayatest::WriteConfig(dir);

    const auto top = ParseZayaConfig(dir.string());
    INFO(top.error_msg);
    REQUIRE(top.error_msg.empty());
    const auto &c = zayatest::TestCfg();
    CHECK(top.num_layers == c.layers);
    CHECK(top.hidden_size == c.hidden);
    CHECK(top.num_attention_heads == c.heads);
    CHECK(top.num_key_value_heads == c.kv_heads);
    CHECK(top.head_dim == c.head_dim);
    CHECK(top.q_size == c.q_size);
    CHECK(top.kv_size == c.kv_size);
    CHECK(top.intermediate_size == c.intermediate);
    CHECK(top.num_experts == c.experts);
    CHECK(top.num_experts_per_tok == c.top_k);
    CHECK(top.router_classes == c.router_classes);
    CHECK(top.router_hidden_size == c.router_hidden);
    CHECK(top.vocab_size == c.vocab);
    CHECK(top.cca_time0 == c.cca_time0);
    CHECK(top.cca_time1 == c.cca_time1);
    CHECK(top.conv_kernel_size == 2);
    CHECK(top.conv_channels == c.q_size + c.kv_size);
    CHECK(top.rotary_dim == c.head_dim / 2);
    CHECK(top.bos_id == c.bos);
    CHECK(top.pad_id == c.pad);
    CHECK(top.eos_primary == c.eos_primary);
    CHECK(top.eos_secondary == c.eos_secondary);
    CHECK(top.max_position_embeddings == 1024);
    REQUIRE(top.layer_types.size() == static_cast<size_t>(c.layers));
    for (const auto &kind : top.layer_types) CHECK(kind == "hybrid");
    fs::remove_all(dir);
}

TEST_CASE("ParseZayaConfig refuses semantic drift and malformed geometry",
          "[zaya-moe-convert]")
{
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "lsx_zaya_cfg_bad";
    auto rewrite = [&](const char *needle, const char *replacement) {
        fs::remove_all(dir);
        fs::create_directories(dir);
        zayatest::WriteConfig(dir);
        std::string json = ReadText(dir / "config.json");
        const auto at = json.find(needle);
        REQUIRE(at != std::string::npos);
        json.replace(at, std::char_traits<char>::length(needle), replacement);
        std::ofstream(dir / "config.json") << json;
        return ParseZayaConfig(dir.string());
    };

    CHECK_FALSE(rewrite("\"num_experts_per_tok\":1",
                        "\"num_experts_per_tok\":2").error_msg.empty());
    CHECK_FALSE(rewrite("\"hidden_act\":\"silu\"",
                        "\"hidden_act\":\"gelu\"").error_msg.empty());
    CHECK_FALSE(rewrite("\"attention_bias\":false",
                        "\"attention_bias\":true").error_msg.empty());
    CHECK_FALSE(rewrite("\"tie_word_embeddings\":true",
                        "\"tie_word_embeddings\":false").error_msg.empty());
    CHECK_FALSE(rewrite("\"cca_time0\":2", "\"cca_time0\":3").error_msg.empty());
    CHECK_FALSE(rewrite("\"model_type\":\"zaya\"",
                        "\"model_type\":\"other\"").error_msg.empty());
    CHECK_FALSE(rewrite("\"layer_types\":[\"hybrid\",\"hybrid\","
                        "\"hybrid\",\"hybrid\"]",
                        "\"layer_types\":[\"hybrid\",\"full_attention\","
                        "\"hybrid\",\"hybrid\"]").error_msg.empty());
    CHECK_FALSE(rewrite("\"partial_rotary_factor\":0.5",
                        "\"partial_rotary_factor\":1.5").error_msg.empty());
    fs::remove_all(dir);
}

TEST_CASE("ConvertZayaModel writes a complete synthetic NVFP4 tree",
          "[zaya-moe-convert]")
{
    namespace fs = std::filesystem;
    const fs::path in = fs::temp_directory_path() / "lsx_zaya_convert_in";
    const fs::path out = fs::temp_directory_path() / "lsx_zaya_convert_out";
    fs::remove_all(in);
    fs::remove_all(out);
    REQUIRE(zayatest::BuildSyntheticCheckpoint(in, true) ==
            zayatest::ActiveTensorCount() + 3);

    const auto st = ConvertZayaModel(in.string(), out.string());
    INFO(st.ToString());
    REQUIRE(st.ok());

    REQUIRE(fs::exists(out / "model.index.json"));
    REQUIRE(fs::exists(out / "pinned" / "global.arrow"));
    REQUIRE(fs::exists(out / "pinned" / "layer_0.arrow"));
    REQUIRE(fs::exists(out / "pinned" / "layer_3.arrow"));
    REQUIRE(fs::exists(out / "pinned" / "tokenizer_vocab.arrow"));
    REQUIRE(fs::exists(out / "pinned" / "tokenizer_merges.arrow"));
    REQUIRE(fs::exists(out / "chat_template.jinja"));
    // v1 ships no ballast: the draft heads are counted and NAMED, but no plane
    // is written (lsxforge --verify refuses a file the load path cannot reach).
    REQUIRE_FALSE(fs::exists(out / "speculative"));
    for (int l = 0; l < zayatest::TestCfg().layers; ++l)
        for (int e = 0; e < zayatest::TestCfg().experts; ++e)
            REQUIRE(fs::exists(out / "experts" /
                               absl::StrCat("layer_", l) /
                               absl::StrCat("exp_", e, ".arrow")));

    const auto top = LoadZayaTopology(out.string());
    INFO(top.error_msg);
    REQUIRE(top.error_msg.empty());
    CHECK(top.num_layers == zayatest::TestCfg().layers);
    CHECK(top.hidden_size == zayatest::TestCfg().hidden);
    CHECK(top.active_tensors == zayatest::ActiveTensorCount());
    CHECK(top.speculative_tensors == 3);
    CHECK(top.total_source_tensors == zayatest::ActiveTensorCount() + 3);
    CHECK(top.expert_tensor_count == zayatest::TestCfg().layers * 2);
    CHECK(top.nvfp4_tensor_count == zayatest::TestCfg().layers *
                                        zayatest::TestCfg().experts * 6);
    CHECK(top.total_pinned_tensors == zayatest::ActiveTensorCount());
    CHECK(top.eos_primary == zayatest::TestCfg().eos_primary);
    CHECK(top.eos_secondary == zayatest::TestCfg().eos_secondary);
    CHECK(top.vram.min_bytes > 0);

    auto raw = lsxcommon::ReadRecordBatchFromFile(out / "pinned" / "global.arrow");
    REQUIRE(raw.ok());
    auto records = lsxcommon::PinnedSchema::UnpackBatch(*raw);
    REQUIRE(records.ok());
    CHECK(HasTensor(*records, "model.embed_tokens.weight"));
    CHECK(HasTensor(*records, "model.input_hidden_states_scale"));
    CHECK(HasTensor(*records, "model.input_hidden_states_bias"));
    CHECK(HasTensor(*records, "model.norm.weight"));

    REQUIRE(top.speculative_names.size() == 3);
    CHECK(std::find(top.speculative_names.begin(), top.speculative_names.end(),
                    "diffusion_output_layer.weight") !=
          top.speculative_names.end());
    CHECK(std::find(top.speculative_names.begin(), top.speculative_names.end(),
                    "diffusion_markov_head.w1") != top.speculative_names.end());
    CHECK(std::find(top.speculative_names.begin(), top.speculative_names.end(),
                    "diffusion_markov_head.w2") != top.speculative_names.end());

    auto layer = lsxcommon::ReadRecordBatchFromFile(out / "pinned" / "layer_0.arrow");
    REQUIRE(layer.ok());
    auto layer_records = lsxcommon::PinnedSchema::UnpackBatch(*layer);
    REQUIRE(layer_records.ok());
    CHECK(HasTensor(*layer_records,
                    "model.layers.0.mlp.gate.router_states_scale") == false);
    CHECK(HasTensor(*layer_records,
                    "model.layers.0.mlp.gate.down_proj.weight"));
    CHECK(HasTensor(*layer_records,
                    "model.layers.0.self_attn.qkv_proj.conv_qk_grouped.weight"));

    fs::remove_all(in);
    fs::remove_all(out);
}

TEST_CASE("zaya artifact accounting excludes the stored-out draft heads",
          "[zaya-moe-convert]")
{
    namespace fs = std::filesystem;
    const fs::path in = fs::temp_directory_path() / "lsx_zaya_vram_in";
    const fs::path out = fs::temp_directory_path() / "lsx_zaya_vram_out";
    fs::remove_all(in);
    fs::remove_all(out);
    REQUIRE(zayatest::BuildSyntheticCheckpoint(in, true) > 0);
    const auto st = ConvertZayaModel(in.string(), out.string());
    INFO(st.ToString());
    REQUIRE(st.ok());
    const auto top = LoadZayaTopology(out.string());
    INFO(top.error_msg);
    REQUIRE(top.error_msg.empty());

    const auto &cfg = zayatest::TestCfg();
    lsxcommon::VramGeometry vg;
    vg.hidden_dim = cfg.hidden;
    vg.kv_dim = cfg.kv_size;
    vg.num_attn_layers = cfg.layers;
    vg.num_moe_layers = cfg.layers;
    vg.experts_per_layer = cfg.experts;
    vg.context_length = 1024;
    std::vector<lsxcommon::VramTensorInfo> inventory;
    for (const auto &t : zayatest::Tensors())
    {
        int64_t numel = 1;
        for (const int64_t d : t.shape) numel *= d;
        inventory.push_back({t.name, numel,
                             static_cast<int64_t>(t.data.size()),
                             t.shape.size() >= 2 ? t.shape[0] : 0});
    }
    const lsxcommon::VramTensorPolicy policy{
        +[](const std::string &n) {
            return zaya_tensor_is_nvfp4(classify_zaya_tensor(n).kind);
        },
        +[](const std::string &) {
            return lsxcommon::VramTensorClass::Resident;
        },
        nullptr,
        +[](const std::string &n) {
            return zaya_tensor_is_nvfp4(classify_zaya_tensor(n).kind);
        },
        1};
    const auto want = lsxcommon::EstimateVram(inventory, policy, vg);

    CHECK(top.vram.min_bytes == want.min_bytes);
    CHECK(top.vram.optimal_bytes == want.optimal_bytes);
    CHECK(top.vram.max_bytes == want.max_bytes);
    CHECK(top.vram.context_tokens == want.context_tokens);
    CHECK(top.total_pinned_tensors == zayatest::ActiveTensorCount());
    CHECK(top.nvfp4_tensor_count == zayatest::TestCfg().layers *
                                        zayatest::TestCfg().experts * 6);

    fs::remove_all(in);
    fs::remove_all(out);
}

TEST_CASE("zaya writes a residual plane that reconstructs better than the base",
          "[zaya-moe-convert]")
{
    namespace fs = std::filesystem;
    const fs::path in = fs::temp_directory_path() / "lsx_zaya_residual_in";
    const fs::path out = fs::temp_directory_path() / "lsx_zaya_residual_out";
    fs::remove_all(in);
    fs::remove_all(out);
    REQUIRE(zayatest::BuildSyntheticCheckpoint(in, true) > 0);
    const auto st = ConvertZayaModel(in.string(), out.string());
    INFO(st.ToString());
    REQUIRE(st.ok());

    const auto &cfg = zayatest::TestCfg();
    for (int l = 0; l < cfg.layers; ++l)
        for (int e = 0; e < cfg.experts; ++e)
        {
            const fs::path dir = out / "experts" /
                                 absl::StrCat("layer_", l);
            REQUIRE(fs::exists(dir / absl::StrCat("exp_", e, ".arrow")));
            REQUIRE(fs::exists(dir / absl::StrCat("exp_", e, "_res.arrow")));
        }

    auto base_batch = lsxcommon::ReadRecordBatchFromFile(
        out / "experts" / "layer_0" / "exp_0.arrow");
    REQUIRE(base_batch.ok());
    auto base = lsxcommon::ExpertSchema::UnpackBatch(*base_batch);
    REQUIRE(base.ok());
    const auto &b = *base;
    auto res_batch = lsxcommon::ReadRecordBatchFromFile(
        out / "experts" / "layer_0" / "exp_0_res.arrow");
    REQUIRE(res_batch.ok());
    auto res = lsxcommon::ExpertSchema::UnpackBatch(*res_batch);
    REQUIRE(res.ok());
    const auto &r = *res;

    const auto tensors = zayatest::Tensors();
    const int64_t gate_elems = static_cast<int64_t>(cfg.intermediate) *
                               cfg.hidden;
    const std::string gu =
        "model.layers.0.mlp.experts.gate_up_proj";
    const std::string dn = "model.layers.0.mlp.experts.down_proj";
    CheckResidualImproves(b.w1_packed, b.w1_scales,
                          b.w1_global_scale, r.w1_packed,
                          r.w1_scales, r.w1_global_scale,
                          SourceSlice(tensors, gu, 0, gate_elems), gate_elems);
    CheckResidualImproves(b.w3_packed, b.w3_scales,
                          b.w3_global_scale, r.w3_packed,
                          r.w3_scales, r.w3_global_scale,
                          SourceSlice(tensors, gu, gate_elems, gate_elems),
                          gate_elems);
    const int64_t down_elems = static_cast<int64_t>(cfg.hidden) *
                               cfg.intermediate;
    CheckResidualImproves(b.w2_packed, b.w2_scales,
                          b.w2_global_scale, r.w2_packed,
                          r.w2_scales, r.w2_global_scale,
                          SourceSlice(tensors, dn, 0, down_elems), down_elems);

    fs::remove_all(in);
    fs::remove_all(out);
}

TEST_CASE("ConvertZayaModel rejects an unclassified tensor",
          "[zaya-moe-convert]")
{
    namespace fs = std::filesystem;
    const fs::path in = fs::temp_directory_path() / "lsx_zaya_unknown_in";
    const fs::path out = fs::temp_directory_path() / "lsx_zaya_unknown_out";
    fs::remove_all(in);
    fs::remove_all(out);
    REQUIRE(zayatest::BuildSyntheticCheckpoint(in, true) > 0);
    synthtest::FakeTensor unknown;
    unknown.name = "model.layers.0.mystery.weight";
    unknown.dtype = "BF16";
    unknown.shape = {2, 2};
    unknown.data = synthtest::MakeBf16Values(4, [](int64_t) { return 1.0f; });
    synthtest::WriteSafetensors(in, "unknown.safetensors", {unknown});

    const auto st = ConvertZayaModel(in.string(), out.string());
    INFO(st.ToString());
    CHECK_FALSE(st.ok());
    CHECK(st.ToString().find("mystery") != std::string::npos);
    fs::remove_all(in);
    fs::remove_all(out);
}

// ── int8-w8a16 profile (TDD) ────────────────────────────────────────────────
namespace {

const lsxcommon::TensorRecord *FindRecord(
    const std::vector<lsxcommon::TensorRecord> &records,
    const std::string &name)
{
    for (const auto &r : records)
        if (r.name == name) return &r;
    return nullptr;
}

std::vector<float> DequantInt8Rows(const lsxcommon::PackedExpert &pe,
                                   int which, int64_t rows, int64_t cols)
{
    const std::vector<uint8_t> *q = &pe.w1_packed;
    const std::vector<uint8_t> *s = &pe.w1_scales;
    if (which == 2) { q = &pe.w2_packed; s = &pe.w2_scales; }
    if (which == 3) { q = &pe.w3_packed; s = &pe.w3_scales; }
    std::vector<float> out(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        float scale = 0.0f;
        std::memcpy(&scale, s->data() + r * 4, sizeof(float));
        for (int64_t c = 0; c < cols; ++c)
            out[static_cast<size_t>(r * cols + c)] =
                static_cast<float>(
                    static_cast<int8_t>((*q)[static_cast<size_t>(r * cols + c)])) *
                scale;
    }
    return out;
}

} // namespace

TEST_CASE("ConvertZayaModel writes an int8-w8a16 tree without residual",
          "[zaya-moe-convert]")
{
    namespace fs = std::filesystem;
    const fs::path in = fs::temp_directory_path() / "lsx_zaya_int8_in";
    const fs::path out = fs::temp_directory_path() / "lsx_zaya_int8_out";
    fs::remove_all(in);
    fs::remove_all(out);
    REQUIRE(zayatest::BuildSyntheticCheckpoint(in, true) > 0);
    const auto st = ConvertZayaModel(in.string(), out.string(),
                                     lsxcommon::CodecProfile::kInt8W8A16);
    INFO(st.ToString());
    REQUIRE(st.ok());

    const auto &cfg = zayatest::TestCfg();
    for (int l = 0; l < cfg.layers; ++l)
        for (int e = 0; e < cfg.experts; ++e) {
            REQUIRE(fs::exists(out / "experts" /
                               absl::StrCat("layer_", l) /
                               absl::StrCat("exp_", e, ".arrow")));
            REQUIRE_FALSE(fs::exists(
                lsxcommon::zaya::ZayaExpertResidualArrowPath(out, l, e)));
        }

    auto exp_batch = lsxcommon::ReadRecordBatchFromFile(
        out / "experts" / "layer_0" / "exp_0.arrow");
    REQUIRE(exp_batch.ok());
    auto exp = lsxcommon::ExpertSchema::UnpackBatch(*exp_batch);
    REQUIRE(exp.ok());
    CHECK(exp->dtype == "I8");
    CHECK(exp->w1_packed.size() ==
          static_cast<size_t>(cfg.intermediate) * cfg.hidden);
    CHECK(exp->w1_scales.size() ==
          static_cast<size_t>(cfg.intermediate) * sizeof(float));
    CHECK(exp->w2_packed.size() ==
          static_cast<size_t>(cfg.hidden) * cfg.intermediate);
    CHECK(exp->w2_scales.size() == static_cast<size_t>(cfg.hidden) * 4);
    CHECK(exp->w3_packed.size() ==
          static_cast<size_t>(cfg.intermediate) * cfg.hidden);
    CHECK(exp->w1_global_scale == 1.0f);

    auto global_batch = lsxcommon::ReadRecordBatchFromFile(
        out / "pinned" / "global.arrow");
    REQUIRE(global_batch.ok());
    auto globals = lsxcommon::PinnedSchema::UnpackBatch(*global_batch);
    REQUIRE(globals.ok());
    const auto *embed = FindRecord(*globals, "model.embed_tokens.weight");
    const auto *embed_sc =
        FindRecord(*globals, "model.embed_tokens.weight.scale");
    REQUIRE(embed != nullptr);
    REQUIRE(embed_sc != nullptr);
    CHECK(embed->dtype == "I8");
    CHECK(embed->shape == std::vector<int64_t>{cfg.vocab, cfg.hidden});
    CHECK(embed_sc->dtype == "F32");
    CHECK(embed_sc->shape == std::vector<int64_t>{cfg.vocab});
    // Non-matrix parameters keep their source precision.
    const auto *norm = FindRecord(*globals, "model.norm.weight");
    REQUIRE(norm != nullptr);
    CHECK(norm->dtype == "BF16");

    auto layer_batch = lsxcommon::ReadRecordBatchFromFile(
        out / "pinned" / "layer_0.arrow");
    REQUIRE(layer_batch.ok());
    auto layer = lsxcommon::PinnedSchema::UnpackBatch(*layer_batch);
    REQUIRE(layer.ok());
    for (const char *suffix : {"self_attn.qkv_proj.q_proj.weight",
                               "self_attn.qkv_proj.k_proj.weight",
                               "self_attn.qkv_proj.v_proj_current.weight",
                               "self_attn.qkv_proj.v_proj_delayed.weight",
                               "self_attn.o_proj.weight"}) {
        const std::string name =
            std::string("model.layers.0.") + suffix;
        const auto *w = FindRecord(*layer, name);
        const auto *s = FindRecord(*layer, name + ".scale");
        REQUIRE(w != nullptr);
        REQUIRE(s != nullptr);
        CHECK(w->dtype == "I8");
        CHECK(s->dtype == "F32");
    }
    const auto *router =
        FindRecord(*layer, "model.layers.0.mlp.gate.down_proj.weight");
    REQUIRE(router != nullptr);
    CHECK(router->dtype == "BF16");
    const auto *conv = FindRecord(
        *layer, "model.layers.0.self_attn.qkv_proj.conv_qk_grouped.weight");
    REQUIRE(conv != nullptr);
    CHECK(conv->dtype == "BF16");

    const auto top = LoadZayaTopology(out.string());
    INFO(top.error_msg);
    REQUIRE(top.error_msg.empty());
    CHECK(top.nvfp4_tensor_count == 0);
    CHECK(top.int8_tensor_count == cfg.layers * cfg.experts * 3 +
                                      cfg.layers * 5 + 1);
    CHECK(top.total_pinned_tensors == zayatest::ActiveTensorCount());
    CHECK(top.vram.min_bytes > 0);
    fs::remove_all(in);
    fs::remove_all(out);
}

TEST_CASE("zaya int8 experts reconstruct the source within the int8 bound",
          "[zaya-moe-convert]")
{
    namespace fs = std::filesystem;
    const fs::path in = fs::temp_directory_path() / "lsx_zaya_int8q_in";
    const fs::path out = fs::temp_directory_path() / "lsx_zaya_int8q_out";
    fs::remove_all(in);
    fs::remove_all(out);
    REQUIRE(zayatest::BuildSyntheticCheckpoint(in, true) > 0);
    REQUIRE(ConvertZayaModel(in.string(), out.string(),
                             lsxcommon::CodecProfile::kInt8W8A16)
                .ok());
    const auto &cfg = zayatest::TestCfg();
    const auto tensors = zayatest::Tensors();
    auto batch = lsxcommon::ReadRecordBatchFromFile(
        out / "experts" / "layer_0" / "exp_0.arrow");
    REQUIRE(batch.ok());
    auto pe = lsxcommon::ExpertSchema::UnpackBatch(*batch);
    REQUIRE(pe.ok());
    const int64_t gate_elems =
        static_cast<int64_t>(cfg.intermediate) * cfg.hidden;
    const auto source_gate =
        SourceSlice(tensors, "model.layers.0.mlp.experts.gate_up_proj", 0,
                    gate_elems);
    const auto got = DequantInt8Rows(
        *pe, 1, cfg.intermediate, cfg.hidden);
    const double rel = RelL2(got, source_gate);
    INFO("int8 expert rel-L2 " << rel);
    CHECK(rel < 0.01);
    // Per-row bound: the quantizer's own contract, plus 1 ulp of f32 slack.
    for (int r = 0; r < cfg.intermediate; ++r) {
        float peak = 0.0f;
        for (int c = 0; c < cfg.hidden; ++c)
            peak = std::max(peak,
                            std::fabs(source_gate[static_cast<size_t>(
                                r * cfg.hidden + c)]));
        const float bound =
            lsxcommon::int8q::Int8MaxAbsErrorBound(peak) + 1e-7f;
        for (int c = 0; c < cfg.hidden; ++c) {
            const size_t i = static_cast<size_t>(r * cfg.hidden + c);
            CHECK(std::fabs(got[i] - source_gate[i]) <= bound);
        }
    }
    fs::remove_all(in);
    fs::remove_all(out);
}

// Mellum2 converter stage (Model Ingestion Protocol stages 1/2): config parsing,
// tensor classification, quantization policy, and — from Task 2 — a synthetic
// end-to-end conversion labelled `convert` with a bounded TIMEOUT.
//
// The frozen geometry gate is relaxed for the fixture with
// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY (a test property, never a compile define).
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "lsxcommon/mellum_moe_convert.h"
#include <lsxcommon/mellum_moe_constants.h>

using namespace lsxcommon::mellum;
namespace fs = std::filesystem;

namespace {

std::string ReadAll(const fs::path &p)
{
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// The checkpoint's config.json, verbatim in the fields the converter reads.
std::string RealConfigJson()
{
    return R"({
  "architectures": ["MellumForCausalLM"],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 0,
  "dtype": "bfloat16",
  "eos_token_id": 28,
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 2304,
  "intermediate_size": 7168,
  "layer_types": ["sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention"],
  "mlp_layer_types": ["sparse","sparse","sparse","sparse","sparse","sparse","sparse","sparse",
                      "sparse","sparse","sparse","sparse","sparse","sparse","sparse","sparse",
                      "sparse","sparse","sparse","sparse","sparse","sparse","sparse","sparse",
                      "sparse","sparse","sparse","sparse"],
  "max_position_embeddings": 131072,
  "model_type": "mellum",
  "moe_intermediate_size": 896,
  "norm_topk_prob": true,
  "num_attention_heads": 32,
  "num_experts": 64,
  "num_experts_per_tok": 8,
  "num_hidden_layers": 28,
  "num_key_value_heads": 4,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {
    "full_attention": {"rope_type": "yarn", "rope_theta": 500000.0, "factor": 16.0,
                       "original_max_position_embeddings": 8192, "beta_fast": 32.0,
                       "beta_slow": 1.0, "attention_factor": 1.2772588722239782},
    "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0}
  },
  "sliding_window": 1024,
  "tie_word_embeddings": false,
  "use_sliding_window": true,
  "vocab_size": 98304
})";
}

fs::path WriteConfigDir(const std::string &json)
{
    fs::path dir = fs::temp_directory_path() / "lsx_mellum_cfg";
    fs::remove_all(dir);
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << json;
    return dir;
}

} // namespace

TEST_CASE("ParseMellumConfig reads the geometry, the layer table and both rope "
          "blocks",
          "[mellum][convert]")
{
    const fs::path dir = WriteConfigDir(RealConfigJson());
    auto top = ParseMellumConfig(dir.string());
    REQUIRE(top.error_msg.empty());

    CHECK(top.hidden_size == 2304);
    CHECK(top.num_layers == 28);
    CHECK(top.num_attention_heads == 32);
    CHECK(top.num_key_value_heads == 4);
    CHECK(top.head_dim == 128);
    CHECK(top.vocab_size == 98304);
    CHECK(top.moe_intermediate_size == 896);
    CHECK(top.num_experts == 64);
    CHECK(top.num_experts_per_tok == 8);
    CHECK(top.sliding_window == 1024);
    CHECK(top.rms_norm_eps == Catch::Approx(1e-6));
    CHECK(top.eos_token_id == 28);
    CHECK(top.bos_token_id == 0);
    CHECK(top.num_full_attn_layers == 7);

    REQUIRE(top.layer_types.size() == 28);
    CHECK(top.layer_types[0] == "sliding_attention");
    CHECK(top.layer_types[3] == "full_attention");
    CHECK(top.layer_types[27] == "full_attention");

    // Two DIFFERENT rope blocks: a single global theta decodes garbage on one
    // of the two layer kinds.
    CHECK(top.rope_theta_sliding == Catch::Approx(500000.0));
    CHECK(top.rope_theta_full == Catch::Approx(500000.0));
    CHECK(top.full_rope.yarn);
    CHECK(top.full_rope.factor == Catch::Approx(16.0));
    CHECK(top.full_rope.original_max_position_embeddings == 8192);
    CHECK(top.full_rope.attention_factor == Catch::Approx(1.2772588722239782));
    CHECK_FALSE(top.sliding_rope.yarn);

    std::error_code ec;
    fs::remove_all(dir, ec);
}

TEST_CASE("ParseMellumConfig fails on a missing config", "[mellum][convert]")
{
    auto top = ParseMellumConfig("/nonexistent_dir_lsx_mellum");
    CHECK_FALSE(top.error_msg.empty());
}

TEST_CASE("ParseMellumConfig rejects a semantics drift the kernels cannot express",
          "[mellum][convert]")
{
    const auto rewrite = [](const char *needle, const char *replacement) {
        std::string j = RealConfigJson();
        const auto at = j.find(needle);
        REQUIRE(at != std::string::npos);
        j.replace(at, std::char_traits<char>::length(needle), replacement);
        const fs::path dir = WriteConfigDir(j);
        auto top = ParseMellumConfig(dir.string());
        std::error_code ec;
        fs::remove_all(dir, ec);
        return top;
    };

    // A layer table of the wrong length: which layers use which rope table is
    // then undecidable.
    CHECK_FALSE(rewrite("\"num_hidden_layers\": 28",
                        "\"num_hidden_layers\": 27").error_msg.empty());
    // hidden_act != silu is a different activation than the SwiGLU kernel.
    CHECK_FALSE(rewrite("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"")
                    .error_msg.empty());
    // The two frozen-geometry gates below only run when the synthetic escape
    // hatch is OFF — that is the production path — so the test turns it off for
    // the duration (ctest sets it to 1 for every synthetic-geometry stage).
    const auto rewrite_frozen = [&rewrite](const char *needle,
                                          const char *replacement) {
        unsetenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY");
        auto top = rewrite(needle, replacement);
        setenv("LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY", "1", 1);
        return top;
    };
    // A full layer that is not every fourth one means the converter and the
    // kernel disagree about which rope table applies.
    CHECK_FALSE(rewrite_frozen("\"sliding_attention\",\"sliding_attention\",\"full_attention\",",
                               "\"sliding_attention\",\"full_attention\",\"sliding_attention\",")
                    .error_msg.empty());
    // A missing full_attention YaRN block would silently become plain RoPE.
    CHECK_FALSE(rewrite_frozen("\"full_attention\": {\"rope_type\": \"yarn\"",
                               "\"full_attention\": {\"rope_type\": \"default\"")
                    .error_msg.empty());
}

TEST_CASE("classify_mellum_tensor maps every real name and refuses the rest",
          "[mellum][convert]")
{
    using K = MellumTensorKind;
    const struct {
        const char *name;
        K kind;
    } kCases[] = {
        {"model.embed_tokens.weight", K::Embed},
        {"lm_head.weight", K::LmHead},
        {"model.norm.weight", K::FinalNorm},
        {"model.layers.0.input_layernorm.weight", K::InputNorm},
        {"model.layers.0.post_attention_layernorm.weight", K::PostNorm},
        {"model.layers.0.self_attn.q_proj.weight", K::AttnQ},
        {"model.layers.0.self_attn.k_proj.weight", K::AttnK},
        {"model.layers.0.self_attn.v_proj.weight", K::AttnV},
        {"model.layers.0.self_attn.o_proj.weight", K::AttnO},
        {"model.layers.0.self_attn.q_norm.weight", K::AttnQNorm},
        {"model.layers.0.self_attn.k_norm.weight", K::AttnKNorm},
        {"model.layers.7.mlp.gate.weight", K::RouterGate},
        {"model.layers.7.mlp.experts.63.gate_proj.weight", K::ExpertGate},
        {"model.layers.7.mlp.experts.63.down_proj.weight", K::ExpertDown},
        {"model.layers.7.mlp.experts.63.up_proj.weight", K::ExpertUp},
    };
    for (const auto &c : kCases) {
        INFO(c.name);
        const auto p = classify_mellum_tensor(c.name);
        CHECK(p.kind == c.kind);
    }
    CHECK(classify_mellum_tensor("model.layers.7.mlp.experts.63.gate_proj.weight")
              .layer == 7);
    CHECK(classify_mellum_tensor("model.layers.7.mlp.experts.63.up_proj.weight")
              .expert == 63);
    CHECK(classify_mellum_tensor("model.layers.0.input_layernorm.weight").layer ==
          0);
    CHECK(classify_mellum_tensor("model.layers.0.input_layernorm.weight").expert ==
          -1);

    // Names this checkpoint does not have are errors, never silent skips.
    for (const char *bad : {"model.layers.0.mlp.shared_expert.gate_proj.weight",
                            "model.layers.0.mlp.gate_proj.weight",
                            "model.layers.0.self_attn.q_proj.bias",
                            "vision_model.patch_embed.weight",
                            "model.layers.28.self_attn.q_proj.weight"})
        CHECK(classify_mellum_tensor(bad).kind == K::Unknown);
}

TEST_CASE("mellum quantization policy keeps norms, router and edges precise",
          "[mellum][convert]")
{
    using K = MellumTensorKind;
    CHECK(mellum_tensor_is_nvfp4(K::AttnQ));
    CHECK(mellum_tensor_is_nvfp4(K::AttnO));
    CHECK(mellum_tensor_is_nvfp4(K::ExpertGate));
    CHECK(mellum_tensor_is_nvfp4(K::ExpertDown));
    CHECK(mellum_tensor_is_nvfp4(K::ExpertUp));
    // The router moves the top-k SELECTION, the norms are per-head scales and
    // the head multiplies every logit: all three stay precise.
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::RouterGate));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::AttnQNorm));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::AttnKNorm));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::InputNorm));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::FinalNorm));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::Embed));
    CHECK_FALSE(mellum_tensor_is_nvfp4(K::LmHead));

    CHECK(mellum_tensor_is_routed_expert(K::ExpertGate));
    CHECK(mellum_tensor_is_routed_expert(K::ExpertUp));
    CHECK(mellum_tensor_is_routed_expert(K::ExpertDown));
    CHECK_FALSE(mellum_tensor_is_routed_expert(K::RouterGate));
    // This checkpoint has no shared expert at all.
    CHECK_FALSE(mellum_tensor_has_shared_expert());
}

// ── Synthetic end-to-end conversion (label `convert`, bounded TIMEOUT) ──────
//
// A real 12.1B checkpoint must never be converted by a test: this runs the whole
// pipeline on the tiny fixture, which still carries everything the family is
// (hybrid layer table, routed-only 8-expert MoE, two rope blocks).
#include "test_mellum_moe_fixture.h"

#include <lsxcommon/converter.h>
#include <lsxcommon/fast_load.h>
#include <lsxcommon/schema.h>

#include <arrow/api.h>

#include <cstdlib>

namespace {

namespace fs = std::filesystem;

struct Converted {
    fs::path in;
    fs::path out;
};

Converted BuildConverted()
{
    Converted c;
    c.in = fs::temp_directory_path() / "lsx_mellum_e2e_in";
    c.out = fs::temp_directory_path() / "lsx_mellum_e2e_out";
    std::error_code ec;
    fs::remove_all(c.in, ec);
    fs::remove_all(c.out, ec);
    REQUIRE(mellum_test::BuildSyntheticCheckpoint(c.in) > 0);
    auto st = ConvertMellumModel(c.in.string(), c.out.string());
    INFO(st.ToString());
    REQUIRE(st.ok());
    return c;
}

} // namespace

TEST_CASE("mellum conversion writes the expert store, the pinned side and the "
          "index",
          "[mellum][convert]")
{
    const auto c = BuildConverted();

    // (1) Routed experts: one file per (layer, expert), gate/down/up in the repo
    // layout w1/w2/w3 so the neutral GEMV and TC-batch consumers work unchanged.
    const fs::path l0e0 = c.out / "experts" / "layer_0" / "exp_0.arrow";
    REQUIRE(fs::is_regular_file(l0e0));
    auto views = lsxcommon::LoadSharedExpertBatchViews(l0e0);
    INFO(views.status().ToString());
    REQUIRE(views.ok());
    REQUIRE(views->layers.size() == 1);
    const auto &v = views->layers[0];
    const auto &cfg = mellum_test::TestCfg();
    CHECK(v.w1_packed != nullptr);
    CHECK(v.w2_packed != nullptr);
    CHECK(v.w3_packed != nullptr);
    // Shapes are implied by the byte counts (the view carries no shape field):
    // w1 = gate [I,H], w2 = down [H,I], w3 = up [I,H]; NVFP4 is 2 params per
    // byte with one E4M3 scale per 16 params.
    const int64_t gate_elems = int64_t{cfg.moe_inter} * cfg.hidden;
    CHECK(v.w1_packed_bytes == gate_elems / 2);
    CHECK(v.w3_packed_bytes == gate_elems / 2);
    CHECK(v.w2_packed_bytes == gate_elems / 2);
    CHECK(v.w1_scale_bytes == gate_elems / 16);
    CHECK(v.w1_global_scale > 0.0f);
    CHECK(v.w1_global_scale < 1e6f);
    // Every expert of every layer exists (no dense prefix in this family).
    CHECK(fs::exists(c.out / "experts" / "layer_3" / "exp_7.arrow"));

    // (2) Attention projections are NVFP4; the router is NOT (it decides the
    // top-k SELECTION, so a 4-bit rounding can change which experts run).
    auto nv = lsxcommon::LoadDenseNvfp4BatchViews(
        c.out / "pinned" / "layer_0_nvfp4.arrow");
    INFO(nv.status().ToString());
    REQUIRE(nv.ok());
    CHECK(nv->records.size() >= 4);   // q, k, v, o (+ their .res planes)
    const lsxcommon::DenseNvfp4View *q = nullptr;
    for (const auto &r : nv->records)
        if (r.name.find("q_proj") != std::string_view::npos) q = &r;
    REQUIRE(q != nullptr);
    CHECK(q->packed_bytes == cfg.heads * cfg.head_dim * cfg.hidden / 2);

    auto raw = lsxcommon::LoadTensorBatchViews(c.out / "pinned" / "layer_0.arrow");
    INFO(raw.status().ToString());
    REQUIRE(raw.ok());
    bool saw_router = false;
    for (const auto &r : raw->tensors)
        if (r.name.find("mlp.gate.weight") != std::string_view::npos) {
            saw_router = true;
            // BF16 raw: 2 bytes per element, no NVFP4 packing.
            CHECK(static_cast<int64_t>(r.bytes) ==
                  static_cast<int64_t>(cfg.experts) * cfg.hidden * 2);
        }
    CHECK(saw_router);
    // The per-head norms and the two block norms are here too.
    CHECK(raw->tensors.size() == 5);

    // (3) Globals stay FP16: the head multiplies every logit.
    auto glob = lsxcommon::LoadTensorBatchViews(c.out / "pinned" / "global.arrow");
    INFO(glob.status().ToString());
    REQUIRE(glob.ok());
    CHECK(glob->tensors.size() == 3);

    // (3b) Every attention projection carries a SECOND NVFP4 plane holding the
    // residual w - dequant(base). This is the parity fix for the FSI fork
    // (symbolic-vs-numeric on one prompt): the base plane alone is ~4 bits of
    // body precision, which is enough for a near-tie to flip. The routed experts
    // deliberately get NO plane, so the decode read volume is untouched.
    {
        bool saw_q_res = false, saw_o_res = false;
        for (const auto &r : nv->records) {
            if (r.name.find("q_proj.weight.res") != std::string_view::npos)
                saw_q_res = true;
            if (r.name.find("o_proj.weight.res") != std::string_view::npos)
                saw_o_res = true;
        }
        CHECK(saw_q_res);
        CHECK(saw_o_res);
        CHECK(nv->records.size() == 8);   // q,k,v,o + q.res,k.res,v.res,o.res
    }

    // (4) The index carries the two rope blocks and the hybrid layer table.
    std::ifstream f(c.out / "model.index.json");
    REQUIRE(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string idx = ss.str();
    CHECK(idx.find("\"layout\": 2") != std::string::npos);
    // The index's "model" field is what gpu::detect_model_type folds into a
    // factory key: writing the DISPLAY name here made loading by path fail with
    // "no registered model for type 'jetbrains-mellum2-...'". It must fold to
    // the registered kType.
    {
        std::string folded = "Mellum2-12B-A2.5B-Thinking";
        for (char &c : folded) {
            if (c == ' ')
                c = '-';
            else if (c >= 'A' && c <= 'Z')
                c = static_cast<char>(c - 'A' + 'a');
        }
        CHECK(folded == frozen::kType);
        CHECK(idx.find("\"model\": \"Mellum2-12B-A2.5B-Thinking\"") !=
              std::string::npos);
    }
    CHECK(idx.find("\"rope_theta_sliding\": 500000") != std::string::npos);
    // Numeric comparison, not a string match: the passport carries the factor
    // as float32 (that is the precision the table is built and stored in), so
    // its decimal spelling is 1.27725887 rather than the config's full literal.
    const auto number_after = [&idx](const char *key) {
        const std::string needle = std::string("\"") + key + "\": ";
        const auto at = idx.find(needle);
        if (at == std::string::npos) return -1.0;
        return std::strtod(idx.c_str() + at + needle.size(), nullptr);
    };
    CHECK(number_after("yarn_attention_factor") ==
          Catch::Approx(1.2772588722239782).epsilon(1e-6));
    CHECK(idx.find("\"yarn_factor\": 16") != std::string::npos);
    CHECK(idx.find("\"sliding_window\": 8") != std::string::npos);
    CHECK(idx.find("\"num_experts\": 8") != std::string::npos);
    // -1, not the config's bos_token_id: the reference tokenizer prepends no BOS
    // and the frame spells <|im_start|> itself.
    CHECK(number_after("bos_token_id") == -1.0);
    // The fixture config carries pad_token_id 0; the real checkpoint omits it.
    CHECK(number_after("pad_token_id") ==
          static_cast<double>(mellum_test::TestCfg().pad));
    CHECK(idx.find("\"layer_types\": [\"sliding_attention\","
                   "\"sliding_attention\",\"sliding_attention\","
                   "\"full_attention\"]") != std::string::npos);

    std::error_code ec;
    fs::remove_all(c.in, ec);
    fs::remove_all(c.out, ec);
}

TEST_CASE("mellum conversion refuses an unrecognised tensor", "[mellum][convert]")
{
    const fs::path in = fs::temp_directory_path() / "lsx_mellum_e2e_bad";
    const fs::path out = fs::temp_directory_path() / "lsx_mellum_e2e_bad_out";
    std::error_code ec;
    fs::remove_all(in, ec);
    fs::remove_all(out, ec);
    REQUIRE(mellum_test::BuildSyntheticCheckpoint(in) > 0);

    // A shared expert does not exist in this checkpoint: the converter must
    // error rather than skip it.
    auto tensors = mellum_test::Tensors();
    synthtest::FakeTensor extra;
    extra.name = "model.layers.0.mlp.shared_expert.gate_proj.weight";
    extra.dtype = "BF16";
    extra.shape = {8, 8};
    extra.data = synthtest::MakeBf16(64);
    tensors.push_back(std::move(extra));
    synthtest::WriteSafetensors(in, "model-00003.safetensors", tensors);

    auto st = ConvertMellumModel(in.string(), out.string());
    CHECK_FALSE(st.ok());
    INFO(st.ToString());
    CHECK(st.ToString().find("shared_expert") != std::string::npos);
    fs::remove_all(in, ec);
    fs::remove_all(out, ec);
}

// ── Expert residual plane (the FSI-01 parity fix) ──────────────────────────
//
// MEASURED on real weights 2026-11-29: the engine's logits sit 0.69 logits
// (1 sigma) away from the source's, and FSI-01's fork is a 0.75-logit gap
// between "CF" and "2" — a tie inside the noise floor, decided by the 4-bit
// expert body. The attention projections already carry a plane and it did not
// move the answer, so the plane goes where the parameters are: the 11.09 B
// routed-expert body.
//
// Stored FAMILY-LOCALLY (`experts/layer_NNN/residual.arrow`, the same
// DenseNvfp4 schema) rather than by widening the shared ExpertSchema, so no
// other family's expert store changes shape.
TEST_CASE("mellum expert residual plane halves the 4-bit reconstruction error",
          "[mellum][convert]")
{
    const auto c = BuildConverted();
    const auto &cfg = mellum_test::TestCfg();
    const int64_t gate_elems = int64_t{cfg.moe_inter} * cfg.hidden;

    // One residual file per layer, beside the expert files.
    const fs::path res0 = c.out / "experts" / "layer_0" / "residual.arrow";
    REQUIRE(fs::is_regular_file(res0));
    CHECK(fs::is_regular_file(c.out / "experts" / "layer_3" / "residual.arrow"));

    auto batch = lsxcommon::ReadRecordBatchFromFile(res0);
    INFO(batch.status().ToString());
    REQUIRE(batch.ok());
    auto recs = lsxcommon::DenseNvfp4Schema::UnpackBatch(*batch);
    INFO(recs.status().ToString());
    REQUIRE(recs.ok());
    // 64 experts x 3 projections, each with a ".res" suffix.
    REQUIRE(recs->size() == static_cast<size_t>(cfg.experts) * 3);
    for (const auto &r : *recs) {
        CHECK(r.name.size() > 4);
        CHECK(r.name.compare(r.name.size() - 4, 4, ".res") == 0);
        CHECK(static_cast<int64_t>(r.packed.size()) == gate_elems / 2);
        CHECK(static_cast<int64_t>(r.scales.size()) == gate_elems / 16);
        // A residual plane has its own global scale; reusing the base one would
        // leave the residual's dynamic range unrepresented.
        CHECK(r.global_scale > 0.0f);
    }

    // The plane must MEASURABLY improve the reconstruction of one expert's gate
    // projection. This is the whole justification for its bytes.
    const std::vector<uint64_t> base_bytes = {};
    (void)base_bytes;
    auto base_file = lsxcommon::ReadRecordBatchFromFile(
        c.out / "experts" / "layer_0" / "exp_0.arrow");
    REQUIRE(base_file.ok());
    auto base = lsxcommon::ExpertSchema::UnpackBatch(*base_file, 16);
    REQUIRE(base.ok());

    // The source's bytes for that tensor, read back from the synthetic fixture.
    auto tensors = mellum_test::Tensors();
    const std::vector<uint8_t> *src = nullptr;
    for (const auto &t : tensors)
        if (t.name == "model.layers.0.mlp.experts.0.gate_proj.weight")
            src = &t.data;
    REQUIRE(src != nullptr);
    std::vector<float> truth(static_cast<size_t>(gate_elems));
    for (int64_t i = 0; i < gate_elems; ++i) {
        // The fixture writes plain BF16 bit patterns; reinterpret as bf16.
        const uint16_t bits = static_cast<uint16_t>(
            (*src)[static_cast<size_t>(i) * 2] |
            (static_cast<uint16_t>((*src)[static_cast<size_t>(i) * 2 + 1]) << 8));
        uint32_t f = static_cast<uint32_t>(bits) << 16;
        float v;
        std::memcpy(&v, &f, sizeof(v));
        truth[static_cast<size_t>(i)] = v;
    }

    const std::string want = "model.layers.0.mlp.experts.0.gate_proj.weight";
    const lsxcommon::DenseNvfp4Record *res = nullptr;
    for (const auto &r : *recs)
        if (r.name == want + ".res") res = &r;
    REQUIRE(res != nullptr);

    const auto dq_base = mellum_test::DecodeNvfp4(
        base->w1_packed.data(), base->w1_scales.data(), gate_elems,
        base->w1_global_scale);
    const auto dq_res = mellum_test::DecodeNvfp4(
        res->packed.data(), res->scales.data(), gate_elems, res->global_scale);
    std::vector<float> sum(truth.size());
    for (size_t i = 0; i < sum.size(); ++i) sum[i] = dq_base[i] + dq_res[i];

    const float e_base = mellum_test::RelL2(dq_base, truth);
    const float e_res = mellum_test::RelL2(sum, truth);
    INFO("gate_proj: base relL2=" << e_base << " base+res=" << e_res);
    CHECK(e_base > 0.0f);
    CHECK(e_res < e_base * 0.5f);

    std::error_code ec;
    fs::remove_all(c.in, ec);
    fs::remove_all(c.out, ec);
}

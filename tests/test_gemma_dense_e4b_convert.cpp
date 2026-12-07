// medgemma-2-E4B-it (Gemma-4 "E4B" dense variant) converter test: the
// PLE/KV-sharing classifier, the NVFP4 policy for the two new tensor families,
// the topology parse of the variant-only config fields, and the synthetic
// end-to-end pipeline (Model Ingestion Protocol step 1).
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include <simdjson.h>

#include "test_gemma_dense_e4b_fixture.h"
#include "test_manifest_query_root.h"

#include "lsxcommon/gemma_dense_convert.h"
#include "lsxcommon/hardware_target.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/schema.h"

#include "lsxstorage/artifact.h"

using lsxcommon::gemma_dense::classify_gemma_dense_tensor;
using lsxcommon::gemma_dense::gemma_dense_tensor_is_nvfp4;
using K = lsxcommon::gemma_dense::TensorKind;

TEST_CASE("gemma e4b classifier: per-layer embeddings", "[gemma_e4b][convert]")
{
    SECTION("the packed PLE table and its context projection") {
        // `embed_tokens_per_layer` is the second embedding table: [vocab,
        // layers*ple]. It is NOT the tied head, so it must not collide with
        // Embed — a converter that folds it into Embed writes a 262144x10752
        // record and the head kernel then reads the wrong rows.
        const auto ple =
            classify_gemma_dense_tensor(
                "model.language_model.embed_tokens_per_layer.weight");
        CHECK(ple.kind == K::PleEmbed);
        CHECK(ple.layer == -1);

        const auto mp = classify_gemma_dense_tensor(
            "model.language_model.per_layer_model_projection.weight");
        CHECK(mp.kind == K::PleModelProj);
        CHECK(classify_gemma_dense_tensor(
                  "model.language_model.per_layer_projection_norm.weight")
                  .kind == K::PleProjNorm);
    }
    SECTION("the per-layer PLE triple") {
        const auto g = classify_gemma_dense_tensor(
            "model.language_model.layers.3.per_layer_input_gate.weight");
        CHECK(g.kind == K::PleGate);
        CHECK(g.layer == 3);
        const auto p = classify_gemma_dense_tensor(
            "model.language_model.layers.3.per_layer_projection.weight");
        CHECK(p.kind == K::PleProj);
        CHECK(p.layer == 3);
        const auto n = classify_gemma_dense_tensor(
            "model.language_model.layers.3.post_per_layer_input_norm.weight");
        CHECK(n.kind == K::PlePostNorm);
        CHECK(n.layer == 3);
    }
    SECTION("the PLE names do not shadow the main embed or the plain norms") {
        CHECK(classify_gemma_dense_tensor(
                  "model.language_model.embed_tokens.weight").kind == K::Embed);
        CHECK(classify_gemma_dense_tensor(
                  "model.language_model.layers.0.input_layernorm.weight").kind ==
              K::InputNorm);
    }
}

TEST_CASE("gemma e4b classifier: the multimodal towers of the gemma4 wrapper",
          "[gemma_e4b][convert]")
{
    // medgemma-2 ships the FULL conditional-generation wrapper: a vision
    // transformer (658 tensors) and an audio Conformer tower (751), plus two
    // embedding-projection adapters. Every one of those names has to be claimed
    // as ballast or the strict coverage check rejects the checkpoint.
    SECTION("vision tower") {
        CHECK(classify_gemma_dense_tensor(
                  "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear."
                  "weight").kind == K::Visual);
        CHECK(classify_gemma_dense_tensor(
                  "model.vision_tower.patch_embedder.pos_embedding").kind ==
              K::Visual);
        CHECK(classify_gemma_dense_tensor("model.vision_tower.std_bias").kind ==
              K::Visual);
        CHECK(classify_gemma_dense_tensor(
                  "model.embed_vision.embedding_projection.weight").kind ==
              K::Visual);
    }
    SECTION("audio tower, including its clip scalars") {
        // 744 of the 751 audio tensors carry input_max/input_min/output_max/
        // output_min siblings. A rule written against `.weight` misses them.
        for (const char *n : {
                 "model.audio_tower.layers.0.feed_forward1.ffw_layer_1."
                 "linear.weight",
                 "model.audio_tower.layers.0.feed_forward1.ffw_layer_1."
                 "input_max",
                 "model.audio_tower.layers.0.feed_forward1.ffw_layer_1."
                 "output_min",
                 "model.audio_tower.layers.0.self_attn.per_dim_scale",
                 "model.audio_tower.subsample_conv_projection.input_proj_linear."
                 "weight",
                 "model.audio_tower.output_proj.weight",
                 "model.embed_audio.embedding_projection.weight",
             }) {
            INFO(n);
            CHECK(classify_gemma_dense_tensor(n).kind == K::Visual);
        }
    }
    SECTION("a language-model tensor is never ballast") {
        CHECK(classify_gemma_dense_tensor(
                  "model.language_model.layers.0.per_layer_input_gate.weight")
                  .kind == K::PleGate);
    }
}

TEST_CASE("gemma e4b nvfp4 policy: new linear families are quantized, "
          "norms are not",
          "[gemma_e4b][convert]")
{
    CHECK(gemma_dense_tensor_is_nvfp4(K::PleEmbed));
    CHECK(gemma_dense_tensor_is_nvfp4(K::PleModelProj));
    CHECK(gemma_dense_tensor_is_nvfp4(K::PleGate));
    CHECK(gemma_dense_tensor_is_nvfp4(K::PleProj));
    // The 256-wide PLE norm and the 2560-wide post-PLE norm stay high
    // precision, exactly like every other RMSNorm in this family.
    CHECK_FALSE(gemma_dense_tensor_is_nvfp4(K::PleProjNorm));
    CHECK_FALSE(gemma_dense_tensor_is_nvfp4(K::PlePostNorm));
    CHECK_FALSE(gemma_dense_tensor_is_nvfp4(K::Visual));
}

TEST_CASE("gemma e4b topology parse", "[gemma_e4b][convert]")
{
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "gemma4e4b_topo";
    remove_all(tmp);
    create_directories(tmp);
    gemma_e4b_test::WriteConfig(tmp);

    auto top = lsxcommon::gemma_dense::load_gemma_dense_topology(
        (tmp / "config.json").string());
    REQUIRE(top.error_msg.empty());

    // Variant-only fields.
    CHECK(top.hidden_size_per_layer_input == 8);
    CHECK(top.vocab_size_per_layer_input == 64);
    CHECK(top.num_kv_shared_layers == 2);
    CHECK_FALSE(top.attention_k_eq_v);
    CHECK(top.HasPle());

    // KV sharing: the last two layers reuse a producer of their own type.
    CHECK_FALSE(top.IsKvShared(5));
    CHECK(top.IsKvShared(6));
    CHECK(top.IsKvShared(7));
    CHECK(top.KvProducerLayer(6) ==
          gemma_e4b_test::KvProducerLayer("sliding_attention"));
    CHECK(top.KvProducerLayer(7) ==
          gemma_e4b_test::KvProducerLayer("full_attention"));
    // A shared layer's own attention geometry is still its own type's.
    CHECK(top.HeadDim(7) == 64);
    CHECK(top.Window(7) == 0);
    CHECK(top.Window(6) == 8);
    // KvRows() cannot be answered yet: this checkpoint's
    // `num_global_key_value_heads` is `null` in config.json, so the parse
    // leaves it 0 and the CONVERTER derives it from a full layer's k_proj row
    // count. The end-to-end case below pins that derivation (and pins that the
    // written index carries the derived value, not a 0).
    CHECK(top.num_global_key_value_heads == 0);

    // num_global_key_value_heads is `null` in this checkpoint; the parse must
    // leave it 0 and let the shape-derived value fill it, never invent one.
    CHECK(top.num_global_key_value_heads == 0);

    remove_all(tmp);
}

TEST_CASE("gemma e4b classifier: dead K/V on a KV-shared layer is ballast",
          "[gemma_e4b][convert]")
{
    // The REAL checkpoint ships k_proj / v_proj / k_norm on all 18 KV-shared
    // layers (54 tensors) and transformers never applies them: the shared
    // layer's module declares no k_proj at all and the tensors are listed in
    // `_keys_to_ignore_on_load_unexpected` (measured with transformers 5.15.1:
    // `has_k_proj == False` on layers 24/29/41 while the checkpoint carries
    // `layers.24.self_attn.k_proj.weight` [512,2560]).
    //
    // So they must be STRIPPED AND COUNTED, not stored (a dead 4-bit plane per
    // shared layer) and not refused (which would reject the real checkpoint).
    auto top = lsxcommon::gemma_dense::GemmaDenseTopology{};
    top.num_layers = 42;
    top.num_kv_shared_layers = 18;
    for (int l = 0; l < 42; ++l) top.layer_types.push_back(
        (l + 1) % 6 == 0 ? "full_attention" : "sliding_attention");

    const std::string shared_q =
        "model.language_model.layers.24.self_attn.q_proj.weight";
    const std::string shared_k =
        "model.language_model.layers.24.self_attn.k_proj.weight";
    const std::string shared_v =
        "model.language_model.layers.24.self_attn.v_proj.weight";
    const std::string shared_kn =
        "model.language_model.layers.24.self_attn.k_norm.weight";
    const std::string owner_k =
        "model.language_model.layers.22.self_attn.k_proj.weight";

    // Live tensors of a shared layer stay live: only K/V / k_norm are dead.
    CHECK(lsxcommon::gemma_dense::classify_gemma_dense_tensor_for(shared_q, top)
              .kind == K::AttnQ);
    CHECK(lsxcommon::gemma_dense::classify_gemma_dense_tensor_for(shared_k, top)
              .kind == K::SharedKvBallast);
    CHECK(lsxcommon::gemma_dense::classify_gemma_dense_tensor_for(shared_v, top)
              .kind == K::SharedKvBallast);
    CHECK(lsxcommon::gemma_dense::classify_gemma_dense_tensor_for(shared_kn, top)
              .kind == K::SharedKvBallast);
    // The PRODUCER's K/V are live: stripping them would empty the cache.
    CHECK(lsxcommon::gemma_dense::classify_gemma_dense_tensor_for(owner_k, top)
              .kind == K::AttnK);
    // A tree with no KV sharing classifies every K/V as live.
    auto no_share = top;
    no_share.num_kv_shared_layers = 0;
    CHECK(lsxcommon::gemma_dense::classify_gemma_dense_tensor_for(shared_k,
                                                                 no_share)
              .kind == K::AttnK);
    // Dead ballast is never quantized.
    CHECK_FALSE(lsxcommon::gemma_dense::gemma_dense_tensor_is_nvfp4(
        K::SharedKvBallast));
}

TEST_CASE("gemma e4b convert: dead shared-layer K/V is stripped and counted",
          "[gemma_e4b][convert]")
{
    using namespace std::filesystem;
    // The fixture ships the dead tensors (like the real checkpoint), so this
    // asserts the CONVERTER's strip path: accepted, counted in the index, and
    // absent from the written layer file.
    auto tmp = temp_directory_path() / "gemma4e4b_conv_sharedkv";
    remove_all(tmp);
    create_directories(tmp);
    synthtest::WriteSafetensors(
        tmp, "model.safetensors",
        gemma_e4b_test::BuildSyntheticGemmaE4BModel());
    gemma_e4b_test::WriteConfig(tmp);
    copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json",
              tmp / "tokenizer.json");
    const auto out = tmp / "out";
    auto st = lsxcommon::gemma_dense::ConvertGemmaDenseModel(tmp.string(),
                                                             out.string());
    INFO(st.ToString());
    REQUIRE(st.ok());

    // One dead tensor per shared layer, per projection kind: 2 shared layers x
    // (k_proj + v_proj + k_norm) = 6 at this scaled-down depth.
    const int shared = gemma_e4b_test::TestCfg().num_kv_shared_layers;
    {
        std::ifstream f(out / "model.index.json");
        std::string js((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
        INFO(js);
        CHECK(js.find("\"skipped_shared_kv_tensors\": " +
                      std::to_string(shared * 3)) != std::string::npos);
    }
    const int first_shared = gemma_e4b_test::FirstKvSharedLayer();
    auto b = lsxcommon::LoadTensorBatchViews(
        out / "pinned" / ("layer_" + std::to_string(first_shared) + ".arrow"));
    REQUIRE(b.ok());
    for (const auto &t : b->tensors) {
        INFO(t.name);
        CHECK(t.name.find("self_attn.k_proj") == std::string::npos);
        CHECK(t.name.find("self_attn.v_proj") == std::string::npos);
        CHECK(t.name.find("self_attn.k_norm") == std::string::npos);
    }
    remove_all(tmp);
}

TEST_CASE("gemma e4b convert: a PLE tree with no packed table is an error",
          "[gemma_e4b][convert]")
{
    using namespace std::filesystem;
    // A config that declares PLE but a checkpoint that omits the packed table
    // cannot be served: the per-layer gate would multiply by a signal that does
    // not exist. The failure must NAME the missing table — a bare "conversion
    // failed" reads like a vocabulary error.
    auto tmp = temp_directory_path() / "gemma4e4b_conv_nople";
    remove_all(tmp);
    create_directories(tmp);
    auto tensors = gemma_e4b_test::BuildSyntheticGemmaE4BModel();
    tensors.erase(
        std::remove_if(tensors.begin(), tensors.end(),
                       [](const synthtest::FakeTensor &t) {
                           return t.name == "model.language_model."
                                            "embed_tokens_per_layer.weight";
                       }),
        tensors.end());
    synthtest::WriteSafetensors(tmp, "model.safetensors", tensors);
    gemma_e4b_test::WriteConfig(tmp);
    copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json",
              tmp / "tokenizer.json");
    auto st = lsxcommon::gemma_dense::ConvertGemmaDenseModel(
        tmp.string(), (tmp / "out").string());
    CHECK_FALSE(st.ok());
    INFO(st.ToString());
    CHECK(st.ToString().find("embed_tokens_per_layer") != std::string::npos);
    remove_all(tmp);
}

// Top-level tensor names of a safetensors header (the JSON blob only, no tensor
// bytes). simdjson is already a link dependency of lsxcommon, and it is the same
// parser the converter uses on this file.
std::vector<std::string> SafetensorsHeaderNames(const std::string &hdr)
{
    std::vector<std::string> out;
    simdjson::ondemand::parser parser;
    simdjson::padded_string pad(hdr.data(), hdr.size());
    simdjson::ondemand::document doc;
    if (parser.iterate(pad).get(doc) != simdjson::SUCCESS) return out;
    simdjson::ondemand::object root;
    if (doc.get_object().get(root) != simdjson::SUCCESS) return out;
    for (auto field : root) {
        std::string_view key;
        if (field.unescaped_key().get(key) != simdjson::SUCCESS) continue;
        out.emplace_back(key);
    }
    return out;
}

TEST_CASE("gemma e4b classifier covers every tensor of the real checkpoint",
          "[gemma_e4b][convert][real]")
{
    // The strongest coverage check available without weights: read the
    // safetensors HEADER (a few hundred KB, no tensor bytes) and classify all
    // 2130 names. A single Unknown rejects the checkpoint at conversion time
    // ("unclassified tensor(s)"), so this test is the converter's own strict
    // gate exercised against the real inventory.
    manifest_query::RequireSourceRoot();
    const auto dir = manifest_query::SourceDirFor("medgemma-2-e4b-it");
    if (dir.empty()) SKIP("medgemma-2-e4b-it has no manifest row");
    const auto st_path = dir / "model.safetensors";
    if (!std::filesystem::exists(st_path))
        SKIP("no checkpoint safetensors at " + st_path.string());

    auto top = lsxcommon::gemma_dense::load_gemma_dense_topology(
        (dir / "config.json").string());
    REQUIRE(top.error_msg.empty());
    // The converter derives this from a full layer's k_proj rows; config.json
    // says `null`.
    top.num_global_key_value_heads = 2;

    std::ifstream f(st_path, std::ios::binary);
    REQUIRE(f.good());
    std::uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char *>(&hdr_len), 8);
    REQUIRE((hdr_len > 0 && hdr_len < (64u << 20)));
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    f.close();

    const auto names = SafetensorsHeaderNames(hdr);    REQUIRE(names.size() > 2000);

    int live = 0, visual = 0, shared_kv = 0;
    std::vector<std::string> unknown;
    for (const auto &n : names) {
        if (n == "__metadata__") continue;
        const auto p =
            lsxcommon::gemma_dense::classify_gemma_dense_tensor_for(n, top);
        switch (p.kind) {
        case K::Unknown: unknown.push_back(n); break;
        case K::Visual: ++visual; break;
        case K::SharedKvBallast: ++shared_kv; break;
        default: ++live; break;
        }
    }
    std::string joined;
    for (const auto &u : unknown) joined += "  " + u + "\n";
    INFO("unclassified tensors:\n" << joined);
    CHECK(unknown.empty());
    // The measured inventory: 658 vision + 751 audio + 2 projections = 1411
    // ballast, 54 dead KV-shared weights (18 layers x k_proj/v_proj/k_norm),
    // and the rest is the live text tower.
    CHECK(visual == 1411);
    CHECK(shared_kv == 54);
    CHECK(live > 600);
}

// ── `int8-w8a16`: the second product of this row ───────────────────────────
//
// The dense Gemma-4 pipeline writes `nvfp4` (the artifact gated on sm_120) and,
// with this profile, `int8-w8a16` (the only encoding GA10x executes, i.e. the
// only one a Jetson Orin NX can run). The profile is a STORAGE change: per-row
// symmetric INT8 codes with one F32 scale per output row, everything else
// (norms, layer_scalar, the quantizer's own arithmetic) untouched.
//
// What these cases pin is the storage contract the W8A16 kernel and the verifier
// both read: the weight record's dtype is "I8" and its data is rows*cols bytes,
// the sibling "<name>.scale" record is F32 with rows*4 bytes, the verifier counts
// I8 (not the companion) as the plane's codec, and the nvfp4 arm still writes
// what it wrote before.

namespace {

struct Int8PlanePair {
    const lsxcommon::TensorView *weight = nullptr;
    const lsxcommon::TensorView *scale = nullptr;
};

Int8PlanePair FindInt8Pair(const lsxcommon::TensorBatchViews &b,
                           const std::string &base)
{
    Int8PlanePair out;
    for (const auto &t : b.tensors) {
        if (t.name == base) out.weight = &t;
        if (t.name == base + ".scale") out.scale = &t;
    }
    return out;
}

// Source values of one BF16 tensor, widened to f32.
std::vector<float> Bf16SourceValues(
    const std::vector<synthtest::FakeTensor> &ts, const std::string &name)
{
    for (const auto &t : ts) {
        if (t.name != name || t.dtype != "BF16") continue;
        std::vector<float> out(t.data.size() / 2);
        for (size_t i = 0; i < out.size(); ++i) {
            const uint16_t bits = static_cast<uint16_t>(
                t.data[2 * i] | (static_cast<uint16_t>(t.data[2 * i + 1]) << 8));
            const uint32_t f32 = static_cast<uint32_t>(bits) << 16;
            std::memcpy(&out[i], &f32, sizeof(float));
        }
        return out;
    }
    return {};
}

// Worst |dequant(q) - source| over one plane, in units of the row's half step
// (max_abs/254). The quantizer's contract is <= 1.0 plus one f32 ulp; this is
// measured, not assumed.
double WorstErrorInHalfSteps(const lsxcommon::TensorView &w,
                             const lsxcommon::TensorView &s,
                             const std::vector<float> &src)
{
    const auto *scales = reinterpret_cast<const float *>(s.data);
    const int64_t rows = static_cast<int64_t>(s.bytes) / 4;
    double worst = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t cols = static_cast<int64_t>(w.bytes) / rows;
        const double half_step = static_cast<double>(scales[r]) * 0.5;
        if (half_step <= 0.0) continue;
        for (int64_t k = 0; k < cols; ++k) {
            const int64_t i = r * cols + k;
            if (i >= static_cast<int64_t>(src.size())) break;
            const double deq = static_cast<double>(
                                   reinterpret_cast<const int8_t *>(w.data)[i]) *
                               static_cast<double>(scales[r]);
            worst = std::max(worst,
                             std::fabs(deq - src[static_cast<size_t>(i)]) /
                                 half_step);
        }
    }
    return worst;
}

} // namespace

TEST_CASE("gemma e4b int8-w8a16: I8 codes with per-row F32 scales, verified",
          "[gemma_e4b][convert][profile]")
{
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "gemma4e4b_conv_int8";
    remove_all(tmp);
    create_directories(tmp);
    auto tensors = gemma_e4b_test::BuildSyntheticGemmaE4BModel();
    synthtest::WriteSafetensors(tmp, "model.safetensors", tensors);
    gemma_e4b_test::WriteConfig(tmp);
    copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json",
              tmp / "tokenizer.json");
    const auto out = tmp / "out";

    lsxcommon::gemma_dense::GemmaDenseConvertOptions opts;
    opts.profile = lsxcommon::CodecProfile::kInt8W8A16;
    // Deliberately ask for the residual plane: an int8 tree has none, and the
    // index must record "none" rather than claim a plane the tree does not hold
    // (the VRAM estimate and a later re-conversion act on that field).
    opts.residual_plane = true;
    auto st = lsxcommon::gemma_dense::ConvertGemmaDenseModel(
        tmp.string(), out.string(), opts);
    REQUIRE(st.ok());

    // No NVFP4 layout anywhere in an int8 tree.
    CHECK_FALSE(exists(out / "pinned" / "global_nvfp4.arrow"));

    // Every projection of a non-shared layer is one I8 plane with its F32
    // companion, and the reconstruction is inside the quantizer's bound.
    {
        auto lb =
            lsxcommon::LoadTensorBatchViews(out / "pinned" / "layer_0.arrow");
        REQUIRE(lb.ok());
        for (const char *base :
             {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
              "self_attn.o_proj.weight", "mlp.gate_proj.weight",
              "mlp.up_proj.weight", "mlp.down_proj.weight",
              "per_layer_input_gate.weight", "per_layer_projection.weight"}) {
            const std::string name =
                "model.language_model.layers.0." + std::string(base);
            const auto pair = FindInt8Pair(*lb, name);
            INFO(name);
            REQUIRE(pair.weight != nullptr);
            REQUIRE(pair.scale != nullptr);
            CHECK(pair.weight->dtype == "I8");
            CHECK(pair.scale->dtype == "F32");
            CHECK(pair.weight->bytes ==
                  static_cast<size_t>(pair.weight->shape[0] *
                                      pair.weight->shape[1]));
            CHECK(pair.scale->shape[0] == pair.weight->shape[0]);
            CHECK(pair.scale->bytes ==
                  static_cast<size_t>(pair.weight->shape[0] * 4));
            // The recorded dstrides are real: an int8 plane whose codes were
            // written but whose scale companion is a zero row decodes to zeros,
            // which is finite, plausible and wrong.
            const auto src = Bf16SourceValues(tensors, name);
            REQUIRE(!src.empty());
            const double worst =
                WorstErrorInHalfSteps(*pair.weight, *pair.scale, src);
            INFO("worst error in half-steps: " << worst);
            CHECK(worst <= 1.0 + 1e-3);
        }
    }

    // The globals are int8 too — the tied head AND the PLE table, which are the
    // two largest tensors in the checkpoint.
    {
        auto gb =
            lsxcommon::LoadTensorBatchViews(out / "pinned" / "global.arrow");
        REQUIRE(gb.ok());
        for (const char *name :
             {"model.language_model.embed_tokens.weight",
              "model.language_model.embed_tokens_per_layer.weight",
              "model.language_model.per_layer_model_projection.weight"}) {
            const auto pair = FindInt8Pair(*gb, name);
            INFO(name);
            REQUIRE(pair.weight != nullptr);
            REQUIRE(pair.scale != nullptr);
            CHECK(pair.weight->dtype == "I8");
            CHECK(pair.scale->dtype == "F32");
            CHECK(pair.scale->bytes ==
                  static_cast<size_t>(pair.weight->shape[0] * 4));
        }
    }

    // The mask the verifier computes is i8 + bf16 + f32, and never nvfp4.
    {
        auto scan = lsx::storage::ScanArtifactTree(out);
        if (!scan.ok && !scan.problems.empty()) INFO(scan.problems[0]);
        REQUIRE(scan.ok);
        CHECK((scan.mask & lsxcommon::hw::Mask(lsxcommon::hw::PlaneCodec::kI8Sym)) != 0);
        CHECK((scan.mask & lsxcommon::hw::Mask(lsxcommon::hw::PlaneCodec::kNvFp4)) == 0);
    }

    // The index records "no residual": an int8 tree carries no second plane.
    {
        std::ifstream f(out / "model.index.json");
        std::string js((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
        CHECK(js.find("\"residual\": \"none\"") != std::string::npos);
    }

    remove_all(tmp);
}

TEST_CASE("gemma e4b convert: the nvfp4 tree is still the nvfp4 tree",
          "[gemma_e4b][convert][profile]")
{
    // Same checkpoint, two trees. `nvfp4` is not the legacy path it stopped
    // being when int8 landed: it is the artifact gated on sm_120, so a branch
    // that "now does int8" by replacing it is the regression this pins.
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "gemma4e4b_conv_dual";
    remove_all(tmp);
    create_directories(tmp);
    auto tensors = gemma_e4b_test::BuildSyntheticGemmaE4BModel();
    synthtest::WriteSafetensors(tmp, "model.safetensors", tensors);
    gemma_e4b_test::WriteConfig(tmp);
    copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json",
              tmp / "tokenizer.json");

    const auto out_nv = tmp / "nv";
    const auto out_i8 = tmp / "i8";
    REQUIRE(lsxcommon::gemma_dense::ConvertGemmaDenseModel(tmp.string(),
                                                           out_nv.string())
                .ok());
    lsxcommon::gemma_dense::GemmaDenseConvertOptions i8;
    i8.profile = lsxcommon::CodecProfile::kInt8W8A16;
    REQUIRE(lsxcommon::gemma_dense::ConvertGemmaDenseModel(
                tmp.string(), out_i8.string(), i8)
                .ok());

    {
        auto g = lsxcommon::LoadDenseNvfp4BatchViews(out_nv / "pinned" /
                                                    "global_nvfp4.arrow");
        REQUIRE(g.ok());
        CHECK(g->records.size() >= 2);
        CHECK_FALSE(exists(out_i8 / "pinned" / "global_nvfp4.arrow"));
    }
    {
        auto lb =
            lsxcommon::LoadTensorBatchViews(out_nv / "pinned" / "layer_0.arrow");
        REQUIRE(lb.ok());
        auto has = [&](std::string_view n, std::string_view dt) {
            for (const auto &t : lb->tensors)
                if (t.name == n) return t.dtype == dt;
            return false;
        };
        const std::string lp = "model.language_model.layers.0.self_attn.";
        CHECK(has(lp + "q_proj.weight.packed", "NVFP4"));
        CHECK(has(lp + "q_proj.weight.scales", "F8_E4M3"));
        CHECK(has(lp + "q_proj.weight.global_scale", "F32"));
    }

    // Different products, different masks.
    auto scan_nv = lsx::storage::ScanArtifactTree(out_nv);
    auto scan_i8 = lsx::storage::ScanArtifactTree(out_i8);
    REQUIRE(scan_nv.ok);
    REQUIRE(scan_i8.ok);
    CHECK((scan_nv.mask & lsxcommon::hw::Mask(lsxcommon::hw::PlaneCodec::kNvFp4)) != 0);
    CHECK((scan_i8.mask & lsxcommon::hw::Mask(lsxcommon::hw::PlaneCodec::kNvFp4)) == 0);
    CHECK(scan_nv.mask != scan_i8.mask);

    remove_all(tmp);
}

// ── The converter must not need host RAM proportional to the model ─────────
//
// Measured 2026-12-02 on this board: converting Qwen3.5-9B to `int8-w8a16` was
// SIGKILLed (exit 137) while building `global.arrow`, because the converter
// accumulated EVERY layer's records and only started writing once the whole
// checkpoint had been read — "whole model + one Arrow copy of it". The same
// shape here is fatal by arithmetic rather than by accident: ~7.0 GiB of int8
// records plus a 5.25 GiB transient read of the PLE table, against a 15.29 GiB
// unified pool that is simultaneously the device pool.
//
// The property, stated so that it can fail: the bytes the converter holds
// between reading a tensor and writing it must be bounded by the globals plus a
// CONSTANT number of layers, never by the layer count.
TEST_CASE("gemma e4b int8 conversion stages one layer at a time, not the whole "
          "model", "[gemma_e4b][convert][profile]")
{
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "gemma4e4b_conv_mem";
    remove_all(tmp);
    create_directories(tmp);
    auto tensors = gemma_e4b_test::BuildSyntheticGemmaE4BModel();
    synthtest::WriteSafetensors(tmp, "model.safetensors", tensors);
    gemma_e4b_test::WriteConfig(tmp);
    copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json",
              tmp / "tokenizer.json");
    const auto out = tmp / "out";

    // What the source holds, counted in the INT8 terms the converter stages:
    // one byte per element plus one f32 per output row for a 2-D weight, and
    // the checkpoint's own bytes for a 1-D norm / scalar.
    const auto top = lsxcommon::gemma_dense::load_gemma_dense_topology(
        (tmp / "config.json").string());
    int64_t global_bytes = 0, largest_layer = 0;
    std::map<int, int64_t> per_layer;
    for (const auto &t : tensors) {
        const auto p =
            lsxcommon::gemma_dense::classify_gemma_dense_tensor_for(t.name, top);
        if (p.kind == K::Unknown || p.kind == K::Visual ||
            p.kind == K::SharedKvBallast)
            continue;
        const int64_t staged =
            t.shape.size() == 2
                ? static_cast<int64_t>(t.shape[0]) * t.shape[1] +
                      4 * static_cast<int64_t>(t.shape[0])
                : static_cast<int64_t>(t.data.size());
        if (p.layer < 0) global_bytes += staged;
        else per_layer[p.layer] += staged;
    }
    REQUIRE(!per_layer.empty());
    for (const auto &kv : per_layer)
        largest_layer = std::max(largest_layer, kv.second);

    lsxcommon::gemma_dense::GemmaDenseConversionStats stats;
    lsxcommon::gemma_dense::GemmaDenseConvertOptions opts;
    opts.profile = lsxcommon::CodecProfile::kInt8W8A16;
    auto st = lsxcommon::gemma_dense::ConvertGemmaDenseModel(
        tmp.string(), out.string(), opts, &stats);
    REQUIRE(st.ok());

    INFO("peak staged " << stats.peak_staged_host_bytes << " B; globals "
                        << global_bytes << " B; largest layer " << largest_layer
                        << " B; flushed " << stats.layers_flushed);
    // "At most the globals plus two layers", not "less than the model": the
    // globals are unavoidable (they are written as one batch at the end), and
    // two layers is a ceiling generous enough for the record being quantized
    // while the previous flush is still in flight, yet far below the 8-layer
    // accumulation this replaces.
    CHECK(stats.peak_staged_host_bytes <= global_bytes + 2 * largest_layer);
    CHECK(stats.layers_flushed == gemma_e4b_test::TestCfg().num_layers);
    // And the bound is not vacuous: the globals alone must be staged, because a
    // converter that staged nothing would also satisfy the ceiling above.
    CHECK(stats.peak_staged_host_bytes >= global_bytes / 2);

    remove_all(tmp);
}

TEST_CASE("gemma e4b convert synthetic E2E", "[gemma_e4b][convert]")
{
    using namespace std::filesystem;
    const auto &c = gemma_e4b_test::TestCfg();

    auto tmp = temp_directory_path() / "gemma4e4b_conv";
    remove_all(tmp);
    create_directories(tmp);
    synthtest::WriteSafetensors(tmp, "model.safetensors",
                                gemma_e4b_test::BuildSyntheticGemmaE4BModel());
    gemma_e4b_test::WriteConfig(tmp);
    copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_gemma_tok.json",
              tmp / "tokenizer.json");

    const auto out = tmp / "out";
    auto cst = lsxcommon::gemma_dense::ConvertGemmaDenseModel(tmp.string(),
                                                              out.string());
    if (!cst.ok()) FAIL("ConvertGemmaDenseModel: " << cst.ToString());
    REQUIRE(cst.ok());

    CHECK(exists(out / "pinned" / "global.arrow"));
    CHECK(exists(out / "pinned" / "global_nvfp4.arrow"));
    for (int l = 0; l < c.num_layers; ++l)
        CHECK(exists(out / "pinned" /
                     ("layer_" + std::to_string(l) + ".arrow")));

    // The written index states the variant geometry, including the global KV
    // head count DERIVED from a full layer's k_proj rows (config.json says
    // `null`). A tree whose index still says 0 loads with an empty KV.
    {
        std::ifstream f(out / "model.index.json");
        std::string js((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
        INFO(js);
        CHECK(js.find("\"num_global_key_value_heads\": 1") != std::string::npos);
        CHECK(js.find("\"hidden_size_per_layer_input\": 8") !=
              std::string::npos);
        CHECK(js.find("\"num_kv_shared_layers\": 2") != std::string::npos);
        CHECK(js.find("\"attention_k_eq_v\": false") != std::string::npos);
    }

    // The PLE table is its own global NVFP4 record (never folded into the tied
    // head), the PLE context projection is a global triple.
    {
        auto g = lsxcommon::LoadDenseNvfp4BatchViews(
            out / "pinned" / "global_nvfp4.arrow");
        REQUIRE(g.ok());
        bool has_ple = false, has_head = false;
        for (const auto &r : g->records) {
            if (r.name == "model.language_model.embed_tokens_per_layer.weight")
                has_ple = true;
            if (r.name == "model.language_model.embed_tokens.weight")
                has_head = true;
        }
        CHECK(has_ple);
        CHECK(has_head);
    }

    // A KV-shared layer has no attention k/v triple and no k_norm record.
    {
        const int shared = gemma_e4b_test::FirstKvSharedLayer();
        auto b = lsxcommon::LoadTensorBatchViews(
            out / "pinned" / ("layer_" + std::to_string(shared) + ".arrow"));
        REQUIRE(b.ok());
        auto has = [&](std::string_view n) {
            for (const auto &t : b->tensors)
                if (t.name == n) return true;
            return false;
        };
        const std::string lp = "model.language_model.layers." +
                               std::to_string(shared) + ".self_attn.";
        CHECK_FALSE(has(lp + "k_proj.weight.packed"));
        CHECK_FALSE(has(lp + "v_proj.weight.packed"));
        CHECK_FALSE(has(lp + "k_norm.weight"));
        CHECK(has(lp + "q_proj.weight.packed"));
        CHECK(has(lp + "o_proj.weight.packed"));
        CHECK(has(lp + "q_norm.weight"));
    }

    // A non-shared FULL layer keeps its own v_proj (attention_k_eq_v = false).
    {
        auto b = lsxcommon::LoadTensorBatchViews(out / "pinned" / "layer_5.arrow");
        REQUIRE(b.ok());
        bool has_v = false;
        for (const auto &t : b->tensors)
            if (t.name ==
                "model.language_model.layers.5.self_attn.v_proj.weight.packed")
                has_v = true;
        CHECK(has_v);
    }

    // Every layer carries its PLE triple.
    for (int l = 0; l < c.num_layers; ++l) {
        auto b = lsxcommon::LoadTensorBatchViews(
            out / "pinned" / ("layer_" + std::to_string(l) + ".arrow"));
        REQUIRE(b.ok());
        bool gate = false, proj = false, norm = false;
        for (const auto &t : b->tensors) {
            const std::string lp =
                "model.language_model.layers." + std::to_string(l) + ".";
            if (t.name == lp + "per_layer_input_gate.weight.packed") gate = true;
            if (t.name == lp + "per_layer_projection.weight.packed") proj = true;
            if (t.name == lp + "post_per_layer_input_norm.weight") norm = true;
        }
        CHECK(gate);
        CHECK(proj);
        CHECK(norm);
    }

    remove_all(tmp);
}

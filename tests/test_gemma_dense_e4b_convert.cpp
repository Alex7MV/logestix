// medgemma-2-E4B-it (Gemma-4 "E4B" dense variant) converter test: the
// PLE/KV-sharing classifier, the NVFP4 policy for the two new tensor families,
// the topology parse of the variant-only config fields, and the synthetic
// end-to-end pipeline (Model Ingestion Protocol step 1).
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <simdjson.h>

#include "test_gemma_dense_e4b_fixture.h"
#include "test_manifest_query_root.h"

#include "lsxcommon/gemma_dense_convert.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/schema.h"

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

#include <catch2/catch_all.hpp>

#include <lsxcommon/qwen_dense_convert.h>
#include <lsxcommon/schema.h>

#include "test_qwen_dense_fixture.h"

#include <arrow/io/file.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <cstdint>
#include <map>

using namespace lsxcommon::qwen;

TEST_CASE("Qwen tensor name classifier")
{
    auto check = [](const std::string &name, TensorKind expected, int layer = -1) {
        auto p = classify_qwen_tensor(name);
        CHECK(p.kind == expected);
        if (layer >= 0) CHECK(p.layer == layer);
    };
    check("model.language_model.embed_tokens.weight", TensorKind::Embed);
    check("lm_head.weight", TensorKind::LmHead);
    check("model.language_model.norm.weight", TensorKind::FinalNorm);
    check("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", TensorKind::LinearAttnQkv, 0);
    check("model.language_model.layers.3.self_attn.q_proj.weight", TensorKind::FullAttnQ, 3);
    check("model.language_model.layers.12.linear_attn.out_proj.weight", TensorKind::LinearAttnOut, 12);
    check("model.language_model.layers.1.mlp.gate_proj.weight", TensorKind::MlpGate, 1);
    check("model.language_model.layers.5.input_layernorm.weight", TensorKind::InputNorm, 5);
    check("model.language_model.layers.7.self_attn.o_proj.weight", TensorKind::FullAttnO, 7);
    check("model.language_model.layers.0.linear_attn.A_log", TensorKind::LinearAttnA_log, 0);
    check("model.language_model.layers.0.linear_attn.dt_bias", TensorKind::LinearAttnDt, 0);
    check("model.language_model.layers.0.linear_attn.conv1d.weight", TensorKind::LinearAttnConv, 0);
    check("mtp.layers.0.self_attn.q_proj.weight", TensorKind::MTP);
    check("mtp.norm.weight", TensorKind::MTP);
    check("visual.blocks.0.norm1.weight", TensorKind::Visual);
    check("unknown_tensor", TensorKind::Unknown);
}

TEST_CASE("DenseNvfp4Schema round-trip")
{
    lsxcommon::DenseNvfp4Record rec;
    rec.name = "test";
    rec.shape = {64, 128};
    rec.dtype = "E2M1";
    rec.packed = std::vector<uint8_t>(64 * 128 / 2, 0x12);
    rec.scales = std::vector<uint8_t>((64 * 128 + 15) / 16, 0x28);
    rec.global_scale = 1.5f;

    auto batch = lsxcommon::DenseNvfp4Schema::MakeBatch({rec});
    REQUIRE(batch.ok());
    auto out = lsxcommon::DenseNvfp4Schema::UnpackBatch(*batch);
    REQUIRE(out.ok());
    CHECK(out->size() == 1);
    CHECK((*out)[0].name == "test");
    CHECK((*out)[0].shape == std::vector<int64_t>({64, 128}));
    CHECK((*out)[0].packed.size() == 64 * 128 / 2);
    CHECK((*out)[0].scales.size() == (64 * 128 + 15) / 16);
    CHECK((*out)[0].global_scale == 1.5f);
}

TEST_CASE("Qwen converter builds logestix-qwen index and filters MTP/Visual")
{
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "qwen_conv_test";
    remove_all(tmp);
    create_directories(tmp);

    auto tensors = qwentest::BuildSyntheticQwenModel();
    qwentest::WriteSafetensors(tmp, "model.safetensors", tensors);
    qwentest::WriteConfig(tmp);
    std::filesystem::copy_file(
        TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
        tmp / "tokenizer.json");

    auto st = ConvertQwenModel(tmp.string(), tmp.string());
    REQUIRE(st.ok());

    auto top = load_qwen_topology((tmp / "model.index.json").string());
    CHECK(top.num_layers == 4);
    CHECK(top.layer_types[0] == "linear_attention");
    CHECK(top.layer_types[1] == "linear_attention");
    CHECK(top.layer_types[2] == "linear_attention");
    CHECK(top.layer_types[3] == "full_attention");
    CHECK(top.hidden_size == 64);
    CHECK(top.intermediate_size == 128);
    CHECK(top.vocab_size == 64);
    CHECK(top.linear_num_value_heads == 4);
    CHECK(top.linear_value_head_dim == 8);
    CHECK(top.num_attention_heads == 2);
    CHECK(top.head_dim == 32);
    CHECK(top.error_msg.empty());
    // VRAM profile: mandatory, internally consistent.
    CHECK(top.vram.min_bytes > 0);
    CHECK(top.vram.optimal_bytes >= top.vram.min_bytes);
    CHECK(top.vram.max_bytes >= top.vram.optimal_bytes); // dense: max == optimal
    CHECK(top.vram.context_tokens > 0);

    // global.arrow (raw norms) and global_nvfp4.arrow (embed/head)
    CHECK(exists(tmp / "pinned" / "global.arrow"));
    CHECK(exists(tmp / "pinned" / "global_nvfp4.arrow"));
    // per-layer
    CHECK(exists(tmp / "pinned" / "layer_0.arrow"));
    CHECK(exists(tmp / "pinned" / "layer_0_nvfp4.arrow"));

    remove_all(tmp);
}

TEST_CASE("Qwen converter refuses a broken tokenizer before it writes a tree")
{
    // Measured 2026-12-03: 31 of 47 converters built the tokenizer AFTER their
    // last write, so a checkpoint with a good config and a broken tokenizer.json
    // left a complete weight tree on disk and then failed — a directory that
    // looks like a converted model and cannot be loaded. The contract now is the
    // other order: nothing is written.
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "qwen_conv_tokbad";
    remove_all(tmp);
    create_directories(tmp);
    const auto out = tmp / "out";

    auto tensors = qwentest::BuildSyntheticQwenModel();
    qwentest::WriteSafetensors(tmp, "model.safetensors", tensors);
    qwentest::WriteConfig(tmp);
    std::ofstream(tmp / "tokenizer.json") << "{ not a tokenizer";

    const auto st = ConvertQwenModel(tmp.string(), out.string());
    REQUIRE_FALSE(st.ok());
    // Only "started" must be distinguishable from "finished" — and it must not
    // even be that: the pinned dir is created by the helper and removed on
    // failure, and no layer file exists.
    CHECK_FALSE(exists(out / "pinned" / "layer_0.arrow"));
    CHECK_FALSE(exists(out / "model.index.json"));

    remove_all(tmp);
}

// ── The converter must not need host RAM proportional to the model ─────────
//
// Measured 2026-12-02 on a Jetson Orin NX 16 GB: converting Qwen3.5-9B to
// `int8-w8a16` was SIGKILLed (exit 137) while building `global.arrow`, with the
// Arrow pool at 4.07 GiB. The cause is structural, not a size accident — the
// converter accumulated EVERY layer's records in `raw_by_layer` /
// `nvfp4_by_layer`, held `global_raw` (embed_tokens + lm_head = 4.07 GiB for this
// model) live, and only started writing once the whole checkpoint had been read,
// so the peak was "whole model + one Arrow copy of it". On the 750 GiB host
// every earlier conversion ran on, that was invisible.
//
// The property, stated so that it can fail: the peak number of bytes the
// converter holds between reading a tensor and writing it must be bounded by the
// globals plus a CONSTANT number of layers, never by the layer count. Four
// layers is enough to tell the two shapes apart (whole model = globals + 4
// layers).
TEST_CASE("Qwen int8 conversion stages one layer at a time, not the whole model")
{
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "qwen_conv_mem_int8";
    remove_all(tmp);
    create_directories(tmp);

    auto tensors = qwentest::BuildSyntheticQwenModel();
    qwentest::WriteSafetensors(tmp, "model.safetensors", tensors);
    qwentest::WriteConfig(tmp);
    std::filesystem::copy_file(
        TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
        tmp / "tokenizer.json");

    // What the source holds, split the way the converter sees it.
    int64_t global_bytes = 0;
    std::map<int, int64_t> per_layer;
    for (const auto &t : tensors) {
        const auto p = lsxcommon::qwen::classify_qwen_tensor(t.name);
        if (p.kind == lsxcommon::qwen::TensorKind::Unknown ||
            p.kind == lsxcommon::qwen::TensorKind::MTP ||
            p.kind == lsxcommon::qwen::TensorKind::Visual)
            continue;
        const int64_t b = static_cast<int64_t>(t.data.size());
        if (p.layer < 0) global_bytes += b;
        else per_layer[p.layer] += b;
    }
    REQUIRE(per_layer.size() == 4);
    int64_t largest_layer = 0;
    for (const auto &kv : per_layer)
        largest_layer = std::max(largest_layer, kv.second);

    lsxcommon::qwen::QwenConversionStats stats;
    auto st = ConvertQwenModel(tmp.string(), tmp.string(),
                               lsxcommon::CodecProfile::kInt8W8A16, &stats);
    REQUIRE(st.ok());

    INFO("peak staged: " << stats.peak_staged_host_bytes
                         << " B; globals: " << global_bytes
                         << " B; largest layer: " << largest_layer << " B");
    // Not "less than the model" but "at most globals + 2 layers": int8 staging is
    // at most a layer's bf16 bytes plus its scale companions, so two layers is a
    // generous ceiling that still excludes a whole-model accumulation.
    CHECK(stats.peak_staged_host_bytes <= global_bytes + 2 * largest_layer);
    // The globals are unavoidable (embed + lm_head share one batch) and they are
    // what proves the counter is measuring something real rather than zero.
    CHECK(stats.peak_staged_host_bytes >= global_bytes);
    CHECK(stats.layers_flushed == 4);
    for (int l = 0; l < 4; ++l)
        CHECK(exists(tmp / "pinned" / ("layer_" + std::to_string(l) + ".arrow")));

    remove_all(tmp);
}

TEST_CASE("Qwen nvfp4 conversion stages one layer at a time, not the whole model")
{
    using namespace std::filesystem;
    auto tmp = temp_directory_path() / "qwen_conv_mem_nvfp4";
    remove_all(tmp);
    create_directories(tmp);

    auto tensors = qwentest::BuildSyntheticQwenModel();
    qwentest::WriteSafetensors(tmp, "model.safetensors", tensors);
    qwentest::WriteConfig(tmp);
    std::filesystem::copy_file(
        TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
        tmp / "tokenizer.json");

    int64_t global_bytes = 0;
    std::map<int, int64_t> per_layer;
    for (const auto &t : tensors) {
        const auto p = lsxcommon::qwen::classify_qwen_tensor(t.name);
        if (p.kind == lsxcommon::qwen::TensorKind::Unknown ||
            p.kind == lsxcommon::qwen::TensorKind::MTP ||
            p.kind == lsxcommon::qwen::TensorKind::Visual)
            continue;
        const int64_t b = static_cast<int64_t>(t.data.size());
        if (p.layer < 0) global_bytes += b;
        else per_layer[p.layer] += b;
    }
    int64_t largest_layer = 0;
    for (const auto &kv : per_layer)
        largest_layer = std::max(largest_layer, kv.second);

    lsxcommon::qwen::QwenConversionStats stats;
    auto st = ConvertQwenModel(tmp.string(), tmp.string(),
                               lsxcommon::CodecProfile::kNvFp4, &stats);
    REQUIRE(st.ok());
    INFO("peak staged: " << stats.peak_staged_host_bytes
                         << " B; globals: " << global_bytes
                         << " B; largest layer: " << largest_layer << " B");
    // NVFP4 packing is ~1/2 of bf16 plus a scale plane, so the same ceiling
    // holds; what must be excluded is the whole-model accumulation.
    CHECK(stats.peak_staged_host_bytes <= global_bytes + 2 * largest_layer);
    CHECK(stats.layers_flushed == 4);

    remove_all(tmp);
}
#pragma once

// Synthetic medgemma-2-E4B-it (Gemma-4 "E4B" dense VARIANT) checkpoint fixture.
//
// Family-specific geometry only; the byte-pattern / safetensors primitives are
// the model-neutral ones from test_synth_checkpoint.h (test-suite autonomy
// invariant — a family fixture never borrows another family's fixture).
//
// What makes this checkpoint a VARIANT rather than a data-only sibling of
// gemma-4-31B/12B, and therefore what every shape here exercises:
//
//   * Per-Layer Embeddings (PLE): a packed `embed_tokens_per_layer`
//     `[vocab, num_layers * hidden_size_per_layer_input]` table, a
//     `per_layer_model_projection` `[num_layers*ple, hidden]`, a 256-wide
//     `per_layer_projection_norm`, and per layer a
//     `per_layer_input_gate` / `per_layer_projection` / `post_per_layer_input_norm`
//     triple.
//   * KV SHARING: the last `num_kv_shared_layers` layers reuse the full-length
//     K/V of the last non-shared layer of their own type. The REAL checkpoint
//     still SHIPS their k_proj / v_proj / k_norm (18 x 3 = 54 dead tensors that
//     transformers lists in `_keys_to_ignore_on_load_unexpected` and never
//     applies); the fixture reproduces that so the converter's strip-and-count
//     path is exercised rather than a shape the checkpoint does not have.
//   * `attention_k_eq_v = false`: unlike the 31B, EVERY non-shared layer (full
//     ones included) ships its own v_proj.
//   * Multimodal ballast of the `gemma4` conditional-generation wrapper: a
//     vision tower, an audio Conformer tower (with its per-tensor clip scalars)
//     and the two embedding-projection adapters.
//
// Scaled down from the real geometry but keeping the properties that matter:
// 8 layers over a 6-periodic pattern gives exactly 6 non-shared layers
// (5 sliding + 1 full) and 2 shared ones (one of each type), so both producers
// and both consumers are exercised.

#include <absl/strings/str_cat.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "test_synth_checkpoint.h"

namespace gemma_e4b_test {

struct GemmaE4BTestConfig {
    int hidden_size = 64;
    int intermediate_size = 32;  // dense MLP (32-multiple: NVFP4 GEMV)
    int vocab_size = 64;
    int num_layers = 8;
    // (l + 1) % 6 == 0 -> full; layers 5 and (shared) 7.
    std::vector<std::string> layer_types = {
        "sliding_attention", "sliding_attention", "sliding_attention",
        "sliding_attention", "sliding_attention", "full_attention",
        "sliding_attention", "full_attention"};

    // Per-Layer Embeddings (PLE). 8 = 256/32 at this scale; it must divide the
    // hidden size cleanly for the host reference but need not equal it.
    int hidden_size_per_layer_input = 8;
    int vocab_size_per_layer_input = 64;

    // Attention.
    int num_attention_heads = 4;
    int num_key_value_heads = 2;          // sliding layers
    int head_dim = 16;
    int num_global_key_value_heads = 1;   // full-attention layers
    int global_head_dim = 64;
    int sliding_window = 8;

    // The last N layers ship no k/v projection at all.
    int num_kv_shared_layers = 2;
    // Unlike gemma-4-31B: V is always its own projection here.
    bool attention_k_eq_v = false;

    double rms_norm_eps = 1e-6;
    double partial_rotary_factor = 0.25;
    double rope_theta_full = 1000000.0;
    double rope_theta_sliding = 10000.0;
    double final_logit_softcapping = 30.0;
};

inline const GemmaE4BTestConfig &TestCfg()
{
    static GemmaE4BTestConfig cfg;
    return cfg;
}

// First layer that shares another layer's K/V (== num_layers - shared).
inline int FirstKvSharedLayer()
{
    return TestCfg().num_layers - TestCfg().num_kv_shared_layers;
}

inline bool IsKvShared(int layer) { return layer >= FirstKvSharedLayer(); }

// The layer whose full-length K/V a shared layer reuses: the last non-shared
// layer of the SAME type.
inline int KvProducerLayer(const std::string &layer_type)
{
    int found = -1;
    for (int l = 0; l < FirstKvSharedLayer(); ++l)
        if (TestCfg().layer_types[static_cast<size_t>(l)] == layer_type) found = l;
    return found;
}

inline int SlidingQRows()
{
    return TestCfg().num_attention_heads * TestCfg().head_dim;
}
inline int SlidingKVRows()
{
    return TestCfg().num_key_value_heads * TestCfg().head_dim;
}
inline int FullQRows()
{
    return TestCfg().num_attention_heads * TestCfg().global_head_dim;
}
inline int FullKVRows()
{
    return TestCfg().num_global_key_value_heads * TestCfg().global_head_dim;
}
inline int PleWidth()
{
    return TestCfg().num_layers * TestCfg().hidden_size_per_layer_input;
}

// Every tensor of the synthetic checkpoint's TEXT tower, in the real
// safetensors layout (single shard; the converter is shard-agnostic).
inline std::vector<synthtest::FakeTensor> BuildSyntheticGemmaE4BTextTower()
{
    const auto &c = TestCfg();
    const int H = c.hidden_size;
    const int I = c.intermediate_size;
    const int V = c.vocab_size;
    const int PL = c.hidden_size_per_layer_input;

    std::vector<synthtest::FakeTensor> t;

    t.push_back({"model.language_model.embed_tokens.weight", "BF16", {V, H},
                 synthtest::MakeBf16(V * H)});
    t.push_back({"model.language_model.norm.weight", "BF16", {H},
                 synthtest::MakeBf16(H)});
    // PLE: the packed per-layer table and its context projection.
    t.push_back({"model.language_model.embed_tokens_per_layer.weight", "BF16",
                 {c.vocab_size_per_layer_input, PleWidth()},
                 synthtest::MakeBf16(c.vocab_size_per_layer_input * PleWidth())});
    t.push_back({"model.language_model.per_layer_model_projection.weight",
                 "BF16", {PleWidth(), H}, synthtest::MakeBf16(PleWidth() * H)});
    t.push_back({"model.language_model.per_layer_projection_norm.weight", "BF16",
                 {PL}, synthtest::MakeBf16(PL)});

    for (int L = 0; L < c.num_layers; ++L) {
        const std::string lp =
            "model.language_model.layers." + std::to_string(L) + ".";
        const bool full = c.layer_types[static_cast<size_t>(L)] ==
                          "full_attention";
        const bool shared = IsKvShared(L);

        t.push_back({lp + "input_layernorm.weight", "BF16", {H},
                     synthtest::MakeBf16(H)});
        t.push_back({lp + "post_attention_layernorm.weight", "BF16", {H},
                     synthtest::MakeBf16(H)});
        t.push_back({lp + "pre_feedforward_layernorm.weight", "BF16", {H},
                     synthtest::MakeBf16(H)});
        t.push_back({lp + "post_feedforward_layernorm.weight", "BF16", {H},
                     synthtest::MakeBf16(H)});
        // BF16 in the real checkpoint (a regression class of its own).
        t.push_back({lp + "layer_scalar", "BF16", {1},
                     synthtest::MakeBf16Values(1, [](int64_t) { return 1.0f; })});

        // PLE per-layer triple (present on EVERY layer, shared ones included).
        t.push_back({lp + "per_layer_input_gate.weight", "BF16", {PL, H},
                     synthtest::MakeBf16(PL * H)});
        t.push_back({lp + "per_layer_projection.weight", "BF16", {H, PL},
                     synthtest::MakeBf16(H * PL)});
        t.push_back({lp + "post_per_layer_input_norm.weight", "BF16", {H},
                     synthtest::MakeBf16(H)});

        t.push_back({lp + "mlp.gate_proj.weight", "BF16", {I, H},
                     synthtest::MakeBf16(I * H)});
        t.push_back({lp + "mlp.up_proj.weight", "BF16", {I, H},
                     synthtest::MakeBf16(I * H)});
        t.push_back({lp + "mlp.down_proj.weight", "BF16", {H, I},
                     synthtest::MakeBf16(H * I)});

        const int q_rows = full ? FullQRows() : SlidingQRows();
        const int kv_rows = full ? FullKVRows() : SlidingKVRows();
        const std::string sa = lp + "self_attn.";
        t.push_back({sa + "q_proj.weight", "BF16", {q_rows, H},
                     synthtest::MakeBf16(q_rows * H)});
        // A KV-shared layer still SHIPS k_proj / v_proj / k_norm — dead weight
        // upstream ignores — so the converter must strip and count them. Their
        // bytes are deliberately DIFFERENT from the producer's: the real
        // checkpoint's are not copies either (measured: layer 24's k_proj does
        // not equal layer 22's), which is what proves they are dead rather than
        // redundant.
        t.push_back({sa + "k_proj.weight", "BF16", {kv_rows, H},
                     synthtest::MakeBf16(kv_rows * H)});
        t.push_back({sa + "v_proj.weight", "BF16", {kv_rows, H},
                     synthtest::MakeBf16(kv_rows * H)});
        t.push_back({sa + "o_proj.weight", "BF16", {H, q_rows},
                     synthtest::MakeBf16(H * q_rows)});
        const int norm_len = full ? c.global_head_dim : c.head_dim;
        t.push_back({sa + "q_norm.weight", "BF16", {norm_len},
                     synthtest::MakeBf16(norm_len)});
        t.push_back({sa + "k_norm.weight", "BF16", {norm_len},
                     synthtest::MakeBf16(norm_len)});
        // v_norm is parameter-free upstream (`with_scale=False`), so the
        // checkpoint carries no v_norm tensor — the fixture must not invent one.
    }

    return t;
}

// The `gemma4` conditional-generation wrapper's multimodal fat: a vision
// transformer, an audio Conformer tower whose 751 tensors are mostly
// `input_max`/`input_min`/`output_max`/`output_min` clip scalars, and the two
// embedding projections. Stored and counted, never applied.
inline std::vector<synthtest::FakeTensor> BuildSyntheticGemmaE4BBallast()
{
    const auto &c = TestCfg();
    const int H = c.hidden_size;
    const int Vh = 16;  // vision hidden, scaled down
    const int Ah = 24;  // audio hidden, scaled down
    const int P = 3 * 8;  // patch patch_size*patch_size*channels

    std::vector<synthtest::FakeTensor> t;
    t.push_back({"model.vision_tower.patch_embedder.input_proj.weight", "BF16",
                 {Vh, P}, synthtest::MakeBf16(Vh * P)});
    t.push_back({"model.vision_tower.encoder.layers.0.self_attn.q_proj.linear."
                 "weight",
                 "BF16", {Vh, Vh}, synthtest::MakeBf16(Vh * Vh)});
    t.push_back({"model.vision_tower.std_scale", "BF16", {1},
                 synthtest::MakeBf16(1)});
    t.push_back({"model.embed_vision.embedding_projection.weight", "BF16",
                 {H, Vh}, synthtest::MakeBf16(H * Vh)});

    t.push_back({"model.audio_tower.subsample_conv_projection.input_proj_linear."
                 "weight",
                 "BF16", {Ah, P}, synthtest::MakeBf16(Ah * P)});
    // The clip scalars: a name-prefix rule must claim them, not `.weight`.
    for (const char *s : {"input_max", "input_min", "output_max", "output_min"})
        t.push_back({"model.audio_tower.layers.0.feed_forward1.ffw_layer_1." +
                         std::string(s),
                     "BF16", {}, synthtest::MakeBf16(1)});
    t.push_back(
        {"model.audio_tower.layers.0.self_attn.per_dim_scale", "BF16", {8},
         synthtest::MakeBf16(8)});
    t.push_back({"model.embed_audio.embedding_projection.weight", "BF16", {H, Ah},
                 synthtest::MakeBf16(H * Ah)});
    return t;
}

inline std::vector<synthtest::FakeTensor> BuildSyntheticGemmaE4BModel()
{
    auto t = BuildSyntheticGemmaE4BTextTower();
    auto ballast = BuildSyntheticGemmaE4BBallast();
    t.insert(t.end(), ballast.begin(), ballast.end());
    return t;
}

// config.json in the real HF nesting (`model_type: gemma4` + `text_config`),
// with the E4B-only fields: PLE widths, `num_kv_shared_layers`, and
// `attention_k_eq_v: false`.
inline void WriteConfig(const std::filesystem::path &dir)
{
    const auto &c = TestCfg();
    std::string layer_types = "[";
    for (size_t i = 0; i < c.layer_types.size(); ++i) {
        if (i) layer_types += ",";
        layer_types += "\"" + c.layer_types[i] + "\"";
    }
    layer_types += "]";

    const std::string json =
        "{\"model_type\":\"gemma4\","
        "\"bos_token_id\":2,\"eos_token_id\":[1,106],\"pad_token_id\":0,"
        "\"text_config\":{"
        "\"model_type\":\"gemma4_text\","
        "\"hidden_size\":" + std::to_string(c.hidden_size) +
        ",\"intermediate_size\":" + std::to_string(c.intermediate_size) +
        ",\"num_hidden_layers\":" + std::to_string(c.num_layers) +
        ",\"vocab_size\":" + std::to_string(c.vocab_size) +
        ",\"num_attention_heads\":" + std::to_string(c.num_attention_heads) +
        ",\"num_key_value_heads\":" + std::to_string(c.num_key_value_heads) +
        ",\"head_dim\":" + std::to_string(c.head_dim) +
        ",\"global_head_dim\":" + std::to_string(c.global_head_dim) +
        ",\"sliding_window\":" + std::to_string(c.sliding_window) +
        ",\"hidden_size_per_layer_input\":" +
        std::to_string(c.hidden_size_per_layer_input) +
        ",\"vocab_size_per_layer_input\":" +
        std::to_string(c.vocab_size_per_layer_input) +
        ",\"num_kv_shared_layers\":" +
        std::to_string(c.num_kv_shared_layers) +
        // Deliberately absent, as in the real checkpoint: the global KV head
        // count has to be derived from the k_proj row count.
        ",\"num_global_key_value_heads\":null"
        ",\"attention_k_eq_v\":false"
        ",\"enable_moe_block\":false"
        ",\"rms_norm_eps\":1e-06"
        ",\"final_logit_softcapping\":30.0"
        ",\"tie_word_embeddings\":true"
        ",\"hidden_activation\":\"gelu_pytorch_tanh\""
        ",\"layer_types\":" + layer_types +
        ",\"rope_parameters\":{"
        "\"full_attention\":{\"partial_rotary_factor\":0.25,"
        "\"rope_theta\":1000000.0,\"rope_type\":\"proportional\"},"
        "\"sliding_attention\":{\"rope_theta\":10000.0,"
        "\"rope_type\":\"default\"}}"
        "}}";
    std::ofstream f(dir / "config.json");
    f << json;

    // The real checkpoint ends a turn on 106 and a tool turn on 50.
    std::ofstream g(dir / "generation_config.json");
    g << "{\"eos_token_id\":[1,106,50]}";
}

} // namespace gemma_e4b_test

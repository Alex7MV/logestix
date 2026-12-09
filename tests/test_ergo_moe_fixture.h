#pragma once

// Amazon-FMR/Ergo synthetic-checkpoint fixture (converter/loader/model tests).
// Builds the family-neutral primitives from test_synth_checkpoint.h; geometry is
// deliberately tiny so the whole pipeline runs in a bounded TIMEOUT, and the
// frozen passport is relaxed with LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY.
//
// The fixture reproduces the checkpoint's REAL storage quirks, because each one
// is a place the converter can silently produce a wrong token:
//   * `gate_kernel` is stored (in, out) = [hidden, experts], the TRANSPOSE of the
//     module's [E, H] weight;
//   * routed experts are MXFP4 (U8 E2M1 nibbles + U8 E8M0 per-32 scales) already
//     quantized, so the converter must REPACK, never re-quantize;
//   * the expert payloads are 3-D ([E, out, in/2]) in one tensor per layer;
//   * the dense MLP exists on layer 0 only, the shared expert on layers 1..N;
//   * the shared-expert pair is stored [in, out], like gate_kernel (vLLM's Ergo
//     loader transposes it), so H and shared_inter differ in this fixture and
//     the conversion test can see the transpose through the shape;
//   * every full-attention layer has no RoPE and no global_attention_scale.
#include "test_synth_checkpoint.h"

#include <absl/strings/str_cat.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace ergo_test {

struct Cfg {
    int hidden = 256;
    int layers = 4;          // (l+1) % 4 == 0 -> layer 3 is full attention
    int heads = 4;
    int kv_heads = 1;
    int head_dim = 64;       // hidden == heads * head_dim
    int rotary_dim = 64;
    int vocab = 128;
    int dense_inter = 64;
    int moe_inter = 32;
    int shared_inter = 32;
    int experts = 8;
    int top_k = 2;
    int first_moe_layer = 1;
    int global_every = 4;
    int local_window = 8;
    double router_scaling = 2.8284271247461903;
};

inline const Cfg &TestCfg()
{
    static const Cfg c;
    return c;
}

// The reference's rule, restated so a test can assert it independently of the
// converter: layer l is full attention iff (l + 1) % global_every == 0.
inline bool IsFullAttention(int l, int global_every)
{
    return ((l + 1) % global_every) == 0;
}

inline void WriteConfig(const std::filesystem::path &dir)
{
    const Cfg &c = TestCfg();
    std::ofstream f(dir / "config.json");
    f << R"({"architectures":["ErgoForCausalLM"],"model_type":"ergo",)"
      << "\"bos_token_id\":2,\"eos_token_id\":1,\"pad_token_id\":0,"
      << "\"head_dim\":" << c.head_dim << ",\"hidden_size\":" << c.hidden
      << ",\"num_hidden_layers\":" << c.layers
      << ",\"num_attention_heads\":" << c.heads
      << ",\"num_key_value_heads\":" << c.kv_heads
      << ",\"vocab_size\":" << c.vocab
      << ",\"intermediate_size\":" << c.moe_inter
      << ",\"first_dense_intermediate_size\":" << c.dense_inter
      << ",\"num_dense_blocks\":" << c.first_moe_layer
      << ",\"moe_intermediate_size\":" << c.moe_inter
      << ",\"shared_intermediate_size\":" << c.shared_inter
      << ",\"num_experts\":" << c.experts
      << ",\"num_experts_per_tok\":" << c.top_k
      << ",\"moe_routed_scaling_factor\":" << c.router_scaling
      << ",\"moe_expert_output_rms_norm\":true"
      << ",\"moe_latent_size\":0"
      << ",\"moe_load_balance_strategy\":\"deepseek\""
      << ",\"moe_routing_method\":\"sigmoid_topk\""
      << ",\"global_attention_every_n_layers\":" << c.global_every
      << ",\"global_attention_scale\":null"
      << ",\"local_attention_window\":" << c.local_window
      << ",\"max_position_embeddings\":1048576"
      << ",\"rms_norm_eps\":1e-12"
      << ",\"rope_theta\":1000000.0"
      << ",\"tie_word_embeddings\":false"
      << ",\"quantization_config\":{\"quant_method\":\"mxfp4\"}"
      << "}\n";
    f.close();
    std::ofstream g(dir / "generation_config.json");
    g << R"({"bos_token_id":2,"eos_token_id":[1,248],"pad_token_id":0})"
      << "\n";
    g.close();
}

// ── MXFP4 payload pattern ──────────────────────────────────────────────────
// The fixture is a REAL MXFP4 tensor, not arbitrary bytes: nibble k of byte i
// decodes to a specific E2M1 level, and element j is scaled by the E8M0
// exponent of its 32-element block. That is what lets the test compare the
// SOURCE values against the converted ones instead of comparing bytes (the
// converter is allowed to requantize, and on the real checkpoint it must).
//
// E8M0 exponents stay inside a 4-wide window, so this fixture takes the EXACT
// repack path (spread <= 13): nibbles verbatim, exponents remapped, shift
// folded into global_scale. The wide-spread fallback is covered separately by
// Mxfp4WideScaleByte() below.
inline uint8_t Mxfp4NibbleByte(int64_t i)
{
    // Two deterministic nibbles per byte, spanning the whole E2M1 level set
    // (including the 0 and 6 extremes and both signs).
    const uint8_t lo = static_cast<uint8_t>((i * 5) & 0x0F);
    const uint8_t hi = static_cast<uint8_t>((i * 11 + 3) & 0x0F);
    return static_cast<uint8_t>((hi << 4) | lo);
}

inline uint8_t Mxfp4NibbleAt(int64_t j)
{
    const uint8_t b = Mxfp4NibbleByte(j >> 1);
    return (j & 1) ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0F);
}

inline uint8_t Mxfp4ScaleByte(int64_t i) { return static_cast<uint8_t>(120 + (i % 4)); }

// A 20-step spread, which is what the REAL checkpoint carries (bytes 102..122)
// and what makes an exact pow2 repack impossible.
inline uint8_t Mxfp4WideScaleByte(int64_t i)
{
    return static_cast<uint8_t>(102 + (i % 21));
}

// E2M1 decode (the same table nvfp4_codec.h uses): magnitude 0..7 ->
// {0, .5, 1, 1.5, 2, 3, 4, 6}, sign bit 3 negates.
inline float E2M1Value(uint8_t nib)
{
    static const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// The FLOAT value the source tensor holds at element j, given the packed bytes
// and the exponent array of one projection.
inline double Mxfp4ValueAt(const std::vector<uint8_t> &packed,
                           const std::vector<uint8_t> &e8m0, int64_t j)
{
    const uint8_t b = e8m0[static_cast<size_t>(j / 32)];
    const float exp2 = (b == 0) ? 0.0f : std::ldexp(1.0f, static_cast<int>(b) - 127);
    return static_cast<double>(E2M1Value(Mxfp4NibbleAt(j))) * exp2;
}

inline std::vector<uint8_t> MakePacked(int64_t n)
{
    std::vector<uint8_t> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = Mxfp4NibbleByte(i);
    return out;
}

inline std::vector<uint8_t> MakeE8m0(int64_t n)
{
    std::vector<uint8_t> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = Mxfp4ScaleByte(i);
    return out;
}

// BF16 value pattern of the router kernel: element (in=i, out=e).
inline float RouterKernelValue(int64_t in, int64_t e)
{
    const int64_t k = (in * 7 + e * 3) % 23;
    return static_cast<float>(k - 11) * 0.011f;
}

inline std::vector<synthtest::FakeTensor> Tensors()
{
    const Cfg &c = TestCfg();
    const int H = c.hidden;
    const int I = c.moe_inter;
    const int QKV = (c.heads + 2 * c.kv_heads) * c.head_dim;
    std::vector<synthtest::FakeTensor> t;
    auto bf16 = [](const std::string &name, std::vector<int64_t> shape,
                   int64_t seed) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        synthtest::FakeTensor f;
        f.name = name;
        f.dtype = "BF16";
        f.shape = std::move(shape);
        f.data = synthtest::MakeBf16Values(n, [seed](int64_t i) {
            const int64_t k = (i * 7 + seed * 13) % 23;
            return static_cast<float>(k - 11) * 0.011f;
        });
        return f;
    };
    auto f32 = [](const std::string &name, std::vector<int64_t> shape,
                  int64_t seed) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        synthtest::FakeTensor f;
        f.name = name;
        f.dtype = "F32";
        f.shape = std::move(shape);
        f.data = synthtest::MakeF32Values(n, [seed](int64_t i) {
            const int64_t k = (i * 5 + seed * 3) % 17;
            return static_cast<float>(k - 8) * 0.004f;
        });
        return f;
    };
    auto u8 = [](const std::string &name, std::vector<int64_t> shape,
                 std::vector<uint8_t> data) {
        synthtest::FakeTensor f;
        f.name = name;
        f.shape = std::move(shape);
        f.dtype = "U8";
        f.data = std::move(data);
        return f;
    };

    t.push_back(f32("tok_embeddings.weight", {c.vocab, H}, 1));
    t.push_back(bf16("output.weight", {c.vocab, H}, 2));
    t.push_back(f32("norm.weight", {H}, 3));

    for (int l = 0; l < c.layers; ++l) {
        const std::string p = absl::StrCat("layers.", l, ".");
        t.push_back(f32(p + "attention_norm.weight", {H}, 10 + l));
        t.push_back(f32(p + "post_attention_norm.weight", {H}, 20 + l));
        t.push_back(f32(p + "ffn_norm.weight", {H}, 30 + l));
        t.push_back(f32(p + "post_ffn_norm.weight", {H}, 40 + l));
        t.push_back(f32(p + "post_attention_residual.scale", {H}, 50 + l));
        t.push_back(f32(p + "post_ffn_residual.scale", {H}, 60 + l));
        t.push_back(f32(p + "attention.q_norm.weight", {c.head_dim}, 70 + l));
        t.push_back(f32(p + "attention.k_norm.weight", {c.head_dim}, 80 + l));
        t.push_back(bf16(p + "attention.wqkv.weight", {QKV, H}, 90 + l));
        t.push_back(bf16(p + "attention.wo.weight", {H, c.heads * c.head_dim},
                         100 + l));
        if (l < c.first_moe_layer) {
            t.push_back(bf16(p + "feed_forward.up.weight", {c.dense_inter, H},
                             110 + l));
            t.push_back(bf16(p + "feed_forward.down.weight", {H, c.dense_inter},
                             120 + l));
        } else {
            // gate_kernel is stored (in, out) — the transpose of [E, H].
            synthtest::FakeTensor g;
            g.name = p + "feed_forward.gate_kernel";
            g.dtype = "BF16";
            g.shape = {H, c.experts};
            {
                const int64_t E = c.experts;
                g.data = synthtest::MakeBf16Values(
                    static_cast<int64_t>(H) * E, [E](int64_t i) {
                        return RouterKernelValue(i / E, i % E);
                    });
            }
            t.push_back(std::move(g));
            t.push_back(f32(p + "feed_forward.router_bias", {c.experts}, 130 + l));
            // Both shared projections are stored [in, out] in the checkpoint, exactly
            // like `gate_kernel` (vLLM's Ergo loader transposes all three).
            // They must NOT be stored in the engine's [out, in] orientation:
            // H != shared_inter in this fixture, so the conversion test can see
            // the transpose through the shape.
            t.push_back(bf16(p + "feed_forward.shared_up_proj",
                             {H, c.shared_inter}, 140 + l));
            t.push_back(bf16(p + "feed_forward.shared_down_proj",
                             {c.shared_inter, H}, 150 + l));
            t.push_back(f32(p + "feed_forward.shared_expert_output_norm.scale",
                            {H}, 160 + l));
            t.push_back(f32(p + "feed_forward.expert_output_norm.scale",
                            {c.experts, H}, 170 + l));
            // MXFP4 routed experts: one 3-D tensor per projection per layer.
            const int64_t up_numel = static_cast<int64_t>(c.experts) * I * H;
            const int64_t down_numel = static_cast<int64_t>(c.experts) * H * I;
            t.push_back(u8(p + "feed_forward.up_proj",
                           {c.experts, I, H / 2}, MakePacked(up_numel / 2)));
            t.push_back(u8(p + "feed_forward.up_proj_scale",
                           {c.experts, I, H / 32},
                           MakeE8m0(up_numel / 32)));
            t.push_back(u8(p + "feed_forward.down_proj",
                           {c.experts, H, I / 2}, MakePacked(down_numel / 2)));
            t.push_back(u8(p + "feed_forward.down_proj_scale",
                           {c.experts, H, I / 32},
                           MakeE8m0(down_numel / 32)));
        }
    }
    return t;
}

// `Tensors()` is a free function in this header; the router pattern needs the
// expert count without capturing (a static keeps the fixture a pure function).
inline int c_experts() { return TestCfg().experts; }

// Two shards so the converter's cross-shard expert join is exercised.
inline int BuildSyntheticCheckpoint(const std::filesystem::path &dir,
                                    bool with_tokenizer = false,
                                    const std::filesystem::path &tok_fixture = {})
{
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    WriteConfig(dir);
    if (with_tokenizer) {
        std::filesystem::copy_file(
            tok_fixture, dir / "tokenizer.json",
            std::filesystem::copy_options::overwrite_existing, ec);
    }
    auto all = Tensors();
    std::vector<synthtest::FakeTensor> a, b;
    int64_t bytes_a = 0;
    const int64_t kSplit = 64 * 1024;
    for (auto &t : all) {
        if (bytes_a < kSplit) {
            bytes_a += static_cast<int64_t>(t.data.size());
            a.push_back(std::move(t));
        } else {
            b.push_back(std::move(t));
        }
    }
    if (!a.empty()) synthtest::WriteSafetensors(dir, "model-00001.safetensors", a);
    if (!b.empty()) synthtest::WriteSafetensors(dir, "model-00002.safetensors", b);
    return static_cast<int>(all.size());
}

}  // namespace ergo_test

#pragma once
#include "lsxcommon/verification_kind.h"

// NVIDIA Cosmos3-Edge text-tower frozen geometry passport (Model Ingestion
// Protocol stage 3).
//
// Cosmos3-Edge (nvidia/Cosmos3-Edge) is an omni-modal checkpoint whose weights
// are split into two transformer pathways — an autoregressive "understanding"
// (text) stream and a diffusion "generation" stream — plus a SigLIP-style
// vision encoder and a Wan-2.2 VAE. THIS passport describes the text pathway
// only: that is the whole of what logestix ingests, and the converter counts
// every stripped tensor into model.index.json's "deferred" block rather than
// pretending the artifact is the full model.
//
// The text pathway is a plain dense decoder, so this header is deliberately
// boring: no MoE, no hybrid mixer, no sliding window, no attention sink. What
// is NOT boring, and is pinned below because getting it wrong decodes garbage:
//
//   * `hidden_size == num_attention_heads * head_dim` here (2048 == 16*128) by
//     coincidence, not by construction. RoPE rotates over `head_dim`, so the
//     rotary dimension is kHeadDim, never hidden_size/heads as a shortcut.
//   * the MLP is relu2 — `down(relu(up(x)).square())` — with NO gate
//     projection, so there is no `gate_proj` tensor to look for.
//   * RMSNorm is computed in float32 with the gain applied in float32 and the
//     result cast back to the body dtype (Cosmos3NemotronRMSNorm). An fp16
//     accumulation norm is a different function.
//   * qk-norm is OFF for the text pathway (`qk_norm_for_text: false`), so
//     `norm_q`/`norm_k` are Identity and no such tensors exist. The checkpoint's
//     `k_norm_und_for_gen` belongs to the GENERATION pathway and is ballast.
//   * mRoPE sections [24, 20, 20] sum to head_dim/2 and are interleaved, but a
//     text-only sequence has three EQUAL position axes, which makes the
//     interleaved layout numerically identical to 1-D RoPE at theta 1e8. The
//     converter refuses any other `rope_type`, and the kernel test pins the
//     equality rather than assuming it.
//   * `lm_head` is untied from `embed_tokens`: both are uploaded.
//
// References (both are NVIDIA's own published code for this checkpoint):
//   * diffusers/models/transformers/transformer_cosmos3.py
//     (Cosmos3OmniTransformer, Cosmos3VLTextMoTDecoderLayer, Cosmos3AttnProcessor)
//   * cosmos-framework/cosmos_framework/model/generator/reasoner/
//     nemotron_3_dense_vl/nemotron_3_dense_vl.py (RMSNorm, MLP, mRoPE)
//
// This header is a LEAF: no other model's passport may be included
// (model-independence invariant). Device-safe: no abseil containers/streams.

#include <cstdint>

#include "lsxcommon/vram_estimate.h"

namespace lsxcommon {
namespace cosmos {

namespace frozen {

// ── Frozen geometry (config.json text_config / transformer/config.json) ───
inline constexpr int kHiddenSize = 2048;
inline constexpr int kNumLayers = 28;
inline constexpr int kNumHeads = 16;
inline constexpr int kNumKVHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kIntermediateSize = 9216;
inline constexpr int kVocabSize = 131072;

// Q rows and KV rows. NOT equal to each other: GQA group size is 2.
inline constexpr int kQSize = kNumHeads * kHeadDim;      // 2048
inline constexpr int kKvSize = kNumKVHeads * kHeadDim;   // 1024
inline constexpr int kGroupSize = kNumHeads / kNumKVHeads;

inline constexpr float kRopeTheta = 1.0e8f;
inline constexpr float kRmsNormEps = 1.0e-5f;

// mRoPE axes of the joint model. For the text pathway the three position axes
// are equal, so only the SUM matters — it must cover exactly half of head_dim.
inline constexpr int kRopeAxisT = 24;
inline constexpr int kRopeAxisH = 20;
inline constexpr int kRopeAxisW = 20;

// Pre-tokenizer family of the byte-level BPE checkpoint: Mistral/Nemotron case
// runs WITHOUT a contraction alternative, ONE digit per number word, and
// `[\r\n/]*` after a punctuation run (MistralWordStream). tokenizer_kind = 9.
inline constexpr int kTokenizerKind = 9;

// Special ids, read from the checkpoint's tokenizer/generation config.
// bos = -1 because `add_bos_token` is false: the reference tokenizer emits no
// BOS, and the chat template spells the marker out as text.
inline constexpr int kBosId = -1;
inline constexpr int kEosId = 11;   // <|im_end|>
inline constexpr int kPadId = 11;

static_assert(kHiddenSize == kNumHeads * kHeadDim,
              "Cosmos3-Edge text: hidden_size == heads*head_dim (coincidence, pinned)");
static_assert(kKvSize * kGroupSize == kQSize,
              "GQA group size must tile the Q width exactly");
static_assert(kHeadDim % 2 == 0, "rotary dimension must be even");
static_assert((kRopeAxisT + kRopeAxisH + kRopeAxisW) * 2 == kHeadDim,
              "mRoPE axes must cover exactly half of head_dim");
static_assert(kNumLayers > 0 && kIntermediateSize > 0 && kVocabSize > 0,
              "geometry must be positive");

} // namespace frozen

// Loaded/converted topology of a Cosmos3-Edge text checkpoint: geometry, the
// special-token ids the index carries, and the conversion-time VRAM profile.
// Device-safe (POD + strings), parsed once at load.
struct CosmosTopology {
    int64_t layout = 0;   // model.index.json schema generation
    int num_layers = 0;
    int hidden_size = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    double rope_theta = 0.0;
    double rms_norm_eps = 0.0;
    int bos_id = -1;
    int eos_id = -1;
    int pad_id = -1;
    int total_pinned_tensors = 0;
    VramProfile vram{};
};

} // namespace cosmos
} // namespace lsxcommon

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::cosmos::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::cosmos::frozen

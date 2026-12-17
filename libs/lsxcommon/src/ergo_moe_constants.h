#pragma once
#include "lsxcommon/verification_kind.h"

// Amazon-FMR/Ergo (`ergo`) frozen passport.
//
// Stage 0 triage: `ErgoForCausalLM` (config model_type "ergo") is a 1.1 T-parameter
// MoE decoder — 55 B active per token. The reference implementation every
// constant below is read from is `transformers/models/ergo/{configuration,
// modeling}_ergo.py` in huggingface/transformers **main** (fetched 2026-12-02;
// the released checkpoint ships no modeling code and installed transformers
// predates the architecture). Geometry drift from every existing family
// (hidden 8192, 64 layers, 256 experts top-8, 64 Q / 8 KV heads at head_dim
// 128, vocab 262144, a 32768-wide dense MLP on layer 0 only) makes this a NEW
// family (Model Ingestion Protocol stage 0.1), so the numbers are locked here
// and cross-checked by the converter (config.json) and the loader
// (model.index.json).
//
// Verified against the source checkpoint on 2026-12-02 (config.json +
// 65-shard safetensors inventory, 1275 tensors, 625 993 710 592 B):
//   attention      : layers.N.attention.wqkv.weight  BF16 [10240, 8192]
//                    (fused q|k|v over (64+8+8)*128 = 10240 rows)
//                    layers.N.attention.wo.weight    BF16 [8192, 8192]
//                    layers.N.attention.{q,k}_norm.weight F32 [128]
//   dense MLP (l0) : feed_forward.{up,down}.weight   BF16 [32768,8192]/[8192,32768]
//   shared expert  : feed_forward.shared_{up,down}_proj BF16 [8192, 8192] (l1..l63)
//                    stored [in, out] (the TRANSPOSE of the module's [out, in]
//                    Linear weight, which is why vLLM `_transpose_in_out`
//                    transposes both); tools/ergo_artifact_audit.py owns the
//                    regression check
//                    feed_forward.shared_expert_output_norm.scale F32 [8192]
//   routed experts : up_proj  U8 [256, 4096, 4096]  MXFP4, (out,in) = [4096,8192]
//                    up_proj_scale  U8 [256, 4096, 256] E8M0 per 32
//                    down_proj U8 [256, 8192, 2048]  MXFP4, (out,in) = [8192,4096]
//                    down_proj_scale U8 [256, 8192, 128]
//                    expert_output_norm.scale F32 [256, 8192]
//   router         : feed_forward.gate_kernel BF16 [8192, 256]  ← (in, out):
//                    the TRANSPOSE of the module's [E, H] linear weight, consumed
//                    as `x @ gate_kernel`. The converter transposes it.
//                    feed_forward.router_bias F32 [256] (e_score_correction_bias)
//   residual gates : post_attention_residual.scale / post_ffn_residual.scale
//                    F32 [8192] per layer
//   embed / lm_head: tok_embeddings.weight F32 [262144, 8192],
//                    output.weight BF16 [262144, 8192], NOT tied
//   ballast        : none — no vision tower, no MTP, no DSpark head. All 1275
//                    tensors are classified; an unknown name is a hard error.
//
// Semantics pinned by this passport (each was a candidate for a silently wrong
// token):
//   - HYBRID layers. `layer_types[i] = full_attention if (i+1) % 4 == 0 else
//     sliding_attention`, so layers 3, 7, 11, … 63 (16 of 64) attend the whole
//     context and the other 48 attend the last 512 positions.
//   - FULL-attention layers get NO position embeddings at all;
//     `global_attention_scale` is null, so their only scale is 1/sqrt(head_dim).
//   - RoPE pairing is INTERLEAVED: dims (2j, 2j+1) rotate together with
//     inv_freq[j] = theta^(-2j/128) — not llama's (j, j+64) rotate_half.
//   - Two norms per sublayer (Gemma-2 shape): `attention_norm` before the branch,
//     `post_attention_norm` ON the branch output, then a learned per-channel
//     2-D residual gate (see ErgoResidualGate): b = sigmoid(w),
//     r = sqrt(1+b)*exp(-0.5*softplus(w)), out = b*h + r*x with b^2 + r^2 == 1.
//   - q_norm / k_norm are plain per-head RMSNorm (weight form, NOT 1+w) applied
//     BEFORE RoPE.
//   - router: scores = sigmoid(x @ gate_kernel); select top-8 of
//     (scores + router_bias); coeff = score / (sum + 1e-20) * 2.8284271247461903.
//   - routed expert = NON-GATED relu^2 MLP: h = relu(down_proj(x)…
//     i.e. y = down(relu2(up(x))), then a PER-EXPERT output RMSNorm
//     (`expert_output_norm.scale[e]`) applied to each route's own output BEFORE
//     the coefficient-weighted sum.
//   - shared expert = norm(down(relu2(up(x)))) with its own RMSNorm weight,
//     added to the routed sum (it is not gated by a scalar).
//   - the reference keeps the residual stream in FP32; this engine keeps its
//     FP16-stream / FP32-accumulate contract (documented in the model report).
#include <cstdint>

namespace lsxcommon {
namespace ergo {
namespace frozen {

// Registry id (LsxModelFactory::Register / model.index.json "model_type").
inline constexpr char kType[] = "ergo-1.0";
inline constexpr char kModelName[] = "Ergo";

// ── Frozen backbone geometry ────────────────────────────────────────────────
inline constexpr int kHidden = 8192;
inline constexpr int kLayers = 64;
inline constexpr int kHeads = 64;
inline constexpr int kKvHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kRotaryDim = 128;   // full rotary on sliding layers only
inline constexpr int kVocab = 262144;

// Layer dispatch: layers [0, kFirstMoeLayer) use the dense relu^2 MLP.
inline constexpr int kFirstMoeLayer = 1;
inline constexpr int kDenseIntermediate = 32768;
inline constexpr int kMoeIntermediate = 4096;
inline constexpr int kSharedIntermediate = 8192;
inline constexpr int kNumExperts = 256;
inline constexpr int kTopK = 8;

// Hybrid attention: every 4th layer (1-based counts 4, 8, …) is full attention.
inline constexpr int kGlobalAttentionEvery = 4;
inline constexpr int kLocalWindow = 512;  // positions attended, current inclusive

// ── Numeric constants ───────────────────────────────────────────────────────
inline constexpr double kRmsNormEps = 1e-12;
inline constexpr double kRopeTheta = 1000000.0;
inline constexpr double kRoutedScalingFactor = 2.8284271247461903;  // 8**0.5
inline constexpr int kMaxContext = 1048576;  // max_position_embeddings

// ── Tokenizer specials (config.json / tokenizer.json / tokenizer_config.json) ─
inline constexpr int kBosId = 2;    // <bos>   (add_bos_token = false)
inline constexpr int kEosId = 1;    // <eos>   (+ 248 <ctrl100> from generation_config)
inline constexpr int kPadId = 0;    // <pad>
inline constexpr int kAltEosId = 248;  // <ctrl100>: the template's turn terminator
// Byte-level BPE bridge family: raw-text (SentencePiece-style ▁ markers, no
// GPT-2 glyph space) with byte fallback — tokenizer_kind 11 in the artifact.
inline constexpr int kTokenizerKind = 11;

// ── Compile-time geometry contract ──────────────────────────────────────────
static_assert(kHidden == kHeads * kHeadDim, "hidden == heads*head_dim");
static_assert(kHidden == 2 * 64 * 64, "hidden 8192");
static_assert((kHeads % kKvHeads) == 0, "GQA group");
static_assert(kRotaryDim == kHeadDim, "full rotary");
static_assert(kTopK > 0 && kTopK <= 8, "top-k bound of the expert GEMV batch");
static_assert(kFirstMoeLayer == 1, "layer 0 is the only dense-MLP layer");
static_assert(kLayers % kGlobalAttentionEvery == 0,
              "the hybrid pattern tiles the stack exactly");

// True when layer `l` attends the whole context (and therefore carries no
// RoPE). Layer index is 0-based; the checkpoint's rule is (l + 1) % 4 == 0.
constexpr bool IsFullAttentionLayer(int l)
{
    return ((l + 1) % kGlobalAttentionEvery) == 0;
}

}  // namespace frozen
}  // namespace ergo
}  // namespace lsxcommon

// Verification class (Model Ingestion Protocol): mirrors the manifest
// `verification_class`; the unified SelfCheck driver dispatches on it.
namespace lsxcommon::ergo::frozen {
inline constexpr VerificationKind kVerificationKind =
    VerificationKind::kGenerativeLlm;
} // namespace lsxcommon::ergo::frozen

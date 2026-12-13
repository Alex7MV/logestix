#include "lsxcommon/qwen_moe_v4_convert.h"

#include "qwen_moe_v4_constants.h"

#include <absl/strings/str_format.h>

#include <string>

namespace lsxcommon::qwen_moe_v4 {
namespace {

// Cross-checks a parsed config against the Qwen4-35B-A3B frozen passport.
// Every field here is one a wrong value would turn into a fluent-but-wrong
// model rather than a crash.
bool check_frozen_geometry_v4(const qwen_moe_exp::Qwen4ExpTopology &top,
                              std::string &why)
{
    using namespace frozen;
    auto bad = [&why](const char *field, int64_t got, int64_t want) {
        why = absl::StrFormat("%s: got %d, want %d", field,
                              static_cast<int>(got), static_cast<int>(want));
        return false;
    };

    // Dense backbone.
    if (top.hidden_size != kHidden)
        return bad("hidden_size", top.hidden_size, kHidden);
    if (top.num_layers != kLayers)
        return bad("num_hidden_layers", top.num_layers, kLayers);
    if (top.num_attention_heads != kHeads)
        return bad("num_attention_heads", top.num_attention_heads, kHeads);
    if (top.num_key_value_heads != kKVHeads)
        return bad("num_key_value_heads", top.num_key_value_heads, kKVHeads);
    if (top.head_dim != kHeadDim)
        return bad("head_dim", top.head_dim, kHeadDim);
    if (top.vocab_size != kVocab)
        return bad("vocab_size", top.vocab_size, kVocab);

    // Gated DeltaNet.
    if (top.linear_num_key_heads != kLinearNumKeyHeads)
        return bad("linear_num_key_heads", top.linear_num_key_heads,
                   kLinearNumKeyHeads);
    if (top.linear_num_value_heads != kLinearNumValueHeads)
        return bad("linear_num_value_heads", top.linear_num_value_heads,
                   kLinearNumValueHeads);
    if (top.linear_key_head_dim != kLinearKeyHeadDim)
        return bad("linear_key_head_dim", top.linear_key_head_dim,
                   kLinearKeyHeadDim);
    if (top.linear_value_head_dim != kLinearValueHeadDim)
        return bad("linear_value_head_dim", top.linear_value_head_dim,
                   kLinearValueHeadDim);
    if (top.linear_conv_kernel_dim != kLinearConvKernelDim)
        return bad("linear_conv_kernel_dim", top.linear_conv_kernel_dim,
                   kLinearConvKernelDim);

    // QSA indexer.
    if (top.indexer_n_heads != kIndexerNHeads)
        return bad("indexer_n_heads", top.indexer_n_heads, kIndexerNHeads);
    if (top.indexer_kv_heads != kIndexerKVHeads)
        return bad("indexer_kv_heads", top.indexer_kv_heads, kIndexerKVHeads);
    if (top.indexer_head_dim != kIndexerHeadDim)
        return bad("indexer_head_dim", top.indexer_head_dim, kIndexerHeadDim);
    if (top.indexer_budget != kIndexerBudget)
        return bad("indexer_budget", top.indexer_budget, kIndexerBudget);
    if (top.indexer_compress_ratio != kIndexerCompress)
        return bad("indexer_compress_ratio", top.indexer_compress_ratio,
                   kIndexerCompress);

    // Hyper-connections.
    if (top.hc_count != kHcCount)
        return bad("hc_count", top.hc_count, kHcCount);
    if (top.hc_lowrank != kHcLowrank)
        return bad("hc_lowrank", top.hc_lowrank, kHcLowrank);

    // MoE.
    if (top.num_experts != kNumExperts)
        return bad("num_experts", top.num_experts, kNumExperts);
    if (top.num_experts_per_tok != kTopK)
        return bad("num_experts_per_tok", top.num_experts_per_tok, kTopK);
    if (top.moe_intermediate_size != kMoeIntermediate)
        return bad("moe_intermediate_size", top.moe_intermediate_size,
                   kMoeIntermediate);
    if (top.shared_expert_intermediate_size != kSharedIntermediate)
        return bad("shared_expert_intermediate_size",
                   top.shared_expert_intermediate_size, kSharedIntermediate);

    // PLE. The divisor and the row base are the two that change the row space;
    // `ple_layer_ids` is the 1-based/0-based trap (config says [2], the tensors
    // live under layers.1.ple).
    if (top.ngram_size != kPleNgramSize)
        return bad("ngram_size", top.ngram_size, kPleNgramSize);
    if (top.heads_per_ngram != kPleHeadsPerNgram)
        return bad("heads_per_ngram", top.heads_per_ngram, kPleHeadsPerNgram);
    if (top.ple_embed_dim != kPleEmbedDim)
        return bad("ple_embed_dim", top.ple_embed_dim, kPleEmbedDim);
    if (top.split_ngram_parts != kPleSplitParts)
        return bad("split_ngram_parts", top.split_ngram_parts, kPleSplitParts);
    if (top.make_ngram_divisor != kPleRowDivisor)
        return bad("make_ngram_vocab_size_divisible_by", top.make_ngram_divisor,
                   kPleRowDivisor);
    if (top.ngram_vocab_size_base != kPleNgramVocabBase)
        return bad("ngram_vocab_size_base", top.ngram_vocab_size_base,
                   kPleNgramVocabBase);
    if (top.ple_layer_ids.size() != 1 ||
        top.ple_layer_ids[0] != kPleLayerIdx + 1)
        return bad("ple_layer_ids",
                   top.ple_layer_ids.empty() ? -1 : top.ple_layer_ids[0],
                   kPleLayerIdx + 1);

    // Hybrid pattern.
    if (static_cast<int>(top.layer_types.size()) != kLayers || kLayers <= 0) {
        why = absl::StrFormat("layer_types size %d != %d",
                              static_cast<int>(top.layer_types.size()), kLayers);
        return false;
    }
    for (int i = 0; i < kLayers; ++i) {
        const std::string want = (i % kFullAttnInterval == kFullAttnInterval - 1)
                                     ? "full_attention"
                                     : "linear_attention";
        if (top.layer_types[static_cast<size_t>(i)] != want) {
            why = absl::StrFormat("layer_types[%d] is %s, want %s", i,
                                  top.layer_types[static_cast<size_t>(i)],
                                  want);
            return false;
        }
    }

    // Numerics that fold into every layer.
    const double eps_tol = 1e-9;
    if (top.rms_norm_eps < 1e-6 - eps_tol || top.rms_norm_eps > 1e-6 + eps_tol) {
        why = absl::StrFormat("rms_norm_eps: got %g, want 1e-6",
                              top.rms_norm_eps);
        return false;
    }
    if (top.partial_rotary_factor < kPartialRotaryFactor - eps_tol ||
        top.partial_rotary_factor > kPartialRotaryFactor + eps_tol) {
        why = absl::StrFormat("partial_rotary_factor: got %g, want 0.25",
                              top.partial_rotary_factor);
        return false;
    }
    if (top.rope_theta < kRopeTheta * 0.999 || top.rope_theta > kRopeTheta * 1.001) {
        why = absl::StrFormat("rope_theta: got %g, want 1e7", top.rope_theta);
        return false;
    }
    return true;
}

} // namespace

bool CheckFrozenGeometryV4(const qwen_moe_exp::Qwen4ExpTopology &top,
                           std::string &why)
{
    return check_frozen_geometry_v4(top, why);
}

arrow::Status ConvertQwen4MoeModel(const std::string &input_dir,
                                   const std::string &output_root,
                                   CodecProfile profile,
                                   qwen_moe_exp::ConvertStats *stats)
{
    qwen_moe_exp::Qwen4ConvertSpec spec = {
        "logestix-qwen4moe", "Qwen4-35B-A3B",
        &check_frozen_geometry_v4, /*ple_seed=*/1234,
        /*make_ngram_divisor=*/512,
        /*tokenizer_subdir=*/kQwen4TokenizerSubdir, /*record_bos=*/true,
        // ON for nvfp4 only: the dense side carries the residual plane. Measured
        // base relL2 of that artifact is 0.093 (the valid 4-bit band), so the
        // remaining parity gap is quantization margin, not a codec defect — see
        // docs/model-reports/2026-12-04-Qwen4-35B-A3B.md.
        //
        // int8-w8a16 has NO residual semantics: eight bits are the body, and a
        // `.res` sibling beside an I8 plane is a load error rather than an
        // ignored file. The profile decides it here, once.
        /*residual_plane=*/lsxcommon::ProfileUsesNvfp4Weights(profile)};
    return qwen_moe_exp::ConvertQwen4ModelCommon(input_dir, output_root,
                                                spec, profile, stats);
}

} // namespace lsxcommon::qwen_moe_v4

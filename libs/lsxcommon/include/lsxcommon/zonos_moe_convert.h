#pragma once

// ZONOS3-Small converter (host-only). Reads the native checkpoint layout
// (lm/zonos3/params.json + model.safetensors) and writes the standard
// logestix artifact profile directory.

#include <arrow/api.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "lsxcommon/converter.h"
#include "lsxcommon/zonos_moe_constants.h"

namespace lsxcommon::zonos {

struct ZonosConfig {
    int num_layers = frozen::kNumLayers;
    int hidden = frozen::kHidden;
    int num_heads = frozen::kNumAttentionHeads;
    int num_kv_heads = frozen::kNumKeyValueHeads;
    int head_dim = frozen::kHeadDim;
    int max_seq_len = frozen::kMaxSeqLen;

    int gdn_qk_heads = frozen::kGdnQkHeads;
    int gdn_v_heads = frozen::kGdnVHeads;
    int gdn_head_dim = frozen::kGdnHeadDim;
    int gdn_inner_dim = frozen::kGdnInnerDim;
    int gdn_value_dim = frozen::kGdnValueDim;
    int gdn_conv_dim = frozen::kGdnConvDim;
    int gdn_conv_kernel = frozen::kGdnConvKernel;

    int dense_ffn_hidden = frozen::kDenseFfnHidden;
    int moe_experts = frozen::kMoeExperts;
    int moe_topk = frozen::kMoeTopK;
    int moe_expert_hidden = frozen::kMoeExpertHidden;
    int moe_latent_dim = frozen::kMoeLatentDim;
    int moe_start_layer = frozen::kMoeStartLayer;

    int attnres_queries = frozen::kAttnResQueries;
    int attnres_blocks = frozen::kAttnResBlocks;
    int attnres_layers_per_block = frozen::kAttnResLayersPerBlock;

    int text_vocab = frozen::kTextVocab;
    int text_pad = frozen::kTextPadId;
    int audio_vocab = frozen::kAudioVocab;
    int audio_pad = frozen::kAudioPadId;
    int audio_codebooks = frozen::kAudioCodebooks;
    int audio_head_rows = frozen::kAudioHeadRows;

    float norm_eps = frozen::kNormEps;
    float qk_norm_eps = frozen::kQkNormEps;
    float rope_theta = frozen::kRopeTheta;
    float logit_softcap = frozen::kLogitSoftcap;
    int bos_id = frozen::kBosId;
    int eos_id = frozen::kEosId;
    int chat_end_id = frozen::kChatEndId;

    bool synthetic = false;
    // True when the artifact stores full-attention q/k rows already permuted
    // from interleaved RoPE pairs to rotate_half pairs. The loader applies
    // the permutation when reading an older artifact that lacks the flag.
    bool rope_permuted = false;
    std::filesystem::path input_dir;
    std::filesystem::path params_path;
    std::filesystem::path safetensors_path;
    std::filesystem::path tokenizer_path;
    std::string error_msg;

    bool is_gdn(int layer) const { return (layer + 1) % 4 != 0; }
    bool is_moe(int layer) const { return layer >= moe_start_layer; }
    int attn_in_dim() const {
        return (num_heads + 2 * num_kv_heads) * head_dim + num_heads;
    }
    int gdn_in_dim() const {
        return gdn_conv_dim + gdn_value_dim + 2 * gdn_v_heads;
    }
    int moe_in_dim() const { return moe_latent_dim + moe_experts; }
};

// Parses params.json and resolves the source files. With
// LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1 the frozen values may differ; otherwise
// every frozen field must match exactly.
ZonosConfig ParseZonosConfig(const std::string &input_dir);

// The tokenizer policy for the SuperBPE bridge: id offset 4, chat-format v1
// control tokens and dense id-space fill.
TokenizerSpecialPolicy ZonosTokenizerPolicy();

// Converts the checkpoint into <output_root> (the profile directory).
arrow::Status ConvertZonosMoeModel(const std::string &input_dir,
                                  const std::filesystem::path &output_root);

} // namespace lsxcommon::zonos

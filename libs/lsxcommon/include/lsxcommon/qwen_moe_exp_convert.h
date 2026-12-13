#pragma once

#include <arrow/api.h>
#include <string>
#include <vector>

#include "lsxcommon/codec_profile.h"
#include "lsxcommon/vram_estimate.h"

namespace lsxcommon::qwen_moe_exp {

// Tensor kinds of the Qwen3.8-Flash-Next (qwen4_exp_text) checkpoint.
// QSA = Qwen Sparse Attention (full-attention layers with micro-block indexer);
// GDN = Gated DeltaNet (linear-attention layers);
// hc = GatedResidual hyper-connections (attn + mlp per layer, global mixer);
// PLE = Per-Layer n-gram Embedding (layer 2 / HF layer_idx 1).
enum class ExpTensorKind {
    Unknown,
    Embed,               // model.language_model.embed_tokens.weight
    LmHead,              // lm_head.weight
    FinalNorm,           // model.language_model.norm.weight (absent in real
                         //  qwen4_exp inventory; classifier keeps the slot)
    GlobalMixerNorm,     // model.language_model.hyper_connection_mixer.hc_norm
    GlobalMixerDown,     // .../input_mix_weight_down
    GlobalMixerUp,       // .../input_mix_weight_up
    GdnQkv,              // layers.N.linear_attn.in_proj_qkv.weight
    GdnZ,                // layers.N.linear_attn.in_proj_z.weight
    GdnB,                // layers.N.linear_attn.in_proj_b.weight
    GdnA,                // layers.N.linear_attn.in_proj_a.weight
    GdnOut,              // layers.N.linear_attn.out_proj.weight
    GdnConv,             // layers.N.linear_attn.conv1d.weight
    GdnNorm,             // layers.N.linear_attn.norm.weight
    GdnALog,             // layers.N.linear_attn.A_log
    GdnDt,               // layers.N.linear_attn.dt_bias
    QsaQ,                // layers.N.self_attn.q_proj.weight (gate doubled)
    QsaK,                // layers.N.self_attn.k_proj.weight
    QsaV,                // layers.N.self_attn.v_proj.weight
    QsaO,                // layers.N.self_attn.o_proj.weight
    QsaQNorm,            // layers.N.self_attn.q_norm.weight
    QsaKNorm,            // layers.N.self_attn.k_norm.weight
    IndexerQkProj,       // layers.N.self_attn.indexer.index_qk_proj.weight
    IndexerQNorm,        // layers.N.self_attn.indexer.q_layernorm.weight
    IndexerKNorm,        // layers.N.self_attn.indexer.k_layernorm.weight
    AttnHcNorm,          // layers.N.attn_hyper_connection.hc_norm.weight
    AttnHcDown,          // layers.N.attn_hyper_connection.input_mix_weight_down
    AttnHcUp,            // layers.N.attn_hyper_connection.input_mix_weight_up
    AttnHcBlockInject,   // layers.N.attn_hyper_connection.block_inject_weight
    MlpHcNorm,           // layers.N.mlp_hyper_connection.hc_norm.weight
    MlpHcDown,           // layers.N.mlp_hyper_connection.input_mix_weight_down
    MlpHcUp,             // layers.N.mlp_hyper_connection.input_mix_weight_up
    MlpHcBlockInject,    // layers.N.mlp_hyper_connection.block_inject_weight
    RouterGate,          // layers.N.mlp.gate.weight [E,H] — stays BF16
    FusedExpertsGateUp,  // layers.N.mlp.experts.gate_up_proj [E,2I,H]
    FusedExpertsDown,    // layers.N.mlp.experts.down_proj [E,H,I]
    SharedGateProj,      // layers.N.mlp.shared_expert.gate_proj.weight
    SharedUpProj,        // layers.N.mlp.shared_expert.up_proj.weight
    SharedDownProj,      // layers.N.mlp.shared_expert.down_proj.weight
    SharedGate,          // layers.N.mlp.shared_expert_gate.weight [1,H]
    PleKeyProj,          // layers.N.ple.key_proj.weight
    PleValueProj,        // layers.N.ple.value_proj.weight
    PleNormKey,          // layers.N.ple.norm_key.weight
    PleNormQuery,        // layers.N.ple.norm_query.weight
    PleNormConv,         // layers.N.ple.norm_conv.weight
    PleConv,             // layers.N.ple.conv1d.weight
    PleNgramShard,       // layers.N.ple.ple_embedding.ngram_embedding.shard_S.weight
    PleMeta,             // layer_multipliers / ngram_heads_offsets / sizes (I64)
    Mtp,                 // mtp.* — converted+stored, never applied at inference
    Visual,              // visual/model.visual.* — skipped and counted
};

struct ParsedExpTensor {
    ExpTensorKind kind = ExpTensorKind::Unknown;
    int layer = -1;
    int shard = -1;
};

// Classifies an HF qwen4_exp tensor name.
ParsedExpTensor classify_qwen4_exp_tensor(const std::string &name);

// True when `kind` is NVFP4-quantized by the converter. Norms, router gate
// matrix, shared-expert scalar gate, conv weights, A_log/dt_bias, PLE norms
// and n-gram shards always stay high precision.
bool qwen4_exp_tensor_is_nvfp4(ExpTensorKind kind);

// Whether `kind` also carries the residual NVFP4 plane (`w - dequant(base)`,
// see QuantizeSliceBf16Residual). This is the PLACEMENT, and it is a measured
// choice rather than a preference: the routed experts are deliberately excluded
// because a second plane doubles the resident expert set (17.7 -> 35.4 GiB on
// qwen4-35b-a3b) and would stop fitting a 32 GB card, while the dense side
// costs a few hundred MB. `test_qwen_moe_v4_convert` pins both halves.
bool qwen4_exp_tensor_has_residual(ExpTensorKind kind);

struct Qwen4ExpTopology {
    int num_layers = 0, hidden_size = 0, vocab_size = 0;
    int num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0;
    int linear_num_key_heads = 0, linear_num_value_heads = 0;
    int linear_key_head_dim = 0, linear_value_head_dim = 0;
    int linear_conv_kernel_dim = 4;
    int num_experts = 0, num_experts_per_tok = 0;
    int moe_intermediate_size = 0, shared_expert_intermediate_size = 0;
    int hc_count = 4, hc_lowrank = 320;
    int indexer_n_heads = 4, indexer_kv_heads = 1, indexer_head_dim = 128;
    int indexer_budget = 2048, indexer_compress_ratio = 4;
    int ngram_size = 3, heads_per_ngram = 8, ple_embed_dim = 0;
    int ple_conv_kernel_size = 4, split_ngram_parts = 128;
    // PLE row space. `make_ngram_divisor` is the checkpoint's own
    // make_ngram_vocab_size_divisible_by (128 on qwen4_exp, 512 on qwen4_moe);
    // `ple_seed` is the _build_layer_multipliers seed (the real checkpoints
    // carry no `seed` key, so it stays HF's 1234 default unless a config says
    // otherwise). Both were converter literals until 2026-12-04, which is
    // invisible on the two members only because 160003584 divides by both.
    int make_ngram_divisor = 128;
    int64_t ple_seed = 1234;
    // output_gate_type: "sigmoid" (qwen4_exp default) vs "silu" (qwen3.5).
    // Drives the GDN RMSNormGated gate activation.
    std::string output_gate_type = "sigmoid";
    int eos_token_id = -1;
    int64_t ngram_vocab_size_base = 20000000;
    std::vector<std::string> layer_types;
    std::vector<int> ple_layer_ids;
    double rms_norm_eps = 1e-6, partial_rotary_factor = 0.25;
    double rope_theta = 10000000.0;
    int total_pinned_tensors = 0;
    VramProfile vram;       // conversion-time VRAM requirements
    std::string error_msg;  // non-empty when config is invalid
};

// Parses text_config from <input_dir>/config.json via simdjson. Falls back to
// flat root keys when text_config is absent. On any structural problem the
// returned struct carries a non-empty error_msg.
Qwen4ExpTopology ParseQwen4ExpConfig(const std::string &input_dir);

// Bit-exact port of HF _build_layer_multipliers (splitmix64 hash chain).
// Verified 2026-09-02 against the checkpoint's stored layer_multipliers:
// seed=1234, ple_layer_index=0, vocab=248320 ->
// {23703573157769, 20109073645365, 8052911324071}.
void Splitmix64Multipliers(int64_t seed, int ple_layer_index,
                           int64_t unigram_vocab, int ngram_size,
                           int64_t out[3]);

// Port of HF _find_nth_prime_after: count-th prime strictly greater than
// `start`. Verified against the checkpoint's ngram_heads_vocab_sizes.
int64_t FindNthPrimeAfter(int64_t start, int64_t count);

// Where a flat padded-row index of the PLE table lives. The table is
// `padded_vocab` rows split into `split_parts` CONTIGUOUS shards, so
// rows_per_shard = padded_vocab / split_parts. Returns shard == -1 when the
// geometry is impossible (non-positive parts, or a table that is not evenly
// divisible) — never a silently wrong row, because the lookup would then read
// another head's embedding.
struct PleShardLocation {
    int shard = -1;
    int row = -1;
};
PleShardLocation PleLocateRow(int64_t flat, int64_t padded_vocab,
                              int split_parts);

// PLE n-gram head -> flat padded row. Bigram heads are [0, heads_per_ngram)
// and hash (t0,t1); the rest are trigram and hash (t0,t1,t2). t0 is the
// current token, t1/t2 older history (eos-padded by the caller). Both this and
// the decode loop must use the same arithmetic, which is why it lives here.
int64_t PleFlatRowForHead(int head, int heads_per_ngram, int64_t t0, int64_t t1,
                          int64_t t2, const int64_t multipliers[3],
                          const int64_t *head_vocab_sizes,
                          const int64_t *head_offsets);

// Floats a single token's gather occupies: heads * head_dim. Equal to the
// config's ple_embed_dim, which is a passport static_assert.
int PleEmbedFloats(const Qwen4ExpTopology &exp);

// Converts a Qwen3.8-Flash-Next model directory (safetensors shards +
// config.json) into the unified <output_root>/logestix arrow layout (vault
// convention). Format tag: logestix-qwen38flashnext.
arrow::Status ConvertQwen38FlashNextModel(const std::string &input_dir,
                                          const std::string &output_root);

// Per-member conversion parameters. A single body serves every qwen4 member
// because the module graph is the same; what differs is the frozen gate, the
// PLE row-space convention, the checkpoint class the index records, and
// sometimes where the checkpoint keeps its byte-level BPE.
struct Qwen4ConvertSpec {
    const char *format_tag;  // artifact.fb format tag, e.g. "logestix-qwen4moe"
    const char *model_name;  // written into model.index.json "model"
    // Model-specific frozen-geometry gate; fills `why` on mismatch.
    bool (*check_frozen)(const Qwen4ExpTopology &top, std::string &why);
    // PLE row-space convention this member must declare. A checkpoint that
    // disagrees is REFUSED rather than converted: for the two qwen4 members
    // the padded row space comes out valid under both values, so a mismatch
    // would be invisible until the wrong embeddings were read.
    int64_t ple_seed;
    int make_ngram_divisor;
    // Subdirectory holding tokenizer.json / chat_template.jinja, or nullptr
    // when they sit at the checkpoint root. The converter copies both beside
    // the weights so the artifact is self-sufficient.
    const char *tokenizer_subdir;
    bool record_bos;
    // Emit the second (residual) NVFP4 plane for every tensor the family's
    // placement predicate selects. Off for a profile that does not need it: a
    // tree with no `.res` records loads through the same loader, which leaves
    // every residual member null.
    bool residual_plane;
};

// Host-memory shape of one conversion run, measured by the converter itself.
//
// The qwen4 checkpoint is 41 GB of PLE n-gram table plus 32.2 GB of routed
// experts, and the profile this exists for runs on hosts with tens of GB, not
// hundreds. A converter that collects either before writing needs the whole
// thing resident; `peak_host_bytes` is the largest live payload the run
// actually reached, so the streaming property is a measured number rather than
// a reading of the source. `test_qwen_moe_v4_convert` pins it below what
// holding the PLE table would cost.
struct ConvertStats {
    int64_t peak_host_bytes = 0;      // max(live quantized records + source)
    int64_t total_source_bytes = 0;   // sum of consumed tensor payloads
    // Payloads emitted DURING the pass that read them, which is the streaming
    // property itself and cannot be inferred from the peak: an accumulate path
    // can have a small peak in one bucket and a huge one in another, but it
    // always emits at the end. A regression to accumulation drops these to 0.
    int ple_shards_streamed = 0;      // PLE n-gram shards written while reading
    int expert_layers_streamed = 0;   // expert layers written before the pass ended
};

arrow::Status ConvertQwen4ModelCommon(const std::string &input_dir,
                                      const std::string &output_root,
                                      const Qwen4ConvertSpec &spec,
                                      CodecProfile profile,
                                      ConvertStats *stats = nullptr);

} // namespace lsxcommon::qwen_moe_exp

#pragma once

#include <arrow/api.h>

#include <string>
#include <vector>

#include "lsxcommon/vram_estimate.h"

namespace lsxcommon::ergo {

// Tensor kinds of the Amazon-FMR/Ergo (ErgoForCausalLM) checkpoint.
// Every linear projection is NVFP4-quantized; the norms, the router, the
// per-expert output-norm scales and the two residual-gate weights stay high
// precision — a 4-bit router does not blur an answer, it swaps the expert set,
// and the residual gate is a nonlinear (sigmoid/sqrt/exp) per-channel mix of the
// whole residual stream.
enum class ErgoTensorKind {
    Unknown,
    Embed,               // tok_embeddings.weight                       (F32)
    LmHead,              // output.weight                               (BF16)
    FinalNorm,           // norm.weight                                 (F32)
    InputNorm,           // layers.N.attention_norm.weight               (F32)
    PostAttnNorm,        // layers.N.post_attention_norm.weight          (F32)
    PreFfnNorm,          // layers.N.ffn_norm.weight                     (F32)
    PostFfnNorm,         // layers.N.post_ffn_norm.weight                (F32)
    AttnQNorm,           // layers.N.attention.q_norm.weight             (F32, per head)
    AttnKNorm,           // layers.N.attention.k_norm.weight             (F32, per head)
    AttnQkv,             // layers.N.attention.wqkv.weight   [10240, 8192]
    AttnO,               // layers.N.attention.wo.weight     [8192, 8192]
    DenseUp,             // layers.N.feed_forward.up.weight  (dense-MLP layers)
    DenseDown,           // layers.N.feed_forward.down.weight
    SharedUp,            // layers.N.feed_forward.shared_up_proj [in,out] (BF16)
    SharedDown,          // layers.N.feed_forward.shared_down_proj [in,out] (BF16)
    SharedOutNorm,       // layers.N.feed_forward.shared_expert_output_norm.scale
    RouterGate,          // layers.N.feed_forward.gate_kernel   [H, E] (in, out!)
    RouterBias,          // layers.N.feed_forward.router_bias   [E] (F32)
    AttnResidualGate,    // layers.N.post_attention_residual.scale  [H] (F32)
    FfnResidualGate,     // layers.N.post_ffn_residual.scale        [H] (F32)
    ExpertOutNorm,       // layers.N.feed_forward.expert_output_norm.scale [E, H] F32
    ExpertUp,            // layers.N.feed_forward.up_proj     MXFP4 [E, I, H/2]
    ExpertUpScale,       // layers.N.feed_forward.up_proj_scale   E8M0 [E, I, H/32]
    ExpertDown,          // layers.N.feed_forward.down_proj   MXFP4 [E, H, I/2]
    ExpertDownScale,     // layers.N.feed_forward.down_proj_scale E8M0 [E, H, I/32]
};

struct ParsedErgoTensor {
    ErgoTensorKind kind = ErgoTensorKind::Unknown;
    int layer = -1;
    int expert = -1;  // always -1: Ergo stores the whole expert set per layer
};

// Classifies an Ergo tensor name. An unreckognised name is Unknown and the
// converter treats it as a hard error (the checkpoint has no ballast).
ParsedErgoTensor classify_ergo_tensor(const std::string &name);

// True when `kind` is NVFP4-quantized by the converter.
bool ergo_tensor_is_nvfp4(ErgoTensorKind kind);

// True when `kind` is one of the four routed-expert payloads (which the
// converter re-reads in a second, expert-major pass).
bool ergo_tensor_is_routed_expert(ErgoTensorKind kind);

struct ErgoTopology {
    int num_layers = 0;
    int hidden_size = 0;
    int vocab_size = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int rotary_dim = 0;
    int dense_intermediate_size = 0;
    int moe_intermediate_size = 0;
    int shared_intermediate_size = 0;
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int global_attention_every_n_layers = 0;
    int local_attention_window = 0;
    int first_moe_layer = 0;
    double rms_norm_eps = 1e-12;
    double rope_theta = 1000000.0;
    double router_scaling_factor = 1.0;
    int eos_token_id = -1;
    int bos_token_id = -1;
    int pad_token_id = -1;
    // Every stop id the checkpoint declares (config eos=1 plus
    // generation_config's 248 <ctrl100>).
    std::vector<int> eos_ids;
    // Per-layer dispatch, derived from `num_dense_blocks` and
    // `global_attention_every_n_layers` (the checkpoint carries neither list).
    std::vector<std::string> mlp_types;  // "dense" | "sparse"
    std::vector<bool> full_attention;    // true = whole context, no RoPE

    int total_pinned_tensors = 0;
    int skipped_ballast_tensors = 0;
    VramProfile vram;        // conversion-time VRAM requirements (mandatory)
    std::string error_msg;   // non-empty when config/index is invalid
};

// Parses <input_dir>/config.json via simdjson. Token ids fall back to
// generation_config.json. On any structural problem the returned struct carries
// a non-empty error_msg.
ErgoTopology ParseErgoConfig(const std::string &input_dir);

// Frozen-geometry expectations a caller checks the parsed config against. A
// neutral POD so the converter and the loader share one definition.
struct ErgoPassportGeometry {
    int layers = 0;
    int hidden = 0;
    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int rotary_dim = 0;
    int vocab = 0;
    int dense_intermediate = 0;
    int moe_intermediate = 0;
    int shared_intermediate = 0;
    int num_experts = 0;
    int top_k = 0;
    int first_moe_layer = 0;
    int global_attention_every = 0;
    int local_window = 0;
    double rms_norm_eps = 0.0;
    double rope_theta = 0.0;
    double routed_scaling_factor = 0.0;
};

// The frozen passport as a geometry struct (one definition, used by both the
// converter and the loader).
ErgoPassportGeometry ErgoPassport();

// Converts an Ergo checkpoint directory (safetensors shards + config.json) into
// the <output_root> artifact layout (pinned/, router/, experts/,
// model.index.json, tokenizer arrows).
arrow::Status ConvertErgoModel(const std::string &input_dir,
                               const std::string &output_root);

}  // namespace lsxcommon::ergo

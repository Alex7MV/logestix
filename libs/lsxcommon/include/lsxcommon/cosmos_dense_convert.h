#pragma once

// NVIDIA Cosmos3-Edge (text tower) converter (Model Ingestion Protocol stage 1).
//
// The checkpoint is an omni-modal diffusers pipeline, not a causal LM, so this
// converter reads ONE subdirectory — `<ckpt>/transformer/` — and nothing else.
// The two towers inside it are split by TENSOR NAME, exactly as NVIDIA's own
// reference splits them:
//
//   understanding (TEXT, ingested):  input_layernorm, post_attention_layernorm,
//                                    self_attn.to_{q,k,v,out}, mlp.{up,down}_proj
//   generation (BALLAST):            add_{q,k,v}_proj, to_add_out, norm_added_*,
//                                    k_norm_und_for_gen, mlp_moe_gen.*,
//                                    *_layernorm_moe_gen, norm_moe_gen,
//                                    proj_in/out, time_embedder.*, action_*
//   plus                            `<ckpt>/vision_encoder/` and `<ckpt>/vae/`
//
// Ballast is COUNTED, never silently dropped: every stripped tensor increments
// one group counter that lands in model.index.json's "deferred" block. An
// unrecognised name inside `transformer/` is a hard error, because a name this
// classifier does not know is a tensor nobody has decided about.
//
// Artifact names differ from source names in two places, both deliberate:
//   * `self_attn.to_{q,k,v}` are FUSED into one `self_attn.qkv_proj.weight`
//     record (rows [q(2048) | k(1024) | v(1024)]), the layout the decode GEMV
//     reads in one pass — the same fusion dory and phi use;
//   * `self_attn.to_out` becomes `self_attn.o_proj.weight` (house name).
// Everything else keeps its checkpoint name.

#include <arrow/api.h>

#include <string>

#include "lsxcommon/codec_profile.h"
#include "lsxcommon/cosmos_dense_constants.h"
namespace lsxcommon {
namespace cosmos {

// Structural classification of one tensor name inside the checkpoint's
// `transformer/` shards.
enum class TensorKind {
    Unknown = 0,
    Embed,       // embed_tokens.weight
    LmHead,      // lm_head.weight
    FinalNorm,   // norm.weight
    InputNorm,   // layers.N.input_layernorm.weight
    PostNorm,    // layers.N.post_attention_layernorm.weight
    AttnQ,       // layers.N.self_attn.to_q.weight
    AttnK,       // layers.N.self_attn.to_k.weight
    AttnV,       // layers.N.self_attn.to_v.weight
    AttnO,       // layers.N.self_attn.to_out.weight
    MlpUp,       // layers.N.mlp.up_proj.weight
    MlpDown,     // layers.N.mlp.down_proj.weight
};

struct ParsedTensor {
    TensorKind kind = TensorKind::Unknown;
    int layer = -1;
};

// Classifies a tensor name as the checkpoint spells it (the only names this
// classifier ever sees: the source shards). Returns Unknown for anything not in
// the text pathway — callers must then ask ClassifyBallastGroup() before
// treating it as an error. The two artifact-side renames (fused `qkv_proj`,
// `to_out` -> `o_proj`) are the writer's business, not this classifier's.
ParsedTensor ClassifyCosmosTensor(const std::string &name);

// Groups a non-text tensor name into the ballast bucket it is counted under:
// "gen_pathway", "vision_encoder", "vae", "time_embedder", "action_head",
// "sound", "scheduler" — or "" when the name is not recognised at all.
std::string ClassifyBallastGroup(const std::string &name);

// True when a tensor of this kind is quantized by the nvfp4 profile. Under the
// bf16 profile nothing is quantized and this predicate is never consulted; it
// exists so the nvfp4 path cannot quietly quantize a norm.
bool CosmosTensorIsNvfp4(TensorKind kind);

// ── The residual plane (Model Ingestion Protocol stage 2) ─────────────────
//
// Where the second NVFP4 plane — the residual `w - dequant(base)`, decoded as one
// more GEMV with acc=true — is written. It lifts a projection from ~4 to ~8
// effective bits for 2x ITS bytes, and it exists because a 4-bit body is not
// enough for THIS checkpoint on Blackwell: measured 2026-11-29 on an RTX 5090,
// the 4-bit-only tree answered `, which, no,,-but` at the SelfCheck probe where
// the bf16 tree of the same source answered `The capital of France is Paris.`,
// with the stored planes reconstructing their source at relL2 0.0946 (the codec
// working correctly). See docs/model-reports/2026-11-29-Cosmos3-Edge.md §2.
//
// The placement is a MEASURED choice, not an inherited one: `kAttnAndMlp` is what
// this family ships, and the measurement that picked it is in the report.
enum class CosmosResidualPlacement {
    kNone = 0,      // 4-bit only: what a converter that forgets the option writes
    kAttn,          // qkv + o
    kMlp,           // up + down
    kAttnAndMlp,    // all four per-layer projections
};

// Canonical spelling, recorded in model.index.json's "residual" field and logged
// by the converter. "none" and "attn+mlp" are the two an artifact carries today.
const char *CosmosResidualPlacementName(CosmosResidualPlacement p);

// True when the placement puts a plane on this projection kind. Norms, edges and
// anything non-linear are never eligible, whatever the placement says.
bool CosmosResidualOn(CosmosResidualPlacement p, TensorKind kind);

struct CosmosConvertOptions {
    // Default `kNone` deliberately: a converter that forgets this produces a
    // tree that LOADS and fits the card, and loses only precision — which the
    // SelfCheck and parity gates report. The opposite default would write a
    // second copy of every projection nobody measured a need for.
    CosmosResidualPlacement residual_plane = CosmosResidualPlacement::kNone;

    // How many residual planes to stack, 0..kMaxResidualPlanes. Depth 1 is the
    // canonical `w - dequant(base)` (~8 effective bits); depth 2 continues the
    // same codec on the remaining error (~12 bits). The depth is a MEASURED
    // property of the checkpoint, not a preference: on Cosmos3-Edge depth 1
    // leaves the logit noise (std 0.19) above the probe's own margin (0.18), so
    // the shipped nvfp4 profile uses 2. A tree that declares 2 carries
    // `.res`/`.res2` per projection and the decode accumulates both.
    int residual_planes = 1;
};

// Deepest residual stack the loader and the forward pass implement. A depth the
// codec does not support is an error at conversion, not a silent truncation.
inline constexpr int kMaxResidualPlanes = 2;

// Record name of residual plane `depth` (1-based): `.res`, `.res2`, ... These
// suffixes are the ONLY thing that distinguishes the planes on disk, so they are
// spelled here and nowhere else.
std::string CosmosResidualRecordName(const std::string &base_name, int depth);

// Reads `<dir>/transformer/config.json`, validating that its geometry is
// self-consistent and (when the root config.json is present) that the two
// agree. A disagreement is an error naming both files: the root's
// `text_config` and the transformer's top-level fields must describe one model.
arrow::Status ReadCosmosSourceConfig(const std::string &checkpoint_root,
                                     CosmosTopology *out);

// Reads the artifact's `model.index.json` into `out`. The loader calls this
// BEFORE touching weights: the artifact, not the source checkpoint, is what a
// loaded model must match, and a topology that stays zero because nobody parsed
// the index is a decoding pass over uninitialised geometry.
arrow::Status LoadCosmosTopology(const std::string &index_path,
                                 CosmosTopology *out);

// Converts a Cosmos3-Edge checkpoint's text tower into the artifact layout under
// `output_root`:
//   <output_root>/pinned/global.arrow          embed, lm_head, final norm
//   <output_root>/pinned/layer_<N>.arrow       fused qkv, o, up, down, 2 norms
//   <output_root>/pinned/layer_<N>_nvfp4.arrow the same four projections, 4-bit
//   <output_root>/pinned/tokenizer_*.arrow     byte-level BPE, kind 9
//   <output_root>/model.index.json
//
// `profile` selects the WEIGHT ENCODING only: kBf16 writes the BF16 planes the
// checkpoint arrived as (the only profile a sm_87 board can execute),
// kDefault/kNvFp4 pack NVFP4 nibbles for a Blackwell host. Topology, index and
// tokenizer are written identically under either, so one loader serves both.
// `opts` carries the residual-plane placement, which the nvfp4 profile honours
// and the bf16 profile ignores (there is no 4-bit base to add a residual to).
arrow::Status ConvertCosmosModel(const std::string &input_path,
                                 const std::string &output_root,
                                 lsxcommon::CodecProfile profile,
                                 const CosmosConvertOptions &opts = {});

// Recomputes the conversion-time VRAM profile from the SOURCE inventory and
// rewrites the "vram" block of model.index.json under output_root.
arrow::Status RecomputeCosmosVram(const std::string &input_path,
                                  const std::string &output_root);

} // namespace cosmos
} // namespace lsxcommon

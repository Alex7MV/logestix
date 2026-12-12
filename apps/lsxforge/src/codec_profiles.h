#pragma once

// ── Codec profiles: what `lsxforge --codec-profile` selects ────────────────
//
// A profile is a named set of plane encodings plus the hardware class it
// targets. It is the unit invariant 4 multiplies: one source model, several
// artifacts, and lsxfabric picks whichever the current device executes natively.
//
// v1 ships no ballast in ANY profile (design §1.4): a plane the load path cannot
// reach is simply not written, so `used_codecs` has exactly one meaning — the
// codecs of the planes in this artifact.
//
//   nvfp4        NVFP4 weights, BF16/F32 rest        -> sm_120/121
//   bf16         BF16 weights, F32 norms/scales      -> every target
//   int8-w8a16   int8 weights + f32 per-channel      -> sm_86/87, sm_120
//
// `int8-w8a16` is produced by the phi, dory, cosmos and qwen-dense converters
// (int8 codes + one f32 scale per output row, `int8_quant.h`). A pipeline whose
// converter does not read a profile is refused by `ProfileRefusal` before any
// conversion work starts.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "lsxcommon/codec_profile.h"
#include "lsxstorage/artifact_writer.h"

#include "cli.h"

namespace lsxforge {

// The enum, its spellings and its parser are lsxcommon's
// (libs/lsxcommon/include/lsxcommon/codec_profile.h): a CONVERTER has to branch
// on them, and libs/ cannot include apps/. Forge keeps what it owns — the
// declared-plane table, the CLI, and ResolveCodecProfile below — and re-exports
// the vocabulary so the app's own code reads unchanged.
using lsxcommon::CodecProfile;
using lsxcommon::CodecProfileName;
using lsxcommon::ParseCodecProfile;

// Which conversion pipeline a profile is being applied to. Pipelines differ in
// the subtrees they write (experts, shared, ple), not in their codec rules.
enum class PipelineKind {
    kDense,    // phi, qwen dense, granite dense, ...
    kMoe,      // qwen/ornith/glm/nemotron/... expert families
    kZayaMoe,  // zaya: int8 routed experts use the neutral expert GEMV
};

// The profile an EMITTER should build for a given parse result.
//
// kDefault exists only to say "the flag was absent". A conversion must always
// produce an artifact.fb (design §0.2), and the flagless conversion historically
// produced the nvfp4 layout, so kDefault resolves to kNvFp4 — there is one
// profile language and no code path that publishes a tree with no declaration.
CodecProfile ResolveCodecProfile(CodecProfile p);

// The planes this profile intends to write for `layers` layers. Empty when the
// profile is not implemented for that pipeline yet, which is how an
// unimplemented profile is refused before any work happens rather than after.
//
// `fp8_passthrough` says the pipeline preserves SOURCE F8_E4M3 dense planes
// verbatim (a checkpoint already carrying FP8 MLA projections with their E8M0
// tile scales, which the family reads on the fly). DeepSeek-V4-Pro ships 42
// such tensors per six shards — its `attn.wq_a/wq_b/wkv/wo_a/wo_b` — and
// without this the nvfp4 declaration is 35 while the tree legitimately holds
// 51, so the promised-vs-actual cross-check fails a correct conversion.
std::vector<lsx::storage::PlaneDecl> DeclaredPlanes(CodecProfile p,
                                                   PipelineKind kind,
                                                   int layers,
                                                   bool fp8_passthrough = false);

// True when the selected pipeline's converter takes a codec profile at all.
// Exactly five families do (`ConvertPhiModel`, `ConvertDoryModel`,
// `ConvertCosmosModel`, `ConvertQwenModel`, `ConvertGraniteSwitchModel`); every
// other pipeline writes its historical NVFP4 layout and IGNORES the flag. That
// asymmetry is why a profile has to be refused for those pipelines before the
// conversion runs: the converter would not fail, it would write a tree that
// disagrees with its label.
bool PipelineConsumesProfile(Pipeline p);

// True when the pipeline's converter implements THIS profile. A pipeline can
// consume profiles and still implement only a subset of them: granite-switch
// writes nvfp4 and int8-w8a16 but has no bf16 artifact contract, so a bf16
// request is refused before any work rather than written and left unmetered.
bool PipelineImplementsProfile(Pipeline p, CodecProfile resolved);

// True when the pipeline preserves SOURCE F8_E4M3 dense planes verbatim instead
// of quantizing them: DeepSeek-V4-Pro / V4.1 carry FP8 MLA projections with
// their own E8M0 tile scales, and `Converter::Run` passes them through
// (`converter.cpp`, the `F8_E4M3 && !src_scale.empty()` branch). A profile that
// did not declare that would report fewer codecs than the tree holds and fail
// its own promised-vs-actual cross-check on a correct conversion.
bool PipelineKeepsFp8(Pipeline p);

// Empty when `profile` may be produced by `pipeline`; otherwise the reason to
// print before any work starts. `kDefault` resolves to nvfp4 first, so a
// flagless run is never refused.
std::string ProfileRefusal(Pipeline pipeline, CodecProfile profile);

// `Pipeline` -> the kind its declared-plane table is keyed by.
PipelineKind PipelineKindOf(Pipeline p);

// The CLI spelling of a pipeline ("qwen", "glm-flash", ...), so an operator's
// next command is derivable from a message that names it. Public because the
// preflight reports the resolved pipeline and must not grow a second switch.
const char *PipelineLabel(Pipeline p);

} // namespace lsxforge

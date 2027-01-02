// --codec-profile: parsing and the per-pipeline plane table.
//
// The declared-plane table is deliberately small and boring: it states what
// each profile WILL write, and the emitter then verifies that against what
// actually landed on disk. Keeping the declaration in one file makes the
// declared side of that comparison auditable at a glance.
#include "codec_profiles.h"

#include <absl/strings/str_format.h>

#include <array>

namespace lsxforge {

namespace {

// Bit values mirrored from lsxcommon::hw::PlaneCodec. The shell cannot take a
// dependency on the codec header without dragging CUDA in, and the values are an
// on-disk contract that tests/test_forge_codec_profile.cpp pins against the enum
// (every DeclaredPlanes bit it compares comes from hw::Mask(), so a drift here
// fails that test rather than silently mislabelling an artifact).
constexpr uint64_t kF32 = 1ull << 0;
constexpr uint64_t kBF16 = 1ull << 1;
constexpr uint64_t kI8Sym = 1ull << 3;
constexpr uint64_t kMxFp8 = 1ull << 4;
constexpr uint64_t kNvFp4 = 1ull << 5;

} // namespace

// The CLI spelling of the pipelines a refusal can name, so the operator's next
// command is derivable from the message. Public (not file-local) because the
// preflight reports the resolved pipeline and must not grow a second switch.
const char *PipelineLabel(Pipeline p)
{
    switch (p) {
    case Pipeline::kVersion: return "version";
    case Pipeline::kGenerate: return "generate";
    case Pipeline::kTokenizer: return "tokenizer";
    case Pipeline::kVramRecompute: return "vram-recompute";
    case Pipeline::kRepackShared: return "repack-shared";
    case Pipeline::kRepackRouted: return "repack-routed";
    case Pipeline::kDeepseekNvfp4: return "deepseek-nvfp4";
    case Pipeline::kDeepseekV41: return "deepseek-v41";
    case Pipeline::kDeepseekPro: return "deepseek-pro";
    case Pipeline::kGlm: return "glm";
    case Pipeline::kGlmLoop: return "glm-loop";
    case Pipeline::kGlmFlash: return "glm-flash";
    case Pipeline::kKimi: return "kimi";
    case Pipeline::kKimiK3: return "kimi-k3";
    case Pipeline::kKimiK31Pro: return "kimi-k3-1-pro";
    case Pipeline::kQwenDense: return "qwen";
    case Pipeline::kQwen35Moe: return "qwen35moe";
    case Pipeline::kQwen36Moe: return "qwen36moe";
    case Pipeline::kOrnith: return "ornith";
    case Pipeline::kQwen38FlashNext: return "qwen38flashnext";
    case Pipeline::kQwen4Moe: return "qwen4moe";
    case Pipeline::kGemma4: return "gemma4";
    case Pipeline::kGemma4Dense: return "gemma4-dense";
    case Pipeline::kNemotron: return "nemotron";
    case Pipeline::kNemotronCascade: return "nemotron-cascade";
    case Pipeline::kNemotronNvfp4: return "nemotron-nvfp4";
    case Pipeline::kNemotronUltra: return "nemotron-ultra";
    case Pipeline::kGigachat: return "gigachat";
    case Pipeline::kGigachat4: return "gigachat4";
    case Pipeline::kGigachat4_708B: return "gigachat4-708b";
    case Pipeline::kGigachatOmni: return "gigachat-omni";
    case Pipeline::kGranite: return "granite";
    case Pipeline::kGraniteSwitch: return "granite-switch";
    case Pipeline::kPhi: return "phi";
    case Pipeline::kNanbeige: return "nanbeige";
    case Pipeline::kDory: return "dory";
    case Pipeline::kCosmos: return "cosmos";
    case Pipeline::kNemotronDecision: return "nemotron-decision";
    case Pipeline::kMimo: return "mimo";
    case Pipeline::kAlice: return "alice";
    case Pipeline::kXing: return "xing";
    case Pipeline::kMistral: return "mistral";
    case Pipeline::kMistralLarge4: return "mistral-large4";
    case Pipeline::kMistralNano: return "mistral-nano";
    case Pipeline::kMistralFlash: return "mistral-flash";
    case Pipeline::kMinimax: return "minimax";
    case Pipeline::kMinimaxFlash: return "minimax-flash";
    case Pipeline::kHy: return "hy";
    case Pipeline::kHySimulMT: return "hy-simulmt";
    case Pipeline::kHy4Flash: return "hy4-flash";
    case Pipeline::kErgo: return "ergo";
    case Pipeline::kFlint: return "flint";
    case Pipeline::kMellum: return "mellum";
    case Pipeline::kZaya: return "zaya";
    case Pipeline::kZonos: return "zonos";
    case Pipeline::kLing: return "ling";
    case Pipeline::kLingFlash: return "ling-flash";
    case Pipeline::kBeam: return "beam";
    case Pipeline::kStep: return "step";
    case Pipeline::kInkling: return "inkling";
    case Pipeline::kInklingBase: return "inkling-base";
    case Pipeline::kInklingLoop: return "inkling-loop";
    case Pipeline::kInklingVarloop: return "inkling-varloop";
    case Pipeline::kNeutrino: return "neutrino";
    case Pipeline::kNibbling: return "nibbling";
    case Pipeline::kMuse: return "muse";
    case Pipeline::kGeneric: return "generic";
    case Pipeline::kError: break;
    }
    return "this";
}

PipelineKind PipelineKindOf(Pipeline p)
{
    // Everything with an experts subtree. A dense family that grows one has to
    // be added here — the consequence of forgetting is that the declared-plane
    // cross-check loses the routed-expert plane, which the emitter would then
    // report as "the tree holds more than the profile declares".
    switch (p) {
    case Pipeline::kDeepseekNvfp4:
    case Pipeline::kDeepseekV41:
    case Pipeline::kDeepseekPro:
    case Pipeline::kGlm:
    case Pipeline::kGlmLoop:
    case Pipeline::kGlmFlash:
    case Pipeline::kKimi:
    case Pipeline::kKimiK3:
    case Pipeline::kKimiK31Pro:
    case Pipeline::kQwen35Moe:
    case Pipeline::kQwen36Moe:
    case Pipeline::kOrnith:
    case Pipeline::kQwen38FlashNext:
    case Pipeline::kQwen4Moe:
    case Pipeline::kGemma4:
    case Pipeline::kNemotron:
    case Pipeline::kNemotronCascade:
    case Pipeline::kNemotronNvfp4:
    case Pipeline::kNemotronUltra:
    case Pipeline::kGigachat:
    case Pipeline::kGigachat4:
    case Pipeline::kGigachat4_708B:
    case Pipeline::kGigachatOmni:
    case Pipeline::kMimo:
    case Pipeline::kAlice:
    case Pipeline::kXing:
    case Pipeline::kMistral:
    case Pipeline::kMistralLarge4:
    case Pipeline::kMistralNano:
    case Pipeline::kMistralFlash:
    case Pipeline::kMinimax:
    case Pipeline::kMinimaxFlash:
    case Pipeline::kHy:
    case Pipeline::kHySimulMT:
    case Pipeline::kHy4Flash:
    case Pipeline::kErgo:
    case Pipeline::kFlint:
    case Pipeline::kMellum:
    case Pipeline::kLing:
    case Pipeline::kLingFlash:
    case Pipeline::kBeam:
    case Pipeline::kStep:
    case Pipeline::kInkling:
    case Pipeline::kInklingBase:
    case Pipeline::kInklingLoop:
    case Pipeline::kInklingVarloop:
    case Pipeline::kNeutrino:
    case Pipeline::kNibbling:
    case Pipeline::kZaya:
    case Pipeline::kZonos:
        return PipelineKind::kZayaMoe;
    default:
        return PipelineKind::kDense;
    }
}

bool PipelineConsumesProfile(Pipeline p)
{
    // Exactly the converters whose signature takes a `lsxcommon::CodecProfile`.
    // A family that starts honouring the flag adds itself here in the same commit
    // that teaches its converter — the two must never disagree.
    switch (p) {
    case Pipeline::kPhi:
    case Pipeline::kNanbeige:
    case Pipeline::kDory:
    case Pipeline::kCosmos:
    case Pipeline::kNemotronDecision:
    case Pipeline::kQwenDense:
    case Pipeline::kGraniteSwitch:
    case Pipeline::kGemma4Dense:
    case Pipeline::kZaya:
    case Pipeline::kZonos:
    // qwen4-35b-a3b: nvfp4 (the sm_120 artifact) and int8-w8a16 (the only
    // profile GA10x executes). Its kind is kZayaMoe because the int8 routed
    // experts run through the same neutral expert GEMV.
    case Pipeline::kQwen4Moe:
    // inkling-2-mini: the mixed NVFP4/MXFP8 tree is the sm_120 artifact and
    // int8-w8a16 is the profile GA10x executes. Its kind is kZayaMoe because
    // its int8 routed experts run through the neutral expert GEMV.
    case Pipeline::kInklingLoop:
        return true;
    case Pipeline::kNeutrino:
        return true;
    default:
        return false;
    }
}

bool PipelineImplementsProfile(Pipeline p, CodecProfile resolved)
{
    // nanbeige4.3-3b ships a single int8-w8a16 artifact contract (GA10x).
    if (p == Pipeline::kNanbeige)
        return resolved == CodecProfile::kInt8W8A16;
    if (p == Pipeline::kNeutrino)
        return resolved == CodecProfile::kInt8W8A16;
    if (p == Pipeline::kZaya)
        return resolved == CodecProfile::kNvFp4 ||
               resolved == CodecProfile::kInt8W8A16;
    if (p == Pipeline::kZonos)
        return resolved == CodecProfile::kNvFp4;
    // One family implements a strict subset. granite-switch learned
    // `int8-w8a16` (the densest encoding GA10x executes, i.e. the only one an
    // Orin NX's unified pool can hold this checkpoint in) and keeps its
    // historical nvfp4 layout, but it has no bf16 artifact contract: a bf16 tree
    // of this checkpoint is ~17 GB, larger than the 10.55 GiB allocatable pool of
    // the board that profile exists for, so writing one would publish an artifact
    // nobody can gate.
    // The Nemotron decision model ships an nvfp4 tree and learns `int8-w8a16`
    // (I8 weights with one F32 scale per row) as its second storage profile.
    // `bf16` is refused here: a bf16 tree of this checkpoint is not a product
    // this converter measures, and refusing before any work starts keeps the
    // emitter from writing a mislabelled tree.
    if (p == Pipeline::kNemotronDecision)
        return resolved == CodecProfile::kDefault ||
               resolved == CodecProfile::kNvFp4 ||
               resolved == CodecProfile::kInt8W8A16;
    if (p == Pipeline::kGraniteSwitch) return resolved != CodecProfile::kBf16;
    // gemma-4 dense is the same shape, for the same measured reason: it ships
    // nvfp4 (the sm_120 artifact) and learns `int8-w8a16` (the only profile
    // GA10x executes), and a bf16 tree of its smallest member is 14.89 GiB of
    // text weights against that same 10.55 GiB pool. Refusing it HERE is what
    // keeps `--codec-profile bf16` from reaching a converter that would
    // otherwise write an nvfp4 tree under a bf16 flag.
    if (p == Pipeline::kGemma4Dense) return resolved != CodecProfile::kBf16;
    // qwen4-35b-a3b is the same shape: nvfp4 (the sm_120 artifact) and
    // int8-w8a16 (the only profile GA10x executes). A bf16 tree of this
    // checkpoint is ~106 GB of weights — larger than any host pool this profile
    // targets — so writing one would publish an artifact nobody can gate.
    if (p == Pipeline::kQwen4Moe) return resolved != CodecProfile::kBf16;
    // inkling-2-mini: nvfp4 (the mixed NVFP4/MXFP8 sm_120 artifact) and
    // int8-w8a16 (the only profile GA10x executes). A bf16 tree of the 18 GiB
    // source is not a product this converter measures.
    if (p == Pipeline::kInklingLoop) return resolved != CodecProfile::kBf16;
    return true;
}

bool PipelineKeepsFp8(Pipeline p)
{
    switch (p) {
    case Pipeline::kDeepseekPro:
    case Pipeline::kDeepseekV41:
        return true;
    default:
        return false;
    }
}

std::string ProfileRefusal(Pipeline pipeline, CodecProfile profile)
{
    const CodecProfile resolved = ResolveCodecProfile(profile);
    if (pipeline == Pipeline::kNanbeige && resolved != CodecProfile::kInt8W8A16) {
        return absl::StrFormat(
            "--codec-profile %s is not implemented for the nanbeige pipeline: "
            "it writes int8-w8a16 only (the profile GA10x executes); nothing "
            "was converted",
            CodecProfileName(resolved));
    }
    if (pipeline == Pipeline::kNeutrino && resolved != CodecProfile::kInt8W8A16) {
        return absl::StrFormat(
            "--codec-profile %s is not implemented for the neutrino pipeline: "
            "it writes int8-w8a16 only (the profile GA10x executes); nothing "
            "was converted",
            CodecProfileName(resolved));
    }
    // Every converter in this tree writes the NVFP4 layout unless it was taught
    // otherwise, so asking for it is never a lie about what will land on disk —
    // including a flagless run (kDefault resolves here).
    if (resolved == CodecProfile::kNvFp4) return std::string();
    if (!PipelineConsumesProfile(pipeline)) {
        return absl::StrFormat(
            "--codec-profile %s is not implemented for the %s pipeline: its "
            "converter writes the historical nvfp4 layout and does not read a "
            "codec profile; nothing was converted",
            CodecProfileName(resolved), PipelineLabel(pipeline));
    }
    if (!PipelineImplementsProfile(pipeline, resolved)) {
        return absl::StrFormat(
            "--codec-profile %s is not implemented for the %s pipeline: it "
            "writes nvfp4 and int8-w8a16, and a %s tree of this family is not a "
            "product this converter can measure; nothing was converted",
            CodecProfileName(resolved), PipelineLabel(pipeline),
            CodecProfileName(resolved));
    }
    if (DeclaredPlanes(resolved, PipelineKindOf(pipeline), 1).empty()) {
        return absl::StrFormat(
            "--codec-profile %s is not implemented for the %s pipeline; nothing "
            "was converted",
            CodecProfileName(resolved), PipelineLabel(pipeline));
    }
    return std::string();
}

CodecProfile ResolveCodecProfile(CodecProfile p)
{
    // One profile language. `kDefault` is "the flag was not passed", and the
    // layout a flagless conversion produces has always been nvfp4; resolving it
    // here is what lets the emitter run on EVERY conversion instead of being
    // skipped for the one flag value most runbooks pass.
    return p == CodecProfile::kDefault ? CodecProfile::kNvFp4 : p;
}

std::vector<lsx::storage::PlaneDecl> DeclaredPlanes(CodecProfile p,
                                                   PipelineKind kind,
                                                   int layers,
                                                   bool fp8_passthrough)
{
    using lsx::storage::PlaneDecl;
    if (layers <= 0) return {};

    switch (p) {
    case CodecProfile::kDefault:
    case CodecProfile::kNvFp4: {
        // Quantized linears as NVFP4 nibbles, everything else BF16/F32.
        std::vector<PlaneDecl> planes;
        planes.push_back({"dense.mlp.nvfp4", kNvFp4, "pinned/nvfp4.planes", 0});
        planes.push_back({"dense.residual", kBF16, "pinned/bf16.planes", 0});
        planes.push_back({"norm", kF32, "pinned/f32.planes", 0});
        if (fp8_passthrough)
            planes.push_back({"dense.fp8", kMxFp8, "pinned/fp8.planes", 0});
        if (kind == PipelineKind::kMoe ||
            kind == PipelineKind::kZayaMoe)
            planes.push_back({"expert.routed", kNvFp4, "experts", 0});
        return planes;
    }
    case CodecProfile::kBf16: {
        std::vector<PlaneDecl> planes;
        planes.push_back({"dense.mlp", kBF16, "pinned/bf16.planes", 0});
        planes.push_back({"norm", kF32, "pinned/f32.planes", 0});
        if (kind == PipelineKind::kMoe ||
            kind == PipelineKind::kZayaMoe)
            planes.push_back({"expert.routed", kBF16, "experts", 0});
        return planes;
    }
    case CodecProfile::kInt8W8A16: {
        // Per-channel INT8 weights + F32 scale companions, activations and
        // everything else BF16/F32 (design §2.6). Dense families use this
        // as-is. The one MoE member with an int8 expert execution path is
        // ZAYA (kZayaMoe); every other MoE pipeline declares nothing and the
        // CLI refuses it before any work starts.
        if (kind == PipelineKind::kMoe) return {};
        std::vector<PlaneDecl> planes;
        planes.push_back({"dense.mlp.int8", kI8Sym, "pinned/i8.planes", 0});
        planes.push_back({"dense.residual", kBF16, "pinned/bf16.planes", 0});
        planes.push_back({"norm", kF32, "pinned/f32.planes", 0});
        if (kind == PipelineKind::kZayaMoe)
            planes.push_back({"expert.routed", kI8Sym, "experts", 0});
        return planes;
    }
    }
    return {};
}

} // namespace lsxforge

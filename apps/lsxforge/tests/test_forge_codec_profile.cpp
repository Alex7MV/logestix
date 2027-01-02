// --codec-profile parsing and the declared-plane table (host-only).
//
// The declared planes are one half of the contract the emitter verifies: a
// profile that declares a plane the converter did not write fails the
// conversion, and a profile that declares nothing is refused before any work
// starts.
#include <catch2/catch_test_macros.hpp>

#include "codec_profiles.h"
#include "cli.h"
#include "lsxcommon/hardware_target.h"

#include <algorithm>
#include <string>

using namespace lsxforge;
using lsx::storage::PlaneDecl;
using namespace lsxcommon::hw;

namespace {

bool AnyCodec(const std::vector<PlaneDecl> &v, uint64_t bit)
{
    return std::any_of(v.begin(), v.end(),
                       [bit](const PlaneDecl &p) { return p.codec_bit == bit; });
}

bool HasExpertsPlane(const std::vector<PlaneDecl> &v)
{
    return std::any_of(v.begin(), v.end(), [](const PlaneDecl &p) {
        return p.path.rfind("experts", 0) == 0;
    });
}

} // namespace

TEST_CASE("the default profile is the nvfp4 profile, not a no-op profile", "[forge_profile]") {
    // `kDefault` is what a flagless `lsxforge --phi --input <src>` carries. It
    // used to short-circuit the emitter, so that run exited 0 and published a
    // tree with no artifact.fb — a tree lsxforge --verify rejects and BeginLoad
    // refuses forever. There is one profile language now, and it is nvfp4.
    CHECK(ResolveCodecProfile(CodecProfile::kDefault) == CodecProfile::kNvFp4);
    CHECK(std::string(CodecProfileName(ResolveCodecProfile(CodecProfile::kDefault))) ==
          "nvfp4");
}

TEST_CASE("the default profile declares the same planes as nvfp4", "[forge_profile]") {
    const auto mask_of = [](CodecProfile p, PipelineKind k) {
        uint64_t m = 0;
        for (const auto &plane : DeclaredPlanes(p, k, 4)) m |= plane.codec_bit;
        return m;
    };
    CHECK(mask_of(CodecProfile::kDefault, PipelineKind::kDense) ==
          mask_of(CodecProfile::kNvFp4, PipelineKind::kDense));
    CHECK(mask_of(CodecProfile::kDefault, PipelineKind::kMoe) ==
          mask_of(CodecProfile::kNvFp4, PipelineKind::kMoe));
}

TEST_CASE("unknown codec profile is rejected", "[forge_profile]") {
    CodecProfile p{};
    CHECK_FALSE(ParseCodecProfile("fp8", &p));
    CHECK_FALSE(ParseCodecProfile("", &p));      // empty means default, not a name
    CHECK_FALSE(ParseCodecProfile("BF16", &p));  // names are lowercase
    CHECK_FALSE(ParseCodecProfile("bf16", nullptr));
}

TEST_CASE("the canonical profile names parse", "[forge_profile]") {
    CodecProfile p{};
    REQUIRE(ParseCodecProfile("bf16", &p));
    CHECK(p == CodecProfile::kBf16);
    REQUIRE(ParseCodecProfile("nvfp4", &p));
    CHECK(p == CodecProfile::kNvFp4);
    REQUIRE(ParseCodecProfile("int8-w8a16", &p));
    CHECK(p == CodecProfile::kInt8W8A16);
}

TEST_CASE("the nvfp4 profile declares nvfp4 planes, the bf16 one does not",
          "[forge_profile]") {
    const auto nv = DeclaredPlanes(CodecProfile::kNvFp4, PipelineKind::kDense, 40);
    const auto bf = DeclaredPlanes(CodecProfile::kBf16, PipelineKind::kDense, 40);

    CHECK(AnyCodec(nv, static_cast<uint64_t>(PlaneCodec::kNvFp4)));
    CHECK(AnyCodec(bf, static_cast<uint64_t>(PlaneCodec::kBF16)));
    CHECK_FALSE(AnyCodec(bf, static_cast<uint64_t>(PlaneCodec::kNvFp4)));
}

TEST_CASE("int8-w8a16 declares I8 weights plus BF16/F32 companions",
          "[forge_profile]") {
    const auto dense =
        DeclaredPlanes(CodecProfile::kInt8W8A16, PipelineKind::kDense, 40);
    REQUIRE_FALSE(dense.empty());
    CHECK(AnyCodec(dense, Mask(PlaneCodec::kI8Sym)));
    CHECK(AnyCodec(dense, Mask(PlaneCodec::kBF16)));
    CHECK(AnyCodec(dense, Mask(PlaneCodec::kF32)));
    CHECK_FALSE(AnyCodec(dense, Mask(PlaneCodec::kNvFp4)));
    // Generic MoE pipelines still have no int8 expert path, so they must be
    // refused before work starts. ZAYA is the one family with the neutral
    // int8 expert GEMV, and its declaration also carries the expert plane.
    CHECK(DeclaredPlanes(CodecProfile::kInt8W8A16, PipelineKind::kMoe, 40)
              .empty());
    const auto zaya =
        DeclaredPlanes(CodecProfile::kInt8W8A16, PipelineKind::kZayaMoe, 40);
    REQUIRE_FALSE(zaya.empty());
    CHECK(AnyCodec(zaya, Mask(PlaneCodec::kI8Sym)));
    CHECK(AnyCodec(zaya, Mask(PlaneCodec::kBF16)));
    CHECK(AnyCodec(zaya, Mask(PlaneCodec::kF32)));
    CHECK_FALSE(AnyCodec(zaya, Mask(PlaneCodec::kNvFp4)));
    bool has_int8_experts = false;
    for (const auto &p : zaya)
        if (p.role == "expert.routed" &&
            p.codec_bit == Mask(PlaneCodec::kI8Sym))
            has_int8_experts = true;
    CHECK(has_int8_experts);
}

TEST_CASE("zaya consumes nvfp4 and int8 and refuses bf16", "[forge_profile]") {
    CHECK(PipelineKindOf(Pipeline::kZaya) == PipelineKind::kZayaMoe);
    CHECK(PipelineConsumesProfile(Pipeline::kZaya));
    CHECK(ProfileRefusal(Pipeline::kZaya, CodecProfile::kInt8W8A16).empty());
    CHECK_FALSE(
        ProfileRefusal(Pipeline::kZaya, CodecProfile::kBf16).empty());
    CHECK_FALSE(ProfileRefusal(Pipeline::kQwen35Moe,
                               CodecProfile::kInt8W8A16)
                    .empty());
}

TEST_CASE("neutrino consumes int8 only and refuses nvfp4/bf16/default",
          "[forge_profile]") {
    CHECK(PipelineKindOf(Pipeline::kNeutrino) == PipelineKind::kZayaMoe);
    CHECK(PipelineConsumesProfile(Pipeline::kNeutrino));
    CHECK(ProfileRefusal(Pipeline::kNeutrino, CodecProfile::kInt8W8A16).empty());
    CHECK_FALSE(ProfileRefusal(Pipeline::kNeutrino, CodecProfile::kNvFp4).empty());
    CHECK_FALSE(ProfileRefusal(Pipeline::kNeutrino, CodecProfile::kBf16).empty());
    CHECK_FALSE(ProfileRefusal(Pipeline::kNeutrino, CodecProfile::kDefault).empty());
}

TEST_CASE("no profile declares a ballast plane, for any pipeline",
          "[forge_profile]") {
    // v1 ships no ballast: a plane the load path cannot reach is not written by
    // ANY profile, so `used_codecs` needs no stored-vs-executed distinction.
    for (auto p : {CodecProfile::kDefault, CodecProfile::kNvFp4,
                   CodecProfile::kBf16, CodecProfile::kInt8W8A16}) {
        for (auto k : {PipelineKind::kDense, PipelineKind::kMoe}) {
            for (const auto &plane : DeclaredPlanes(p, k, 40)) {
                INFO(CodecProfileName(p) << " " << plane.path);
                CHECK(plane.path.rfind("mtp", 0) != 0);
            }
        }
    }
}

TEST_CASE("the profile table's codec bits match the enum", "[forge_profile]") {
    const auto nv = DeclaredPlanes(CodecProfile::kNvFp4, PipelineKind::kMoe, 40);
    CHECK(AnyCodec(nv, Mask(PlaneCodec::kNvFp4)));
    CHECK(AnyCodec(nv, Mask(PlaneCodec::kBF16)));
    CHECK(AnyCodec(nv, Mask(PlaneCodec::kF32)));
    const auto bf = DeclaredPlanes(CodecProfile::kBf16, PipelineKind::kMoe, 40);
    CHECK(AnyCodec(bf, Mask(PlaneCodec::kBF16)));
    CHECK(AnyCodec(bf, Mask(PlaneCodec::kF32)));
}

TEST_CASE("a moe profile declares the routed-expert plane and a dense one does not",
          "[forge_profile]") {
    const auto moe = DeclaredPlanes(CodecProfile::kBf16, PipelineKind::kMoe, 40);
    const auto dense = DeclaredPlanes(CodecProfile::kBf16, PipelineKind::kDense, 40);
    CHECK(AnyCodec(moe, Mask(PlaneCodec::kBF16)));
    CHECK(HasExpertsPlane(moe));
    CHECK_FALSE(HasExpertsPlane(dense));
}

TEST_CASE("zero layers declares nothing", "[forge_profile]") {
    CHECK(DeclaredPlanes(CodecProfile::kBf16, PipelineKind::kDense, 0).empty());
    CHECK(DeclaredPlanes(CodecProfile::kBf16, PipelineKind::kDense, -1).empty());
}

TEST_CASE("an unimplementable profile is refused for the pipeline that cannot write it",
          "[forge_profile]") {
    // The audit finding: the CLI asked DeclaredPlanes(..., kDense, ...) for every
    // pipeline, so a MoE model + int8-w8a16 passed the early guard and only failed
    // at the emitter — after the whole NVFP4 tree had been written.
    CHECK_FALSE(ProfileRefusal(Pipeline::kQwen35Moe,
                               CodecProfile::kInt8W8A16).empty());
    // Same class of hole for bf16: the MoE converters do not take a profile at
    // all, so they would silently write NVFP4 under a bf16 label.
    CHECK_FALSE(ProfileRefusal(Pipeline::kQwen35Moe, CodecProfile::kBf16).empty());
    // The historical layout every converter writes is always acceptable.
    CHECK(ProfileRefusal(Pipeline::kQwen35Moe, CodecProfile::kNvFp4).empty());
    CHECK(ProfileRefusal(Pipeline::kQwen35Moe, CodecProfile::kDefault).empty());
    CHECK(ProfileRefusal(Pipeline::kGeneric, CodecProfile::kDefault).empty());

    // The four profile-aware pipelines still accept every implemented profile.
    for (auto p : {Pipeline::kPhi, Pipeline::kDory, Pipeline::kCosmos,
                   Pipeline::kQwenDense}) {
        for (auto c : {CodecProfile::kDefault, CodecProfile::kNvFp4,
                       CodecProfile::kBf16, CodecProfile::kInt8W8A16}) {
            INFO("pipeline " << static_cast<int>(p) << " profile "
                             << CodecProfileName(c));
            CHECK(ProfileRefusal(p, c).empty());
        }
    }
}

TEST_CASE("the refusal names the profile and the pipeline", "[forge_profile]") {
    const std::string why =
        ProfileRefusal(Pipeline::kQwen35Moe, CodecProfile::kInt8W8A16);
    CHECK(why.find("int8-w8a16") != std::string::npos);
    CHECK(why.find("qwen35moe") != std::string::npos);
}

TEST_CASE("only the converters that take a profile consume one",
          "[forge_profile]") {
    for (auto p : {Pipeline::kPhi, Pipeline::kDory, Pipeline::kCosmos,
                   Pipeline::kQwenDense, Pipeline::kGraniteSwitch})
        CHECK(PipelineConsumesProfile(p));
    for (auto p : {Pipeline::kQwen35Moe, Pipeline::kQwen36Moe, Pipeline::kGlm,
                   Pipeline::kKimi, Pipeline::kNemotron, Pipeline::kGeneric,
                   Pipeline::kGranite, Pipeline::kMuse})
        CHECK_FALSE(PipelineConsumesProfile(p));
}

TEST_CASE("nanbeige consumes --codec-profile and implements int8-w8a16 only",
          "[forge_profile]") {
    CHECK(PipelineKindOf(Pipeline::kNanbeige) == PipelineKind::kDense);
    CHECK(PipelineConsumesProfile(Pipeline::kNanbeige));
    CHECK(PipelineImplementsProfile(Pipeline::kNanbeige,
                                    CodecProfile::kInt8W8A16));
    CHECK_FALSE(PipelineImplementsProfile(Pipeline::kNanbeige,
                                          CodecProfile::kNvFp4));
    CHECK_FALSE(PipelineImplementsProfile(Pipeline::kNanbeige,
                                          CodecProfile::kBf16));
    CHECK(ProfileRefusal(Pipeline::kNanbeige,
                         CodecProfile::kInt8W8A16).empty());
    // A flagless run resolves to nvfp4, which this family does not write.
    CHECK_FALSE(ProfileRefusal(Pipeline::kNanbeige,
                               CodecProfile::kDefault).empty());
    CHECK_FALSE(ProfileRefusal(Pipeline::kNanbeige,
                               CodecProfile::kNvFp4).empty());
    CHECK_FALSE(ProfileRefusal(Pipeline::kNanbeige,
                               CodecProfile::kBf16).empty());
    CHECK(std::string(PipelineLabel(Pipeline::kNanbeige)) == "nanbeige");
}

TEST_CASE("granite-switch accepts int8-w8a16 and refuses a bf16 tree it cannot measure",
          "[forge_profile]") {
    // The family's converter learns the `int8-w8a16` encoding (per-channel INT8
    // codes + f32 scale per row), which is the densest thing GA10x executes, so
    // an Orin NX can run this checkpoint at all. Every other profile it already
    // wrote stays accepted.
    CHECK(ProfileRefusal(Pipeline::kGraniteSwitch, CodecProfile::kInt8W8A16).empty());
    CHECK(ProfileRefusal(Pipeline::kGraniteSwitch, CodecProfile::kNvFp4).empty());
    CHECK(ProfileRefusal(Pipeline::kGraniteSwitch, CodecProfile::kDefault).empty());

    // `bf16` is the one profile the family does NOT implement, and the refusal
    // must happen HERE — before a byte is read — rather than in the converter
    // after the tree was half written. It is also not a silent capability gap: a
    // bf16 tree of this checkpoint is ~17 GB, more than the 10.55 GiB pool of the
    // board the profile ships for, so writing one would publish an artifact
    // nobody can gate.
    const std::string why =
        ProfileRefusal(Pipeline::kGraniteSwitch, CodecProfile::kBf16);
    CHECK_FALSE(why.empty());
    CHECK(why.find("bf16") != std::string::npos);
    CHECK(why.find("granite-switch") != std::string::npos);
}

TEST_CASE("gemma4-dense consumes --codec-profile and implements both encodings "
          "it can produce",
          "[forge_profile]") {
    // The row is DUAL-PROFILE: `nvfp4` stays a product (that is the artifact
    // measured on the sm_120 workstation) and `int8-w8a16` joins it (the only
    // profile GA10x executes, i.e. the only one an Orin NX can run). The
    // pipeline must accept both; a converter taught int8 by REPLACING nvfp4 is
    // the regression this pins.
    CHECK(PipelineConsumesProfile(Pipeline::kGemma4Dense));
    CHECK(PipelineImplementsProfile(Pipeline::kGemma4Dense,
                                    CodecProfile::kNvFp4));
    CHECK(PipelineImplementsProfile(Pipeline::kGemma4Dense,
                                    CodecProfile::kInt8W8A16));
    CHECK(ProfileRefusal(Pipeline::kGemma4Dense, CodecProfile::kNvFp4).empty());
    CHECK(ProfileRefusal(Pipeline::kGemma4Dense, CodecProfile::kDefault).empty());
    CHECK(ProfileRefusal(Pipeline::kGemma4Dense,
                         CodecProfile::kInt8W8A16).empty());

    // `bf16` is the one the family does not implement, and the refusal has to
    // happen here — before a byte is read — instead of in a converter that would
    // otherwise write an NVFP4 tree under a bf16 flag. It is not a capability
    // gap either: the smallest dense Gemma-4 member is 14.89 GiB of BF16 text
    // weights against a measured 10.55 GiB allocatable pool on the only board
    // that needs a non-nvfp4 profile, and neither store holds one.
    const std::string why =
        ProfileRefusal(Pipeline::kGemma4Dense, CodecProfile::kBf16);
    CHECK_FALSE(why.empty());
    CHECK(why.find("gemma4-dense") != std::string::npos);
    CHECK(why.find("int8-w8a16") != std::string::npos);
}

// The FP8-passthrough families. DeepSeek-V4-Pro ships its MLA projections as
// F8_E4M3 with their own E8M0 tile scales and the converter preserves them
// verbatim, so the nvfp4 profile must DECLARE that plane. Measured on the real
// conversion: undeclared it promised 35 (f32,bf16,nvfp4) while the tree held 51
// (+mxfp8) and the promised-vs-actual cross-check failed a correct 838 GB run.
TEST_CASE("a family that keeps source FP8 declares the fp8 plane",
          "[forge_profile]") {
    uint64_t without = 0, with = 0;
    for (const auto &p : DeclaredPlanes(CodecProfile::kNvFp4, PipelineKind::kMoe,
                                       1, /*fp8_passthrough=*/false))
        without |= p.codec_bit;
    for (const auto &p : DeclaredPlanes(CodecProfile::kNvFp4, PipelineKind::kMoe,
                                       1, /*fp8_passthrough=*/true))
        with |= p.codec_bit;

    constexpr uint64_t kMxFp8 = 1ull << 4;
    CHECK((without & kMxFp8) == 0);
    CHECK((with & kMxFp8) != 0);
    // The extra bit is exactly the difference: nothing else moves.
    CHECK(with == (without | kMxFp8));
}

TEST_CASE("only the deepseek families are declared as FP8-preserving",
          "[forge_profile]") {
    CHECK(PipelineKeepsFp8(Pipeline::kDeepseekPro));
    CHECK(PipelineKeepsFp8(Pipeline::kDeepseekV41));
    // Nemotron Ultra is a BF16 checkpoint and its experts are NVFP4 on disk;
    // declaring FP8 for it would be the opposite lie (promising a codec the
    // tree does not hold), so the default must stay false here.
    for (auto p : {Pipeline::kNemotron, Pipeline::kNemotronUltra,
                   Pipeline::kQwen35Moe, Pipeline::kPhi, Pipeline::kDory,
                   Pipeline::kCosmos, Pipeline::kGeneric})
        CHECK_FALSE(PipelineKeepsFp8(p));
}

TEST_CASE("forge codec profile: every pipeline has a distinct CLI label",
          "[forge][codec]")
{
    // The label is what an operator's error message names and what the next
    // command is derived from, so a pipeline that reuses a sibling's label sends
    // them to the wrong converter.
    CHECK(std::string(lsxforge::PipelineLabel(
              lsxforge::Pipeline::kGigachatOmni)) == "gigachat-omni");
    CHECK(std::string(lsxforge::PipelineLabel(
              lsxforge::Pipeline::kGigachat)) == "gigachat");
    // The omni row is nvfp4 only: its converter writes the historical NVFP4
    // layout and reads no profile, so any other profile must be refused before
    // a byte is read.
    CHECK(lsxforge::ProfileRefusal(lsxforge::Pipeline::kGigachatOmni,
                                   lsxforge::CodecProfile::kNvFp4)
              .empty());
    CHECK_FALSE(lsxforge::ProfileRefusal(lsxforge::Pipeline::kGigachatOmni,
                                         lsxforge::CodecProfile::kBf16)
                    .empty());
}

TEST_CASE("forge codec profile: nemotron-decision accepts nvfp4 and int8-w8a16 only",
          "[forge][codec]")
{
    // The decision model ships an nvfp4 tree and learns `int8-w8a16` as the
    // second storage profile; bf16 is not a product this family measures.
    CHECK(PipelineConsumesProfile(Pipeline::kNemotronDecision));
    CHECK(PipelineImplementsProfile(Pipeline::kNemotronDecision,
                                    CodecProfile::kDefault));
    CHECK(PipelineImplementsProfile(Pipeline::kNemotronDecision,
                                    CodecProfile::kNvFp4));
    CHECK(PipelineImplementsProfile(Pipeline::kNemotronDecision,
                                    CodecProfile::kInt8W8A16));
    CHECK_FALSE(PipelineImplementsProfile(Pipeline::kNemotronDecision,
                                          CodecProfile::kBf16));
    CHECK(ProfileRefusal(Pipeline::kNemotronDecision,
                         CodecProfile::kDefault).empty());
    CHECK(ProfileRefusal(Pipeline::kNemotronDecision,
                         CodecProfile::kNvFp4).empty());
    CHECK(ProfileRefusal(Pipeline::kNemotronDecision,
                         CodecProfile::kInt8W8A16).empty());
    const std::string why =
        ProfileRefusal(Pipeline::kNemotronDecision, CodecProfile::kBf16);
    CHECK_FALSE(why.empty());
    CHECK(why.find("nemotron-decision") != std::string::npos);
    CHECK(why.find("int8-w8a16") != std::string::npos);
}

TEST_CASE("forge codec profile: qwen4moe accepts nvfp4 and int8-w8a16 only",
          "[forge][codec]")
{
    // qwen4-35b-a3b is the second family whose int8 routed experts run through
    // the neutral expert GEMV, so its kind is kZayaMoe — not kMoe, which is the
    // kind that refuses int8 for every other MoE family and must keep doing so.
    CHECK(PipelineKindOf(Pipeline::kQwen4Moe) == PipelineKind::kZayaMoe);
    CHECK(ProfileRefusal(Pipeline::kQwen4Moe, CodecProfile::kDefault).empty());
    CHECK(ProfileRefusal(Pipeline::kQwen4Moe, CodecProfile::kNvFp4).empty());
    CHECK(ProfileRefusal(Pipeline::kQwen4Moe, CodecProfile::kInt8W8A16).empty());
    // bf16 is not a product this converter measures: ~106 GB of weights and no
    // card in the supported set would run it.
    CHECK_FALSE(ProfileRefusal(Pipeline::kQwen4Moe, CodecProfile::kBf16).empty());
    // The declared planes match what the int8 converter writes: quantized
    // dense planes, the BF16 head/embedding side, F32 norms and I8 experts.
    const auto planes =
        DeclaredPlanes(CodecProfile::kInt8W8A16, PipelineKind::kZayaMoe, 40);
    CHECK(AnyCodec(planes, Mask(PlaneCodec::kI8Sym)));
    CHECK(AnyCodec(planes, Mask(PlaneCodec::kF32)));
    CHECK(AnyCodec(planes, Mask(PlaneCodec::kBF16)));
    CHECK(HasExpertsPlane(planes));
    // And the shared kMoe kind still refuses int8 for every other family.
    CHECK(DeclaredPlanes(CodecProfile::kInt8W8A16, PipelineKind::kMoe, 40).empty());
}

TEST_CASE("forge codec profile: inkling-loop accepts nvfp4 and int8-w8a16 only",
          "[forge][codec]")
{
    // Inkling-2-Mini: the existing mixed NVFP4/MXFP8 tree is the sm_120
    // artifact; int8-w8a16 is the profile GA10x executes. Its kind is kZayaMoe
    // because the int8 routed experts run through the neutral expert GEMV.
    CHECK(PipelineKindOf(Pipeline::kInklingLoop) == PipelineKind::kZayaMoe);
    CHECK(PipelineConsumesProfile(Pipeline::kInklingLoop));
    CHECK(ProfileRefusal(Pipeline::kInklingLoop, CodecProfile::kDefault).empty());
    CHECK(ProfileRefusal(Pipeline::kInklingLoop, CodecProfile::kNvFp4).empty());
    CHECK(ProfileRefusal(Pipeline::kInklingLoop, CodecProfile::kInt8W8A16).empty());
    // A bf16 tree of this checkpoint is not a product this converter measures.
    CHECK_FALSE(ProfileRefusal(Pipeline::kInklingLoop, CodecProfile::kBf16).empty());
    // The declared int8 planes match the tree the converter writes: I8 dense
    // projections + I8 routed experts, BF16 embed/unembed/norms, F32 scales.
    const auto planes =
        DeclaredPlanes(CodecProfile::kInt8W8A16, PipelineKind::kZayaMoe, 24);
    CHECK(AnyCodec(planes, Mask(PlaneCodec::kI8Sym)));
    CHECK(AnyCodec(planes, Mask(PlaneCodec::kF32)));
    CHECK(AnyCodec(planes, Mask(PlaneCodec::kBF16)));
    CHECK(HasExpertsPlane(planes));
    CHECK_FALSE(AnyCodec(planes, Mask(PlaneCodec::kNvFp4)));
}

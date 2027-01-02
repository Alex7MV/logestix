#include "cli.h"

#include <utility>
#include <vector>

namespace lsxforge {

Resolution ResolvePipeline(const Flags &flags)
{
    // Family flags, in the order main() tested them. The chain was
    // first-match-wins: passing two family flags silently ran the earlier one,
    // so a typo in the second flag produced a model in an unexpected layout.
    // Selecting two different converters is now rejected (exit 2).
    //
    // This table is also the single statement of which flags select a
    // converter: `any_action` below is derived from it rather than repeating
    // the list. Seven flags were missing from the hand-written version, and
    // with no --input they exited 0 instead of 2 (measured 2026-12-03).
    const std::vector<std::pair<const char *, std::pair<Pipeline, bool>>>
        kFamilies = {
            {"--glmflash", {Pipeline::kGlmFlash, flags.glmflash}},
            {"--granite", {Pipeline::kGranite, flags.granite}},
            {"--granite_switch",
             {Pipeline::kGraniteSwitch, flags.granite_switch}},
            {"--phi", {Pipeline::kPhi, flags.phi}},
            {"--nanbeige", {Pipeline::kNanbeige, flags.nanbeige}},
            {"--dory", {Pipeline::kDory, flags.dory}},
            {"--cosmos", {Pipeline::kCosmos, flags.cosmos}},
            {"--nemotron_decision",
             {Pipeline::kNemotronDecision, flags.nemotron_decision}},
            {"--alice", {Pipeline::kAlice, flags.alice}},
            {"--xing", {Pipeline::kXing, flags.xing}},
            {"--mistral", {Pipeline::kMistral, flags.mistral}},
            {"--mistral_large4",
             {Pipeline::kMistralLarge4, flags.mistral_large4}},
            {"--mistral_nano",
             {Pipeline::kMistralNano, flags.mistral_nano}},
            {"--mistral_flash",
             {Pipeline::kMistralFlash, flags.mistral_flash}},
            {"--minimax", {Pipeline::kMinimax, flags.minimax}},
            {"--minimax_flash",
             {Pipeline::kMinimaxFlash, flags.minimax_flash}},
            {"--hy", {Pipeline::kHy, flags.hy}},
            {"--hy_simulmt", {Pipeline::kHySimulMT, flags.hy_simulmt}},
            {"--hy4_flash", {Pipeline::kHy4Flash, flags.hy4_flash}},
            {"--flint", {Pipeline::kFlint, flags.flint}},
            {"--mellum", {Pipeline::kMellum, flags.mellum}},
            {"--zaya", {Pipeline::kZaya, flags.zaya}},
            {"--zonos", {Pipeline::kZonos, flags.zonos}},
            {"--ling", {Pipeline::kLing, flags.ling}},
            {"--ling_flash", {Pipeline::kLingFlash, flags.ling_flash}},
            {"--beam", {Pipeline::kBeam, flags.beam}},
            {"--step", {Pipeline::kStep, flags.step}},
            {"--gemma4", {Pipeline::kGemma4, flags.gemma4}},
            {"--gemma4dense", {Pipeline::kGemma4Dense, flags.gemma4dense}},
            {"--nemotron_nvfp4",
             {Pipeline::kNemotronNvfp4, flags.nemotron_nvfp4}},
            {"--nemotron_cascade",
             {Pipeline::kNemotronCascade, flags.nemotron_cascade}},
            {"--nemotron", {Pipeline::kNemotron, flags.nemotron}},
            {"--nemotron_ultra",
             {Pipeline::kNemotronUltra, flags.nemotron_ultra}},
            {"--gigachat", {Pipeline::kGigachat, flags.gigachat}},
            {"--gigachat4", {Pipeline::kGigachat4, flags.gigachat4}},
            // The flag is spelled with an underscore: ABSL_FLAG(bool,
            // gigachat4_708b, ...). A dash here would name a flag the binary
            // does not declare and that operators could not type.
            {"--gigachat4_708b",
             {Pipeline::kGigachat4_708B, flags.gigachat4_708b}},
            // Omni-modal checkpoints of the 3.5 tower: the text tower is
            // ingested, the vision/audio towers are counted as ballast.
            {"--gigachat_omni",
             {Pipeline::kGigachatOmni, flags.gigachat_omni}},
            {"--mimo", {Pipeline::kMimo, flags.mimo}},
            {"--qwen38flashnext",
             {Pipeline::kQwen38FlashNext, flags.qwen38flashnext}},
            {"--qwen4moe", {Pipeline::kQwen4Moe, flags.qwen4moe}},
            {"--qwen36moe", {Pipeline::kQwen36Moe, flags.qwen36moe}},
            {"--ornith", {Pipeline::kOrnith, flags.ornith}},
            {"--qwen35moe", {Pipeline::kQwen35Moe, flags.qwen35moe}},
            {"--qwen", {Pipeline::kQwenDense, flags.qwen}},
            {"--glm", {Pipeline::kGlm, flags.glm}},
            {"--glmloop", {Pipeline::kGlmLoop, flags.glmloop}},
            {"--kimi", {Pipeline::kKimi, flags.kimi}},
            {"--kimi_k3", {Pipeline::kKimiK3, flags.kimi_k3}},
            {"--kimi_k31_pro",
             {Pipeline::kKimiK31Pro, flags.kimi_k31_pro}},
            {"--inkling", {Pipeline::kInkling, flags.inkling}},
            {"--inkling_base", {Pipeline::kInklingBase, flags.inkling_base}},
            {"--inkling_loop", {Pipeline::kInklingLoop, flags.inkling_loop}},
            {"--inkling_varloop",
             {Pipeline::kInklingVarloop, flags.inkling_varloop}},
            {"--nibbling", {Pipeline::kNibbling, flags.nibbling}},
            {"--neutrino", {Pipeline::kNeutrino, flags.neutrino}},
            {"--muse", {Pipeline::kMuse, flags.muse}},
            {"--ergo", {Pipeline::kErgo, flags.ergo}},
        };

    // Any action flag at all means the user asked for work, so an empty
    // --input is a usage error rather than a request for the version banner.
    bool any_family = flags.generic;
    for (const auto &entry : kFamilies)
        any_family = any_family || entry.second.second;

    const bool any_action =
        any_family || flags.repack_shared || flags.repack_experts ||
        flags.vram_recompute || flags.deepseek_nvfp4 || flags.deepseek_v41 ||
        flags.deepseek_pro;

    // --tokenizer supplies the source directory itself (main() assigns
    // input_path = FLAGS_tokenizer before doing any work).
    const bool has_input = !flags.input.empty() || !flags.tokenizer.empty();

    // A bare `lsxforge` prints the version banner; no work, no conversion.
    if (!any_action && !flags.run && !has_input)
        return {Pipeline::kVersion, {}};
    if (!has_input)
        return {Pipeline::kError,
                "--input is required when a conversion or side-path flag is "
                "given"};

    // --run bypasses the conversion dispatch entirely: the prompt is encoded
    // and handed to the generation loop.
    if (flags.run) return {Pipeline::kGenerate, {}};

    // Side paths, in the order main() used to test them. All of them precede
    // the tokenizer-only branch, which is why --vram-recompute wins over
    // --tokenizer rather than the pair being rejected.
    if (flags.vram_recompute) return {Pipeline::kVramRecompute, {}};
    if (flags.deepseek_nvfp4) return {Pipeline::kDeepseekNvfp4, {}};
    if (flags.deepseek_v41) return {Pipeline::kDeepseekV41, {}};
    if (flags.deepseek_pro) return {Pipeline::kDeepseekPro, {}};
    if (flags.repack_shared) return {Pipeline::kRepackShared, {}};
    if (flags.repack_experts) return {Pipeline::kRepackRouted, {}};

    if (!flags.tokenizer.empty()) return {Pipeline::kTokenizer, {}};

    // Family flags, in the order main() tested them. A later pass below walks
    // them again to pick the selected one.
    const char *chosen = nullptr;
    Pipeline pipeline = Pipeline::kGeneric;
    for (const auto &[name, entry] : kFamilies) {
        if (!entry.second) continue;
        if (chosen)
            return {Pipeline::kError,
                    std::string(chosen) + " and " + name +
                        " both select a converter; pass exactly one"};
        chosen = name;
        pipeline = entry.first;
    }
    if (chosen) return {pipeline, {}};

    if (flags.generic) return {Pipeline::kGeneric, {}};

    return {Pipeline::kError,
            "no family flag: pass the model's forge flag (see docs/MODELS.md) "
            "or --generic for an unregistered checkpoint"};
}

bool ParseLayerWindow(const std::string &layers, int &first, int &last,
                      std::string &error)
{
    first = 0;
    last = -1;  // "to the end"
    if (layers.empty()) return true;
    const auto colon = layers.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= layers.size()) {
        error = "--layers expects \"first:last\", got \"" + layers + "\"";
        return false;
    }
    const auto digits = [](const std::string &s) {
        return s.find_first_not_of("0123456789") == std::string::npos;
    };
    const std::string a = layers.substr(0, colon);
    const std::string b = layers.substr(colon + 1);
    if (!digits(a) || !digits(b)) {
        error = "--layers expects two non-negative integers, got \"" + layers + "\"";
        return false;
    }
    first = std::atoi(a.c_str());
    last = std::atoi(b.c_str());
    if (last < first) {
        error = "--layers window [" + a + "," + b + "] is inverted";
        return false;
    }
    return true;
}

}  // namespace lsxforge

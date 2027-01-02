#pragma once

// lsxforge pipeline dispatch — the flag-to-pipeline decision, separated from
// main() so it is unit-testable (apps/lsxfabric/cli.h and
// apps/lsxbenchmark/cli.h follow the same split).
//
// main() keeps only the execution of whatever ResolvePipeline() selects; the
// precedence below therefore IS the tool's dispatch order and is pinned by
// tests/test_lsxforge_cli.cpp.

#include <string>

namespace lsxforge {

// Every executable path of lsxforge. kGeneric is the default safetensors
// converter; kError means the flag combination is not a valid invocation.
enum class Pipeline {
    kVersion,
    kGenerate,
    kTokenizer,
    kVramRecompute,
    kRepackShared,
    kRepackRouted,
    kDeepseekNvfp4,
    kDeepseekV41,
    kDeepseekPro,
    kGlm,
    kGlmLoop,
    kKimi,
    kKimiK3,
    kKimiK31Pro,
    kQwenDense,
    kQwen35Moe,
    kQwen36Moe,
    kOrnith,
    kQwen38FlashNext,
    kQwen4Moe,
    kGemma4,
    kGemma4Dense,
    kNemotron,
    kNemotronCascade,
    kNemotronNvfp4,
    kNemotronUltra,
    kGigachat,
    kGigachat4,
    kGigachat4_708B,
    kGigachatOmni,
    kGlmFlash,
    kGranite,
    kGraniteSwitch,
    kPhi,
    kNanbeige,
    kDory,
    kCosmos,
    kNemotronDecision,
    kMimo,
    kAlice,
    kXing,
    kMistral,
    kMistralLarge4,
    kMistralNano,
    kMistralFlash,
    kMinimax,
    kMinimaxFlash,
    kHy,
    kHySimulMT,
    kHy4Flash,
    kErgo,
    kFlint,
    kMellum,
    kLing,
    kLingFlash,
    kBeam,
    kStep,
    kInkling,
    kInklingBase,
    kInklingLoop,
    kInklingVarloop,
    kNeutrino,
    kNibbling,
    kMuse,
    kZaya,
    kZonos,
    kGeneric,
    kError,
};

// The absl flags of lsxforge, copied out of the global flag registry so the
// dispatcher stays a pure function of its input.
struct Flags {
    std::string input;
    std::string output;
    std::string tokenizer;
    bool repack_shared = false;
    bool repack_experts = false;
    bool vram_recompute = false;
    bool deepseek_nvfp4 = false;
    bool deepseek_v41 = false;
    bool deepseek_pro = false;
    bool run = false;
    bool glm = false;
    bool glmloop = false;
    bool kimi = false;
    bool kimi_k3 = false;
    bool kimi_k31_pro = false;
    bool qwen = false;
    bool qwen35moe = false;
    bool qwen36moe = false;
    bool ornith = false;
    bool qwen38flashnext = false;
    bool qwen4moe = false;
    bool gemma4 = false;
    bool gemma4dense = false;
    bool nemotron = false;
    bool nemotron_cascade = false;
    bool nemotron_nvfp4 = false;
    bool nemotron_ultra = false;
    bool gigachat = false;
    bool gigachat4 = false;
    bool gigachat4_708b = false;
    bool gigachat_omni = false;
    bool glmflash = false;
    bool granite = false;
    bool granite_switch = false;
    bool phi = false;
    bool nanbeige = false;
    bool dory = false;
    bool cosmos = false;
    bool nemotron_decision = false;
    bool mimo = false;
    bool alice = false;
    bool xing = false;
    bool mistral = false;
    bool mistral_large4 = false;
    bool mistral_nano = false;
    bool mistral_flash = false;
    bool minimax = false;
    bool minimax_flash = false;
    bool hy = false;
    bool hy_simulmt = false;
    bool hy4_flash = false;
    bool ergo = false;
    bool flint = false;
    bool mellum = false;
    bool ling = false;
    bool ling_flash = false;
    bool beam = false;
    bool step = false;
    bool inkling = false;
    bool inkling_base = false;
    bool inkling_loop = false;
    bool inkling_varloop = false;
    bool nibbling = false;
    bool neutrino = false;
    bool muse = false;
    bool zaya = false;
    bool zonos = false;
    // Explicit opt-in for the historical generic converter. No manifest row
    // declares it, so it must never be reached by omission.
    bool generic = false;
};

// Parses the "--layers first:last" conversion window (inclusive, both bounds
// required). Returns false and fills `error` on a malformed or inverted range;
// an empty string means "no window" (convert every layer).
bool ParseLayerWindow(const std::string &layers, int &first, int &last,
                      std::string &error);

struct Resolution {
    Pipeline pipeline = Pipeline::kGeneric;
    // Empty unless pipeline == kError; a human-readable reason for the CLI.
    std::string error;
};

// Precedence (first match wins):
//   version banner (no --input) -> --run -> --tokenizer -> --vram-recompute
//   -> --repack_shared -> --repack_experts -> --deepseek_nvfp4
//   -> --deepseek_v41 -> family flags -> generic converter.
// Selecting two different families is an error rather than a silent
// first-flag-wins, because running the wrong converter is unrecoverable.
Resolution ResolvePipeline(const Flags &flags);

}  // namespace lsxforge

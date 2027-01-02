#include "lsxcommon/converter.h"
#include "lsxcommon/arrow_tree_verify.h"
#include "lsxcommon/hardware_target.h"
#include "lsxstorage/artifact.h"
#include "lsxstorage/artifact_writer.h"
#include "lsxstorage/write_ledger.h"
#include "lsxstorage/roots.h"
#include "codec_profiles.h"
#include "model_identity.h"
#include "preflight.h"
#include "lsxcommon/glm_moe_flash_convert.h"
#include "lsxcommon/core.h"
#include "lsxcommon/common.h"
#include "lsxcommon/generation_cli.h"
#include "lsxcommon/model.h"
#include "lsxcommon/model_factory.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/path_registry.h"
#include "lsxcommon/prompt_framing.h"
#include "lsxcommon/tokenizer.h"
#include "lsxcommon/gemma_dense_convert.h"
#include "lsxcommon/gemma_moe_convert.h"
#include "lsxcommon/gigachat_moe_convert.h"
#include "lsxcommon/gigachat_moe_37b_convert.h"
#include "lsxcommon/gigachat_moe_708b_convert.h"
#include "lsxcommon/gigachat_moe_omni_convert.h"
#include "lsxcommon/alice_moe_convert.h"
#include "lsxcommon/kimi_moe_k3_convert.h"
#include "lsxcommon/kimi_moe_pro_convert.h"
#include "lsxcommon/inkling_moe_convert.h"
#include "lsxcommon/inkling_moe_base_convert.h"
#include "lsxcommon/inkling_moe_loop_convert.h"
#include "lsxcommon/inkling_moe_neutrino_convert.h"
#include "lsxcommon/inkling_moe_varloop_convert.h"
#include "lsxcommon/muse_dense_convert.h"
#include "lsxcommon/xing_moe_convert.h"
#include "lsxcommon/mistral_moe_convert.h"
#include "lsxcommon/mistral_moe_large4_convert.h"
#include "lsxcommon/mistral_moe_nano_convert.h"
#include "lsxcommon/mistral_moe_flash_convert.h"
#include "lsxcommon/ergo_moe_convert.h"
#include "lsxcommon/hy_moe_convert.h"
#include "lsxcommon/hy_moe_flash_convert.h"
#include "lsxcommon/hy_moe_simulmt_convert.h"
#include "lsxcommon/step_moe_convert.h"
#include "lsxcommon/beam_moe_convert.h"
#include "lsxcommon/flint_moe_convert.h"
#include "lsxcommon/mellum_moe_convert.h"
#include "lsxcommon/zaya_moe_convert.h"
#include "lsxcommon/zonos_moe_convert.h"
#include "lsxcommon/ling_moe_convert.h"
#include "lsxcommon/ling_moe_flash_convert.h"
#include "lsxcommon/minimax_moe_convert.h"
#include "lsxcommon/minimax_moe_flash_convert.h"

#include <simdjson.h>
#include "lsxcommon/mimo_moe_convert.h"
#include "lsxcommon/nemotron_moe_convert.h"
#include "lsxcommon/nemotron_moe_cascade_convert.h"
#include "lsxcommon/nemotron_moe_nvfp4_convert.h"
#include "lsxcommon/nemotron_moe_ultra_convert.h"
#include "lsxcommon/qwen_moe_convert.h"
#include "lsxcommon/qwen_moe_36_convert.h"
#include "lsxcommon/ornith_moe_convert.h"
#include "lsxcommon/qwen_moe_exp_convert.h"
#include "lsxcommon/qwen_moe_v4_convert.h"
#include "lsxcommon/glm_moe_convert.h"
#include "lsxcommon/glm_moe_loop_convert.h"
#include "lsxcommon/kimi_moe_convert.h"
#include "lsxcommon/qwen_dense_convert.h"
#include "lsxcommon/granite_dense_convert.h"
#include "lsxcommon/granite_dense_switch_convert.h"
#include "lsxcommon/phi_dense_convert.h"
#include "lsxcommon/nanbeige_dense_convert.h"
#include "lsxcommon/dory_dense_convert.h"
#include "lsxcommon/cosmos_dense_convert.h"
#include "lsxcommon/nemotron_dense_convert.h"
#include "lsxcommon/deepseek_moe_repack.h"
#include "lsxcommon/deepseek_moe_v41_convert.h"
#include "lsxcommon/deepseek_moe_pro_convert.h"
#include "lsxcommon/log.h"
#include "cli.h"
#include <arrow/api.h>
#include <fstream>
#include <iterator>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/flags/usage.h>
#include <absl/strings/numbers.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>

ABSL_FLAG(std::string, input, "", "input model directory");
ABSL_FLAG(std::string, output, "converted_model", "output directory");
ABSL_FLAG(bool, verify, false,
          "verify the Arrow artifacts of --input (or --output) and exit; "
          "post-conversion step (LSX_ARROW_AUDIT_{FULL,MAX_BYTES} apply)");
ABSL_FLAG(std::string, codec_profile, "",
          "native codec profile to produce: bf16 | nvfp4 | int8-w8a16. Every "
          "artifact writes artifact.fb declaring the codecs it uses; empty "
          "keeps the family's historical layout.");
ABSL_FLAG(bool, plan, false,
          "check a conversion without reading any weights: source class, "
          "tokenizer, shard inventory, target state, space; exit 0 when the "
          "conversion could run. Does not check the model's SIZE sibling — "
          "the converter's own geometry gate answers that, from headers only.");
ABSL_FLAG(bool, allow_unregistered, false,
          "admit a checkpoint with no models/<org>/<model>.json row, writing a "
          "scratch artifact to --output (fixtures, spike conversions). An "
          "explicit --codec-profile still requires a row: only the registry "
          "knows where a store artifact belongs.");
ABSL_FLAG(bool, force, false,
          "overwrite a target directory that already holds a published "
          "artifact.fb (the expected use is a re-conversion after a converter "
          "fix). It waives the target's state and nothing else.");
ABSL_FLAG(bool, repack_shared, false, "re-pack shared experts into shared_experts.arrow");
ABSL_FLAG(bool, repack_experts, false, "re-pack routed experts (fp4 passthrough)");
ABSL_FLAG(std::string, tokenizer, "", "build tokenizer Arrow files from tokenizer.json");
ABSL_FLAG(bool, glm, false, "GLM-5.2 conversion pipeline");
ABSL_FLAG(bool, glmloop, false, "GLM-5.4 (Loop Transformer) conversion pipeline");
ABSL_FLAG(bool, kimi, false, "Kimi-K2.7-Code conversion pipeline");
ABSL_FLAG(bool, qwen, false, "Qwen3.5 conversion pipeline");
ABSL_FLAG(bool, qwen35moe, false, "Qwen3.5-35B-A3B MoE conversion pipeline");
ABSL_FLAG(bool, qwen36moe, false, "Qwen3.6-35B-A3B MoE conversion pipeline");
ABSL_FLAG(bool, ornith, false,
          "Ornith-1.5-35B-A3B conversion pipeline (MLX or transformers "
          "source layout)");
ABSL_FLAG(bool, qwen38flashnext, false,
          "Qwen3.8-Flash-Next (qwen4_exp) conversion pipeline");
ABSL_FLAG(bool, qwen4moe, false,
          "Qwen4-35B-A3B (qwen4_moe) conversion pipeline");
ABSL_FLAG(bool, gemma4, false, "Gemma-4-26B-A4B (MoE) conversion pipeline");
ABSL_FLAG(bool, gemma4dense, false,
          "Gemma-4-31B-it (dense) conversion pipeline");
ABSL_FLAG(bool, nemotron, false,
          "Nemotron-3.5-Lightning-30B-A3B (NemotronH hybrid) conversion pipeline");
ABSL_FLAG(bool, nemotron_cascade, false,
          "Nemotron-Labs-Cascade-3-30B-A3B (NemotronH hybrid, native Cascade "
          "framing/tokenizer) conversion pipeline");
ABSL_FLAG(std::string, layers, "",
          "Layer window for resumable conversion, \"first:last\" (inclusive). "
          "Only the --nemotron_ultra pipeline uses it.");
ABSL_FLAG(bool, nemotron_ultra, false,
          "NVIDIA-Nemotron-3-Ultra-550B-A55B pipeline (BF16 source -> unified "
          "logestix layout, logestix-nemotron-ultra-nvfp4)");
ABSL_FLAG(bool, nemotron_nvfp4, false,
          "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 (pre-quantized "
          "ModelOpt W4A16_NVFP4 source) conversion pipeline");
ABSL_FLAG(bool, gigachat, false,
          "GigaChat3.5-432B-A28B-Reasoning (hybrid MLA+GDN+MoE) conversion pipeline");
ABSL_FLAG(bool, gigachat4, false,
          "GigaChat4-37B-A4B (hybrid GDN + DSA MLA + MoE) conversion pipeline");
ABSL_FLAG(bool, gigachat_omni, false,
          "GigaChat3.5-Omni-432B-A28B: convert the text tower, count the "
          "vision/audio towers as ballast");
ABSL_FLAG(bool, gigachat4_708b, false,
          "GigaChat4-708B-A41B (the 37B's 64-layer sibling: 61 MoE layers, "
          "16 DSA MLA layers) conversion pipeline");
ABSL_FLAG(bool, glmflash, false,
          "GLM-5.3-Flash (glm5_next) conversion pipeline");
ABSL_FLAG(bool, granite, false,
          "Granite-4.2-30B (dense) conversion pipeline");
ABSL_FLAG(bool, granite_switch, false,
          "Granite-Switch 4.1 (dense + aLoRA adapters) conversion pipeline");
ABSL_FLAG(bool, phi, false, "phi-4 (dense) conversion pipeline");
ABSL_FLAG(bool, nanbeige, false,
          "Nanbeige4.3-3B looped dense conversion pipeline (int8-w8a16)");
ABSL_FLAG(bool, dory, false,
          "NVIDIA-Nemotron-Labs-Dory1.0-4B (looped nGPT) conversion "
          "pipeline");
ABSL_FLAG(bool, nemotron_decision, false,
          "NVIDIA-Nemotron-3.5-Decision-8B (dense one-pass decision scorer) "
          "conversion pipeline");
ABSL_FLAG(bool, cosmos, false,
          "nvidia/Cosmos3-Edge text (Reasoner) tower conversion pipeline: "
          "reads <ckpt>/transformer/, strips and counts the generation "
          "pathway, the vision encoder and the VAE");
ABSL_FLAG(bool, mimo, false,
          "MiMo-V2.6-Flash-RL (hybrid SWA/full sparse MoE) conversion pipeline");
ABSL_FLAG(bool, kimi_k3, false,
          "Kimi-K3 (KDA + gated NoPE MLA + AttnRes + Stable LatentMoE) "
          "conversion pipeline");
ABSL_FLAG(bool, kimi_k31_pro, false,
          "Kimi-K3.1-Pro (Kimi-K3 tower + Gated DSA Lightning Indexer) "
          "conversion pipeline");
ABSL_FLAG(bool, inkling, false,
          "Inkling-2-Small (hybrid sliding/full + AttnRes + relative-bias MoE, "
          "mixed NVFP4/MXFP8 expert source) conversion pipeline");
ABSL_FLAG(bool, inkling_base, false,
          "Inkling base (hybrid sliding/full + relative-bias MoE with 2 "
          "shared-sink experts, pure-BF16 source) conversion pipeline");
ABSL_FLAG(bool, inkling_loop, false,
          "Inkling-2-Mini (looped inkling2_loop: 24 layers, middle 12 x 3 "
          "passes, MessageGate controllers, mixed NVFP4/MXFP8 expert source) "
          "conversion pipeline");
ABSL_FLAG(bool, inkling_varloop, false,
          "TML-d24-varloop-research (inkling2_loop with is_varloop: the same "
          "tower and mixed NVFP4/MXFP8 expert source, pass count chosen at "
          "inference time from 1..5) conversion pipeline");
ABSL_FLAG(bool, neutrino, false,
          "Neutrino-2 (Fermion Research QAD release of the looped "
          "Inkling-2-Mini architecture; decoded BF16 source, int8-w8a16 "
          "RTX 3090 profile) conversion pipeline");
ABSL_FLAG(bool, nibbling, false,
          "Nibbling (baselabs/nibbling: Inkling-2 post-train, per-expert "
          "source layout, all-NVFP4 experts, resident dense NVFP4 "
          "base+residual) conversion pipeline");
ABSL_FLAG(bool, muse, false,
          "Muse-Glimmer-30B (dense gated attention, NoPE full layers, "
          "centered norms, pure-BF16 source) conversion pipeline");
ABSL_FLAG(bool, alice, false,
          "AliceAI-Foundation-80B-A3B-Base (KDA + gated attention sparse MoE) "
          "conversion pipeline");
ABSL_FLAG(bool, xing, false,
          "Xing4.0-29B-A4B (mHC + MLA + MTP sparse MoE) conversion pipeline");
ABSL_FLAG(bool, minimax, false,
          "convert MiniMax-M3 (vision tower stripped) to logestix-minimax-nvfp4");
ABSL_FLAG(bool, minimax_flash, false,
          "convert MiniMax-M3.1-Flash (MXFP8 dense + NVFP4 experts, MSA "
          "throughout) to logestix-minimax-nvfp4");
ABSL_FLAG(bool, flint, false,
          "Recursive Flint (hybrid sink/SWA/no-RoPE MoE) conversion pipeline");
ABSL_FLAG(bool, mellum, false,
          "Mellum2-12B-A2.5B-Thinking (hybrid sliding/full GQA with two rope "
          "tables, routed-only 64-expert MoE) to logestix-mellum-nvfp4");
ABSL_FLAG(bool, zaya, false,
          "Zyphra ZAYA1.5-8B-Diffusion (CCA + top-1 MoE, AR mode) to "
          "logestix-zaya-nvfp4");
ABSL_FLAG(bool, zonos, false,
          "Zyphra ZONOS3-Small (hybrid GDN + AttnRes + latent MoE) to "
          "logestix-zonos3-nvfp4");
ABSL_FLAG(bool, ling, false,
          "Ling-3.1-flash (63 KDA + 9 gated MLA + 512-expert MoE) conversion "
          "pipeline");
ABSL_FLAG(bool, ling_flash, false,
          "Ling-3.3-flash (63 KDA + 9 sparse absorbed-MLA/indexer + 512-expert "
          "MoE) conversion pipeline");
ABSL_FLAG(bool, beam, false,
          "Beam-1.0-501B-A23B (gated GQA SWA/NoPE + 256-expert MoE) conversion "
          "pipeline");
ABSL_FLAG(bool, hy4_flash, false,
          "convert Hy4-flash (hybrid sparse/SWA MLA + LatentMoE + iHC; Engram, "
          "ViT and the DFly2 drafter stripped) to logestix-hy4-nvfp4");
ABSL_FLAG(bool, hy, false,
          "convert Hy-Memory-30B-A3B (GQA + sigmoid-router MoE) to logestix-hy-nvfp4");
ABSL_FLAG(bool, ergo, false,
          "convert Amazon Ergo (1.1T-A55B hybrid sliding/full relu2 MoE, MXFP4 "
          "source) to the ergo NVFP4 layout");
ABSL_FLAG(bool, hy_simulmt, false,
          "convert Hy-SimulMT-30B-A3B (same text backbone, audio tower "
          "stripped) to logestix-hy-simulmt-nvfp4");
ABSL_FLAG(bool, step, false,
          "convert Step-5-Preview (GQA + DSA + 352-expert MoE) to "
          "logestix-step5-nvfp4");
ABSL_FLAG(bool, mistral, false,
          "Mistral-Small-4-119B-2603 (MLA + 128-expert MoE) conversion pipeline");
ABSL_FLAG(bool, mistral_large4, false,
          "Mistral-Large-4-1T-A52B (MLA + DSA indexer + KV sharing + "
          "128-expert MoE) conversion pipeline");
ABSL_FLAG(bool, mistral_nano, false,
          "NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano: GDP linear "
          "attention + DSA sparse MQA + 512-expert latent MoE, nvfp4) "
          "conversion pipeline");
ABSL_FLAG(bool, mistral_flash, false,
          "NemoChonk-Flash-422B-A24B-Preview (Mistral 5 Flash: GDP linear "
          "attention + DSA sparse MQA + 512-expert latent MoE, nvfp4) "
          "conversion pipeline");
// The historical generic safetensors converter. No manifest row declares it, so
// it is opt-in: a flagless run is a usage error rather than a silent fallback
// to a code path the operator never asked for.
ABSL_FLAG(bool, generic, false,
          "run the generic safetensors converter (no family flag)");
ABSL_FLAG(bool, vram_recompute, false,
          "recompute the vram block of a converted model.index.json "
          "(--input = source safetensors dir, --output = converted root)");
// DeepSeek routed-expert NVFP4 repack: logestix-v1 (E8M0 per-32 expert
// scales) -> logestix-v1-nvfp4 (pow2-E4M3 per-16 + folded global_scale).
// --input = source vault, --output = destination vault (same layout).
ABSL_FLAG(bool, deepseek_nvfp4, false,
          "repack DeepSeek routed experts to NVFP4 (logestix-v1 -> v1-nvfp4)");
// DeepSeek-V4.1-Flash ingestion: HF safetensors -> logestix-v41-nvfp4
// (dense FP8 passthrough, routed experts E8M0/32 -> NVFP4, vision/engram/MTP
// excluded with a counted record).
ABSL_FLAG(bool, deepseek_v41, false,
          "convert DeepSeek-V4.1-Flash to the logestix-v41-nvfp4 layout");
// DeepSeek-V4-Pro-0813 ingestion: HF safetensors -> logestix-v1-nvfp4 with the
// frozen 61/7168/129280/384 passport, DSpark/MTP ballast stripped and counted.
ABSL_FLAG(bool, deepseek_pro, false,
          "convert DeepSeek-V4-Pro-0813 (DSpark/MTP stripped) to "
          "logestix-v1-nvfp4");
// Generation path execution option: routes the resolved prompt straight into
// the tokenizer encode channel and the single end-to-end cudaStream_t
// Prefill->Decode autogeneration sequence loop (IModel::Infer), bypassing the
// standalone --selfcheck truncation logic and the --benchmark dummy-token
// layers. A bare --run/-r (no value) falls back to the default blueprint
// prompt via lsxcommon::cli.
ABSL_FLAG(std::string, run, "", "generation prompt (--run \"PROMPT\" / -r \"PROMPT\")");

int main(int argc, char* argv[]) {
    // Canonicalize the generation-path flag (-r/--run, bare -> default prompt)
    // before absl::ParseCommandLine consumes argv.
    auto normalized = lsxcommon::cli::NormalizeGenerationArgv(argc, argv);
    // absl only spells flags with underscores, but the documented interface is
    // hyphenated: `--codec-profile` (the codec-profile contract, design §2.6),
    // `--allow-unregistered` (design §6.1.6). Accept both rather than make the
    // design document wrong.
    for (auto &arg : normalized) {
        if (arg.rfind("--codec-profile", 0) == 0)
            arg.replace(0, std::strlen("--codec-profile"),
                        "--codec_profile");
        else if (arg.rfind("--allow-unregistered", 0) == 0)
            arg.replace(0, std::strlen("--allow-unregistered"),
                        "--allow_unregistered");
    }
    std::vector<char*> argv_ptrs;
    argv_ptrs.reserve(normalized.size());
    for (auto& arg : normalized) argv_ptrs.push_back(arg.data());
    absl::SetProgramUsageMessage(
        "lsxforge — LogestiX data preprocessing (NVFP4 conversion, tokenizer, generation)");
    absl::ParseCommandLine(static_cast<int>(argv_ptrs.size()), argv_ptrs.data());

    std::string input_path  = absl::GetFlag(FLAGS_input);
    std::string output_path = absl::GetFlag(FLAGS_output);
    bool repack_shared = absl::GetFlag(FLAGS_repack_shared);
    bool repack_experts = absl::GetFlag(FLAGS_repack_experts);
    if (!absl::GetFlag(FLAGS_tokenizer).empty())
        input_path = absl::GetFlag(FLAGS_tokenizer);
    bool glm = absl::GetFlag(FLAGS_glm);
    bool glmloop = absl::GetFlag(FLAGS_glmloop);
    bool kimi = absl::GetFlag(FLAGS_kimi);
    bool qwen = absl::GetFlag(FLAGS_qwen);
    bool qwen35moe = absl::GetFlag(FLAGS_qwen35moe);
    bool qwen36moe = absl::GetFlag(FLAGS_qwen36moe);
    bool ornith = absl::GetFlag(FLAGS_ornith);
    bool qwen38flashnext = absl::GetFlag(FLAGS_qwen38flashnext);
    bool qwen4moe = absl::GetFlag(FLAGS_qwen4moe);
    bool gemma4 = absl::GetFlag(FLAGS_gemma4);
    bool gemma4dense = absl::GetFlag(FLAGS_gemma4dense);
    bool nemotron = absl::GetFlag(FLAGS_nemotron);
    bool nemotron_cascade = absl::GetFlag(FLAGS_nemotron_cascade);
    bool nemotron_nvfp4 = absl::GetFlag(FLAGS_nemotron_nvfp4);
    bool nemotron_ultra = absl::GetFlag(FLAGS_nemotron_ultra);
    const std::string layers = absl::GetFlag(FLAGS_layers);
    bool gigachat = absl::GetFlag(FLAGS_gigachat);
    bool gigachat4 = absl::GetFlag(FLAGS_gigachat4);
    bool gigachat4_708b = absl::GetFlag(FLAGS_gigachat4_708b);
    bool gigachat_omni = absl::GetFlag(FLAGS_gigachat_omni);
    bool glmflash = absl::GetFlag(FLAGS_glmflash);
    bool granite = absl::GetFlag(FLAGS_granite);
    bool granite_switch = absl::GetFlag(FLAGS_granite_switch);
    bool phi = absl::GetFlag(FLAGS_phi);
    bool nanbeige = absl::GetFlag(FLAGS_nanbeige);
    bool dory = absl::GetFlag(FLAGS_dory);
    bool cosmos_flag = absl::GetFlag(FLAGS_cosmos);
    bool nemotron_decision = absl::GetFlag(FLAGS_nemotron_decision);
    bool mimo = absl::GetFlag(FLAGS_mimo);
    bool kimi_k3 = absl::GetFlag(FLAGS_kimi_k3);
    bool kimi_k31_pro = absl::GetFlag(FLAGS_kimi_k31_pro);
    bool inkling = absl::GetFlag(FLAGS_inkling);
    bool inkling_base = absl::GetFlag(FLAGS_inkling_base);
    bool inkling_loop = absl::GetFlag(FLAGS_inkling_loop);
    bool inkling_varloop = absl::GetFlag(FLAGS_inkling_varloop);
    bool neutrino = absl::GetFlag(FLAGS_neutrino);
    bool nibbling = absl::GetFlag(FLAGS_nibbling);
    bool muse = absl::GetFlag(FLAGS_muse);
    bool alice = absl::GetFlag(FLAGS_alice);
    bool xing = absl::GetFlag(FLAGS_xing);
    bool mistral = absl::GetFlag(FLAGS_mistral);
    bool mistral_large4 = absl::GetFlag(FLAGS_mistral_large4);
    bool mistral_nano = absl::GetFlag(FLAGS_mistral_nano);
    bool mistral_flash = absl::GetFlag(FLAGS_mistral_flash);
    bool minimax = absl::GetFlag(FLAGS_minimax);
    bool minimax_flash = absl::GetFlag(FLAGS_minimax_flash);
    bool hy = absl::GetFlag(FLAGS_hy);
    bool hy_simulmt = absl::GetFlag(FLAGS_hy_simulmt);
    bool hy4_flash = absl::GetFlag(FLAGS_hy4_flash);
    bool ergo = absl::GetFlag(FLAGS_ergo);
    bool flint = absl::GetFlag(FLAGS_flint);
    bool mellum = absl::GetFlag(FLAGS_mellum);
    bool zaya = absl::GetFlag(FLAGS_zaya);
    bool zonos = absl::GetFlag(FLAGS_zonos);
    bool ling = absl::GetFlag(FLAGS_ling);
    bool ling_flash = absl::GetFlag(FLAGS_ling_flash);
    bool beam = absl::GetFlag(FLAGS_beam);
    bool step = absl::GetFlag(FLAGS_step);
    const std::string run_prompt = lsxcommon::cli::ResolveGenerationPrompt(absl::GetFlag(FLAGS_run));

    // Post-conversion verification. Contract mode (design §2.4.3): an artifact
    // MUST carry artifact.fb, and the mask it declares must still describe the
    // bytes beside it.
    //   lsxforge --verify --input <artifact dir>            (or the profile dir)
    if (absl::GetFlag(FLAGS_verify)) {
        lsxcommon::Core::Initialize("lsxforge_runtime.log");
        const std::string target = !input_path.empty() ? input_path : output_path;
        std::filesystem::path tree(target);
        if (tree.empty() || !std::filesystem::exists(tree)) {
            lsxcommon::log::error("lsxforge --verify: no such path: " + target);
            lsxcommon::Core::Shutdown();
            return 2;
        }

        // Accept either the profile directory or a path inside it, so an
        // operator can point at what `ls` showed them.
        std::filesystem::path artifact_dir = tree;
        if (!lsx::storage::IsArtifactDir(artifact_dir) &&
            lsx::storage::IsArtifactDir(tree / "."))
            artifact_dir = tree / ".";
        if (!lsx::storage::IsArtifactDir(artifact_dir)) {
            lsxcommon::log::error(
                absl::StrCat("lsxforge --verify: ", tree.string(),
                             " is not a LogestiX artifact (no artifact.fb). "
                             "Every artifact must carry one; convert (or "
                             "reconvert) with `lsxforge --<family> --input <src> "
                             "--codec-profile <bf16|nvfp4|int8-w8a16>`"));
            lsxcommon::Core::Shutdown();
            return 1;
        }

        const bool deep = std::getenv("LSX_ARROW_AUDIT_FULL") != nullptr &&
                          std::getenv("LSX_ARROW_AUDIT_FULL")[0] == '1';
        const auto report = lsx::storage::VerifyArtifact(artifact_dir, deep);
        lsxcommon::log::info(absl::StrCat(
            "artifact verify: ", artifact_dir.string(),
            " declared_mask=", report.declared_mask,
            " actual_mask=", report.actual_mask,
            " deep=", deep ? 1 : 0,
            " problems=", report.problems.size()));
        for (const auto &msg : report.problems)
            lsxcommon::log::error("artifact verify: " + msg);

        // Keep the Arrow payload audit: the artifact can be well-declared and
        // still hold a corrupt IPC file.
        lsxcommon::arrow_check::TreeVerifyOptions opts;
        opts.full = deep;
        if (const char *b = std::getenv("LSX_ARROW_AUDIT_MAX_BYTES")) {
            const long long v = std::atoll(b);
            if (v > 0) opts.budget_bytes = v;
        }
        const auto st = lsxcommon::arrow_check::VerifyArrowTree(artifact_dir, opts);
        lsxcommon::log::info(absl::StrCat(
            "arrow verify: ", artifact_dir.string(), " files=", st.files,
            " footer_ok=", st.footer_ok, " deep=", st.deep, " deep_MiB=",
            st.deep_bytes >> 20, " problems=", st.problems.size()));
        for (const auto &msg : st.problems)
            lsxcommon::log::error("arrow verify: " + msg);

        lsxcommon::Core::Shutdown();
        return (report.problems.empty() && st.problems.empty()) ? 0 : 1;
    }

    // The flag-to-pipeline decision lives in cli.h (ResolvePipeline) so it is
    // unit-testable; this function only executes the resolved pipeline. The
    // precedence this switch relies on is pinned by tests/test_lsxforge_cli.cpp.
    lsxforge::Flags flags;
    flags.input = input_path;
    flags.output = output_path;
    flags.tokenizer = absl::GetFlag(FLAGS_tokenizer);
    flags.repack_shared = repack_shared;
    flags.repack_experts = repack_experts;
    flags.vram_recompute = absl::GetFlag(FLAGS_vram_recompute);
    flags.deepseek_nvfp4 = absl::GetFlag(FLAGS_deepseek_nvfp4);
    flags.deepseek_v41 = absl::GetFlag(FLAGS_deepseek_v41);
    flags.deepseek_pro = absl::GetFlag(FLAGS_deepseek_pro);
    flags.run = !absl::GetFlag(FLAGS_run).empty();
    flags.glm = glm;
    flags.glmloop = glmloop;
    flags.kimi = kimi;
    flags.qwen = qwen;
    flags.qwen35moe = qwen35moe;
    flags.qwen36moe = qwen36moe;
    flags.ornith = ornith;
    flags.qwen38flashnext = qwen38flashnext;
    flags.qwen4moe = qwen4moe;
    flags.gemma4 = gemma4;
    flags.gemma4dense = gemma4dense;
    flags.nemotron = nemotron;
    flags.nemotron_cascade = nemotron_cascade;
    flags.nemotron_nvfp4 = nemotron_nvfp4;
    flags.nemotron_ultra = nemotron_ultra;
    if (!layers.empty() && !nemotron_ultra) {
        lsxcommon::log::error(
            "--layers is only meaningful with --nemotron_ultra (a partial tree "
            "from another converter would be unloadable)");
        return 2;
    }
    flags.gigachat = gigachat;
    flags.gigachat4 = gigachat4;
    flags.gigachat4_708b = gigachat4_708b;
    flags.gigachat_omni = gigachat_omni;
    flags.glmflash = glmflash;
    flags.granite = granite;
    flags.granite_switch = granite_switch;
    flags.phi = phi;
    flags.nanbeige = nanbeige;
    flags.dory = dory;
    flags.cosmos = cosmos_flag;
    flags.nemotron_decision = nemotron_decision;
    flags.mimo = mimo;
    flags.kimi_k3 = kimi_k3;
    flags.kimi_k31_pro = kimi_k31_pro;
    flags.inkling = inkling;
    flags.inkling_base = inkling_base;
    flags.inkling_loop = inkling_loop;
    flags.inkling_varloop = inkling_varloop;
    flags.neutrino = neutrino;
    flags.nibbling = nibbling;
    flags.muse = muse;
    flags.alice = alice;
    flags.xing = xing;
    flags.mistral = mistral;
    flags.mistral_large4 = mistral_large4;
    flags.mistral_nano = mistral_nano;
    flags.mistral_flash = mistral_flash;
    flags.minimax = minimax;
    flags.minimax_flash = minimax_flash;
    flags.hy = hy;
    flags.hy_simulmt = hy_simulmt;
    flags.hy4_flash = hy4_flash;
    flags.ergo = ergo;
    flags.flint = flint;
    flags.mellum = mellum;
    flags.zaya = zaya;
    flags.zonos = zonos;
    flags.ling = ling;
    flags.ling_flash = ling_flash;
    flags.beam = beam;
    flags.step = step;
    flags.generic = absl::GetFlag(FLAGS_generic);
    const lsxforge::Resolution resolution = lsxforge::ResolvePipeline(flags);
    if (resolution.pipeline == lsxforge::Pipeline::kError) {
        lsxcommon::Core::Initialize("lsxforge_runtime.log");
        lsxcommon::log::error("lsxforge: " + resolution.error);
        lsxcommon::Core::Shutdown();
        return 2;
    }

    if (resolution.pipeline == lsxforge::Pipeline::kVersion) {
        lsxcommon::Core::Initialize("lsxforge_runtime.log");
        lsxcommon::version();
        lsxcommon::log_gpu_info();
        lsxcommon::Core::Shutdown();
        return 0;
    }

    lsxcommon::Core::Initialize("lsxforge_runtime.log");
    lsxcommon::version();
    lsxcommon::log_gpu_info();

    // ── `--input <model_type>` is resolved, not refused ────────────────────
    // Every document in this tree scopes work by the row's `model_type`
    // ("qwen3.5-9b"), so that is the spelling an operator already has on hand.
    // It is not a path, though: the checkpoint lives at
    // <source root>/<org>/<vault dir> and only the registry knows the org. So a
    // name that is not an existing path is resolved through the manifest and the
    // store before anything else looks at it — otherwise the run reads a
    // directory called "qwen3.5-9b" that has never existed.
    if (!input_path.empty() && !std::filesystem::exists(input_path)) {
        const auto identity = lsxforge::ModelIdentityFor(input_path);
        if (identity.has_value()) {
            std::string why;
            const auto dir =
                lsx::storage::FindSourceModel(identity->model_dir, &why);
            if (!dir.has_value()) {
                // `why` already separates the two cases that matter: a name
                // nothing knows ("no checkpoint named X") and a placeholder
                // directory that records where the checkpoint belongs but holds
                // no weights. Restating it here would only add words.
                lsxcommon::log::error(absl::StrCat(
                    "--input ", input_path, " is the manifest row '",
                    identity->model_type,
                    "', but its checkpoint is not under the source root: ", why));
                lsxcommon::Core::Shutdown();
                return 2;
            }
            lsxcommon::log::info(absl::StrCat("--input ", input_path,
                                              " resolved to ", dir->string()));
            input_path = dir->string();
        }
    }

    // ── Codec profile ──────────────────────────────────────────────────────
    // Resolved and validated BEFORE any conversion work: an unknown profile, or
    // one this pipeline cannot produce, must fail before gigabytes are read, not
    // after.
    lsxforge::CodecProfile codec_profile = lsxforge::CodecProfile::kDefault;
    lsxforge::ModelIdentity codec_identity;
    std::string codec_profile_name;
    // Why there is no estimate constant here: the disk gate is the preflight's
    // space step, and it books `source_bytes x the measured worst-case ratio for
    // this profile`. A constant cannot refuse a real artifact — measured
    // 2026-12-03 the artifacts on this host run from 4.7 GiB (qwen3.5-9b) to
    // 1.0x its source (deepseek-v4-pro), so 8 GiB was either unrefusable or
    // wrong for the model in front of it.
    {
        const std::string raw = absl::GetFlag(FLAGS_codec_profile);
        if (!raw.empty()) {
            if (!lsxforge::ParseCodecProfile(raw, &codec_profile)) {
                lsxcommon::log::error(
                    absl::StrCat("--codec-profile '", raw,
                                 "' is not a profile this build knows "
                                 "(bf16 | nvfp4 | int8-w8a16)"));
                lsxcommon::Core::Shutdown();
                return 2;
            }
            // The refusal is keyed on the SELECTED pipeline, not on a hardcoded
            // dense one: only four converters read the profile, so asking any
            // other pipeline for bf16 or int8-w8a16 has to fail here, before
            // identity resolution and before a byte is read. (The audit found
            // this guard passing for a MoE model because it always asked about
            // kDense, and the mismatch was only caught at the emitter — after
            // the whole NVFP4 tree had been written.)
            const std::string refusal =
                lsxforge::ProfileRefusal(resolution.pipeline, codec_profile);
            if (!refusal.empty()) {
                lsxcommon::log::error(refusal);
                lsxcommon::Core::Shutdown();
                return 2;
            }
        }
        // ONE profile language: an absent flag means the nvfp4 layout, not "no
        // artifact". `finish` below emits unconditionally, so a flagless run
        // publishes a loadable artifact instead of a tree nothing can open.
        //
        // WHERE it goes still depends on the flag: an explicit --codec-profile
        // is a store conversion and lands in <root>/<org>/<model>/<profile>;
        // a flagless run keeps writing to --output, which is what makes a
        // fixture conversion and an unregistered checkpoint possible at all.
        const bool explicit_profile = !absl::GetFlag(FLAGS_codec_profile).empty();
        codec_profile = lsxforge::ResolveCodecProfile(codec_profile);
        codec_profile_name = lsxforge::CodecProfileName(codec_profile);

        if (!explicit_profile) {
            // Scratch conversion: --output is the destination. The artifact is
            // still emitted (a tree without artifact.fb cannot be loaded), and
            // the identity is the manifest's when the checkpoint has a row,
            // else a path-derived one.
            const auto identity = lsxforge::ModelIdentityFor(input_path);
            if (identity.has_value()) {
                codec_identity = *identity;
            } else {
                const std::filesystem::path p(input_path);
                codec_identity.model_type = p.filename().string();
                codec_identity.family = codec_identity.model_type;
                codec_identity.model_dir = codec_identity.model_type;
                codec_identity.org = p.parent_path().filename().string();
                lsxcommon::log::warn(absl::StrCat(
                    "no manifest row for '", input_path,
                    "': writing a scratch artifact to --output with a "
                    "path-derived identity; no other tool will find it"));
            }
        } else {
            if (!lsx::storage::ArtifactRoot().has_value()) {
                lsxcommon::log::error(
                    "--codec-profile requires LSX_ARTIFACT_ROOT (an absolute "
                    "path): an artifact must never be written into the "
                    "read-only source vault");
                lsxcommon::Core::Shutdown();
                return 2;
            }

            // Identity from the manifest, not from the download's spelling:
            // "Qwen3.5-9B" is a vault dir, `qwen3.5-9b` is the model_type that
            // belongs in the path (design §2.4.1).
            const auto identity = lsxforge::ModelIdentityFor(input_path);
            if (!identity.has_value()) {
                lsxcommon::log::error(absl::StrCat(
                    "cannot place artifact: '", input_path,
                    "' is not a model in the manifest (models/<org>/<model>.json); every "
                    "convertible model needs a manifest row"));
                lsxcommon::Core::Shutdown();
                return 2;
            }
            codec_identity = *identity;
            codec_profile_name = lsxforge::CodecProfileName(codec_profile);
            const auto profile_dir = lsxforge::ArtifactProfileDir(
                *identity, codec_profile_name);
            if (profile_dir.empty()) {
                lsxcommon::log::error("cannot compute the artifact profile dir");
                lsxcommon::Core::Shutdown();
                return 2;
            }

            // The converter appends the content subtrees itself, so it writes
            // straight into the profile directory. The space check is the
            // preflight's (it needs the shard inventory for its estimate), and
            // it runs below on this same path.
            output_path = profile_dir;
            lsxcommon::log::info(absl::StrCat("artifact profile dir: ",
                                              output_path));
        }
    }

    // Generation path execution option. Resolved prompt (or the default
    // blueprint prompt) is encoded through the model tokenizer and handed to
    // the single end-to-end cudaStream_t Prefill->Decode autogeneration loop.
    if (resolution.pipeline == lsxforge::Pipeline::kGenerate) {
        lsxcommon::runtime::GenerationCliArgs args;
        args.model_path = input_path;
        args.prompt = run_prompt;
        args.max_gen_tokens = 64;
        int rc = lsxcommon::runtime::RunCliGeneration(args);
        lsxcommon::Core::Shutdown();
        return rc;
    }

    // One preflight, two modes (design §6.1.2). `--plan` prints and exits; every
    // conversion runs the same call and treats a refusal as fatal — there is no
    // path where the gate is advisory.
    //
    // It runs after the codec profile is resolved (so the profile and the target
    // directory are final) and before the first converter, which is the only
    // ordering that can refuse a wrong checkpoint before a byte is read.
    if (absl::GetFlag(FLAGS_plan) &&
        !lsxforge::PreflightApplies(resolution.pipeline)) {
        // Name what the path actually does and what to run instead. The old text
        // ("does not convert one") was true and useless for the deepseek rows,
        // whose documented flag IS one of these paths: an operator following
        // docs/MODELS.md got told their own command was meaningless.
        const auto pipeline = resolution.pipeline;
        std::string what;
        switch (pipeline) {
        case lsxforge::Pipeline::kDeepseekNvfp4:
            what = "repacks the expert planes of an ALREADY-CONVERTED tree "
                   "(logestix-v1 -> v1-nvfp4)";
            break;
        case lsxforge::Pipeline::kDeepseekV41:
        case lsxforge::Pipeline::kDeepseekPro:
            what = "converts one checkpoint class with its own passport; its "
                   "geometry gate is part of the converter";
            break;
        case lsxforge::Pipeline::kRepackShared:
        case lsxforge::Pipeline::kRepackRouted:
            what = "re-packs planes inside an already-converted tree";
            break;
        default:
            what = "is a side path, not a checkpoint conversion";
            break;
        }
        lsxcommon::log::error(absl::StrFormat(
            "--plan validates a checkpoint conversion; the %s path %s. Point "
            "--plan at the stage that reads the checkpoint (for a row whose "
            "forge flag is a repack, that is the family converter or --generic), "
            "or drop --plan to run this path.",
            lsxforge::PipelineLabel(pipeline), what));
        lsxcommon::Core::Shutdown();
        return 2;
    }
    if (lsxforge::PreflightApplies(resolution.pipeline)) {
        lsxforge::PreflightRequest pf;
        pf.input = input_path;
        pf.output = output_path;
        pf.pipeline = resolution.pipeline;
        pf.codec = codec_profile;
        // An explicit --codec-profile already required a manifest row above
        // (only the registry knows where a store artifact belongs), so
        // --allow-unregistered cannot admit one there: the combination never
        // reaches this call.
        pf.allow_unregistered = absl::GetFlag(FLAGS_allow_unregistered);
        pf.force = absl::GetFlag(FLAGS_force);
        const lsxforge::PreflightPlan plan = lsxforge::RunPreflight(pf);
        for (const auto &issue : plan.issues) {
            const std::string msg =
                absl::StrCat("preflight [", issue.code, "]: ", issue.detail);
            switch (issue.severity) {
            case lsxforge::PreflightIssue::Severity::kRefusal:
                lsxcommon::log::error(msg);
                break;
            case lsxforge::PreflightIssue::Severity::kWarning:
                lsxcommon::log::warn(msg);
                break;
            case lsxforge::PreflightIssue::Severity::kNote:
                lsxcommon::log::info(msg);
                break;
            }
        }
        if (plan.verdict != lsxforge::PreflightVerdict::kOk ||
            absl::GetFlag(FLAGS_plan)) {
            if (plan.verdict == lsxforge::PreflightVerdict::kOk)
                lsxcommon::log::info(absl::StrFormat(
                    "plan: %s -> %s pipeline=%s profile=%s source=%.1f GiB "
                    "estimate=%.1f GiB last-tree=%.1f GiB free=%.1f GiB",
                    plan.model_type, plan.target_dir, plan.pipeline,
                    plan.profile, plan.source_bytes / 1073741824.0,
                    plan.artifact_estimate / 1073741824.0,
                    plan.measured_tree / 1073741824.0,
                    plan.free_bytes / 1073741824.0));
            lsxcommon::Core::Shutdown();
            return plan.verdict == lsxforge::PreflightVerdict::kOk ? 0 : 2;
        }
    }

    lsxcommon::log::info(absl::StrFormat("Converting model: %s -> %s", input_path, output_path));

    // Every conversion branch returns through here, so the artifact emitter
    // runs exactly once, only on success, instead of at 40 separate `return 0`
    // sites that would each have to remember it.
    //
    // A tree without artifact.fb is NOT a product (design §0.2): if the emitter
    // fails, the conversion fails, and the exit code says so.
    const auto finish = [&](int rc) {
        if (rc != 0) {
            lsxcommon::Core::Shutdown();
            return rc;
        }
        // Every conversion publishes an artifact — a tree without artifact.fb
        // is not a product (design §0.2) and cannot be loaded. A flagless run
        // used to return here and leave exactly such a tree behind.
        std::string err;
        // The tree was written by THIS process, so the ledger it recorded holds
        // the digests and the classification facts for most of these files: the
        // scan then does not re-read what it just wrote (measured 2026-12-03:
        // that second pass is the whole artifact — 586 GB on the Ergo tree).
        // A file touched since its rename misses and is read normally, and the
        // verdict comes from the same rule either way.
        const auto scan = lsx::storage::ScanArtifactTree(
            output_path, &lsx::storage::ProcessWriteLedger());
        if (!scan.ok) {
            for (const auto &msg : scan.problems)
                lsxcommon::log::error("artifact scan: " + msg);
            lsxcommon::log::error(
                "artifact scan failed: the converted tree is not a valid "
                "artifact (nothing was published)");
            lsxcommon::Core::Shutdown();
            return 1;
        }

        // Cross-check: the profile says what the converter MEANT to write, the
        // scan says what it DID write. Two independent inputs, so a
        // disagreement is a real finding rather than a restatement.
        uint64_t promised = 0;
        for (const auto &plane :
             lsxforge::DeclaredPlanes(codec_profile,
                                      lsxforge::PipelineKindOf(resolution.pipeline),
                                      1, lsxforge::PipelineKeepsFp8(resolution.pipeline)))
            promised |= plane.codec_bit;
        if (promised != 0 &&
            (scan.mask & ~promised) != 0) {
            lsxcommon::log::error(absl::StrFormat(
                "codec profile %s promised codecs %llu but the tree holds more "
                "(%llu): the converter wrote a plane the profile does not "
                "declare",
                lsxforge::CodecProfileName(codec_profile),
                static_cast<unsigned long long>(promised),
                static_cast<unsigned long long>(scan.mask)));
            lsxcommon::Core::Shutdown();
            return 1;
        }

        // Identity was resolved from the manifest before the conversion ran, so
        // it cannot disagree with the directory the converter just wrote into.
        lsx::storage::ArtifactSpec spec;
        spec.model_type = codec_identity.model_type;
        spec.family = codec_identity.family;
        spec.org = codec_identity.org;
        spec.model_dir = codec_identity.model_dir;
        spec.profile = codec_profile_name;
        spec.model_name = codec_identity.model_type;
        spec.source_dir = std::filesystem::path(input_path).filename().string();
        spec.target_id = lsxcommon::hw::ActiveTarget().Id();
        // Per-layer map, straight from the scan: `scan.layer_codec[i]` is the
        // codec set of layer i, derived from that layer's own files. Repeating
        // the tree mask once per layer was a lie for a mixed tree (Inkling ships
        // NVFP4 and MXFP8 layers in one artifact) and the six readers of this
        // map ask "which codec is layer N?" — so the answer has to be per layer.
        const int layers = std::max(1, scan.layer_count);
        spec.layer_codec = scan.layer_codec;
        spec.layer_codec.resize(static_cast<size_t>(layers), 0);
        for (auto &entry : spec.layer_codec) {
            // A layer no file mentions carries the tree mask: a tree with no
            // per-layer naming (one flat file) still has one codec.
            if (entry == 0) entry = scan.mask;
        }
        spec.layer_count = layers;
        for (const auto &p : scan.planes)
            spec.planes.push_back({p.role, p.codec_bit, p.path, p.bytes,
                                   std::vector<uint8_t>(p.sha256.begin(),
                                                        p.sha256.end())});
        // The chat template and the raw tokenizer.json are Hugging-Face INPUTS:
        // no converter writes them into its output (it derives the two tokenizer
        // arrows instead), so looking only under the artifact path found nothing
        // on every real tree and invariant 5's "the artifact is self-sufficient"
        // (design §1.5, §2.4.2) stayed unimplemented while EmitArtifact's copy
        // step sat there unexercised. Source first, then output, so a converter
        // that does write one still wins over the checkpoint's copy.
        const auto sidecar = [&](const char *name) -> std::string {
            for (const auto &dir : {input_path, output_path}) {
                const auto p = std::filesystem::path(dir) / name;
                if (std::filesystem::is_regular_file(p)) return p.string();
            }
            return {};
        };
        spec.chat_template_src = sidecar("chat_template.jinja");
        spec.tokenizer_json_src = sidecar("tokenizer.json");
        // A checkpoint may carry the template INSIDE tokenizer_config.json with
        // no .jinja beside the weights (microsoft/phi-4 is this shape), and then
        // the copy above still finds nothing. The template is the checkpoint's
        // own, so recording it is provenance, not invention (design §1.5).
        if (spec.chat_template_src.empty())
            spec.chat_template_text = lsxforge::ChatTemplateFromTokenizerConfig(
                std::filesystem::path(input_path) / "tokenizer_config.json");

        const uint64_t mask = lsx::storage::EmitArtifact(spec, output_path, &err);
        if (mask == 0) {
            lsxcommon::log::error("artifact.fb emission failed: " + err);
            lsxcommon::Core::Shutdown();
            return 1;
        }
        lsxcommon::log::info(absl::StrFormat(
            "artifact.fb written: profile=%s mask=%llu planes=%zu "
            "(scan: %lld files, %lld from the write ledger, %d threads)",
            spec.profile.c_str(), static_cast<unsigned long long>(mask),
            spec.planes.size(),
            static_cast<long long>(scan.files_classified),
            static_cast<long long>(scan.files_from_ledger),
            scan.threads_used));
        lsxcommon::Core::Shutdown();
        return 0;
    };

    switch (resolution.pipeline) {
    case lsxforge::Pipeline::kVramRecompute: {
        // Detect the converted format from the index and dispatch to the
        // matching family recompute.
        namespace fs = std::filesystem;
        auto idx = fs::path(output_path) / "model.index.json";
        std::ifstream f(idx);
        if (!f) {
            lsxcommon::log::error(absl::StrFormat("model.index.json not found under %s", output_path));
            return finish(1);
        }
        std::string json((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());
        arrow::Status st = arrow::Status::Invalid("unknown index format");
        // GLM-5.3-Flash shares the "logestix-glm" prefix with GLM-5.2 but not
        // its geometry (hybrid KDA + DSA MLA): the 5.2 estimate reads
        // kv_a_proj_with_mqa as the KV width and under-reports by ~28x, so the
        // flash tag has to win the dispatch.
        if (json.find("logestix-glm5next") != std::string::npos)
            st = lsxcommon::glm_moe_flash::RecomputeGlmFlashVram(input_path,
                                                                 output_path);
        else if (json.find("logestix-glm") != std::string::npos)
            st = lsxcommon::glm::RecomputeGlmVram(input_path, output_path);
        else if (json.find("logestix-qwen") != std::string::npos)
            st = lsxcommon::qwen::RecomputeQwenVram(input_path, output_path);
        else if (json.find("logestix-phi") != std::string::npos)
            st = lsxcommon::phi::RecomputePhiVram(input_path, output_path);
        else if (json.find("\"model\": \"Nanbeige4.3-3B\"") != std::string::npos)
            st = lsxcommon::nanbeige::RecomputeNanbeigeVram(input_path,
                                                           output_path);
        else if (json.find("logestix-dory") != std::string::npos)
            st = lsxcommon::dory::RecomputeDoryVram(input_path, output_path);
        // cosmos writes no format tag (layout 2 + model name is the identity),
        // so the dispatch is on the index's `model` field, which the converter
        // pins to "Cosmos3-Edge".
        else if (json.find("\"model\": \"Cosmos3-Edge\"") != std::string::npos)
            st = lsxcommon::cosmos::RecomputeCosmosVram(input_path, output_path);
        else if (json.find("\"model\": \"Nemotron-3.5-Decision-8B\"") !=
                 std::string::npos)
            st = lsxcommon::nemotron_decision::RecomputeNemotronDecisionVram(
                input_path, output_path);
        else
            st = lsxcommon::RecomputeVramBlock(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("VRAM recompute failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info(absl::StrFormat("VRAM recompute complete -> %s", idx.string()));
        return finish(0);
    }

    case lsxforge::Pipeline::kDeepseekNvfp4: {
        lsxcommon::log::info(absl::StrFormat(
            "DeepSeek NVFP4 repack (logestix-v1 -> v1-nvfp4): %s -> %s",
            input_path, output_path));
        auto st = lsxcommon::deepseek::RepackDeepseekExpertsNvfp4(
            input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("DeepSeek NVFP4 repack failed: %s",
                                st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("DeepSeek NVFP4 repack complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kDeepseekV41: {
        lsxcommon::log::info(absl::StrFormat(
            "DeepSeek-V4.1-Flash conversion (%s -> %s)", input_path,
            output_path));
        auto st = lsxcommon::deepseek_v41::ConvertDeepSeekV41Model(
            input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "DeepSeek-V4.1-Flash conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("DeepSeek-V4.1-Flash conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kDeepseekPro: {
        lsxcommon::log::info(absl::StrFormat(
            "DeepSeek-V4-Pro-0813 conversion (%s -> %s)", input_path,
            output_path));
        auto st = lsxcommon::deepseek_pro::ConvertDeepSeekProModel(
            input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "DeepSeek-V4-Pro-0813 conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("DeepSeek-V4-Pro-0813 conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kRepackShared: {
        lsxcommon::log::info(absl::StrFormat("Re-packing shared experts from %s ...", input_path));
        auto st = lsxcommon::RepackSharedExperts(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("Shared experts re-pack failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Shared experts re-pack complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kRepackRouted: {
        lsxcommon::log::info(absl::StrFormat("Re-packing routed experts (fp4 passthrough) from %s ...",
                     input_path));
        auto st = lsxcommon::RepackRoutedExperts(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("Routed experts re-pack failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Routed experts re-pack complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kTokenizer: {
        namespace fs = std::filesystem;
        auto tokenizer_json = fs::path(input_path) / "tokenizer.json";
        auto pinned_dir = fs::path(input_path) / "pinned";
        fs::create_directories(pinned_dir);
        lsxcommon::log::info(absl::StrFormat("Building tokenizer Arrow files from %s", tokenizer_json.string()));
        // `--tokenizer <dir> --minimax` rebuilds MiniMax-M3's tokenizer with
        // ITS policy (no auto-BOS, Llama-3/o200k pre-tokenizer, literal
        // markers); the plain form keeps the legacy defaults for every other
        // family.
        lsxcommon::TokenizerSpecialPolicy tok_policy;
        if (flags.step) {
            // Step-5: the template spells BOS out as text; the pre-tokenizer
            // is the DeepSeek three-stage Sequence (digits + CJK isolated,
            // then the six-alternative main pattern) -> WordStream / kind 0.
            tok_policy.bos_id = -1;
            tok_policy.pretokenizer = 0;
        }
        if (flags.hy || flags.hy_simulmt) {
            // Hy-Memory: no auto-BOS (the template spells it out), the
            // digit-run/CJK/6-alternative pre-tokenizer, and a vocabulary that
            // deliberately lacks the CR and UTF-8-illegal-lead-byte tokens.
            tok_policy.bos_id = -1;
            tok_policy.pretokenizer = 0;
            tok_policy.drop_unmapped_bytes = 1;
            const auto cfgp = fs::path(input_path) / "config.json";
            if (fs::exists(cfgp)) {
                std::ifstream cf(cfgp);
                std::stringstream cs;
                cs << cf.rdbuf();
                simdjson::ondemand::parser p2;
                simdjson::padded_string pad(cs.str());
                simdjson::ondemand::document doc;
                if (p2.iterate(pad).get(doc) == simdjson::SUCCESS) {
                    simdjson::ondemand::object root;
                    if (doc.get_object().get(root) == simdjson::SUCCESS) {
                        int64_t v = -1;
                        if (root["eos_token_id"].get_int64().get(v) ==
                            simdjson::SUCCESS)
                            tok_policy.eos_id = static_cast<int32_t>(v);
                        if (root["pad_token_id"].get_int64().get(v) ==
                            simdjson::SUCCESS)
                            tok_policy.pad_id = static_cast<int32_t>(v);
                    }
                }
            }
        }
        if (flags.beam) {
            // Beam: no auto-BOS (Harmony spells <|start|> out) and the
            // Qwen2/3 single-run pre-tokenizer (kind 6).
            tok_policy.bos_id = -1;
            tok_policy.pretokenizer = 4;
        }
        if (flags.flint) {
            // Flint: no auto-BOS (its template spells the marker out) and the
            // 3-split digit/CJK + o200k case-run pre-tokenizer (kind 4).
            tok_policy.bos_id = -1;
            tok_policy.pretokenizer = 2;
            const auto cfgp = fs::path(input_path) / "config.json";
            if (fs::exists(cfgp)) {
                std::ifstream cf(cfgp);
                std::stringstream cs;
                cs << cf.rdbuf();
                simdjson::ondemand::parser p3;
                simdjson::padded_string pad3(cs.str());
                simdjson::ondemand::document doc3;
                if (p3.iterate(pad3).get(doc3) == simdjson::SUCCESS) {
                    simdjson::ondemand::object root;
                    if (doc3.get_object().get(root) == simdjson::SUCCESS) {
                        int64_t v = -1;
                        if (root["eos_token_id"].get_int64().get(v) ==
                            simdjson::SUCCESS)
                            tok_policy.eos_id = static_cast<int32_t>(v);
                        else if (auto arr = root["eos_token_id"].get_array();
                                 arr.error() == simdjson::SUCCESS)
                            for (auto e : arr.value())
                                if (e.get_int64().get(v) == simdjson::SUCCESS) {
                                    tok_policy.eos_id = static_cast<int32_t>(v);
                                    break;
                                }
                        if (root["pad_token_id"].get_int64().get(v) ==
                            simdjson::SUCCESS)
                            tok_policy.pad_id = static_cast<int32_t>(v);
                    }
                }
            }
        }
        if (flags.qwen || flags.qwen35moe || flags.qwen36moe ||
            flags.qwen38flashnext || flags.qwen4moe || flags.ornith) {
            // Qwen3.5/3.6/3.8 + Ornith: ONE Split stage, \p{L}\p{M} letter
            // runs (Han is not isolated), one digit per number word.
            // tokenizer_kind 7.
            tok_policy.pretokenizer = 5;
        }
        if (flags.glm || flags.glmloop || flags.glmflash || flags.phi || flags.granite_switch) {
            // GLM / phi-4 / Granite-Switch: one stage, digit groups of <= 3,
            // standalone contraction. tokenizer_kind 8.
            tok_policy.pretokenizer = 6;
        }
        if (flags.nemotron_decision) {
            // Nemotron Decision: byte-level BPE with the MistralWordStream
            // pre-tokenizer (kind 9) and no auto-BOS.
            tok_policy.pretokenizer = 7;
            tok_policy.bos_id = -1;
        }
        if (flags.nemotron_cascade) {
            // Nemotron-Labs-Cascade: same MistralWordStream pre-tokenizer,
            // but its tokenizer.json post_processor prepends `<s>`.
            tok_policy.pretokenizer = 7;
            tok_policy.prepend_bos = 1;
        }
        if (flags.mistral || flags.nemotron || flags.nemotron_nvfp4 ||
            flags.dory) {
            // Mistral-Small-4 / Nemotron: o200k case runs WITHOUT a
            // contraction suffix, one digit, [\r\n/]* after punctuation.
            // tokenizer_kind 9.
            tok_policy.pretokenizer = 7;
        }
        if (flags.gemma4 || flags.gemma4dense) {
            // Gemma-4: raw-text BPE from tokenizer.json (kind 11).
            tok_policy.pretokenizer = 9;
        }
        if (flags.ling || flags.ling_flash) {
            // Ling: one letter run with an optional prefix, ONE digit per
            // number word, apostrophe contractions and a punctuation run.
            // tokenizer_kind 5.
            tok_policy.pretokenizer = 3;
        }
        if (flags.gigachat || flags.gigachat4 || flags.gigachat4_708b) {
            // GigaChat3.5 / GigaChat4: the Llama-3/o200k 7-alternative case-run pattern
            // (contraction suffix, \p{N}{1,3}, CJK inside the letter runs).
            // tokenizer_kind 3; `<s>`/`</s>`/pad resolve from
            // tokenizer_config.json. The chat framing prepends the single BOS.
            tok_policy.pretokenizer = 1;
        }
        if (flags.granite) {
            // Granite-4.2: original GPT-2 ByteLevel pattern (case-sensitive
            // contractions, unbounded runs). tokenizer_kind 10.
            tok_policy.pretokenizer = 8;
        }
        if (flags.minimax || flags.minimax_flash) {
            tok_policy.bos_id = -1;
            tok_policy.pretokenizer = 1;
            const auto gen = fs::path(input_path) / "generation_config.json";
            if (fs::exists(gen)) {
                std::ifstream gf(gen);
                std::stringstream gs;
                gs << gf.rdbuf();
                simdjson::ondemand::parser p;
                simdjson::padded_string pad(gs.str());
                simdjson::ondemand::document doc;
                if (p.iterate(pad).get(doc) == simdjson::SUCCESS) {
                    simdjson::ondemand::object root;
                    if (doc.get_object().get(root) == simdjson::SUCCESS) {
                        int64_t v = -1;
                        if (root["eos_token_id"].get_int64().get(v) ==
                            simdjson::SUCCESS)
                            tok_policy.eos_id = static_cast<int32_t>(v);
                        if (root["pad_token_id"].get_int64().get(v) ==
                            simdjson::SUCCESS)
                            tok_policy.pad_id = static_cast<int32_t>(v);
                    }
                }
            }
        }
        auto st = lsxcommon::BuildTokenizerArrowFiles(tokenizer_json.string(),
                                                      pinned_dir, tok_policy);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("Tokenizer build failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info(absl::StrFormat("Tokenizer Arrow files complete -> %s", pinned_dir.string()));
        return finish(0);
    }

    case lsxforge::Pipeline::kGlmLoop: {
        lsxcommon::log::info("GLM-5.4 (Loop Transformer) pipeline");
        auto st = lsxcommon::glm_moe_loop::ConvertGlmLoopModel(input_path,
                                                               output_path);
        if (!st.ok()) {
            lsxcommon::log::error("GLM-5.4 conversion failed: " +
                                  st.ToString());
            return finish(1);
        }
        lsxcommon::log::info("GLM-5.4 conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kGlmFlash: {
        lsxcommon::log::info("GLM-5.3-Flash pipeline (unified logestix layout)");
        auto st = lsxcommon::glm_moe_flash::ConvertGlm5NextModel(input_path,
                                                                 output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                "GLM-5.3-Flash conversion failed: " + st.ToString());
            return finish(1);
        }
        lsxcommon::log::info("GLM-5.3-Flash conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kGranite: {
        lsxcommon::log::info("Granite-4.2-30B pipeline (logestix-granite layout)");
        auto st = lsxcommon::granite::ConvertGraniteModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("Granite conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Granite conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kGraniteSwitch: {
        lsxcommon::log::info(
            "Granite-Switch 4.1 pipeline (logestix-granite-switch layout)");
        auto st = lsxcommon::granite_switch::ConvertGraniteSwitchModel(
            input_path, output_path, codec_profile);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("Granite-Switch conversion failed: %s",
                                st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Granite-Switch conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kPhi: {
        lsxcommon::log::info("phi-4 pipeline (logestix-phi layout)");
        auto st = lsxcommon::phi::ConvertPhiModel(input_path, output_path,
                                                  codec_profile);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("phi conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("phi conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kNanbeige: {
        lsxcommon::log::info("Nanbeige4.3-3B looped dense pipeline");
        auto st = lsxcommon::nanbeige::ConvertNanbeigeModel(
            input_path, output_path, codec_profile);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("nanbeige conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("nanbeige conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kDory: {
        lsxcommon::log::info(
            "NVIDIA-Nemotron-Labs-Dory1.0-4B pipeline (logestix-dory-nvfp4 "
            "layout)");
        auto st = lsxcommon::dory::ConvertDoryModel(input_path, output_path,
                                                    codec_profile);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("dory conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("dory conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kCosmos: {
        lsxcommon::log::info(
            "Cosmos3-Edge text-tower pipeline (und pathway only; gen/vision/"
            "VAE stripped and counted)");
        // The residual plane is a PER-MODEL conversion choice, taken from the
        // manifest row: a 4-bit-only body is not enough for this checkpoint on
        // Blackwell (measured: the 4-bit tree answers `, which, no,,-but` where
        // the bf16 tree of the same source answers `The capital of France is
        // Paris.`), and the second plane costs the projection bytes again while
        // the edges stay FP16 in both profiles.
        // DEPTH 1 (the canonical single residual). Depth 2 was built, tested and
        // MEASURED on this checkpoint before being rejected: the third plane cuts
        // the per-projection weight error 10x (relL2 0.0088 -> 0.0009) but moves
        // the model's logits cosine against bf16 by 0.99495 -> 0.99511 (teacher-
        // forced 0.998216 -> 0.998237), because the floor is the FP16
        // representation of the DEQUANTIZED weight, not the plane count. It costs
        // +0.84 GiB and one more GEMV pass per projection for that. Numbers and
        // the experiment: docs/model-reports/2026-11-29-Cosmos3-Edge.md §2.
        lsxcommon::cosmos::CosmosConvertOptions cosmos_opts;
        if (const auto ident = lsxforge::ModelIdentityFor(input_path);
            ident && ident->convert_residual_plane) {
            cosmos_opts.residual_plane =
                lsxcommon::cosmos::CosmosResidualPlacement::kAttnAndMlp;
            cosmos_opts.residual_planes = 1;
        }
        lsxcommon::log::info(absl::StrFormat(
            "cosmos residual plane: %s x%d",
            lsxcommon::cosmos::CosmosResidualPlacementName(
                cosmos_opts.residual_plane),
            cosmos_opts.residual_plane ==
                    lsxcommon::cosmos::CosmosResidualPlacement::kNone
                ? 0
                : cosmos_opts.residual_planes));
        auto st = lsxcommon::cosmos::ConvertCosmosModel(
            input_path, output_path, codec_profile, cosmos_opts);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("cosmos conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("cosmos conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kNemotronDecision: {
        lsxcommon::log::info(absl::StrFormat(
            "NVIDIA-Nemotron-3.5-Decision-8B pipeline (dense decision "
            "scorer, %s)",
            lsxforge::CodecProfileName(codec_profile)));
        bool residual_plane = false;
        if (const auto ident = lsxforge::ModelIdentityFor(input_path))
            residual_plane = ident->convert_residual_plane;
        auto st = lsxcommon::nemotron_decision::ConvertNemotronDecisionModel(
            input_path, output_path, codec_profile, residual_plane);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "nemotron decision conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("nemotron decision conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kInkling: {        lsxcommon::log::info(
            "Inkling-2-Small pipeline (logestix-inkling-2-small-nvfp4 layout)");
        auto st = lsxcommon::inkling::ConvertInklingModel(input_path,
                                                         output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Inkling-2-Small conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Inkling-2-Small conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kInklingBase: {
        lsxcommon::log::info(
            "Inkling base pipeline (logestix-inkling-nvfp4 layout)");
        auto st = lsxcommon::inkling::base::ConvertInklingBaseModel(
            input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Inkling base conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Inkling base conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kInklingLoop: {
        lsxcommon::log::info(absl::StrFormat(
            "Inkling-2-Mini pipeline (logestix-inkling-2-mini layout, %s)",
            lsxforge::CodecProfileName(codec_profile)));
        auto st = lsxcommon::inkling::ConvertInklingLoopModel(
            input_path, output_path, codec_profile);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Inkling-2-Mini conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Inkling-2-Mini conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kNeutrino: {
        lsxcommon::log::info(absl::StrFormat(
            "Neutrino-2 pipeline (logestix-neutrino-2 layout, %s)",
            lsxforge::CodecProfileName(codec_profile)));
        auto st = lsxcommon::inkling::ConvertNeutrinoModel(
            input_path, output_path, codec_profile);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Neutrino-2 conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Neutrino-2 conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kInklingVarloop: {
        lsxcommon::log::info(
            "TML-d24-varloop-research pipeline "
            "(logestix-inkling-2-varloop layout)");
        auto st = lsxcommon::inkling::ConvertInklingVarloopModel(input_path,
                                                                output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "TML-d24-varloop-research conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("TML-d24-varloop-research conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kNibbling: {
        lsxcommon::log::info(
            "Nibbling pipeline (logestix-nibbling-nvfp4 layout)");
        auto st = lsxcommon::inkling::ConvertNibblingModel(input_path,
                                                           output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Nibbling conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Nibbling conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kMuse: {
        lsxcommon::log::info(
            "Muse-Glimmer-30B pipeline (logestix-muse-nvfp4 layout)");
        auto st = lsxcommon::muse_dense::ConvertMuseDenseModel(input_path,
                                                              output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Muse-Glimmer conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Muse-Glimmer conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kKimiK3: {
        lsxcommon::log::info(
            "Kimi-K3 pipeline (logestix-kimi-k3-nvfp4 layout)");
        auto st = lsxcommon::kimi_k3::ConvertKimiK3Model(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("Kimi-K3 conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Kimi-K3 conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kKimiK31Pro: {
        lsxcommon::log::info(
            "Kimi-K3.1-Pro pipeline (logestix-kimi-k31-pro-nvfp4 layout, "
            "Gated DSA indexer on every full-attention layer)");
        auto st = lsxcommon::kimi_pro::ConvertKimiK31ProModel(input_path,
                                                             output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Kimi-K3.1-Pro conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Kimi-K3.1-Pro conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kAlice: {
        lsxcommon::log::info(
            "AliceAI-Foundation pipeline (logestix-alice-nvfp4 layout)");
        auto st = lsxcommon::alice::ConvertAliceModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("Alice conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Alice conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kXing: {
        lsxcommon::log::info(
            "Xing4.0-29B-A4B pipeline (logestix-xing-nvfp4 layout)");
        auto st = lsxcommon::xing::ConvertXingModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("Xing conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Xing conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kMistral: {
        lsxcommon::log::info(
            "Mistral-Small-4-119B-2603 pipeline (logestix-mistral-nvfp4 layout)");
        auto st = lsxcommon::mistral_moe::ConvertMistralModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("Mistral conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Mistral conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kMinimaxFlash: {
        lsxcommon::log::info(
            "MiniMax-M3.1-Flash pipeline (logestix-minimax-nvfp4 layout, "
            "MXFP8 dense + NVFP4 experts, MSA throughout)");
        auto st = lsxcommon::minimax::ConvertMinimaxFlashModel(input_path,
                                                               output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "MiniMax-M3.1-Flash conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("MiniMax-M3.1-Flash conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kMinimax: {
        lsxcommon::log::info(
            "MiniMax-M3 pipeline (logestix-minimax-nvfp4 layout)");
        auto st = lsxcommon::minimax::ConvertMinimaxMoeModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("MiniMax conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("MiniMax conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kMellum: {
        lsxcommon::log::info(
            "Mellum2-12B-A2.5B-Thinking pipeline (logestix-mellum-nvfp4 layout)");
        auto st = lsxcommon::mellum::ConvertMellumModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("mellum conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("mellum conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kZaya: {
        lsxcommon::log::info(
            "Zyphra ZAYA1.5-8B-Diffusion pipeline (logestix-zaya-nvfp4 or "
            "int8-w8a16 layout)");
        auto st = lsxcommon::zaya::ConvertZayaModel(input_path, output_path,
                                                     codec_profile);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("zaya conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("zaya conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kZonos: {
        lsxcommon::log::info(
            "Zyphra ZONOS3-Small pipeline (logestix-zonos3-nvfp4 layout)");
        auto st = lsxcommon::zonos::ConvertZonosMoeModel(input_path,
                                                         output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("zonos conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("zonos conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kFlint: {
        lsxcommon::log::info("Recursive Flint pipeline (logestix-flint-nvfp4 layout)");
        auto st = lsxcommon::flint::ConvertFlintModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("flint conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("flint conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kBeam: {
        lsxcommon::log::info(
            "Beam-1.0-501B-A23B pipeline (logestix-beam-nvfp4 layout)");
        auto st = lsxcommon::beam::ConvertBeamModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("beam conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("beam conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kLing: {
        lsxcommon::log::info(
            "Ling-3.1-flash pipeline (logestix-ling-nvfp4 layout)");
        auto st = lsxcommon::ling::ConvertLingModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("ling conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Ling conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kLingFlash: {
        lsxcommon::log::info(
            "Ling-3.3-flash pipeline (logestix-ling-flash-nvfp4 layout)");
        lsxcommon::ling_flash::LingFlashConvertOptions opts;
        if (const auto ident = lsxforge::ModelIdentityFor(input_path))
            opts.residual_plane = ident->convert_residual_plane;
        auto st = lsxcommon::ling_flash::ConvertLingFlashModel(
            input_path, output_path, opts);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Ling-3.3-flash conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Ling-3.3-flash conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kMistralLarge4: {
        lsxcommon::log::info(
            "Mistral-Large-4-1T-A52B pipeline "
            "(logestix-mistral-large4-nvfp4 layout)");
        auto st = lsxcommon::mistral_large4::ConvertMistralLarge4Model(
            input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Mistral-Large-4 conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Mistral-Large-4 conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kMistralNano: {
        lsxcommon::log::info(
            "NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) pipeline "
            "(logestix-mistral5-nano-nvfp4 layout)");
        auto st = lsxcommon::mistral_nano::ConvertMistralNanoModel(
            input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Mistral 5 Nano conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Mistral 5 Nano conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kMistralFlash: {
        lsxcommon::log::info(
            "NemoChonk-Flash-422B-A24B-Preview (Mistral 5 Flash) pipeline "
            "(logestix-mistral5-flash-nvfp4 layout)");
        auto st = lsxcommon::mistral_flash::ConvertMistralFlashModel(
            input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Mistral 5 Flash conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Mistral 5 Flash conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kStep: {
        lsxcommon::log::info(
            "Step-5-Preview pipeline (logestix-step5-nvfp4 layout)");
        auto st = lsxcommon::step::ConvertStepMoeModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("Step-5 conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Step-5 conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kHy4Flash: {
        lsxcommon::log::info(
            "Hy4-flash pipeline (logestix-hy4-nvfp4 layout; Engram/ViT/DFly "
            "stripped and counted)");
        lsxcommon::hy4::Hy4ConvertOptions hy4_opts;
        if (const auto ident = lsxforge::ModelIdentityFor(input_path)) {
            hy4_opts.residual_plane = ident->convert_residual_plane;
            hy4_opts.model_name = ident->model_dir;
            hy4_opts.model_type = ident->model_type;
        }
        lsxcommon::log::info(absl::StrFormat(
            "hy4 residual plane: %s",
            hy4_opts.residual_plane ? "on (resident dense base+res)"
                                    : "off (4-bit only)"));
        auto st = lsxcommon::hy4::ConvertHy4FlashModel(
            input_path, output_path, hy4_opts);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("hy4-flash conversion failed: %s",
                                st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("hy4-flash conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kHySimulMT: {
        lsxcommon::log::info(
            "Hy-SimulMT-30B-A3B pipeline (logestix-hy-simulmt-nvfp4 layout)");
        auto st = lsxcommon::hy_simulmt::ConvertHySimulMTModel(input_path,
                                                               output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Hy-SimulMT conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Hy-SimulMT conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kErgo: {
        lsxcommon::log::info("Ergo pipeline (ergo NVFP4 layout)");
        auto st = lsxcommon::ergo::ConvertErgoModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("Ergo conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Ergo conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kHy: {
        lsxcommon::log::info(
            "Hy-Memory-30B-A3B pipeline (logestix-hy-nvfp4 layout)");
        auto st = lsxcommon::hy::ConvertHyMoeModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("Hy-Memory conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Hy-Memory conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kGemma4Dense: {
        // The residual plane is a PER-MODEL conversion choice, taken from the
        // manifest row: one converter serves both dense Gemma-4 sizes and the
        // plane's cost is proportional to the model (+5.7 GB at 12B, fits; ~+17 GB
        // at 31B, 33.7 GiB, does not). A model with no manifest row cannot be
        // converted through the codec-profile path anyway, so the lookup being
        // empty here means "not identified" and the safe 4-bit default applies.
        lsxcommon::gemma_dense::GemmaDenseConvertOptions gd_opts;
        if (const auto ident = lsxforge::ModelIdentityFor(input_path))
            gd_opts.residual_plane = ident->convert_residual_plane;
        // The profile is the one resolved and validated above (`kDefault`
        // resolves to nvfp4, so a flagless run is unchanged). One converter
        // writes both products of the row; `bf16` was refused before this point.
        gd_opts.profile = codec_profile;
        lsxcommon::log::info(absl::StrFormat(
            "Gemma-4 dense pipeline (logestix-gemma-dense layout), profile: %s, "
            "residual plane: %s",
            lsxforge::CodecProfileName(codec_profile),
            gd_opts.residual_plane ? "attn+mlp" : "none (4-bit only)"));
        auto st = lsxcommon::gemma_dense::ConvertGemmaDenseModel(
            input_path, output_path, gd_opts);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("Gemma-4 dense conversion failed: %s",
                                st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Gemma-4 dense conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kGemma4: {
        // Per-checkpoint conversion choices, taken from the manifest row (like
        // the dense sibling): the residual plane doubles the attn + dense-MLP
        // bytes, so it is a measured decision per member, and the index records
        // the checkpoint's own name rather than the family's first member.
        lsxcommon::gemma::GemmaConvertOptions g_opts;
        if (const auto ident = lsxforge::ModelIdentityFor(input_path)) {
            g_opts.residual_plane = ident->convert_residual_plane;
            g_opts.model_name = ident->model_dir;
        }
        lsxcommon::log::info(absl::StrFormat(
            "Gemma-4 pipeline (logestix-gemma layout), residual plane: %s",
            g_opts.residual_plane ? "attn+mlp" : "none (4-bit only)"));
        auto st = lsxcommon::gemma::ConvertGemmaModel(input_path, output_path,
                                                      g_opts);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("Gemma conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Gemma conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kNemotron: {
        lsxcommon::log::info(
            "Nemotron-3.5-Lightning pipeline (unified logestix layout)");
        auto st = lsxcommon::nemotron_moe::ConvertNemotronModel(input_path,
                                                                output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("Nemotron conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Nemotron conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kNemotronCascade: {
        lsxcommon::log::info(
            "Nemotron-Labs-Cascade-3-30B-A3B pipeline (unified logestix "
            "layout; native Cascade framing/tokenizer)");
        auto st = lsxcommon::nemotron_cascade::ConvertNemotronCascadeModel(
            input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Nemotron-Cascade conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Nemotron-Cascade conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kNemotronUltra: {
        lsxcommon::log::info(
            "NVIDIA-Nemotron-3-Ultra-550B-A55B pipeline (unified logestix "
            "layout; grouped router, latent MoE)");
        // --layers a:b converts a slice and marks the tree partial, so a killed
        // 275 GB run resumes at the next layer instead of from zero.
        lsxcommon::nemotron_ultra::ConversionWindow window;
        {
            std::string range_err;
            if (!lsxforge::ParseLayerWindow(layers, window.first_layer,
                                            window.last_layer, range_err)) {
                lsxcommon::log::error(range_err);
                return finish(1);
            }
        }
        auto st = lsxcommon::nemotron_ultra::ConvertNemotronUltraModel(
            input_path, output_path, window);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Nemotron-Ultra conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Nemotron-Ultra conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kNemotronNvfp4: {
        lsxcommon::log::info(
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 pipeline "
            "(pre-quantized ModelOpt source -> unified logestix layout)");
        auto st = lsxcommon::nemotron_nvfp4::ConvertNemotronNvfp4Model(
            input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Nemotron-NVFP4 conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Nemotron-NVFP4 conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kGigachat: {
        lsxcommon::log::info(
            "GigaChat3.5-432B-A28B-Reasoning pipeline (unified logestix layout)");
        auto st = lsxcommon::gigachat::ConvertGigaChatModel(input_path,
                                                            output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("GigaChat conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("GigaChat conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kGigachat4: {
        lsxcommon::log::info(
            "GigaChat4-37B-A4B pipeline (unified logestix layout)");
        auto st = lsxcommon::gigachat4::ConvertGigaChat4Model(input_path,
                                                             output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "GigaChat4 conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("GigaChat4 conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kGigachat4_708B: {
        lsxcommon::log::info(
            "GigaChat4-708B-A41B pipeline (unified logestix layout)");
        auto st = lsxcommon::gigachat4_708b::ConvertGigaChat4_708BModel(
            input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "GigaChat4-708B conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("GigaChat4-708B conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kGigachatOmni: {
        lsxcommon::log::info(
            "GigaChat3.5-Omni-432B-A28B text tower (unified logestix layout; "
            "vision/audio towers counted as ballast, never written)");
        auto st = lsxcommon::gigachat::ConvertGigaChatOmniModel(input_path,
                                                               output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "GigaChat-Omni conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("GigaChat-Omni conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kMimo: {
        lsxcommon::log::info(
            "MiMo-V2.6-Flash-RL pipeline (logestix-mimo-nvfp4 layout)");
        auto st = lsxcommon::mimo::ConvertMiMoModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(
                absl::StrFormat("MiMo conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("MiMo conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kQwen38FlashNext: {
        lsxcommon::log::info("Qwen3.8-Flash-Next pipeline (unified logestix layout)");
        auto st = lsxcommon::qwen_moe_exp::ConvertQwen38FlashNextModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("Qwen4-exp conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Qwen4-exp conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kQwen4Moe: {
        lsxcommon::log::info(
            "Qwen4-35B-A3B pipeline (unified logestix layout)");
        auto st = lsxcommon::qwen_moe_v4::ConvertQwen4MoeModel(
            input_path, output_path, codec_profile);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat(
                "Qwen4-MoE conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Qwen4-MoE conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kQwen36Moe: {
        lsxcommon::log::info("Qwen3.6-MoE pipeline (unified logestix layout)");
        auto st = lsxcommon::qwen_moe_36::ConvertQwen36MoeModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("Qwen3.6-MoE conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Qwen3.6-MoE conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kOrnith: {
        lsxcommon::log::info(
            "Ornith-1.5-35B-A3B pipeline (MLX / transformers -> unified "
            "logestix layout)");
        auto st = lsxcommon::ornith::ConvertOrnithMoeModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("Ornith conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Ornith conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kQwen35Moe: {
        lsxcommon::log::info("Qwen3.5-MoE pipeline (unified logestix layout)");
        auto st = lsxcommon::qwen_moe::ConvertQwen35MoeModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("Qwen-MoE conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Qwen-MoE conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kQwenDense: {
        lsxcommon::log::info("Qwen3.5 pipeline (logestix-qwen layout)");
        auto st = lsxcommon::qwen::ConvertQwenModel(input_path, output_path,
                                                    codec_profile);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("Qwen conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Qwen conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kGlm: {
        lsxcommon::log::info("GLM-5.2 pipeline (logestix-glm layout)");
        auto st = lsxcommon::glm::ConvertGlmModel(input_path, output_path);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("GLM conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("GLM conversion complete");
        return finish(0);
    }

    case lsxforge::Pipeline::kKimi: {
        lsxcommon::log::info("Kimi-K2.x pipeline (logestix-kimi layout)");
        lsxcommon::kimi::KimiConvertOptions opts;
        if (const auto ident = lsxforge::ModelIdentityFor(input_path);
            ident && ident->convert_residual_plane) {
            opts.residual_plane = true;
        }
        lsxcommon::log::info(absl::StrCat(
            "Kimi conversion: residual_plane=",
            opts.residual_plane ? "on (resident MLA base+res)" : "off"));
        auto st = lsxcommon::kimi::ConvertKimiModel(input_path, output_path,
                                                    opts);
        if (!st.ok()) {
            lsxcommon::log::error(absl::StrFormat("Kimi conversion failed: %s", st.ToString()));
            return finish(1);
        }
        lsxcommon::log::info("Kimi conversion complete");
        return finish(0);
    }

    default: {
        // Generic safetensors converter (the historical lsxforge path).
        lsxcommon::Converter converter;
        converter.SetInputPath(input_path)
                 .SetOutputPath(output_path)
                 .SetVerbose(true);
        auto status = converter.Run();
        if (!status.ok()) {
            lsxcommon::log::error(absl::StrFormat("Conversion failed: %s", status.ToString()));
            return finish(1);
        }

        lsxcommon::log::info("Conversion complete");
        return finish(0);
    }
    }
}

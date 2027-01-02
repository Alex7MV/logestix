// Perf baseline guard (label "perf", manual command): runs every registry
// model present in the vault and checks the measured t/s against the
// committed reference tests/perf/perf_baselines.json.
//
// Semantics (docs/superpowers/specs/2026-09-11-perf-baseline-design.md):
//   - entry absent or actual > baseline  -> update the reference (INFO);
//   - actual within -3% of baseline      -> pass (run noise);
//   - actual below -3%                   -> FAIL: root-cause the regression,
//     the reference is never rewritten on degradation.
// Baselines are keyed (model_type, gpu_key, os); the measurement protocol
// (prompt, max_gen) is stored inside the entry — a protocol change re-seeds.
#include <catch2/catch_test_macros.hpp>

#include "test_manifest_query_root.h"

#include <ctime>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "lsxcommon/core.h"
#include "lsxcommon/exec_dispatch.h"
#include "lsxcommon/gpu_perf.h"
#include "lsxcommon/gpu_power.h"
#include "lsxcommon/model_engine.h"
#include "lsxcommon/model_factory.h"
#include "lsxcommon/model.h"
#include "lsxcommon/perf_baseline.h"

#ifdef _WIN32
constexpr const char *kThisOs = "windows";
#else
constexpr const char *kThisOs = "linux";
#endif

#ifndef LSX_SOURCE_DIR
#define LSX_SOURCE_DIR "."
#endif

namespace {

namespace fs = std::filesystem;
namespace pb = lsxcommon::perf_baseline;

struct PerfModel {
    const char *model_type;   // the registry's identity: the path resolves from it
    const char *prompt;
    int max_gen;
};

// All vault models that can run on this machine. The qwen3.8-flash-next
// exclusion (conversion OOM) is obsolete since the GenContextBytes cache
// sizing fix (2026-09-12) — the vault loads and benchmarks.
const PerfModel kGemma = {
    "gemma-4-26b-a4b-it",
    "Write a detailed long essay about the history of computing, from "
    "Babbage to modern GPUs.",
    2048};
// Gemma-4-31B-it (dense): the same 2048-token essay protocol.
const PerfModel kGemmaDense = {
    "gemma-4-31b-it",
    "Write a detailed long essay about the history of computing, from "
    "Babbage to modern GPUs.",
    2048};
// Gemma-4-12B-it (dense, `gemma4_unified` wrapper): the same 2048-token essay
// protocol as its siblings. Decode t/s is read-bound for a dense family, so the
// number is a direct function of resident bytes and the number of layers, and
// comparing it against the 31B's 47.6 t/s is only meaningful at the same
// max_gen/prompt pair.
const PerfModel kGemma12B = {
    "gemma-4-12b-it",
    "Write a detailed long essay about the history of computing, from "
    "Babbage to modern GPUs.",
    2048};
// medgemma-2-E4B-it (Gemma-4 "E4B" dense variant): the same 2048-token essay
// protocol. Two mechanisms make its number interesting rather than merely
// scaled: the PLE block adds two small GEMVs per layer (hidden<->256), and the
// 18 KV-shared layers skip their k/v projections entirely, so the resident
// bytes are ~4.2 GB at 4 bits while the per-token read is 24/42 of the
// projections' share. Comparing it against the 12B's 59.85 t/s is only
// meaningful at the same max_gen/prompt pair.
const PerfModel kMedgemmaE4B = {
    "medgemma-2-e4b-it",
    "Write a detailed long essay about the history of computing, from "
    "Babbage to modern GPUs.",
    2048};
// medgemma-2-26B-A4B-it (Gemma-4 MoE variant): the medical sibling of
// gemma-4-26b-a4b-it, i.e. the SAME tower geometry — 30 layers / 2816 wide /
// 128 experts top-8 — so its number is directly comparable with that row's
// 128.25 t/s at the identical protocol, and a divergence there is a regression
// in one of the two, not a property of the checkpoint.
const PerfModel kMedgemma26B = {
    "medgemma-2-26b-a4b-it",
    "Write a detailed long essay about the history of computing, from "
    "Babbage to modern GPUs.",
    2048};
const PerfModel kGlmFlash = {
    "glm-5.3-flash", "The capital of France is", 2048};
// GLM-5.4: 26 prelude + 2 x 28 loop + 24 coda = 106 layer applications per
// token; the routed experts are streamed from the mmap store, so the row is
// the family's loop-aware decode measurement at the canonical protocol.
const PerfModel kGlmLoop = {
    "glm-5.4", "The capital of France is", 2048};
// Same model/protocol with the routed experts computed on the host. The
// host path is bit-exact to the kOff scalar route; the perf row measures the
// DDR5 placement separately from the PCIe-streamed canonical row.
const PerfModel kGlmLoopCpuMoe = {
    "glm-5.4", "The capital of France is", 2048};
// Feynman-0-Flash: the GLM-5.3-Flash sibling (same glm5_next tower geometry,
// BF16 merged-LoRA source → NVFP4 artifact), so the canonical 2048-token
// essay-style protocol and the same short prompt as its parent row.
const PerfModel kFeynman = {
    "feynman-0-flash", "The capital of France is", 2048};
// glm-5.2 and qwen3.5-9b are registered but not present in the local vault:
// their targets SKIP until the model is converted, then seed the reference.
const PerfModel kGlm52 = {
    "glm-5.2", "The capital of France is", 2048};
// Inkling-2-Small: 17B active of 594B, so the per-token expert read dominates
// and the expected band is low. The prompt is the canonical one, like every
// other row.
const PerfModel kInkling = {
    "inkling-2-small", "The capital of France is", 2048};
// Nibbling: same 594B/17B-active tower, all-NVFP4 experts and resident
// NVFP4 base+residual dense projections.
const PerfModel kNibbling = {
    "nibbling", "The capital of France is", 2048};
// Inkling base: 28B active of 952B, so the per-token expert read dominates
// and the expected band is low (~0.5-1.5 t/s, read-bound like the sibling).
const PerfModel kInklingBase = {
    "inkling", "The capital of France is", 2048};
// Inkling-2-Mini: 24 physical layers but 48 applications per token (the middle
// 12 run three times), so its per-token read is the loop core's expert draw
// twice over — the read-bound band of the family, scaled by the loop.
const PerfModel kInklingLoop = {
    "inkling-2-mini", "The capital of France is", 2048};
// Neutrino-2: Fermion Research's QAD release of the same looped tower (same
// 48 layer applications per token) under its own card name and template.
const PerfModel kNeutrino = {
    "neutrino-2", "The capital of France is", 2048};
// TML-d24-varloop-research: the same tower with a runtime-chosen pass count. The
// baseline is seeded at the checkpoint's declared 3 passes (the engine's
// default), so the row is comparable with the fixed-pass sibling's; the report
// carries the 1/3/5-pass sweep.
const PerfModel kInklingVarloop = {
    "tml-d24-varloop-research",
    "The capital of France is", 2048};
const PerfModel kDeepseek = {
    "deepseek-v4-flash", "The capital of France is",
    2048};
const PerfModel kDeepseekV41 = {
    "deepseek-v4.1-flash", "The capital of France is",
    2048};
// The 1017 update of the same checkpoint: identical geometry, re-trained
// weights, so it is measured at the same canonical 2048-token protocol against
// its own row (a shared row would hide whichever of the two got slower).
const PerfModel kDeepseekV41Flash1017 = {
    "deepseek-v4.1-flash-1017",
    "The capital of France is", 2048};
// The 1214 update of the same checkpoint: identical geometry, re-trained
// weights; measured at the same canonical 2048-token protocol against its own
// row so neither sibling can hide the other's regression.
const PerfModel kDeepseekV41Flash1214 = {
    "deepseek-v4.1-flash-1214",
    "The capital of France is", 2048};
const PerfModel kDeepseekPro = {
    "deepseek-v4-pro-0813",
    "The capital of France is", 2048};
const PerfModel kQwen35 = {
    "qwen3.5-35b-a3b", "The capital of France is", 2048};
const PerfModel kQwen36 = {
    "qwen3.6-35b-a3b", "The capital of France is", 2048};
const PerfModel kQwen38 = {
    "qwen3.8-flash-next", "The capital of France is",
    2048};
// The qwen4_moe member. Same canonical protocol (2048 generated tokens) and the
// same control prompt as its sibling, so the two rows are directly comparable.
const PerfModel kQwen4 = {
    "qwen4-35b-a3b", "The capital of France is", 2048};
const PerfModel kKimi = {
    "kimi-k2.7-code", "The capital of France is", 2048};
const PerfModel kKimiK26 = {
    "kimi-k2.6", "The capital of France is", 2048};
const PerfModel kQwen27 = {
    "qwen3.8-27b", "The capital of France is", 2048};
const PerfModel kQwen35_9B = {
    "qwen3.5-9b", "The capital of France is", 2048};
const PerfModel kNemotron = {
    "nemotron-3.5-lightning-30b-a3b", "The capital of France is",
    2048};
const PerfModel kNemotronCascade = {
    "nemotron-labs-cascade-3-30b-a3b", "The capital of France is",
    2048};
const PerfModel kNemotronNvfp4 = {
    "nemotron-3.5-lightning-30b-a3b-nvfp4", "The capital of France is",
    2048};
const PerfModel kNemotronUltra = {
    "nemotron-ultra-550b-a55b",
    "The capital of France is", 2048};
// The same model with its routed experts computed on the HOST. Its own row
// (mode "cpu-moe"), never the canonical one: the canonical row measures NVMe
// streaming into a 32 GB card, this one measures AVX-512 over DDR5, and the
// design's band for it is >= 2.3 t/s against the 1.78 above.
const PerfModel kNemotronUltraCpuMoe = {
    "nemotron-ultra-550b-a55b",
    "The capital of France is", 2048};
const PerfModel kGigachat = {
    "gigachat3.5-432b-a28b-reasoning",
    "The capital of France is", 2048};
const PerfModel kGigachat4 = {
    "gigachat4-37b-a4b", "The capital of France is", 2048};
// The text tower of the omni-modal sibling: same routed-expert streaming profile
// as the Reasoning row, so the same 2048-token protocol makes the two comparable.
const PerfModel kGigachatOmni = {
    "gigachat3.5-432b-a28b-omni", "The capital of France is", 2048};
// The 708B's 386.9 GB expert set cannot live on the card: 488 expert touches
// per token stream ~12.1 GB over PCIe, so this row measures the family's
// host-store path rather than its compute path.
const PerfModel kGigachat4_708B = {
    "gigachat4-708b-a41b", "The capital of France is",
    2048};
// The same model and protocol with the routed experts computed on the HOST
// (design docs/superpowers/specs/2026-11-30-host-cpu-moe-backend-design.md).
// It is a separate ROW (mode "cpu-moe" in perf_baselines.json, never the
// canonical one) because the two measure different machinery: the canonical row
// streams every cold expert over PCIe, this one computes it in AVX-512 out of
// DDR5. The row is also the only place the hybrid's predicted band is testable —
// the design's bandwidth model says >= 6.0 t/s where the streamed path holds 3.7.
const PerfModel kGigachat4_708BCpuMoe = {
    "gigachat4-708b-a41b", "The capital of France is",
    2048};
const PerfModel kOrnith = {
    "ornith-1.5-35b-a3b", "The capital of France is",
    2048};
const PerfModel kGranite = {
    "granite-4.2-30b", "The capital of France is", 2048};
const PerfModel kGraniteSwitch = {
    "granite-switch-4.1-30b",
    "The capital of France is", 2048};
const PerfModel kGraniteSwitch8B = {
    "granite-switch-4.1-8b",
    "The capital of France is", 2048};
const PerfModel kMiMo = {
    "mimo-v2.6-flash-rl", "The capital of France is",
    2048};
const PerfModel kPhi = {
    "phi-4", "The capital of France is", 2048};
// Nanbeige4.3-3B: 22 physical layers x 2 loops = 44 applications per token, so
// the per-token read is the dense I8 plane set twice. Canonical protocol.
const PerfModel kNanbeige = {
    "nanbeige4.3-3b", "The capital of France is", 2048};
// Dory1.0-4B: looped nGPT, 112 mixer passes per token at 2 loops. The
// canonical protocol prompt keeps the comparison with the rest of the matrix.
const PerfModel kDory = {
    "dory-1.0-4b",
    "The capital of France is", 2048};
// Cosmos3-Edge (text tower, bf16): one dense 28-layer pass per token, so the
// decode is bound by the 3.63 GiB weight read rather than by any routing.
const PerfModel kCosmos = {
    "cosmos-edge", "The capital of France is", 2048};
const PerfModel kXing = {
    "xing4.0-29b-a4b", "The capital of France is", 2048};
const PerfModel kAlice = {
    "alice-foundation-80b-a3b",
    "The capital of France is", 2048};
const PerfModel kMistral = {
    "mistral-small-4-119b",
    "The capital of France is", 2048};
const PerfModel kMistralLarge4 = {
    "mistral-large-4-1t",
    "The capital of France is", 2048};
// NemoChonk-Nano-95B (Mistral 5 Nano): 95B total / ~7B active (512-expert
// latent shortcut MoE top-10 + 3-stream wide residual + GDP linear attention).
const PerfModel kMistralNano = {
    "mistral-5-nano-95b",
    "The capital of France is", 2048};
// NemoChonk-Flash-422B (Mistral 5 Flash): the 52-block / 24B-active sibling
// of Nano (same tower, logit-space router bias, GDP decay lower bound -20).
const PerfModel kMistralFlash = {
    "mistral-5-flash-422b",
    "The capital of France is", 2048};
const PerfModel kKimiK3 = {
    "kimi-k3", "The capital of France is", 2048};
const PerfModel kKimiPro = {
    "kimi-k3.1-pro", "The capital of France is", 2048};
const PerfModel kMinimax = {
    "minimax-m3", "The capital of France is", 2048};
const PerfModel kMinimaxFlash = {
    "minimax-m3.1-flash", "The capital of France is",
    2048};
const PerfModel kHy = {
    "hy-memory-30b-a3b", "The capital of France is",
    2048};
const PerfModel kHySimulMT = {
    "hy-simulmt-30b-a3b", "The capital of France is",
    2048};
const PerfModel kFlint = {
    "flint", "The capital of France is", 2048};
// Hy4-flash: the canonical 2048-token protocol, like every streamed-expert
// family. The row is seeded by RUNNING this target (never by editing the JSON):
// f0e8bebe/c0a30d1c are the two commits that show what "seeded through the
// harness" means.
const PerfModel kHy4Flash = {
    "hy4-flash", "The capital of France is", 2048};
// Hy4.1-flash: the re-trained sibling of Hy4-flash (same tower, resident dense
// NVFP4 base+residual planes). Same canonical 2048-token protocol.
const PerfModel kHy41Flash = {
    "hy4.1-flash", "The capital of France is", 2048};
const PerfModel kLing = {
    "ling", "The capital of France is", 2048};
// Ling-3.3-flash: the sparse-MLA/indexer sibling of Ling-3.1 with resident
// base+residual NVFP4 dense planes. Same canonical 2048-token protocol.
const PerfModel kLingFlash = {
    "ling-3.3-flash", "The capital of France is", 2048};
// Mellum2-12B-A2.5B-Thinking: the canonical 2048-token protocol. The row is
// seeded by RUNNING this target, never by editing the JSON.
const PerfModel kMellum = {
    "mellum2-12b-a2.5b-thinking", "The capital of France is", 2048};
const PerfModel kBeam = {
    "beam", "The capital of France is", 2048};
const PerfModel kStep = {
    "step-5-preview", "The capital of France is", 2048};
// Amazon Ergo (1.1 T-A55B): the canonical 2048-token protocol, like every
// streamed-expert family. Decode cost is DOMINATED by the routed-expert H2D
// traffic (8 slots x 63 layers x 35.7 MB per token = 17.9 GB, against a ~57 GB/s
// PCIe ceiling), so the number is a function of slot residency, not of the
// dense side — which is why the row is seeded at 2048 and not at a short run.
const PerfModel kErgo = {
    "ergo-1.0", "The capital of France is", 2048};
const PerfModel kMuse = {
    "muse-glimmer-30b",
    "Write a detailed long essay about the history of computing, from "
    "Babbage to modern GPUs.",
    2048};
// Muse-Glimmer-1.5-30B: the sibling of the 30B with the same text tower and a
// 1M declared context. Same canonical 2048-token essay protocol as its parent
// so the two rows compare directly.
const PerfModel kMuse15 = {
    "muse-glimmer-1.5-30b",
    "Write a detailed long essay about the history of computing, from "
    "Babbage to modern GPUs.",
    2048};

std::string BaselinePath()
{
    return std::string(LSX_SOURCE_DIR) + "/tests/perf/perf_baselines.json";
}

pb::PerfBaselineTable LoadTable()
{
    std::ifstream f(BaselinePath(), std::ios::binary);
    if (!f.is_open()) return {};
    std::string json((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    auto t = pb::ParsePerfBaselines(json);
    return t.value_or(pb::PerfBaselineTable{});
}

void SaveTable(const pb::PerfBaselineTable &t)
{
    const fs::path p(BaselinePath());
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    REQUIRE(f.is_open());
    f << pb::SerializePerfBaselines(t);
}

std::string TodayIso()
{
    const std::time_t now = std::time(nullptr);
    char buf[16];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d", std::localtime(&now));
    return buf;
}

// The environment oracle lives in the same table as a synthetic entry, so the
// committed JSON schema is unchanged: model_type "__gpu_probe__", mode
// "probe", tokens_per_sec = GB/s. Like a model reference it only ratchets up.
constexpr const char *kProbeModel = "__gpu_probe__";
constexpr const char *kProbeMode = "probe";
// The probe size is part of its protocol: a 64 MiB copy fits in the 96 MB L2
// and measured 2165 GB/s (L2 speed), so only the DRAM-bound 512 MiB protocol
// is comparable and an entry from another size is ignored.
constexpr const char *kProbePrompt = "d2d-copy-512MiB";

std::optional<double> ProbeReference(const pb::PerfBaselineTable &t,
                                     const std::string &gpu_key)
{
    const pb::PerfBaselineEntry *e =
        pb::FindEntry(t, kProbeModel, gpu_key, kThisOs, kProbeMode);
    if (e == nullptr || e->prompt != kProbePrompt ||
        !(e->tokens_per_sec > 0.0))
        return std::nullopt;
    return e->tokens_per_sec;
}

// Records an improved probe reading; a lower one is kept out of the reference
// so the oracle stays an upper bound on what this card can do.
void UpdateProbeReference(double gbs, const std::string &gpu_key)
{
    pb::PerfBaselineTable table = LoadTable();
    const std::optional<double> ref = ProbeReference(table, gpu_key);
    if (ref.has_value() && gbs <= *ref) return;
    pb::PerfBaselineEntry upsert;
    upsert.model_type = kProbeModel;
    upsert.gpu_key = gpu_key;
    upsert.os = kThisOs;
    upsert.mode = kProbeMode;
    upsert.tokens_per_sec = gbs;
    upsert.max_gen = 0;
    upsert.prompt = kProbePrompt;
    upsert.date = TodayIso();
    upsert.commit = "-";
    bool replaced = false;
    for (auto &e : table.entries) {
        if (e.model_type == kProbeModel && e.gpu_key == gpu_key &&
            e.os == kThisOs && e.mode == kProbeMode) {
            e = upsert;
            replaced = true;
            break;
        }
    }
    if (!replaced) table.entries.push_back(upsert);
    table.format_version = pb::kPerfBaselineFormatVersion;
    SaveTable(table);
    INFO("gpu probe reference " << (replaced ? "updated" : "recorded") << " -> "
                                << gbs << " GB/s");
}

// Measures one model; returns the lsxbenchmark-style t/s (the value is
// computed by the model itself from its generation wall time) plus the
// ACTUAL generated token count (EOS timing is part of the measurement
// protocol: t/s is only comparable at equal fact length).
struct MeasureResult {
    double tokens_per_sec = 0.0;
    int gen_tokens = 0;
    double ttft_ms = 0.0;
    double avg_power_w = 0.0;
    double peak_power_w = 0.0;
    int power_samples = 0;
    // Expert-cache capacity the run decoded with (0 = no streamed cache).
    int expert_cache_slots = 0;
};

// The artifact to load, resolved from the registry by model_type: the row knows
// the org, the store directory and the profile, and `ConvertedDirFor` honours
// the row's own LSX_TEST_<MODEL>_ROOT override.
//
// The old form joined the store's directory name onto the SOURCE root, so it
// asked for `<source root>/<Model>` — no org, and a checkpoint rather than the
// converted tree — and every perf target SKIPped with the weights on disk.
fs::path ModelDir(const PerfModel &m)
{
    return manifest_query::ConvertedDirFor(m.model_type);
}

std::optional<MeasureResult> MeasureModel(const PerfModel &m,
                                          const std::string &mode)
{
#ifndef NDEBUG
    // A Debug build measures an unoptimized binary: the t/s is far below the
    // Release reference and would be judged DEGRADED. There is no useful Debug
    // perf baseline, so SKIP (ctest SKIP_RETURN_CODE 4) instead of failing.
    SKIP("perf baseline requires a Release build (NDEBUG)");
#endif
    const fs::path model_dir = ModelDir(m);
    std::error_code ec;
    if (!fs::exists(model_dir / "model.index.json", ec)) {
        SKIP(("vault model missing: " + model_dir.string()).c_str());
    }

    // Same logging core as every app (lsxbenchmark/lsxfabric). Without it the
    // default spdlog logger is the SYNCHRONOUS single-thread one, and the measured
    // decode differed from the canonical lsxbenchmark run by 9% on the same
    // binary and prompt (Xing-4.0: 134.4 vs 146.6 t/s at 2048, reproduced both
    // ways). A baseline guard that measures a path no user runs cannot see a
    // regression in the path they do run, so initialize once per process.
    static const bool core_ready = [] {
        lsxcommon::Core::Initialize("test_perf_baseline.log");
        return true;
    }();
    (void)core_ready;
    lsxcommon::InferenceEngine::Session engine;
    lsxcommon::ModelInitConfig cfg;
    cfg.model_path = model_dir.string();
    cfg.model_type = m.model_type;
    // R3 = explicit bit-exact (kOff); perf = per-GPU max-speed policy (kAuto).
    cfg.fast_math_mode = (mode == "r3") ? lsxcommon::FastMathMode::kOff
                                        : lsxcommon::FastMathMode::kAuto;
    auto model = lsxcommon::LsxModelFactory::Create(cfg);
    if (!model) FAIL("factory returned nullptr for " << m.model_type);
    if (!model->Load()) FAIL("model Load failed for " << m.model_type);

    std::vector<int32_t> input_ids;
    if (!model->BuildPromptInputIds(model->Tokenizer(), m.prompt, input_ids))
        FAIL("prompt tokenization failed for " << m.model_type);
    lsxcommon::ModelRequest req;
    req.input_ids = std::move(input_ids);
    req.max_gen_tokens = m.max_gen;
    // Fixed-length measurement: ignore EOS so exactly max_gen steps decode and
    // t/s is comparable across numeric modes (perf/r3) and across bit-drift.
    req.ignore_eos = true;

    lsxcommon::perf::GpuPowerSampler power;
    power.Start();
    const auto r = model->Infer(req);
    const lsxcommon::perf::PowerStats ps = power.Stop();
    model->Unload();
    if (!r.ok) FAIL("Infer failed for " << m.model_type << ": "
                                        << r.error_msg);
    return MeasureResult{r.tokens_per_sec,
                         static_cast<int>(r.gen_tokens.size()),
                         r.ttft_ms,
                         ps.valid ? ps.avg_w : 0.0,
                         ps.valid ? ps.peak_w : 0.0,
                         ps.samples,
                         r.expert_cache_slots};
}

void CheckAgainstBaseline(const PerfModel &m, const MeasureResult &mr,
                          const std::string &mode, double probe_gbs,
                          std::optional<double> probe_ref)
{
    pb::PerfBaselineTable table = LoadTable();
    const std::string gpu_key = lsxcommon::perf::GpuProfileKey(
        lsxcommon::perf::ProbeGpuPerfProfile());
    REQUIRE_FALSE(gpu_key.empty());
    const double actual = mr.tokens_per_sec;

    const pb::PerfBaselineEntry *entry =
        pb::FindEntry(table, m.model_type, gpu_key, kThisOs, mode);
    std::optional<double> baseline;
    int baseline_len = 0;
    int baseline_slots = 0;
    if (entry != nullptr && entry->max_gen == m.max_gen &&
        entry->prompt == m.prompt) {
        baseline = entry->tokens_per_sec;
        baseline_len = entry->gen_tokens;
        baseline_slots = entry->expert_cache_slots;
    }
    const pb::PerfVerdict verdict =
        pb::JudgePerfLen(baseline, actual, mr.gen_tokens, baseline_len);

    switch (verdict) {
    case pb::PerfVerdict::kDegrade: {
        // The model cannot certify its own environment. Ask the two
        // model-independent facts first: the expert-cache capacity this run
        // got versus the reference's (a streamed-expert family's decode rate is
        // capacity-coupled, and the capacity is derived from ambient free
        // VRAM), then the copy-bandwidth probe for the thermal/power state.
        const double model_ratio = actual / *baseline;
        const double probe_ratio =
            (probe_ref.has_value() && *probe_ref > 0.0 && probe_gbs > 0.0)
                ? probe_gbs / *probe_ref
                : 0.0;
        const pb::PerfCause cause = pb::AttributeDegrade(
            model_ratio, probe_ratio, mr.expert_cache_slots, baseline_slots);
        if (cause == pb::PerfCause::kCapacity) {
            WARN(m.model_type
                 << " [" << gpu_key << "/" << kThisOs << "/" << mode
                 << "]: CAPACITY (not a regression) baseline=" << *baseline
                 << " t/s at " << baseline_slots << " expert-cache slots, "
                 << "actual=" << actual << " t/s (" << (100.0 * model_ratio)
                 << "%) at " << mr.expert_cache_slots
                 << " slots. This family's decode rate is a measured function "
                    "of the resident expert cache, and the cache is sized from "
                    "the free VRAM at load, so ambient VRAM (not code) is the "
                    "difference. Re-run with the reference's capacity free, or "
                    "re-seed the row at this capacity.");
            break;
        }
        if (cause == pb::PerfCause::kEnvironment) {
            WARN(m.model_type
                 << " [" << gpu_key << "/" << kThisOs << "/" << mode
                 << "]: ENVIRONMENT (not a regression) baseline=" << *baseline
                 << " t/s, actual=" << actual << " t/s ("
                 << (100.0 * model_ratio) << "%), probe " << probe_gbs
                 << " vs " << *probe_ref << " GB/s ("
                 << (100.0 * probe_ratio) << "%). The card is in a lower "
                    "power/thermal state; re-run when the probe is nominal.");
            break;
        }
        // FAIL_CHECK, not FAIL: Catch2's FAIL is a FATAL assertion, so a degraded
        // "perf" mode aborted the test case and the "r3" mode was never measured —
        // one red mode hid the other's verdict entirely. The test still fails
        // (FAIL_CHECK records the failure); it just finishes the pair first, so a
        // reader gets both numbers. Same shape as OPEN_TASKS §G6: an instrument
        // reporting absence as if it were a result.
        FAIL_CHECK(m.model_type << " [" << gpu_key << "/" << kThisOs
                          << "]: DEGRADED baseline=" << *baseline
                          << " t/s, actual=" << actual
                          << " t/s (" << (100.0 * actual / *baseline)
                          << "%) at equal fact length " << mr.gen_tokens
                          << " tok. Root-cause the regression; the "
                             "reference is not updated."
                          << " (probe " << probe_gbs << " vs "
                          << (probe_ref.has_value() ? *probe_ref : 0.0)
                          << " GB/s: the environment is not the cause)");
        break;
    }
    case pb::PerfVerdict::kUpdate: {
        pb::PerfBaselineEntry upsert;
        upsert.model_type = m.model_type;
        upsert.gpu_key = gpu_key;
        upsert.os = kThisOs;
        upsert.mode = mode;
        upsert.tokens_per_sec = actual;
        upsert.max_gen = m.max_gen;
        upsert.prompt = m.prompt;
        upsert.date = TodayIso();
        upsert.commit = "-";
        upsert.gen_tokens = mr.gen_tokens;
        upsert.ttft_ms = mr.ttft_ms;
        upsert.avg_power_w = mr.avg_power_w;
        upsert.peak_power_w = mr.peak_power_w;
        upsert.power_samples = mr.power_samples;
        upsert.expert_cache_slots = mr.expert_cache_slots;
        bool replaced = false;
        for (auto &e : table.entries) {
            if (e.model_type == upsert.model_type && e.gpu_key == gpu_key &&
                e.os == kThisOs && e.mode == mode) {
                e = upsert;
                replaced = true;
                break;
            }
        }
        if (!replaced) table.entries.push_back(upsert);
        // A rewritten file always carries the current schema (new fields).
        table.format_version = pb::kPerfBaselineFormatVersion;
        SaveTable(table);
        INFO(m.model_type << ": reference updated -> " << actual << " t/s"
                          << " at " << mr.gen_tokens << " tok"
                          << (replaced ? (baseline.has_value() &&
                                          baseline_len != 0 &&
                                          mr.gen_tokens != baseline_len)
                                           ? " (length re-seed)"
                                           : " (improvement)"
                                       : " (new entry)"));
        break;
    }
    case pb::PerfVerdict::kPass: {
        // Backfill TTFT/power evidence missing from legacy entries so a
        // normal (non-improving) run still persists the new metrics. The
        // baseline t/s and measurement protocol are never touched.
        if (entry != nullptr) {
            pb::PerfBaselineEntry updated = *entry;
            if (pb::BackfillEvidence(updated, mr.ttft_ms, mr.avg_power_w,
                                     mr.peak_power_w, mr.power_samples)) {
                for (auto &e : table.entries) {
                    if (e.model_type == m.model_type && e.gpu_key == gpu_key &&
                        e.os == kThisOs && e.mode == mode) {
                        e = updated;
                        break;
                    }
                }
                table.format_version = pb::kPerfBaselineFormatVersion;
                SaveTable(table);
                INFO(m.model_type << ": evidence backfilled (ttft=" << mr.ttft_ms
                                  << " ms, power=" << mr.avg_power_w << "/"
                                  << mr.peak_power_w << " W)");
            }
        }
        INFO(m.model_type << ": within tolerance, baseline=" << *baseline
                          << " t/s, actual=" << actual << " t/s at "
                          << mr.gen_tokens << " tok");
        break;
    }
    }
}

// The GPU heat-soaks within one 35-45 s decode and then settles ~11% below its
// max SM clock (measured 2812/3150 MHz), costing ~4% of t/s. Back-to-back perf
// targets therefore read low and look DEGRADED against a reference recorded on
// a cool card. Cool between targets: CoolDownGpu waits until the temperature
// plateaus (as cool as the ambient allows; it takes ~2-3 min to return to the
// ~40 C idle floor here). LSX_PERF_COOLDOWN_TIMEOUT_S caps the wait (0
// disables). Called once per target, before the perf->r3 pair, so the
// within-target protocol the baselines were recorded with is unchanged.
void CooldownBetweenTargets()
{
    int timeout_s = 300;
    if (const char *e = std::getenv("LSX_PERF_COOLDOWN_TIMEOUT_S"))
        timeout_s = std::atoi(e);
    lsxcommon::perf::CoolDownGpu(timeout_s);
}

// One model, one or more numeric modes. The default pair is the canonical
// "perf" (kAuto) + "r3" (kOff, bit-exact); a row defined by a PLACEMENT rather
// than by a fast-math policy passes its single mode, because its "r3" twin would
// measure the same split twice.
void RunPerfModel(const PerfModel &m,
                  std::initializer_list<const char *> modes = {"perf", "r3"})
{
#ifndef NDEBUG
    // The Debug gate is HERE, not only in MeasureModel(): the cooldown and
    // the environment probe below run before it, and UpdateProbeReference()
    // rewrites the tracked tests/perf/perf_baselines.json. A Debug tree
    // (ctest --preset linux-debug) measures a debug-compiled probe that is not
    // comparable to the Release reference, so skipping before any write is
    // what keeps a Debug sweep from moving the committed oracle.
    SKIP("perf baseline requires a Release build (NDEBUG)");
#endif
    // Cool before the perf->r3 pair, but only when the model is present.
    //
    // An absent model must SKIP (exit 4, which ctest reports as "Skipped"), not
    // `return`: returning exits the case as SUCCEED, so `ctest -R <perf target>`
    // printed "Passed 0.02 sec" for a target that measured nothing. Measured
    // 2026-12-03 on the Orin NX while the artifact store still had no tree for
    // this model — the gate looked green precisely when it had no evidence.
    // MeasureModel() below already SKIPs for the same condition; this early one
    // exists only to avoid cooling a card for a model that is not there.
    std::error_code ec;
    if (!fs::exists(ModelDir(m) / "model.index.json", ec))
        SKIP(("vault model missing: " + ModelDir(m).string()).c_str());
    CooldownBetweenTargets();
    // Environment oracle, measured once per target on the same cool card the
    // model is about to run on.
    const std::string gpu_key = lsxcommon::perf::GpuProfileKey(
        lsxcommon::perf::ProbeGpuPerfProfile());
    const double probe_gbs = lsxcommon::perf::MeasureMemoryBandwidthGbs();
    const std::optional<double> probe_ref = ProbeReference(LoadTable(), gpu_key);
    if (probe_gbs > 0.0) UpdateProbeReference(probe_gbs, gpu_key);
    // Both canonical modes share one mechanism and are recorded in
    // perf_baselines.json keyed by mode.
    for (const char *mode : modes) {
        const auto actual = MeasureModel(m, mode);
        if (actual.has_value())
            CheckAgainstBaseline(m, *actual, mode, probe_gbs, probe_ref);
    }
}

} // namespace

TEST_CASE("perf baseline: xing4.0-29b-a4b", "[perf]")
{
    RunPerfModel(kXing);
}

TEST_CASE("perf baseline: gemma-4-26b-a4b-it", "[perf]")
{
    RunPerfModel(kGemma);
}

TEST_CASE("perf baseline: gemma-4-31b-it", "[perf]")
{
    RunPerfModel(kGemmaDense);
}

TEST_CASE("perf baseline: gemma-4-12b-it", "[perf]")
{
    RunPerfModel(kGemma12B);
}

TEST_CASE("perf baseline: medgemma-2-e4b-it", "[perf]")
{
    RunPerfModel(kMedgemmaE4B);
}

TEST_CASE("perf baseline: medgemma-2-26b-a4b-it", "[perf]")
{
    RunPerfModel(kMedgemma26B);
}

TEST_CASE("perf baseline: glm-5.3-flash", "[perf]")
{
    RunPerfModel(kGlmFlash);
}

TEST_CASE("perf baseline: glm-5.4", "[perf]")
{
    RunPerfModel(kGlmLoop);
}

TEST_CASE("perf baseline: glm-5.4-cpu-moe", "[perf]")
{
    if (!lsxcommon::exec::ActiveExecPlan().cpu_avx512_expert_gemv)
        SKIP("no AVX-512 expert path on this host");
#ifdef _WIN32
    _putenv_s("LSX_CPU_MOE", "all-cpu");
#else
    setenv("LSX_CPU_MOE", "all-cpu", 1);
#endif
    RunPerfModel(kGlmLoopCpuMoe, {"cpu-moe"});
}

TEST_CASE("perf baseline: feynman-0-flash", "[perf]")
{
    RunPerfModel(kFeynman);
}

// The host-expert placement of Feynman-0-Flash (the same shape as its Mistral
// 5 Flash sibling): automatic placement computes every routed expert on the
// host out of the pinned slab store instead of streaming 4.7 GB/token over
// PCIe. Its own row, never the canonical one.
TEST_CASE("perf baseline: feynman-0-flash-cpu-moe", "[perf]")
{
    if (!lsxcommon::exec::ActiveExecPlan().cpu_avx512_expert_gemv)
        SKIP("no AVX-512 expert path on this host");
#ifdef _WIN32
    _putenv_s("LSX_CPU_MOE", "");
#else
    setenv("LSX_CPU_MOE", "", 1);
#endif
    RunPerfModel({kFeynman.model_type, kFeynman.prompt, kFeynman.max_gen},
                 {"cpu-moe"});
}

TEST_CASE("perf baseline: inkling-2-small", "[perf]")
{
    RunPerfModel(kInkling);
}

TEST_CASE("perf baseline: nibbling", "[perf]")
{
    RunPerfModel(kNibbling);
}

TEST_CASE("perf baseline: inkling", "[perf]")
{
    RunPerfModel(kInklingBase);
}

TEST_CASE("perf baseline: inkling-2-mini", "[perf]")
{
    RunPerfModel(kInklingLoop);
}

TEST_CASE("perf baseline: neutrino-2", "[perf]")
{
    RunPerfModel(kNeutrino);
}

TEST_CASE("perf baseline: tml-d24-varloop-research", "[perf]")
{
    RunPerfModel(kInklingVarloop);
}

TEST_CASE("perf baseline: muse-glimmer-30b", "[perf]")
{
    RunPerfModel(kMuse);
}

TEST_CASE("perf baseline: muse-glimmer-1.5-30b", "[perf]")
{
    RunPerfModel(kMuse15);
}

TEST_CASE("perf baseline: deepseek-v4-flash", "[perf]")
{
    RunPerfModel(kDeepseek);
}

TEST_CASE("perf baseline: deepseek-v4.1-flash", "[perf]")
{
    RunPerfModel(kDeepseekV41);
}

TEST_CASE("perf baseline: deepseek-v4.1-flash-1017", "[perf]")
{
    RunPerfModel(kDeepseekV41Flash1017);
}

TEST_CASE("perf baseline: deepseek-v4.1-flash-1214", "[perf]")
{
    RunPerfModel(kDeepseekV41Flash1214);
}

TEST_CASE("perf baseline: deepseek-v4-pro-0813", "[perf]")
{
    RunPerfModel(kDeepseekPro);
}

TEST_CASE("perf baseline: qwen3.5-35b-a3b", "[perf]")
{
    RunPerfModel(kQwen35);
}

TEST_CASE("perf baseline: qwen3.6-35b-a3b", "[perf]")
{
    RunPerfModel(kQwen36);
}

TEST_CASE("perf baseline: qwen3.8-flash-next", "[perf]")
{
    RunPerfModel(kQwen38);
}

TEST_CASE("perf baseline: qwen4-35b-a3b", "[perf]")
{
    RunPerfModel(kQwen4);
}

TEST_CASE("perf baseline: kimi-k2.7-code", "[perf]")
{
    RunPerfModel(kKimi);
}

TEST_CASE("perf baseline: kimi-k2.6", "[perf]")
{
    RunPerfModel(kKimiK26);
}

TEST_CASE("perf baseline: nemotron-3.5-lightning-30b-a3b", "[perf]")
{
    RunPerfModel(kNemotron);
}

TEST_CASE("perf baseline: nemotron-labs-cascade-3-30b-a3b", "[perf]")
{
    RunPerfModel(kNemotronCascade);
}

TEST_CASE("perf baseline: nemotron-3.5-lightning-30b-a3b-nvfp4", "[perf]")
{
    RunPerfModel(kNemotronNvfp4);
}

TEST_CASE("perf baseline: nemotron-ultra-550b-a55b", "[perf]")
{
    // 550 B over a 32 GB card: the dense graph is ~22.5 GB and 1 056 experts per
    // token stream from NVMe, so this row is expected in the 0.5-1.5 t/s band
    // (mistral-large-4-1t is 1.04 t/s on the same card). A row far below that
    // band is a regression; a row far above it means something stopped being
    // read, which is worse.
    RunPerfModel(kNemotronUltra);
}

TEST_CASE("perf baseline: nemotron-ultra-550b-a55b-cpu-moe", "[perf]")
{
    if (!lsxcommon::exec::ActiveExecPlan().cpu_avx512_expert_gemv)
        SKIP("no AVX-512 expert path on this host");
    // Empty = automatic placement; on this card (667 slots of 24 576 experts)
    // that is "the host computes nearly everything", which is the row.
#ifdef _WIN32
    _putenv_s("LSX_CPU_MOE", "");
#else
    setenv("LSX_CPU_MOE", "", 1);
#endif
    RunPerfModel(kNemotronUltraCpuMoe, {"cpu-moe"});
}

TEST_CASE("perf baseline: qwen3.8-27b", "[perf]")
{
    RunPerfModel(kQwen27);
}

TEST_CASE("perf baseline: glm-5.2", "[perf]")
{
    RunPerfModel(kGlm52);
}

TEST_CASE("perf baseline: qwen3.5-9b", "[perf]")
{
    RunPerfModel(kQwen35_9B);
}

TEST_CASE("perf baseline: gigachat3.5-432b-a28b-reasoning", "[perf]")
{
    RunPerfModel(kGigachat);
}

TEST_CASE("perf baseline: gigachat3.5-432b-a28b-omni", "[perf]")
{
    // Device placement (LSX_CPU_MOE=off, pinned by the manifest row). The
    // automatic policy turns the host-CPU routed-expert backend on for any host
    // with AVX-512, and on THIS model that is the slower placement: measured at
    // max_gen 128 on the 5090, 7.4 t/s device vs 4.0 t/s host with TTFT 4.6 s vs
    // 9.2 s. A canonical row that graded "auto" would record whichever the box
    // happened to pick, which is the same trap the Nemotron Ultra selfcheck
    // placement pin documents.
    RunPerfModel(kGigachatOmni);
}

// The host-expert placement of the same model, for comparison with the device
// row above (the GigaChat4-708B pair has the same shape). Its case title carries
// the mode because a Catch2 binary cannot hold two cases of one name.
TEST_CASE("perf baseline: gigachat3.5-432b-a28b-omni-cpu-moe", "[perf]")
{
    // The automatic host split is the faster placement on the 80-thread pool
    // (11.6 t/s vs 9.6 t/s device), so this row grades "auto" exactly as the
    // 708B host row does. The explicit all-cpu placement has its own SelfCheck
    // gate; mixing the two would compare different placements.
    if (!lsxcommon::exec::ActiveExecPlan().cpu_avx512_expert_gemv)
        SKIP("no AVX-512 expert path on this host");
#ifdef _WIN32
    _putenv_s("LSX_CPU_MOE", "");
#else
    setenv("LSX_CPU_MOE", "", 1);
#endif
    // One mode: this row IS a placement, so an "r3" twin would measure the same
    // split twice (the rule stated above RunPerfModel).
    RunPerfModel({kGigachatOmni.model_type, kGigachatOmni.prompt,
                  kGigachatOmni.max_gen}, {"cpu-moe"});
}

TEST_CASE("perf baseline: gigachat4-37b-a4b", "[perf]")
{
    RunPerfModel(kGigachat4);
}

TEST_CASE("perf baseline: gigachat4-708b-a41b", "[perf]")
{
    RunPerfModel(kGigachat4_708B);
}

// The host-expert placement of the same model. Its case title carries the mode
// because a Catch2 binary cannot hold two cases of the same name, and the
// canonical title is already the GPU row.
TEST_CASE("perf baseline: gigachat4-708b-a41b-cpu-moe", "[perf]")
{
    // A row named for a placement must not silently measure another one: with no
    // AVX-512 expert path the hybrid never starts and this would be a second copy
    // of the canonical number under a different name.
    if (!lsxcommon::exec::ActiveExecPlan().cpu_avx512_expert_gemv)
        SKIP("no AVX-512 expert path on this host");
    // Pin the placement instead of inheriting the operator's: "cpu-moe" is the
    // row's identity, not an experiment a shell variable may cancel. Empty means
    // automatic, which on a 32 GB card holding a 361 GB expert set is
    // "the host computes nearly everything".
#ifdef _WIN32
    _putenv_s("LSX_CPU_MOE", "");
#else
    setenv("LSX_CPU_MOE", "", 1);
#endif
    RunPerfModel(kGigachat4_708BCpuMoe, {"cpu-moe"});
}

TEST_CASE("perf baseline: ornith-1.5-35b-a3b", "[perf]")
{
    RunPerfModel(kOrnith);
}

TEST_CASE("perf baseline: granite-4.2-30b", "[perf]")
{
    RunPerfModel(kGranite);
}

TEST_CASE("perf baseline: granite-switch-4.1-30b", "[perf]")
{
    RunPerfModel(kGraniteSwitch);
}

TEST_CASE("perf baseline: granite-switch-4.1-8b", "[perf]")
{
    RunPerfModel(kGraniteSwitch8B);
}

TEST_CASE("perf baseline: mimo-v2.6-flash-rl", "[perf]")
{
    RunPerfModel(kMiMo);
}

TEST_CASE("perf baseline: phi-4", "[perf]")
{
    RunPerfModel(kPhi);
}

TEST_CASE("perf baseline: nanbeige4.3-3b", "[perf]")
{
    RunPerfModel(kNanbeige);
}

TEST_CASE("perf baseline: dory-1.0-4b", "[perf]")
{
    RunPerfModel(kDory);
}

TEST_CASE("perf baseline: cosmos-edge", "[perf]")
{
    RunPerfModel(kCosmos);
}

TEST_CASE("perf baseline: alice-foundation-80b-a3b", "[perf]")
{
    RunPerfModel(kAlice);
}

TEST_CASE("perf baseline: mistral-small-4-119b", "[perf]")
{
    RunPerfModel(kMistral);
}

TEST_CASE("perf baseline: mistral-large-4-1t", "[perf]")
{
    RunPerfModel(kMistralLarge4);
}

TEST_CASE("perf baseline: mistral-5-nano-95b", "[perf]")
{
    RunPerfModel(kMistralNano);
}

TEST_CASE("perf baseline: mistral-5-flash-422b", "[perf]")
{
    RunPerfModel(kMistralFlash);
}

// The host-expert placement of the same model (the GigaChat4-708B / Omni pair
// has the same shape): automatic placement, which on a 32 GB card holding a
// 228 GB routed-expert host store computes every routed expert on the host.
// Its case title carries the mode because a Catch2 binary cannot hold two cases
// of one name, and the canonical title is already the device row.
TEST_CASE("perf baseline: mistral-5-flash-422b-cpu-moe", "[perf]")
{
    if (!lsxcommon::exec::ActiveExecPlan().cpu_avx512_expert_gemv)
        SKIP("no AVX-512 expert path on this host");
    // Pin the placement instead of inheriting the operator's: "cpu-moe" is the
    // row's identity, not an experiment a shell variable may cancel.
#ifdef _WIN32
    _putenv_s("LSX_CPU_MOE", "");
#else
    setenv("LSX_CPU_MOE", "", 1);
#endif
    // One mode: this row IS a placement, so an "r3" twin would measure the same
    // split twice.
    RunPerfModel({kMistralFlash.model_type, kMistralFlash.prompt,
                  kMistralFlash.max_gen}, {"cpu-moe"});
}

TEST_CASE("perf baseline: kimi-k3", "[perf]")
{
    RunPerfModel(kKimiK3);
}

TEST_CASE("perf baseline: kimi-k3.1-pro", "[perf]")
{
    RunPerfModel(kKimiPro);
}

TEST_CASE("perf baseline: minimax-m3", "[perf]")
{
    RunPerfModel(kMinimax);
}

TEST_CASE("perf baseline: minimax-m3.1-flash", "[perf]")
{
    RunPerfModel(kMinimaxFlash);
}

TEST_CASE("perf baseline: hy-memory-30b-a3b", "[perf]")
{
    RunPerfModel(kHy);
}

TEST_CASE("perf baseline: hy-simulmt-30b-a3b", "[perf]")
{
    RunPerfModel(kHySimulMT);
}

TEST_CASE("perf baseline: flint", "[perf]")
{
    RunPerfModel(kFlint);
}

TEST_CASE("perf baseline: hy4-flash", "[perf]")
{
    RunPerfModel(kHy4Flash);
}

TEST_CASE("perf baseline: hy4.1-flash", "[perf]")
{
    RunPerfModel(kHy41Flash);
}

TEST_CASE("perf baseline: ling", "[perf]")
{
    RunPerfModel(kLing);
}

TEST_CASE("perf baseline: ling-3.3-flash", "[perf]")
{
    RunPerfModel(kLingFlash);
}

// Zyphra/ZAYA1.5-8B-Diffusion (AR text backbone of the hybrid AR+diffusion
// checkpoint): the canonical 2048-token protocol. Decode is read-bound — 40
// layers of CCA projections plus one NVFP4 routed expert per token out of a
// 5821 MiB resident set — so the number is comparable only at the same
// max_gen/prompt pair as every other row.
const PerfModel kZaya = {
    "zaya1.5-8b-diffusion", "The capital of France is", 2048};

TEST_CASE("perf baseline: zaya1.5-8b-diffusion", "[perf]")
{
    RunPerfModel(kZaya);
}

// Zyphra/ZONOS3-Small (text path of the any-to-any backbone): the canonical
// 2048-token protocol. The 48-layer hybrid GDN/global-attention latent-MoE
// streams routed experts from the neutral cache.
const PerfModel kZonos = {
    "zonos3-small", "The capital of France is", 2048};

TEST_CASE("perf baseline: zonos3-small", "[perf]")
{
    RunPerfModel(kZonos);
}

TEST_CASE("perf baseline: mellum2-12b-a2.5b-thinking", "[perf]")
{
    RunPerfModel(kMellum);
}

TEST_CASE("perf baseline: beam", "[perf]")
{
    RunPerfModel(kBeam);
}

TEST_CASE("perf baseline: ergo-1.0", "[perf]")
{
    RunPerfModel(kErgo);
}

TEST_CASE("perf baseline: step-5-preview", "[perf]")
{
    RunPerfModel(kStep);
}

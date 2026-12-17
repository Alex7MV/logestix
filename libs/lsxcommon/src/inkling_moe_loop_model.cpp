#include "inkling_moe_loop_model.h"

#include "lsxcommon/inkling_moe_loop_inference_pipeline.h"
#include "lsxcommon/inkling_moe_loop_load.h"
#include "lsxcommon/inkling_moe_loop_tool_format.h"
#include "lsxcommon/layer_codec_map.h"
#include "lsxcommon/log.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/model_runtime.h"
#include "lsxstorage/artifact.h"
#include "lsxcommon/prompt_bridge.h"

#include <absl/strings/str_format.h>

#include <cstdlib>
#include <fstream>
#include <utility>

namespace lsxcommon {

const std::string InklingMoeLoopModel::kType = "inkling-2-mini";

namespace {

int EnvInt(const char *name, int dflt)
{
    if (const char *v = std::getenv(name))
        if (const int parsed = std::atoi(v); parsed > 0) return parsed;
    return dflt;
}

}  // namespace

InklingMoeLoopModel::InklingMoeLoopModel(ModelInitConfig cfg)
    : ModelBase(std::move(cfg))
{
}

InklingMoeLoopModel::~InklingMoeLoopModel() { Unload(); }

bool InklingMoeLoopModel::Load()
{
    if (loaded_) return true;
    tokenizer_optional_ = SyntheticGeometryAllowed();
    if (!BeginLoad(cfg_.model_path)) return AbortLoad();

    auto st = inkling::LoadInklingLoopTopology(cfg_.model_path, top_);
    if (!st.ok()) {
        log::error(absl::StrFormat("[inkling-loop] topology load failed: %s",
                                   st.ToString()));
        return AbortLoad();
    }
    // The loop is the family's identity: this check is what stops a Mini tree
    // from being driven by the Small engine (or the reverse), which compiles and
    // answers fluently while running a different model.
    if (!inkling::InklingLoopTopologyMatchesFrozen(top_)) {
        log::error("[inkling-loop] frozen geometry mismatch");
        return AbortLoad();
    }
    if (!EnsureContext()) {
        log::error("[inkling-loop] cuda context init failed");
        return AbortLoad();
    }
    cudaStreamSynchronize(stream());

    // Per-layer expert codec from artifact.fb::layer_codec (design §2.4.3 rule
    // 5); a synthetic fixture falls back to the per-file derivation the emitter
    // and verifier share. See the inkling sibling for why there is no default.
    {
        std::vector<uint64_t> layer_codec;
        if (const auto *a = artifact(); a != nullptr && !a->layer_codec.empty()) {
            layer_codec = a->layer_codec;
        } else {
            layer_codec = lsx::storage::ScanArtifactTree(cfg_.model_path).layer_codec;
        }
        ProjectLayerCodecs(layer_codec, &top_.expert_nvfp4, &top_.expert_fp8);
    }

    // The loader sizes every plane from `pw.top`, so the topology must be in
    // place before it runs.
    pw_.top = top_;
    // The dense plane is device-resident for the whole session; the routed set
    // is only ever an mmap view of the neutral ExpertStore. The window floor is
    // CacheLayers()*top_k: one decode token draws top_k experts from every layer
    // APPLICATION, so a pass-larger window keeps both extra passes resident.
    if (!inkling::LoadInklingLoopPinnedWeights(cfg_.model_path, pw_, stream())) {
        log::error("[inkling-loop] pinned weight load failed");
        return AbortLoad();
    }
    cudaStreamSynchronize(stream());
    experts_ = std::make_unique<inkling::InklingLoopExpertDb>(
        inkling::LoadInklingLoopExpertIndex(
            cfg_.model_path, top_.num_layers, top_.num_experts,
            inkling::InklingLoopResolveExpertWindow(
                top_, EnvInt("LSX_INKLING_LOOP_MAX_OPEN", 4096)),
            /*warm_on_load=*/false));

    // The routed set is 14.7 GiB and the dense plane 3.2 GiB: on a card that
    // holds both, the experts live in VRAM and a token's 384 expert fetches
    // become HBM reads instead of PCIe copies. When the allocation does not fit
    // the cache stays disabled and the host staging path is used unchanged, so
    // this is a residency decision, not a correctness one.
    if (EnvInt("LSX_INKLING_LOOP_DEVICE_EXPERTS", 1) != 0) {
        pw_.device_experts = inkling::LoadInklingLoopDeviceExperts(
            *experts_, top_, top_.moe_intermediate, top_.hidden, stream());
        cudaStreamSynchronize(stream());
    }

    // Decode scratch is fixed-size; allocating it here means a card that cannot
    // hold the working set fails Load instead of failing the first request.
    if (!scratch_.Allocate(top_, inkling::kLoopMaxContext, stream())) {
        log::error("[inkling-loop] decode scratch allocation failed");
        return AbortLoad();
    }

    weights_loaded_ = true;
    resident_bytes_ =
        pw_.resident_bytes + pw_.device_experts.total_bytes +
        static_cast<std::uint64_t>(scratch_.arena_bytes +
                                   scratch_.expert_stage_bytes +
                                   scratch_.fp8_stage_bytes);

    // Governor accounting: the pinned dense plane, the device expert slab when
    // it fits, and the decode scratch are the permanent lease. Without the slab
    // the routed stores stay host mmaps and are not part of this lease.
    if (!AcquirePermanentWeights(resident_bytes_)) return AbortLoad();
    FinishLoad();
    return true;
}

gpu::InferenceResult InklingMoeLoopModel::Infer(const ModelRequest &req)
{
    gpu::InferenceResult r;
    if (!ValidateInferRequest(req, r)) return r;
    if (!weights_loaded_) {
        r.error_msg = "inkling-2-mini weights not loaded";
        return r;
    }

    // Model independence: this model's own kernel-routing policy.
    const lsx_nvfp4::LsxFastMathScope fm_scope(EffectiveFastMathMode(cfg_));

    if (!EnsureContext()) {
        r.error_msg = "cuda init failed";
        return r;
    }
    const int eos_id =
        (req.ignore_eos || !tok_db_) ? kIgnoreEosTokenId : tok_db_->eos_id;

    // Streaming + cooperative cancellation: the whole decode runs inside the
    // residency lock, and the generation stream carries the per-token callback
    // and the abort flag (enforced by test_model_independence_guard).
    lsxcommon::GenerationStream gs;
    gs.on_token = req.token_callback ? &req.token_callback : nullptr;
    gs.abort_flag = req.abort_flag;

    sample::ISampler &sampler = sample::SamplerFor(req.sampling);
    inkling::InklingLoopGenerationResult gen;
    const auto ec = this->RunUnderResidencyLock([&]() {
        return inkling::RunInklingLoopGeneration(
            stream(), pw_, *experts_, session_, scratch_, req.input_ids,
            req.max_gen_tokens, std::vector<int32_t>{eos_id},
            static_cast<float>(top_.final_logit_softcap), top_.unpadded_vocab,
            sampler, gen, &gs);
    });
    if (ec != cudaSuccess || !gen.ok) {
        r.error_msg = gen.error_msg.empty() ? "inkling-2-mini cuda error"
                                            : gen.error_msg;
        return r;
    }
    r.ok = true;
    r.num_layers = top_.num_layers;
    r.gen_tokens = gen.tokens;
    r.num_tokens = static_cast<int>(gen.tokens.size());
    r.first_gen_tok_id = gen.first_token;
    r.weight_resident_bytes = resident_bytes_;
    r.final_logits = gen.final_logits;
    r.eos_terminated = gen.eos_terminated;
    r.ttft_ms = gen.ttft_ms;
    r.total_time_ms = gen.total_ms;
    if (gen.total_ms > 0.0)
        r.tokens_per_sec =
            static_cast<double>(gen.tokens.size()) / (gen.total_ms / 1000.0);
    if (tok_db_ && !gen.tokens.empty()) {
        std::size_t cap = gen.tokens.size() * 16 + 64;
        std::string text(cap, '\0');
        if (arrow_tokenizer_decode(*tok_db_, gen.tokens.data(),
                                   gen.tokens.size(), text.data(), &cap) == 0)
            r.output_text.assign(text.data(), cap);
    }
    return r;
}

gpu::InferenceResult InklingMoeLoopModel::SelfCheckGenerative(const ModelRequest &req)
{
    // Measured from the source (see the selfcheck TU header): the framed prompt
    // emits the assistant/thinking markers first and reaches " Paris" at token
    // 27 of a 32-token window, without EOS — so the answer is matched as a
    // substring of the whole window rather than as a stripped prefix.
    runtime::ParisSelfCheckOptions opts;
    opts.frame_prompt = true;
    opts.min_tokens = 32;
    opts.answer_window = 32;
    opts.substring_match = true;
    return runtime::RunParisSelfCheck(*this, req, opts);
}

bool InklingMoeLoopModel::BuildPromptInputIds(
    const ArrowTokenizerDb &tok, std::string_view raw_prompt,
    std::vector<int32_t> &out_ids) const
{
    // A chat checkpoint must never see an unframed prompt, and the sibling rows
    // must frame identically: the glue lives in the shared codec module.
    return inkling::loop::tools::EncodePromptIds(tok, raw_prompt, out_ids);
}

bool InklingMoeLoopModel::BuildConversationInputIds(
    const ArrowTokenizerDb &tok, const ChatConversation &conv,
    std::vector<int32_t> &out_ids) const
{
    return inkling::loop::tools::EncodeConversationIds(tok, conv, out_ids);
}

bool InklingMoeLoopModel::ParseToolCalls(const ArrowTokenizerDb &tok,
                                        const std::vector<int32_t> &gen_tokens,
                                        std::vector<ToolCall> &out_calls) const
{
    return inkling::loop::tools::ParseGeneratedCalls(tok, gen_tokens, out_calls);
}

bool InklingMoeLoopModel::TraceForward(const std::vector<int32_t> &tokens,
                                      const std::string &path)
{
    if (!weights_loaded_ || !experts_) return false;
    if (!EnsureContext()) return false;
    std::vector<float> states;
    std::vector<float> logits;
    const auto ec = inkling::RunInklingLoopForwardTrace(
        stream(), pw_, *experts_, session_, scratch_, tokens,
        static_cast<float>(top_.final_logit_softcap), top_.unpadded_vocab, states,
        &logits);
    if (ec != cudaSuccess) {
        log::error(absl::StrFormat("[inkling-loop] trace failed (cuda %d)",
                                   static_cast<int>(ec)));
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char *>(states.data()),
              static_cast<std::streamsize>(states.size() * sizeof(float)));
    if (!out.good()) return false;
    // The logits row rides along as `<path>.logits`: a parity trace without the
    // row the sampler actually sees cannot be compared against a reference.
    std::ofstream lo(path + ".logits", std::ios::binary);
    if (!lo) return false;
    lo.write(reinterpret_cast<const char *>(logits.data()),
             static_cast<std::streamsize>(logits.size() * sizeof(float)));
    return lo.good();
}

void InklingMoeLoopModel::TeardownWeights()
{
    scratch_.Free();
    session_.Free();
    if (experts_) {
        inkling::FreeInklingLoopExpertIndex(*experts_);
        experts_.reset();
    }
    if (weights_loaded_) {
        inkling::FreeInklingLoopPinnedWeights(pw_);
        weights_loaded_ = false;
    }
    TeardownContext();
}

}  // namespace lsxcommon

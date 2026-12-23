#include "zonos_moe_model.h"

#include "lsxcommon/log.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/sampling.h"
#include "zonos_moe_inference_pipeline.h"

#include <utility>

namespace lsxcommon {

const std::string ZonosMoeModel::kType = "zonos3-small";

ZonosMoeModel::ZonosMoeModel(ModelInitConfig cfg)
    : ModelBase(std::move(cfg))
{
}

bool ZonosMoeModel::Load()
{
    if (!BeginLoad(cfg_.model_path)) return false;
    if (!EnsureContext()) return AbortLoad();
    std::string error;
    if (!zonos::LoadZonosMoeWeights(cfg_.model_path, cfg_.synthetic,
                                    weights_, error)) {
        log::error("[zonos] load failed: " + error);
        return AbortLoad();
    }
    const std::uint64_t cache_bytes = weights_.expert_cache.DeviceBytes();
    const std::uint64_t permanent_bytes =
        weights_.resident_bytes > cache_bytes
            ? weights_.resident_bytes - cache_bytes
            : weights_.resident_bytes;
    if (!AcquirePermanentWeights(permanent_bytes))
        return AbortLoad();
    if (cache_bytes > 0 &&
        !AcquireExpertCacheLease(cache_bytes, 0, cache_bytes))
        log::warn("[zonos] expert-cache lease was clamped by the governor");
    resident_bytes_ = weights_.resident_bytes;
    FinishLoad();
    return true;
}

gpu::InferenceResult ZonosMoeModel::Infer(const ModelRequest &req)
{
    gpu::InferenceResult r;
    if (!ValidateInferRequest(req, r)) return r;
    lsx_nvfp4::LsxFastMathScope scope(EffectiveFastMathMode(cfg_));
    sample::ISampler &sampler = sample::SamplerFor(req.sampling);
    return RunUnderResidencyLock([&]() -> gpu::InferenceResult {
        auto gen = zonos::RunZonosGeneration(weights_, req, sampler, stream());
        gpu::InferenceResult out;
        out.ok = gen.ok;
        out.error_msg = gen.error_msg;
        out.ttft_ms = gen.ttft_ms;
        out.total_time_ms = gen.total_ms;
        out.num_tokens = static_cast<int>(gen.tokens.size());
        out.num_layers = weights_.cfg.num_layers;
        out.weight_resident_bytes = gen.resident_bytes;
        out.expert_cache_slots = weights_.expert_slots;
        out.eos_terminated = gen.eos_terminated;
        out.gen_tokens = std::move(gen.tokens);
        out.final_logits = std::move(gen.final_logits);
        out.first_gen_tok_id = gen.first_token;
        if (out.total_time_ms > 0.0 && out.num_tokens > 0)
            out.tokens_per_sec =
                out.num_tokens / (out.total_time_ms / 1000.0);
        if (!out.gen_tokens.empty()) {
            out.output_text = runtime::DecodeGeneratedText(
                *tok_db_, out.gen_tokens);
            out.first_gen_text = runtime::DecodeGeneratedText(
                *tok_db_, out.gen_tokens.data(), 1);
        }
        return out;
    });
}

bool ZonosMoeModel::BuildPromptInputIds(
    const ArrowTokenizerDb &tok, std::string_view raw_prompt,
    std::vector<int32_t> &out_ids) const
{
    return zonos::BuildZonosPromptIds(tok, raw_prompt, out_ids);
}

bool ZonosMoeModel::BuildConversationInputIds(
    const ArrowTokenizerDb &tok, const ChatConversation &conv,
    std::vector<int32_t> &out_ids) const
{
    return zonos::BuildZonosConversationIds(tok, conv, out_ids);
}

bool ZonosMoeModel::ParseToolCalls(
    const ArrowTokenizerDb &tok, const std::vector<int32_t> &gen_tokens,
    std::vector<ToolCall> &out_calls) const
{
    return zonos::ParseZonosToolCalls(tok, gen_tokens, out_calls);
}

gpu::InferenceResult ZonosMoeModel::SelfCheckGenerative(
    const ModelRequest &req)
{
    runtime::ParisSelfCheckOptions opts;
    opts.frame_prompt = false;
    opts.min_tokens = 2;
    opts.answer_window = 2;
    return runtime::RunParisSelfCheck(*this, req, opts);
}

void ZonosMoeModel::TeardownWeights()
{
    weights_.Free();
    TeardownContext();
}

} // namespace lsxcommon

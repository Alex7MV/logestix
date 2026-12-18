// Mistral 5 Flash model class (Model Ingestion Protocol stages 3 + 8). Owns the
// whole lifecycle: load, frozen-geometry gate, per-request decode under the
// residency lock, streaming/abort through GenerationStream, the Paris
// SelfCheck and the native tekken-v15 tool bridge.

#include "mistral_moe_flash_model.h"

#include "mistral_moe_flash_constants.h"
#include "lsxcommon/mistral_moe_tool_format.h"

#include "lsxcommon/log.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/prompt_framing.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/synthetic_geometry.h"
#include "lsxcommon/tokenizer.h"

#include <absl/strings/str_cat.h>

#include <algorithm>
#include <chrono>

namespace lsxcommon {

const std::string Mistral5FlashMoeModel::kType = "mistral-5-flash-422b";

Mistral5FlashMoeModel::Mistral5FlashMoeModel(ModelInitConfig cfg)
    : ModelBase(std::move(cfg))
{
    tokenizer_optional_ = SyntheticGeometryAllowed();
}

Mistral5FlashMoeModel::~Mistral5FlashMoeModel() { Unload(); }

void Mistral5FlashMoeModel::TeardownWeights()
{
    session_.reset();
    mistral_flash::FreeMistralFlashWeights(pw_);
    resident_bytes_ = 0;
    TeardownContext();
}

bool Mistral5FlashMoeModel::ValidateGeometry() const
{
    if (SyntheticGeometryAllowed()) return true;
    const auto &t = pw_.top;
    const bool ok =
        t.hidden == mistral_flash::frozen::kHidden &&
        t.layers == mistral_flash::frozen::kLayers &&
        t.sublayers == mistral_flash::frozen::kSublayers &&
        t.vocab == mistral_flash::frozen::kVocab &&
        t.heads == mistral_flash::frozen::kFullHeads &&
        t.kv_heads == mistral_flash::frozen::kFullKvHeads &&
        t.head_dim == mistral_flash::frozen::kFullHeadDim &&
        t.moe_inter == mistral_flash::frozen::kMoeIntermediate &&
        t.dense_inter == mistral_flash::frozen::kDenseIntermediate &&
        t.routed_latent == mistral_flash::frozen::kRoutedLatent &&
        t.num_experts == mistral_flash::frozen::kNumExperts &&
        t.top_k == mistral_flash::frozen::kTopK &&
        t.gdp_heads == mistral_flash::frozen::kGdpHeads &&
        t.index_heads == mistral_flash::frozen::kIndexHeads &&
        t.index_head_dim == mistral_flash::frozen::kIndexHeadDim &&
        t.router_bias_logit == mistral_flash::frozen::kRouterBiasLogit &&
        static_cast<float>(t.gdp_decay_lower_bound) ==
            mistral_flash::frozen::kGdpDecayLowerBound;
    if (!ok)
        log::error("[mistral-flash-model] frozen geometry mismatch after load");
    return ok;
}

bool Mistral5FlashMoeModel::Load()
{
    Unload();
    if (!BeginLoad(cfg_.model_path)) return false;
    if (!EnsureContext())
    {
        log::error("[mistral-flash-model] stream init failed");
        return AbortLoad();
    }
    std::string err;
    const cudaError_t e =
        mistral_flash::LoadMistralFlashWeights(cfg_.model_path, pw_, stream(),
                                             err);
    if (e != cudaSuccess)
    {
        log::error(absl::StrCat("[mistral-flash-model] load failed: ", err));
        return AbortLoad();
    }
    if (!ValidateGeometry()) return AbortLoad();
    if (!AcquirePermanentWeights(pw_.resident_bytes)) return AbortLoad();
    AcquireExpertCacheLease(pw_.cache.DeviceBytes(),
                            static_cast<std::uint64_t>(
                                pw_.expert_meta.pack_stride +
                                pw_.expert_meta.scale_stride),
                            static_cast<std::uint64_t>(pw_.cache.DeviceBytes()));
    resident_bytes_ = pw_.resident_bytes + pw_.cache.DeviceBytes();
    log::info(absl::StrCat("[mistral-flash-model] loaded: ", pw_.top.layers,
                           " blocks, dense ", pw_.resident_bytes >> 20,
                           " MiB, expert cache ", pw_.expert_slots,
                           " slots / ", pw_.top.num_experts * pw_.top.layers));
    FinishLoad();
    return true;
}

gpu::InferenceResult Mistral5FlashMoeModel::Infer(const ModelRequest &req)
{
    const lsx_nvfp4::LsxFastMathScope fm_scope(EffectiveFastMathMode(cfg_));
    gpu::InferenceResult r;
    if (!ValidateInferRequest(req, r)) return r;
    if (!loaded_)
    {
        r.error_msg = "model not loaded";
        return r;
    }
    if (!ContextReady())
    {
        r.error_msg = "execution context missing";
        return r;
    }
    if (req.input_ids.empty())
    {
        r.error_msg = "empty input";
        return r;
    }
    const bool has_tok = tok_db_ && tok_db_->vocab_size > 0;
    const int eos_id =
        (req.ignore_eos || !has_tok) ? kIgnoreEosTokenId : tok_db_->eos_id;
    const int capacity = static_cast<int>(req.input_ids.size()) +
                         std::max(1, req.max_gen_tokens);
    if (!session_ || session_->capacity < capacity)
    {
        session_ = std::make_unique<mistral_flash::FlashSession>();
        const cudaError_t ae =
            mistral_flash::AllocateFlashSession(pw_, capacity, *session_);
        if (ae != cudaSuccess)
        {
            session_.reset();
            r.error_msg = absl::StrCat("session allocate: ",
                                       cudaGetErrorString(ae));
            return r;
        }
    }

    lsxcommon::GenerationStream gs;
    gs.on_token = req.token_callback ? &req.token_callback : nullptr;
    gs.abort_flag = req.abort_flag;

    mistral_flash::FlashGenRequest gr;
    gr.input_ids = &req.input_ids;
    gr.max_gen_tokens = req.max_gen_tokens;
    gr.ignore_eos = req.ignore_eos;
    gr.eos_id = eos_id;
    gr.gs = &gs;
    mistral_flash::FlashGenOutput go;

    auto &sampler = sample::SamplerFor(req.sampling);
    const cudaError_t run = RunUnderResidencyLock([&] {
        return mistral_flash::RunMistralFlashGeneration(
            pw_, *session_, gr, sampler, stream(), go);
    });
    if (run != cudaSuccess)
    {
        r.error_msg = go.error_msg.empty() ? cudaGetErrorString(run)
                                           : go.error_msg;
        return r;
    }
    r.ok = true;
    r.num_tokens = static_cast<int>(go.tokens.size());
    r.num_layers = pw_.top.layers;
    r.gen_tokens = go.tokens;
    r.final_logits = go.final_logits;
    r.ttft_ms = go.ttft_ms;
    r.total_time_ms = go.total_ms;
    r.tokens_per_sec = go.total_ms > 0.0
                           ? static_cast<double>(r.num_tokens) /
                                 (go.total_ms / 1000.0)
                           : 0.0;
    r.eos_terminated = go.eos_terminated;
    r.first_gen_tok_id =
        go.tokens.empty() ? -1 : go.tokens.front();
    r.first_gen_maxv = go.first_maxv;
    r.weight_resident_bytes = resident_bytes_;
    r.expert_cache_slots = pw_.expert_slots;
    r.kv_slots_used = session_->length;
    if (has_tok)
    {
        r.output_text = runtime::DecodeGeneratedText(
            *tok_db_, r.gen_tokens.data(), r.gen_tokens.size());
        if (!r.gen_tokens.empty())
            r.first_gen_text = runtime::DecodeGeneratedText(
                *tok_db_, r.gen_tokens.data(), 1);
    }
    return r;
}

gpu::InferenceResult Mistral5FlashMoeModel::SelfCheckGenerative(
    const ModelRequest &req)
{
    // Chat model: the probe is framed by the caller/shared driver through
    // BuildPromptInputIds; the answer-window variant accepts "Paris" anywhere
    // in the generated window (reasoning models emit [THINK] tokens first,
    // which decode_drops since they are special tokens).
    runtime::ParisSelfCheckOptions opts;
    opts.frame_prompt = false;
    opts.min_tokens = 2;
    opts.answer_window = std::max(2, req.max_gen_tokens);
    opts.substring_match = true;
    return runtime::RunParisSelfCheck(*this, req, opts);
}

bool Mistral5FlashMoeModel::BuildPromptInputIds(
    const ArrowTokenizerDb &tok, std::string_view raw_prompt,
    std::vector<int32_t> &out_ids) const
{
    ChatConversation conv;
    conv.messages.push_back({"user", std::string(raw_prompt), "", {}});
    if (BuildConversationInputIds(tok, conv, out_ids)) return true;
    out_ids.clear();
    return prompt::EncodeRawPrompt(tok, raw_prompt, out_ids);
}

bool Mistral5FlashMoeModel::BuildConversationInputIds(
    const ArrowTokenizerDb &tok, const ChatConversation &conv,
    std::vector<int32_t> &out_ids) const
{
    mistral_moe::tool_format::RenderOptions opts;
    opts.format = mistral_moe::tool_format::MistralFormat::kMistral5;
    opts.reasoning_effort = "high";
    return mistral_moe::tool_format::Render(tok, conv, out_ids, true, opts);
}

bool Mistral5FlashMoeModel::ParseToolCalls(
    const ArrowTokenizerDb &tok, const std::vector<int32_t> &gen_tokens,
    std::vector<ToolCall> &out_calls) const
{
    return mistral_moe::tool_format::Parse(tok, gen_tokens, out_calls);
}

} // namespace lsxcommon

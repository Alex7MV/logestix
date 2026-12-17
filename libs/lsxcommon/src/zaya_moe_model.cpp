#include "zaya_moe_model.h"

#include "lsxcommon/log.h"
#include "lsxcommon/prompt_framing.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/tokenizer.h"
#include "lsxcommon/zaya_moe_tool_format.h"

#include <absl/strings/str_cat.h>

namespace lsxcommon {

const std::string ZayaMoeModel::kType = "zaya1.5-8b-diffusion";

ZayaMoeModel::ZayaMoeModel(ModelInitConfig cfg) : ModelBase{std::move(cfg)} {}

ZayaMoeModel::~ZayaMoeModel() { Unload(); }

void ZayaMoeModel::TeardownWeights()
{
    session_.Free();
    pw_.Free();
    TeardownContext();
}

bool ZayaMoeModel::Load()
{
    Unload();  // idempotent re-load support
    if (!BeginLoad(cfg_.model_path)) return false;

    zaya::ZayaTopology top = zaya::LoadZayaTopology(cfg_.model_path);
    if (top.num_layers <= 0 || top.hidden_size <= 0)
    {
        lsxcommon::log::error(absl::StrCat(
            "[zaya-model] topology error: ", top.error_msg,
            " (model.index.json unreadable or empty)"));
        return AbortLoad();
    }

    // Frozen-geometry passport cross-check (Model Ingestion Protocol stage 3).
    // The batch dimension is the only free one: the AR graph's shapes come
    // straight from the checkpoint's config.json.
    using namespace zaya::frozen;
    if (!SyntheticGeometryAllowed() &&
        (top.num_layers != kLayers || top.hidden_size != kHidden ||
         top.num_attention_heads != kHeads ||
         top.num_key_value_heads != kKvHeads || top.head_dim != kHeadDim ||
         top.intermediate_size != kIntermediate ||
         top.num_experts != kExperts || top.num_experts_per_tok != kTopK ||
         top.router_classes != kRouterClasses ||
         top.router_hidden_size != kRouterHidden ||
         top.cca_time0 != kCcaTime0 || top.cca_time1 != kCcaTime1 ||
         top.conv_kernel_size != kCcaKernel ||
         top.conv_channels != kConvChannels || top.vocab_size != kVocab ||
         top.rotary_dim != kRotaryDim))
    {
        lsxcommon::log::error(absl::StrCat(
            "[zaya-model] topology mismatches frozen passport (layers ",
            top.num_layers, "/", static_cast<int>(kLayers), ", hidden ",
            top.hidden_size, "/", static_cast<int>(kHidden), ", experts ",
            top.num_experts, "/", static_cast<int>(kExperts), ", vocab ",
            top.vocab_size, "/", static_cast<int>(kVocab), ", conv channels ",
            top.conv_channels, "/", static_cast<int>(kConvChannels), ")"));
        return AbortLoad();
    }
    vram_ = top.vram;
    eos_ids_.clear();
    if (top.eos_primary >= 0) eos_ids_.push_back(top.eos_primary);
    if (top.eos_secondary >= 0) eos_ids_.push_back(top.eos_secondary);

    if (!EnsureContext())
    {
        lsxcommon::log::error("[zaya-model] context create failed");
        return AbortLoad();
    }
    std::string error;
    if (!zaya::LoadZayaWeights(cfg_.model_path, pw_, stream(), error))
    {
        lsxcommon::log::error(
            absl::StrCat("[zaya-model] pinned weight load failed: ", error));
        return AbortLoad();
    }

    resident_bytes_ = pw_.resident_bytes;
    if (!AcquirePermanentWeights(pw_.resident_bytes)) return AbortLoad();

    lsxcommon::log::info(absl::StrCat(
        "[zaya-model] loaded: ", pw_.layers.size(), " layers, ",
        pw_.resident_bytes >> 20, " MiB pinned (all routed experts resident)"));
    FinishLoad();
    return true;
}

gpu::InferenceResult ZayaMoeModel::Infer(const ModelRequest &req)
{
    // Model independence: assert THIS model's fast-math policy for the call.
    const lsx_nvfp4::LsxFastMathScope fm_scope(EffectiveFastMathMode(cfg_));
    gpu::InferenceResult r;
    if (!ValidateInferRequest(req, r)) return r;
    if (!loaded_)
    {
        r.error_msg = "model not loaded";
        return r;
    }
    // A fixed-length measurement ignores EOS by passing no stop ids.
    const std::vector<int32_t> stop_ids =
        req.ignore_eos ? std::vector<int32_t>{} : eos_ids_;

    lsxcommon::GenerationStream gs;
    gs.on_token = req.token_callback ? &req.token_callback : nullptr;
    gs.abort_flag = req.abort_flag;
    r = RunUnderResidencyLock([&] {
        zaya::ZayaGenerationResult gen;
        const cudaError_t e = zaya::RunZayaGeneration(
            stream(), pw_, req.input_ids, req.max_gen_tokens, stop_ids,
            session_, gen, lsxcommon::sample::SamplerFor(req.sampling), &gs);
        gpu::InferenceResult out;
        out.ok = gen.ok && e == cudaSuccess;
        out.error_msg = gen.error_msg;
        if (!out.ok && out.error_msg.empty())
            out.error_msg = cudaGetErrorString(e);
        out.gen_tokens = gen.tokens;
        out.final_logits = gen.final_logits;
        out.num_tokens = static_cast<int>(gen.tokens.size());
        out.first_gen_tok_id = gen.first_token;
        out.ttft_ms = gen.ttft_ms;
        out.total_time_ms = gen.total_ms;
        out.tokens_per_sec =
            gen.total_ms > 0.0
                ? static_cast<double>(gen.tokens.size()) /
                      (gen.total_ms / 1000.0)
                : 0.0;
        out.eos_terminated = gen.eos_terminated;
        out.weight_resident_bytes = gen.resident_bytes;
        out.kv_slots_used = session_.kv.rows;
        out.num_layers = static_cast<int>(pw_.layers.size());
        return out;
    });
    if (r.ok)
    {
        r.output_text = runtime::DecodeGeneratedText(
            *tok_db_, r.gen_tokens.data(), r.gen_tokens.size());
        r.weight_resident_bytes = resident_bytes_ + session_.Bytes();
    }
    return r;
}

bool ZayaMoeModel::BuildPromptInputIds(const ArrowTokenizerDb &tok,
                                       std::string_view raw_prompt,
                                       std::vector<int32_t> &out_ids) const
{
    ChatConversation conv;
    conv.messages.push_back({"user", std::string(raw_prompt), "", {}});
    zaya::ZayaRenderOptions opts;
    if (zaya::RenderZayaConversationIds(tok, conv, "", opts, out_ids))
        return true;
    out_ids.clear();
    return prompt::EncodeRawPrompt(tok, raw_prompt, out_ids);
}

bool ZayaMoeModel::BuildConversationInputIds(
    const ArrowTokenizerDb &tok, const ChatConversation &conv,
    std::vector<int32_t> &out_ids) const
{
    zaya::ZayaRenderOptions opts;
    if (zaya::RenderZayaConversationIds(tok, conv, "", opts, out_ids))
        return true;
    // Fallback: the shared renderer (a floor, not a pass — the native codec is
    // what the parity gates exercise).
    const std::string text =
        tools::RenderConversation(conv, /*include_tools=*/true);
    if (text.empty()) return false;
    out_ids.clear();
    return BuildPromptInputIds(tok, text, out_ids);
}

bool ZayaMoeModel::ParseToolCalls(const ArrowTokenizerDb &tok,
                                  const std::vector<int32_t> &gen_tokens,
                                  std::vector<ToolCall> &out_calls) const
{
    return zaya::ParseZayaToolCalls(tok, gen_tokens, out_calls);
}

gpu::InferenceResult ZayaMoeModel::SelfCheckGenerative(const ModelRequest &req)
{
    // Chat model whose template opens a thinking block by default: frame the
    // raw control prompt and search a wide window, because the answer arrives
    // after the reasoning (same deviation as Flint / MiniMax / Hy-Memory).
    const runtime::ParisSelfCheckOptions opts{
        .frame_prompt = true,
        .min_tokens = 256,
        .answer_window = 96,
        .substring_match = true,
    };
    return runtime::RunParisSelfCheck(*this, req, opts);
}

} // namespace lsxcommon

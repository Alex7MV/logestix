#include "mellum_moe_model.h"

#include "lsxcommon/mellum_moe_constants.h"

#include "lsxcommon/log.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/mellum_moe_tool_format.h"
#include "lsxcommon/prompt_framing.h"
#include "lsxcommon/tokenizer.h"
#include "lsxcommon/tool_format.h"

#include <absl/strings/str_cat.h>

namespace lsxcommon {

const std::string MellumMoeModel::kType = "mellum2-12b-a2.5b-thinking";

MellumMoeModel::MellumMoeModel(ModelInitConfig cfg) : ModelBase{std::move(cfg)} {}

MellumMoeModel::~MellumMoeModel() { Unload(); }

void MellumMoeModel::TeardownWeights()
{
    scratch_.Free();
    session_.Free();
    pw_.Free();
    TeardownContext();
}

bool MellumMoeModel::Load()
{
    Unload();  // idempotent re-load support
    // A synthetic fixture tree carries no tokenizer arrows; production always
    // has them, and a real artifact without them is a broken artifact, so the
    // exemption is scoped to the test-only escape hatch exactly like alice's.
    tokenizer_optional_ = SyntheticGeometryAllowed();
    if (!BeginLoad(cfg_.model_path)) return false;

    mellum::MellumTopology top = mellum::LoadMellumTopology(cfg_.model_path);
    if (top.num_layers <= 0) {
        lsxcommon::log::error(absl::StrCat("[mellum-model] topology error: ",
                                           top.error_msg));
        return AbortLoad();
    }

    // Frozen-geometry passport cross-check (Model Ingestion Protocol step 3).
    // Every field below was a candidate for a silently wrong token: the layer
    // table decides which rope table rotates a layer, the window decides what a
    // sliding layer can see, and the expert count decides the router shape.
    using namespace mellum::frozen;
    if (!SyntheticGeometryAllowed() &&
        (top.num_layers != kLayers || top.hidden_size != kHidden ||
         top.num_experts != kNumExperts ||
         top.num_attention_heads != kHeads ||
         top.num_key_value_heads != kKvHeads || top.head_dim != kHeadDim ||
         top.vocab_size != kVocab ||
         top.moe_intermediate_size != kMoeIntermediate ||
         top.num_experts_per_tok != kTopK ||
         top.sliding_window != kWindow ||
         top.num_full_attn_layers != kNumFullAttnLayers)) {
        lsxcommon::log::error(absl::StrCat(
            "[mellum-model] topology mismatches frozen passport (layers ",
            top.num_layers, "/", static_cast<int>(kLayers), ", hidden ",
            top.hidden_size, "/", static_cast<int>(kHidden), ", experts ",
            top.num_experts, "/", static_cast<int>(kNumExperts), ", window ",
            top.sliding_window, "/", static_cast<int>(kWindow), ", full ",
            top.num_full_attn_layers, "/", static_cast<int>(kNumFullAttnLayers),
            ")"));
        return AbortLoad();
    }
    // The two rope tables are load-bearing: a tree whose full layers lost their
    // YaRN block would rotate them like plain RoPE and decode quietly wrong.
    if (!top.full_rope.yarn) {
        lsxcommon::log::error(
            "[mellum-model] index carries no yarn block for full_attention");
        return AbortLoad();
    }

    vram_ = top.vram;
    eos_ids_.clear();
    if (top.eos_token_id >= 0) eos_ids_.push_back(top.eos_token_id);

    if (!EnsureContext()) {
        lsxcommon::log::error("[mellum-model] context create failed");
        return AbortLoad();
    }

    std::string error;
    if (!mellum::LoadMellumWeights(cfg_.model_path, pw_, stream(), error)) {
        lsxcommon::log::error(
            absl::StrCat("[mellum-model] weight load failed: ", error));
        return AbortLoad();
    }
    pw_.top = top;

    resident_bytes_ = pw_.resident_bytes;
    if (!AcquirePermanentWeights(pw_.resident_bytes)) return AbortLoad();

    lsxcommon::log::info(absl::StrCat(
        "[mellum-model] loaded: ", pw_.layers.size(), " layers, ",
        pw_.resident_bytes >> 20, " MiB resident (all routed experts on device)"));
    FinishLoad();
    return true;
}

gpu::InferenceResult MellumMoeModel::Infer(const ModelRequest &req)
{
    // Model independence: assert THIS model's fast-math policy for the call.
    const lsx_nvfp4::LsxFastMathScope fm_scope(EffectiveFastMathMode(cfg_));
    gpu::InferenceResult r;
    if (!ValidateInferRequest(req, r)) return r;
    if (!loaded_) {
        r.error_msg = "model not loaded";
        return r;
    }
    // The generation driver (and the residency lock it runs under) lands in the
    // pipeline commit; until then Infer is an explicit failure rather than a
    // decode from unbuilt state.
    lsxcommon::GenerationStream gs;
    gs.on_token = req.token_callback ? &req.token_callback : nullptr;
    gs.abort_flag = req.abort_flag;
    // Session state (the KV cache and the generated tail) is created, decoded
    // through and published INSIDE the residency lock: a concurrent Unload must
    // never see a half-written cache, and a second Infer must not free the rows
    // the first one is decoding from.
    r = RunUnderResidencyLock([&] {
        return mellum::RunMellumInference(
            cfg_.model_path, req.input_ids, req.max_gen_tokens, eos_ids_, pw_,
            session_, scratch_, lsxcommon::sample::SamplerFor(req.sampling),
            stream(), req.ignore_eos, &gs);
    });
    if (r.ok) {
        r.output_text = runtime::DecodeGeneratedText(
            *tok_db_, r.gen_tokens.data(), r.gen_tokens.size());
        r.num_layers = pw_.top.num_layers;
        r.weight_resident_bytes =
            resident_bytes_ + scratch_.arena_bytes +
            static_cast<std::uint64_t>(session_.Bytes());
    }
    return r;
}

gpu::InferenceResult MellumMoeModel::SelfCheckGenerative(const ModelRequest &req)
{
    // A thinking chat model: frame the control prompt with the checkpoint's own
    // template and accept "Paris" inside the reasoning budget. MEASURED on this
    // checkpoint (2026-11-29): the first decoded token is `<think>` and the
    // answer arrives well past token 64, so a 32-token window reports a false
    // negative on a correct model. The budget is the number recorded in the
    // manifest's selfcheck_max_gen.
    const runtime::ParisSelfCheckOptions opts{
        .frame_prompt = true,
        .min_tokens = 256,
        .answer_window = 256,
        .substring_match = true,
    };
    return runtime::RunParisSelfCheck(*this, req, opts);
}

bool MellumMoeModel::BuildPromptInputIds(
    const ArrowTokenizerDb &tok, std::string_view raw_prompt,
    std::vector<int32_t> &out_ids) const
{
    ChatConversation conv;
    conv.messages.push_back({"user", std::string(raw_prompt), "", {}});
    if (BuildConversationInputIds(tok, conv, out_ids)) return true;
    out_ids.clear();
    return prompt::EncodeRawPrompt(tok, raw_prompt, out_ids);
}

bool MellumMoeModel::BuildConversationInputIds(
    const ArrowTokenizerDb &tok, const ChatConversation &conv,
    std::vector<int32_t> &out_ids) const
{
    // Native ChatML frame from the checkpoint's own chat_template.jinja. The
    // generic Hermes renderer stays as a floor only for a tokenizer that cannot
    // resolve the control markers.
    if (mellum::RenderMellumConversation(tok, conv, /*enable_thinking=*/true,
                                        out_ids))
        return true;
    out_ids.clear();
    const std::string text =
        tools::RenderConversation(conv, /*include_tools=*/true);
    if (text.empty()) return false;
    return prompt::EncodeRawPrompt(tok, text, out_ids);
}

bool MellumMoeModel::ParseToolCalls(
    const ArrowTokenizerDb &tok, const std::vector<int32_t> &gen_tokens,
    std::vector<ToolCall> &out_calls) const
{
    // The checkpoint's <tool_call> markers are plain added tokens (special:
    // false), so they survive decode; the native codec scans for them and for a
    // bare {"name":…,"arguments":…} object.
    out_calls = mellum::ParseMellumToolCalls(tok, gen_tokens);
    return true;
}

} // namespace lsxcommon

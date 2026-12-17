#include "ergo_moe_model.h"

#include "ergo_moe_constants.h"
#include "lsxcommon/ergo_tool_format.h"

#include "lsxcommon/log.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/tokenizer.h"

#include <absl/strings/str_cat.h>

namespace lsxcommon {

const std::string ErgoModel::kType = "ergo-1.0";

ErgoModel::ErgoModel(ModelInitConfig cfg) : ModelBase{std::move(cfg)} {}

ErgoModel::~ErgoModel() { Unload(); }

void ErgoModel::TeardownWeights()
{
    scratch_.Free();
    session_.Free();
    pw_.Free();
    TeardownContext();
}

bool ErgoModel::Load()
{
    Unload();  // idempotent re-load support
    if (!BeginLoad(cfg_.model_path)) return false;

    ergo::ErgoTopology top = ergo::LoadErgoTopology(cfg_.model_path);
    if (top.num_layers <= 0) {
        lsxcommon::log::error(absl::StrCat(
            "[ergo-model] topology error: ", top.error_msg));
        return AbortLoad();
    }

    // Frozen-geometry passport cross-check (Model Ingestion Protocol step 3).
    using namespace ergo::frozen;
    if (!SyntheticGeometryAllowed() &&
        (top.num_layers != kLayers || top.hidden_size != kHidden ||
         top.num_experts != kNumExperts ||
         top.num_attention_heads != kHeads ||
         top.num_key_value_heads != kKvHeads || top.head_dim != kHeadDim ||
         top.vocab_size != kVocab ||
         top.moe_intermediate_size != kMoeIntermediate ||
         top.shared_intermediate_size != kSharedIntermediate ||
         top.global_attention_every_n_layers != kGlobalAttentionEvery ||
         top.local_attention_window != kLocalWindow)) {
        lsxcommon::log::error(absl::StrCat(
            "[ergo-model] topology mismatches frozen passport (layers ",
            top.num_layers, "/", static_cast<int>(kLayers), ", hidden ",
            top.hidden_size, "/", static_cast<int>(kHidden), ", experts ",
            top.num_experts, "/", static_cast<int>(kNumExperts), ")"));
        return AbortLoad();
    }
    vram_ = top.vram;

    if (!EnsureContext()) {
        lsxcommon::log::error("[ergo-model] context create failed");
        return AbortLoad();
    }
    std::string error;
    if (!ergo::LoadErgoDenseWeights(cfg_.model_path, pw_, stream(), error)) {
        lsxcommon::log::error(
            absl::StrCat("[ergo-model] weight load failed: ", error));
        return AbortLoad();
    }

    resident_bytes_ = pw_.resident_bytes;
    // Permanent weights = the pinned dense side. The expert device cache is an
    // adaptive lease: it is sized from free VRAM and may be shrunk later.
    if (!AcquirePermanentWeights(pw_.resident_bytes - pw_.cache.DeviceBytes()) ||
        !AcquireExpertCacheLease(pw_.cache.DeviceBytes(),
                                 pw_.expert_meta.pack_stride +
                                     pw_.expert_meta.scale_stride,
                                 pw_.cache.DeviceBytes())) {
        lsxcommon::log::error("[ergo-model] governor refused the residency plan");
        return AbortLoad();
    }

    lsxcommon::log::info(absl::StrCat(
        "[ergo-model] loaded: ", pw_.layers.size(), " layers, ",
        pw_.resident_bytes >> 20, " MiB resident, ", pw_.expert_slots,
        " expert slots"));
    FinishLoad();
    return true;
}

gpu::InferenceResult ErgoModel::Infer(const ModelRequest &req)
{
    // Model independence: assert THIS model's fast-math policy for the call.
    const lsx_nvfp4::LsxFastMathScope fm_scope(EffectiveFastMathMode(cfg_));
    gpu::InferenceResult r;
    if (!ValidateInferRequest(req, r)) return r;
    if (!loaded_) {
        r.error_msg = "model not loaded";
        return r;
    }
    lsxcommon::GenerationStream gs;
    gs.on_token = req.token_callback ? &req.token_callback : nullptr;
    gs.abort_flag = req.abort_flag;
    r = RunUnderResidencyLock([&] {
        return ergo::RunErgoInference(cfg_.model_path, req.input_ids,
                                      req.max_gen_tokens, pw_, session_,
                                      scratch_,
                                      lsxcommon::sample::SamplerFor(req.sampling),
                                      stream(), req.ignore_eos, &gs);
    });
    if (r.ok) {
        r.output_text = runtime::DecodeGeneratedText(
            *tok_db_, r.gen_tokens.data(), r.gen_tokens.size());
        r.num_layers = pw_.top.num_layers;
        r.weight_resident_bytes =
            resident_bytes_ + scratch_.arena_bytes + session_.Bytes();
    }
    return r;
}

gpu::InferenceResult ErgoModel::SelfCheckGenerative(const ModelRequest &req)
{
    // Chat model: the raw control prompt is framed by the checkpoint's own
    // template, and Ergo always reasons, so "Paris" shows up a few tokens into
    // the answer window rather than in the first token.
    const runtime::ParisSelfCheckOptions opts{
        .frame_prompt = true,
        .min_tokens = 16,
        .answer_window = 16,
        .substring_match = true,
    };
    return runtime::RunParisSelfCheck(*this, req, opts);
}

bool ErgoModel::BuildPromptInputIds(const ArrowTokenizerDb &tok,
                                    std::string_view raw_prompt,
                                    std::vector<int32_t> &out_ids) const
{
    ChatConversation conv;
    conv.messages.push_back({"user", std::string(raw_prompt), "", {}});
    if (ergo::RenderErgoConversation(tok, conv, out_ids)) return true;
    out_ids.clear();
    return prompt::EncodeRawPrompt(tok, raw_prompt, out_ids);
}

bool ErgoModel::BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                          const ChatConversation &conv,
                                          std::vector<int32_t> &out_ids) const
{
    if (ergo::RenderErgoConversation(tok, conv, out_ids)) return true;
    // Fallback: the shared Hermes renderer (a floor, not a pass).
    const std::string text =
        tools::RenderConversation(conv, /*include_tools=*/true);
    if (text.empty()) return false;
    out_ids.clear();
    return BuildPromptInputIds(tok, text, out_ids);
}

bool ErgoModel::ParseToolCalls(const ArrowTokenizerDb &tok,
                               const std::vector<int32_t> &gen_tokens,
                               std::vector<ToolCall> &out_calls) const
{
    return ergo::ParseErgoToolCalls(tok, gen_tokens, out_calls);
}

} // namespace lsxcommon

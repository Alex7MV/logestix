#include "nanbeige_dense_model.h"

#include <cuda_runtime.h>

#include "fast_load_internal.h"
#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/log.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/nanbeige_tool_format.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/tokenizer.h"

#include <absl/strings/str_cat.h>

#include <cmath>
#include <string_view>

namespace lsxcommon {

const std::string NanbeigeDenseModel::kType = "nanbeige4.3-3b";

NanbeigeDenseModel::NanbeigeDenseModel(ModelInitConfig cfg)
    : ModelBase(std::move(cfg))
{
}

NanbeigeDenseModel::~NanbeigeDenseModel() { Unload(); }

void NanbeigeDenseModel::TeardownWeights()
{
    pw_.Free();
    weights_loaded_ = false;
    kv_.reset();
    session_tail_.clear();
    TeardownContext();
}

bool NanbeigeDenseModel::Load()
{
    Unload();
    tokenizer_optional_ = false;
    const FastMathMode fm = EffectiveFastMathMode(cfg_);
    if (fm != FastMathMode::kAuto) {
        lsx_nvfp4::SetLsxTcFastMath(fm == FastMathMode::kOn);
        lsx_nvfp4::SetLsxSeq1Gemv(fm == FastMathMode::kOn);
    }
    if (!BeginLoad(cfg_.model_path)) return false;
    if (!EnsureContext()) {
        lsxcommon::log::error("[nanbeige-model] stream create failed");
        return AbortLoad();
    }
    std::string err;
    const bool ok = nanbeige::LoadNanbeigePinnedWeights(
        cfg_.model_path, pw_, stream(), &err);
    fastload::StreamDrain{stream()};
    weights_loaded_ = ok;
    if (!ok) {
        lsxcommon::log::error(absl::StrCat(
            "[nanbeige-model] LoadNanbeigePinnedWeights failed: ", err));
        return AbortLoad();
    }
    resident_bytes_ = pw_.resident_bytes;
    vram_ = pw_.top.vram;
    if (!AcquirePermanentWeights(pw_.resident_bytes)) return AbortLoad();
    if (!ValidateGeometry(pw_.top)) {
        lsxcommon::log::error(absl::StrCat(
            "[nanbeige-model] geometry validation failed for ", cfg_.model_path));
        return AbortLoad();
    }
    lsxcommon::log::info(absl::StrCat(
        "[nanbeige-model] pinned weights loaded: ", pw_.layers.size(),
        " layers x ", pw_.top.num_loops, " loops (", pw_.resident_bytes,
        " bytes resident)"));
    FinishLoad();
    return true;
}

bool NanbeigeDenseModel::ValidateGeometry(
    const nanbeige::NanbeigeTopology &top) const
{
    if (SyntheticGeometryAllowed()) return true;
    const GeoFieldCheck fields[] = {
        {"hidden_size", kHiddenSize, top.hidden_size},
        {"num_layers", kNumLayers, top.num_layers},
        {"num_loops", kNumLoops, top.num_loops},
        {"num_attention_heads", kNumHeads, top.num_attention_heads},
        {"num_key_value_heads", kNumKVHeads, top.num_key_value_heads},
        {"head_dim", kHeadDim, top.head_dim},
        {"intermediate_size", kIntermediateSize, top.intermediate_size},
        {"vocab_size", kVocabSize, top.vocab_size},
        {"max_position_embeddings", nanbeige::frozen::kMaxPositionEmbeddings,
         top.max_position_embeddings},
    };
    if (!CheckGeometryFields(kType.c_str(), fields,
                             sizeof(fields) / sizeof(fields[0])))
        return false;
    if (top.skip_loop_final_norm) {
        lsxcommon::log::error(
            "[nanbeige-model] geometry mismatch: skip_loop_final_norm must be "
            "false");
        return false;
    }
    const double want_scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
    if (std::fabs(top.attention_scale - want_scale) > 1e-6 ||
        std::fabs(top.rope_theta - nanbeige::frozen::kRopeTheta) > 1.0 ||
        std::fabs(top.rms_norm_eps - nanbeige::frozen::kRmsNormEps) > 1e-9) {
        lsxcommon::log::error(absl::StrCat(
            "[nanbeige-model] geometry mismatch: attention_scale=",
            top.attention_scale, " rope_theta=", top.rope_theta,
            " rms_norm_eps=", top.rms_norm_eps));
        return false;
    }
    return true;
}

gpu::InferenceResult NanbeigeDenseModel::Infer(const ModelRequest &req)
{
    gpu::InferenceResult r;
    if (!ValidateInferRequest(req, r)) return r;

    // Model independence: this model's own kernel-routing policy for the call.
    const lsx_nvfp4::LsxFastMathScope fm_scope(EffectiveFastMathMode(cfg_));

    if (!EnsureContext()) {
        r.error_msg = "cuda init failed";
        return r;
    }
    cudaStream_t st = stream();

    return RunUnderResidencyLock([&]() -> gpu::InferenceResult {
        const bool continuation =
            kv_ && kv_->allocated() && !session_tail_.empty() &&
            req.input_ids == session_tail_;
        std::vector<int32_t> gen_input;
        if (continuation) {
            gen_input = std::vector<int32_t>{kv_->last_tok};
        } else {
            kv_.reset();
            kv_.reset(new nanbeige::NanbeigeKvCache());
            session_tail_.clear();
            gen_input = req.input_ids;
        }

        lsxcommon::GenerationStream gs;
        gs.on_token = req.token_callback ? &req.token_callback : nullptr;
        gs.abort_flag = req.abort_flag;

        nanbeige::NanbeigeGenerationResult gen;
        const int eos_id = (req.ignore_eos || !tok_db_)
                               ? lsxcommon::kIgnoreEosTokenId
                               : tok_db_->eos_id;
        const cudaError_t e = nanbeige::RunNanbeigeGeneration(
            st, pw_, gen_input, req.max_gen_tokens, eos_id, gen,
            lsxcommon::sample::SamplerFor(req.sampling), kv_.get(), &gs);
        if (e != cudaSuccess) {
            r.error_msg = runtime::CombineGenError(e, gen.error_msg);
            r.ok = false;
            kv_.reset();
            session_tail_.clear();
            return r;
        }

        const int kv_rows = (kv_ && kv_->allocated())
                                ? kv_->kv_rows
                                : static_cast<int>(gen.tokens.size()) +
                                      static_cast<int>(req.input_ids.size());
        runtime::FillInferenceResult(
            r, {.tokens = &gen.tokens,
                .final_logits = &gen.final_logits,
                .ttft_ms = gen.ttft_ms,
                .total_ms = gen.total_ms,
                .error_msg = &gen.error_msg,
                .eos_terminated = gen.eos_terminated,
                .kv_slots_used = kv_rows,
                .first_maxv = 0.f,
                .resident_bytes = gen.resident_bytes},
            pw_.top.num_layers);
        session_tail_ = r.gen_tokens;
        if (tok_db_ && !r.gen_tokens.empty())
            r.output_text = runtime::DecodeGeneratedText(*tok_db_, r.gen_tokens);
        return r;
    });
}

gpu::InferenceResult NanbeigeDenseModel::SelfCheckGenerative(
    const ModelRequest &req)
{
    // The closed-think ChatML probe continues the user sentence and answers
    // "... **Paris**." inside a short window (source-verified), so the gate
    // uses the substring/answer-window contract rather than the first-2-token
    // strict compare.
    runtime::ParisSelfCheckOptions opts;
    opts.min_tokens = 32;
    opts.answer_window = 32;
    opts.substring_match = true;
    return runtime::RunParisSelfCheck(*this, req, opts);
}

bool NanbeigeDenseModel::BuildPromptInputIds(
    const ArrowTokenizerDb &tok, std::string_view raw_prompt,
    std::vector<int32_t> &out_ids) const
{
    ChatConversation conv;
    ChatMessage user;
    user.role = "user";
    user.content = std::string(raw_prompt);
    conv.messages.push_back(std::move(user));
    return BuildConversationInputIds(tok, conv, out_ids);
}

bool NanbeigeDenseModel::BuildConversationInputIds(
    const ArrowTokenizerDb &tok, const ChatConversation &conv,
    std::vector<int32_t> &out_ids) const
{
    std::string text;
    nanbeige::RenderPolicy policy;
    policy.enable_thinking = false;
    if (!nanbeige::RenderConversation(conv, text, policy)) return false;
    return nanbeige::AppendChatIds(tok, text, out_ids);
}

bool NanbeigeDenseModel::ParseToolCalls(
    const ArrowTokenizerDb &tok, const std::vector<int32_t> &gen_tokens,
    std::vector<ToolCall> &out_calls) const
{
    return nanbeige::ParseToolCalls(tok, gen_tokens, out_calls);
}

} // namespace lsxcommon

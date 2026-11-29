#include "cosmos_dense_model.h"

#include <cuda_runtime.h>

#include <cstring>
#include <string_view>

#include <absl/strings/str_cat.h>

#include "fast_load_internal.h"
#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/tokenizer.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/tool_format.h"

namespace lsxcommon {

const std::string CosmosDenseModel::kType = "cosmos-edge";

CosmosDenseModel::CosmosDenseModel(ModelInitConfig cfg)
    : ModelBase(std::move(cfg)) {}

CosmosDenseModel::~CosmosDenseModel() { Unload(); }

void CosmosDenseModel::TeardownWeights()
{
    pw_.Free();
    weights_loaded_ = false;
    kv_.reset();
    session_tail_.clear();
    TeardownContext();
}

bool CosmosDenseModel::Load()
{
    Unload();
    tokenizer_optional_ = false;
    if (!BeginLoad(cfg_.model_path)) return false;
    if (!EnsureContext()) {
        lsxcommon::log::error("[cosmos-model] stream create failed");
        return AbortLoad();
    }

    std::string err;
    const bool ok = cosmos::LoadCosmosPinnedWeights(cfg_.model_path, pw_,
                                                   stream(), &err);
    fastload::StreamDrain{stream()};
    if (!ok) {
        lsxcommon::log::error(absl::StrCat("[cosmos-model] weight load failed: ",
                                          err));
        return AbortLoad();
    }
    weights_loaded_ = true;
    resident_bytes_ = pw_.resident_bytes;
    vram_ = pw_.top.vram;
    if (!AcquirePermanentWeights(pw_.resident_bytes)) return AbortLoad();
    if (!ValidateGeometry(pw_.top)) {
        lsxcommon::log::error(absl::StrCat(
            "[cosmos-model] geometry validation failed for ", cfg_.model_path));
        return AbortLoad();
    }
    lsxcommon::log::info(absl::StrCat("[cosmos-model] loaded ", pw_.layers.size(),
                                     " layers, ", pw_.resident_bytes,
                                     " bytes resident"));
    FinishLoad();
    return true;
}

bool CosmosDenseModel::ValidateGeometry(
    const cosmos::CosmosTopology &top) const
{
    if (SyntheticGeometryAllowed()) return true;
    const GeoFieldCheck fields[] = {
        {"hidden_size", cosmos::frozen::kHiddenSize, top.hidden_size},
        {"num_layers", cosmos::frozen::kNumLayers, top.num_layers},
        {"num_attention_heads", cosmos::frozen::kNumHeads,
         top.num_attention_heads},
        {"num_key_value_heads", cosmos::frozen::kNumKVHeads,
         top.num_key_value_heads},
        {"head_dim", cosmos::frozen::kHeadDim, top.head_dim},
        {"intermediate_size", cosmos::frozen::kIntermediateSize,
         top.intermediate_size},
        {"vocab_size", cosmos::frozen::kVocabSize, top.vocab_size},
    };
    return CheckGeometryFields(kType.c_str(), fields, 7);
}

gpu::InferenceResult CosmosDenseModel::Infer(const ModelRequest &req)
{
    gpu::InferenceResult r;
    if (!ValidateInferRequest(req, r)) return r;

    // Model independence: this model's own kernel-routing policy for the call.
    const lsx_nvfp4::LsxFastMathScope fm_scope(EffectiveFastMathMode(cfg_));

    if (!EnsureContext()) {
        r.error_msg = "cuda init failed";
        return r;
    }

    // Session state (the KV cache and the generated tail) is created, decoded
    // through and published INSIDE the residency lock: a concurrent Unload takes
    // the unique lock, so nothing here can be freed underneath the decode.
    return RunUnderResidencyLock([&]() -> gpu::InferenceResult {
        const bool continuation =
            kv_ && kv_->allocated() && !session_tail_.empty() &&
            req.input_ids == session_tail_;
        std::vector<int32_t> gen_input;
        if (continuation) {
            gen_input = std::vector<int32_t>{kv_->last_tok};
        } else {
            kv_.reset();
            kv_.reset(new cosmos::CosmosKvCache());
            session_tail_.clear();
            gen_input = req.input_ids;
        }

        cosmos::CosmosGenOptions opt;
        opt.max_gen_tokens = req.max_gen_tokens;
        opt.ignore_eos = req.ignore_eos;
        opt.eos_id = (req.ignore_eos || !tok_db_) ? kIgnoreEosTokenId
                                                  : tok_db_->eos_id;
        opt.token_callback = req.token_callback;
        opt.abort_flag = req.abort_flag;
        opt.sampling = &req.sampling;

        cosmos::CosmosGenResult gen;
        const cudaError_t e = cosmos::RunCosmosGeneration(pw_, kv_.get(),
                                                          gen_input, opt, gen);
        if (e != cudaSuccess || !gen.ok) {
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

gpu::InferenceResult CosmosDenseModel::SelfCheck(const ModelRequest &req)
{
    return runtime::RunParisSelfCheck(*this, req);
}

// ── Token bridge: filled in by the stage-4b task ──────────────────────────

bool CosmosDenseModel::BuildPromptInputIds(const ArrowTokenizerDb &tok,
                                           std::string_view raw_prompt,
                                           std::vector<int32_t> &out_ids) const
{
    return ModelBase::BuildPromptInputIds(tok, raw_prompt, out_ids);
}

bool CosmosDenseModel::BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                                 const ChatConversation &conv,
                                                 std::vector<int32_t> &out_ids) const
{
    return ModelBase::BuildConversationInputIds(tok, conv, out_ids);
}

bool CosmosDenseModel::ParseToolCalls(const ArrowTokenizerDb &tok,
                                      const std::vector<int32_t> &gen_tokens,
                                      std::vector<ToolCall> &out_calls) const
{
    return ModelBase::ParseToolCalls(tok, gen_tokens, out_calls);
}

} // namespace lsxcommon

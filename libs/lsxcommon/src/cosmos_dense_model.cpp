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
#include "lsxcommon/qwen_tool_format.h"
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
        // The house handles: one Emit per decoded token, an Aborted() poll
        // between steps, and the request's own sampler (greedy by default,
        // which is the bit-exact class the goldens pin).
        lsxcommon::GenerationStream gs;
        gs.on_token = req.token_callback ? &req.token_callback : nullptr;
        gs.abort_flag = req.abort_flag;
        opt.gs = &gs;
        opt.sampler = &sample::SamplerFor(req.sampling);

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

gpu::InferenceResult CosmosDenseModel::SelfCheckGenerative(const ModelRequest &req)
{
    // The probe is DATA, measured on the source shards with tools/cosmos_oracle.py
    // (log in the model report), not inherited from a sibling:
    //
    //   "The capital of France is"   -> " the the the first paragraph."   (raw)
    //                                -> "The assistant is writing a story." (framed)
    //   "Answer with one word only: what is the capital of France?"
    //                                -> " Paris"                          (framed)
    //
    // This checkpoint is instruction-tuned with a reasoning template; asked to
    // CONTINUE a sentence it writes prose, and no probe wording that stays a
    // bare continuation produces "Paris". The canonical question is therefore
    // asked as an instruction, the frame comes from the checkpoint's own chat
    // template, and the window is searched rather than compared on a 2-token
    // prefix. Everything else about the gate is unchanged: bit-exact logits
    // across cycles, single greedy path.
    runtime::ParisSelfCheckOptions opts;
    opts.prompt = "Answer with one word only: what is the capital of France?";
    opts.frame_prompt = true;
    opts.min_tokens = 8;
    opts.answer_window = 8;
    opts.substring_match = true;
    return runtime::RunParisSelfCheck(*this, req, opts);
}

// ── Token bridge (Model Ingestion Protocol stage 4 + 4b) ──────────────────
//
// The checkpoint's chat template is the Nemotron/Qwen ChatML XML family: a
// `<|im_start|>role\ncontent<|im_end|>` frame, a `# Tools` preamble holding a
// `<tools>` block of `<function><name>…<parameters>…` schemas, and calls shaped
// `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
// (see chat_template.jinja lines 64-180). The call FORM is byte-identical to
// Qwen's, which is why the shared XML parser is reused rather than re-written;
// the frame is rendered by the shared ChatML renderer with this checkpoint's
// policy.
//
// Two deliberate choices, both visible in the tests:
//   * thinking is CLOSED (`enable_thinking=false`). The template defaults it on,
//     but an open `<think>` block makes every gate's answer budget a reasoning
//     budget, and the parity goldens are captured in the closed state.
//   * the frame never gets a BOS: the checkpoint's tokenizer emits none
//     (`add_bos_token: false`, bos_id = -1), and the ChatML markers are the
//     only structure the model expects.
namespace {

std::vector<std::string_view> CosmosControlMarkers()
{
    return {"<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>",
            "<think>", "</think>"};
}

} // namespace

bool CosmosDenseModel::BuildPromptInputIds(const ArrowTokenizerDb &tok,
                                           std::string_view raw_prompt,
                                           std::vector<int32_t> &out_ids) const
{
    ChatConversation conv;
    ChatMessage user;
    user.role = "user";
    user.content = std::string(raw_prompt);
    conv.messages.push_back(std::move(user));
    return BuildConversationInputIds(tok, conv, out_ids);
}

bool CosmosDenseModel::BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                                 const ChatConversation &conv,
                                                 std::vector<int32_t> &out_ids) const
{
    out_ids.clear();
    ChatConversation safe = conv;
    for (auto &m : safe.messages)
        m.content = tools::NeutralizeControlMarkers(m.content,
                                                    CosmosControlMarkers());
    std::string text;
    // `lsxcommon::QwenRenderPolicy` is declared in the lsxcommon namespace, not
    // in a `qwen` sub-namespace: the codec is model-neutral by design and the
    // family only chooses a policy.
    QwenRenderPolicy policy;
    policy.enable_thinking = false;
    if (!RenderQwenConversation(safe, text, policy)) return false;

    // The generation prompt is the checkpoint's OWN, and it differs from the
    // qwen spelling in a way that changes the answer:
    //     chat_template.jinja: '<|im_start|>assistant\n<think></think>'
    //     qwen renderer:       '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    // The template leaves no newline inside or after the closed block, and a
    // model handed the four-newline form continues a formatted block instead of
    // answering (measured: the same prompt answers "Paris" under the template's
    // form and degenerates under the other). Swap the suffix rather than clone
    // the whole renderer: everything else is byte-identical.
    constexpr std::string_view kQwenSuffix =
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    constexpr std::string_view kCosmosSuffix =
        "<|im_start|>assistant\n<think></think>";
    if (text.size() >= kQwenSuffix.size() &&
        text.compare(text.size() - kQwenSuffix.size(), kQwenSuffix.size(),
                     kQwenSuffix) == 0) {
        text.resize(text.size() - kQwenSuffix.size());
        text += kCosmosSuffix;
    } else {
        // A renderer change that stops producing that suffix must not silently
        // ship a different prompt: say so.
        lsxcommon::log::warn(
            "[cosmos-model] generation prompt did not end in the expected "
            "closed-think suffix; using the shared renderer's form verbatim");
    }
    return AppendQwenChatIds(tok, text, out_ids);
}

bool CosmosDenseModel::ParseToolCalls(const ArrowTokenizerDb &tok,
                                      const std::vector<int32_t> &gen_tokens,
                                      std::vector<ToolCall> &out_calls) const
{
    // Native XML first (the template's own form)...
    if (!tools::DecodeAndParseToolCalls(tok, gen_tokens, out_calls,
                                        &ParseQwenToolCallText))
        return false;
    if (!out_calls.empty()) return true;
    // ...then the generic Hermes and bare-JSON fallbacks. A checkpoint that
    // emits `{"name":…,"arguments":…}` with no wrapper is a real case, and the
    // base implementation already knows it; re-implementing it here would be a
    // second parser to keep in step.
    return ModelBase::ParseToolCalls(tok, gen_tokens, out_calls);
}

} // namespace lsxcommon

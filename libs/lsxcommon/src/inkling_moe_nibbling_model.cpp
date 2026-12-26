#include "inkling_moe_nibbling_model.h"

#include "inkling_moe_nibbling_constants.h"
#include "lsxcommon/inkling_moe_inference_pipeline.h"
#include "lsxcommon/inkling_moe_load.h"
#include "lsxcommon/inkling_moe_nibbling_tool_format.h"
#include "lsxcommon/layer_codec_map.h"
#include "lsxcommon/log.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/prompt_bridge.h"
#include "lsxstorage/artifact.h"

#include <absl/strings/str_format.h>

#include <cstdlib>
#include <fstream>
#include <utility>

namespace lsxcommon {

const std::string InklingMoeNibblingModel::kType = "nibbling";

namespace {

int EnvInt(const char *name, int dflt)
{
    if (const char *v = std::getenv(name))
        if (const int parsed = std::atoi(v); parsed > 0) return parsed;
    return dflt;
}

}  // namespace

InklingMoeNibblingModel::InklingMoeNibblingModel(ModelInitConfig cfg)
    : ModelBase(std::move(cfg))
{
}

InklingMoeNibblingModel::~InklingMoeNibblingModel()
{
    Unload();
}

bool InklingMoeNibblingModel::Load()
{
    if (loaded_) return true;
    tokenizer_optional_ = SyntheticGeometryAllowed();
    if (!BeginLoad(cfg_.model_path)) return AbortLoad();

    auto st = inkling::LoadInklingTopology(cfg_.model_path, top_);
    if (!st.ok()) {
        log::error(absl::StrFormat("[nibbling] topology load failed: %s",
                                   st.ToString()));
        return AbortLoad();
    }
    if (!inkling::NibblingTopologyMatchesFrozen(top_)) {
        log::error("[nibbling] frozen geometry mismatch");
        return AbortLoad();
    }
    if (!EnsureContext()) {
        log::error("[nibbling] cuda context init failed");
        return AbortLoad();
    }
    cudaStreamSynchronize(stream());

    {
        std::vector<uint64_t> layer_codec;
        if (const auto *a = artifact(); a != nullptr && !a->layer_codec.empty()) {
            layer_codec = a->layer_codec;
        } else {
            layer_codec =
                lsx::storage::ScanArtifactTree(cfg_.model_path).layer_codec;
        }
        ProjectLayerCodecs(layer_codec, &top_.expert_nvfp4, &top_.expert_fp8);
    }

    pw_.top = top_;
    if (!inkling::LoadInklingPinnedWeights(cfg_.model_path, pw_, stream())) {
        log::error("[nibbling] pinned weight load failed");
        return AbortLoad();
    }
    cudaStreamSynchronize(stream());
    experts_ = std::make_unique<inkling::InklingExpertDb>(
        inkling::LoadInklingExpertIndex(
            cfg_.model_path, top_.num_layers, top_.num_experts,
            inkling::InklingResolveExpertWindow(
                top_, EnvInt("LSX_INKLING_MAX_OPEN", 4096)),
            /*warm_on_load=*/false));

    if (!scratch_.Allocate(top_, inkling::kMaxContext, stream())) {
        log::error("[nibbling] decode scratch allocation failed");
        return AbortLoad();
    }

    weights_loaded_ = true;
    resident_bytes_ = pw_.resident_bytes +
                      static_cast<std::uint64_t>(scratch_.arena_bytes +
                                                 scratch_.expert_stage_bytes);
    if (!AcquirePermanentWeights(resident_bytes_)) return AbortLoad();
    FinishLoad();
    return true;
}

gpu::InferenceResult InklingMoeNibblingModel::Infer(const ModelRequest &req)
{
    gpu::InferenceResult r;
    if (!ValidateInferRequest(req, r)) return r;
    if (!weights_loaded_) {
        r.error_msg = "nibbling weights not loaded";
        return r;
    }

    const lsx_nvfp4::LsxFastMathScope fm_scope(EffectiveFastMathMode(cfg_));

    if (!EnsureContext()) {
        r.error_msg = "cuda init failed";
        return r;
    }
    const int eos_id =
        (req.ignore_eos || !tok_db_) ? kIgnoreEosTokenId : tok_db_->eos_id;

    lsxcommon::GenerationStream gs;
    gs.on_token = req.token_callback ? &req.token_callback : nullptr;
    gs.abort_flag = req.abort_flag;

    sample::ISampler &sampler = sample::SamplerFor(req.sampling);
    inkling::InklingGenerationResult gen;
    const auto ec = this->RunUnderResidencyLock([&]() {
        return inkling::RunInklingGeneration(
            stream(), pw_, *experts_, session_, scratch_, req.input_ids,
            req.max_gen_tokens, std::vector<int32_t>{eos_id},
            static_cast<float>(top_.final_logit_softcap), top_.unpadded_vocab,
            sampler, gen, &gs);
    });
    if (ec != cudaSuccess || !gen.ok) {
        r.error_msg = gen.error_msg.empty() ? "nibbling cuda error"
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

gpu::InferenceResult InklingMoeNibblingModel::SelfCheckGenerative(
    const ModelRequest &req)
{
    runtime::ParisSelfCheckOptions opts;
    // The shared driver already framed the probe via
    // `selfcheck_frame_prompt=true`; framing again would double-frame it.
    opts.frame_prompt = false;
    opts.min_tokens = 2;
    // Nibbling is a reasoning post-train: it emits the assistant marker and a
    // short chain before the answer. The 64-token real-weight probe (2026-12-26)
    // reaches "Paris" inside 32 tokens, so gate the whole window rather than a
    // strict prefix; the same contract the Inkling-2-Mini reasoning sibling uses.
    opts.answer_window = 32;
    opts.substring_match = true;
    return runtime::RunParisSelfCheck(*this, req, opts);
}

bool InklingMoeNibblingModel::BuildPromptInputIds(
    const ArrowTokenizerDb &tok, std::string_view raw_prompt,
    std::vector<int32_t> &out_ids) const
{
    ChatConversation conv;
    conv.messages.push_back(
        {"user", std::string(raw_prompt), std::string(), {}});
    std::vector<InklingSegment> segs;
    if (!RenderNibblingConversation(conv, segs)) return false;
    if (NibblingMarkerId(tok, "<|message_user|>") < 0)
        return prompt::EncodeRawPrompt(tok, raw_prompt, out_ids);
    return AppendNibblingIds(tok, segs, out_ids);
}

bool InklingMoeNibblingModel::BuildConversationInputIds(
    const ArrowTokenizerDb &tok, const ChatConversation &conv,
    std::vector<int32_t> &out_ids) const
{
    std::vector<InklingSegment> segs;
    if (!RenderNibblingConversation(conv, segs)) return false;
    if (NibblingMarkerId(tok, "<|message_user|>") < 0)
        return BuildPromptInputIds(tok, NibblingSegmentsText(segs), out_ids);
    return AppendNibblingIds(tok, segs, out_ids);
}

bool InklingMoeNibblingModel::ParseToolCalls(
    const ArrowTokenizerDb &tok, const std::vector<int32_t> &gen_tokens,
    std::vector<ToolCall> &out_calls) const
{
    out_calls.clear();
    if (gen_tokens.empty()) return true;
    const int32_t invoke = NibblingMarkerId(tok, "<|content_invoke_tool_json|>");
    const int32_t end_msg = NibblingMarkerId(tok, "<|end_message|>");
    if (invoke < 0) {
        std::string text(4096, '\0');
        std::size_t cap = text.size();
        for (int attempt = 0; attempt < 8; ++attempt) {
            const int rc = arrow_tokenizer_decode(
                tok, gen_tokens.data(), gen_tokens.size(), text.data(), &cap);
            if (rc == 0) {
                text.resize(cap);
                out_calls = tools::ParseToolCallsText(text);
                return true;
            }
            if (rc == -2 && cap > text.size() && cap <= (1u << 20)) {
                text.resize(cap);
                continue;
            }
            break;
        }
        return false;
    }

    std::size_t i = 0;
    while (i < gen_tokens.size()) {
        if (gen_tokens[i] != invoke) {
            ++i;
            continue;
        }
        std::size_t j = i + 1;
        while (j < gen_tokens.size() && gen_tokens[j] != end_msg &&
               gen_tokens[j] != invoke)
            ++j;
        if (j <= i + 1) {
            i = j;
            continue;
        }
        std::string text((j - i) * 8 + 16, '\0');
        std::size_t cap = text.size();
        if (arrow_tokenizer_decode(tok, gen_tokens.data() + i + 1, j - i - 1,
                                   text.data(), &cap) == 0) {
            text.resize(cap);
            ParseNibblingToolCalls(
                "<|content_invoke_tool_json|>" + text, out_calls);
        }
        i = j;
    }
    return true;
}

bool InklingMoeNibblingModel::TraceForward(
    const std::vector<int32_t> &tokens, const std::string &path)
{
    if (!weights_loaded_ || !experts_) return false;
    if (!EnsureContext()) return false;
    std::vector<float> states;
    std::vector<float> logits;
    std::vector<float> pos0;
    const auto ec = inkling::RunInklingForwardTrace(
        stream(), pw_, *experts_, session_, scratch_, tokens,
        static_cast<float>(top_.final_logit_softcap), top_.unpadded_vocab,
        states, &logits, &pos0);
    if (ec != cudaSuccess) {
        log::error(absl::StrFormat("[nibbling] trace failed (cuda %d)",
                                   static_cast<int>(ec)));
        return false;
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char *>(states.data()),
              static_cast<std::streamsize>(states.size() * sizeof(float)));
    if (!out.good()) return false;
    std::ofstream lo(path + ".logits", std::ios::binary);
    if (!lo) return false;
    lo.write(reinterpret_cast<const char *>(logits.data()),
             static_cast<std::streamsize>(logits.size() * sizeof(float)));
    if (!lo.good()) return false;
    std::ofstream po(path + ".pos0", std::ios::binary);
    if (!po) return false;
    po.write(reinterpret_cast<const char *>(pos0.data()),
             static_cast<std::streamsize>(pos0.size() * sizeof(float)));
    return po.good();
}

void InklingMoeNibblingModel::TeardownWeights()
{
    scratch_.Free();
    session_.Free();
    if (experts_) {
        inkling::FreeInklingExpertIndex(*experts_);
        experts_.reset();
    }
    if (weights_loaded_) {
        inkling::FreeInklingPinnedWeights(pw_);
        weights_loaded_ = false;
    }
    TeardownContext();
}

}  // namespace lsxcommon
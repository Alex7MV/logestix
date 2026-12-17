#include "nemotron_dense_model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <absl/strings/str_cat.h>

#include "fast_load_internal.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/sampling.h"
#include "lsxcommon/tokenizer.h"

namespace lsxcommon {

const std::string NemotronDenseDecisionModel::kType =
    nemotron_decision::frozen::kType;

NemotronDenseDecisionModel::NemotronDenseDecisionModel(ModelInitConfig cfg)
    : ModelBase(std::move(cfg))
{
}

NemotronDenseDecisionModel::~NemotronDenseDecisionModel() { Unload(); }

void NemotronDenseDecisionModel::TeardownWeights()
{
    pw_.Free();
    weights_loaded_ = false;
    TeardownContext();
}

bool NemotronDenseDecisionModel::Load()
{
    Unload();
    tokenizer_optional_ = false;
    if (!BeginLoad(cfg_.model_path)) return false;
    if (!EnsureContext()) {
        log::error("[nemotron-decision-model] stream create failed");
        return AbortLoad();
    }
    std::string err;
    const bool ok = nemotron_decision::LoadNemotronDecisionPinnedWeights(
        cfg_.model_path, pw_, stream(), &err);
    fastload::StreamDrain{stream()};
    if (!ok) {
        log::error(absl::StrCat("[nemotron-decision-model] weight load "
                                "failed: ",
                                err));
        return AbortLoad();
    }
    weights_loaded_ = true;
    resident_bytes_ = pw_.resident_bytes;
    vram_ = pw_.top.vram;
    if (!AcquirePermanentWeights(pw_.resident_bytes)) return AbortLoad();
    if (!ValidateGeometry(pw_.top)) {
        log::error(absl::StrCat(
            "[nemotron-decision-model] geometry validation failed for ",
            cfg_.model_path));
        return AbortLoad();
    }

    // Decision config + frozen template from the converted index.
    if (!nemotron_decision::ParseDecisionConfigJson(pw_.top.decision_json,
                                                    decision_cfg_, err)) {
        log::error(absl::StrCat("[nemotron-decision-model] decision config: ",
                                err));
        return AbortLoad();
    }
    if (pw_.top.decision_template !=
        nemotron_decision::frozen::kDecisionTemplate) {
        log::error("[nemotron-decision-model] decision template differs from "
                   "the frozen template");
        return AbortLoad();
    }
    if (decision_cfg_.readout_token_id != pw_.top.readout_token_id ||
        decision_cfg_.state_end_token_id != pw_.top.state_end_token_id) {
        log::error("[nemotron-decision-model] decision.json readout/state_end "
                   "ids disagree with the index");
        return AbortLoad();
    }

    log::info(absl::StrCat("[nemotron-decision-model] loaded ",
                           pw_.layers.size(), " layers, ",
                           pw_.resident_bytes, " bytes resident"));
    FinishLoad();
    return true;
}

bool NemotronDenseDecisionModel::ValidateGeometry(
    const nemotron_decision::NemotronDecisionTopology &top) const
{
    if (SyntheticGeometryAllowed()) return true;
    namespace F = nemotron_decision::frozen;
    const GeoFieldCheck fields[] = {
        {"hidden_size", F::kHiddenSize, top.hidden_size},
        {"num_layers", F::kNumLayers, top.num_layers},
        {"num_attention_heads", F::kNumHeads, top.num_attention_heads},
        {"num_key_value_heads", F::kNumKVHeads, top.num_key_value_heads},
        {"head_dim", F::kHeadDim, top.head_dim},
        {"intermediate_size", F::kIntermediateSize, top.intermediate_size},
        {"vocab_size", F::kVocabSize, top.vocab_size},
        {"readout_token_id", F::kReadoutTokenId, top.readout_token_id},
        {"state_end_token_id", F::kStateEndTokenId, top.state_end_token_id},
    };
    return CheckGeometryFields(kType.c_str(), fields,
                               sizeof(fields) / sizeof(fields[0]));
}

gpu::InferenceResult NemotronDenseDecisionModel::Infer(const ModelRequest &req)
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

    lsxcommon::GenerationStream gs;
    gs.on_token = req.token_callback ? &req.token_callback : nullptr;
    gs.abort_flag = req.abort_flag;

    // The decision model samples no token stream; the request's policy is
    // accepted through the shared sampler selection so the interface contract
    // is honoured (greedy argmax of the readout logits is emitted once).
    auto &sampler = sample::SamplerFor(req.sampling);
    (void)sampler;

    return RunUnderResidencyLock([&]() -> gpu::InferenceResult {
        if (gs.Aborted()) {
            r.error_msg.clear();
            runtime::FillInferenceResult(
                r,
                {.tokens = &empty_tokens_,
                 .final_logits = nullptr,
                 .ttft_ms = 0.0,
                 .total_ms = 0.0,
                 .error_msg = nullptr,
                 .eos_terminated = false,
                 .kv_slots_used = 0,
                 .first_maxv = 0.f,
                 .resident_bytes = pw_.resident_bytes},
                pw_.top.num_layers);
            return r;
        }
        nemotron_decision::NemotronDecisionReadInput read;
        read.input_ids = req.input_ids;
        read.position_ids.resize(read.input_ids.size());
        for (size_t i = 0; i < read.position_ids.size(); ++i)
            read.position_ids[i] = static_cast<int32_t>(i);
        read.marks = {static_cast<int32_t>(read.input_ids.size())};
        read.layout_mode = 0;
        read.state_length = 0;

        nemotron_decision::NemotronDecisionForwardResult gen;
        const cudaError_t e = nemotron_decision::RunNemotronDecisionForward(
            st, pw_, read, gen);
        if (e != cudaSuccess || !gen.ok) {
            r.error_msg = runtime::CombineGenError(e, gen.error_msg);
            r.ok = false;
            return r;
        }
        const auto &logits = gen.mark_logits.front();
        int32_t best = 0;
        for (int32_t i = 1; i < static_cast<int32_t>(logits.size()); ++i)
            if (logits[static_cast<size_t>(i)] >
                logits[static_cast<size_t>(best)])
                best = i;
        std::vector<int32_t> tokens = {best};
        runtime::FillInferenceResult(
            r,
            {.tokens = &tokens,
             .final_logits = &logits,
             .ttft_ms = gen.total_ms,
             .total_ms = gen.total_ms,
             .error_msg = &gen.error_msg,
             .eos_terminated = false,
             .kv_slots_used = static_cast<int>(req.input_ids.size()),
             .first_maxv = 0.f,
             .resident_bytes = pw_.resident_bytes},
            pw_.top.num_layers);
        if (!gs.Aborted()) gs.Emit(static_cast<std::uint32_t>(best), 0u);
        if (tok_db_)
            r.output_text = runtime::DecodeGeneratedText(*tok_db_, r.gen_tokens);
        return r;
    });
}

gpu::InferenceResult NemotronDenseDecisionModel::SelfCheck(
    const ModelRequest &req)
{
    // PAUSED at the selfcheck stage: a decision model has no Paris token probe;
    // the dedicated DECSelfCheck (decision determinism) is designed separately.
    gpu::InferenceResult r;
    r.ok = false;
    r.error_msg =
        "nemotron decision model: token SelfCheck is not applicable; the "
        "dedicated DECSelfCheck gate is not implemented yet";
    (void)req;
    return r;
}

bool NemotronDenseDecisionModel::RunDecision(const std::string &request_json,
                                             const std::string &layout_override,
                                             DecisionRunOutput &out)
{
    out = DecisionRunOutput{};
    if (!loaded_ || !weights_loaded_) {
        out.error_msg = "model not loaded";
        return false;
    }
    nemotron_decision::DecisionRequest request;
    if (!nemotron_decision::ParseDecisionRequestJson(
            request_json, decision_cfg_, request, out.error_msg))
        return false;
    if (!DecideParsed(request, layout_override, out)) return false;
    out.ok = true;
    return true;
}

bool NemotronDenseDecisionModel::DecideJson(const std::string &request_json,
                                            std::string &answers_json,
                                            std::string &error)
{
    DecisionRunOutput out;
    const bool ok = RunDecision(request_json, "", out);
    answers_json = out.answers_json;
    error = out.error_msg;
    return ok;
}

bool NemotronDenseDecisionModel::Decide(
    const nemotron_decision::DecisionRequest &request,
    const std::string &layout_override, std::string &answers_json,
    std::string &error)
{
    if (!loaded_ || !weights_loaded_ || !tok_db_) {
        error = "model not loaded";
        return false;
    }
    DecisionRunOutput out;
    if (!DecideParsed(request, layout_override, out)) {
        error = out.error_msg;
        answers_json.clear();
        return false;
    }
    answers_json = out.answers_json;
    error.clear();
    return true;
}

bool NemotronDenseDecisionModel::DecideParsed(
    const nemotron_decision::DecisionRequest &request,
    const std::string &layout_override, DecisionRunOutput &out)
{
    if (!tok_db_) {
        out.error_msg = "tokenizer not loaded";
        return false;
    }
    if (!EnsureContext()) {
        out.error_msg = "cuda init failed";
        return false;
    }
    const lsx_nvfp4::LsxFastMathScope fm_scope(EffectiveFastMathMode(cfg_));
    cudaStream_t st = stream();

    std::vector<nemotron_decision::DecisionPreparedRead> reads;
    if (!nemotron_decision::PrepareDecisionReads(
            *tok_db_, decision_cfg_, request, layout_override, reads,
            out.error_msg))
        return false;

    return RunUnderResidencyLock([&]() -> bool {
        out.answers_json = "{";
        out.questions.clear();
        bool first_answer = true;
        for (const auto &read : reads) {
            nemotron_decision::NemotronDecisionReadInput input;
            input.input_ids = read.input_ids;
            input.position_ids = read.position_ids;
            input.marks = read.marks;
            input.layout_mode = static_cast<int>(read.layout);
            input.state_length = read.state_length;

            nemotron_decision::NemotronDecisionForwardResult gen;
            const cudaError_t e =
                nemotron_decision::RunNemotronDecisionForward(st, pw_, input,
                                                              gen);
            if (e != cudaSuccess || !gen.ok) {
                out.error_msg = runtime::CombineGenError(e, gen.error_msg);
                return false;
            }
            for (size_t qi = 0; qi < read.question_names.size(); ++qi) {
                const auto &name = read.question_names[qi];
                const nemotron_decision::DecisionQuestion *q = nullptr;
                for (const auto &cand : request.questions)
                    if (cand.name == name) {
                        q = &cand;
                        break;
                    }
                if (q == nullptr) {
                    out.error_msg = "internal: question " + name + " not found";
                    return false;
                }
                nemotron_decision::DecisionScore score;
                DecisionQuestionLogits ql;
                ql.name = name;
                ql.type = q->type == nemotron_decision::QuestionType::kNoul
                              ? "noul"
                              : (q->type == nemotron_decision::QuestionType::kChoice
                                     ? "choice"
                                     : "score");
                for (const auto &opt : q->options) score.options.push_back(opt.label);
                for (const auto &opt : q->options) {
                    score.descriptions_json.push_back(opt.meaning_json);
                    ql.options.push_back(opt.label);
                }
                for (const auto &lbl : q->labels) ql.labels.push_back(lbl);
                const auto &cand_ids = read.candidate_ids[qi];
                const auto &logits = gen.mark_logits[qi];
                score.logits.reserve(cand_ids.size());
                ql.logits.reserve(cand_ids.size());
                for (int32_t id : cand_ids) {
                    if (id < 0 || static_cast<size_t>(id) >= logits.size()) {
                        out.error_msg = "label token id out of range";
                        return false;
                    }
                    const float v = logits[static_cast<size_t>(id)];
                    score.logits.push_back(static_cast<double>(v));
                    ql.logits.push_back(v);
                }
                out.questions.push_back(std::move(ql));
                const std::string ans = nemotron_decision::DecodeDecisionAnswer(
                    q->type, decision_cfg_, score);
                if (!first_answer) out.answers_json += ", ";
                first_answer = false;
                nemotron_decision::AppendJsonString(name, out.answers_json);
                out.answers_json += ": ";
                out.answers_json += ans;
            }
        }
        out.answers_json += "}";
        return true;
    });
}

} // namespace lsxcommon

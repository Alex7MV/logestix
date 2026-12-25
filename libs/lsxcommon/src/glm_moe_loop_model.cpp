#include "glm_moe_loop_model.h"

#include "glm_moe_loop_constants.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_runtime.h"
#include "lsxcommon/prompt_framing.h"
#include "lsxcommon/tool_format.h"
#include "lsxcommon/hybrid_policy.h"
#include "lsxcommon/exec_dispatch.h"
#include "lsxnetwork/json_escape.h"

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>
#include <simdjson.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace lsxcommon {

using lsxnetwork::json::JsonEscape;

const std::string GlmLoopModel::kType = "glm-5.4";

namespace {

bool HostExpertsWanted()
{
    const hybrid::Mode mode = hybrid::ParseMode(std::getenv("LSX_CPU_MOE"));
    return hybrid::ShouldStartHybrid(
        mode, /*auto_host_experts=*/true,
        exec::ActiveExecPlan().cpu_avx512_expert_gemv);
}

size_t HostExpertStoreMaxOpen()
{
    return HostExpertsWanted()
               ? static_cast<size_t>(glm_moe_loop::frozen::kLayers) *
                     glm_moe_loop::frozen::kExperts
               : 0;
}

constexpr const char *kGlmLoopSentinels[] = {
    "[gMASK]",       "<sop>",         "<|system|>",
    "<|user|>",      "<|assistant|>", "<|observation|>",
};

std::string_view GlmTrim(std::string_view s)
{
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                          s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                          s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

std::string GlmSerialize(simdjson::dom::element e)
{
    using simdjson::dom::element_type;
    switch (e.type()) {
        case element_type::OBJECT: {
            std::string out = "{";
            bool first = true;
            for (auto [k, v] : e.get_object()) {
                if (!first) out += ",";
                first = false;
                out += "\"" + JsonEscape(k) + "\":" + GlmSerialize(v);
            }
            return out + "}";
        }
        case element_type::ARRAY: {
            std::string out = "[";
            bool first = true;
            for (auto v : e.get_array()) {
                if (!first) out += ",";
                first = false;
                out += GlmSerialize(v);
            }
            return out + "]";
        }
        case element_type::STRING:
            return "\"" + JsonEscape(e.get_string().value_unsafe()) + "\"";
        case element_type::INT64:
            return std::to_string(e.get_int64().value_unsafe());
        case element_type::UINT64:
            return std::to_string(e.get_uint64().value_unsafe());
        case element_type::DOUBLE: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g",
                          e.get_double().value_unsafe());
            return std::string(buf);
        }
        case element_type::BOOL:
            return e.get_bool().value_unsafe() ? "true" : "false";
        default:
            return "null";
    }
}

bool RenderGlmLoopConversation(const ChatConversation &conv, std::string &out)
{
    static const std::vector<std::string_view> kMarkers = [] {
        std::vector<std::string_view> m;
        for (const char *s : kGlmLoopSentinels) m.emplace_back(s);
        return m;
    }();
    const auto esc = [](std::string_view s) {
        return tools::NeutralizeControlMarkers(s, kMarkers);
    };
    out = "[gMASK]<sop><|system|>Reasoning Effort: Max";
    if (!conv.tools.empty()) {
        out += "<|system|>\n# Tools\n\n"
               "You may call one or more functions to assist with the user "
               "query.\n\n"
               "You are provided with function signatures within "
               "<tools></tools> XML tags:\n<tools>";
        for (const ToolSpec &t : conv.tools) {
            out += "\n\n{\"name\": \"";
            out += JsonEscape(esc(t.name));
            out += "\", \"description\": \"";
            out += JsonEscape(esc(t.description));
            out += "\", \"parameters\": ";
            out += t.parameters_json.empty() ? std::string("{}")
                                             : esc(t.parameters_json);
            out += "}\n";
        }
        out += "\n\n</tools>\n\n"
               "For each function call, output the function name and "
               "arguments within the following XML format:\n"
               "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key>"
               "<arg_value>{arg-value-1}</arg_value>"
               "<arg_key>{arg-key-2}</arg_key>"
               "<arg_value>{arg-value-2}</arg_value>...</tool_call>";
    }

    bool in_observation = false;
    simdjson::dom::parser parser;
    for (const ChatMessage &m : conv.messages) {
        if (m.role == "system") {
            out += "<|system|>" + esc(m.content);
            in_observation = false;
        } else if (m.role == "user") {
            out += "<|user|>" + esc(m.content);
            in_observation = false;
        } else if (m.role == "assistant") {
            out += "<|assistant|><think></think>";
            const std::string body = esc(m.content);
            out.append(GlmTrim(body));
            for (const ToolCall &c : m.tool_calls) {
                out += "<tool_call>" + esc(c.name);
                if (!c.arguments_json.empty()) {
                    simdjson::dom::element args;
                    simdjson::padded_string padded(c.arguments_json);
                    if (parser.parse(padded).get(args) == simdjson::SUCCESS &&
                        args.type() == simdjson::dom::element_type::OBJECT) {
                        for (auto [k, v] : args.get_object()) {
                            out += "<arg_key>" + esc(k) + "</arg_key>";
                            out += "<arg_value>";
                            if (v.type() == simdjson::dom::element_type::STRING)
                                out += esc(v.get_string().value_unsafe());
                            else
                                out += GlmSerialize(v);
                            out += "</arg_value>";
                        }
                    }
                }
                out += "</tool_call>";
            }
            in_observation = false;
        } else if (m.role == "tool") {
            if (!in_observation) {
                out += "<|observation|>";
                in_observation = true;
            }
            out += "<tool_response>" + esc(m.content) + "</tool_response>";
        } else {
            return false;
        }
    }
    out += "<|assistant|><think>";
    return true;
}

bool EncodeGlmLoopFrame(const ArrowTokenizerDb &tok, const std::string &text,
                        std::vector<int32_t> &out_ids)
{
    if (arrow_tokenizer_lookup(tok, "<|system|>", 10) < 0 ||
        arrow_tokenizer_lookup(tok, "<|user|>", 8) < 0)
        return false;
    out_ids.clear();
    size_t i = 0, run = 0;
    auto flush = [&](size_t end) {
        if (end <= run) return true;
        return tools::AppendEncoded(
            tok, std::string_view(text).substr(run, end - run), out_ids);
    };
    while (i < text.size()) {
        bool matched = false;
        for (const char *s : kGlmLoopSentinels) {
            const size_t n = std::strlen(s);
            if (text.compare(i, n, s) == 0) {
                if (!flush(i)) return false;
                const int32_t id = arrow_tokenizer_lookup(tok, s, n);
                if (id < 0) return false;
                out_ids.push_back(id);
                i += n;
                run = i;
                matched = true;
                break;
            }
        }
        if (!matched) ++i;
    }
    return flush(text.size());
}

std::vector<ToolCall> ParseGlmLoopToolCalls(std::string_view text)
{
    std::vector<ToolCall> calls;
    simdjson::dom::parser parser;
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    constexpr std::string_view kArgKey = "<arg_key>";
    constexpr std::string_view kArgKeyEnd = "</arg_key>";
    constexpr std::string_view kArgVal = "<arg_value>";
    constexpr std::string_view kArgValEnd = "</arg_value>";
    size_t pos = 0;
    while (true) {
        const size_t b = text.find(kOpen, pos);
        if (b == std::string_view::npos) break;
        const size_t e = text.find(kClose, b + kOpen.size());
        if (e == std::string_view::npos) break;
        const std::string_view body =
            text.substr(b + kOpen.size(), e - (b + kOpen.size()));
        pos = e + kClose.size();

        std::string args = "{";
        bool first = true;
        size_t kp = 0;
        while (true) {
            const size_t kb = body.find(kArgKey, kp);
            if (kb == std::string_view::npos) break;
            const size_t kstart = kb + kArgKey.size();
            const size_t kend = body.find(kArgKeyEnd, kstart);
            if (kend == std::string_view::npos) break;
            const std::string key(GlmTrim(body.substr(kstart, kend - kstart)));
            const size_t vb = body.find(kArgVal, kend + kArgKeyEnd.size());
            if (vb == std::string_view::npos) break;
            const size_t vstart = vb + kArgVal.size();
            const size_t vend = body.find(kArgValEnd, vstart);
            if (vend == std::string_view::npos) break;
            const std::string_view raw =
                GlmTrim(body.substr(vstart, vend - vstart));
            kp = vend + kArgValEnd.size();
            if (!first) args += ",";
            first = false;
            args += "\"" + JsonEscape(key) + "\":";
            simdjson::dom::element ev;
            simdjson::padded_string padded(raw);
            if (parser.parse(padded).get(ev) == simdjson::SUCCESS)
                args += GlmSerialize(ev);
            else
                args += "\"" + JsonEscape(raw) + "\"";
        }
        args += "}";
        const size_t name_end = body.find(kArgKey);
        const std::string name(GlmTrim(
            name_end == std::string_view::npos ? body
                                               : body.substr(0, name_end)));
        ToolCall call;
        call.name = name;
        call.arguments_json = std::move(args);
        call.id = "call_" + std::to_string(calls.size());
        calls.push_back(std::move(call));
    }
    return calls;
}

}  // namespace

GlmLoopModel::GlmLoopModel(ModelInitConfig cfg) : ModelBase(std::move(cfg)) {}
GlmLoopModel::~GlmLoopModel() { Unload(); }

std::int64_t GlmLoopModel::HostExpertsComputed() const
{
    return glm_moe_loop::GlmLoopHostExperts(hybrid_);
}

bool GlmLoopModel::Load()
{
    Unload();
    if (!BeginLoad(cfg_.model_path)) return false;
    if (!EnsureContext()) return AbortLoad();

    std::string error;
    if (!glm_moe_loop::LoadGlmLoopDenseWeights(cfg_.model_path, pw_, stream(),
                                               error)) {
        log::error("[glm-5.4] dense load failed: " + error);
        return AbortLoad();
    }
    experts_.experts.first_moe_layer = pw_.top.first_dense;
    experts_.experts.zero_pad_expert_names = false;
    const size_t host_max_open = HostExpertStoreMaxOpen();
    const bool host_wanted = host_max_open != 0;
    if (!moe::LoadMoEExpertStore(cfg_.model_path, experts_, error,
                                 host_max_open)) {
        log::error("[glm-5.4] expert store load failed: " + error);
        return AbortLoad();
    }

    int slots = 0;
    {
        int64_t max_pack = 0, max_scale = 0;
        for (int l = 0; l < experts_.num_layers; ++l) {
            for (const auto &r : experts_.records[static_cast<size_t>(l)]) {
                max_pack = std::max(max_pack, r.w1_bytes + r.w2_bytes +
                                                  r.w3_bytes);
                max_scale = std::max(max_scale, r.s1_bytes + r.s2_bytes +
                                                    r.s3_bytes);
            }
        }
        constexpr int64_t kAlign = 256;
        const int64_t slot_bytes =
            ((max_pack + kAlign - 1) / kAlign * kAlign) +
            ((max_scale + kAlign - 1) / kAlign * kAlign);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        constexpr size_t kReserve = size_t{3} << 30;
        const size_t budget = free_b > kReserve ? free_b - kReserve : 0;
        const int max_slots = experts_.num_layers * experts_.num_experts;
        slots = slot_bytes > 0
                    ? static_cast<int>(std::min<int64_t>(
                          std::max<int64_t>(8, budget / slot_bytes),
                          max_slots))
                    : 0;
        if (slots > 0 &&
            !moe::AllocateMoEExpertCache(experts_, slots, cache_, error)) {
            log::error("[glm-5.4] expert cache alloc failed: " + error);
            return AbortLoad();
        }
    }

    if (!AcquirePermanentWeights(pw_.resident_bytes)) return AbortLoad();
    if (host_wanted) {
        std::string why;
        hybrid_ = glm_moe_loop::CreateGlmLoopHybrid(pw_, experts_, &cache_,
                                                    &why);
        if (hybrid_ == nullptr) {
            log::error("[glm-5.4] host expert backend failed: " + why);
            return AbortLoad();
        }
        log::info("[glm-5.4] host expert backend on: " +
                  std::to_string(exec::ActiveExecPlan().cpu_threads_default) +
                  " threads");
    }
    vram_ = pw_.top.vram;
    resident_bytes_ = pw_.resident_bytes + cache_.DeviceBytes();
    log::info(absl::StrCat("[glm-5.4] loaded: resident=", resident_bytes_,
                           " expert_slots=", cache_.slots));
    FinishLoad();
    return true;
}

gpu::InferenceResult GlmLoopModel::Infer(const ModelRequest &req)
{
    gpu::InferenceResult r;
    if (!ValidateInferRequest(req, r)) return r;
    if (!loaded_ || pw_.layers.empty()) {
        r.error_msg = "model not loaded (call Load(); weights are no longer "
                      "reloaded per Infer call)";
        r.ok = false;
        return r;
    }
    const lsx_nvfp4::LsxFastMathScope fm_scope(EffectiveFastMathMode(cfg_));
    glm_moe_loop::GlmLoopGenerationResult gen;
    GenerationStream gs;
    gs.on_token = req.token_callback ? &req.token_callback : nullptr;
    gs.abort_flag = req.abort_flag;
    std::vector<int> eos = pw_.top.eos_ids;
    if (eos.empty())
        eos = {glm_moe_loop::frozen::kEos0,
               glm_moe_loop::frozen::kEos1,
               glm_moe_loop::frozen::kEos2};
    const cudaError_t err = RunUnderResidencyLock([&] {
        return glm_moe_loop::RunGlmLoopGeneration(
            stream(), pw_, experts_, cache_, req.input_ids,
            req.max_gen_tokens, eos, req.ignore_eos, gen,
            sample::SamplerFor(req.sampling), &gs, hybrid_);
    });
    if (err != cudaSuccess || !gen.ok) {
        r.error_msg = runtime::CombineGenError(err, gen.error_msg);
        r.ok = false;
        return r;
    }
    runtime::FillInferenceResult(
        r, {.tokens = &gen.tokens,
            .final_logits = &gen.final_logits,
            .ttft_ms = gen.ttft_ms,
            .total_ms = gen.total_ms,
            .error_msg = &gen.error_msg,
            .eos_terminated = gen.eos_terminated,
            .kv_slots_used = gen.kv_slots_used,
            .first_maxv = gen.first_maxv,
            .resident_bytes = gen.resident_bytes,
            .expert_cache_slots = gen.expert_cache_slots},
        pw_.top.loop_prelude + pw_.top.loop_cycles * pw_.top.loop_layers +
            pw_.top.loop_coda);
    if (tok_db_ && !r.gen_tokens.empty())
        r.output_text = runtime::DecodeGeneratedText(*tok_db_, r.gen_tokens);
    return r;
}

gpu::InferenceResult GlmLoopModel::SelfCheckGenerative(const ModelRequest &req)
{
    return runtime::RunParisSelfCheck(*this, req);
}

void GlmLoopModel::TeardownWeights()
{
    glm_moe_loop::FreeGlmLoopHybrid(hybrid_);
    hybrid_ = nullptr;
    moe::FreeMoEExpertCache(cache_);
    experts_.Free();
    pw_.Free();
    TeardownContext();
}

bool GlmLoopModel::BuildPromptInputIds(const ArrowTokenizerDb &tok,
                                       std::string_view raw_prompt,
                                       std::vector<int32_t> &out_ids) const
{
    ChatConversation conv;
    conv.messages.push_back({"user", std::string(raw_prompt), "", {}});
    std::string text;
    if (RenderGlmLoopConversation(conv, text) &&
        EncodeGlmLoopFrame(tok, text, out_ids))
        return true;
    out_ids.clear();
    return prompt::EncodeRawPrompt(tok, raw_prompt, out_ids);
}

bool GlmLoopModel::BuildConversationInputIds(const ArrowTokenizerDb &tok,
                                             const ChatConversation &conv,
                                             std::vector<int32_t> &out_ids) const
{
    std::string text;
    if (!RenderGlmLoopConversation(conv, text)) return false;
    out_ids.clear();
    if (EncodeGlmLoopFrame(tok, text, out_ids)) return true;
    return prompt::EncodeRawPrompt(tok, text, out_ids);
}

bool GlmLoopModel::ParseToolCalls(const ArrowTokenizerDb &tok,
                                  const std::vector<int32_t> &gen_tokens,
                                  std::vector<ToolCall> &out_calls) const
{
    out_calls.clear();
    if (gen_tokens.empty()) return true;
    std::size_t cap = 4096;
    std::string text(cap, '\0');
    for (int attempt = 0; attempt < 8; ++attempt) {
        const int rc = arrow_tokenizer_decode(tok, gen_tokens.data(),
                                              gen_tokens.size(), text.data(),
                                              &cap);
        if (rc == 0) {
            text.resize(cap);
            out_calls = ParseGlmLoopToolCalls(text);
            if (out_calls.empty()) out_calls = tools::ParseToolCallsText(text);
            if (out_calls.empty())
                out_calls = tools::ParseBareToolCallJson(text);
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

}  // namespace lsxcommon
#include "lsxcommon/selfcheck.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <absl/strings/str_format.h>

#include "lsxcommon/dec_selfcheck.h"
#include "lsxcommon/golden_profile.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model.h"

namespace lsxcommon {

const char *SelfCheckStatusName(SelfCheckStatus status)
{
    switch (status) {
    case SelfCheckStatus::kPass: return "pass";
    case SelfCheckStatus::kFail: return "fail";
    case SelfCheckStatus::kSkip: return "skip";
    }
    return "fail";
}

bool ParseVerificationKind(std::string_view name, VerificationKind &out)
{
    if (name == "generative_llm") {
        out = VerificationKind::kGenerativeLlm;
        return true;
    }
    if (name == "decision_scorer") {
        out = VerificationKind::kDecisionScorer;
        return true;
    }
    if (name == "multimodal_vlm") {
        out = VerificationKind::kMultimodalVlm;
        return true;
    }
    if (name == "embedding_reranker") {
        out = VerificationKind::kEmbeddingReranker;
        return true;
    }
    return false;
}

std::string HashLogitsBits(const std::vector<float> &logits)
{
    if (logits.empty()) return {};
    uint64_t h = 1469598103934665603ull;   // FNV-1a 64
    const uint8_t *bytes =
        reinterpret_cast<const uint8_t *>(logits.data());
    const size_t nbytes = logits.size() * sizeof(float);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= bytes[i];
        h *= 1099511628211ull;
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx",
                  static_cast<unsigned long long>(h));
    return std::string(buf);
}

namespace {

std::string CombineHashes(const std::vector<std::string> &hashes)
{
    if (hashes.empty()) return {};
    uint64_t h = 1469598103934665603ull;
    for (const auto &s : hashes) {
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ull;
        }
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx",
                  static_cast<unsigned long long>(h));
    return std::string(buf);
}

bool SameLogitsBits(const std::vector<float> &a,
                    const std::vector<float> &b)
{
    return a.size() == b.size() &&
           (a.empty() ||
            std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

int32_t ArgMax(const std::vector<float> &logits)
{
    if (logits.empty()) return -1;
    int32_t best = 0;
    for (int32_t i = 1; i < static_cast<int32_t>(logits.size()); ++i)
        if (logits[static_cast<size_t>(i)] >
            logits[static_cast<size_t>(best)])
            best = i;
    return best;
}

SelfCheckReport RunGenerative(IModel &model, const ModelRequest &req,
                              const SelfCheckOptions &opts)
{
    SelfCheckReport report;
    report.kind = VerificationKind::kGenerativeLlm;
    const int cycles = std::max(3, opts.cycles);
    report.runs = cycles;

    gpu::InferenceResult first;
    bool all_ok = true;
    bool all_answers = true;
    bool bit_exact = true;
    std::string first_error;
    for (int i = 0; i < cycles; ++i) {
        gpu::InferenceResult r = model.SelfCheckGenerative(req);
        if (!r.ok) {
            all_ok = false;
            if (first_error.empty()) {
                first_error = r.error_msg.empty()
                                  ? "SelfCheckGenerative failed"
                                  : r.error_msg;
            }
        }
        if (i == 0) {
            first = std::move(r);
        } else {
            if (!SameLogitsBits(r.final_logits, first.final_logits) ||
                r.gen_tokens != first.gen_tokens ||
                r.first_gen_tok_id != first.first_gen_tok_id) {
                bit_exact = false;
            }
        }
        if (!r.selfcheck_passed) all_answers = false;
    }

    report.answer_ok = all_ok && all_answers;
    report.bit_exact = bit_exact;
    report.top_1 = first.first_gen_tok_id >= 0
                       ? first.first_gen_tok_id
                       : ArgMax(first.final_logits);
    report.top_1_text = first.first_gen_text;
    report.hash = HashLogitsBits(first.final_logits);

    bool expect_ok = true;
    if (!opts.expect_hash.empty()) {
        if (report.hash.empty()) {
            expect_ok = false;
            report.error = "expected logits hash supplied but the probe "
                           "published no final_logits (hash is empty)";
        } else if (report.hash != opts.expect_hash) {
            uint64_t want = 0;
            std::string why;
            if (!ParseExpectedLogitsHash(opts.expect_hash.c_str(), &want,
                                         &why)) {
                expect_ok = false;
                report.error = why;
            } else {
                expect_ok = false;
                report.error = absl::StrFormat(
                    "logits hash mismatch: got %s want %s",
                    report.hash.c_str(), opts.expect_hash.c_str());
            }
        }
    }

    if (!all_ok) {
        report.status = SelfCheckStatus::kFail;
        report.error = first_error;
    } else if (!all_answers) {
        report.status = SelfCheckStatus::kFail;
        if (report.error.empty())
            report.error = "selfcheck answer check failed (top-1 '" +
                           report.top_1_text + "')";
    } else if (!bit_exact) {
        report.status = SelfCheckStatus::kFail;
        if (report.error.empty())
            report.error = "selfcheck cycles are not bit-identical across " +
                           std::to_string(cycles) + " runs";
    } else if (!expect_ok) {
        report.status = SelfCheckStatus::kFail;
    } else {
        report.status = SelfCheckStatus::kPass;
    }
    log::info(absl::StrFormat(
        "[selfcheck] kind=%s status=%s runs=%d top1_tok=%d text='%s' "
        "bit_exact=%s hash=%s",
        VerificationKindName(report.kind), SelfCheckStatusName(report.status),
        report.runs, static_cast<int>(report.top_1),
        report.top_1_text.c_str(), report.bit_exact ? "true" : "false",
        report.hash.c_str()));
    return report;
}

SelfCheckReport RunDecision(IModel &model, const SelfCheckOptions &opts)
{
    SelfCheckReport report;
    report.kind = VerificationKind::kDecisionScorer;
    const dec::DecGolden *golden = opts.dec_golden;
    std::unique_ptr<dec::DecGolden> loaded;
    if (golden == nullptr && !opts.dec_golden_path.empty()) {
        loaded = std::make_unique<dec::DecGolden>();
        std::string err;
        if (!dec::LoadDecGoldenFile(opts.dec_golden_path, *loaded, &err)) {
            report.status = SelfCheckStatus::kFail;
            report.error = "DEC golden load failed: " + err;
            return report;
        }
        golden = loaded.get();
    }
    if (golden == nullptr) {
        report.status = SelfCheckStatus::kSkip;
        report.error =
            "decision_scorer requires a DEC golden (DECSelfCheck): pass "
            "SelfCheckOptions::dec_golden or dec_golden_path";
        return report;
    }
    if (!golden->model_type.empty() && golden->model_type != model.Type()) {
        report.status = SelfCheckStatus::kFail;
        report.error = "DEC golden model_type '" + golden->model_type +
                       "' does not match model '" + model.Type() + "'";
        return report;
    }

    const dec::DecResult result =
        dec::RunDecSelfCheck(model, *golden, opts.dec_stress_runs);
    report.cases_total = static_cast<int>(result.cases.size());
    report.cases_passed = 0;
    report.bit_exact = true;
    report.layout_invariance = true;
    report.permutation_invariance = true;
    report.runs = 0;
    report.min_confidence = result.cases.empty() ? 0.0 : 1.0;
    for (const auto &c : result.cases) {
        if (c.passed) ++report.cases_passed;
        if (!c.deterministic) report.bit_exact = false;
        if (!c.layout_ok) report.layout_invariance = false;
        if (!c.permutation_ok || !c.rotation_ok)
            report.permutation_invariance = false;
        if (report.runs == 0 || c.runs < report.runs) report.runs = c.runs;
        report.min_confidence =
            std::min(report.min_confidence, c.confidence);
        report.case_hashes.push_back(c.logits_hash);
        if (report.error.empty() && !c.error.empty()) report.error = c.error;
    }
    report.hash = CombineHashes(report.case_hashes);
    for (const auto &c : golden->cases)
        report.confidence_threshold =
            std::max(report.confidence_threshold, c.min_confidence);
    report.threshold_calibrated = report.confidence_threshold >= 0.95;
    if (!result.error.empty()) report.error = result.error;
    if (result.all_passed && report.bit_exact && report.threshold_calibrated) {
        report.status = SelfCheckStatus::kPass;
    } else {
        report.status = SelfCheckStatus::kFail;
        if (report.error.empty()) {
            if (!report.bit_exact)
                report.error = "DEC cases are not bit-identical across runs";
            else if (!report.layout_invariance)
                report.error = "DEC layout invariance failed";
            else if (!report.permutation_invariance)
                report.error = "DEC permutation invariance failed";
            else if (!report.threshold_calibrated)
                report.error = "DEC confidence threshold is below 0.95";
            else
                report.error = "DECSelfCheck failed";
        }
    }
    log::info(absl::StrFormat(
        "[selfcheck] kind=%s status=%s cases=%d/%d bit_exact=%s layout=%s "
        "permutation=%s hash=%s",
        VerificationKindName(report.kind), SelfCheckStatusName(report.status),
        report.cases_passed, report.cases_total,
        report.bit_exact ? "true" : "false",
        report.layout_invariance ? "true" : "false",
        report.permutation_invariance ? "true" : "false",
        report.hash.c_str()));
    return report;
}

} // namespace

SelfCheckReport RunUnifiedSelfCheck(IModel &model, const ModelRequest &req,
                                    const SelfCheckOptions &opts)
{
    switch (model.VerificationClass()) {
    case VerificationKind::kGenerativeLlm:
        return RunGenerative(model, req, opts);
    case VerificationKind::kDecisionScorer:
        return RunDecision(model, opts);
    case VerificationKind::kMultimodalVlm:
    case VerificationKind::kEmbeddingReranker: {
        SelfCheckReport report;
        report.kind = model.VerificationClass();
        report.status = SelfCheckStatus::kSkip;
        report.error = absl::StrFormat(
            "verification_class '%s' is reserved: no unified selfcheck driver "
            "is implemented for it yet",
            VerificationKindName(report.kind));
        return report;
    }
    }
    SelfCheckReport report;
    report.kind = model.VerificationClass();
    report.status = SelfCheckStatus::kSkip;
    report.error = "unknown verification class";
    return report;
}

gpu::InferenceResult IModel::SelfCheckGenerative(const ModelRequest &)
{
    gpu::InferenceResult r;
    r.ok = false;
    r.error_msg =
        "SelfCheckGenerative is only defined for generative_llm models";
    return r;
}

SelfCheckReport IModel::SelfCheck(const ModelRequest &req,
                                  const SelfCheckOptions &opts)
{
    return RunUnifiedSelfCheck(*this, req, opts);
}

} // namespace lsxcommon

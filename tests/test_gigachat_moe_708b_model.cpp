// TDD — GigaChat4-708B-A41B model contour. Synthetic converted fixture only;
// the frozen geometry is bypassed via LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1 (set
// by the ctest environment). Exercises the full hybrid decode path through the
// member's own entry point: GDN + DSA MLA + MoE, the non-zero-centred norms, the
// logit soft cap, streaming and cooperative cancel.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "test_gigachat4_fixture.h"
#include "test_streaming_assert.h"

#include "lsxcommon/gigachat_moe_708b_convert.h"
#include "lsxcommon/gigachat_moe_708b_model.h"
#include "lsxcommon/model_factory.h"
#include "lsxcommon/tokenizer.h"

#include "lsxcommon/exec_dispatch.h"

#include <arrow/io/file.h>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using namespace lsxcommon;
namespace gc708 = lsxcommon::gigachat4_708b;

namespace {

// ── log capture ───────────────────────────────────────────────────────────
// The hybrid instruments are a LOG LINE, not a return value: the line is what an
// operator reads after a run, so the test asserts on the line. spdlog's default
// logger is the synchronous single-thread one, so a sink sees every record the
// calling thread emits, including the ones from the pipeline's .cu TU.
class CaptureSink : public spdlog::sinks::base_sink<std::mutex> {
public:
    std::vector<std::string> lines;

protected:
    void sink_it_(const spdlog::details::log_msg &m) override
    {
        lines.emplace_back(std::string(m.payload.data(), m.payload.size()));
    }
    void flush_() override {}
};

class CaptureScope {
public:
    CaptureScope() : sink_(std::make_shared<CaptureSink>())
    {
        spdlog::default_logger()->sinks().push_back(sink_);
    }
    ~CaptureScope()
    {
        auto &s = spdlog::default_logger()->sinks();
        s.erase(std::remove(s.begin(), s.end(), sink_), s.end());
    }
    CaptureScope(const CaptureScope &) = delete;
    CaptureScope &operator=(const CaptureScope &) = delete;

    const std::vector<std::string> &lines() const { return sink_->lines; }

    // Every captured line containing `needle`.
    std::vector<std::string> Matching(const std::string &needle) const
    {
        std::vector<std::string> out;
        for (const auto &l : sink_->lines)
            if (l.find(needle) != std::string::npos) out.push_back(l);
        return out;
    }

private:
    std::shared_ptr<CaptureSink> sink_;
};

// `key=<number>` out of an instrument line. Returns NaN when the key is absent
// so a CHECK on it fails loudly instead of comparing against a default.
double Field(const std::string &line, const std::string &key)
{
    const std::string k = key + "=";
    const size_t p = line.find(k);
    if (p == std::string::npos) return std::nan("");
    return std::strtod(line.c_str() + p + k.size(), nullptr);
}

std::filesystem::path BuildConverted(const std::string &tag)
{
    const auto root = gigachat4test::MakeTempDir(tag);
    gigachat4test::WriteGigaChat4Checkpoint(root, /*verified=*/true);
    auto st = gc708::ConvertGigaChat4_708BModel(root.string(), root.string());
    INFO("convert status: " << st.ToString());
    REQUIRE(st.ok());
    return root;
}

void SetEnv(const char *k, const char *v)
{
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

// Restores one environment variable when it goes out of scope. The placement
// mode is process-global, so a test that sets it must not leak it into the rest
// of the binary.
class EnvGuard {
public:
    EnvGuard(const char *key, const char *value) : key_(key)
    {
        if (const char *prev = std::getenv(key)) {
            prev_ = prev;
            had_ = true;
        }
        SetEnv(key, value);
    }
    ~EnvGuard()
    {
#ifdef _WIN32
        _putenv_s(key_.c_str(), had_ ? prev_.c_str() : "");
#else
        if (had_) setenv(key_.c_str(), prev_.c_str(), 1);
        else unsetenv(key_.c_str());
#endif
    }
    EnvGuard(const EnvGuard &) = delete;
    EnvGuard &operator=(const EnvGuard &) = delete;

private:
    std::string key_;
    std::string prev_;
    bool had_ = false;
};

} // namespace

TEST_CASE("gigachat4-708b model decodes a synthetic converted fixture",
          "[gigachat708b][model]")
{
    const auto root = BuildConverted("gc708_model");

    ModelInitConfig cfg;
    cfg.model_path = root.string();
    // Fixture: this tree was built by the family converter into a temporary
    // directory, so it predates artifact.fb. The storage resolve and the codec
    // gate are skipped explicitly; the gate itself is covered by
    // tests/test_load_codec_gate.cpp.
    cfg.synthetic = true;
    GigaChat4Moe708BModel m(cfg);
    REQUIRE(m.Load());
    CHECK(m.IndexForTest().num_layers == 2);
    CHECK(m.IndexForTest().index_topk == gigachat4test::kTIndexTopk);

    ModelRequest req;
    req.input_ids = {1, 2, 3};
    req.max_gen_tokens = 3;
    auto r = m.Infer(req);
    INFO("infer error: " << r.error_msg);
    REQUIRE(r.ok);
    REQUIRE(r.gen_tokens.size() == 3);
    REQUIRE(r.final_logits.size() == static_cast<size_t>(gigachat4test::kTVocab));
    for (float f : r.final_logits) CHECK(std::isfinite(f));
    // final_logit_softcapping = 30: the recorded logits are post-cap.
    for (float f : r.final_logits) CHECK(std::abs(f) <= 30.0f + 1e-3f);
    CHECK(r.weight_resident_bytes > 0);

    // Deterministic re-run (same weights, caches reset between calls).
    auto r2 = m.Infer(req);
    REQUIRE(r2.ok);
    CHECK(r2.gen_tokens == r.gen_tokens);
    CHECK(r2.final_logits == r.final_logits);

    // One Emit per decoded token, in order.
    ExpectStreamMatchesTokens(m, req);
    m.Unload();
}

TEST_CASE("gigachat4-708b: hybrid decode logs its instruments once",
          "[gigachat708b][model][instruments]")
{
    // Nothing to instrument when the host backend cannot start: the run is then
    // the plain GPU path and there is no placement to report. Say so instead of
    // asserting on a line this platform never emits.
    if (!exec::ActiveExecPlan().cpu_avx512_expert_gemv)
        SKIP("no AVX-512 expert path on this host");

    // all-cpu: every resolvable expert on the host, so the line reports a real
    // split and cpu_gbps is measured on genuine host-side expert traffic.
    EnvGuard mode("LSX_CPU_MOE", "all-cpu");
    const auto root = BuildConverted("gc708_instr");

    ModelInitConfig cfg;
    cfg.model_path = root.string();
    cfg.synthetic = true;
    GigaChat4Moe708BModel m(cfg);
    REQUIRE(m.Load());

    ModelRequest req;
    req.input_ids = {1, 2, 3};
    req.max_gen_tokens = 4;

    CaptureScope cap;
    auto r = m.Infer(req);
    INFO("infer error: " << r.error_msg);
    REQUIRE(r.ok);
    REQUIRE(r.gen_tokens.size() == 4);

    // Exactly one line per call: the instrument describes ONE run, so a second
    // line would mean it is printed per layer or per token.
    auto lines = cap.Matching("[cpu-moe] tokens=");
    INFO("captured " << lines.size() << " instrument lines");
    for (const auto &l : lines) INFO("  " << l);
    REQUIRE(lines.size() == 1);

    const std::string &line = lines.front();
    const double tokens = Field(line, "tokens");
    const double hit = Field(line, "hit");
    const double cpu = Field(line, "cpu");
    const double gpu = Field(line, "gpu");
    const double dropped = Field(line, "dropped");
    const double cpu_gbps = Field(line, "cpu_gbps");
    const double layers = Field(line, "layers");

    CHECK(tokens == static_cast<double>(r.gen_tokens.size()));
    // Every routed placement is accounted for: per MoE layer that ran, the
    // experts the line reports (plus the ones it had to drop) are exactly top-k.
    // A line whose numbers do not add up is worse than no line at all.
    CHECK(layers > 0.0);
    CHECK(cpu + gpu + dropped ==
          layers * m.IndexForTest().num_experts_per_tok);
    // all-cpu: the host computes the experts, so it must own some of them and it
    // must be streaming bytes (a zero rate means the timer or the accounting is
    // dead, not that the host is fast).
    CHECK(cpu > 0.0);
    CHECK(cpu_gbps > 0.0);
    CHECK(Field(line, "cpu_ms") > 0.0);
    // hit is a percentage of the routed placements, consistent with the counts.
    CHECK(hit == Catch::Approx(100.0 * gpu / (cpu + gpu)).margin(0.11));
    // With nothing on the device there is nothing to queue and nothing to block
    // on: the split really did degenerate to the host-only path.
    CHECK(Field(line, "submit_ms") == 0.0);
    CHECK(Field(line, "wait_ms") == 0.0);

    // A second call reports its own run, not a cumulative total.
    auto r2 = m.Infer(req);
    REQUIRE(r2.ok);
    lines = cap.Matching("[cpu-moe] tokens=");
    REQUIRE(lines.size() == 2);
    CHECK(Field(lines[1], "tokens") == static_cast<double>(r2.gen_tokens.size()));
    CHECK(Field(lines[1], "cpu") == cpu);

    m.Unload();

    // ── the other extreme: everything resident on the device ────────────────
    // This is what makes the two timers falsifiable. On the host-only run the
    // join costs nothing, so `wait_ms == 0` would also hold if the timer were
    // dead; here the run MUST block on the stream, and the line must say so.
    {
        EnvGuard gpu_mode("LSX_CPU_MOE", "all-gpu");
        GigaChat4Moe708BModel g(cfg);
        REQUIRE(g.Load());
        ModelRequest g_req;
        g_req.input_ids = {1, 2, 3};
        g_req.max_gen_tokens = 32;
        auto gr = g.Infer(g_req);
        INFO("infer error: " << gr.error_msg);
        REQUIRE(gr.ok);

        auto glines = cap.Matching("[cpu-moe] tokens=32");
        REQUIRE(glines.size() == 1);
        const std::string &gline = glines.front();
        CHECK(Field(gline, "hit") == Catch::Approx(100.0).margin(0.11));
        CHECK(Field(gline, "wait_ms") > 0.0);
        CHECK(Field(gline, "barrier_ms") > 0.0);
        g.Unload();
    }
}

TEST_CASE("gigachat4-708b honours cooperative cancel",
          "[gigachat708b][model][lifecycle]")
{
    const auto root = BuildConverted("gc708_cancel");

    ModelInitConfig cfg;
    cfg.model_path = root.string();
    // Fixture: this tree was built by the family converter into a temporary
    // directory, so it predates artifact.fb. The storage resolve and the codec
    // gate are skipped explicitly; the gate itself is covered by
    // tests/test_load_codec_gate.cpp.
    cfg.synthetic = true;
    GigaChat4Moe708BModel m(cfg);
    REQUIRE(m.Load());

    ModelRequest req;
    req.input_ids = {1, 2};
    ExpectCooperativeCancelStops(m, req);

    m.Unload();
}

TEST_CASE("gigachat4-708b rejects a prompt longer than the session capacity",
          "[gigachat708b][model]")
{
    const auto root = BuildConverted("gc708_ctx");

    ModelInitConfig cfg;
    cfg.model_path = root.string();
    // Fixture: this tree was built by the family converter into a temporary
    // directory, so it predates artifact.fb. The storage resolve and the codec
    // gate are skipped explicitly; the gate itself is covered by
    // tests/test_load_codec_gate.cpp.
    cfg.synthetic = true;
    GigaChat4Moe708BModel m(cfg);
    REQUIRE(m.Load());

    ModelRequest req;
    // The session cap is 4096: prompt + generation must fit inside it, or the
    // KV allocation and the prompt disagree about the sequence length.
    req.input_ids.assign(4200, 1);
    req.max_gen_tokens = 1;
    auto r = m.Infer(req);
    CHECK_FALSE(r.ok);
    CHECK(r.error_msg.find("context length exceeded") != std::string::npos);

    // An exactly-fitting request must NOT be rejected by the same check.
    ModelRequest ok_req;
    ok_req.input_ids.assign(4095, 1);
    ok_req.max_gen_tokens = 1;
    auto r2 = m.Infer(ok_req);
    INFO("fit error: " << r2.error_msg);
    CHECK(r2.error_msg.find("context length exceeded") == std::string::npos);
    m.Unload();
}

TEST_CASE("gigachat4-708b is registered under its own type",
          "[gigachat708b][model]")
{
    CHECK(GigaChat4Moe708BModel::kType == "gigachat4-708b-a41b");
    // The factory resolves the member and rejects the sibling's type as an
    // alias of this row (they are different models with different geometry).
    ModelInitConfig cfg;
    cfg.model_type = GigaChat4Moe708BModel::kType;
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK(model->Type() == GigaChat4Moe708BModel::kType);
}

TEST_CASE("gigachat4-708b chatml-v5 framing uses the right sentinels",
          "[gigachat708b][model]")
{
    const auto pinned = gigachat4test::MakeTempDir("gc708_tok");
    gigachattest::WriteTokenizerArrows(pinned);

    ArrowTokenizerDb db;
    auto v = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(),
        arrow::io::FileMode::READ);
    auto mg = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(),
        arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    REQUIRE(mg.ok());
    auto st = load_tokenizer_metadata(*v, *mg, db);
    INFO("load_tokenizer_metadata: " << st.ToString());
    REQUIRE(st.ok());

    ModelInitConfig cfg;
    cfg.model_type = GigaChat4Moe708BModel::kType;
    GigaChat4Moe708BModel model(cfg);
    std::vector<int32_t> ids;
    REQUIRE(model.BuildPromptInputIds(db, "The capital of France is", ids));
    REQUIRE(ids.size() >= 2);
    CHECK(ids.front() == db.bos_id);
    CHECK(ids[ids.size() - 2] == 128014);  // <think>
    CHECK(ids.back() == 128015);           // </think>
}

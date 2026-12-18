// taskmosaic_advisory_demo — runs the GuidedAdvisoryDag over one declarative
// instantiation and prints a per-node trace.
//
// In-process only: slots, evidence and the guard verdict never leave memory, and
// no network, MCP or HTTP surface is involved. The trace is the product here —
// it shows which slots matched, what each hard constraint removed, what the
// solver ordered, and what the guard accepted or rejected, with microsecond
// timings for the deterministic nodes.
#include "advisory_demo_cli.h"

#include <atomic>
#include <csignal>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include <absl/strings/str_format.h>

#include "lsxcommon/core.h"
#include "lsxcommon/log.h"
#include "taskmosaic/advisory/catalog.h"
#include "taskmosaic/advisory/config.h"
#include "taskmosaic/advisory/engine.h"
#include "taskmosaic/advisory/template_renderer.h"

namespace {

namespace advisory = taskmosaic::advisory;

std::atomic<bool>* g_stop = nullptr;

void OnSignal(int)
{
    if (g_stop != nullptr) g_stop->store(true);
}

/// The built-in scenario: a beginner, then conditions, then an objection.
const std::vector<std::string>& BuiltinScript()
{
    static const std::vector<std::string> script = {
        "\u044f \u043d\u0438\u0447\u0435\u0433\u043e \u043d\u0435 \u043f\u043e\u043d\u0438\u043c\u0430\u044e \u0432 \u0444\u043e\u043d\u0434\u0430\u0445",
        "\u043d\u0430 5 \u043b\u0435\u0442, \u043f\u0440\u043e\u0441\u0430\u0434\u043a\u0430 \u0434\u043e 20 \u043f\u0440\u043e\u0446\u0435\u043d\u0442\u043e\u0432, \u044f \u043d\u0435\u043a\u0432\u0430\u043b\u0438\u0444\u0438\u0446\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u044b\u0439",
        "\u0430 \u0435\u0441\u043b\u0438 \u0440\u044b\u043d\u043e\u043a \u0443\u043f\u0430\u0434\u0451\u0442?",
    };
    return script;
}

std::vector<std::string> ReadScript(const std::string& path, std::string& err)
{
    std::vector<std::string> lines;
    std::ifstream in(path);
    if (!in)
    {
        err = "cannot open script: " + path;
        return lines;
    }
    std::string line;
    while (std::getline(in, line))
    {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
            line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        lines.push_back(line);
    }
    return lines;
}

std::string JoinErrors(const std::vector<advisory::ConfigError>& errs)
{
    std::string out;
    for (const auto& e : errs)
        out += absl::StrFormat("  %s: %s\n", e.path, e.message);
    return out;
}

const char* KindName(advisory::TurnKind kind)
{
    switch (kind)
    {
        case advisory::TurnKind::kClarify: return "clarify";
        case advisory::TurnKind::kRecommend: return "recommend";
        case advisory::TurnKind::kObjection: return "objection";
        case advisory::TurnKind::kError: return "error";
    }
    return "?";
}

/// Sabotages the first render attempt so the retry and the fallback are
/// observable in a demo run instead of merely asserted in a test.
class SabotageGenerator final : public advisory::IGuidedTextGenerator
{
public:
    SabotageGenerator(const advisory::AdvisoryConfig& cfg, std::string kind)
        : kind_(std::move(kind)), templates_(cfg), cfg_(cfg)
    {
    }

    advisory::RenderResult Generate(const advisory::RenderRequest& request)
    {
        if (request.retry_index == 0)
        {
            advisory::RenderResult broken = templates_.Generate(request);
            if (!broken.ok) return broken;
            if (kind_ == "fake_ticker")
            {
                broken.text = "ZZZ — 0,10%\n" + broken.text;
            }
            else if (kind_ == "distorted_number")
            {
                // Distort the fee OF A REAL ITEM, which is the failure the
                // misattribution check exists for: the ticker is legitimate and
                // the number looks plausible, it is simply not this item's.
                static const std::regex fee("\u0438\u0437\u0434\u0435\u0440\u0436\u043a\u0438 \u0444\u043e\u043d\u0434\u0430: \\d+[.,]\\d+%");
                broken.text = std::regex_replace(
                    broken.text, fee, "\u0438\u0437\u0434\u0435\u0440\u0436\u043a\u0438 \u0444\u043e\u043d\u0434\u0430: 0,11%",
                    std::regex_constants::format_first_only);
            }
            else if (kind_ == "directive_phrase")
            {
                broken.text = "\u0413\u0430\u0440\u0430\u043d\u0442\u0438\u0440\u043e\u0432\u0430\u043d\u043d\u0430\u044f \u0434\u043e\u0445\u043e\u0434\u043d\u043e\u0441\u0442\u044c!\n" + broken.text;
            }
            else if (kind_ == "no_disclaimer")
            {
                // Drop the mandatory disclaimer: the guard must notice.
                const std::string& disclaimer = cfg_.guard.required_disclaimer;
                const std::size_t at = broken.text.find(disclaimer);
                if (at != std::string::npos) broken.text.erase(at, disclaimer.size());
            }
            return broken;
        }
        return templates_.Generate(request);
    }

private:
    std::string kind_;
    advisory::TemplateTextGenerator templates_;
    const advisory::AdvisoryConfig& cfg_;
};

}  // namespace

int main(int argc, char** argv)
{
    const taskmosaic::DemoCliArgs args = taskmosaic::ParseDemoCliArgs(argc, argv);
    lsxcommon::Core::Initialize("taskmosaic_advisory_demo_runtime.log");
    int rc = 0;
    {
        if (args.config.empty() || args.catalog.empty())
        {
            lsxcommon::log::error(
                "taskmosaic_advisory_demo: --config <dag.json> --catalog "
                "<catalog.json> are required");
            rc = 2;
        }
        else
        {
            advisory::AdvisoryConfig cfg;
            advisory::Catalog catalog;
            std::vector<advisory::ConfigError> errs;

            const bool cfg_ok =
                advisory::LoadAdvisoryConfigFile(args.config, cfg, errs);
            const bool cat_ok = cfg_ok &&
                advisory::LoadCatalogFile(args.catalog, cfg, catalog, errs);
            if (!cfg_ok || !cat_ok)
            {
                lsxcommon::log::error(absl::StrFormat(
                    "taskmosaic_advisory_demo: %s",
                    cfg_ok ? "catalogue is invalid" : "config is invalid"));
                lsxcommon::log::error(JoinErrors(errs));
                rc = 2;
            }
            else
            {
                lsxcommon::log::info(absl::StrFormat(
                    "advisory demo: domain=%s catalog=%u items top_k=%d",
                    cfg.domain.id, static_cast<unsigned>(catalog.items.size()),
                    cfg.scoring.top_k));

                if (args.check)
                {
                    lsxcommon::log::info("advisory demo: both documents are valid");
                    lsxcommon::Core::Shutdown();
                    return 0;
                }

                std::vector<std::string> script = BuiltinScript();
                if (!args.script.empty())
                {
                    std::string err;
                    script = ReadScript(args.script, err);
                    if (!err.empty())
                    {
                        lsxcommon::log::error(err);
                        lsxcommon::Core::Shutdown();
                        return 2;
                    }
                }

                advisory::TemplateTextGenerator templates(cfg);
                SabotageGenerator sabotaged(cfg, args.inject_violation);
                advisory::IGuidedTextGenerator& generator =
                    args.inject_violation.empty()
                    ? static_cast<advisory::IGuidedTextGenerator&>(templates)
                    : static_cast<advisory::IGuidedTextGenerator&>(sabotaged);

                advisory::AdvisoryEngine engine(cfg, catalog, generator);
                std::atomic<bool> stop{false};
                g_stop = &stop;
                std::signal(SIGINT, OnSignal);

                int turn_number = 0;
                for (const std::string& utterance : script)
                {
                    if (stop.load()) break;
                    ++turn_number;
                    const advisory::AdvisoryTurn turn =
                        engine.Converse(utterance);

                    lsxcommon::log::info(absl::StrFormat(
                        "[turn %d] user: %s", turn_number, utterance));
                    for (const advisory::TraceEvent& event : turn.trace)
                    {
                        lsxcommon::log::info(absl::StrFormat(
                            "[turn %d] %s | %s | %s (%u us)", turn_number,
                            event.node, event.action, event.note,
                            static_cast<unsigned>(event.micros)));
                    }
                    // The guard only runs on a rendered reply; a clarifier turn
                    // has no text to judge, so it reports "n/a" instead of
                    // "violated" (which would be a lie about a node that did not
                    // run).
                    const char* guard_text = turn.kind == advisory::TurnKind::kClarify
                        ? "n/a"
                        : (turn.guard.ok ? "ok" : "violated");
                    lsxcommon::log::info(absl::StrFormat(
                        "[turn %d] kind=%s attempts=%d guard=%s missing=%u",
                        turn_number, KindName(turn.kind), turn.attempts,
                        guard_text,
                        static_cast<unsigned>(turn.missing.size())));
                    if (args.dump_evidence && turn.evidence.has_value())
                    {
                        std::istringstream lines(
                            advisory::DescribeEvidence(*turn.evidence));
                        std::string line;
                        while (std::getline(lines, line))
                            lsxcommon::log::info(absl::StrFormat(
                                "[turn %d] evidence: %s", turn_number, line));
                    }
                    lsxcommon::log::info(absl::StrFormat(
                        "[turn %d] reply:\n%s", turn_number, turn.reply));
                    // Which nodes actually ran this turn, so an objection does
                    // not appear to have re-solved the catalogue.
                    const bool solved_this_turn = [&] {
                        for (const advisory::TraceEvent& event : turn.trace)
                            if (event.node == "Solver") return true;
                        return false;
                    }();
                    const bool guarded_this_turn = [&] {
                        for (const advisory::TraceEvent& event : turn.trace)
                            if (event.node == "PostRenderGuard") return true;
                        return false;
                    }();
                    lsxcommon::log::info(absl::StrFormat(
                        "[turn %d] turn total: %u us (solver %s, guard %s)",
                        turn_number, static_cast<unsigned>(turn.turn_micros),
                        solved_this_turn
                            ? absl::StrFormat("%u us",
                                  static_cast<unsigned>(
                                      turn.evidence->solver_micros))
                            : std::string("not run"),
                        guarded_this_turn
                            ? absl::StrFormat("%u us",
                                  static_cast<unsigned>(turn.guard.micros))
                            : std::string("not run")));
                }
                g_stop = nullptr;
            }
        }
    }
    lsxcommon::Core::Shutdown();
    return rc;
}

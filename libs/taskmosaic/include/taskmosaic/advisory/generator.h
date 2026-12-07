#pragma once

#include <span>
#include <string>
#include <string_view>

#include "taskmosaic/advisory/config.h"
#include "taskmosaic/advisory/extract.h"
#include "taskmosaic/advisory/guard.h"
#include "taskmosaic/advisory/solver.h"

namespace taskmosaic::advisory {

enum class RenderKind { kReply, kObjection };

/// Everything a generator may look at for one turn. The evidence and the slots
/// are borrowed: the engine owns them for the duration of the call, which is how
/// the pipeline stays zero-transport.
struct RenderRequest {
    const DecisionEvidence* evidence = nullptr;
    const SlotMap* slots = nullptr;
    const AdvisoryConfig* config = nullptr;
    std::string_view utterance;
    RenderKind kind = RenderKind::kReply;
    bool wants_explanation = false;
    int retry_index = 0;
    /// Violations of the previous attempt. Empty on the first attempt; on a
    /// retry this is the diagnostic the generator must address.
    std::span<const GuardViolation> violations;
};

struct RenderResult {
    bool ok = false;
    std::string text;
    std::string error;
};

/// The only seam between this pipeline and a model runtime. Production binds it
/// to lsxfabric; tests and the demo bind it to TemplateTextGenerator, so a turn
/// costs microseconds and no test has a mock as its oracle.
class IGuidedTextGenerator {
public:
    virtual ~IGuidedTextGenerator() = default;
    virtual RenderResult Generate(const RenderRequest& request) = 0;
};

}  // namespace taskmosaic::advisory

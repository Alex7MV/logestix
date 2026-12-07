#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "taskmosaic/advisory/config.h"
#include "taskmosaic/advisory/extract.h"
#include "taskmosaic/advisory/solver.h"

namespace taskmosaic::advisory {

/// Why a rendered reply was refused. One code per failure class, so a retry can
/// be told exactly what to fix and a test can assert on the class, not the text.
enum class GuardCode {
    kEmptyReply,
    kUnknownIdentifier,
    kUnknownNumber,
    kMisattributedNumber,
    kBannedPhrase,
    kMissingDisclaimer,
    kMissingEvidenceItem,
};

struct GuardViolation {
    GuardCode code = GuardCode::kEmptyReply;
    std::string offender;  // the exact token or phrase that failed
    std::string detail;
};

struct GuardVerdict {
    bool ok = false;
    std::vector<GuardViolation> violations;
    std::uint64_t micros = 0;
};

/// Node 4's second half: a deterministic check that the rendered text only says
/// what the evidence supports. Checks run in a fixed order and collect every
/// violation instead of stopping at the first, because a retry needs the whole
/// list.
GuardVerdict CheckRenderedReply(std::string_view text,
                                const DecisionEvidence& evidence,
                                const SlotMap& slots,
                                const AdvisoryConfig& cfg);

const char* GuardCodeName(GuardCode code);

}  // namespace taskmosaic::advisory

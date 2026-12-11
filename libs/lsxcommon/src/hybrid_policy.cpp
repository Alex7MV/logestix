#include "lsxcommon/hybrid_policy.h"

#include <string_view>

namespace lsxcommon::hybrid {

Mode ParseMode(const char *value) noexcept
{
    if (value == nullptr || *value == '\0') return Mode::kAuto;
    const std::string_view v(value);
    if (v == "off") return Mode::kOff;
    if (v == "all-gpu") return Mode::kAllGpu;
    if (v == "all-cpu") return Mode::kAllCpu;
    // The historical contract: unset/anything else is automatic. Keeping an
    // unknown spelling on auto avoids silently disabling a backend because of
    // a typo in a harness variable.
    return Mode::kAuto;
}

bool ShouldStartHybrid(Mode mode, bool auto_host_experts,
                       bool host_avx512) noexcept
{
    if (!host_avx512 || mode == Mode::kOff) return false;
    if (mode == Mode::kAllGpu || mode == Mode::kAllCpu) return true;
    return auto_host_experts;
}

bool ShouldUseHostExpertPath(Mode mode, bool auto_host_experts,
                            bool host_avx512) noexcept
{
    if (!host_avx512) return false;
    switch (mode) {
    case Mode::kOff:
    case Mode::kAllGpu:
        return false;
    case Mode::kAllCpu:
        return true;
    case Mode::kAuto:
        return auto_host_experts;
    }
    return false;
}

const char *ModeName(Mode mode) noexcept
{
    switch (mode) {
    case Mode::kAuto: return "auto";
    case Mode::kOff: return "off";
    case Mode::kAllGpu: return "all-gpu";
    case Mode::kAllCpu: return "all-cpu";
    }
    return "auto";
}

}  // namespace lsxcommon::hybrid
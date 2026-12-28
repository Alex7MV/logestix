#pragma once

#include <string>

#include "kimi_moe_model.h"

namespace lsxcommon {

// Kimi-K2.6 (`KimiK25ForConditionalGeneration`, text `kimi_k2`): the same
// 61-layer MLA + MoE tower as K2.7-Code, so the decode body is the family's
// (KimiMoeModelBase): converter, pinned loader, routed-expert store, kernels
// and native tool codec are all shared. Only the frozen passport and the
// factory identity differ.
class KimiK26Model final : public KimiMoeModelBase {
public:
    static const std::string kType;

    explicit KimiK26Model(ModelInitConfig cfg);

    const std::string &Type() const override { return kType; }
};

} // namespace lsxcommon

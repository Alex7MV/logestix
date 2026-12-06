#pragma once

#include <string>

#include "gemma_dense_model.h"
#include "lsxcommon/gemma_dense_e4b_constants.h"

namespace lsxcommon {

// medgemma-2-E4B-it (dense, `gemma4` conditional-generation wrapper): 42
// layers / 2560 hidden / 8 Q / 2 sliding KV + 2 global KV / 10240 MLP, with
// Per-Layer Embeddings and KV sharing on the last 18 layers. The two multimodal
// towers of the wrapper (a vision transformer and an audio Conformer) are
// stripped at conversion and counted; this is a text-only runtime.
//
// Frozen geometry lives in gemma_dense_e4b_constants.h. The decoder body is
// shared with the 31B/12B (GemmaDenseModel): only the passport differs, which
// is what `ValidateGeometry` compares the converted tree against.
class Gemma4_E4BDenseModel final : public GemmaDenseModel {
public:
    static const std::string kType;

    explicit Gemma4_E4BDenseModel(ModelInitConfig cfg);
    ~Gemma4_E4BDenseModel() override;

    const std::string &Type() const override { return kType; }
};

} // namespace lsxcommon

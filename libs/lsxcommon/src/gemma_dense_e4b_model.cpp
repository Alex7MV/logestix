#include "gemma_dense_e4b_model.h"

#include <string>

#include "fast_load_internal.h"
#include "lsxcommon/gemma_tool_format.h"
#include "lsxcommon/log.h"
#include "lsxcommon/model_runtime.h"

namespace lsxcommon {

// Model Ingestion Protocol step 3: the string the factory, the manifest
// (`models/google/medgemma-2-E4B-it.json`) and the artifact store all agree on.
const std::string Gemma4_E4BDenseModel::kType = "medgemma-2-e4b-it";

// fast-math policy: per-call fast-math policy (LsxFastMathScope,
// model-independence invariant) — opened by the SHARED Infer in
// gemma_dense_model.cpp, which is the body this class inherits. seq1_gemv
// follows the instance config; tc_fast_math follows the tri-state config.

Gemma4_E4BDenseModel::Gemma4_E4BDenseModel(ModelInitConfig cfg)
    : GemmaDenseModel(std::move(cfg), gemma_dense_e4b::frozen::kFrozen,
                      gemma::kFramingE4B) {}

Gemma4_E4BDenseModel::~Gemma4_E4BDenseModel() = default;

} // namespace lsxcommon

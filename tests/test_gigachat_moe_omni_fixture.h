#pragma once

// GigaChat3.5-Omni synthetic checkpoint fixture. Family-owned: re-exports the
// GigaChat3.5 primitives under `gigachatomnittest::` and builds the same two-layer
// hybrid tower the sibling's fixture builds — prefixed `language_model.`, with the
// geometry nested in `text_config`, surrounded by one tensor per ballast tower.
//
// Frozen gates are bypassed via LSX_TEST_ALLOW_SYNTHETIC_GEOMETRY=1 (runtime ENV,
// set by the row's ctest environment; never a compile define).
#include "test_gigachat_moe_fixture.h"

#include <filesystem>
#include <fstream>
#include <string>

namespace gigachatomnittest {

using gigachattest::AddBf16;
using gigachattest::AddFp8;
using gigachattest::AddGatedNorm;
using gigachattest::MakeTempDir;
using gigachattest::WriteTokenizerJson;
using gigachattest::WriteTokenizerArrows;
using synthtest::FakeTensor;
using synthtest::WriteSafetensors;

inline constexpr int kTH = gigachattest::kTH;
inline constexpr int kTVocab = gigachattest::kTVocab;

// The four ballast tensors the fixture writes.
inline constexpr int kBallastTensors = 4;

inline void WriteGigaChatOmniCheckpoint(const std::filesystem::path &dir)
{
    gigachattest::WriteGigaChatCheckpoint(dir,
                                          /*verified=*/false,
                                          /*corrupt_gate_down=*/false,
                                          gigachattest::kTGateRank,
                                          /*name_prefix=*/"language_model.",
                                          /*with_ballast=*/true);
    gigachattest::WriteTokenizerJson(dir);
    // No chat_template.jinja: the fixture proves the WEIGHT conversion, and the
    // tool bridge is proven on the codec's own frame (test_gigachat_tool_
    // framing_omni) plus the real checkpoint's captured parity goldens. Copying
    // the source template in would mean this header knew the store layout, and
    // test_model_suite_guard forbids that for exactly this reason.
}

} // namespace gigachatomnittest

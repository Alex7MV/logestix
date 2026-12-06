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

    // The real checkpoint ships a 1032-line chat_template.jinja; the fixture only
    // needs a tokenizer, but when the source tree is present on this host the
    // template is copied so a test can render against the real one.
    const std::filesystem::path real =
        "/mnt/fast_storage/lsx_model/ai-sage/GigaChat3.5-Omni-432B-A28B/"
        "chat_template.jinja";
    std::error_code ec;
    if (std::filesystem::exists(real, ec))
        std::filesystem::copy_file(real, dir / "chat_template.jinja",
                                   std::filesystem::copy_options::overwrite_existing,
                                   ec);
}

} // namespace gigachatomnittest

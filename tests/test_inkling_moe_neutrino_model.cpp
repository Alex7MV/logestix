// Neutrino-2 model-stage identity gate (host-only, fast).
// Pins the factory registration key, the class identity and the delegation of
// the step-4b conversation bridge to the Neutrino tool codec on a synthetic
// tokenizer -- without loading any weights.
#include <catch2/catch_test_macros.hpp>

#include <arrow/io/file.h>
#include <filesystem>
#include <string>
#include <vector>

#include "inkling_moe_neutrino_model.h"
#include "test_manifest_query.h"
#include "test_manifest_query_root.h"

#include <lsxcommon/converter.h>
#include <lsxcommon/inkling_moe_neutrino_tool_format.h>
#include <lsxcommon/model_factory.h>
#include <lsxcommon/tokenizer.h>

using namespace lsxcommon;

TEST_CASE("neutrino-2: registry row and factory key", "[neutrino][model][fast]")
{
    const lsxmanifest::ModelRow *row = manifest_query::FindModel("neutrino-2");
    REQUIRE(row != nullptr);
    CHECK(std::string(row->model_class) == "InklingMoeNeutrinoModel");
    CHECK(InklingMoeNeutrinoModel::kType == "neutrino-2");

    EnsureModelRegistry();
    ModelInitConfig cfg;
    cfg.model_path = "/nonexistent/neutrino-2";
    cfg.model_type = "neutrino-2";
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK(model->Type() == "neutrino-2");
}

TEST_CASE("neutrino-2: BuildPromptInputIds frames with the Neutrino template",
          "[neutrino][model][fast]")
{
    const std::filesystem::path fixture =
        TOKENIZER_TEST_DATA_DIR "/synthetic_inkling_loop_tok.json";
    if (!std::filesystem::exists(fixture)) SKIP("synthetic tokenizer absent");
    const auto pinned =
        std::filesystem::temp_directory_path() / "lsx_neutrino_model_tok";
    std::filesystem::remove_all(pinned);
    std::filesystem::create_directories(pinned);
    REQUIRE(BuildTokenizerArrowFiles(fixture.string(), pinned).ok());
    ArrowTokenizerDb db;
    auto v = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(), arrow::io::FileMode::READ);
    auto m = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(), arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    REQUIRE(m.ok());
    REQUIRE(load_tokenizer_metadata(*v, *m, db).ok());

    ModelInitConfig cfg;
    cfg.model_path = "/nonexistent/neutrino-2";
    cfg.model_type = "neutrino-2";
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    ChatConversation conv;
    conv.messages.push_back({"user", "hi", "", {}});
    std::vector<int32_t> ids;
    REQUIRE(model->BuildConversationInputIds(db, conv, ids));
    REQUIRE_FALSE(ids.empty());
    // The rendered frame opens with the message_system marker (default identity).
    const int32_t sys =
        lsxcommon::inkling::neutrino::tools::MarkerId(db, "<|message_system|>");
    REQUIRE(sys >= 0);
    CHECK(ids.front() == sys);
    std::filesystem::remove_all(pinned);
}

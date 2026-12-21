// Token-level parity for the Nemotron-Labs-Cascade tokenizer bridge.
//
// The Cascade tokenizer.json differs from the Lightning sibling in one
// load-bearing way: its post_processor is a TemplateProcessing `<s>` prefix,
// so the reference encode (add_special_tokens=True) starts with id 1. The
// bridge must reproduce that exactly once per full encode, and a
// sentinel-split chat frame must carry exactly one frame-level BOS rather than
// one per text segment.
#include <catch2/catch_test_macros.hpp>

#include "test_manifest_query_root.h"

#include "nemotron_moe_cascade_model.h"
#include "lsxcommon/converter.h"
#include "lsxcommon/model_integrity.h"
#include "lsxcommon/qwen_tool_format.h"
#include "lsxcommon/tokenizer.h"

#include <arrow/io/file.h>

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct Case {
    std::string text;
    std::vector<int32_t> ids;
};

std::string Join(const std::vector<int32_t> &v)
{
    std::string s;
    for (auto x : v) s += std::to_string(x) + " ";
    return s;
}

std::vector<Case> LoadCases()
{
    std::ifstream f(LSX_CASCADE_FIXTURE_DIR "/tokenizer_parity.txt",
                    std::ios::binary);
    REQUIRE(f.good());
    std::vector<Case> cases;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("CASE ", 0) != 0) continue;
        long len = 0, count = 0;
        int consumed = 0;
        REQUIRE(std::sscanf(line.c_str(), "CASE %ld %ld %n", &len, &count,
                            &consumed) == 2);
        Case c;
        c.ids.reserve(static_cast<size_t>(count));
        const char *p = line.c_str() + consumed;
        while (static_cast<long>(c.ids.size()) < count) {
            char *end = nullptr;
            const long v = std::strtol(p, &end, 10);
            REQUIRE(end != p);
            c.ids.push_back(static_cast<int32_t>(v));
            p = end;
        }
        c.text.resize(static_cast<size_t>(len));
        f.read(c.text.data(), len);
        char nl = 0;
        f.get(nl);
        cases.push_back(std::move(c));
    }
    return cases;
}

}  // namespace

TEST_CASE("cascade tokenizer bridge reproduces the reference ids",
          "[nemotron][cascade][tokenizer][inference]")
{
    manifest_query::RequireSourceRoot();
    const auto model_dir =
        manifest_query::SourceDirFor("nemotron-labs-cascade-3-30b-a3b");
    if (!std::filesystem::exists(model_dir / "tokenizer.json"))
        SKIP(std::string("vault Cascade tokenizer not present: ") +
             model_dir.string());

    const auto pinned =
        std::filesystem::temp_directory_path() / "nemotron_cascade_tok_parity";
    std::filesystem::remove_all(pinned);
    std::filesystem::create_directories(pinned);

    lsxcommon::TokenizerSpecialPolicy pol;
    pol.pretokenizer = 7;
    pol.prepend_bos = 1;
    REQUIRE(lsxcommon::integrity::BuildAndVerifyTokenizer(
                (model_dir / "tokenizer.json").string(), pinned,
                lsxcommon::integrity::TokenizerSpecialIds{
                    .bos_required = true, .eos_required = true},
                pol)
                .ok());

    lsxcommon::ArrowTokenizerDb db;
    auto v = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_vocab.arrow").string(),
        arrow::io::FileMode::READ);
    auto m = arrow::io::MemoryMappedFile::Open(
        (pinned / "tokenizer_merges.arrow").string(),
        arrow::io::FileMode::READ);
    REQUIRE(v.ok());
    REQUIRE(m.ok());
    const auto ld = lsxcommon::load_tokenizer_metadata(*v, *m, db);
    INFO(ld.ToString());
    REQUIRE(ld.ok());
    CHECK(db.tokenizer_kind == 9);
    REQUIRE(db.prepend_bos == 1);
    REQUIRE(db.bos_id == 1);

    const auto cases = LoadCases();
    REQUIRE(!cases.empty());
    for (const Case &c : cases) {
        std::vector<int32_t> ids(c.text.size() * 4 + 64, 0);
        size_t cap = ids.size();
        const int32_t n = lsxcommon::arrow_tokenizer_encode(
            db, c.text.data(), c.text.size(), ids.data(), &cap);
        INFO("text: " << c.text);
        REQUIRE(n >= 0);
        ids.resize(static_cast<size_t>(n));
        INFO("engine: " << Join(ids));
        INFO("ref   : " << Join(c.ids));
        CHECK(ids == c.ids);
    }

    // The sentinel-splitting renderer must add the post-processor BOS once at
    // the frame level, not once per free-text segment.
    const std::string frame =
        "<|im_start|>system\n<|im_end|>\n"
        "<|im_start|>user\nhello<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    std::vector<int32_t> framed;
    REQUIRE(lsxcommon::AppendQwenChatIds(db, frame, framed,
                                         /*leading_bos=*/true));
    REQUIRE(!framed.empty());
    CHECK(framed.front() == db.bos_id);
    CHECK(std::count(framed.begin(), framed.end(), db.bos_id) == 1);

    std::vector<int32_t> no_leading;
    REQUIRE(lsxcommon::AppendQwenChatIds(db, frame, no_leading,
                                         /*leading_bos=*/false));
    CHECK(std::count(no_leading.begin(), no_leading.end(), db.bos_id) == 0);

    lsxcommon::NemotronCascadeModel framing_model{
        lsxcommon::ModelInitConfig{}};
    std::vector<int32_t> prompt_ids;
    REQUIRE(framing_model.BuildPromptInputIds(db, "The capital of France is",
                                              prompt_ids));
    REQUIRE(!prompt_ids.empty());
    CHECK(prompt_ids.front() == db.bos_id);
    CHECK(std::count(prompt_ids.begin(), prompt_ids.end(), db.bos_id) == 1);

    std::filesystem::remove_all(pinned);
}
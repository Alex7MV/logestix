// Feynman-0-Flash model suite: factory registration, sibling passport pin,
// synthetic convert->load lifecycle, card-name refusal, and the native GLM
// tool frame rendered through the Feynman class (byte-exact with the
// checkpoint's own chat_template.jinja).
#include <catch2/catch_test_macros.hpp>

#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "lsxcommon/model_factory.h"

#include "glm_moe_flash_model.h"
#include "glm_moe_feynman_constants.h"

#include "test_glm_moe_flash_fixture.h"

using namespace lsxcommon;

namespace fs = std::filesystem;

TEST_CASE("registry: feynman-0-flash type resolves factory")
{
    EnsureModelRegistry();
    ModelInitConfig cfg;
    cfg.synthetic = true;
    cfg.model_type = "feynman-0-flash";
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Type() == "feynman-0-flash");
    // The parent row stays reachable and distinct.
    ModelInitConfig flash_cfg;
    flash_cfg.model_type = "glm-5.3-flash";
    auto flash = LsxModelFactory::Create(flash_cfg);
    REQUIRE(flash != nullptr);
    REQUIRE(flash->Type() == "glm-5.3-flash");
}

TEST_CASE("Glm5NextFeynmanModel: Load lifecycle on synthetic converted fixture")
{
    glmflash::ConvertedFlashFixture fix;
    fix.in = fs::temp_directory_path() / "lsx_feynman_model_in";
    fix.out = fs::temp_directory_path() / "lsx_feynman_model_out";
    fs::remove_all(fix.in);
    fs::remove_all(fix.out);
    auto st = fix.Convert("Feynman-0-Flash");
    INFO("convert status: " << st.ToString());
    REQUIRE(st.ok());

    ModelInitConfig cfg;
    cfg.synthetic = true;
    cfg.model_path = fix.out.string();
    cfg.model_type = "feynman-0-flash";
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    REQUIRE(model->Load());
    REQUIRE(model->ResidentWeightBytes() > 0);
    const VramProfile &vp = model->VramRequirements();
    REQUIRE(vp.min_bytes > 0);
    REQUIRE(vp.optimal_bytes >= vp.min_bytes);
    REQUIRE(vp.max_bytes >= vp.optimal_bytes);
    REQUIRE(vp.context_tokens > 0);
    model->Unload();
    // Idempotent re-load support.
    REQUIRE(model->Load());
    REQUIRE(model->ResidentWeightBytes() > 0);
    model->Unload();

    std::error_code ec;
    fs::remove_all(fix.in, ec);
    fs::remove_all(fix.out, ec);
}

TEST_CASE("Glm5NextFeynmanModel: refuses a tree converted for a sibling card")
{
    glmflash::ConvertedFlashFixture fix;
    fix.in = fs::temp_directory_path() / "lsx_feynman_card_mismatch_in";
    fix.out = fs::temp_directory_path() / "lsx_feynman_card_mismatch_out";
    fs::remove_all(fix.in);
    fs::remove_all(fix.out);
    REQUIRE(fix.Convert("GLM-5.3-Flash").ok());

    ModelInitConfig cfg;
    cfg.synthetic = true;
    cfg.model_path = fix.out.string();
    cfg.model_type = "feynman-0-flash";
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK_FALSE(model->Load());

    std::error_code ec;
    fs::remove_all(fix.in, ec);
    fs::remove_all(fix.out, ec);
}

TEST_CASE("Glm5NextFlashModel: refuses a tree converted for the Feynman card")
{
    glmflash::ConvertedFlashFixture fix;
    fix.in = fs::temp_directory_path() / "lsx_flash_card_mismatch_in";
    fix.out = fs::temp_directory_path() / "lsx_flash_card_mismatch_out";
    fs::remove_all(fix.in);
    fs::remove_all(fix.out);
    REQUIRE(fix.Convert("Feynman-0-Flash").ok());

    ModelInitConfig cfg;
    cfg.synthetic = true;
    cfg.model_path = fix.out.string();
    cfg.model_type = "glm-5.3-flash";
    auto model = LsxModelFactory::Create(cfg);
    REQUIRE(model != nullptr);
    CHECK_FALSE(model->Load());

    std::error_code ec;
    fs::remove_all(fix.in, ec);
    fs::remove_all(fix.out, ec);
}

TEST_CASE("feynman tool framing: render matches the checkpoint template")
{
    // Byte-exact render ground truth from Feynman-0-Flash's own
    // chat_template.jinja (transformers 5.15.1 apply_chat_template with
    // add_generation_prompt=true) — byte-identical to the GLM-5.3-Flash frames
    // for the conversation surface the engine serves.
    ChatConversation single;
    single.messages.push_back({"user", "hi", "", {}});
    std::string out;
    REQUIRE(Glm5NextFeynmanModel::RenderGlmFlashConversation(single, out));
    CHECK(out ==
          "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>hi"
          "<|assistant|><think>");

    ChatConversation multi;
    multi.messages.push_back({"system", "You are a helper.", "", {}});
    multi.messages.push_back({"user", "hi", "", {}});
    multi.messages.push_back({"assistant", "  hello  ", "", {}});
    multi.messages.push_back({"user", "again", "", {}});
    REQUIRE(Glm5NextFeynmanModel::RenderGlmFlashConversation(multi, out));
    CHECK(out ==
          "[gMASK]<sop><|system|>Reasoning Effort: Max"
          "<|system|>You are a helper."
          "<|user|>hi<|assistant|><think></think>hello"
          "<|user|>again<|assistant|><think>");

    ChatConversation conv;
    conv.messages.push_back({"system", "You are a helper.", "", {}});
    conv.messages.push_back({"user", "Weather?", "", {}});
    ToolSpec t;
    t.name = "get_weather";
    t.description = "Get the weather";
    t.parameters_json = R"({"type":"object"})";
    conv.tools.push_back(t);
    ChatMessage asst;
    asst.role = "assistant";
    asst.content = "Sure.";
    ToolCall call;
    call.name = "get_weather";
    call.arguments_json = R"({"city":"Paris","days":3})";
    asst.tool_calls.push_back(call);
    conv.messages.push_back(asst);
    conv.messages.push_back({"tool", "sunny", "call_0", {}});
    REQUIRE(Glm5NextFeynmanModel::RenderGlmFlashConversation(conv, out));
    const std::string tools_block =
        "<|system|>\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> "
        "XML tags:\n<tools>\n\n"
        "{\"name\": \"get_weather\", \"description\": \"Get the weather\", "
        "\"parameters\": {\"type\":\"object\"}}\n\n\n</tools>\n\n"
        "For each function call, output the function name and arguments "
        "within the following XML format:\n"
        "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key>"
        "<arg_value>{arg-value-1}</arg_value>"
        "<arg_key>{arg-key-2}</arg_key>"
        "<arg_value>{arg-value-2}</arg_value>...</tool_call>";
    const std::string expected =
        "[gMASK]<sop><|system|>Reasoning Effort: Max" + tools_block +
        "<|system|>You are a helper.<|user|>Weather?"
        "<|assistant|><think></think>Sure.\n"
        "<tool_call>get_weather<arg_key>city</arg_key>"
        "<arg_value>Paris</arg_value><arg_key>days</arg_key>"
        "<arg_value>3</arg_value></tool_call>\n"
        "<|observation|><tool_response>sunny</tool_response>"
        "<|assistant|><think>";
    CHECK(out == expected);

    // Parse side of the native codec.
    const auto calls = Glm5NextFeynmanModel::ParseGlmFlashToolCallText(
        "<tool_call>get_weather<arg_key>city</arg_key>"
        "<arg_value>Paris</arg_value><arg_key>days</arg_key>"
        "<arg_value>3</arg_value></tool_call>");
    REQUIRE(calls.size() == 1);
    CHECK(calls[0].name == "get_weather");
    CHECK(calls[0].arguments_json == R"({"city":"Paris","days":3})");
}

// The host-CPU routed-expert context (neutral hybrid seam) is created at Load
// under the automatic placement and owns a worker pool; Unload must release it
// or every Load/Unload cycle leaks a thread pool. LSX_CPU_MOE=off keeps the
// canonical device path and never creates the pool.
#if defined(__linux__)
#include "lsxcommon/exec_dispatch.h"
#include <filesystem>
namespace {
int GlmThreadCount()
{
    int n = 0;
    std::error_code ec;
    for (auto &e : std::filesystem::directory_iterator("/proc/self/task", ec))
        if (!ec) ++n;
    return n;
}
} // namespace
TEST_CASE("Glm5NextFeynmanModel: Load starts the host-expert pool and Unload releases it",
          "[feynman][model]")
{
    if (!lsxcommon::exec::ActiveExecPlan().cpu_avx512_expert_gemv)
        SKIP("no AVX-512 expert path on this host");
    glmflash::ConvertedFlashFixture fix;
    fix.in = fs::temp_directory_path() / "lsx_feynman_hybrid_in";
    fix.out = fs::temp_directory_path() / "lsx_feynman_hybrid_out";
    fs::remove_all(fix.in);
    fs::remove_all(fix.out);
    REQUIRE(fix.Convert("Feynman-0-Flash").ok());

    ModelInitConfig cfg;
    cfg.synthetic = true;
    cfg.model_path = fix.out.string();
    cfg.model_type = "feynman-0-flash";

    const int baseline = GlmThreadCount();
    setenv("LSX_CPU_MOE", "", 1);
    {
        auto model = LsxModelFactory::Create(cfg);
        REQUIRE(model != nullptr);
        REQUIRE(model->Load());
        const int loaded = GlmThreadCount();
        INFO("baseline=" << baseline << " loaded=" << loaded);
        REQUIRE(loaded > baseline);
        model->Unload();
    }
    const int after = GlmThreadCount();
    INFO("baseline=" << baseline << " after=" << after);
    REQUIRE(after <= baseline + 2);

    setenv("LSX_CPU_MOE", "off", 1);
    {
        auto model = LsxModelFactory::Create(cfg);
        REQUIRE(model != nullptr);
        REQUIRE(model->Load());
        const int loaded = GlmThreadCount();
        INFO("off: baseline=" << baseline << " loaded=" << loaded);
        REQUIRE(loaded <= baseline + 2);
        model->Unload();
    }
    unsetenv("LSX_CPU_MOE");

    std::error_code ec;
    fs::remove_all(fix.in, ec);
    fs::remove_all(fix.out, ec);
}
#endif

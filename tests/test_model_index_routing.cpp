// model.index.json routing counts, parsed OUTSIDE the CUDA translation units.
//
// WHY THIS TEST EXISTS AT ALL
//
// `deepseek_moe_load.cu` and `deepseek_moe_pro_load.cu` read the routing counts
// out of model.index.json with simdjson. That compiled on x86 (simdjson's SSE/AVX
// path — `<immintrin.h>` — survives nvcc's device front end) and does NOT compile
// for aarch64: simdjson includes GCC's `<arm_neon.h>`, whose `__builtin_aarch64_*`
// spellings the device front end cannot parse, so `deepseek_moe_load.cu` failed
// with 100 errors ("identifier __Poly8x8_t is undefined") on JetPack 6.2.1.
//
// The tree's answer to "a host-only library nvcc cannot parse" is already written
// down in lsxcommon/log.h: do not include it from a .cu, route through a facade
// implemented in a pure host TU. This is that facade's test — the parsing rules
// are pinned here, on any host, with no toolkit and no GPU.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/deepseek_moe_index.h"

#include <string>

using lsxcommon::deepseek::IndexParseStatus;
using lsxcommon::deepseek::IndexRouting;
using lsxcommon::deepseek::ParseIndexModelName;
using lsxcommon::deepseek::ParseIndexRouting;

namespace {

// Shaped like the real artifact index: the V-RAM block the other helper reads,
// the optional layout tag, and the three routing counts this parser owns.
const char *kIndex = R"({
  "model": "DeepSeek-V4-Flash",
  "layout": 7,
  "num_layers": 61,
  "experts_per_layer": 256,
  "total_experts": 15616,
  "vram": {"experts": 40800000000}
})";

} // namespace

TEST_CASE("model index routing: routing counts come out of the document",
          "[model_index_routing]") {
    IndexRouting r;
    REQUIRE(ParseIndexRouting(kIndex, r) == IndexParseStatus::kOk);
    CHECK(r.layout == 7);
    CHECK(r.num_layers == 61);
    CHECK(r.experts_per_layer == 256);
    CHECK(r.total_experts == 15616);
}

TEST_CASE("model index routing: an absent layout is not an error",
          "[model_index_routing]") {
    // The loader treats layout as optional (it tags the expert weight order);
    // a missing key must leave the default in place and still report kOk, or a
    // valid artifact would be refused over a metadata field it never required.
    IndexRouting r;
    REQUIRE(ParseIndexRouting(
                R"({"num_layers": 3, "experts_per_layer": 8, "total_experts": 24})",
                r) == IndexParseStatus::kOk);
    CHECK(r.layout == 0);
    CHECK(r.num_layers == 3);
    CHECK(r.experts_per_layer == 8);
    CHECK(r.total_experts == 24);
}

TEST_CASE("model index routing: a missing routing count is its own failure",
          "[model_index_routing]") {
    // Distinct from "not JSON" and from "not an object": the caller's message
    // names the missing counts, and it can only do that if the status tells it
    // the document parsed but the fields did not.
    for (const char *json : {
             R"({"layout": 1, "experts_per_layer": 8, "total_experts": 24})",
             R"({"layout": 1, "num_layers": 3, "total_experts": 24})",
             R"({"layout": 1, "num_layers": 3, "experts_per_layer": 8})",
         }) {
        INFO(json);
        IndexRouting r;
        CHECK(ParseIndexRouting(json, r) ==
              IndexParseStatus::kMissingRoutingCounts);
    }
}

TEST_CASE("model index routing: malformed JSON and a non-object are told apart",
          "[model_index_routing]") {
    IndexRouting r;
    // Malformed: simdjson's ondemand reports EMPTY at iterate() and defers every
    // other syntax failure to get_object(), so both shapes must land on
    // kInvalidJson — the document is broken, not merely non-object.
    CHECK(ParseIndexRouting("", r) == IndexParseStatus::kInvalidJson);
    CHECK(ParseIndexRouting(R"({"num_layers": 3)", r) ==
          IndexParseStatus::kInvalidJson);
    CHECK(ParseIndexRouting("{bad}", r) == IndexParseStatus::kInvalidJson);
    CHECK(ParseIndexRouting(R"({"a":1} trailing)", r) ==
          IndexParseStatus::kInvalidJson);
    // Valid JSON that is not an object at the top level (INCORRECT_TYPE).
    CHECK(ParseIndexRouting(R"([1, 2, 3])", r) == IndexParseStatus::kNotAnObject);
    CHECK(ParseIndexRouting("null", r) == IndexParseStatus::kNotAnObject);
    CHECK(ParseIndexRouting("42", r) == IndexParseStatus::kNotAnObject);
}

TEST_CASE("model index routing: the model name is lowercased, spaces to dashes",
          "[model_index_routing]") {
    // detect_model_type() keys the family dispatch off this string, and the
    // pre-facade code normalised it inline ("DeepSeek-V4-Flash" ->
    // "deepseek-v4-flash"). Keeping the rule here keeps both loaders agreeing.
    CHECK(ParseIndexModelName(kIndex) == "deepseek-v4-flash");
    CHECK(ParseIndexModelName(R"({"model": "DeepSeek V4 Pro"})") ==
          "deepseek-v4-pro");
    // Absent or unparsable: empty, which the caller reads as "unknown".
    CHECK(ParseIndexModelName(R"({"layout": 1})").empty());
    CHECK(ParseIndexModelName(R"({"model": 5})").empty());
    CHECK(ParseIndexModelName("not json").empty());
}

// deepseek model.index.json routing counts, for callers that must not include
// simdjson — specifically the .cu loaders.
//
// WHY THIS EXISTS
//
// `deepseek_moe_load.cu` and `deepseek_moe_pro_load.cu` are device translation
// units that also read the routing counts out of model.index.json on the host
// side. Parsing that inline with simdjson works on x86 (the SSE/AVX path reaches
// `<immintrin.h>`, which nvcc's front end tolerates) and fails on aarch64: there
// simdjson includes GCC's `<arm_neon.h>` and the device front end cannot parse
// its `__builtin_aarch64_*` spellings — `deepseek_moe_load.cu` died with 100
// "identifier __Poly8x8_t is undefined" errors on JetPack 6.2.1 / CUDA 12.6.
//
// This is the same contract lsxcommon/log.h already states for spdlog: a host-only
// library nvcc cannot parse is reached through a facade implemented in a pure host
// TU. Nothing here includes simdjson, so these declarations are usable from a .cu,
// a .cpp and a host test alike. Neutral by design: the v4-flash and v4-pro loaders
// have their own ModelTopology types, so this returns plain integers and the
// callers keep their own defaults (only the parse is shared).
//
// Never throws: simdjson's error codes are folded into IndexParseStatus.
#pragma once

#include <cstdint>
#include <string>

namespace lsxcommon {
namespace deepseek {

// The routing counts `load_topology()` needs. `layout` is optional in the
// artifact (it tags the expert weight order); the three counts are required.
struct IndexRouting {
    std::int64_t layout = 0;
    std::int64_t num_layers = 0;
    std::int64_t experts_per_layer = 0;
    std::int64_t total_experts = 0;
};

// The three failures callers distinguish, because their messages differ: a
// malformed document, a well-formed non-object, and an object that omits a
// required count are three different problems in the artifact.
enum class IndexParseStatus {
    kOk,
    kInvalidJson,
    kNotAnObject,
    kMissingRoutingCounts,
};

// Parses @p json (the full text of model.index.json). On kOk every required
// field is set; otherwise @p out is left untouched.
IndexParseStatus ParseIndexRouting(const std::string &json, IndexRouting &out);

// The "model" field, normalised for family dispatch: lowercased and with spaces
// turned into dashes ("DeepSeek-V4-Flash" -> "deepseek-v4-flash"). Empty when
// the document is unparseable, has no "model" field, or the field is not a
// string — which the caller reads as "unknown model".
std::string ParseIndexModelName(const std::string &json);

} // namespace deepseek
} // namespace lsxcommon

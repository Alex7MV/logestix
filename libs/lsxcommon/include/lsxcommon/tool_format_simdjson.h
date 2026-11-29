// The simdjson-typed tool-format helpers, kept out of lsxcommon/tool_format.h.
//
// WHY A SEPARATE HEADER
//
// `PyJsonValue` and `SerializeJson` take a `simdjson::dom::element`, so declaring
// them forces <simdjson.h> into any header that does. simdjson's aarch64 path
// includes GCC's <arm_neon.h>, whose `__builtin_aarch64_*` spellings nvcc's
// device front end cannot parse: on JetPack 6.2.1 / CUDA 12.6 that is a hard
// failure ("identifier __Poly8x8_t is undefined") in every .cu that reached the
// declaration. tool_format.h is included by model.h, so that route put the whole
// device side in the way of a host-only library — ten device TUs failed on Orin.
//
// On x86 nothing failed, which is exactly why the split is worth a header: the
// signature, not the call site, decides who can include it. Host .cpp callers
// include this file; nothing reachable from a .cu may (see
// tests/test_device_tu_includes_guard.cpp).
#pragma once

#include <simdjson.h>

#include <string>

namespace lsxcommon {
namespace tools {

/// Serializes a simdjson DOM element in the Python tojson shape.
void PyJsonValue(const simdjson::dom::element &v, std::string &out);

/// Compact JSON serializer (JsonEscape, %.17g doubles) — the deepseek/gemma/
/// gigachat tool-format shape. NOT the Python shape above.
std::string SerializeJson(simdjson::dom::element e);

} // namespace tools
} // namespace lsxcommon

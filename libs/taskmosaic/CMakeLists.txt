# libs/taskmosaic — domain-neutral task pipelines (namespaces
# taskmosaic::advisory and taskmosaic::quantum).
#
# Zero-transport on purpose: slots, catalogue items, decision evidence and the
# guard verdict cross node boundaries as C++20 values in one process. The library
# therefore links only the JSON reader and absl — never lsxcommon, lsxnetwork,
# Arrow or accelerator runtimes — and it never logs: trace is data the caller
# renders.
add_library(lsxtaskmosaic STATIC
    src/value.cpp
    src/text.cpp
    src/config.cpp
    src/catalog.cpp
    src/extract.cpp
    src/solver.cpp
    src/guard.cpp
    src/template_renderer.cpp
    src/engine.cpp
    src/quantum_json.cpp
    src/quantum_router_dag.cpp
)

target_include_directories(lsxtaskmosaic
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
)

target_link_libraries(lsxtaskmosaic PUBLIC
    simdjson::simdjson
    absl::strings
    absl::flat_hash_map
    absl::btree
)

set_target_properties(lsxtaskmosaic PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

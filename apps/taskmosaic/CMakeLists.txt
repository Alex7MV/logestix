add_executable(taskmosaic
    src/main.cpp
    src/cli.cpp
    src/config.cpp
    src/backend.cpp
    src/chat_bridge.cpp
    src/lsx_framer.cpp)
target_link_libraries(taskmosaic PRIVATE lsxcommon lsxnetwork simdjson::simdjson arrow_shared arrow_cuda_shared ${CMAKE_DL_LIBS})

lsx_copy_third_party_notices(taskmosaic)

lsx_copy_arrow_dlls(taskmosaic)

install(TARGETS taskmosaic RUNTIME DESTINATION bin)

# ── Advisory DAG demo ───────────────────────────────────────────────────────
# A second binary, not a second service: it loads one declarative instantiation
# and drives the in-process pipeline, printing a per-node trace. It links the
# domain-neutral library plus lsxcommon only for the logger — the pipeline itself
# never logs and never touches the network.
add_executable(taskmosaic_advisory_demo
    src/advisory_demo_main.cpp
    src/advisory_demo_cli.cpp)
target_link_libraries(taskmosaic_advisory_demo PRIVATE lsxtaskmosaic lsxcommon)

lsx_copy_third_party_notices(taskmosaic_advisory_demo)

lsx_copy_arrow_dlls(taskmosaic_advisory_demo)

install(TARGETS taskmosaic_advisory_demo RUNTIME DESTINATION bin)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

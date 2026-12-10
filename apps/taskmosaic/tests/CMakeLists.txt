add_executable(test_taskmosaic_cli test_taskmosaic_cli.cpp ../src/cli.cpp)
target_include_directories(test_taskmosaic_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_taskmosaic_cli PRIVATE lsxcommon Catch2::Catch2WithMain)

lsx_copy_arrow_dlls(test_taskmosaic_cli)

add_test(NAME test_taskmosaic_cli COMMAND test_taskmosaic_cli)
set_tests_properties(test_taskmosaic_cli PROPERTIES LABELS fast)

add_executable(test_taskmosaic_config test_taskmosaic_config.cpp ../src/config.cpp)
target_include_directories(test_taskmosaic_config PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_taskmosaic_config PRIVATE lsxcommon simdjson::simdjson Catch2::Catch2WithMain)

lsx_copy_arrow_dlls(test_taskmosaic_config)

add_test(NAME test_taskmosaic_config COMMAND test_taskmosaic_config)
set_tests_properties(test_taskmosaic_config PROPERTIES LABELS fast)

add_executable(test_taskmosaic_backend test_taskmosaic_backend.cpp ../src/backend.cpp ../src/config.cpp)
target_include_directories(test_taskmosaic_backend PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_taskmosaic_backend PRIVATE lsxcommon lsxnetwork simdjson::simdjson Catch2::Catch2WithMain)

lsx_copy_arrow_dlls(test_taskmosaic_backend)

add_test(NAME test_taskmosaic_backend COMMAND test_taskmosaic_backend)
set_tests_properties(test_taskmosaic_backend PROPERTIES LABELS fast)

add_executable(test_taskmosaic_bridge
    test_taskmosaic_bridge.cpp
    ../src/config.cpp ../src/backend.cpp ../src/chat_bridge.cpp)
target_include_directories(test_taskmosaic_bridge PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_taskmosaic_bridge PRIVATE lsxcommon lsxnetwork simdjson::simdjson httplib::httplib Catch2::Catch2WithMain)

lsx_copy_arrow_dlls(test_taskmosaic_bridge)

add_test(NAME test_taskmosaic_bridge COMMAND test_taskmosaic_bridge)
set_tests_properties(test_taskmosaic_bridge PROPERTIES LABELS fast)
set_tests_properties(test_taskmosaic_bridge PROPERTIES TIMEOUT 120)

# Real PromptFramer implementation (host-only, index-only fixture).
add_executable(test_lsx_framer
    test_lsx_framer.cpp
    ../src/lsx_framer.cpp)
target_include_directories(test_lsx_framer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
    ${CMAKE_SOURCE_DIR}/tests)
target_compile_definitions(test_lsx_framer PRIVATE
    TOKENIZER_TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")
target_link_libraries(test_lsx_framer PRIVATE lsxcommon simdjson::simdjson Catch2::Catch2WithMain)

lsx_copy_arrow_dlls(test_lsx_framer)

add_test(NAME test_lsx_framer COMMAND test_lsx_framer)
set_tests_properties(test_lsx_framer PROPERTIES LABELS fast)

# Advisory DAG demo CLI parsing (host-only, no config files needed).
add_executable(test_taskmosaic_advisory_demo_cli
    test_taskmosaic_advisory_demo_cli.cpp ../src/advisory_demo_cli.cpp)
target_include_directories(test_taskmosaic_advisory_demo_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(test_taskmosaic_advisory_demo_cli PRIVATE Catch2::Catch2WithMain)

add_test(NAME test_taskmosaic_advisory_demo_cli
    COMMAND test_taskmosaic_advisory_demo_cli)
set_tests_properties(test_taskmosaic_advisory_demo_cli PROPERTIES LABELS fast)

# The shipped example must stay valid: --check parses both documents and exits.
add_test(NAME taskmosaic_advisory_demo_check
    COMMAND taskmosaic_advisory_demo
        --config "${CMAKE_SOURCE_DIR}/examples/finmayak_advisor/advisory_dag.json"
        --catalog "${CMAKE_SOURCE_DIR}/examples/finmayak_advisor/funds_catalog.json"
        --check)
set_tests_properties(taskmosaic_advisory_demo_check PROPERTIES
    LABELS fast TIMEOUT 60)

# The quantum example's documents must stay valid without any quantum runtime.
add_test(NAME taskmosaic_quantum_demo_check
    COMMAND taskmosaic_quantum_demo --check)
set_tests_properties(taskmosaic_quantum_demo_check PROPERTIES
    LABELS fast TIMEOUT 60)

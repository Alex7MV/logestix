#include <catch2/catch_test_macros.hpp>

#ifndef LSX_HAS_CUDAQ
TEST_CASE("cudaq backend: runtime is optional", "[taskmosaic][cudaq]")
{
    SKIP("CUDA-Q adapter disabled: configure with "
         "LOGESTIX_ENABLE_CUDAQ=ON and CUDAQ_DIR");
}
#else
// Real cases are added in Task 10.
#endif
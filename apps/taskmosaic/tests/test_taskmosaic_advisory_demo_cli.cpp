#include <catch2/catch_test_macros.hpp>

#include "advisory_demo_cli.h"

using namespace taskmosaic;

TEST_CASE("advisory demo cli: parses the documented flags",
          "[taskmosaic][advisory][demo]")
{
    const char* argv[] = {"taskmosaic_advisory_demo",
                          "--config",
                          "dag.json",
                          "--catalog",
                          "funds.json",
                          "--script",
                          "turn.txt",
                          "--inject-violation",
                          "fake_ticker",
                          "--dump-evidence",
                          "--check"};
    const DemoCliArgs args =
        ParseDemoCliArgs(static_cast<int>(std::size(argv)),
                         const_cast<char**>(argv));
    CHECK(args.config == "dag.json");
    CHECK(args.catalog == "funds.json");
    CHECK(args.script == "turn.txt");
    CHECK(args.inject_violation == "fake_ticker");
    CHECK(args.dump_evidence);
    CHECK(args.check);
}

TEST_CASE("advisory demo cli: defaults are empty and quiet",
          "[taskmosaic][advisory][demo]")
{
    const char* argv[] = {"taskmosaic_advisory_demo"};
    const DemoCliArgs args =
        ParseDemoCliArgs(static_cast<int>(std::size(argv)),
                         const_cast<char**>(argv));
    CHECK(args.config.empty());
    CHECK(args.catalog.empty());
    CHECK(args.script.empty());
    CHECK(args.inject_violation.empty());
    CHECK_FALSE(args.dump_evidence);
    CHECK_FALSE(args.check);
}

TEST_CASE("advisory demo cli: a flag never swallows the next flag",
          "[taskmosaic][advisory][demo]")
{
    // "--config --check" must not set config to "--check": the value slot is
    // taken only by something that does not start with '-'.
    const char* argv[] = {"taskmosaic_advisory_demo", "--config", "--check"};
    const DemoCliArgs args =
        ParseDemoCliArgs(static_cast<int>(std::size(argv)),
                         const_cast<char**>(argv));
    CHECK(args.config.empty());
    CHECK(args.check);
}

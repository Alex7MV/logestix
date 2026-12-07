#include "advisory_demo_cli.h"

#include <cstring>

namespace taskmosaic {
namespace {

bool HasValue(int argc, char** argv, int i)
{
    return (i + 1 < argc) && (argv[i + 1][0] != '-');
}

}  // namespace

DemoCliArgs ParseDemoCliArgs(int argc, char** argv)
{
    DemoCliArgs args;
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--config") == 0)
        {
            if (HasValue(argc, argv, i)) args.config = argv[++i];
        }
        else if (std::strcmp(argv[i], "--catalog") == 0)
        {
            if (HasValue(argc, argv, i)) args.catalog = argv[++i];
        }
        else if (std::strcmp(argv[i], "--script") == 0)
        {
            if (HasValue(argc, argv, i)) args.script = argv[++i];
        }
        else if (std::strcmp(argv[i], "--inject-violation") == 0)
        {
            if (HasValue(argc, argv, i)) args.inject_violation = argv[++i];
        }
        else if (std::strcmp(argv[i], "--check") == 0)
        {
            args.check = true;
        }
        else if (std::strcmp(argv[i], "--dump-evidence") == 0)
        {
            args.dump_evidence = true;
        }
    }
    return args;
}

}  // namespace taskmosaic

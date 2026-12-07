#pragma once

#include <string>

namespace taskmosaic {

/// taskmosaic_advisory_demo runs the GuidedAdvisoryDag over one declarative
/// instantiation and prints a per-node trace.
struct DemoCliArgs {
    std::string config;            // advisory_dag.json
    std::string catalog;           // funds_catalog.json (or any catalogue)
    std::string script;            // optional: one utterance per line
    std::string inject_violation;  // optional: sabotage the first render attempt
    bool check = false;            // validate the documents and exit
    bool dump_evidence = false;    // print the full scoring breakdown
};

/// Parses the demo's flags. A flag never consumes the following flag as its
/// value, so a typo leaves the field empty instead of silently misconfiguring a
/// run.
DemoCliArgs ParseDemoCliArgs(int argc, char** argv);

}  // namespace taskmosaic

#pragma once

// ── Preflight: the checks a conversion runs before it reads a byte ─────────
//
// One function, two callers (design §6.1/§6.1.2): `--plan` prints it and exits,
// every conversion runs the same call and treats a refusal as fatal. There is no
// mode where the gate is advisory.
//
// Cost order is the contract. Each step aborts before the next one can spend
// more, because the point of the gate is that a wrong checkpoint is refused in
// milliseconds instead of after a 500 GB read (or, worse, after a full weight
// tree was written and the tokenizer turned out to be missing).
//
// What this does NOT do: classify tensor names, or decide "is this the right
// SIZE sibling". Both need knowledge that lives in 47 per-family TUs; a table
// here would be the second copy of geometry that design §4 rejects. `--plan`
// answers "is this the right CLASS?" (one config.json read); the converter
// answers "is this the right size?" from its own passport.

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "codec_profiles.h"

namespace lsxforge {

enum class PreflightVerdict { kOk, kRefused };

struct PreflightIssue {
    // kRefusal stops the run, kWarning says something is wrong but legal, and
    // kNote reports a fact that changes no verdict. The third exists because a
    // warning that fires on legitimate rows every single time (a checkpoint that
    // ships an `mtp.safetensors` the index deliberately does not name) trains
    // operators to ignore warnings — the opposite of what the gate is for.
    enum class Severity { kRefusal, kWarning, kNote } severity;
    // Stable, for tests. Every refusal code below has a check that emits it:
    // a code nothing can produce is a promise this file cannot keep.
    //
    // Refusals:
    //   no-family-flag            -- pipeline did not resolve (no flag, or two)
    //   no-manifest-row           -- no models/*/*.json row and no
    //                                --allow-unregistered
    //   profile-not-implementable -- ProfileRefusal() said this pipeline does
    //                                not write this codec profile
    //   config-missing            -- no config.json beside the weights
    //   config-unparseable        -- config.json is not the shape a class
    //                                declaration can be compared against
    //   source-class-mismatch     -- the checkpoint's class is not the row's
    //   tokenizer-missing         -- no tokenizer.json/tokenizer.model/
    //                                tiktoken.model the converter can read
    //   tokenizer-unparseable     -- the tokenizer file is there and is not a
    //                                document the builder accepts
    //   shard-declared-absent     -- the index names a shard the disk lacks
    //   shard-header-unreadable   -- a shard that exists does not carry a valid
    //                                safetensors header. The design's step 7
    //                                requires "a readable header" and the plan's
    //                                code list had no name for that failure, so
    //                                this one was added rather than reporting a
    //                                present-but-corrupt shard as absent.
    //   source-has-no-shards      -- no index and no *.safetensors at all
    //                                (same reason: the plan's list had no name
    //                                for an empty source, and it is not a
    //                                "declared absent" shard)
    //   target-holds-artifact     -- the target already holds artifact.fb and
    //                                --force was not passed
    //   not-enough-space          -- the conservative estimate does not fit in
    //                                the free space and the profile's own
    //                                recorded tree does not either
    //
    // Warnings:
    //   source-class-undeclared   -- the row does not declare the class, so the
    //                                check could not run. A gap in the registry
    //                                must not look like a verified pass.
    //   shard-stray               -- (NOTE) a *.safetensors file the index does
    //                                not name. A note, not a warning: inkling's
    //                                three rows ship `mtp.safetensors` on
    //                                purpose, so this fires legitimately on every
    //                                plan for them.
    //   shard-index-unparseable   -- the index is broken, so the inventory fell
    //                                back to listing files (what scan_directory
    //                                does in the same situation)
    //   target-not-empty          -- a tree from a killed run; re-running over
    //                                it is the normal repair
    //   space-conservative        -- the conservative estimate does not fit, but
    //                                this profile's recorded tree does
    //   space-forced              -- the same shortfall, admitted because
    //                                --force was passed. Never silent: the
    //                                operator asked for it and the estimate is
    //                                still printed.
    //   space-unknown             -- the free-space probe failed, so the gate
    //                                could not run; a silent pass would be the
    //                                failure mode the step exists to prevent
    std::string code;
    std::string detail;
};

struct PreflightPlan {
    PreflightVerdict verdict = PreflightVerdict::kOk;
    std::vector<PreflightIssue> issues;
    // Filled only by the checks that ran; a refused plan therefore carries
    // zeroes for everything a refusal must not pretend to have measured.
    std::string pipeline;  // PipelineLabel(resolution.pipeline)
    std::string model_type, family;
    std::string source_dir, target_dir;
    std::string profile;
    uint64_t source_bytes = 0;       // sum of shard file sizes
    uint64_t artifact_estimate = 0;  // source_bytes x measured-ratio x headroom
    // What this profile's last artifact weighed, 0 when it was never built. The
    // appeal a conservative estimate gets: the plan prints it, and it is the
    // difference between a shortfall that blocks a run and one this model's own
    // history disproves. Read from the tree that is THERE at the target when one
    // is (fresher, and it is what a re-conversion will overwrite), else from the
    // row's recorded `artifact.tree_bytes` — the number the design names. Without
    // the second source a FIRST conversion of a model whose own artifact already
    // disproves the estimate (nemotron-ultra: 291 GiB recorded against a 650 GiB
    // estimate) would be refused for lack of a directory it does not have yet.
    uint64_t measured_tree = 0;
    uint64_t free_bytes = 0;
    bool target_exists = false;
    bool target_holds_artifact = false;
};

struct PreflightRequest {
    // `profile` is deliberately NOT an input: the reported profile is derived
    // from `codec` below, so a caller cannot print one label while another
    // profile is checked (PreflightPlan::profile is the output).
    std::string input, output;
    // kGeneric is the default because a test or a `--generic` run is the only
    // caller that has no family flag; kError is what ResolvePipeline returns for
    // "no family chosen", and that is a refusal.
    Pipeline pipeline = Pipeline::kGeneric;
    CodecProfile codec = CodecProfile::kDefault;
    bool allow_unregistered = false;
    // Waives the target's state (an existing artifact.fb) AND a space shortfall.
    // Both are "this target is not pristine" facts, and the operator asked for
    // the run anyway; the plan still prints the estimate either way.
    bool force = false;
    // There is deliberately no `plan_only`: the CHECKS are identical in both
    // modes, and the only difference is what the caller does with the verdict
    // (print and exit, or run the converter). A flag here that no check reads
    // would be the "declaration that is silently ignored" this tree refuses.
    // The class to compare against when there is no manifest row to read it
    // from (a `--plan` on an unregistered checkpoint).
    std::string declared_type, declared_arch;
};

// The two facts that live outside the model tree: the free space under a
// directory. Injected rather than called directly so the space gate — which is
// otherwise only reachable on a nearly-full disk — can be driven by a test.
struct PreflightEnv {
    std::function<std::optional<uint64_t>(const std::string &)> free_bytes_at;
};

// True when the pipeline converts a checkpoint, and therefore gets the gate.
// The side paths (tokenizer, vram recompute, the two repacks, the DeepSeek NVFP4
// repack, generation, the version banner) read a converted tree or build one
// file; a config/shard/tokenizer gate would refuse work that never converts a
// checkpoint.
bool PreflightApplies(Pipeline pipeline);

// The row's recorded `artifact.tree_bytes` for one profile, 0 when the profile was
// never built (or the row does not exist). Public because it is the number the
// space gate's appeal rests on, and a test must be able to prove it reads the
// registry table rather than a second copy of the same figure.
uint64_t RecordedTreeBytes(const std::string &model_type,
                           const std::string &profile);

// Runs the checks in cost order and returns the plan. Never throws; every
// problem is an issue. `env` replaces the only environment-dependent probe (the
// free space); production passes nothing and gets the real `fs::space`.
PreflightPlan RunPreflight(const PreflightRequest &req,
                           const PreflightEnv &env = {});

} // namespace lsxforge

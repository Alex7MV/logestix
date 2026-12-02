#pragma once

// ── The decode arena plan for a Qwen dense decoder ────────────────────────
//
// WHY THIS IS A SEPARATE, HOST-ONLY CALCULATION
//
// The pipeline allocated its scratch arena inline, in one `cudaMalloc`, from a
// list of `V*H` terms. Two of those terms duplicated weights the device already
// held, and the duplication was invisible on every host the tree had run on —
// until it met a 16 GiB Jetson:
//
//   resident weights   10.24 GiB   (Qwen3.5-9B `int8-w8a16`)
//   embed + head shadow 4.07 GiB   (two `V*H` FP16 buffers)
//   allocatable pool   10.55 GiB   (measured: cudaMalloc fails past this)
//
// The head shadow was not just expensive, it was dead: the logits projection
// reads `pw.head_bf16` directly, so the buffer was written and never read.
//
// Keeping the size calculation OUT of the `.cu` is what makes the budget
// checkable on a host with no accelerator: `tests/test_qwen_dense_arena.cpp`
// asserts the plan against the measured ceiling of the board the profile ships
// for. A regression that re-adds a shadow fails a `fast` test instead of a
// load on hardware nobody is watching.
//
// Host-only: POD + <cstddef>, never reachable from a `.cu`.

#include <cstddef>

namespace lsxcommon::qwen {

// The geometry the arena depends on. Every field is a frozen constant of the
// model family; nothing here is read from a config at runtime.
struct DenseArenaGeometry {
    // How many TOKEN ROWS the arena must hold — not the context length. The
    // incremental decode path feeds one token per step, so it needs one row; the
    // full-recompute path re-runs the whole sequence and needs `prompt+max_new`.
    // Conflating the two is how a decode arena came to reserve 1 GiB of logits
    // (rows x 248320 halves) for a session that only ever reads the last row.
    int rows = 0;
    int hidden = 0;
    int intermediate = 0;
    int num_heads = 0;
    int head_dim = 0;
    int num_kv_heads = 0;
    int nv_heads = 0;       // GatedDeltaNet value heads
    int vocab = 0;
    int value_dim = 0;      // nv_heads * value_head_dim
    int conv_dim = 0;       // 2 * key_dim + value_dim
    int rotary_dim = 0;     // partial_rotary_factor * head_dim
};

struct DenseArenaPlan {
    size_t half_bytes = 0;       // the single FP16 arena block
    size_t float_bytes = 0;      // the FP32 tail (gates, sampler scratch)
    size_t embed_scratch_bytes = 0;
    size_t head_scratch_bytes = 0;

    size_t total_bytes() const { return half_bytes + float_bytes; }
};

// `embed_reads_resident` / `head_reads_resident` say whether the caller's
// weights are already on the device in a form the gather / logits kernel reads
// directly (a BF16 plane, or an INT8 plane the GEMM dequantizes in place). When
// true the plan reserves NO scratch copy — that is the whole point of the
// parameters, and they are required (not defaulted) so a new caller has to
// answer the question instead of inheriting a 2 GiB buffer by accident.
DenseArenaPlan PlanDenseArena(const DenseArenaGeometry &g,
                              bool embed_reads_resident,
                              bool head_reads_resident);

} // namespace lsxcommon::qwen

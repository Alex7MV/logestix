#pragma once

// Device-resident weights of the Cosmos3-Edge text tower.
//
// ONE encoding is loaded on purpose: the `bf16` codec profile, widened to FP16
// at upload (bit-exact for every finite weight in range — see
// fastload::CvtKind::kBf16ToHalf). sm_87 has no FP4 tensor core, so an NVFP4
// tree is refused by the admission gate before this loader runs, and offering a
// second resident encoding here would be a second thing that can disagree with
// the passport.
//
// Everything lives in ONE device arena per record batch (globals, then one per
// layer): RunUploadJobs allocates an arena per call, so grouping the uploads is
// what makes the freeing in Free() a single cudaFree per batch.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "lsxcommon/cosmos_dense_constants.h"
#include "lsxcommon/lsx_gemv.h"

namespace lsxcommon {
namespace cosmos {

// Per-decoder-layer device weights. `qkv` is the fused [q|k|v] record the
// converter wrote: rows [QSize | KvSize | KvSize], so one GEMV produces all
// three projections and the kernel slices the result.
struct CosmosLayerWeights {
    bool loaded = false;

    gemv::DenseWeight qkv;   // [QSize + 2*KvSize, hidden]
    gemv::DenseWeight o;     // [hidden, QSize]
    gemv::DenseWeight up;    // [intermediate, hidden]
    gemv::DenseWeight down;  // [hidden, intermediate]

    // RMSNorm gains (FP16). The variance and the gain multiply happen in FP32
    // inside the kernel; only the stored gain is FP16.
    __half *d_input_norm = nullptr;
    __half *d_post_norm = nullptr;
    int norm_size = 0;

    void *d_arena = nullptr;
    size_t arena_bytes = 0;

    void Free();
};

struct CosmosPinnedWeights {
    CosmosTopology top;

    // Edges and the final gain: FP16, one arena.
    gemv::DenseWeight embed;  // [vocab, hidden]
    gemv::DenseWeight head;   // [vocab, hidden] — UNTIED from embed
    __half *d_final_norm = nullptr;
    int final_norm_size = 0;
    void *d_arena_globals = nullptr;
    size_t arena_globals_bytes = 0;

    std::vector<CosmosLayerWeights> layers;

    std::uint64_t resident_bytes = 0;

    void Free();
};

// Loads `<output_root>/pinned/global.arrow` and every `layer_<N>.arrow` into
// device memory on `stream`. Returns false and fills `*error` (when non-null) on
// any failure, including a geometry mismatch against the frozen passport and a
// missing projection (a layer with no `qkv` record is not a partial model, it is
// a broken artifact).
bool LoadCosmosPinnedWeights(const std::string &output_root,
                             CosmosPinnedWeights &pw, cudaStream_t stream,
                             std::string *error);

} // namespace cosmos
} // namespace lsxcommon

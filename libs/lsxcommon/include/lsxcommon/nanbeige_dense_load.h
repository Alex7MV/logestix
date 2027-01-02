#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/nanbeige_dense_constants.h"

namespace lsxcommon {
namespace nanbeige {

// One physical decoder layer. All seven projections are stored as the
// int8-w8a16 pair (I8 codes + one F32 scale per output row) on this profile.
struct NanbeigeLayerWeights {
    bool loaded = false;

    __half *d_input_norm = nullptr;
    __half *d_post_norm = nullptr;
    int norm_size = 0;

    gemv::DenseWeight q;
    gemv::DenseWeight k;
    gemv::DenseWeight v;
    gemv::DenseWeight o;
    gemv::DenseWeight gate;
    gemv::DenseWeight up;
    gemv::DenseWeight down;

    void *d_arena_norm = nullptr;
    size_t arena_norm_bytes = 0;
    void *d_arena_planes = nullptr;
    size_t arena_planes_bytes = 0;

    void Free();
};

struct NanbeigePinnedWeights {
    NanbeigeTopology top;

    // Untied BF16 edges uploaded as FP16 (gather + head projection).
    __half *d_embed_f16 = nullptr;
    __half *d_head_f16 = nullptr;
    int embed_rows = 0, embed_cols = 0;
    int head_rows = 0, head_cols = 0;
    __half *d_final_norm = nullptr;
    int final_norm_size = 0;
    void *d_arena_globals = nullptr;
    size_t arena_globals_bytes = 0;

    std::vector<NanbeigeLayerWeights> layers;
    std::uint64_t resident_bytes = 0;

    void Free();
};

// Loads the converted model from output_root (root with pinned/ + index) into
// device memory on `stream`. Returns false and fills `*error` (when non-null)
// on any missing plane, missing int8 scale companion, or shape mismatch.
bool LoadNanbeigePinnedWeights(const std::string &output_root,
                               NanbeigePinnedWeights &pw, cudaStream_t stream,
                               std::string *error = nullptr);

} // namespace nanbeige
} // namespace lsxcommon

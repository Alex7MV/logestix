#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "lsxcommon/granite_dense_switch_constants.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_inference_nvfp4.h"

namespace lsxcommon {
namespace granite_switch {

// One adapter's LoRA pair for one projection. A is [rank, in], B is [out, rank].
// B is stored pre-scaled by alpha/rank at composition time, so no runtime
// scaling is applied.
struct GraniteSwitchLora {
    __half *d_A = nullptr;
    __half *d_B = nullptr;
    int rank = 0;
    int in = 0;
    int out = 0;
};

struct GraniteSwitchProjection {
    lsx_nvfp4::LsxNvfp4Weight base;
    // Second NVFP4 plane carrying `w - dequant(base)`; decoded as one more GEMV
    // with acc=true after the base. Left null on a 4-bit-only (legacy) tree, so
    // the decode skips the accumulate pass and old artifacts keep loading.
    lsx_nvfp4::LsxNvfp4Weight res;
    // The SAME projection in a stored (non-NVFP4) encoding: the `int8-w8a16`
    // profile's int8 codes plus one f32 scale per output row. Null on an nvfp4
    // tree, so `valid()` is how the decode knows which encoding it has — a tree
    // holds exactly one of the two.
    gemv::DenseWeight dense;
    // [adapter][slice]; a slice is one fused output region (qkv has 3,
    // gate_up has 2, o/down have 1). rank 0 means "adapter does not target
    // this slice".
    std::vector<std::vector<GraniteSwitchLora>> lora;
};

struct GraniteSwitchLayerWeights {
    bool loaded = false;
    __half *d_input_norm = nullptr;
    __half *d_post_norm = nullptr;
    int norm_size = 0;

    GraniteSwitchProjection qkv;      // [Q|K|V] fused
    GraniteSwitchProjection o;
    GraniteSwitchProjection gate_up;  // [gate|up] fused
    GraniteSwitchProjection down;

    void *d_arena = nullptr;
    size_t arena_bytes = 0;
    // Separate arena for the stored (int8/bf16) planes: RunUploadJobs allocates
    // one per call, and two planes cannot share a single owner without the second
    // Free() releasing the first.
    void *d_arena_dense = nullptr;
    size_t arena_bytes_dense = 0;

    void Free();
};

struct GraniteSwitchPinnedWeights {
    GraniteSwitchTopology top;
    lsx_nvfp4::LsxNvfp4Weight embed; // tied embedding matrix (nvfp4 tree)
    lsx_nvfp4::LsxNvfp4Weight head;  // non-owning view of embed, scale / logits
    // The tied pair as a BF16 dense table, which is what an `int8-w8a16` tree
    // holds: the gather and the logits projection then read the same resident
    // plane, so no FP16 copy of the 100k x 4096 vocabulary is ever made.
    gemv::DenseWeight embed_dense;
    gemv::DenseWeight head_dense;    // non-owning view of embed_dense
    void *d_arena_dense = nullptr;
    size_t arena_bytes_dense = 0;
    __half *d_final_norm = nullptr;
    int final_norm_size = 0;
    std::vector<GraniteSwitchLayerWeights> layers;
    std::uint64_t resident_bytes = 0;

    void Free();
};

// Loads the converted model from output_root (either <root>/logestix/pinned or
// <root>/pinned) into device memory on `stream`.
bool LoadGraniteSwitchPinnedWeights(const std::string &output_root,
                                    GraniteSwitchPinnedWeights &pw,
                                    cudaStream_t stream);

} // namespace granite_switch
} // namespace lsxcommon

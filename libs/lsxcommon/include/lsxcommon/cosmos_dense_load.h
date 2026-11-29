#pragma once

// Device-resident weights of the Cosmos3-Edge text tower.
//
// TWO encodings are loadable, one per codec profile, and both are built from the
// SAME artifact layout:
//
//   * `bf16`  — the layer projections arrive as raw BF16 planes in
//               `layer_<N>.arrow` and are widened to FP16 at upload
//               (`fastload::CvtKind::kBf16ToHalf`, exact for every finite BF16
//               value inside FP16's range).
//   * `nvfp4` — the layer projections arrive as 4-bit nibbles + per-16 E4M3
//               scales in `layer_<N>_nvfp4.arrow`, and the raw batch keeps only
//               the two RMSNorm gains. sm_120 executes FP4 in hardware; sm_87
//               does not, which is why the profile exists for one card and not
//               the other.
//
// The EDGES (`embed_tokens`, the untied `lm_head`) and every gain are FP16 in
// BOTH profiles: the vocabulary gather reads an FP16 plane, so a quantized edge
// would leave the loader with nothing to gather from (and would put 4-bit error
// on the one plane whose output IS the answer).
//
// Everything lives in ONE device arena per record batch (globals, then one per
// layer): RunUploadJobs allocates an arena per call, so grouping the uploads is
// what makes the freeing in Free() a single cudaFree per batch. NVFP4 planes are
// allocated individually by UploadNvfp4Weight, so each one has its own Free().

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "lsxcommon/cosmos_dense_constants.h"
#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_inference_nvfp4.h"

namespace lsxcommon {
namespace cosmos {

// Per-decoder-layer device weights. `qkv` is the fused [q|k|v] record the
// converter wrote: rows [QSize | KvSize | KvSize], so one GEMV produces all
// three projections and the kernel slices the result.
//
// One encoding per projection is populated: `*_nv` on an `nvfp4` tree, the
// dense handle on a `bf16` tree. Both are handed to RunWeightGemm, which picks
// the NVFP4 plane when it is present, so the forward pass has no branch.
struct CosmosLayerWeights {
    bool loaded = false;

    gemv::DenseWeight qkv;   // [QSize + 2*KvSize, hidden]
    gemv::DenseWeight o;     // [hidden, QSize]
    gemv::DenseWeight up;    // [intermediate, hidden]
    gemv::DenseWeight down;  // [hidden, intermediate]

    lsx_nvfp4::LsxNvfp4Weight qkv_nv;
    lsx_nvfp4::LsxNvfp4Weight o_nv;
    lsx_nvfp4::LsxNvfp4Weight up_nv;
    lsx_nvfp4::LsxNvfp4Weight down_nv;

    // Second NVFP4 plane: the residual `w - dequant(base)`, decoded as one more
    // GEMV with acc=true (~8 effective bits for 2x the projection bytes). Null on
    // a 4-bit-only tree, and the decode then skips the accumulate pass — so an
    // artifact written before the plane existed keeps loading, and a tree that
    // hides its planes cannot silently run at 4 bits.
    lsx_nvfp4::LsxNvfp4Weight qkv_res;
    lsx_nvfp4::LsxNvfp4Weight o_res;
    lsx_nvfp4::LsxNvfp4Weight up_res;
    lsx_nvfp4::LsxNvfp4Weight down_res;

    // Third plane of a residual STACK: the residual of what base+res leaves. Same
    // codec, same schema, `.res2` suffix. Also optional, and also null on a tree
    // that stops at one plane.
    lsx_nvfp4::LsxNvfp4Weight qkv_res2;
    lsx_nvfp4::LsxNvfp4Weight o_res2;
    lsx_nvfp4::LsxNvfp4Weight up_res2;
    lsx_nvfp4::LsxNvfp4Weight down_res2;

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

// Loads `<output_root>/pinned/global.arrow`, every `layer_<N>.arrow` and — when
// the tree is the `nvfp4` profile — every `layer_<N>_nvfp4.arrow`, into device
// memory on `stream`. Returns false and fills `*error` (when non-null) on any
// failure, including a geometry mismatch against the frozen passport and a
// missing projection (a layer with no `qkv` record in either encoding is not a
// partial model, it is a broken artifact).
bool LoadCosmosPinnedWeights(const std::string &output_root,
                             CosmosPinnedWeights &pw, cudaStream_t stream,
                             std::string *error);

} // namespace cosmos
} // namespace lsxcommon

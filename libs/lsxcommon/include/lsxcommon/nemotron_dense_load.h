#pragma once

// Nemotron-3.5-Decision-8B pinned-weight loader (Model Ingestion Protocol
// stage 3). Uploads the FP16 edges (embed_tokens, untied lm_head), the final
// norm, the per-layer RMSNorm gains and the seven NVFP4 projections per layer
// from the converted artifact tree.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "lsxcommon/lsx_gemv.h"
#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/nemotron_dense_constants.h"

namespace lsxcommon {
namespace nemotron_decision {

struct NemotronDecisionLayerWeights {
    bool loaded = false;

    // RMSNorm gain vectors (raw BF16 -> FP16).
    __half *d_input_norm = nullptr;
    __half *d_post_norm = nullptr;
    int norm_size = 0;
    void *d_arena = nullptr;
    size_t arena_bytes = 0;

    // NVFP4 projections (`nvfp4` profile).
    lsx_nvfp4::LsxNvfp4Weight q;
    lsx_nvfp4::LsxNvfp4Weight k;
    lsx_nvfp4::LsxNvfp4Weight v;
    lsx_nvfp4::LsxNvfp4Weight o;
    lsx_nvfp4::LsxNvfp4Weight gate;
    lsx_nvfp4::LsxNvfp4Weight up;
    lsx_nvfp4::LsxNvfp4Weight down;

    // Optional second NVFP4 plane per projection: the residual
    // w - dequant(base). Uploaded from `<name>.res` when present; left null on
    // a legacy 4-bit-only tree, where the forward skips the accumulate pass.
    lsx_nvfp4::LsxNvfp4Weight q_res;
    lsx_nvfp4::LsxNvfp4Weight k_res;
    lsx_nvfp4::LsxNvfp4Weight v_res;
    lsx_nvfp4::LsxNvfp4Weight o_res;
    lsx_nvfp4::LsxNvfp4Weight gate_res;
    lsx_nvfp4::LsxNvfp4Weight up_res;
    lsx_nvfp4::LsxNvfp4Weight down_res;

    // Stored projections (`int8-w8a16` profile): I8 codes plus one F32 row
    // scale per output row, uploaded together into `d_arena_dense`. Absent on
    // an NVFP4 tree (valid() == false).
    gemv::DenseWeight q_dense;
    gemv::DenseWeight k_dense;
    gemv::DenseWeight v_dense;
    gemv::DenseWeight o_dense;
    gemv::DenseWeight gate_dense;
    gemv::DenseWeight up_dense;
    gemv::DenseWeight down_dense;
    void *d_arena_dense = nullptr;
    size_t arena_bytes_dense = 0;

    void Free();
};

struct NemotronDecisionPinnedWeights {
    NemotronDecisionTopology top;

    // FP16 edges: embed_tokens [vocab][hidden] and untied lm_head
    // [vocab][hidden].
    __half *d_embed_f16 = nullptr;
    __half *d_head_f16 = nullptr;
    int embed_rows = 0, embed_cols = 0;
    int head_rows = 0, head_cols = 0;
    __half *d_final_norm = nullptr;
    int final_norm_size = 0;

    std::vector<NemotronDecisionLayerWeights> layers;
    std::uint64_t resident_bytes = 0;

    void Free();
};

// Loads all weights from the artifact directory `output_root` (which holds
// pinned/) into device memory on `stream`. Returns false on failure and fills
// `error` when non-null.
bool LoadNemotronDecisionPinnedWeights(
    const std::string &output_root, NemotronDecisionPinnedWeights &pw,
    cudaStream_t stream, std::string *error = nullptr);

} // namespace nemotron_decision
} // namespace lsxcommon

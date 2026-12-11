#pragma once

// Device-side ZAYA weights and loader. No absl containers: this header is
// reachable from the CUDA inference TU.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/lsx_inference_nvfp4.h"
#include "lsxcommon/zaya_moe_convert.h"

namespace lsxcommon {
namespace zaya {

struct ZayaExpertWeights {
    lsx_nvfp4::LsxNvfp4Weight gate;  // [intermediate, hidden]
    lsx_nvfp4::LsxNvfp4Weight down;  // [hidden, intermediate]
    lsx_nvfp4::LsxNvfp4Weight up;    // [intermediate, hidden]
    // Second NVFP4 plane (w - dequant(base)); null for a legacy base-only tree.
    lsx_nvfp4::LsxNvfp4Weight gate_res;
    lsx_nvfp4::LsxNvfp4Weight down_res;
    lsx_nvfp4::LsxNvfp4Weight up_res;

    void Free()
    {
        gate.Free();
        down.Free();
        up.Free();
        gate_res.Free();
        down_res.Free();
        up_res.Free();
    }
};

struct ZayaLayerWeights {
    const __nv_bfloat16 *input_norm = nullptr;
    const __nv_bfloat16 *post_attention_norm = nullptr;

    const __nv_bfloat16 *q_proj = nullptr;
    const __nv_bfloat16 *k_proj = nullptr;
    const __nv_bfloat16 *v_current = nullptr;
    const __nv_bfloat16 *v_delayed = nullptr;
    const __nv_bfloat16 *o_proj = nullptr;
    const __nv_bfloat16 *conv_depthwise_w = nullptr;
    const __nv_bfloat16 *conv_depthwise_b = nullptr;
    const __nv_bfloat16 *conv_grouped_w = nullptr;
    const __nv_bfloat16 *conv_grouped_b = nullptr;
    const __nv_bfloat16 *qk_temp = nullptr;

    const __nv_bfloat16 *post_attn_residual_scale = nullptr;
    const __nv_bfloat16 *post_attn_residual_bias = nullptr;
    const __nv_bfloat16 *post_attn_hidden_scale = nullptr;
    const __nv_bfloat16 *post_attn_hidden_bias = nullptr;
    const __nv_bfloat16 *post_mlp_residual_scale = nullptr;
    const __nv_bfloat16 *post_mlp_residual_bias = nullptr;
    const __nv_bfloat16 *post_mlp_hidden_scale = nullptr;
    const __nv_bfloat16 *post_mlp_hidden_bias = nullptr;

    const __nv_bfloat16 *router_down_w = nullptr;
    const __nv_bfloat16 *router_down_b = nullptr;
    const __nv_bfloat16 *router_state_scale = nullptr;  // layer 0: null by design
    const __nv_bfloat16 *router_norm_w = nullptr;
    const __nv_bfloat16 *router_fc1_w = nullptr;
    const __nv_bfloat16 *router_fc1_b = nullptr;
    const __nv_bfloat16 *router_fc2_w = nullptr;
    const __nv_bfloat16 *router_fc2_b = nullptr;
    const __nv_bfloat16 *router_out_w = nullptr;
    const float *router_balancing = nullptr;

    std::vector<ZayaExpertWeights> experts;
    const lsx_nvfp4::LsxExpertPtrRow *d_gate_rows = nullptr;
    const lsx_nvfp4::LsxExpertPtrRow *d_up_rows = nullptr;
    const lsx_nvfp4::LsxExpertPtrRow *d_down_rows = nullptr;
    const lsx_nvfp4::LsxExpertPtrRow *d_gate_res_rows = nullptr;
    const lsx_nvfp4::LsxExpertPtrRow *d_up_res_rows = nullptr;
    const lsx_nvfp4::LsxExpertPtrRow *d_down_res_rows = nullptr;
};

struct ZayaPinnedWeights {
    ZayaTopology top;

    const __nv_bfloat16 *embed = nullptr;  // tied LM head
    const __nv_bfloat16 *final_norm = nullptr;
    const __nv_bfloat16 *input_scale = nullptr;
    const __nv_bfloat16 *input_bias = nullptr;

    std::vector<ZayaLayerWeights> layers;

    // One allocation per raw tensor/table; freed in Free() so error paths
    // cannot leak part of a layer.
    std::vector<void *> owned_raw;
    std::vector<void *> owned_tables;
    std::uint64_t resident_bytes = 0;

    void Free();
};

bool LoadZayaWeights(const std::string &model_path, ZayaPinnedWeights &pw,
                     cudaStream_t stream, std::string &error);

} // namespace zaya
} // namespace lsxcommon

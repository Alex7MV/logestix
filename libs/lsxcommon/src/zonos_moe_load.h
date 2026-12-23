#pragma once

// ZONOS3-Small artifact loader (host-only). Reads the standard Arrow
// profile layout and uploads the text-path weights.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "lsxcommon/expert_device_cache.h"
#include "lsxcommon/lsx_inference_load.h"
#include "lsxcommon/lsx_moe_inference.h"
#include "lsxcommon/zonos_moe_constants.h"
#include "lsxcommon/zonos_moe_convert.h"

namespace lsxcommon::zonos {

struct ZonosLayerWeights {
    bool is_gdn = false;
    bool is_moe = false;
    attn::LayerWeights attn;
    lsx_nvfp4::LsxNvfp4Weight latent_down;
    lsx_nvfp4::LsxNvfp4Weight router;
    lsx_nvfp4::LsxNvfp4Weight latent_up;
    float *d_router_bias = nullptr;
    // FP32 copies of the AttnRes gains (the neutral attention path uses the
    // FP16 copies in `attn`).
    float *d_attn_res_attn_norm = nullptr;
    float *d_attn_res_ffn_norm = nullptr;

    void Free();
};

struct ZonosWeights {
    ZonosConfig cfg;
    std::vector<ZonosLayerWeights> layers;

    __nv_bfloat16 *d_emb_audio0 = nullptr;
    __nv_bfloat16 *d_emb_audio1 = nullptr;
    __nv_bfloat16 *d_emb_text = nullptr;
    __nv_bfloat16 *d_head_audio = nullptr;
    __nv_bfloat16 *d_head_text = nullptr;
    float *d_queries = nullptr;
    float *d_out_norm = nullptr;

    moe::MoEExpertStore experts;
    gpu::ExpertDeviceCache expert_cache;
    int expert_slots = 0;

    std::uint64_t resident_bytes = 0;

    void Free();
};

// Parses model.index.json into the runtime geometry. `allow_synthetic` is the
// ModelInitConfig::synthetic flag; a synthetic artifact may only load when the
// caller opted in.
ZonosConfig ParseZonosIndex(const std::string &model_path,
                            bool allow_synthetic, std::string &error);

bool LoadZonosMoeWeights(const std::string &model_path, bool allow_synthetic,
                         ZonosWeights &out, std::string &error);

} // namespace lsxcommon::zonos

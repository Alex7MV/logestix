#ifndef LSXCOMMON_GIGACHAT_MOE_EXPERT_CACHE_H
#define LSXCOMMON_GIGACHAT_MOE_EXPERT_CACHE_H

// GigaChat3.5 routed-expert host store + device slot LRU cache.
//
// 9472 routed experts (37 MoE layers x 256) are the VRAM bill of this model
// (~208 GiB NVFP4). The dense backbone stays resident and experts stream
// through a device slot LRU sized from free VRAM (Nemotron pattern).
//
// Layout: one slot is pack [gate|up|down] then scales [gate|up|down]; every
// section is 256-byte aligned. GigaChat experts are gated 3-projection MLPs,
// so the shared ExpertSchema carries gate=w1, up=w3, down=w2.
//
// Host-only LRU bookkeeping (no CUDA API) so the policy is unit-testable; the
// store/cache struct is an aggregate safe to include from NVCC .cu TUs.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

#include <cuda_runtime.h>

#include "lsxcommon/cpu_moe_hybrid.h"
#include "lsxcommon/expert_device_cache.h"
#include "lsxcommon/expert_store.h"
#include "lsxcommon/gpu_perf.h"
#include "lsxcommon/lifecycle_strategy.h"
#include "lsxcommon/resource_governor.h"

namespace lsxcommon::gigachat {

// 15-member aggregate in ExpertStore::DecodeEntry() order. gate -> w1,
// up -> w3, down -> w2.
struct GcExpertEntry {
    const uint8_t *host_w1 = nullptr;           // gate packed
    const uint8_t *host_w2 = nullptr;           // down packed
    const uint8_t *host_w3 = nullptr;           // up packed
    const uint8_t *host_w1_scales = nullptr;    // gate scales
    const uint8_t *host_w2_scales = nullptr;    // down scales
    const uint8_t *host_w3_scales = nullptr;    // up scales
    float w1_global_scale = 1.0f;
    float w2_global_scale = 1.0f;
    float w3_global_scale = 1.0f;
    int64_t w1_bytes = 0;
    int64_t w2_bytes = 0;
    int64_t w3_bytes = 0;
    int64_t w1_scales_bytes = 0;
    int64_t w2_scales_bytes = 0;
    int64_t w3_scales_bytes = 0;
};

using GcExpertStore = gpu::expert_store::ExpertStore<GcExpertEntry>;

inline constexpr int64_t kGcExpertSlotAlign = 256;

struct GcExpertSlotLayout {
    int64_t gate_pack_off = 0;
    int64_t up_pack_off = 0;
    int64_t down_pack_off = 0;
    int64_t pack_stride = 0;
    int64_t gate_scale_off = 0;
    int64_t up_scale_off = 0;
    int64_t down_scale_off = 0;
    int64_t scale_stride = 0;
    bool ok = false;
};

inline GcExpertSlotLayout PlanGcExpertSlot(int64_t gate_pack,
                                           int64_t gate_scale,
                                           int64_t up_pack, int64_t up_scale,
                                           int64_t down_pack,
                                           int64_t down_scale)
{
    GcExpertSlotLayout l;
    if (gate_pack <= 0 || gate_scale <= 0 || up_pack <= 0 || up_scale <= 0 ||
        down_pack <= 0 || down_scale <= 0)
        return l;
    auto aln = [](int64_t v) {
        return (v + kGcExpertSlotAlign - 1) / kGcExpertSlotAlign *
               kGcExpertSlotAlign;
    };
    l.gate_pack_off = 0;
    l.up_pack_off = aln(gate_pack);
    l.down_pack_off = l.up_pack_off + aln(up_pack);
    l.pack_stride = l.down_pack_off + aln(down_pack);
    l.gate_scale_off = 0;
    l.up_scale_off = aln(gate_scale);
    l.down_scale_off = l.up_scale_off + aln(up_scale);
    l.scale_stride = l.down_scale_off + aln(down_scale);
    l.ok = true;
    return l;
}

inline int64_t GcExpertCachePerExpertBytes(const GcExpertSlotLayout &l)
{
    return l.ok ? l.pack_stride + l.scale_stride : 0;
}

struct GcExpertView {
    const uint8_t *gate_packed = nullptr;
    const uint8_t *gate_scales = nullptr;
    const uint8_t *up_packed = nullptr;
    const uint8_t *up_scales = nullptr;
    const uint8_t *down_packed = nullptr;
    const uint8_t *down_scales = nullptr;
    float gate_global_scale = 1.0f;
    float up_global_scale = 1.0f;
    float down_global_scale = 1.0f;
};

inline GcExpertView GcExpertSlotPointers(const gpu::ExpertDeviceCache &cache,
                                         int slot, const GcExpertSlotLayout &l)
{
    GcExpertView v;
    if (!l.ok || !cache.d_pack || !cache.d_scale || slot < 0 ||
        slot >= cache.slots)
        return v;
    const int64_t pack_base = static_cast<int64_t>(slot) * cache.pack_stride;
    const int64_t scale_base = static_cast<int64_t>(slot) * cache.scale_stride;
    v.gate_packed = cache.d_pack + pack_base + l.gate_pack_off;
    v.up_packed = cache.d_pack + pack_base + l.up_pack_off;
    v.down_packed = cache.d_pack + pack_base + l.down_pack_off;
    v.gate_scales = cache.d_scale + scale_base + l.gate_scale_off;
    v.up_scales = cache.d_scale + scale_base + l.up_scale_off;
    v.down_scales = cache.d_scale + scale_base + l.down_scale_off;
    return v;
}

struct GcExpertCache {
    GcExpertStore store;
    gpu::ExpertDeviceCache device;
    GcExpertSlotLayout layout;
    int64_t per_expert_bytes = 0;
    int total_experts = 0;
    int experts_per_layer = 0;
    int moe_layers = 0;
    std::vector<int> moe_index_of_layer;  // [num_layers], -1 for non-MoE
    std::uint64_t cache_bytes = 0;
};

// VRAM reserved for session state (KV + GDN recurrent/conv state + logits).
// The 10 MLA layers at the 4096-token pipeline capacity cost ~3.1 GiB, so the
// expert-cache auto-sizer must leave more than that free.
inline constexpr std::size_t kGcExpertCacheVramReserveBytes = 4ull << 30;

inline int GcExpertCacheSlots(std::size_t free_bytes,
                              std::size_t per_expert_bytes, int total_experts,
                              int topk, const char *env_value)
{
    if (total_experts <= 0) return 0;
    if (env_value != nullptr && env_value[0] != '\0')
    {
        const int v = std::atoi(env_value);
        if (v > 0) return std::min(v, total_experts);
    }
    const int floor = std::min(std::max(topk, 1), total_experts);
    if (per_expert_bytes == 0) return total_experts;
    const int by_budget = lifecycle::ExpertCacheSlots(
        free_bytes, per_expert_bytes, total_experts,
        perf::CurrentKnobs().expert_slots_pct, kGcExpertCacheVramReserveBytes);
    return std::max(floor, by_budget);
}

// ── Device surface (src/gigachat_moe_expert_cache.cpp) ─────────────────────
void LoadGcExpertStore(const std::string &model_path, int num_layers,
                       int first_moe_layer, int experts_per_layer,
                       GcExpertStore &store,
                       bool auto_host_experts = true);

GcExpertSlotLayout PlanGcExpertSlotFromStore(const GcExpertStore &store);

// Full cache bring-up: mmaps the routed-expert store under
// <model_path>/logestix/experts, plans the device slot layout, allocates
// `slots` device slots and warms them. `moe_index_of_layer` maps every model
// layer to its dense MoE index (-1 for the leading dense layers).
// `slots_override <= 0` auto-sizes from free VRAM (env
// LSX_GIGACHAT_EXPERT_CACHE_SLOTS), never below top-k. Returns false and fills
// `error` on any failure. `auto_host_experts` is the model's measured policy;
// explicit LSX_CPU_MOE=all-cpu still takes the host path.
bool InitGigaChatExpertCache(const std::string &model_path, int num_layers,
                             int first_k_dense, int experts_per_layer,
                             int topk, int slots_override, cudaStream_t stream,
                             GcExpertCache &cache, std::string &error,
                             bool auto_host_experts = true);

bool AllocateGcExpertCache(GcExpertCache &cache, int slots, std::string &error);

void FreeGcExpertCache(GcExpertCache &cache);

cudaError_t PrewarmGcExpertCache(GcExpertCache &cache, cudaStream_t stream,
                                 std::string &error);

cudaError_t StageGcExpert(GcExpertCache &cache, int layer, int eid,
                          cudaStream_t stream, std::string &error,
                          int *slot_out = nullptr, bool *missed_out = nullptr,
                          int *evicted_slot_out = nullptr);

GcExpertView ResolveGcExpertView(GcExpertCache &cache, int layer, int eid,
                                 cudaStream_t stream, std::string &error);

cudaError_t ResolveGcExperts(GcExpertCache &cache, int layer, const int *top_ids,
                             int k, cudaStream_t stream, GcExpertView *out,
                             std::string &error);

// ── Hybrid backend adapter (design §5.7) ──────────────────────────────────
//
// Turns one (layer, expert) of this family's store into the neutral Placement the
// CPU/GPU seam consumes. Host-only: no CUDA call, no staging — a device-resident
// expert is reported through the cache's own h_slot_of, so "on_device" and "what
// the GPU will actually read" cannot drift apart.
//
// `rows`/`cols` are the layer's gate/up geometry and `down_rows` the down
// projection's output width, supplied by the caller because the store entry does
// not carry shapes. Returns false (leaving `out` untouched) for an invalid id or
// a non-MoE layer, which is how a hash-style -1 never reaches an index.
bool GcBuildPlacement(const GcExpertCache &cache, int layer, int id,
                      cpu::moe::Placement *out, int rows = 0, int cols = 0,
                      int down_rows = 0);

// Advisory warm of the routed-expert tree, for the hybrid path (design §5.4).
//
// The GPU path pins; the host path cannot (361 GB of locked memory would starve
// the page cache it reads from). What it needs instead is the tree resident
// BEFORE the first token, or a cold start pays an NVMe read of the whole set.
// This walks the layer directories in order and issues
// posix_fadvise(POSIX_FADV_WILLNEED) — advisory, non-blocking, never a pin.
//
// `budget_bytes` bounds the advice (<= 0: no bound). Returns the bytes advised
// and the milliseconds spent, both for the load log; never fails.
struct GcWarmResult {
    int64_t advised_bytes = 0;
    double ms = 0.0;
    int layers = 0;
};
GcWarmResult WarmGcExpertStore(const GcExpertStore &store, int64_t budget_bytes);

} // namespace lsxcommon::gigachat

#endif // LSXCOMMON_GIGACHAT_MOE_EXPERT_CACHE_H

// Nemotron-3-Ultra routed-expert cache — the engine is the shared
// nemotron_shared template (nemotron_moe_expert_cache_impl.h, dedup phase 7:
// the lightning copy was identical modulo names and log strings). Public API
// stays; the bodies are explicit instantiations of the shared engine.
#include "lsxcommon/nemotron_moe_ultra_expert_cache.h"

#include "nemotron_moe_expert_cache_impl.h"

#include "lsxcommon/log.h"

#include <cuda_runtime.h>

namespace lsxcommon::nemotron_ultra {

namespace {
struct PerExpertBytes {
    int64_t operator()(const UltraExpertSlotLayout &l) const
    {
        return UltraExpertPerExpertBytes(l);
    }
};
struct PlanSlot {
    UltraExpertSlotLayout operator()(int64_t up_pack, int64_t up_scale,
                                  int64_t down_pack, int64_t down_scale) const
    {
        return PlanUltraExpertSlot(up_pack, up_scale, down_pack, down_scale);
    }
};
struct SlotPointers {
    UltraExpertView operator()(const gpu::ExpertDeviceCache &c, int slot,
                            const UltraExpertSlotLayout &l) const
    {
        return UltraExpertSlotPointers(c, slot, l);
    }
};
using Strings = nemotron_shared::UltraStrings;
} // namespace

void LoadUltraExpertStore(const std::string &model_path, int num_layers,
                       int experts_per_layer, UltraExpertStore &store)
{
    nemotron_shared::LoadExpertStore<UltraExpertStore, Strings>(
        model_path, num_layers, experts_per_layer, store);
}

UltraExpertSlotLayout PlanUltraExpertSlotFromStore(const UltraExpertStore &store)
{
    return nemotron_shared::PlanExpertSlotFromStore<UltraExpertStore,
                                                    UltraExpertSlotLayout,
                                                    PlanSlot>(store);
}

bool AllocateUltraExpertCache(UltraExpertCache &cache, int slots, std::string &error)
{
    return nemotron_shared::AllocateExpertCache<UltraExpertCache, Strings,
                                                PerExpertBytes>(cache, slots,
                                                                error);
}

void FreeUltraExpertCache(UltraExpertCache &cache)
{
    gpu::FreeExpertCacheCommon(cache);
}

cudaError_t PrewarmUltraExpertCache(UltraExpertCache &cache, cudaStream_t stream,
                                 std::string &error)
{
    return nemotron_shared::PrewarmExpertCache<UltraExpertCache, Strings>(
        cache, stream, error);
}

cudaError_t StageUltraExpert(UltraExpertCache &cache, int layer, int eid,
                          cudaStream_t stream, std::string &error,
                          int *slot_out, bool *missed_out,
                          int *evicted_slot_out)
{
    return nemotron_shared::StageExpert<UltraExpertCache, Strings>(
        cache, layer, eid, stream, error, slot_out, missed_out,
        evicted_slot_out);
}

UltraExpertView ResolveUltraExpertView(UltraExpertCache &cache, int layer, int eid,
                                 cudaStream_t stream, std::string &error)
{
    return nemotron_shared::ResolveExpertView<UltraExpertCache, Strings,
                                              UltraExpertView, SlotPointers>(
        cache, layer, eid, stream, error);
}

cudaError_t ResolveUltraExperts(UltraExpertCache &cache, int layer, const int *top_ids,
                             int k, cudaStream_t stream, UltraExpertView *out,
                             std::string &error)
{
    return nemotron_shared::ResolveExperts<UltraExpertCache, Strings,
                                           UltraExpertView, SlotPointers>(
        cache, layer, top_ids, k, stream, out, error);
}

bool UltraBuildPlacement(const UltraExpertCache &cache, int layer, int id,
                         cpu::moe::Placement *out, int latent, int inter)
{
    if (out == nullptr) return false;
    if (id < 0 || id >= cache.experts_per_layer) return false;
    if (layer < 0 ||
        layer >= static_cast<int>(cache.moe_index_of_layer.size()))
        return false;

    // The cache indexes by MoE ordinal, the store by physical layer: a dense
    // (mamba/attention) layer has no routed expert and must be refused rather
    // than mapped onto some other layer's bytes.
    const int moe_idx = cache.moe_index_of_layer[static_cast<std::size_t>(layer)];
    if (moe_idx < 0) return false;

    const std::size_t store_flat =
        static_cast<std::size_t>(layer) *
            static_cast<std::size_t>(cache.experts_per_layer) +
        static_cast<std::size_t>(id);
    if (store_flat >= cache.store.entries.size()) return false;
    const UltraExpertEntry &e = cache.store.entries[store_flat];
    // Up and down are the whole expert for this family; no w1.
    if (e.host_w2 == nullptr || e.host_w3 == nullptr) return false;
    if (e.host_w2_scales == nullptr || e.host_w3_scales == nullptr) return false;

    out->id = id;
    // Left empty on purpose: a gate plane here would read a zero-length span.
    out->view.gate = {};
    out->view.up = {e.host_w3, e.host_w3_scales, e.w3_global_scale, inter, latent};
    out->view.down = {e.host_w2, e.host_w2_scales, e.w2_global_scale, latent, inter};
    out->view.bytes = e.w2_bytes + e.w3_bytes + e.w2_scales_bytes +
                      e.w3_scales_bytes;

    // Device residency from the cache's own map, never from a guess: an expert
    // the GPU holds is computed there, everything else where its bytes live.
    out->on_device = false;
    out->device_slot = -1;
    if (cache.device.h_slot_of != nullptr) {
        const std::size_t flat_moe =
            static_cast<std::size_t>(moe_idx) *
                static_cast<std::size_t>(cache.experts_per_layer) +
            static_cast<std::size_t>(id);
        if (flat_moe < static_cast<std::size_t>(cache.total_experts)) {
            const std::int32_t slot = cache.device.h_slot_of[flat_moe];
            if (slot >= 0) {
                out->on_device = true;
                out->device_slot = static_cast<int>(slot);
                const UltraExpertView dv =
                    UltraExpertSlotPointers(cache.device, slot, cache.layout);
                out->device.up_packed = dv.up_packed;
                out->device.up_scales = dv.up_scales;
                out->device.down_packed = dv.down_packed;
                out->device.down_scales = dv.down_scales;
                out->device.up_global_scale = e.w3_global_scale;
                out->device.down_global_scale = e.w2_global_scale;
            }
        }
    }
    // Resolved and the bytes are there: usable. The COEFFICIENT still belongs to
    // the caller — this adapter never sees the router's weight.
    out->valid = true;
    return true;
}

} // namespace lsxcommon::nemotron_ultra

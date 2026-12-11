#include "lsxcommon/gigachat_moe_expert_cache.h"

#include "lsxcommon/exec_dispatch.h"
#include "lsxcommon/hybrid_policy.h"
#include "lsxcommon/log.h"

#include <cuda_runtime.h>

#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <absl/strings/str_format.h>
#include <chrono>

#include <cstdlib>

namespace lsxcommon::gigachat {

void LoadGcExpertStore(const std::string &model_path, int num_layers,
                       int first_moe_layer, int experts_per_layer,
                       GcExpertStore &store, bool auto_host_experts)
{
    store.log_prefix = "[gigachat_load] ";
    store.mmap_fail_verb = "gigachat expert mmap fail ";
    store.num_layers = num_layers;
    store.experts_per_layer = experts_per_layer;
    store.first_moe_layer = first_moe_layer;
    // 9472 files fit under the 65536 mmap cap: the store stays fully resident
    // and a slot miss is a pure H2D copy.
    store.Load(model_path, /*fallback=*/true);

    // Lock the routed-expert payloads into host memory (Gemma/GLM/DeepSeek/Kimi
    // convention; LSX_EXPERT_PIN=0 opts out). Without pinning the mmap data is
    // faulted lazily, so the first prefill on a cold page cache reads the
    // store from disk and inflates TTFT from ~2 s (warm) to ~35 s (cold) for a
    // 6-token prompt. Pinning moves that read to Load and leaves the per-token
    // slot miss a true H2D copy.
    //
    // The HYBRID path pins NOTHING, and that is a decision, not an omission
    // (design §5.4): when the CPU computes most of the routed set it READS that
    // same memory every token, so locking 361 GB starves the page cache the host
    // side runs on — and it is what makes this model's load take 74-227 s. With
    // the host backend active the store is served warm (see WarmGcExpertStore
    // below) and the GPU's few staged experts read pageable memory.
    const char *mode_env = std::getenv("LSX_CPU_MOE");
    const auto mode = lsxcommon::hybrid::ParseMode(mode_env);
    const bool host_side_active = lsxcommon::hybrid::ShouldUseHostExpertPath(
        mode, auto_host_experts,
        lsxcommon::exec::ActiveExecPlan().cpu_avx512_expert_gemv);
    const char *pin_env = std::getenv("LSX_EXPERT_PIN");
    const bool pin_requested = pin_env == nullptr || pin_env[0] != '0';
    if (pin_requested && !host_side_active)
        store.PinChunked<GcExpertStore::PinLayout::kStream>();

    if (host_side_active)
        lsxcommon::log::info(
            "[gigachat_load] expert store NOT pinned: the host backend reads it "
            "through the page cache (design §5.4)");
    else if (!auto_host_experts && mode == lsxcommon::hybrid::Mode::kAuto)
        lsxcommon::log::info(
            "[gigachat_load] automatic placement stays on the device for this "
            "model; the host backend is slower on the measured protocol");
}

GcExpertSlotLayout PlanGcExpertSlotFromStore(const GcExpertStore &store)
{
    int64_t gp = 0, gs = 0, up = 0, us = 0, dp = 0, ds = 0;
    for (const auto &e : store.entries)
    {
        if (!e.host_w1) continue;  // unparsed / missing
        gp = std::max(gp, e.w1_bytes);
        gs = std::max(gs, e.w1_scales_bytes);
        up = std::max(up, e.w3_bytes);
        us = std::max(us, e.w3_scales_bytes);
        dp = std::max(dp, e.w2_bytes);
        ds = std::max(ds, e.w2_scales_bytes);
    }
    return PlanGcExpertSlot(gp, gs, up, us, dp, ds);
}

bool InitGigaChatExpertCache(const std::string &model_path, int num_layers,
                             int first_k_dense, int experts_per_layer,
                             int topk, int slots_override, cudaStream_t stream,
                             GcExpertCache &cache, std::string &error,
                             bool auto_host_experts)
{
    if (num_layers <= 0 || experts_per_layer <= 0)
    {
        error = "gigachat expert cache: invalid layer/expert geometry";
        return false;
    }
    cache.experts_per_layer = experts_per_layer;
    cache.moe_layers = num_layers > first_k_dense
                           ? num_layers - first_k_dense
                           : 0;
    cache.total_experts = num_layers * experts_per_layer;
    cache.moe_index_of_layer.assign(static_cast<std::size_t>(num_layers), -1);
    for (int l = first_k_dense; l < num_layers; ++l)
        cache.moe_index_of_layer[static_cast<std::size_t>(l)] =
            l - first_k_dense;

    LoadGcExpertStore(model_path, num_layers, first_k_dense, experts_per_layer,
                      cache.store, auto_host_experts);
    // Warm before anything is resolved: the host backend reads this tree every
    // token, and a cold start would pay an NVMe read of the whole set inside the
    // first token. Advisory only; bounded by LSX_CPU_MOE_WARM_GB when set.
    {
        const char *warm_env = std::getenv("LSX_CPU_MOE_WARM_GB");
        int64_t budget = -1;
        if (warm_env != nullptr && warm_env[0] != '\0')
            budget = static_cast<int64_t>(std::atoll(warm_env)) << 30;
        (void)WarmGcExpertStore(cache.store, budget);
    }
    if (cache.store.entries.empty())
    {
        error = "gigachat expert store is empty";
        return false;
    }
    cache.layout = PlanGcExpertSlotFromStore(cache.store);
    if (!cache.layout.ok)
    {
        error = "gigachat expert slot layout planning failed";
        return false;
    }
    int slots = slots_override;
    if (slots <= 0)
    {
        const int64_t per = GcExpertCachePerExpertBytes(cache.layout);
        std::size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        slots = GcExpertCacheSlots(free_b, static_cast<std::size_t>(per),
                                   cache.total_experts, topk,
                                   std::getenv("LSX_GIGACHAT_EXPERT_CACHE_SLOTS"));
    }
    if (!AllocateGcExpertCache(cache, slots, error)) return false;
    const cudaError_t ce = PrewarmGcExpertCache(cache, stream, error);
    if (ce != cudaSuccess)
    {
        if (error.empty()) error = "gigachat expert cache prewarm failed";
        FreeGcExpertCache(cache);
        return false;
    }
    return true;
}

bool AllocateGcExpertCache(GcExpertCache &cache, int slots, std::string &error)
{
    if (!cache.layout.ok || slots <= 0 || cache.experts_per_layer <= 0 ||
        cache.store.num_layers <= 0 || cache.store.experts_per_layer <= 0)
    {
        error = "gigachat expert cache: store/layout not prepared";
        return false;
    }
    if (cache.total_experts <= 0)
        cache.total_experts =
            cache.store.num_layers * cache.store.experts_per_layer;
    cache.per_expert_bytes = GcExpertCachePerExpertBytes(cache.layout);

    gpu::ExpertDeviceCache c{};
    c.slots = slots;
    c.total_experts = cache.total_experts;
    c.pack_stride = cache.layout.pack_stride;
    c.scale_stride = cache.layout.scale_stride;
    const std::size_t bytes = c.DeviceBytes();
    void *base = nullptr;
    if (cudaMalloc(&base, bytes) != cudaSuccess)
    {
        error = "gigachat expert device block alloc failed (";
        error += std::to_string(bytes >> 20);
        error += " MiB)";
        return false;
    }
    c.d_base = static_cast<uint8_t *>(base);
    c.d_pack = c.d_base;
    c.d_scale = c.d_base + static_cast<int64_t>(slots) * c.pack_stride;

    c.h_slot_of = new int32_t[static_cast<std::size_t>(c.total_experts)];
    c.h_slot_owner = new int32_t[static_cast<std::size_t>(slots)];
    c.h_lru = new int32_t[static_cast<std::size_t>(slots)];
    c.h_prev = new int32_t[static_cast<std::size_t>(slots)];
    c.h_next = new int32_t[static_cast<std::size_t>(slots)];
    c.h_free = new int32_t[static_cast<std::size_t>(slots)];
    for (int i = 0; i < c.total_experts; ++i) c.h_slot_of[i] = -1;
    for (int i = 0; i < slots; ++i)
    {
        c.h_slot_owner[i] = -1;
        c.h_lru[i] = i;
        c.h_free[i] = slots - 1 - i;  // pops 0 first (lowest free slot)
        c.h_prev[i] = -1;
        c.h_next[i] = -1;
    }
    c.h_free_top = slots;
    c.h_lru_front = -1;
    c.h_lru_back = -1;

    cache.device = c;
    cache.cache_bytes = bytes;
    return true;
}

void FreeGcExpertCache(GcExpertCache &cache)
{
    gpu::FreeExpertCacheCommon(cache);
}

cudaError_t PrewarmGcExpertCache(GcExpertCache &cache, cudaStream_t stream,
                                 std::string &error)
{
    if (cache.device.slots <= 0 || cache.store.num_layers <= 0)
        return cudaSuccess;
    int staged = 0;
    for (int layer = 0;
         layer < cache.store.num_layers && staged < cache.device.slots; ++layer)
    {
        if (!cache.moe_index_of_layer.empty())
        {
            if (layer >= static_cast<int>(cache.moe_index_of_layer.size()) ||
                cache.moe_index_of_layer[static_cast<std::size_t>(layer)] < 0)
                continue;
        }
        for (int eid = 0;
             eid < cache.experts_per_layer && staged < cache.device.slots;
             ++eid)
        {
            bool missed = false;
            const cudaError_t ce = StageGcExpert(cache, layer, eid, stream,
                                                 error, nullptr, &missed);
            if (ce != cudaSuccess) return ce;
            if (missed) ++staged;
        }
    }
    return cudaStreamSynchronize(stream);
}

cudaError_t StageGcExpert(GcExpertCache &cache, int layer, int eid,
                          cudaStream_t stream, std::string &error,
                          int *slot_out, bool *missed_out,
                          int *evicted_slot_out)
{
    if (missed_out) *missed_out = false;
    if (evicted_slot_out) *evicted_slot_out = -1;
    if (!cache.layout.ok || cache.device.slots <= 0 ||
        cache.device.d_pack == nullptr)
    {
        error = "gigachat expert cache not allocated";
        return cudaErrorInvalidValue;
    }
    if (layer < 0 || layer >= cache.store.num_layers || eid < 0 ||
        eid >= cache.experts_per_layer)
    {
        error = "gigachat expert out of range: layer " + std::to_string(layer) +
                " eid " + std::to_string(eid);
        return cudaErrorInvalidValue;
    }
    const int store_flat = layer * cache.store.experts_per_layer + eid;
    int moe_idx = layer;
    if (!cache.moe_index_of_layer.empty())
    {
        if (layer >= static_cast<int>(cache.moe_index_of_layer.size()))
        {
            error = "gigachat expert layer map too short";
            return cudaErrorInvalidValue;
        }
        moe_idx = cache.moe_index_of_layer[static_cast<std::size_t>(layer)];
        if (moe_idx < 0)
        {
            error = "gigachat expert requested on a non-MoE layer " +
                    std::to_string(layer);
            return cudaErrorInvalidValue;
        }
    }
    const int flat = moe_idx * cache.experts_per_layer + eid;
    int slot = cache.device.Lookup(flat);
    if (slot < 0)
    {
        int evicted = -1;
        slot = cache.device.Insert(flat, &evicted);
        if (missed_out) *missed_out = true;
        if (evicted_slot_out) *evicted_slot_out = evicted;

        const std::size_t idx = static_cast<std::size_t>(store_flat);
        if (idx >= cache.store.entries.size())
        {
            error = "gigachat expert store entry missing";
            return cudaErrorInvalidValue;
        }
        if (!cache.store.entries[idx].host_w1)
        {
            if (!cache.store.ParseFile(idx))
            {
                error = "gigachat expert host parse failed for layer " +
                        std::to_string(layer) + " eid " + std::to_string(eid);
                return cudaErrorInvalidValue;
            }
        }
        const GcExpertEntry &e = cache.store.entries[idx];
        if (!e.host_w1 || !e.host_w3 || !e.host_w2 || !e.host_w1_scales ||
            !e.host_w3_scales || !e.host_w2_scales)
        {
            error = "gigachat expert payload missing for layer " +
                    std::to_string(layer) + " eid " + std::to_string(eid);
            return cudaErrorInvalidValue;
        }
        uint8_t *dp = cache.device.d_pack +
                      static_cast<int64_t>(slot) * cache.device.pack_stride;
        uint8_t *ds = cache.device.d_scale +
                      static_cast<int64_t>(slot) * cache.device.scale_stride;
        auto stage = [&](const uint8_t *src, int64_t n, uint8_t *dst) {
            if (n <= 0) return cudaSuccess;
            return cudaMemcpyAsync(dst, src, static_cast<std::size_t>(n),
                                   cudaMemcpyHostToDevice, stream);
        };
        cudaError_t ce = stage(e.host_w1, e.w1_bytes, dp + cache.layout.gate_pack_off);
        if (ce == cudaSuccess)
            ce = stage(e.host_w3, e.w3_bytes, dp + cache.layout.up_pack_off);
        if (ce == cudaSuccess)
            ce = stage(e.host_w2, e.w2_bytes, dp + cache.layout.down_pack_off);
        if (ce == cudaSuccess)
            ce = stage(e.host_w1_scales, e.w1_scales_bytes,
                       ds + cache.layout.gate_scale_off);
        if (ce == cudaSuccess)
            ce = stage(e.host_w3_scales, e.w3_scales_bytes,
                       ds + cache.layout.up_scale_off);
        if (ce == cudaSuccess)
            ce = stage(e.host_w2_scales, e.w2_scales_bytes,
                       ds + cache.layout.down_scale_off);
        if (ce != cudaSuccess)
        {
            error = "gigachat expert H2D staging failed";
            return ce;
        }
    }
    if (slot_out) *slot_out = slot;
    return cudaSuccess;
}

GcExpertView ResolveGcExpertView(GcExpertCache &cache, int layer, int eid,
                                 cudaStream_t stream, std::string &error)
{
    int slot = -1;
    if (StageGcExpert(cache, layer, eid, stream, error, &slot) != cudaSuccess)
        return GcExpertView{};
    GcExpertView v = GcExpertSlotPointers(cache.device, slot, cache.layout);
    const std::size_t idx = static_cast<std::size_t>(
        layer * cache.store.experts_per_layer + eid);
    if (idx < cache.store.entries.size())
    {
        v.gate_global_scale = cache.store.entries[idx].w1_global_scale;
        v.up_global_scale = cache.store.entries[idx].w3_global_scale;
        v.down_global_scale = cache.store.entries[idx].w2_global_scale;
    }
    return v;
}

cudaError_t ResolveGcExperts(GcExpertCache &cache, int layer, const int *top_ids,
                             int k, cudaStream_t stream, GcExpertView *out,
                             std::string &error)
{
    if (k < 0 || (k > 0 && (top_ids == nullptr || out == nullptr)))
    {
        error = "gigachat expert resolve: null top-k input";
        return cudaErrorInvalidValue;
    }
    for (int i = 0; i < k; ++i)
    {
        out[i] = ResolveGcExpertView(cache, layer, top_ids[i], stream, error);
        if (out[i].gate_packed == nullptr || out[i].up_packed == nullptr ||
            out[i].down_packed == nullptr)
            return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}


// ── Hybrid backend adapter (design §5.7) ────────────────────────────────────
//
// Host-only and CUDA-free beyond the cache's own bookkeeping: the device-residency
// question is answered from `h_slot_of`, the same table StageGcExpert consults, so
// the seam's "on_device" and the GPU's actual read cannot disagree.
bool GcBuildPlacement(const GcExpertCache &cache, int layer, int id,
                      cpu::moe::Placement *out, int rows, int cols,
                      int down_rows)
{
    if (out == nullptr) return false;
    if (id < 0 || id >= cache.experts_per_layer) return false;
    if (layer < 0 || layer >= cache.store.num_layers) return false;

    // The cache indexes by MoE ordinal, the store by physical layer. Keep the two
    // straight: a dense layer has no routed expert and must be refused.
    int moe_idx = layer;
    if (!cache.moe_index_of_layer.empty()) {
        if (layer >= static_cast<int>(cache.moe_index_of_layer.size())) return false;
        moe_idx = cache.moe_index_of_layer[static_cast<std::size_t>(layer)];
        if (moe_idx < 0) return false;
    }

    const std::size_t store_flat = static_cast<std::size_t>(layer) *
                                       static_cast<std::size_t>(cache.experts_per_layer) +
                                   static_cast<std::size_t>(id);
    if (store_flat >= cache.store.entries.size()) return false;
    const GcExpertEntry &e = cache.store.entries[store_flat];
    if (e.host_w1 == nullptr || e.host_w3 == nullptr || e.host_w2 == nullptr)
        return false;   // not parsed / not resident in the host store

    out->id = id;
    // GigaChat's ExpertSchema mapping: gate = w1, up = w3, down = w2.
    out->view.gate = {e.host_w1, e.host_w1_scales, e.w1_global_scale, rows, cols};
    out->view.up = {e.host_w3, e.host_w3_scales, e.w3_global_scale, rows, cols};
    out->view.down = {e.host_w2, e.host_w2_scales, e.w2_global_scale, down_rows,
                      rows};
    out->view.bytes = e.w1_bytes + e.w2_bytes + e.w3_bytes + e.w1_scales_bytes +
                      e.w2_scales_bytes + e.w3_scales_bytes;

    // Device residency from the cache's own map.
    const std::size_t flat_moe = static_cast<std::size_t>(moe_idx) *
                                     static_cast<std::size_t>(cache.experts_per_layer) +
                                 static_cast<std::size_t>(id);
    out->on_device = false;
    out->device_slot = -1;
    if (cache.device.h_slot_of != nullptr &&
        flat_moe < static_cast<std::size_t>(cache.total_experts)) {
        const std::int32_t slot = cache.device.h_slot_of[flat_moe];
        if (slot >= 0) {
            out->on_device = true;
            out->device_slot = static_cast<int>(slot);
            const GcExpertView dv = GcExpertSlotPointers(cache.device, slot, cache.layout);
            out->device.gate_packed = dv.gate_packed;
            out->device.gate_scales = dv.gate_scales;
            out->device.up_packed = dv.up_packed;
            out->device.up_scales = dv.up_scales;
            out->device.down_packed = dv.down_packed;
            out->device.down_scales = dv.down_scales;
            out->device.gate_global_scale = e.w1_global_scale;
            out->device.up_global_scale = e.w3_global_scale;
            out->device.down_global_scale = e.w2_global_scale;
        }
    }
    // The id resolved and the bytes are there: the placement is usable. The
    // caller still owns the COEFFICIENT (the router's weight), which this
    // adapter never sees.
    out->valid = true;
    return true;
}


GcWarmResult WarmGcExpertStore(const GcExpertStore &store, int64_t budget_bytes)
{
    GcWarmResult r;
    const auto t0 = std::chrono::steady_clock::now();
#if defined(__unix__) || defined(__APPLE__)
    for (int layer = 0; layer < store.num_layers; ++layer)
    {
        if (layer < store.first_moe_layer) continue;
        ++r.layers;
        for (int e = 0; e < store.experts_per_layer; ++e)
        {
            const std::size_t idx = static_cast<std::size_t>(layer) *
                                        static_cast<std::size_t>(store.experts_per_layer) +
                                    static_cast<std::size_t>(e);
            if (idx >= store.paths.size() || store.paths[idx].empty()) continue;
            if (budget_bytes > 0 && r.advised_bytes >= budget_bytes) goto done;
            const int fd = ::open(store.paths[idx].c_str(), O_RDONLY);
            if (fd < 0) continue;
            struct stat st {};
            if (::fstat(fd, &st) == 0)
            {
                (void)::posix_fadvise(fd, 0, st.st_size, POSIX_FADV_WILLNEED);
                r.advised_bytes += static_cast<int64_t>(st.st_size);
            }
            ::close(fd);
        }
    }
done:;
#endif
    r.ms = std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0).count();
    lsxcommon::log::info(absl::StrFormat(
        "[gigachat_load] warm: advised %.1f GB over %d layers in %.0f ms%s",
        static_cast<double>(r.advised_bytes) / 1e9, r.layers, r.ms,
        budget_bytes > 0 && r.advised_bytes >= budget_bytes ? " (budget reached)"
                                                            : ""));
    return r;
}

} // namespace lsxcommon::gigachat
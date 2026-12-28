// Kimi MoE resident-expert device cache: pure host bookkeeping.
//
// Slot policy, LRU and per-batch residency decisions live here (no CUDA)
// so they are unit-testable without a device. The CUDA side — arena
// allocation, batched copy-stream upload, event fencing — is declared at
// the bottom and implemented in src/kimi_moe_expert_cache.cu.
//
// Residency policy: unified launch-strategy estimate
// lifecycle::ExpertCacheSlots (resource_governor.h) with an explicit
// LSX_KIMI_EXPERT_CACHE_SLOTS override; value 0 disables the cache and the
// generation loop falls back to the legacy per-call staging path.
//
// Bit-exactness: GEMV reads the SAME packed bytes from a cache slot that
// the legacy path copies into staging — identical weights, identical
// kernels. Spec: docs/superpowers/specs/2026-08-27-kimi-expert-cache-design.md
#pragma once

#include <cstddef>
#include <cstdlib>
#include <string>
#include <vector>

#include "lsxcommon/resource_governor.h"
#include "lsxcommon/gpu_perf.h"

#if defined(LOGESTIX_HAS_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace lsxcommon {
namespace kimi {
struct KimiExpertEntry;   // defined in kimi_moe_load.h
} // namespace kimi
namespace gpu {
namespace expert_store {
template <typename TEntry>
struct ExpertStore;
} // namespace expert_store
} // namespace gpu

using KimiExpertDb = gpu::expert_store::ExpertStore<kimi::KimiExpertEntry>;

template <typename TEntry>
struct ExpertStore;

namespace kimi {

inline constexpr int kKimiCacheBatch = 8;   // router top-k

// Shared-expert device arena slab layout: pack [w1|w3|w2], scales
// [s1|s3|s2], every section 256-byte aligned (same rounding the routed
// cache slots use). Pure host arithmetic, shared by the one-time upload and
// the inference-time view so the two can never disagree.
struct KimiSharedSlab {
    std::size_t p_w1 = 0, p_w3 = 0, p_w2 = 0;   // pack offsets in the slab
    std::size_t s_s1 = 0, s_s3 = 0, s_s2 = 0;   // scale offsets in the slab
    std::size_t pack_bytes = 0;                 // slab stride (pack)
    std::size_t scale_bytes = 0;                // slab stride (scales)
};

inline KimiSharedSlab KimiSharedSlabLayout(int64_t w1b, int64_t w3b, int64_t w2b,
                                           int64_t s1b, int64_t s3b, int64_t s2b)
{
    auto aln = [](int64_t v) {
        return static_cast<std::size_t>((v + 255) / 256 * 256);
    };
    KimiSharedSlab s;
    s.p_w1 = 0;
    s.p_w3 = aln(w1b);
    s.p_w2 = s.p_w3 + aln(w3b);
    s.pack_bytes = s.p_w2 + aln(w2b);
    s.s_s1 = 0;
    s.s_s3 = aln(s1b);
    s.s_s2 = s.s_s3 + aln(s3b);
    s.scale_bytes = s.s_s2 + aln(s2b);
    return s;
}

struct KimiMoeCacheBatch {
    int resident_slot[kKimiCacheBatch];  // device slot per batch idx, -1 = miss
    int missing_idx[kKimiCacheBatch];    // batch indices that need upload
    int missing_slot[kKimiCacheBatch];   // device slot per missing idx, -1 = none
    // Per batch idx: which missing entry's upload must complete before this
    // entry's weights are readable (-1 = no upload dependency: the expert was
    // already resident before this batch, so an earlier layer's compute
    // already gated it). This is what lets the routed loop overlap: a miss
    // waits only for ITS OWN upload, and a same-batch duplicate waits for
    // that same upload — instead of every entry waiting for a batch-wide
    // fence recorded after the last miss.
    int wait_miss_pos[kKimiCacheBatch];
    int missing_count = 0;
    bool invalid = false;                // out-of-range layer/id input
};

struct KimiMoeExpertCachePlan {
    int slots = 0;                  // device slots (0 = cache off)
    int total_experts = 0;          // num_layers * experts_per_layer
    std::vector<int> slot_of;       // flat expert -> slot, -1 = not resident
    std::vector<int> owner;         // slot -> flat expert, -1 = empty
    std::vector<unsigned long long> last_use;  // slot -> LRU step marker
    unsigned long long step = 0;

    // Optional LFU policy (K2.6 only; 0 = the family-wide LRU). Frequencies
    // persist across evictions and are halved every `lfu_aging` batch
    // decisions so the policy can follow a changing routing distribution.
    int lfu_aging = 0;
    int lfu_tick = 0;
    std::vector<int> freq;   // flat expert -> access count

    void Init(int slots_arg, int total_experts_arg)
    {
        slots = slots_arg > 0 ? slots_arg : 0;
        total_experts = total_experts_arg > 0 ? total_experts_arg : 0;
        slot_of.assign(static_cast<size_t>(total_experts), -1);
        owner.assign(static_cast<size_t>(slots), -1);
        last_use.assign(static_cast<size_t>(slots), 0);
        step = 0;
        lfu_tick = 0;
        if (lfu_aging > 0)
            freq.assign(static_cast<size_t>(total_experts), 0);
        else
            freq.clear();
    }

    bool Active() const { return slots > 0; }
};

// Slot count per the unified residency policy. env_value (may be nullptr or
// empty): explicit value wins and is clamped to total_experts; "0" disables.
// Reserve: Kimi's post-cache runtime allocations measured < 1 GiB (920-slot
// run with 0.7 GiB spare), so a 2 GiB guard replaces the 8 GiB model-neutral
// reserve — 4 GiB more VRAM under expert slots on a 32 GiB part.
inline constexpr std::size_t kKimiVramReserveBytes = 2ull << 30;

inline int KimiMoeExpertCacheSlots(std::size_t free_bytes,
                                   std::size_t per_expert_bytes,
                                   int total_experts, const char *env_value)
{
    if (total_experts <= 0) return 0;
    if (env_value != nullptr && env_value[0] != '\0') {
        const int v = std::atoi(env_value);
        if (v <= 0) return 0;   // explicit 0 = disable
        return v < total_experts ? v : total_experts;
    }
    return lifecycle::ExpertCacheSlots(free_bytes, per_expert_bytes,
                                       total_experts,
                                       lsxcommon::perf::CurrentKnobs()
                                           .expert_slots_pct,
                                       kKimiVramReserveBytes);
}

// One layer's top-k residency decision. Advances the LRU clock; assigns
// missing experts to slots (empty slot first, else LRU victim with
// last_use strictly below the current step; ties break on the lowest slot
// index). Same-batch residents are never evicted (their last_use equals
// the current step). Fixed arrays: zero allocations per call.
// Also fills wait_miss_pos[]: the upload dependency per batch entry (see
// KimiMoeCacheBatch) so the caller can pipeline uploads with compute.
inline KimiMoeCacheBatch KimiMoeResolveBatch(KimiMoeExpertCachePlan &plan,
                                             int layer, int experts_per_layer,
                                             const int *top_ids, int k)
{
    KimiMoeCacheBatch b;
    b.missing_count = 0;
    for (int i = 0; i < kKimiCacheBatch; ++i) {
        b.resident_slot[i] = -1;
        b.missing_idx[i] = -1;
        b.missing_slot[i] = -1;
        b.wait_miss_pos[i] = -1;
    }
    if (layer < 0 || k <= 0 || k > kKimiCacheBatch || top_ids == nullptr ||
        experts_per_layer <= 0) {
        b.invalid = true;
        return b;
    }
    for (int i = 0; i < k; ++i) {
        if (top_ids[i] < 0 || top_ids[i] >= experts_per_layer) {
            b.invalid = true;
            return b;
        }
    }
    if (!plan.Active()) {
        for (int i = 0; i < k; ++i) b.missing_idx[i] = i;
        b.missing_count = k;    // everything missing; no slots to assign
        return b;
    }

    const unsigned long long cur = ++plan.step;
    const bool lfu = plan.lfu_aging > 0;
    if (lfu) {
        if (static_cast<int>(plan.freq.size()) != plan.total_experts)
            plan.freq.assign(static_cast<size_t>(plan.total_experts), 0);
        ++plan.lfu_tick;
        if (plan.lfu_tick % plan.lfu_aging == 0) {
            for (int &f : plan.freq) f >>= 1;
        }
    }

    for (int i = 0; i < k; ++i) {
        const int flat = layer * experts_per_layer + top_ids[i];
        const size_t f = static_cast<size_t>(flat);
        int slot = plan.slot_of[f];
        if (slot >= 0) {
            if (lfu) ++plan.freq[f];
            plan.last_use[static_cast<size_t>(slot)] = cur;
            b.resident_slot[i] = slot;
            // Same expert earlier in THIS batch: its bytes arrive with that
            // entry's upload, so inherit its wait position. Otherwise the
            // expert was resident before the batch (wait -1).
            for (int j = 0; j < i; ++j) {
                if (layer * experts_per_layer + top_ids[j] == flat) {
                    b.wait_miss_pos[i] = b.wait_miss_pos[j];
                    break;
                }
            }
            continue;
        }
        // Victim: empty slot first, then the policy's choice among entries
        // not touched by this batch. LRU minimizes last_use; LFU minimizes
        // the persistent access count and breaks ties by last_use.
        if (lfu) ++plan.freq[f];
        int victim = -1;
        for (int s = 0; s < plan.slots; ++s) {
            const size_t si = static_cast<size_t>(s);
            if (plan.owner[si] == -1) { victim = s; break; }
            const unsigned long long lu = plan.last_use[si];
            if (lu >= cur) continue;
            if (victim < 0) {
                victim = s;
                continue;
            }
            if (lfu) {
                const int fs = plan.freq[static_cast<size_t>(plan.owner[si])];
                const int fv = plan.freq[static_cast<size_t>(
                    plan.owner[static_cast<size_t>(victim)])];
                if (fs < fv ||
                    (fs == fv &&
                     lu < plan.last_use[static_cast<size_t>(victim)]))
                    victim = s;
            } else if (lu <
                       plan.last_use[static_cast<size_t>(victim)]) {
                victim = s;
            }
        }
        if (victim < 0) {
            // No slot could be freed: report as missing without a slot
            // (caller's upload skips it; the expert stays streamed per-call
            // only if the caller treats -1 slots as fallback — for Kimi this
            // is impossible while Active(), so it is a hard error upstream).
            b.missing_idx[b.missing_count] = i;
            ++b.missing_count;
            continue;
        }
        const size_t vi = static_cast<size_t>(victim);
        if (plan.owner[vi] >= 0)
            plan.slot_of[static_cast<size_t>(plan.owner[vi])] = -1;
        plan.owner[vi] = flat;
        plan.slot_of[f] = victim;
        plan.last_use[vi] = cur;
        b.missing_idx[b.missing_count] = i;
        b.missing_slot[b.missing_count] = victim;
        b.wait_miss_pos[i] = b.missing_count;
        ++b.missing_count;
    }
    return b;
}

// ── CUDA-side surface (implemented in src/kimi_moe_expert_cache.cu) ──

#if defined(LOGESTIX_HAS_CUDA) || defined(__CUDACC__)

// Device-side slot pointers. Layout mirrors RunKimiExpertFfn staging:
// pack [w1|w3|w2], scale [s1|s3|s2], 256-aligned sections.
struct KimiMoeSlotView {
    const unsigned char *p_w1;
    const unsigned char *p_w3;
    const unsigned char *p_w2;
    const unsigned char *p_s1;
    const unsigned char *p_s3;
    const unsigned char *p_s2;
};

// CUDA arena: packed weights [w1|w3|w2] + scales [s1|s3|s2] per slot, a
// dedicated copy stream for batch uploads and the fence event recorded
// after each upload batch. Defined in the header so the inference TU can
// read the fence/stream members; owned exclusively by the .cu functions.
struct KimiMoeExpertDeviceCache {
    unsigned char *d_pack = nullptr;   // slots * pack_stride  [w1|w3|w2]
    unsigned char *d_scale = nullptr;  // slots * scale_stride [s1|s3|s2]
    size_t pack_stride = 0;
    size_t scale_stride = 0;
    int slots = 0;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ready = nullptr;       // recorded after each batch upload
    // Split-fence upload (r3): ready13 fires after the [w1|w3][s1|s3] spans
    // land, ready2 after [w2][s2] — the w2 GEMM waits only ready2 while the
    // w13 GEMM overlaps the down-projection upload.
    cudaEvent_t ready13 = nullptr;
    cudaEvent_t ready2 = nullptr;
    // Intra-layer pipeline (r4): one readiness event per missing entry of the
    // current batch, recorded on the copy stream once THAT expert's spans
    // have landed. The compute of batch entry k waits only on its own entry
    // (KimiMoeCacheBatch::wait_miss_pos), so the tail of the upload overlaps
    // the head of the expert compute. Without this, the whole routed FFN
    // waits for the last miss and the copy engine idles through every GEMM.
    cudaEvent_t ready_slot[kKimiCacheBatch] = {};
    // Per-slot last-read events, recorded on the compute stream after a slot's
    // weights have been consumed by its expert FFN. An upload that evicts a
    // slot waits on that slot's event: a per-victim dependency that replaces
    // the old batch-wide fence (which made the copy stream wait for ALL
    // already-enqueued compute, serializing upload against compute).
    cudaEvent_t *slot_read = nullptr;  // [slots]
};

// Host state owned by the model across turns.
struct KimiExpertCacheState {
    KimiMoeExpertCachePlan plan;                 // bookkeeping
    KimiMoeExpertDeviceCache *device = nullptr;  // CUDA arena (nullable)
    // Shared-expert device residency: one KimiSharedSlab per MoE layer,
    // uploaded once. The shared blob is a pageable mmap view; streaming it
    // per layer cost 84 ms/token of H2D at 18.8 GB/s ON THE COMPUTE STREAM
    // (pageable copies do not overlap and block the host), which no amount
    // of copy-stream pipelining can hide.
    uint8_t *d_shared_pack = nullptr;
    uint8_t *d_shared_scale = nullptr;
    std::size_t shared_pack_stride = 0;
    std::size_t shared_scale_stride = 0;
    int shared_layers = 0;
    // K2.6: the routed store is pinned in stream layout
    // [w1|w3|w2][s1|s3|s2], so a slot upload is two contiguous copies.
    bool stream_pinned_layout = false;
};

// Releases the shared-expert arena (idempotent).
void FreeKimiSharedExpertArena(KimiExpertCacheState &state);

cudaError_t AllocateKimiMoeExpertCache(KimiExpertDb &db,
                                       int slots,
                                       KimiMoeExpertDeviceCache *&out,
                                       std::string &err);
void FreeKimiMoeExpertDeviceCache(KimiMoeExpertDeviceCache *&cache);

// Uploads every missing expert of @p batch. missing_idx entries are BATCH
// indices (0..k-1) per KimiMoeResolveBatch; @p routed_ids supplies the
// expert id per batch index so entries are keyed by the routed id — NOT by
// the batch index (round-2 root cause of the slot-corruption symptom).
cudaError_t UploadKimiMoeExpertBatch(KimiExpertDb &db,
                                     const KimiExpertCacheState &state,
                                     const KimiMoeCacheBatch &batch, int layer,
                                     int experts_per_layer,
                                     const int *routed_ids);
KimiMoeSlotView KimiMoeSlotPointers(const KimiMoeExpertDeviceCache &cache,
                                    int slot, const KimiExpertEntry &entry);

// Marks @p slot's weights as consumed on @p compute_stream (records the
// slot's last-read event). A later upload that reuses the slot waits on it.
inline cudaError_t KimiMoeSlotMarkRead(const KimiMoeExpertDeviceCache &cache,
                                       int slot, cudaStream_t compute_stream)
{
    if (!cache.slot_read || slot < 0 || slot >= cache.slots)
        return cudaErrorInvalidValue;
    return cudaEventRecord(cache.slot_read[slot], compute_stream);
}

#endif  // LOGESTIX_HAS_CUDA || __CUDACC__

} // namespace kimi
} // namespace lsxcommon
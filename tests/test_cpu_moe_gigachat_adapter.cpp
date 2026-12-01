// cpu_moe_gigachat_adapter — the GigaChat4-708B wiring for the hybrid backend.
//
// What these pin, and why each matters on real weights:
//   * the adapter turns a GcExpertStore entry into a host ExpertView with the
//     SAME bytes the GPU path uses — a transposed plane or a swapped global scale
//     here would make every expert subtly wrong and SelfCheck would not say why;
//   * a gated GigaChat expert must carry its gate plane (the family is SwiGLU);
//   * the split must find the device-resident experts through the cache's own
//     h_slot_of, so "on_device" and "what the GPU will actually read" cannot
//     drift apart;
//   * a hash-style invalid id is refused, not indexed.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/gigachat_moe_expert_cache.h"
#include "lsxcommon/cpu_moe_hybrid.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using lsxcommon::gigachat::GcExpertCache;
using lsxcommon::gigachat::GcExpertEntry;
using lsxcommon::gigachat::GcExpertSlotLayout;

// Builds a cache whose store entries point at caller-owned bytes and whose device
// bookkeeping marks a given set of flat indices resident.
struct FakeCache {
    std::vector<std::uint8_t> payload;
    GcExpertCache cache;

    // `resident_flat` are flat indices (moe_idx * experts_per_layer + eid) the
    // fake device cache holds.
    FakeCache(int moe_layers, int experts_per_layer,
              const std::vector<int> &resident_flat)
    {
        payload.resize(64, 0x5A);
        cache.experts_per_layer = experts_per_layer;
        cache.moe_layers = moe_layers;
        const int total = moe_layers * experts_per_layer;
        cache.total_experts = total;
        cache.store.num_layers = moe_layers;
        cache.store.experts_per_layer = experts_per_layer;
        cache.store.first_moe_layer = 0;
        cache.store.entries.assign(static_cast<std::size_t>(total), GcExpertEntry{});
        cache.store.paths.assign(static_cast<std::size_t>(total), std::string());
        cache.moe_index_of_layer.resize(static_cast<std::size_t>(moe_layers));
        for (int l = 0; l < moe_layers; ++l)
            cache.moe_index_of_layer[static_cast<std::size_t>(l)] = l;

        for (int i = 0; i < total; ++i) {
            GcExpertEntry &e = cache.store.entries[static_cast<std::size_t>(i)];
            // Distinct byte counts so a swap is observable.
            e.host_w1 = payload.data() + 0;
            e.host_w3 = payload.data() + 8;
            e.host_w2 = payload.data() + 16;
            e.host_w1_scales = payload.data() + 24;
            e.host_w3_scales = payload.data() + 28;
            e.host_w2_scales = payload.data() + 32;
            e.w1_bytes = 8;
            e.w3_bytes = 8;
            e.w2_bytes = 8;
            e.w1_scales_bytes = 4;
            e.w3_scales_bytes = 4;
            e.w2_scales_bytes = 4;
            e.w1_global_scale = 1.5f;
            e.w3_global_scale = 2.5f;
            e.w2_global_scale = 3.5f;
        }

        cache.layout = GcExpertSlotLayout{};
        cache.layout.ok = true;
        cache.device.slots = static_cast<int>(resident_flat.size()) + 1;
        cache.device.total_experts = total;
        cache.device.h_slot_of = new std::int32_t[static_cast<std::size_t>(total)];
        for (int i = 0; i < total; ++i) cache.device.h_slot_of[i] = -1;
        for (std::size_t s = 0; s < resident_flat.size(); ++s)
            cache.device.h_slot_of[resident_flat[s]] = static_cast<std::int32_t>(s);
    }

    ~FakeCache() { delete[] cache.device.h_slot_of; }
    FakeCache(const FakeCache &) = delete;
    FakeCache &operator=(const FakeCache &) = delete;
};

} // namespace

TEST_CASE("gigachat adapter: a store entry becomes a host ExpertView")
{
    FakeCache fc(/*moe_layers=*/2, /*experts_per_layer=*/4, {});
    lsxcommon::cpu::moe::Placement pl;
    const int layer = 1, id = 2;
    REQUIRE(lsxcommon::gigachat::GcBuildPlacement(fc.cache, layer, id, &pl));
    REQUIRE(pl.valid);
    REQUIRE_FALSE(pl.on_device);   // nothing resident in this fake

    // GigaChat stores gate=w1, up=w3, down=w2 and the adapter must not swap them.
    REQUIRE(pl.view.gate.packed == fc.payload.data() + 0);
    REQUIRE(pl.view.up.packed == fc.payload.data() + 8);
    REQUIRE(pl.view.down.packed == fc.payload.data() + 16);
    REQUIRE(pl.view.gate.scales == fc.payload.data() + 24);
    REQUIRE(pl.view.up.scales == fc.payload.data() + 28);
    REQUIRE(pl.view.down.scales == fc.payload.data() + 32);
    REQUIRE(pl.view.gate.global_scale == 1.5f);
    REQUIRE(pl.view.up.global_scale == 2.5f);
    REQUIRE(pl.view.down.global_scale == 3.5f);
    // The bytes are the sum of the six planes, for the budget arithmetic.
    REQUIRE(pl.view.bytes == 8 + 8 + 8 + 4 + 4 + 4);
    // A real GigaChat expert has no INTERMEDIATE dimension here (the fake did not
    // fill rows/cols), so Valid() is false — the adapter reports geometry from
    // the layout, and the caller supplies the layer's shape.
}

TEST_CASE("gigachat adapter: geometry comes from the caller's layer shape")
{
    FakeCache fc(1, 4, {});
    lsxcommon::cpu::moe::Placement pl;
    REQUIRE(lsxcommon::gigachat::GcBuildPlacement(fc.cache, 0, 0, &pl, /*rows=*/16,
                                                 /*cols=*/32, /*down_rows=*/32));
    REQUIRE(pl.view.gate.rows == 16);
    REQUIRE(pl.view.gate.cols == 32);
    REQUIRE(pl.view.up.rows == 16);
    REQUIRE(pl.view.down.rows == 32);
    REQUIRE(pl.view.down.cols == 16);
    REQUIRE(pl.view.Valid());     // gated expert with a real gate plane
}

TEST_CASE("gigachat adapter: a device-resident expert reports its slot")
{
    // Flat index for layer 1, expert 2 of 4 per layer = 1*4 + 2 = 6.
    FakeCache fc(2, 4, {6});
    lsxcommon::cpu::moe::Placement pl;
    REQUIRE(lsxcommon::gigachat::GcBuildPlacement(fc.cache, 1, 2, &pl, 16, 32, 32));
    REQUIRE(pl.on_device);
    REQUIRE(pl.device_slot == 0);
}

TEST_CASE("gigachat adapter: an out-of-range id is refused")
{
    FakeCache fc(1, 4, {});
    lsxcommon::cpu::moe::Placement pl;
    REQUIRE_FALSE(lsxcommon::gigachat::GcBuildPlacement(fc.cache, 0, -1, &pl));
    REQUIRE_FALSE(lsxcommon::gigachat::GcBuildPlacement(fc.cache, 0, 4, &pl));
    REQUIRE_FALSE(lsxcommon::gigachat::GcBuildPlacement(fc.cache, 5, 0, &pl));
}

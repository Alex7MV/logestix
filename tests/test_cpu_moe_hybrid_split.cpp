// cpu_moe_split — the placement policy: which expert goes where, for one layer.
//
// What these pin:
//   * an invalid id is DROPPED, never indexed. Hash-router layers and degenerate
//     routers emit -1, and indexing a -1 into a store is an out-of-bounds read;
//   * a coefficient travels with its expert, in router order — the GPU batch is
//     fed a compacted list and must be able to pair each coefficient with the
//     expert it weights;
//   * all three hit regimes (0 %, 50 %, 100 %) behave;
//   * an over-budget layer falls back to the pre-hybrid behaviour (everything on
//     the GPU) and SAYS SO, rather than computing a partial answer.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/cpu_moe_hybrid.h"

#include <cstdint>
#include <vector>

namespace {

using lsxcommon::cpu::moe::ExpertView;
using lsxcommon::cpu::moe::Placement;
using lsxcommon::cpu::moe::PlanSplit;

// A minimal valid view with a known byte count, so the budget arithmetic is
// observable without allocating real expert planes.
struct Storage {
    std::vector<std::uint8_t> packed;
    std::vector<std::uint8_t> scales;
};

ExpertView MakeViewSmall(Storage &s, std::int64_t bytes)
{
    s.packed.assign(16, 0x37);
    s.scales.assign(2, 0x38);
    ExpertView v;
    v.up.packed = s.packed.data();
    v.up.scales = s.scales.data();
    v.up.global_scale = 1.0f / 256.0f;
    v.up.rows = 4;
    v.up.cols = 16;
    v.down = v.up;
    v.bytes = bytes;
    return v;
}

} // namespace

TEST_CASE("split: invalid ids are dropped, not indexed")
{
    Storage s0, s1;
    Placement p[4];
    p[0].id = 3;
    p[0].valid = true;
    p[0].on_device = true;
    p[0].device_slot = 11;
    p[1].id = -1;                 // hash-layer "no expert", or a degenerate router
    p[1].valid = false;
    p[2].id = 999;                // out of range for this layer
    p[2].valid = false;
    p[3].id = 7;
    p[3].valid = true;
    p[3].view = MakeViewSmall(s0, 1000);

    bool refused = false;
    const auto plan = PlanSplit(p, 4, -1, &refused);
    REQUIRE_FALSE(refused);
    REQUIRE(plan.dropped == 2);
    REQUIRE(plan.gpu_k == std::vector<int>{0});
    REQUIRE(plan.cpu_k == std::vector<int>{3});
    REQUIRE(plan.gpu_coeff == std::vector<float>{0.0f});   // p[0].coeff
    (void)s1;
}

TEST_CASE("split: coefficients travel with their expert, in router order")
{
    Storage s0, s1;
    Placement p[4];
    for (int i = 0; i < 4; ++i) {
        p[i].id = i;
        p[i].coeff = 0.1f * static_cast<float>(i + 1);   // 0.1 0.2 0.3 0.4
        p[i].valid = true;
    }
    p[0].on_device = true;
    p[0].device_slot = 2;
    p[1].view = MakeViewSmall(s0, 10);
    p[2].on_device = true;
    p[2].device_slot = 5;
    p[3].view = MakeViewSmall(s1, 20);

    bool refused = false;
    const auto plan = PlanSplit(p, 4, -1, &refused);
    REQUIRE_FALSE(refused);
    REQUIRE(plan.gpu_k == std::vector<int>{0, 2});
    REQUIRE(plan.cpu_k == std::vector<int>{1, 3});
    // The GPU batch consumes a compacted coefficient list, so the two must line
    // up index for index with gpu_k.
    REQUIRE(plan.gpu_coeff.size() == plan.gpu_k.size());
    REQUIRE(plan.gpu_coeff[0] == 0.1f);
    REQUIRE(plan.gpu_coeff[1] == 0.3f);
    REQUIRE(plan.cpu_bytes == 30);
}

TEST_CASE("split: 0%, 50% and 100% device hit rates")
{
    for (int hit = 0; hit <= 4; hit += 2) {
        Storage s[4];
        Placement p[4];
        for (int i = 0; i < 4; ++i) {
            p[i].id = i;
            p[i].coeff = 0.25f;
            p[i].valid = true;
            if (i < hit) {
                p[i].on_device = true;
                p[i].device_slot = i;
            } else {
                p[i].view = MakeViewSmall(s[i], 100);
            }
        }
        bool refused = false;
        const auto plan = PlanSplit(p, 4, -1, &refused);
        INFO("hit=" << hit);
        REQUIRE_FALSE(refused);
        REQUIRE(plan.gpu_k.size() == static_cast<std::size_t>(hit));
        REQUIRE(plan.cpu_k.size() == static_cast<std::size_t>(4 - hit));
        REQUIRE(plan.cpu_bytes == 100LL * (4 - hit));
        REQUIRE(plan.dropped == 0);
    }
}

TEST_CASE("split: an over-budget layer falls back to all-GPU and says so")
{
    // A tree larger than RAM, or a small box: the CPU side would have to read
    // more than it may, so the layer takes the pre-hybrid path entirely. What
    // must NOT happen is a partial answer (some experts on the CPU, the rest
    // silently dropped) — that would be a wrong model, not a slow one.
    Storage s[3];
    Placement p[3];
    for (int i = 0; i < 3; ++i) {
        p[i].id = i;
        p[i].coeff = 0.1f;
        p[i].valid = true;
        p[i].view = MakeViewSmall(s[i], 40LL << 20);   // 40 MiB each
    }
    bool refused = false;
    const auto plan = PlanSplit(p, 3, 64LL << 20, &refused);   // 120 MiB vs 64 MiB
    REQUIRE(refused);
    REQUIRE(plan.cpu_k.empty());
    REQUIRE(plan.gpu_k.size() == 3);
    REQUIRE(plan.dropped == 0);
}

TEST_CASE("split: a negative budget never refuses")
{
    Storage s[2];
    Placement p[2];
    for (int i = 0; i < 2; ++i) {
        p[i].id = i;
        p[i].valid = true;
        p[i].view = MakeViewSmall(s[i], 1LL << 40);
    }
    bool refused = false;
    const auto plan = PlanSplit(p, 2, -1, &refused);
    REQUIRE_FALSE(refused);
    REQUIRE(plan.cpu_k.size() == 2);
    REQUIRE(plan.gpu_k.empty());
}

TEST_CASE("split: a cold expert with no view stays on the GPU")
{
    // It cannot be computed host-side without bytes, so pushing it to the CPU
    // list would produce a zero contribution — a silently wrong expert.
    Storage s0;
    Placement p[2];
    p[0].id = 0;
    p[0].valid = true;
    p[0].view = MakeViewSmall(s0, 100);      // cold but resolvable
    p[1].id = 1;
    p[1].valid = true;                       // cold AND unresolvable
    bool refused = false;
    const auto plan = PlanSplit(p, 2, -1, &refused);
    REQUIRE_FALSE(refused);
    REQUIRE(plan.cpu_k == std::vector<int>{0});
    REQUIRE(plan.gpu_k == std::vector<int>{1});
}

TEST_CASE("split: Clear keeps capacity and empties the plan")
{
    Storage s0;
    Placement p[1];
    p[0].id = 0;
    p[0].valid = true;
    p[0].view = MakeViewSmall(s0, 5);
    bool refused = false;
    auto plan = PlanSplit(p, 1, -1, &refused);
    REQUIRE(plan.cpu_k.size() == 1);
    plan.Clear();
    REQUIRE(plan.cpu_k.empty());
    REQUIRE(plan.gpu_k.empty());
    REQUIRE(plan.gpu_coeff.empty());
    REQUIRE(plan.cpu_bytes == 0);
    REQUIRE(plan.dropped == 0);
}

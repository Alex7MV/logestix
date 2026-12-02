#include <catch2/catch_test_macros.hpp>

#include <lsxcommon/qwen_dense_arena.h>

using namespace lsxcommon::qwen;

namespace {

// Qwen3.5-9B's own geometry, from the checkpoint's config.json (Stage 0 of the
// ingestion): 4096 hidden, 16 heads of 256, 4 KV heads, 12288 intermediate,
// 248320 vocab, 32 linear value heads of 128, conv dim = 2*16*128 + 32*128.
DenseArenaGeometry NineB()
{
    DenseArenaGeometry g;
    g.hidden = 4096;
    g.intermediate = 12288;
    g.num_heads = 16;
    g.head_dim = 256;
    g.num_kv_heads = 4;
    g.nv_heads = 32;
    g.vocab = 248320;
    g.value_dim = 32 * 128;
    g.conv_dim = 2 * 16 * 128 + 32 * 128;
    g.rotary_dim = 64;   // 0.25 * head_dim
    g.rows = 1;          // incremental decode: one token per step
    return g;
}

} // namespace

// The arena must not carry a scratch copy of a weight that is already resident.
//
// Measured on a Jetson Orin NX 16 GB (sm_87) 2026-12-02: the decode arena asked
// for two `V*H` FP16 buffers — `d_embed_h` and `d_head_h` — i.e. 2.03 GiB each,
// while BOTH tensors were already on the device as BF16 planes read by the same
// pipeline (`pw.embed_bf16` / `pw.head_bf16`). Qwen3.5-9B `int8-w8a16` has
// 10.24 GiB of weights, the board allocates 10.55 GiB, so those 4.07 GiB of
// duplicates were the difference between running and `out of memory`.
//
// The head buffer was not merely expensive, it was DEAD: the logits projection
// consumes `pw.head_bf16` directly (`RunWeightGemm(..., pw.head, pw.head_bf16,
// ...)`), so `d_head_h` was written once and never read.
TEST_CASE("arena plans no scratch copy for a resident head weight")
{
    const auto g = NineB();
    const DenseArenaPlan plan = PlanDenseArena(g, /*embed_reads_resident=*/true,
                                               /*head_reads_resident=*/true);
    CHECK(plan.head_scratch_bytes == 0);
    CHECK(plan.embed_scratch_bytes == 0);
    // The V*H term is what the fix removes; the rest of the arena (activations,
    // logits, ids) is untouched and must not have been zeroed along with it.
    CHECK(plan.half_bytes > 0);
    CHECK(plan.half_bytes <
          static_cast<size_t>(g.vocab) * static_cast<size_t>(g.hidden) *
              sizeof(uint16_t));
}

TEST_CASE("arena still plans a scratch copy when the weight is not resident")
{
    const auto g = NineB();
    // An NVFP4 tree keeps the weights packed, so the gather/logits path does need
    // a widened copy — the plan must not have "optimised" that case away.
    const DenseArenaPlan plan = PlanDenseArena(g, /*embed_reads_resident=*/false,
                                               /*head_reads_resident=*/false);
    CHECK(plan.head_scratch_bytes ==
          static_cast<size_t>(g.vocab) * static_cast<size_t>(g.hidden) *
              sizeof(uint16_t));
    CHECK(plan.embed_scratch_bytes == plan.head_scratch_bytes);
}

TEST_CASE("a 9B int8 tree's arena leaves room for its weights on sm_87")
{
    // The property that decides whether the profile runs on the board at all:
    // resident weights + arena must fit the allocatable pool. 10.55 GiB is the
    // measured cudaMalloc ceiling on a 15 W Orin NX 16 GB (nothing else resident).
    constexpr size_t kAllocatable = size_t{10797} << 20;  // 10.55 GiB, MiB units
    constexpr size_t kResidentWeights = size_t{10485} << 20;  // 10.24 GiB
    const auto g = NineB();

    const DenseArenaPlan plan = PlanDenseArena(g, true, true);
    const size_t need = kResidentWeights + plan.half_bytes + plan.float_bytes;
    INFO("weights " << (kResidentWeights >> 20) << " MiB + arena "
                    << ((plan.half_bytes + plan.float_bytes) >> 20) << " MiB = "
                    << (need >> 20) << " MiB against " << (kAllocatable >> 20)
                    << " MiB allocatable");
    CHECK(need < kAllocatable);

    // ... and the PRE-FIX shape did not, which is what makes the assertion above
    // a statement about this defect rather than a tautology.
    const DenseArenaPlan old = PlanDenseArena(g, false, false);
    CHECK(kResidentWeights + old.half_bytes + old.float_bytes > kAllocatable);
}

TEST_CASE("arena rows follow the decode shape, not the context length")
{
    auto g = NineB();
    const DenseArenaPlan one_row = PlanDenseArena(g, true, true);
    g.rows = 2048;
    const DenseArenaPlan full = PlanDenseArena(g, true, true);
    INFO("1-row arena " << one_row.total_bytes() << " B, 2048-row "
                        << full.total_bytes() << " B");
    // The one-row arena is what an incremental session needs; the 2048-row one is
    // the full-recompute path and is legitimately larger (it holds every row's
    // logits). Both must be finite and ordered, so a caller cannot silently get
    // the wrong shape.
    CHECK(one_row.total_bytes() > 0);
    CHECK(full.total_bytes() > one_row.total_bytes());
    // ... and the difference IS the logits and activation rows, so a
    // "rows" mix-up is visible rather than absorbed.
    CHECK(full.total_bytes() - one_row.total_bytes() >=
          2047ull * static_cast<size_t>(NineB().vocab) * sizeof(uint16_t));
}

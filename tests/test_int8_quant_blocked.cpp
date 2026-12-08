// The converter-side INT8 quantisation entry points, from a HOST translation
// unit: the whole-tensor one and the row-blocked one.
//
// Why a `.cpp` and not a `.cu`: this is host converter logic. The device work
// happens inside `lsxcommon::int8q`; what is under test here is the wrapper's
// shape — how much device memory it takes at once, and whether blocking the rows
// changes a single output bit. Keeping it out of a device TU is also what
// `tests/test_codec_profile_convert.cpp` does with the same entry points, and on
// the Jetson Orin NX it is the difference between a test that runs and one that
// never links: `tests/test_int8_quant.cu` does not compile there (nvcc 12.6's
// cudafe++ spins indefinitely on it — pre-existing, recorded in
// docs/OPEN_TASKS.md), so anything added to THAT file is invisible on the one
// board this work targets.
//
// ── The defect this pins ───────────────────────────────────────────────────
//
// The one-shot wrapper uploads the WHOLE tensor before quantizing. Measured
// 2026-12-08 on a Jetson Orin NX 16 GB: the gemma-4 PLE table is
// [262144, 10752] BF16 = 5.62 GiB of source plus 2.81 GiB of codes plus scales
// in ONE call, against a 15.29 GiB unified pool the page cache already shares
// ~6 GiB of. `cudaMalloc` returned ENOMEM (`NvMapMemAllocInternalTagged error
// 12`) and the conversion died on the checkpoint's second-largest tensor.
//
// The arithmetic is per row (`scale[r] = max_abs(row r) / 127`, and the kernel's
// reduction is within a row), so rows are independent: blocking is a MEMORY knob
// and must change no number. Both halves are asserted, because a blocked
// implementation that quietly moved a scale would also "fit".
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <string>

#include "lsxcommon/int8_quant.h"

namespace {

constexpr int kRows = 4;
constexpr int kCols = 64;

// Deterministic bf16 source matrix, row r peaking at row_max[r]. One element per
// row sits exactly at the row maximum so the scale is a stated number rather than
// whatever rounding produced.
std::vector<uint8_t> MakeBf16Rows(const std::vector<float> &row_max, int cols)
{
    std::vector<uint8_t> out(static_cast<size_t>(kRows) * cols * 2);
    uint32_t s = 0x9E3779B9u;
    for (int r = 0; r < kRows; ++r) {
        for (int k = 0; k < cols; ++k) {
            s = s * 1664525u + 1013904223u;
            const float u = static_cast<float>((s >> 8) % 2001) / 1000.0f - 1.0f;
            float v = u * row_max[static_cast<size_t>(r)] * 0.9f;
            if (k == (r * 7) % cols) v = row_max[static_cast<size_t>(r)];
            const __nv_bfloat16 h = __float2bfloat16(v);
            const size_t at = (static_cast<size_t>(r) * cols + k) * 2;
            std::memcpy(&out[at], &h, 2);
        }
    }
    return out;
}

struct Plane {
    std::vector<int8_t> q;
    std::vector<float> scale;
};

// Reads a plane pair back out of the two byte vectors both entry points fill.
Plane Decode(const std::vector<uint8_t> &q, const std::vector<uint8_t> &sc)
{
    Plane p;
    p.q.resize(q.size());
    std::memcpy(p.q.data(), q.data(), q.size());
    p.scale.resize(sc.size() / sizeof(float));
    std::memcpy(p.scale.data(), sc.data(), sc.size());
    return p;
}

} // namespace

TEST_CASE("int8 quantise: the one-shot entry still produces the profile's plane",
          "[int8_quant][convert]")
{
    const auto src = MakeBf16Rows({1.0f, 0.5f, 0.25f, 2.0f}, kCols);
    std::vector<uint8_t> q, sc;
    REQUIRE(lsxcommon::int8q::QuantizeWeightToPlane(
        src.data(), static_cast<int64_t>(kRows) * kCols, "BF16",
        {kRows, kCols}, q, sc));
    REQUIRE(q.size() == static_cast<size_t>(kRows) * kCols);
    REQUIRE(sc.size() == static_cast<size_t>(kRows) * sizeof(float));
    const auto p = Decode(q, sc);
    // The plane is symmetric around zero and every code is in [-127, 127]: -128
    // is what a signed symmetric quantiser must never emit.
    for (int8_t c : p.q) {
        CHECK(c >= -127);
        CHECK(c <= 127);
    }
    for (float s : p.scale) {
        CHECK(std::isfinite(s));
        CHECK(s >= 0.0f);
    }
}

TEST_CASE("int8 quantise: row-blocked is bit-identical to one-shot, and its "
          "device window is bounded",
          "[int8_quant][convert]")
{
    const auto src = MakeBf16Rows({1.0f, 0.5f, 0.25f, 2.0f}, kCols);
    const int64_t numel = static_cast<int64_t>(kRows) * kCols;

    // One-shot: the reference the blocked path must not drift from.
    std::vector<uint8_t> q_ref, s_ref;
    REQUIRE(lsxcommon::int8q::QuantizeWeightToPlane(src.data(), numel, "BF16",
                                                    {kRows, kCols}, q_ref,
                                                    s_ref));
    const auto ref = Decode(q_ref, s_ref);

    // Blocked, with a ceiling that holds exactly ONE row: cols*2 source bytes +
    // cols codes + 4 scale bytes. A caller on a board with almost no free device
    // memory asks for this, and must get the same numbers.
    const int64_t per_row = static_cast<int64_t>(kCols) * 2 + kCols + 4;
    std::vector<uint8_t> q, sc;
    lsxcommon::int8q::Int8BlockPlan plan;
    plan.max_block_bytes = per_row;
    REQUIRE(lsxcommon::int8q::QuantizeWeightToPlaneBlocked(
        src.data(), numel, "BF16", {kRows, kCols}, plan, q, sc));

    REQUIRE(plan.blocks_used == kRows);          // one row per block
    CHECK(plan.peak_device_bytes == per_row);    // and the window is one row
    REQUIRE(sc.size() == s_ref.size());
    REQUIRE(q.size() == q_ref.size());
    const auto got = Decode(q, sc);
    for (int r = 0; r < kRows; ++r) {
        INFO("scale row " << r);
        CHECK(got.scale[static_cast<size_t>(r)] == ref.scale[static_cast<size_t>(r)]);
    }
    for (size_t i = 0; i < ref.q.size(); ++i) {
        if (got.q[i] != ref.q[i]) {
            INFO("first differing code at flat index " << i << " (row "
                 << i / kCols << ")");
            REQUIRE(got.q[i] == ref.q[i]);
        }
    }
}

TEST_CASE("int8 quantise: a block plan reports the peak window it really used",
          "[int8_quant][convert]")
{
    // A generous ceiling collapses to one block, and the reported peak is the
    // arithmetic — source + codes + scales — not the ceiling. The conversion log
    // quotes this number, so it is pinned here rather than described in a comment.
    const auto src = MakeBf16Rows({1.0f, 0.5f, 0.25f, 2.0f}, kCols);
    const int64_t numel = static_cast<int64_t>(kRows) * kCols;
    std::vector<uint8_t> q, sc;
    lsxcommon::int8q::Int8BlockPlan plan;
    plan.max_block_bytes = 1 << 20;
    REQUIRE(lsxcommon::int8q::QuantizeWeightToPlaneBlocked(
        src.data(), numel, "BF16", {kRows, kCols}, plan, q, sc));
    CHECK(plan.blocks_used == 1);
    CHECK(plan.peak_device_bytes ==
          numel * 2 + numel + static_cast<int64_t>(kRows) * 4);
}

TEST_CASE("int8 quantise: a ceiling that cannot hold one row is refused, not "
          "exceeded",
          "[int8_quant][convert]")
{
    // The failure mode this prevents: silently allocating more than the caller's
    // budget, which is exactly how an over-subscribed board ends up in ENOMEM a
    // long way from the request. A ceiling below one row is unhonourable, so the
    // entry refuses instead of rounding up.
    const auto src = MakeBf16Rows({1.0f, 0.5f, 0.25f, 2.0f}, kCols);
    std::vector<uint8_t> q, sc;
    lsxcommon::int8q::Int8BlockPlan plan;
    plan.max_block_bytes = static_cast<int64_t>(kCols);   // < one row
    CHECK_FALSE(lsxcommon::int8q::QuantizeWeightToPlaneBlocked(
        src.data(), static_cast<int64_t>(kRows) * kCols, "BF16", {kRows, kCols},
        plan, q, sc));
    CHECK(q.empty());
    CHECK(sc.empty());
}

// ── The streaming path: caller-supplied row blocks ────────────────────────
//
// `QuantizeRowBlockToPlane` exists because a caller may not be able to HOLD the
// tensor: gemma-4 E4B's packed PLE table is 5.25 GiB of BF16 source, and holding
// it beside the codes it produces measured 9.69 GiB peak RSS for one conversion on
// a 15.29 GiB unified pool. That conversion failed six times and succeeded on the
// seventh at identical input.
//
// The contract this pins is the one that makes the trade safe: a caller may choose
// ANY row grouping and gets the same bytes. `scales` are per row and computed from
// that row alone, so the grouping cannot enter the arithmetic.
TEST_CASE("int8 quantise: caller-supplied row blocks concatenate to the one-shot "
          "plane, bit for bit",
          "[int8_quant][convert]")
{
    const auto src = MakeBf16Rows({1.0f, 0.5f, 0.25f, 2.0f}, kCols);
    const int64_t numel = static_cast<int64_t>(kRows) * kCols;

    std::vector<uint8_t> q_ref, s_ref;
    REQUIRE(lsxcommon::int8q::QuantizeWeightToPlane(src.data(), numel, "BF16",
                                                    {kRows, kCols}, q_ref,
                                                    s_ref));

    // Deliberately UNEVEN grouping (3, then 1) to prove the caller's choice is
    // free: a path that assumed one fixed block size would still pass a
    // one-row-per-block test.
    const int64_t row_bytes = static_cast<int64_t>(kCols) * 2;
    const std::vector<std::pair<int64_t, int64_t>> windows = {{0, 3}, {3, 1}};
    std::vector<uint8_t> q, sc;
    int64_t rows_seen = 0;
    for (const auto &[first, n] : windows) {
        REQUIRE(first == rows_seen);
        REQUIRE(lsxcommon::int8q::QuantizeRowBlockToPlane(
            src.data() + first * row_bytes, n, kCols, "BF16", q, sc));
        rows_seen += n;
    }
    REQUIRE(rows_seen == kRows);
    REQUIRE(q.size() == q_ref.size());
    REQUIRE(sc.size() == s_ref.size());
    CHECK(q == q_ref);
    CHECK(sc == s_ref);
}

TEST_CASE("int8 quantise: the block helpers answer the numbers the converters "
          "plan with",
          "[int8_quant][convert]")
{
    // A converter asks these two questions before it reads anything: how big is a
    // row, and how many rows fit the ceiling. Both are arithmetic, and a caller
    // that recomputed them locally would drift the day the accounting changes.
    int64_t row_bytes = 0;
    REQUIRE(lsxcommon::int8q::Int8SourceRowBytes(kCols, "BF16", &row_bytes));
    CHECK(row_bytes == static_cast<int64_t>(kCols) * 2);

    // An unsupported dtype is a refusal, not a zero.
    int64_t ignored = 0;
    CHECK_FALSE(lsxcommon::int8q::Int8SourceRowBytes(kCols, "I8", &ignored));

    const int64_t per_row = static_cast<int64_t>(kCols) * 2 + kCols + 4;
    // Exactly one row, exactly two rows, and one byte short of one row.
    CHECK(lsxcommon::int8q::Int8BlockRows(kCols, "BF16", per_row) == 1);
    CHECK(lsxcommon::int8q::Int8BlockRows(kCols, "BF16", per_row * 2) == 2);
    CHECK(lsxcommon::int8q::Int8BlockRows(kCols, "BF16", per_row - 1) == 0);
    // And the default ceiling is the 256 MiB the profile documents.
    CHECK(lsxcommon::int8q::Int8BlockRows(kCols, "BF16", 0) ==
          (256 << 20) / per_row);
}

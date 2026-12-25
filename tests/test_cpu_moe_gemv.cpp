// cpu_moe_gemv — the host NVFP4 row dot the routed-expert FFN is built on.
//
// What these pin, and why each one matters:
//   * the dot against an INDEPENDENTLY decoded reference — a host kernel that
//     disagrees with the codec's own table would silently corrupt every expert;
//   * the E2M1/UE4M3 tables against the device predicates, exhaustively. The
//     device does not use tables at all (it folds the nibble into an immediate),
//     so "same numbers by construction" is not available here and has to be
//     asserted;
//   * shape validation — a bad Proj must be refused, never read;
//   * that the AVX-512 path is actually the one selected on this host, because a
//     silent scalar fallback is indistinguishable from "the intrinsic did not
//     help".
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/cpu_moe.h"

#include <cuda_fp16.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using lsxcommon::cpu::moe::Proj;

// Builds a deterministic projection in host memory: exact nibbles, exact scales.
Proj MakeProj(int rows, int cols, std::uint32_t seed, std::vector<uint8_t> &packed,
              std::vector<uint8_t> &scales)
{
    packed.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) / 2, 0);
    scales.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) / 16, 0);
    std::uint32_t s = seed;
    auto next = [&s] {
        s = s * 1664525u + 1013904223u;
        return static_cast<uint8_t>(s >> 24);
    };
    for (auto &b : packed) b = next();
    // 0x7F is the reserved NaN slot and no quantizer emits it; keep the random
    // scales inside the finite domain (subnormals included, they are real).
    for (auto &b : scales) b = static_cast<std::uint8_t>(next() & 0x7Fu);
    for (auto &b : scales)
        if (b == 0x7Fu) b = 0x7Eu;
    return {packed.data(), scales.data(), 1.75f, rows, cols};
}

// The E2M1 value straight from the device's own predicate (nvfp4_codec.h):
// the 8 magnitudes live as codes {0,1,2,3,4,6,8,12} in 0xC8643210, and
// code * 0.5f is exact in f32; bit 3 negates.
float RefE2M1(int nib)
{
    const unsigned code = (0xC8643210u >> static_cast<unsigned>(nib & 7) * 4u) & 0xFu;
    const float v = static_cast<float>(code) * 0.5f;
    return (nib & 8) ? -v : v;
}

// The UE4M3 value from the canonical codec (nvfp4_scale.h::E4m3ToFloat): the
// complete E4M3FN table over 0x00..0x7E, e4==0 being the subnormal m*2^-9.
// 0x7F is the reserved NaN slot and is handled separately by the caller: a
// quantizer never emits it, so it has no finite value to compare against.
float RefE4M3(std::uint8_t b)
{
    const std::uint32_t e = (b >> 3) & 0xFu;
    const std::uint32_t m = b & 0x7u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return std::ldexp(1.0f + static_cast<float>(m) / 8.0f,
                      static_cast<int>(e) - 7);
}

// An independent reference dot: decode both formats arithmetically, then do a
// plain f64 sum. Deliberately NOT the same expression tree as the kernel.
double RefDot(const Proj &p, const std::vector<float> &x, int row)
{
    double acc = 0.0;
    const std::size_t rb = static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 2;
    const std::size_t rs = static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 16;
    for (int k = 0; k < p.cols; ++k) {
        const std::uint8_t byte = p.packed[rb + static_cast<std::size_t>(k) / 2];
        const int nib = (k % 2 == 0) ? (byte & 0xF) : (byte >> 4);
        const std::uint8_t sc = p.scales[rs + static_cast<std::size_t>(k) / 16];
        acc += static_cast<double>(RefE2M1(nib)) * static_cast<double>(RefE4M3(sc)) *
               static_cast<double>(p.global_scale) * static_cast<double>(x[k]);
    }
    return acc;
}

} // namespace

TEST_CASE("cpu moe: row dot matches an independently decoded reference")
{
    for (int cols : {16, 64, 256, 1024, 7168}) {
        std::vector<uint8_t> pk, sc;
        const auto p = MakeProj(4, cols, 1234u + static_cast<std::uint32_t>(cols), pk, sc);
        std::vector<float> x(static_cast<std::size_t>(cols));
        for (int k = 0; k < cols; ++k)
            x[static_cast<std::size_t>(k)] =
                0.01f * static_cast<float>((k * 37) % 11) - 0.05f;
        for (int r = 0; r < 4; ++r) {
            float got = 0.0f;
            REQUIRE(lsxcommon::cpu::moe::RowDot(p, x.data(), cols, r, &got));
            const double ref = RefDot(p, x, r);
            INFO("cols=" << cols << " row=" << r << " got=" << got << " ref=" << ref);
            REQUIRE(std::abs(static_cast<double>(got) - ref) <=
                    1e-5 * std::max(1.0, std::abs(ref)));
        }
    }
}

TEST_CASE("cpu moe: the E2M1 table is the device predicate, exhaustively")
{
    const float *t = lsxcommon::cpu::moe::E2M1Table();
    for (int nib = 0; nib < 16; ++nib) {
        INFO("nibble " << nib);
        // Exact equality, not a tolerance: code * 0.5f is exact in f32 and the
        // device relies on that.
        REQUIRE(t[nib] == RefE2M1(nib));
    }
    REQUIRE(t[0] == 0.0f);
    REQUIRE(t[1] == 0.5f);
    REQUIRE(t[2] == 1.0f);
    REQUIRE(t[7] == 6.0f);
    REQUIRE(t[15] == -6.0f);
}

TEST_CASE("cpu moe: the UE4M3 scale table is the canonical codec, exhaustively")
{
    const float *t = lsxcommon::cpu::moe::E4M3ScaleTable();
    for (int b = 0; b < 127; ++b) {
        INFO("scale byte 0x" << std::hex << b);
        REQUIRE(t[b] == RefE4M3(static_cast<std::uint8_t>(b)));
    }
    REQUIRE(t[0] == 0.0f);
    REQUIRE(t[0x38] == 1.0f);        // e=7, m=0 -> 1.0
    REQUIRE(t[0x3F] == 1.875f);      // e=7, m=7
    REQUIRE(t[0x01] == 1.0f / 512.0f);   // subnormal, NOT zero
    // 0x7F is the reserved NaN slot of E4M3FN. A quantizer never writes it, and
    // the decoder reports it as NaN rather than inventing a finite 480.
    REQUIRE(std::isnan(t[0x7F]));
    // Bit 7 is the unsigned type's reserved sign slot; the decoder masks it, so
    // 0x80..0xFF repeat 0x00..0x7F.
    for (int b = 128; b < 255; ++b)
        REQUIRE(t[b] == RefE4M3(static_cast<std::uint8_t>(b & 0x7F)));
}

TEST_CASE("cpu moe: bad shapes are refused, not read")
{
    lsxcommon::cpu::moe::Proj empty;
    float out = 0.0f;
    float x[64] = {};
    REQUIRE_FALSE(lsxcommon::cpu::moe::RowDot(empty, x, 16, 0, &out));

    std::vector<uint8_t> pk, sc;
    auto bad_cols = MakeProj(2, 16, 7u, pk, sc);
    bad_cols.cols = 12;                       // cols % 16 != 0
    REQUIRE_FALSE(lsxcommon::cpu::moe::RowDot(bad_cols, x, 12, 0, &out));

    auto bad_row = MakeProj(2, 16, 7u, pk, sc);
    REQUIRE_FALSE(lsxcommon::cpu::moe::RowDot(bad_row, x, 16, 2, &out));
    REQUIRE_FALSE(lsxcommon::cpu::moe::RowDot(bad_row, x, 16, -1, &out));

    auto good = MakeProj(2, 16, 7u, pk, sc);
    REQUIRE_FALSE(lsxcommon::cpu::moe::RowDot(good, x, 8, 0, &out));  // x_len != cols
    REQUIRE_FALSE(lsxcommon::cpu::moe::RowDot(good, nullptr, 16, 0, &out));
    REQUIRE(lsxcommon::cpu::moe::RowDot(good, x, 16, 0, &out));
}

TEST_CASE("cpu moe: the AVX-512 path is the one selected here")
{
    // A silent fallback to scalar would read as "the intrinsics did not help".
    //
    // But this claim is only MEASURABLE on a host that has the ISA. The library
    // compiles the vector path behind `LSX_CPU_MOE_X86` (set for
    // __x86_64__/_M_X64 only), and on any other target — every aarch64 board,
    // i.e. the Jetson this tree also ships for — HostHasAvx512() and
    // UsingAvx512Path() both answer false BY DESIGN, so an unconditional REQUIRE
    // asserts x86 hardware on an ARM host. Same convention (and same message
    // shape) as test_gigachat_moe_708b_model and test_perf_baseline, which SKIP
    // when the AVX-512 expert path is absent.
    //
    // Nothing is lost on a non-x86 host: the next case exercises RowDot against
    // an independent f64 reference, which is the coverage that matters there.
    if (!lsxcommon::cpu::moe::HostHasAvx512())
        SKIP("no AVX-512 on this host; the vector path is x86-64 only");
    REQUIRE(lsxcommon::cpu::moe::UsingAvx512Path());
}

TEST_CASE("cpu moe: the scalar fallback is a correct, separate path")
{
    // The scalar form is NOT bit-identical to the vector one and cannot be: SIMD
    // accumulates each element's contributions in its own lane and tree-reduces
    // the lanes at the end, while the scalar loop accumulates one running sum.
    // Different reduction trees, different rounding. What must hold is that both
    // are correct (each within the parity bound of an exact f64 reference) and
    // that each is deterministic on repeated calls — the latter is what R1
    // needs, and it is per-path because dispatch is cached per host.
    std::vector<uint8_t> pk, sc;
    const auto p = MakeProj(8, 512, 99u, pk, sc);
    std::vector<float> x(512);
    for (int k = 0; k < 512; ++k)
        x[static_cast<std::size_t>(k)] = 0.02f * static_cast<float>(k % 13) - 0.1f;

    for (int r = 0; r < 8; ++r) {
        float vec = 0.0f, scal = 0.0f, scal2 = 0.0f;
        REQUIRE(lsxcommon::cpu::moe::RowDot(p, x.data(), 512, r, &vec));
        REQUIRE(lsxcommon::cpu::moe::RowDotScalarForTest(p, x.data(), 512, r, &scal));
        REQUIRE(lsxcommon::cpu::moe::RowDotScalarForTest(p, x.data(), 512, r, &scal2));

        const double ref = RefDot(p, x, r);
        const double tol = 1e-5 * std::max(1.0, std::abs(ref));
        INFO("row " << r << " vec=" << vec << " scal=" << scal << " ref=" << ref);
        REQUIRE(std::abs(static_cast<double>(vec) - ref) <= tol);
        REQUIRE(std::abs(static_cast<double>(scal) - ref) <= tol);
        REQUIRE(scal == scal2);            // scalar path is deterministic
        REQUIRE(vec == [&] {                // vector path is deterministic
            float again = 0.0f;
            REQUIRE(lsxcommon::cpu::moe::RowDot(p, x.data(), 512, r, &again));
            return again;
        }());
    }
}

TEST_CASE("cpu moe: RoundF16 reproduces the hardware conversion exactly")
{
    // The four f16 boundaries are what keep the CPU/GPU difference down to
    // accumulation order. Getting the rounding subtly wrong (ties away from
    // zero, or a missing half-subnormal range) moves logits far more than the
    // parity bound allows, so this compares against the REAL conversion rather
    // than against a restatement of my own algorithm.
    std::vector<float> cases = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 65504.0f, 65520.0f, 65519.0f,
        131008.0f, -65504.0f, 1.0f / 3.0f, 2.0f / 3.0f,
        6.103515625e-05f,        // 2^-14: the smallest NORMAL half
        3.0517578125e-05f,       // 2^-15: subnormal, exactly 512 quanta
        5.9604644775390625e-08f, // 2^-24: the smallest NONZERO subnormal
        2.9802322387695312e-08f, // 2^-25: half a quantum -> ties-to-even -> 0
        8.9406967163085938e-08f, // 1.5 quanta -> ties-to-even -> 2 quanta
        61440.0f, 61441.0f, 61439.0f,
        0.1f, -0.1f, 0.3f, -0.3f, 1234.5678f, -9876.5432f,
    };
    // Plus a dense sweep over the interesting exponent range and a fixed random
    // walk of mantissas (a fixed seed keeps the run reproducible).
    for (int e = -30; e <= 20; ++e) {
        for (int m = 0; m < 8; ++m) {
            const float base = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e);
            cases.push_back(base);
            cases.push_back(-base);
            cases.push_back(base * (1.0f + 1.0f / 2048.0f));   // a rounding tie
        }
    }
    std::uint32_t s = 12345u;
    for (int i = 0; i < 2000; ++i) {
        s = s * 1664525u + 1013904223u;
        const std::uint32_t bits = (s & 0x7FFFFFFFu) % 0x7F800000u;
        float v;
        std::memcpy(&v, &bits, sizeof(v));
        cases.push_back((i & 1) ? -v : v);
    }

    for (float v : cases) {
        INFO("v=" << v);
        REQUIRE(lsxcommon::cpu::moe::RoundF16(v) == __half2float(__float2half(v)));
    }
    REQUIRE(lsxcommon::cpu::moe::RoundF16(INFINITY) == INFINITY);
    REQUIRE(std::isnan(lsxcommon::cpu::moe::RoundF16(std::nanf(""))));
    REQUIRE(std::signbit(lsxcommon::cpu::moe::RoundF16(-0.0f)));
}

TEST_CASE("cpu moe: the activation matches the device form")
{
    // gigachat_moe_device_math.h::SwigluLimitElement: clamp the gate from above
    // only, the up branch symmetrically, then silu(g) * u.
    const float lim = 10.0f;
    REQUIRE(lsxcommon::cpu::moe::SwigluLimitElement(0.0f, 0.0f, lim) == 0.0f);
    // gate above the limit is clamped to it: silu(10) * 1
    const float silu10 = 10.0f / (1.0f + std::exp(-10.0f));
    REQUIRE(lsxcommon::cpu::moe::SwigluLimitElement(50.0f, 1.0f, lim) ==
            silu10 * 1.0f);
    // up clamped symmetrically, gate left alone when it is below the limit
    const float silu1 = 1.0f / (1.0f + std::exp(-1.0f));
    REQUIRE(lsxcommon::cpu::moe::SwigluLimitElement(1.0f, 50.0f, lim) == silu1 * lim);
    REQUIRE(lsxcommon::cpu::moe::SwigluLimitElement(1.0f, -50.0f, lim) == silu1 * -lim);
    // limit <= 0 disables the clamp entirely (DeepSeek/Mistral pass 0)
    REQUIRE(lsxcommon::cpu::moe::SwigluLimitElement(50.0f, 1.0f, 0.0f) ==
            (50.0f / (1.0f + std::exp(-50.0f))) * 1.0f);

    REQUIRE(lsxcommon::cpu::moe::Relu2(3.0f) == 9.0f);
    REQUIRE(lsxcommon::cpu::moe::Relu2(-3.0f) == 0.0f);
    REQUIRE(lsxcommon::cpu::moe::Relu2(0.0f) == 0.0f);
}

TEST_CASE("cpu moe: silu uses the device's exact expression, not an equivalent one")
{
    // gigachat_moe_device_math.h::Silu is `v * (1/(1+exp(-v)))` — a MULTIPLY by
    // the reciprocal. Writing `v / (1+exp(-v))` is algebraically identical and
    // numerically different in the last place, and this runs on every element of
    // every routed expert: measured on real GigaChat4-708B weights it moved
    // rel-L2 from ~1e-5 to 2.78e-02 and swapped logits ranks 2 and 3.
    //
    // So the test does not check "silu is close to silu" — it checks that the
    // kernel reproduces the device's exact bits for the same input.
    const float limit = 10.0f;
    std::vector<float> probes;
    for (int i = -400; i <= 400; ++i) probes.push_back(0.01f * static_cast<float>(i));
    probes.push_back(0.0f);
    probes.push_back(9.999f);
    probes.push_back(10.0f);
    probes.push_back(10.001f);
    probes.push_back(-9.999f);
    probes.push_back(12.5f);

    for (float g : probes) {
        for (float u : {1.0f, -1.0f, 0.5f, 9.5f, -9.5f, 11.0f}) {
            // The device form, written out here independently.
            float dg = (limit > 0.0f) ? std::fmin(g, limit) : g;
            float du = (limit > 0.0f) ? std::fmax(std::fmin(u, limit), -limit) : u;
            const float device = (dg * (1.0f / (1.0f + std::exp(-dg)))) * du;
            const float host = lsxcommon::cpu::moe::SwigluLimitElement(g, u, limit);
            INFO("g=" << g << " u=" << u);
            REQUIRE(host == device);
        }
    }
}

TEST_CASE("cpu moe: one projection streams at a bandwidth-bound rate", "[.rate]")
{
    // Not a gate: a measurement. 2048x7168 is a GigaChat4 expert projection.
    std::vector<uint8_t> pk, sc;
    const auto p = MakeProj(2048, 7168, 5u, pk, sc);
    std::vector<float> x(7168, 0.01f);
    float sink = 0.0f;
    for (int r = 0; r < 8; ++r) (void)lsxcommon::cpu::moe::RowDot(p, x.data(), 7168, r, &sink);
    const auto t0 = std::chrono::steady_clock::now();
    const int reps = 4;
    for (int i = 0; i < reps; ++i)
        for (int r = 0; r < 2048; ++r)
            (void)lsxcommon::cpu::moe::RowDot(p, x.data(), 7168, r, &sink);
    const auto t1 = std::chrono::steady_clock::now();
    const double s = std::chrono::duration<double>(t1 - t0).count() / reps;
    const double gb = static_cast<double>(pk.size() + sc.size()) / 1e9;
    std::printf("[rate] single-thread projection: %.1f MB in %.1f ms -> %.1f MB/s\n",
                gb * 1e3, s * 1e3, gb * 1e3 / s);
    REQUIRE(sink != 0.0f);
}

TEST_CASE("cpu moe: the fast tolerance-class dot matches the reference within bound")
{
    // RowDotFast is the tolerance-class (R1) fast path: the 32-element products
    // are reduced with vector accumulator lanes instead of the device's chunk
    // order. It must therefore NOT be asserted bit-identical to RowDot — what is
    // pinned here is (a) agreement with the independent f64 reference inside the
    // rounding budget, (b) repeatability on the same host, and (c) that a shape
    // the vector walk cannot take (cols % 32 != 0) falls back to RowDot
    // bit-for-bit instead of reading past the row.
    for (int cols : {32, 64, 256, 1024, 7168}) {
        std::vector<uint8_t> pk, sc;
        const auto p = MakeProj(4, cols, 4321u + static_cast<uint32_t>(cols), pk, sc);
        std::vector<float> x(static_cast<size_t>(cols));
        for (int k = 0; k < cols; ++k)
            x[static_cast<size_t>(k)] = 0.02f * static_cast<float>((k * 7) % 13) - 0.1f;
        for (int r = 0; r < 4; ++r) {
            float fast = 0.0f, fast2 = 0.0f, slow = 0.0f;
            REQUIRE(lsxcommon::cpu::moe::RowDotFast(p, x.data(), cols, r, &fast));
            REQUIRE(lsxcommon::cpu::moe::RowDotFast(p, x.data(), cols, r, &fast2));
            REQUIRE(lsxcommon::cpu::moe::RowDot(p, x.data(), cols, r, &slow));
            const double ref = RefDot(p, x, r);
            const double tol = 1e-4 * std::max(1.0, std::abs(ref));
            INFO("cols=" << cols << " row=" << r << " fast=" << fast
                         << " slow=" << slow << " ref=" << ref);
            REQUIRE(std::abs(static_cast<double>(fast) - ref) <= tol);
            REQUIRE(std::abs(static_cast<double>(fast) - slow) <= tol);
            REQUIRE(fast == fast2);
        }
    }
    // cols = 48 is a multiple of 16 (valid Proj) but not of 32: the fast walk
    // defers to RowDot, so the two are bit-identical there.
    std::vector<uint8_t> pk, sc;
    const auto odd = MakeProj(2, 48, 77u, pk, sc);
    std::vector<float> x48(48, 0.07f);
    float fast = 0.0f, slow = 0.0f;
    REQUIRE(lsxcommon::cpu::moe::RowDotFast(odd, x48.data(), 48, 1, &fast));
    REQUIRE(lsxcommon::cpu::moe::RowDot(odd, x48.data(), 48, 1, &slow));
    REQUIRE(fast == slow);
    // Validation contract mirrors RowDot.
    float out = 0.0f;
    REQUIRE_FALSE(lsxcommon::cpu::moe::RowDotFast(odd, x48.data(), 48, 5, &out));
    REQUIRE_FALSE(lsxcommon::cpu::moe::RowDotFast(odd, x48.data(), 48, 0, nullptr));
}

namespace {

// The routed batched GEMV's reduction (nvfp4_gemv_math.cuh::GemvDotRow), in
// scalar form: one accumulator per lane, even then odd element per byte, plain
// rounded multiplies (the device TU is -fmad=false), then the shuffle-down
// tree. KP slices are scaled before the ascending leader-warp sum.
float RefGemvRowDot(const Proj &p, const std::vector<float> &x, int row, int kp)
{
    const std::size_t rb =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 2;
    const std::size_t rs =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 16;
    const int slice = p.cols / kp;
    float total = 0.0f;
    for (int j = 0; j < kp; ++j) {
        const int kb = j * slice;
        const std::uint8_t *pr = p.packed + rb + (kb >> 1);
        const std::uint8_t *sr = p.scales + rs + (kb >> 4);
        alignas(64) float lane_acc[32];
        const int chunks = slice >> 5;
        for (int lane = 0; lane < 32; ++lane) {
            float acc = 0.0f;
            for (int c = lane; c < chunks; c += 32) {
                const int base = c * 32;
                const float sc0 = RefE4M3(sr[2 * c]);
                const float sc1 = RefE4M3(sr[2 * c + 1]);
                for (int b = 0; b < 16; ++b) {
                    const float scl = b < 8 ? sc0 : sc1;
                    const std::uint8_t byte = pr[(base >> 1) + b];
                    float v = lsxcommon::cpu::moe::MulNoContract(
                        x[static_cast<std::size_t>(kb + base + 2 * b)],
                        RefE2M1(byte & 0xF));
                    v = lsxcommon::cpu::moe::MulNoContract(v, scl);
                    acc = acc + v;
                    v = lsxcommon::cpu::moe::MulNoContract(
                        x[static_cast<std::size_t>(kb + base + 2 * b + 1)],
                        RefE2M1(byte >> 4));
                    v = lsxcommon::cpu::moe::MulNoContract(v, scl);
                    acc = acc + v;
                }
            }
            lane_acc[lane] = acc;
        }
        for (int off = 16; off > 0; off >>= 1)
            for (int i = 0; i < off; ++i)
                lane_acc[i] = lane_acc[i] + lane_acc[i + off];
        total = total + lsxcommon::cpu::moe::MulNoContract(lane_acc[0],
                                                           p.global_scale);
    }
    return total;
}

} // namespace

TEST_CASE("cpu moe: the KP-sliced row dot matches per-slice composition")
{
    for (int kp : {1, 2, 4, 8}) {
        std::vector<uint8_t> pk, sc;
        const auto p = MakeProj(4, 256, 7u + static_cast<std::uint32_t>(kp), pk,
                                sc);
        std::vector<float> x(256);
        for (int k = 0; k < 256; ++k)
            x[static_cast<std::size_t>(k)] = __half2float(__float2half(
                0.02f * static_cast<float>((k * 11) % 19) - 0.17f));
        const int slice = 256 / kp;
        for (int r = 0; r < 4; ++r) {
            float got = 0.0f;
            REQUIRE(lsxcommon::cpu::moe::RowDotLsxGemv(p, x.data(), 256, r, kp,
                                                       &got));
            float want = 0.0f;
            for (int s = 0; s < kp; ++s) {
                auto part = p;
                part.packed = p.packed +
                              static_cast<std::size_t>(r) * (256 / 2) +
                              static_cast<std::size_t>(s) * (slice / 2);
                part.scales = p.scales +
                              static_cast<std::size_t>(r) * (256 / 16) +
                              static_cast<std::size_t>(s) * (slice / 16);
                part.rows = 1;
                part.cols = slice;
                part.global_scale = 1.0f;
                float v = 0.0f;
                REQUIRE(lsxcommon::cpu::moe::RowDot(
                    part, x.data() + static_cast<std::size_t>(s) * slice,
                    slice, 0, &v));
                want += v;
            }
            want *= p.global_scale;
            INFO("kp=" << kp << " row=" << r << " got=" << got
                        << " want=" << want);
            REQUIRE(got == want);
        }
    }
}

TEST_CASE("cpu moe: the KP shuffle dot is the device batched-GEMV reduction")
{
    // cols=4096 with kp=1/2/4/8 exercises the AVX-512 lane-vector path at
    // several slice widths and the multi-slice leader-warp sum; kp=64 leaves a
    // 64-element slice that is not a 4-chunk group and therefore takes the
    // scalar replica. All must be BIT identical to that replica.
    for (int kp : {1, 2, 4, 8, 64}) {
        std::vector<uint8_t> pk, sc;
        const auto p = MakeProj(3, 4096, 991u + static_cast<std::uint32_t>(kp), pk, sc);
        std::vector<float> x(4096);
        for (int k = 0; k < 4096; ++k)
            x[static_cast<std::size_t>(k)] = __half2float(__float2half(
                0.03f * static_cast<float>((k * 17) % 23) - 0.3f));
        for (int r = 0; r < 3; ++r) {
            float got = 0.0f;
            REQUIRE(lsxcommon::cpu::moe::RowDotShuffle(p, x.data(), 4096, r, kp,
                                                       &got));
            const float want = RefGemvRowDot(p, x, r, kp);
            INFO("kp=" << kp << " row=" << r << " got=" << got
                        << " want=" << want);
            REQUIRE(got == want);
        }
    }
}

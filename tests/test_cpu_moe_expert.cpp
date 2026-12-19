// cpu_moe_expert — one routed expert's FFN on the host.
//
// What these pin:
//   * the arithmetic against an independently written reference, for BOTH
//     activation variants. Nemotron's experts are relu^2 with no gate plane at
//     all, and a gated kernel fed that shape would read a zero-length span;
//   * the four f16 boundaries, because the CPU path must round exactly where the
//     device does or the parity bound is unreachable;
//   * bit-identity across pool sizes — this is the layer's determinism claim, and
//     it holds because a row is owned by one thread no matter how many run;
//   * that `y` ACCUMULATES in router order (k ascending), matching
//     moe_weighted_sum_kernel rather than overwriting.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/cpu_moe.h"
#include "lsxcommon/cpu_thread_pool.h"
#include "nvfp4_codec.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <string>
#include <cstdint>
#include <cstring>
#include <vector>
namespace {

using lsxcommon::cpu::moe::Activation;
using lsxcommon::cpu::moe::ExpertScratch;
using lsxcommon::cpu::moe::ExpertView;
using lsxcommon::cpu::moe::MoeShape;
using lsxcommon::cpu::moe::Proj;
using lsxcommon::cpu::ThreadPool;

// The device's own predicate, not a transcription of it.
float RefE2M1(int nib) { return lsxcommon::gpu::nvfp4::E2M1Value(nib); }

// The canonical codec, NOT a second copy of it: test_nvfp4_scale.cpp guards
// against a local E4M3 decode appearing in any test, because a hand-copied table
// is how a family silently diverges from the runtime.
float RefE4M3(std::uint8_t b)
{
    return lsxcommon::nvfp4::E4m3ToFloat(b);
}

double RefDot(const Proj &p, const float *x, int row)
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

struct RawProj {
    std::vector<std::uint8_t> packed;
    std::vector<std::uint8_t> scales;
    Proj view() const
    {
        Proj p;
        p.packed = packed.data();
        p.scales = scales.data();
        // A REAL NVFP4 expert weight magnitude (~0.02). The nibbles decode to
        // +-6, so 6 * (1/256) is the largest weight this fixture can produce;
        // without it the synthetic experts are 100x heavier than any checkpoint
        // and relu2's square saturates f16, which tests saturation instead of
        // the FFN.
        p.global_scale = 1.0f / 256.0f;
        p.rows = rows;
        p.cols = cols;
        return p;
    }
    int rows = 0, cols = 0;
};

RawProj MakeRaw(int rows, int cols, std::uint32_t seed)
{
    RawProj r;
    r.rows = rows;
    r.cols = cols;
    r.packed.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) / 2, 0);
    r.scales.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) / 16, 0);
    std::uint32_t s = seed;
    auto next = [&s] {
        s = s * 1664525u + 1013904223u;
        return static_cast<std::uint8_t>(s >> 24);
    };
    for (auto &b : r.packed) b = next();
    // Scale bytes are kept in the PHYSICALLY PLAUSIBLE band for expert weights
    // (0x30..0x45, i.e. ~0.4..5). A uniform byte sweep up to 0x7E (448) makes the
    // dot product exceed f16's 65504 and saturate to inf — which is correct
    // behaviour at the f16 boundary (RoundF16's overflow case is tested on its
    // own), but it turns this test into a check of saturation instead of a check
    // of the FFN. Real checkpoints live in this band because the quantizer scales
    // to the block's max.
    for (auto &b : r.scales) b = static_cast<std::uint8_t>(0x38u + (next() % 0x09u));
    return r;
}

struct Fixture {
    RawProj gate, up, down;
    ExpertView view;
    MoeShape shape;
    std::vector<float> x;

    Fixture(int hidden, int inter, int out, Activation act, std::uint32_t seed)
    {
        up = MakeRaw(inter, hidden, seed + 1);
        down = MakeRaw(out, inter, seed + 2);
        view.up = up.view();
        view.down = down.view();
        if (act == Activation::kSiluGated) {
            gate = MakeRaw(inter, hidden, seed + 3);
            view.gate = gate.view();
        }
        view.bytes = static_cast<std::int64_t>(up.packed.size() + up.scales.size() +
                                              down.packed.size() + down.scales.size() +
                                              gate.packed.size() + gate.scales.size());
        shape.in = hidden;
        shape.inter = inter;
        shape.out = out;
        shape.swiglu_limit = (act == Activation::kSiluGated) ? 10.0f : 0.0f;
        shape.act = act;
        x.assign(static_cast<std::size_t>(hidden), 0.0f);
        std::uint32_t s = seed;
        for (auto &v : x) {
            s = s * 1664525u + 1013904223u;
            v = (static_cast<float>(s >> 24) / 255.0f - 0.5f) * 1.5f;
        }
    }
};

// An independent, single-threaded reference that applies the SAME four f16
// boundaries in f64 arithmetic.
std::vector<double> RefExpert(const ExpertView &e, const MoeShape &s,
                              const std::vector<float> &x, double coeff)
{
    std::vector<double> mid(static_cast<std::size_t>(s.inter));
    const float *xe = x.data();
    std::vector<float> xmid;   // the f16-rounded activation the down GEMM sees
    xmid.resize(static_cast<std::size_t>(s.inter));
    for (int i = 0; i < s.inter; ++i) {
        float u = lsxcommon::cpu::moe::RoundF16(
            static_cast<float>(RefDot(e.up, xe, i)));
        float v;
        if (s.act == Activation::kSiluGated) {
            const float g = lsxcommon::cpu::moe::RoundF16(
                static_cast<float>(RefDot(e.gate, xe, i)));
            v = lsxcommon::cpu::moe::SwigluLimitElement(g, u, s.swiglu_limit);
        } else {
            v = lsxcommon::cpu::moe::Relu2(u);
        }
        xmid[static_cast<std::size_t>(i)] = lsxcommon::cpu::moe::RoundF16(v);
    }
    std::vector<double> y(static_cast<std::size_t>(s.out), 0.0);
    for (int h = 0; h < s.out; ++h) {
        const double d = static_cast<double>(
            lsxcommon::cpu::moe::RoundF16(static_cast<float>(
                RefDot(e.down, xmid.data(), h))));
        y[static_cast<std::size_t>(h)] = coeff * d;
    }
    return y;
}

double RelL2(const std::vector<float> &got, const std::vector<double> &ref)
{    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

} // namespace

TEST_CASE("cpu moe: a gated expert matches an independent reference")
{
    for (int inter : {512, 2048}) {
        Fixture f(7168, inter, 7168, Activation::kSiluGated, 11u);
        ThreadPool pool(8);
        ExpertScratch scratch;
        REQUIRE(scratch.Resize(f.shape, 1));

        std::vector<float> y(static_cast<std::size_t>(f.shape.out), 0.0f);
        lsxcommon::cpu::moe::ExpertFfn(pool, f.view, f.shape, f.x.data(), 0.375f, 0,
                                      scratch, y.data());

        const auto ref = RefExpert(f.view, f.shape, f.x, 0.375);
        // This compares an f32 kernel against an f64 reference, so the bound is
        // the accumulation difference, not a defect budget. The tight
        // CPU-vs-GPU parity bound (rel-L2 <= 1e-3 plus top-1/top-5 equality) is
        // the job of the placement gate (test_host_moe_parity).
        INFO("inter=" << inter << " relL2=" << RelL2(y, ref));
        REQUIRE(RelL2(y, ref) <= 1e-4);
    }
}

TEST_CASE("cpu moe: a relu2 expert needs no gate plane")
{
    // Nemotron-3.-Ultra: up -> relu^2 -> down, at the latent width. Its converter
    // writes NO gate plane (a zero-length w1 span), so the view legitimately has
    // an empty gate and a gated kernel would read a zero span.
    Fixture f(2048, 512, 2048, Activation::kRelu2Ungated, 21u);
    REQUIRE_FALSE(f.view.gate.ok());
    REQUIRE(f.view.Valid());

    ThreadPool pool(8);
    ExpertScratch scratch;
    REQUIRE(scratch.Resize(f.shape, 1));
    std::vector<float> y(static_cast<std::size_t>(f.shape.out), 0.0f);
    lsxcommon::cpu::moe::ExpertFfn(pool, f.view, f.shape, f.x.data(), 0.625f, 0,
                                  scratch, y.data());

    const auto ref = RefExpert(f.view, f.shape, f.x, 0.625);
    INFO("relL2=" << RelL2(y, ref));
    // f32 kernel vs f64 reference, so this is the ACCUMULATION difference and not
    // a defect budget. It is looser here than in the gated case above for a
    // reason worth writing down: relu(x)^2 is non-negative, so the down
    // projection's terms are largely same-signed and there is no cancellation to
    // hide the reduction's rounding behind — a sequential sum measured 2.6e-08
    // here, the device's 32-lane tree (the shape the CPU path replicates for
    // parity reasons, test_host_moe_parity) measures 1.53e-4. Measured, not
    // guessed: the bound was 1e-4 and the shape change is what moved it.
    // What still gates the arithmetic tightly is elsewhere: test_cpu_moe_gemv
    // pins the AVX-512 form bit-identical to the scalar form, and
    // test_host_moe_parity pins CPU-vs-GPU at rel-L2 <= 5e-3 with top-1/top-5
    // equality. This line only has to tell "rounding" from "broken".
    REQUIRE(RelL2(y, ref) <= 5e-4);
}

TEST_CASE("cpu moe: an expert is bit-identical for every pool size")
{
    // The determinism claim of the whole layer. Each row is owned by exactly one
    // thread and the k order inside a row is fixed, so the pool size must not
    // move a single bit — this is what makes the hybrid reproducible across
    // machines with different core counts.
    //
    // The ctest environment caps the pool (LSX_CPU_MOE_THREADS=8) so a fast
    // sweep does not spawn 80 threads per target. That cap would silently shrink
    // every size below to 8 and turn this test into a tautology, so it is lifted
    // here and the achieved size is asserted.
    const char *cap = std::getenv("LSX_CPU_MOE_THREADS");
    const std::string saved = cap ? std::string(cap) : std::string();
    ::unsetenv("LSX_CPU_MOE_THREADS");

    Fixture f(7168, 2048, 7168, Activation::kSiluGated, 31u);
    ExpertScratch scratch;
    REQUIRE(scratch.Resize(f.shape, 1));

    std::vector<float> base;
    for (int threads : {1, 2, 8, 24, 64, 80}) {
        ThreadPool pool(threads);
        INFO("requested=" << threads << " achieved=" << pool.Size());
        REQUIRE(pool.Size() == std::min(threads, 256));
        std::vector<float> y(static_cast<std::size_t>(f.shape.out), 0.0f);
        lsxcommon::cpu::moe::ExpertFfn(pool, f.view, f.shape, f.x.data(), 0.5f, 0,
                                      scratch, y.data());
        if (base.empty()) {
            base = y;
        } else {
            REQUIRE(std::memcmp(base.data(), y.data(),
                                base.size() * sizeof(float)) == 0);
        }
    }

    if (!saved.empty()) ::setenv("LSX_CPU_MOE_THREADS", saved.c_str(), 1);
}

TEST_CASE("cpu moe: ExpertFfn accumulates into y instead of overwriting it")
{
    // The device's moe_weighted_sum_kernel accumulates: y already holds the
    // shared expert's result, and every routed expert ADDS to it. A CPU path
    // that overwrote would silently drop the shared expert.
    //
    // (Note what is NOT tested here: "the order of two experts matters". It does
    // not — IEEE addition is commutative, so for two terms a+b == b+a exactly.
    // Order only becomes observable with three or more terms or a non-zero
    // starting accumulator, and the contract that actually matters is the
    // accumulate-vs-overwrite one below.)
    Fixture f(512, 128, 512, Activation::kSiluGated, 41u);
    ThreadPool pool(8);
    ExpertScratch scratch;
    REQUIRE(scratch.Resize(f.shape, 1));

    // Two experts with the same weights but different router coefficients.
    std::vector<float> y(static_cast<std::size_t>(f.shape.out), 0.0f);
    lsxcommon::cpu::moe::ExpertFfn(pool, f.view, f.shape, f.x.data(), 0.25f, 0,
                                   scratch, y.data());
    const std::vector<float> after_first = y;

    lsxcommon::cpu::moe::ExpertFfn(pool, f.view, f.shape, f.x.data(), 0.75f, 0,
                                   scratch, y.data());
    // The second call must have ADDED to the first result, not replaced it.
    bool differs = false;
    for (std::size_t i = 0; i < y.size(); ++i) {
        if (y[i] == after_first[i]) continue;
        differs = true;
        // y_now == y_before + 0.75 * expert, and 0.75*expert == (y_after_0.75).
        break;
    }
    REQUIRE(differs);

    // Starting from a sentinel must keep the sentinel's contribution.
    std::vector<float> with_sentinel(static_cast<std::size_t>(f.shape.out), 100.0f);
    lsxcommon::cpu::moe::ExpertFfn(pool, f.view, f.shape, f.x.data(), 0.25f, 0,
                                   scratch, with_sentinel.data());
    for (std::size_t i = 0; i < with_sentinel.size(); ++i) {
        const float expected = 100.0f + after_first[i];
        INFO("i=" << i);
        REQUIRE(with_sentinel[i] == expected);
    }

    // And the result equals the reference for that coefficient.
    const auto ref = RefExpert(f.view, f.shape, f.x, 0.25);
    INFO("relL2=" << RelL2(after_first, ref));
    REQUIRE(RelL2(after_first, ref) <= 1e-4);   // f32 kernel vs f64 reference
}

TEST_CASE("cpu moe: an aborting pool leaves y untouched for the unwritten rows")
{
    // Phase A is all-or-nothing in practice, but the abort must not publish a
    // half-activated expert into y. With the flag already set, ExpertFfn must
    // return without writing anything.
    Fixture f(512, 128, 512, Activation::kSiluGated, 51u);
    ThreadPool pool(8);
    ExpertScratch scratch;
    REQUIRE(scratch.Resize(f.shape, 1));
    std::vector<float> y(static_cast<std::size_t>(f.shape.out), 7.0f);   // sentinel
    std::atomic<bool> abort{true};
    lsxcommon::cpu::moe::ExpertFfn(pool, f.view, f.shape, f.x.data(), 0.5f, 0,
                                   scratch, y.data(), &abort);
    for (float v : y) REQUIRE(v == 7.0f);
}

TEST_CASE("cpu moe: scratch grows for a wider expert and reports it")
{
    ExpertScratch scratch;
    MoeShape small;
    small.in = 512; small.inter = 128; small.out = 512; small.swiglu_limit = 10.0f;
    small.act = Activation::kSiluGated;
    REQUIRE(scratch.Resize(small, 2));
    const std::size_t small_cap = scratch.mid.size();
    REQUIRE(small_cap == 2u * 128u);

    MoeShape big = small;
    big.inter = 2048;
    REQUIRE(scratch.Resize(big, 8));
    REQUIRE(scratch.mid.size() == 8u * 2048u);

    // Shrinking must not allocate again (the workspace is reused per token).
    REQUIRE(scratch.Resize(small, 2));
    REQUIRE(scratch.mid.size() == 8u * 2048u);
}

namespace {
// Same four-boundary reference, parameterized by the Flash knobs: clamped
// relu2 (clamp*tanh(v/clamp), f16 rounded) and f32 down rows (no f16 round of
// the down projection's output).
std::vector<double> RefExpertFlash(const ExpertView &e, const MoeShape &s,
                                   const std::vector<float> &x, double coeff)
{
    std::vector<float> xmid(static_cast<std::size_t>(s.inter));
    for (int i = 0; i < s.inter; ++i) {
        const float u = lsxcommon::cpu::moe::RoundF16(
            static_cast<float>(RefDot(e.up, x.data(), i)));
        float act;
        if (s.relu2_clamp > 0.0f) {
            const float c = s.relu2_clamp * std::tanh(u / s.relu2_clamp);
            const float r = c > 0.0f ? c : 0.0f;
            act = r * r;
        } else {
            act = lsxcommon::cpu::moe::Relu2(u);
        }
        xmid[static_cast<std::size_t>(i)] = lsxcommon::cpu::moe::RoundF16(act);
    }
    std::vector<double> y(static_cast<std::size_t>(s.out), 0.0);
    for (int h = 0; h < s.out; ++h) {
        const double d = RefDot(e.down, xmid.data(), h);
        y[static_cast<std::size_t>(h)] =
            coeff * (s.down_f32_rows ? d
                                     : static_cast<double>(lsxcommon::cpu::moe::RoundF16(
                                           static_cast<float>(d))));
    }
    return y;
}
} // namespace

TEST_CASE("cpu moe: clamped relu2 matches the device form at clamp 16")
{
    Fixture f(2048, 512, 2048, Activation::kRelu2Ungated, 31u);
    f.shape.relu2_clamp = 16.0f;
    ThreadPool pool(8);
    ExpertScratch scratch;
    REQUIRE(scratch.Resize(f.shape, 1));
    std::vector<float> y(f.shape.out, 0.0f);
    lsxcommon::cpu::moe::ExpertFfn(pool, f.view, f.shape, f.x.data(), 0.5f, 0,
                                  scratch, y.data());
    const auto ref_clamped = RefExpertFlash(f.view, f.shape, f.x, 0.5);
    INFO("relL2(clamped)=" << RelL2(y, ref_clamped));
    REQUIRE(RelL2(y, ref_clamped) <= 5e-4);

    // The clamp is load-bearing: with the unclamped formula the same weights
    // disagree far beyond the bound.
    MoeShape plain = f.shape;
    plain.relu2_clamp = 0.0f;
    const auto ref_plain = RefExpertFlash(f.view, plain, f.x, 0.5);
    std::vector<float> y_plain(f.shape.out, 0.0f);
    ExpertScratch scratch2;
    REQUIRE(scratch2.Resize(plain, 1));
    lsxcommon::cpu::moe::ExpertFfn(pool, f.view, plain, f.x.data(), 0.5f, 0,
                                  scratch2, y_plain.data());
    REQUIRE(RelL2(y, ref_plain) > 1e-3);
    REQUIRE(RelL2(y_plain, ref_clamped) > 1e-3);
}

TEST_CASE("cpu moe: f32 down rows skip the down projection's f16 rounding")
{
    Fixture f(1024, 512, 1024, Activation::kRelu2Ungated, 41u);
    f.shape.relu2_clamp = 16.0f;
    ThreadPool pool(8);
    ExpertScratch scratch;
    REQUIRE(scratch.Resize(f.shape, 1));
    std::vector<float> y_f32(f.shape.out, 0.0f);
    f.shape.down_f32_rows = true;
    lsxcommon::cpu::moe::ExpertFfn(pool, f.view, f.shape, f.x.data(), 0.75f, 0,
                                  scratch, y_f32.data());
    const auto ref_f32 = RefExpertFlash(f.view, f.shape, f.x, 0.75);
    INFO("relL2(f32 rows)=" << RelL2(y_f32, ref_f32));
    REQUIRE(RelL2(y_f32, ref_f32) <= 5e-4);

    MoeShape f16 = f.shape;
    f16.down_f32_rows = false;
    std::vector<float> y_f16(f.shape.out, 0.0f);
    ExpertScratch s2;
    REQUIRE(s2.Resize(f16, 1));
    lsxcommon::cpu::moe::ExpertFfn(pool, f.view, f16, f.x.data(), 0.75f, 0, s2,
                                  y_f16.data());
    const auto ref_f16 = RefExpertFlash(f.view, f16, f.x, 0.75);
    REQUIRE(RelL2(y_f16, ref_f16) <= 5e-4);
    // The two shapes must actually differ on this fixture, or the knob is dead.
    bool differs = false;
    for (int h = 0; h < f.shape.out; ++h)
        if (y_f32[static_cast<std::size_t>(h)] != y_f16[static_cast<std::size_t>(h)])
            differs = true;
    REQUIRE(differs);
    // The f32 output sits closer to the unrounded reference than the f16 one.
    REQUIRE(RelL2(y_f32, ref_f32) < RelL2(y_f16, ref_f32));
}

TEST_CASE("cpu moe: fast_dot is deterministic across pool sizes and within tolerance")
{
    Fixture f(2048, 512, 2048, Activation::kRelu2Ungated, 51u);
    f.shape.relu2_clamp = 16.0f;
    f.shape.down_f32_rows = true;
    f.shape.fast_dot = true;
    const auto ref = RefExpertFlash(f.view, f.shape, f.x, 0.625);
    std::vector<float> first;
    for (int threads : {1, 8, 24}) {
        ThreadPool pool(threads);
        ExpertScratch scratch;
        REQUIRE(scratch.Resize(f.shape, 1));
        std::vector<float> y(f.shape.out, 0.0f);
        lsxcommon::cpu::moe::ExpertFfn(pool, f.view, f.shape, f.x.data(), 0.625f,
                                      0, scratch, y.data());
        INFO("threads=" << threads << " relL2=" << RelL2(y, ref));
        REQUIRE(RelL2(y, ref) <= 5e-4);
        if (first.empty()) {
            first = y;
        } else {
            REQUIRE(std::memcmp(first.data(), y.data(), y.size() * sizeof(float)) == 0);
        }
    }
}

namespace {
// A hook that returns a recognizable constant; used to prove ExpertFfn calls
// the family-supplied host gated activation instead of the built-in form.
float HostGatedConst(float /*g*/, float /*u*/, float limit)
{
    return limit;  // caller passes 0.25f as the limit
}
} // namespace

TEST_CASE("cpu moe: the family's host gated activation hook is honoured")
{
    // GLM's device kernels compute silu as g / (1 + exp(-g)) (division), while
    // GigaChat's compute g * (1 / (1 + exp(-g))). They differ by one f32 ulp,
    // which flips f16 rounding boundaries; the host must reproduce the family's
    // own form. MoeShape::gated_act_host is that hook, and the built-in
    // SwigluLimitElement stays the default when it is null.
    Fixture f(64, 32, 64, Activation::kSiluGated, 7u);
    float calls = 0.0f;
    auto hook = +[](float g, float u, float limit) -> float {
        (void) g; (void) u;
        return limit;
    };
    (void) hook;
    MoeShape hooked = f.shape;
    hooked.swiglu_limit = 0.25f;
    hooked.gated_act_host = &HostGatedConst;
    ThreadPool pool(2);
    ExpertScratch scratch;
    REQUIRE(scratch.Resize(hooked, 1));
    std::vector<float> y(hooked.out, 0.0f);
    lsxcommon::cpu::moe::ExpertFfn(pool, f.view, hooked, f.x.data(), 1.0f, 0,
                                  scratch, y.data());
    // Every mid value is 0.25f -> every down row yields the same dot; compare
    // against the default form on the same inputs: they must differ (the hook
    // replaced the activation).
    MoeShape plain = f.shape;
    plain.swiglu_limit = 0.25f;
    std::vector<float> yp(plain.out, 0.0f);
    ExpertScratch sp;
    REQUIRE(sp.Resize(plain, 1));
    lsxcommon::cpu::moe::ExpertFfn(pool, f.view, plain, f.x.data(), 1.0f, 0, sp,
                                  yp.data());
    bool differs = false;
    for (int h = 0; h < hooked.out; ++h)
        if (y[static_cast<std::size_t>(h)] != yp[static_cast<std::size_t>(h)])
            differs = true;
    (void) calls;
    REQUIRE(differs);
}

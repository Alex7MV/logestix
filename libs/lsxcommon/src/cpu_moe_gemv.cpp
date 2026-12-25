// cpu_moe_gemv.cpp — the host NVFP4 row dot.
//
// Two implementations of ONE expression tree. The AVX-512 form gathers the
// E2M1 nibbles through a 16-float table (a permute, never a branch: the device
// learned this the hard way, nvfp4_codec.h) and keeps two f32 accumulators split
// by block parity, which is what lifted the measured rate from 109 GB/s to
// 252 GB/s on this host. The scalar form computes the same two-accumulator
// parity split in the same k order, so the two agree BIT FOR BIT — that is
// asserted by tests/test_cpu_moe_gemv.cpp, not assumed.
//
// The kernels carry per-function `target("avx512...")` attributes instead of
// relying on -march, because the debug preset builds without -march=znver4 and
// would otherwise fall back to scalar silently. Dispatch asks the tree's ONE
// hardware probe (hw::ActiveCpuTarget()) whether the host has AVX-512; there is
// no CPUID in this file at all, so test_exec_dispatch_guard's single-probe rule
// holds by construction.
#include "lsxcommon/cpu_moe.h"

#include "lsxcommon/hardware_target.h"
#include "nvfp4_scale.h"

#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define LSX_CPU_MOE_X86 1
#endif

namespace lsxcommon {
namespace cpu {
namespace moe {

namespace {

// ── tables, built once from the canonical codecs ──────────────────────────
//
// E2M1 must equal nvfp4_codec.h::E2M1Value for all 16 nibbles. That predicate
// folds the magnitude out of a 32-bit constant as `code * 0.5f` (exact in f32),
// so building the table the same way makes equality structural, not lucky.
struct Tables {
    float e2m1[16];
    float e4m3[256];
    Tables()
    {
        for (int nib = 0; nib < 16; ++nib) {
            const unsigned code =
                (0xC8643210u >> static_cast<unsigned>(nib & 7) * 4u) & 0xFu;
            const float v = static_cast<float>(code) * 0.5f;
            e2m1[nib] = (nib & 8) ? -v : v;
        }
        // The complete unsigned-E4M3 table, subnormals included, straight from
        // the shared codec. 128..255 repeat 0..127: bit 7 is the unsigned
        // hardware type's reserved sign slot and the decoder masks it.
        for (int b = 0; b < 256; ++b)
            e4m3[b] = nvfp4::E4m3ToFloat(static_cast<std::uint8_t>(b & 0x7F));
    }
};

const Tables &T()
{
    static const Tables t;
    return t;
}

bool Avx512Available()
{
#if defined(LSX_CPU_MOE_X86)
    // Asked of the ONE hardware probe in this tree (hardware_target.cpp's
    // CPUID) rather than of a second `__builtin_cpu_supports` here: two probes
    // could disagree about the host they are on, and the disagreement would
    // present as a hybrid that plans a CPU path the kernel cannot run.
    //
    // ActiveCpuTarget() is the HOST's target; ActiveTarget() would be the GPU on
    // a workstation, which is why the distinction exists.
    static const bool ok = [] {
        const auto &cpu = hw::ActiveCpuTarget();
        return cpu.vendor == hw::Vendor::kCpu && cpu.arch.rfind("avx512", 0) == 0;
    }();
    return ok;
#else
    return false;
#endif
}

// ── the device's reduction, replicated ───────────────────────────────────
//
// This is NOT a textbook dot product and it must not be written as one. The
// device kernel (lsx_inference_nvfp4.cu, LsxExpertRowGemv) reduces in a specific
// shape, and any deviation is a rounding difference on every element of every
// expert:
//
//   * the row is walked in 32-ELEMENT CHUNKS, assigned round-robin to 32 lanes:
//     lane L accumulates chunks L, L+32, L+64 ... (`for c = lane; c < chunks;
//     c += 32`), so the partial sums are interleaved, not contiguous;
//   * inside a chunk each lane keeps two accumulators, acc0 for the even
//     element of every nibble pair and acc1 for the odd one, and the final
//     `acc = acc0 + acc1` happens ONCE per lane;
//   * the per-16 E4M3 scale multiplies each element; the GLOBAL scale is applied
//     once at the very end (`v = t * gs`);
//   * the lanes are then combined by a shuffle-down tree with offsets
//     16, 8, 4, 2, 1 — a balanced tree, not a running sum.
//
// Measured on real GigaChat4-708B weights: writing this as a plain sequential
// dot put rel-L2 at 4.8e-3..2.8e-2 against a 1e-3 bound; replicating the shape
// above is what makes the two placements agree at all.
struct DeviceOrderDot {
    float lane[32];

    explicit DeviceOrderDot(float init)
    {
        for (float &v : lane) v = init;
    }

    // The shuffle-down tree: acc[l] += acc[l + off] for off = 16,8,4,2,1.
    float Reduce() const
    {
        float a[32];
        for (int i = 0; i < 32; ++i) a[i] = lane[i];
        for (int off = 16; off > 0; off >>= 1)
            for (int i = 0; i < off; ++i) a[i] += a[i + off];
        return a[0];
    }
};

// Scalar implementation of the shape above (works for any K % 32 == 0).
float DotDeviceOrder(const std::uint8_t *packed, const std::uint8_t *scales,
                     float global_scale, const float *x, int cols)
{
    const float *e2 = T().e2m1;
    const float *e4 = T().e4m3;
    // The device's expert batch requires K % 32 == 0 (LsxExpertRowGemv walks
    // 32-element chunks). A narrower K cannot occur in a real routed expert, so
    // it gets a plain sequential sum and is flagged as outside the contract —
    // better than silently summing zero chunks.
    if (cols % 32 != 0) {
        float acc = 0.0f;
        for (int kb = 0; kb < (cols + 15) / 16; ++kb) {
            const float s = e4[scales[kb]];
            for (int j = 0; j < 8; ++j) {
                const int k = 16 * kb + 2 * j;
                if (k >= cols) break;
                const std::uint8_t byte = packed[8 * kb + j];
                acc += (x[k] * e2[byte & 0xF]) * s;
                if (k + 1 < cols) acc += (x[k + 1] * e2[byte >> 4]) * s;
            }
        }
        return acc * global_scale;
    }
    DeviceOrderDot acc(0.0f);
    const int chunks = cols >> 5;          // 32 elements per chunk
    for (int lane = 0; lane < 32; ++lane) {
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int c = lane; c < chunks; c += 32) {
            const int base = c * 32;
            // Each chunk covers two 16-element scale blocks.
            const float s0 = e4[scales[(base >> 4)]];
            const float s1 = e4[scales[(base >> 4) + 1]];
            for (int b = 0; b < 16; ++b) {
                const float scl = (b < 8) ? s0 : s1;
                const std::uint8_t byte = packed[(base >> 1) + b];
                const int k = base + 2 * b;
                acc0 += (x[k] * e2[byte & 0xF]) * scl;
                acc1 += (x[k + 1] * e2[byte >> 4]) * scl;
            }
        }
        acc.lane[lane] = acc0 + acc1;
    }
    return acc.Reduce() * global_scale;
}

bool Validate(const Proj &p, const float *x, int x_len, int row)
{
    if (!p.ok()) return false;
    if (x == nullptr) return false;
    if (row < 0 || row >= p.rows) return false;
    if (x_len != p.cols) return false;
    return true;
}

// ── IEEE binary16 round-trip, in integer space ────────────────────────────
//
// The device rounds f32 -> __half -> f32 at four points per expert. Doing this
// through <cuda_fp16.h> would drag CUDA into a host TU; doing it approximately
// would move logits more than the parity bound allows. So: exact RNE to the
// half grid, then the exact f32 value of that half (every half is dyadic and
// every half value is representable in f32, so the round trip is exact).

std::uint16_t FloatToHalfBits(float v)
{
    std::uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    const std::uint16_t sign = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
    const std::uint32_t absx = x & 0x7FFFFFFFu;

    if (absx > 0x7F800000u)                       // NaN
        return static_cast<std::uint16_t>(sign | 0x7E00u);
    if (absx >= 0x7F800000u)                      // +-Inf
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    if (absx >= 0x47800000u)                      // >= 2^16: above half's range
        return static_cast<std::uint16_t>(sign | 0x7C00u);

    const int e = static_cast<int>((absx >> 23) & 0xFFu) - 127;
    const std::uint32_t mant = absx & 0x7FFFFFu;

    std::uint16_t body = 0;
    if (e >= -14) {
        // Normal: 23 -> 10 mantissa bits, ties-to-even, carry into the exponent.
        std::uint32_t q = mant >> 13;
        const std::uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
            ++q;
            if (q == 0x400u) {          // carried past the mantissa
                q = 0;
                const int ne = e + 1;
                if (ne > 15) return static_cast<std::uint16_t>(sign | 0x7C00u);
                body = static_cast<std::uint16_t>(((ne + 15) << 10) | q);
                return static_cast<std::uint16_t>(sign | body);
            }
        }
        body = static_cast<std::uint16_t>(((e + 15) << 10) | q);
    } else {
        // Subnormal: |v| = 1.mant * 2^e, and the half subnormal grid is
        // q * 2^-24 with q in [0, 1023]. Round 1.mant*2^e onto that grid.
        const std::uint32_t sig = mant | 0x800000u;      // 24-bit significand
        const int shift = -e - 1;                        // sig * 2^-24 == sig >> shift
        std::uint32_t q = 0;
        if (shift <= 0) {
            q = sig;
        } else if (shift >= 25) {
            q = 0;                                       // below half a quantum
        } else {
            const std::uint32_t rem = sig & ((1u << shift) - 1u);
            q = sig >> shift;
            const std::uint32_t half = 1u << (shift - 1);
            if (rem > half || (rem == half && (q & 1u))) ++q;
        }
        body = static_cast<std::uint16_t>(q);
    }
    return static_cast<std::uint16_t>(sign | body);
}

float HalfBitsToFloat(std::uint16_t h)
{
    const std::uint16_t sign = static_cast<std::uint16_t>(h & 0x8000u);
    const std::uint16_t expo = static_cast<std::uint16_t>((h >> 10) & 0x1Fu);
    const std::uint16_t mant = static_cast<std::uint16_t>(h & 0x3FFu);
    float mag;
    if (expo == 0x1Fu) {
        mag = mant ? std::nanf("") : INFINITY;
    } else if (expo == 0) {
        mag = std::ldexp(static_cast<float>(mant), -24);
    } else {
        mag = std::ldexp(1.0f + static_cast<float>(mant) / 1024.0f,
                         static_cast<int>(expo) - 15);
    }
    return sign ? -mag : mag;
}


#if defined(LSX_CPU_MOE_X86)
// Same reduction as DotDeviceOrder — the 32-lane chunk walk, the acc0/acc1
// element-parity split, the per-16 scale, the global scale at the end and the
// shuffle-down tree. Only the MULTIPLY is vectorized: a chunk's 32 products are
// formed with AVX-512, then added into the lane accumulators in the device's
// order. Using the vector's own reduction would be faster and would stop
// matching the device, which is the one thing this function must not do.
//
// WHY FOUR CHUNKS AT A TIME. One chunk at a time is latency-bound, not
// bandwidth-bound, and the arithmetic order has nothing to do with it: within a
// chunk the 16 even adds (then the 16 odd ones) form a dependency chain through
// ONE accumulator selected by a RUNTIME index (`lane0[c & 31]`). Consecutive
// chunks belong to different lanes, so 64 independent chains exist but the
// compiler cannot see them across an indexed store.
//
// Walking four chunks per step makes the four lanes' accumulators reachable
// through one base pointer at compile-time offsets, so 8 chains run instead of
// 2. Measured on a real GigaChat4-708B up-plane (2048 x 7168), best of three,
// one thread: 5.174 ms -> 2.900 ms, i.e. 2.84 -> 5.06 G element/s. Verified BIT
// IDENTICAL to the one-chunk form on all 2048 rows of that plane before it was
// adopted — the order of every add is untouched, only the interleaving changes.
//
// Grouping by 8 measured SLOWER (3.44 G element/s) than grouping by 4 for the
// single-row DotAvx512 path: the larger group spills the product staging and
// the lane accumulators. Four is the register-fitting point for that path.
// The KP-sliced RowDotLsxGemv below uses its own group-8 instantiation because
// its slices are shorter and the measured trade-off is different; both are
// bit-identical to the scalar per-lane order.
constexpr int kChunkGroup = 4;   // 4 * 32 = one 128-element stride

template <int kGroup>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float DotAvx512T(
    const std::uint8_t *packed, const std::uint8_t *scales, float global_scale,
    const float *x, int cols)
{
    // K % 32 != 0 is outside the device's expert-batch contract (and
    // K % (32 * kGroup) is what the grouped walk needs); defer to the
    // scalar path rather than summing zero chunks or a partial group.
    if (cols % (32 * kGroup) != 0)
        return DotDeviceOrder(packed, scales, global_scale, x, cols);

    const __m512 lut = _mm512_loadu_ps(T().e2m1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int chunks = cols >> 5;

    float lane0[32] = {0};
    float lane1[32] = {0};
    alignas(64) float prod[kGroup][32];

    for (int c = 0; c < chunks; c += kGroup) {
        for (int j = 0; j < kGroup; ++j) {
            const int base = (c + j) * 32;
            const __m128i raw = _mm_loadu_si128(
                reinterpret_cast<const __m128i *>(packed + (base >> 1)));
            const __m128i lo = _mm_and_si128(raw, mask0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            const __m128i nib_lo = _mm_unpacklo_epi8(lo, hi);
            const __m128i nib_hi = _mm_unpackhi_epi8(lo, hi);
            const int sb = base >> 4;

            for (int half = 0; half < 2; ++half) {
                const __m128i idx = (half == 0) ? nib_lo : nib_hi;
                const __m512 w =
                    _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(idx), lut);
                const __m512 xv = _mm512_loadu_ps(x + base + half * 16);
                const __m512 s = _mm512_set1_ps(T().e4m3[scales[sb + half]]);
                _mm512_store_ps(
                    prod[j] + half * 16,
                    _mm512_mul_ps(_mm512_mul_ps(w, xv), s));
            }
        }
        // Chunk c+j belongs to lane (c+j) & 31; with c stepping by 4 the four
        // lanes are consecutive and never wrap inside the array.
        float *p0 = lane0 + (c & 31);
        float *p1 = lane1 + (c & 31);
        for (int j = 0; j < kGroup; ++j) {
            for (int e = 0; e < 32; e += 2) {
                p0[j] += prod[j][e];
                p1[j] += prod[j][e + 1];
            }
        }
    }

    float a[32];
    for (int l = 0; l < 32; ++l) a[l] = lane0[l] + lane1[l];
    for (int off = 16; off > 0; off >>= 1)
        for (int i = 0; i < off; ++i) a[i] += a[i + off];
    return a[0] * global_scale;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float DotAvx512(
    const std::uint8_t *packed, const std::uint8_t *scales, float global_scale,
    const float *x, int cols)
{
    return DotAvx512T<kChunkGroup>(packed, scales, global_scale, x, cols);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float
DotAvx512LsxGemv(const std::uint8_t *packed, const std::uint8_t *scales,
                 float global_scale, const float *x, int cols)
{
    return DotAvx512T<8>(packed, scales, global_scale, x, cols);
}

#endif

} // namespace

const float *E2M1Table() { return T().e2m1; }
const float *E4M3ScaleTable() { return T().e4m3; }

bool HostHasAvx512() { return Avx512Available(); }

bool UsingAvx512Path()
{
#if defined(LSX_CPU_MOE_X86)
    return Avx512Available();
#else
    return false;
#endif
}

float RoundF16(float v) { return HalfBitsToFloat(FloatToHalfBits(v)); }

std::uint16_t HalfBitsFromFloat(float v) { return FloatToHalfBits(v); }

float SwigluLimitElement(float g, float u, float limit)
{
    // gigachat_moe_device_math.h:82, verbatim: the gate is clamped from ABOVE
    // only, the up branch symmetrically.
    if (limit > 0.0f) {
        g = std::fmin(g, limit);
        u = std::fmax(std::fmin(u, limit), -limit);
    }
    // silu EXACTLY as gigachat_moe_device_math.h::Silu computes it:
    //   v * (1 / (1 + exp(-v)))
    // A division by (1 + exp(-v)) is a DIFFERENT rounding from a multiply by its
    // reciprocal, and this runs on every element of every expert. Using the
    // algebraically equivalent form here cost 2.8e-2 rel-L2 on real GigaChat
    // weights and swapped logits rank 2 and 3 — measured, not theorised.
    const float silu = g * (1.0f / (1.0f + std::exp(-g)));
    return silu * u;
}

float Relu2(float v)
{
    const float r = v > 0.0f ? v : 0.0f;
    return r * r;
}

namespace {
#if defined(LSX_CPU_MOE_X86)
// Tolerance-class vector-accumulate reduction (see RowDotFast in cpu_moe.h).
// Every 32-element block is expanded exactly as DotAvx512 does (nibble permute
// through the E2M1 table, per-16 E4M3 scale broadcast), but the products go
// straight into TWO zmm accumulators instead of a staging array read back by
// scalar adds. The addition order is therefore the vector lane order, which is
// the one difference from DotAvx512 — allowed only for the R1 fast path.
// Requires cols % 32 == 0.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float DotFastAvx512(
    const std::uint8_t *packed, const std::uint8_t *scales, float global_scale,
    const float *x, int cols)
{
    const __m512 lut = _mm512_loadu_ps(T().e2m1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int blocks = cols >> 5;
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    for (int b = 0; b < blocks; ++b) {
        const int base = b * 32;
        const __m128i raw =
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(packed + (base >> 1)));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i nlo = _mm_unpacklo_epi8(lo, hi);
        const __m128i nhi = _mm_unpackhi_epi8(lo, hi);
        const int sb = base >> 4;
        const __m512 w0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nlo), lut);
        const __m512 w1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nhi), lut);
        a0 = _mm512_fmadd_ps(_mm512_mul_ps(w0, _mm512_loadu_ps(x + base)),
                             _mm512_set1_ps(T().e4m3[scales[sb]]), a0);
        a1 = _mm512_fmadd_ps(
            _mm512_mul_ps(w1, _mm512_loadu_ps(x + base + 16)),
            _mm512_set1_ps(T().e4m3[scales[sb + 1]]), a1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * global_scale;
}
#endif
} // namespace

bool RowDot(const Proj &p, const float *x, int x_len, int row, float *out)
{
    if (out == nullptr) return false;
    if (!Validate(p, x, x_len, row)) return false;
    const std::size_t rb =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 2;
    const std::size_t rs =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 16;
    // One implementation, deliberately: the device's reduction shape is what the
    // numeric parity depends on, so there is no "fast path" that may round
    // differently. The AVX-512 form below computes the SAME per-lane partials.
#if defined(LSX_CPU_MOE_X86)
    if (Avx512Available()) {
        *out = DotAvx512(p.packed + rb, p.scales + rs, p.global_scale, x, p.cols);
        return true;
    }
#endif
    *out = DotDeviceOrder(p.packed + rb, p.scales + rs, p.global_scale, x, p.cols);
    return true;
}

bool RowDotLsxGemv(const Proj &p, const float *x, int x_len, int row, int kp,
                   float *out)
{
    if (out == nullptr) return false;
    if (!Validate(p, x, x_len, row)) return false;
    if (kp < 1 || (p.cols % (kp * 32)) != 0) return false;
    if (kp == 1) return RowDot(p, x, x_len, row, out);

    const int slice = p.cols / kp;
    const std::size_t row_pack =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 2;
    const std::size_t row_scale =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 16;
    float total = 0.0f;
    for (int s = 0; s < kp; ++s) {
        const std::uint8_t *pk = p.packed + row_pack +
                                 static_cast<std::size_t>(s) * (slice / 2);
        const std::uint8_t *sc = p.scales + row_scale +
                                 static_cast<std::size_t>(s) * (slice / 16);
        const float *xs = x + static_cast<std::size_t>(s) * slice;
        float v = 0.0f;
#if defined(LSX_CPU_MOE_X86)
        if (Avx512Available()) {
            v = DotAvx512LsxGemv(pk, sc, 1.0f, xs, slice);
        } else {
            v = DotDeviceOrder(pk, sc, 1.0f, xs, slice);
        }
#else
        v = DotDeviceOrder(pk, sc, 1.0f, xs, slice);
#endif
        total += v;
    }
    *out = total * p.global_scale;
    return true;
}

float MulNoContract(float a, float b)
{
#if defined(LSX_CPU_MOE_X86)
    return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b)));
#else
    volatile float r = a * b;
    return r;
#endif
}

int BatchGemvKp(int cols, std::int64_t rows)
{
    for (int cand : {8, 4, 2}) {
        if (cols / cand >= 1024 && rows * cand >= 1024) return cand;
    }
    return 1;
}

// The device batched GEMV is compiled -fmad=false. Keep the exact replica
// below from being contracted into FMAs; the rest of this file keeps the
// toolchain's default contraction (the explicit FMA intrinsics in RowDotFast
// are unaffected either way). Scoped so no other dot changes codegen.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
namespace {

// ── the batched routed-GEMV reduction, host form ──────────────────────────
//
// RowDot (above) replicates LsxExpertRowGemv, the legacy per-slot kernel. The
// routed expert path now runs nvfp4_gemv_math.cuh::GemvDotRow, whose reduction
// is DIFFERENT: one accumulator per lane walking its 32-element chunks, two
// plain multiplies and two plain adds per element pair, then a shuffle-down
// tree. lsxcommon_moe_cu is compiled -fmad=false, so contracting these
// multiplies into FMAs would move the last bit of an f16 rounding boundary.
//
// The vector form below decodes eight chunks (eight device lanes) at a time
// with AVX-512 and keeps eight independent scalar accumulator chains, so every
// lane keeps the exact dependency order the silicon executes while the chains
// hide the add latency. It handles whole groups of eight chunks; anything else
// takes the scalar replica, which is the same operation order.
inline float MulRound(float a, float b)
{
#if defined(LSX_CPU_MOE_X86)
    return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b)));
#else
    volatile float r = a * b;
    return r;
#endif
}

float DotGemvRowScalar(const std::uint8_t *packed, const std::uint8_t *scales,
                       float global_scale, const float *x, int cols)
{
    const float *e2 = T().e2m1;
    const float *e4 = T().e4m3;
    const int chunks = cols >> 5;
    alignas(64) float lane_acc[32];
    for (int lane = 0; lane < 32; ++lane) {
        float acc = 0.0f;
        for (int c = lane; c < chunks; c += 32) {
            const int base = c * 32;
            const int sb = c * 2;
            const float sc0 = e4[scales[sb]];
            const float sc1 = e4[scales[sb + 1]];
            const std::uint8_t *pr = packed + (base >> 1);
            for (int b = 0; b < 16; ++b) {
                const float scl = (b < 8) ? sc0 : sc1;
                const std::uint8_t byte = pr[b];
                float p = MulRound(x[base + 2 * b], e2[byte & 0xF]);
                p = MulRound(p, scl);
                acc = acc + p;
                p = MulRound(x[base + 2 * b + 1], e2[byte >> 4]);
                p = MulRound(p, scl);
                acc = acc + p;
            }
        }
        lane_acc[lane] = acc;
    }
    for (int off = 16; off > 0; off >>= 1)
        for (int i = 0; i < off; ++i)
            lane_acc[i] = lane_acc[i] + lane_acc[i + off];
    return MulRound(lane_acc[0], global_scale);
}

#if defined(LSX_CPU_MOE_X86)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float
DotGemvRowAvx512(const std::uint8_t *packed, const std::uint8_t *scales,
                 float global_scale, const float *x, int cols)
{
    const __m512 lut = _mm512_loadu_ps(T().e2m1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int chunks = cols >> 5;
    // One accumulator per device lane, kept across the whole chunk walk so a
    // lane that owns chunks l, l+32, ... sees them in the device's order.
    alignas(64) float acc[32] = {0};
    alignas(64) float prod[8][32];
    // Eight chunks (= eight device lanes) per step: eight independent scalar
    // accumulator chains hide the add latency while every lane still sees its
    // elements in the device's even-then-odd order. The decode is the same
    // vector code as DotAvx512 with the device TU's two rounded multiplies
    // (no FMA contraction).
    for (int c = 0; c < chunks; c += 8) {
        for (int j = 0; j < 8; ++j) {
            const int base = (c + j) * 32;
            const __m128i raw = _mm_loadu_si128(
                reinterpret_cast<const __m128i *>(packed + (base >> 1)));
            const __m128i lo = _mm_and_si128(raw, mask0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            const __m128i nib_lo = _mm_unpacklo_epi8(lo, hi);
            const __m128i nib_hi = _mm_unpackhi_epi8(lo, hi);
            const int sb = base >> 4;
            for (int half = 0; half < 2; ++half) {
                const __m128i idx = (half == 0) ? nib_lo : nib_hi;
                const __m512 w =
                    _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(idx), lut);
                const __m512 xv = _mm512_loadu_ps(x + base + half * 16);
                const __m512 sc = _mm512_set1_ps(T().e4m3[scales[sb + half]]);
                _mm512_store_ps(prod[j] + half * 16,
                                _mm512_mul_ps(_mm512_mul_ps(w, xv), sc));
            }
        }
        const int l0 = (c + 0) & 31, l1 = (c + 1) & 31;
        const int l2 = (c + 2) & 31, l3 = (c + 3) & 31;
        const int l4 = (c + 4) & 31, l5 = (c + 5) & 31;
        const int l6 = (c + 6) & 31, l7 = (c + 7) & 31;
        float a0 = acc[l0], a1 = acc[l1], a2 = acc[l2], a3 = acc[l3];
        float a4 = acc[l4], a5 = acc[l5], a6 = acc[l6], a7 = acc[l7];
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            a0 = a0 + prod[0][2 * b];
            a0 = a0 + prod[0][2 * b + 1];
            a1 = a1 + prod[1][2 * b];
            a1 = a1 + prod[1][2 * b + 1];
            a2 = a2 + prod[2][2 * b];
            a2 = a2 + prod[2][2 * b + 1];
            a3 = a3 + prod[3][2 * b];
            a3 = a3 + prod[3][2 * b + 1];
            a4 = a4 + prod[4][2 * b];
            a4 = a4 + prod[4][2 * b + 1];
            a5 = a5 + prod[5][2 * b];
            a5 = a5 + prod[5][2 * b + 1];
            a6 = a6 + prod[6][2 * b];
            a6 = a6 + prod[6][2 * b + 1];
            a7 = a7 + prod[7][2 * b];
            a7 = a7 + prod[7][2 * b + 1];
        }
        acc[l0] = a0;
        acc[l1] = a1;
        acc[l2] = a2;
        acc[l3] = a3;
        acc[l4] = a4;
        acc[l5] = a5;
        acc[l6] = a6;
        acc[l7] = a7;
    }
    for (int off = 16; off > 0; off >>= 1)
        for (int i = 0; i < off; ++i) acc[i] = acc[i] + acc[i + off];
    return MulRound(acc[0], global_scale);
}
#endif

} // namespace
#if defined(__clang__)
#pragma clang fp contract(on)
#endif

bool RowDotShuffle(const Proj &p, const float *x, int x_len, int row, int kp,
                   float *out)
{
    if (out == nullptr) return false;
    if (!Validate(p, x, x_len, row)) return false;
    if (kp < 1) return false;
    if ((p.cols % (kp * 32)) != 0) {
        // Outside the device batched kernel's contract: the device would not
        // run this shape through the shuffle path (small fixtures included).
        if (kp != 1) return false;
        return RowDotFast(p, x, x_len, row, out);
    }
    const std::size_t rb =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 2;
    const std::size_t rs =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 16;
    const std::uint8_t *pk = p.packed + rb;
    const std::uint8_t *sc = p.scales + rs;
    const int slice = p.cols / kp;
    // One GemvDotRow per KP slice at the device's exact reduction order, each
    // scaled by gs (the warp writes dot*gs), then the KP slice values summed in
    // ascending slice order starting from +0.0f (the leader warp's loop).
    float total = 0.0f;
    for (int j = 0; j < kp; ++j) {
        const int kb = j * slice;
        const std::uint8_t *sp = pk + (kb >> 1);
        const std::uint8_t *ss = sc + (kb >> 4);
        const float *sx = x + kb;
#if defined(LSX_CPU_MOE_X86)
        if (Avx512Available() && (slice % (8 * 32)) == 0) {
            total = total + DotGemvRowAvx512(sp, ss, p.global_scale, sx, slice);
            continue;
        }
#endif
        total = total + DotGemvRowScalar(sp, ss, p.global_scale, sx, slice);
    }
    *out = total;
    return true;
}

bool RowDotFast(const Proj &p, const float *x, int x_len, int row, float *out)
{
    if (out == nullptr) return false;
    if (!Validate(p, x, x_len, row)) return false;
    const std::size_t rb =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 2;
    const std::size_t rs =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 16;
#if defined(LSX_CPU_MOE_X86)
    if (Avx512Available() && (p.cols % 32) == 0 && (x_len % 32) == 0) {
        *out = DotFastAvx512(p.packed + rb, p.scales + rs, p.global_scale, x,
                             p.cols);
        return true;
    }
#endif
    *out = DotDeviceOrder(p.packed + rb, p.scales + rs, p.global_scale, x, p.cols);
    return true;
}

bool RowDotScalarForTest(const Proj &p, const float *x, int x_len, int row,
                         float *out)
{
    if (out == nullptr) return false;
    if (!Validate(p, x, x_len, row)) return false;
    const std::size_t rb =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 2;
    const std::size_t rs =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 16;
    *out = DotDeviceOrder(p.packed + rb, p.scales + rs, p.global_scale, x, p.cols);
    return true;
}

} // namespace moe
} // namespace cpu
} // namespace lsxcommon

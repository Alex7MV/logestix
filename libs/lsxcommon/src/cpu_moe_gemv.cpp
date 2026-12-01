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

// ── the scalar expression tree ───────────────────────────────────────────
float DotScalar(const std::uint8_t *packed, const std::uint8_t *scales,
                float global_scale, const float *x, int cols)
{
    const float *e2 = T().e2m1;
    const float *e4 = T().e4m3;
    float a0 = 0.0f, a1 = 0.0f;
    for (int kb = 0; kb < cols / 16; ++kb) {
        const float s = e4[scales[kb]] * global_scale;
        for (int j = 0; j < 8; ++j) {
            const std::uint8_t byte = packed[8 * kb + j];
            const int k = 16 * kb + 2 * j;
            // (w * s) * x, exactly the vector form's tree. Writing (w * x) * s
            // here instead would be a DIFFERENT rounding, and the two paths
            // would stop agreeing bit for bit — which the determinism claim
            // depends on.
            const float p0 = (e2[byte & 0xF] * s) * x[k];
            const float p1 = (e2[byte >> 4] * s) * x[k + 1];
            if (kb & 1) {
                a1 += p0;
                a1 += p1;
            } else {
                a0 += p0;
                a0 += p1;
            }
        }
    }
    return a0 + a1;
}

#if defined(LSX_CPU_MOE_X86)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))) float DotAvx512(
    const std::uint8_t *packed, const std::uint8_t *scales, float global_scale,
    const float *x, int cols)
{
    const __m512 lut = _mm512_loadu_ps(T().e2m1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();

    const int blocks = cols / 16;
    for (int kb = 0; kb < blocks; ++kb) {
        // 8 bytes hold 16 nibbles. Interleave the two nibble halves as BYTES
        // (unpacklo_epi8 works on one 128-bit register, so byte order is
        // elements 0,1,2,...; the epi16 form would interleave per 128-bit half
        // and scramble the order).
        const __m128i raw = _mm_loadl_epi64(
            reinterpret_cast<const __m128i *>(packed + 8 * static_cast<size_t>(kb)));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i nibbles = _mm_unpacklo_epi8(lo, hi);

        const __m512i idx = _mm512_cvtepu8_epi32(nibbles);
        const __m512 w = _mm512_permutexvar_ps(idx, lut);

        const __m512 s = _mm512_mul_ps(_mm512_set1_ps(T().e4m3[scales[kb]]),
                                       _mm512_set1_ps(global_scale));
        const __m512 xv = _mm512_loadu_ps(x + 16 * static_cast<size_t>(kb));
        const __m512 p = _mm512_mul_ps(_mm512_mul_ps(w, s), xv);
        if (kb & 1) a1 = _mm512_add_ps(a1, p);
        else a0 = _mm512_add_ps(a0, p);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
}
#endif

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

float SwigluLimitElement(float g, float u, float limit)
{
    // gigachat_moe_device_math.h:82, verbatim: the gate is clamped from ABOVE
    // only, the up branch symmetrically.
    if (limit > 0.0f) {
        g = std::fmin(g, limit);
        u = std::fmax(std::fmin(u, limit), -limit);
    }
    const float silu = g / (1.0f + std::exp(-g));
    return silu * u;
}

float Relu2(float v)
{
    const float r = v > 0.0f ? v : 0.0f;
    return r * r;
}

bool RowDot(const Proj &p, const float *x, int x_len, int row, float *out)
{
    if (out == nullptr) return false;
    if (!Validate(p, x, x_len, row)) return false;
    const std::size_t rb =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 2;
    const std::size_t rs =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(p.cols) / 16;
#if defined(LSX_CPU_MOE_X86)
    if (Avx512Available()) {
        *out = DotAvx512(p.packed + rb, p.scales + rs, p.global_scale, x, p.cols);
        return true;
    }
#endif
    *out = DotScalar(p.packed + rb, p.scales + rs, p.global_scale, x, p.cols);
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
    *out = DotScalar(p.packed + rb, p.scales + rs, p.global_scale, x, p.cols);
    return true;
}

} // namespace moe
} // namespace cpu
} // namespace lsxcommon

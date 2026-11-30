// lsx_gemm_w8a16.cu — the `int8-w8a16` profile's prefill GEMM.
//
// y[seq, N] = x[seq, K] · (W[N, K] · scale[N])ᵀ
//
// Numeric shape of the problem, because it decides the whole kernel: GA10x has
// no mixed s8 × f16 tensor-core instruction. W8A16 is a STORAGE win — a quarter
// of bf16's bytes — not a compute win. So the weight tile is dequantized to f16
// in shared memory and the arithmetic is the ordinary 16-bit MMA
// `mma.sync.aligned.m16n8k16` with an f32 accumulator. Activations are never
// quantized; the error is bounded by per-channel weight rounding (the f16 tile)
// plus the hardware's f32 accumulation order.
//
// Geometry (fixed, and identical on sm_86, sm_87 and sm_120):
//   block: 256 threads = 8 warps, tiles M=64, N=64, K=32
//   warp:  4 warps down M x 2 warps across N -> 16 rows x 32 cols per warp
//   smem:  A[64][32] f16 (4 KB) + Wi[64][32] i8 (2 KB) + B[64][32] f16 (4 KB)
//          = 10 KB, comfortably inside the 99 KB sm_86 tier that also has to
//          serve the 163 KB sm_87 tier (one binary, one tile, one numeric path).
//
// Staging uses cp.async (sm_80+), which this tree already relies on in
// lsx_tc_gemm.cu. There is no TMA, no mbarrier and no tcgen05: none of them
// exist on GA10x.

#include "lsxcommon/lsx_tc_gemm.h"

#include "lsxcommon/exec_dispatch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace lsxcommon {
namespace lsx_tc {

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kTileM = 64;
constexpr int kTileN = 64;
constexpr int kTileK = 32;
constexpr int kMmaM = 16;
constexpr int kMmaN = 8;
constexpr int kMmaK = 16;
// 4 warps down M (16 rows each), 2 across N (32 cols each).
constexpr int kWarpRows = kTileM / (kWarps / 2);   // 16
constexpr int kWarpCols = kTileN / 2;              // 32
constexpr int kNFrags = kWarpCols / kMmaN;         // 4

// The dispatcher is the authority: if it says this target has no W8A16 GEMM, or
// its shared-memory tier is smaller than this kernel's tile, refuse here rather
// than launch something that only fits one card.
constexpr int kSmemBytes =
    kTileM * kTileK * (int)sizeof(__half) +          // A
    kTileN * kTileK * (int)sizeof(int8_t) +          // Wi (staged codes)
    kTileN * kTileK * (int)sizeof(__half);           // B (dequantized)

__device__ __forceinline__ uint32_t PackHalf2(const __half lo, const __half hi)
{
    return (uint32_t)__half_as_ushort(lo) |
           ((uint32_t)__half_as_ushort(hi) << 16);
}

// 32-bit (two adjacent f16) shared-memory load: exactly the pair an MMA fragment
// wants, in the order the fragments are documented.
__device__ __forceinline__ uint32_t Load32(const __half *p)
{
    return *reinterpret_cast<const uint32_t *>(p);
}

// D = A(16x16, row-major, f16) * B(16x8, col-major, f16) + C, f32 accumulate.
// A is 4 .b32 registers (8 halves), B is 2 .b32 (4 halves), C/D are 4 .f32.
// Fragment layout (PTX ISA 9.7.15, Ampere reference §A4): groupID = laneid >> 2,
// threadID_in_group = laneid % 4;
//   a0,a1 = A[groupID][2*tig + 0,1]      a2,a3 = A[groupID+8][2*tig + 0,1]
//   a4,a5 = A[groupID][2*tig + 8,9]      a6,a7 = A[groupID+8][2*tig + 8,9]
//   b0,b1 = B[2*tig + 0,1][groupID]      b2,b3 = B[2*tig + 8,9][groupID]
//   c0,c1 = C[groupID][2*tig + 0,1]      c2,c3 = C[groupID+8][2*tig + 0,1]
__device__ __forceinline__ void MmaM16N8K16(float *c, const uint32_t *a,
                                            const uint32_t *b)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// cp.async with a 16-byte transfer requires BOTH addresses 16-byte aligned
// (PTX ISA: the .cg/.ca forms are alignment-checked, and a misaligned one is
// undefined, not "slow"). The shared-memory side is by construction; the global
// side depends on the row stride, so the caller asks.
__device__ __forceinline__ bool Aligned16(const void *p)
{
    return (reinterpret_cast<uintptr_t>(p) & 0xF) == 0;
}

__device__ __forceinline__ void CpAsync16(void *smem, const void *gmem)
{
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst),
                 "l"(gmem));
}

__device__ __forceinline__ void CpAsyncCommitWaitAll()
{
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
}

template <typename XT>
__device__ __forceinline__ __half ToHalf(const XT v);

template <>
__device__ __forceinline__ __half ToHalf<__half>(const __half v)
{
    return v;
}
template <>
__device__ __forceinline__ __half ToHalf<__nv_bfloat16>(const __nv_bfloat16 v)
{
    // bf16's 8-bit mantissa is a subset of f16's 11-bit one, so for the value
    // range activations occupy this is exact — no rounding is introduced here.
    return __float2half_rn(__bfloat162float(v));
}

// ── One tile iteration: stage K=32 of A and W, dequantize, MMA ─────────────
template <typename XT>
__global__ void W8A16GemmKernel(const int8_t *__restrict__ w,
                                const float *__restrict__ w_scale,
                                const XT *__restrict__ x, int seq, int K, int N,
                                __half *__restrict__ y, bool accumulate)
{
    __shared__ __half s_a[kTileM][kTileK];
    __shared__ int8_t s_w[kTileN][kTileK];
    __shared__ __half s_b[kTileN][kTileK];

    const int m0 = blockIdx.y * kTileM;   // this block's first row of x
    const int n0 = blockIdx.x * kTileN;   // this block's first column of y
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp >> 1;          // 0..3 -> rows
    const int warp_n = warp & 1;           // 0..1 -> cols
    const int gid = lane >> 2;             // groupID
    const int tig = lane & 3;              // thread in group

    float acc[kNFrags][4];
    for (int f = 0; f < kNFrags; ++f)
        for (int i = 0; i < 4; ++i) acc[f][i] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kTileK) {
        // ── stage the activation tile: 64 rows x 32 halves = 256 x 16 B ──
        {
            const int seg = tid;                 // one 16-byte segment each
            const int row = seg >> 2;            // 8 halves per segment
            const int quad = seg & 3;            // 4 segments per 32-wide row
            const int m = m0 + row;
            const int kk = k0 + quad * 8;
            const XT *src = m < seq ? x + (int64_t)m * K + kk : nullptr;
            if (src != nullptr && kk + 8 <= K && Aligned16(src)) {
                CpAsync16(&s_a[row][quad * 8], src);
            } else {
                for (int i = 0; i < 8; ++i) {
                    const int kx = kk + i;
                    s_a[row][quad * 8 + i] =
                        (m < seq && kx < K)
                            ? ToHalf<XT>(x[(int64_t)m * K + kx])
                            : __float2half_rn(0.0f);
                }
            }
        }
        // ── stage the int8 weight tile: 64 rows x 32 bytes = 128 x 16 B ──
        if (tid < (kTileN * kTileK) / 16) {
            const int seg = tid;
            const int row = seg >> 1;            // 32 bytes = 2 segments
            const int half = seg & 1;
            const int n = n0 + row;
            const int kk = k0 + half * 16;
            const int8_t *wsrc = n < N ? w + (int64_t)n * K + kk : nullptr;
            if (wsrc != nullptr && kk + 16 <= K && Aligned16(wsrc)) {
                CpAsync16(&s_w[row][half * 16], wsrc);
            } else {
                for (int i = 0; i < 16; ++i) {
                    const int kx = kk + i;
                    s_w[row][half * 16 + i] =
                        (n < N && kx < K) ? w[(int64_t)n * K + kx] : (int8_t)0;
                }
            }
        }
        CpAsyncCommitWaitAll();
        __syncthreads();

        // ── dequantize: s_b[n][k] = code * scale[n], in f16 ──
        for (int idx = tid; idx < kTileN * kTileK; idx += kThreads) {
            const int n = idx >> 5;              // kTileK == 32
            const int k = idx & 31;
            const int gn = n0 + n;
            const float scale = gn < N ? w_scale[gn] : 0.0f;
            s_b[n][k] = __float2half_rn((float)s_w[n][k] * scale);
        }
        __syncthreads();

        // ── MMA over the K tile, in two k=16 steps ──
        for (int ks = 0; ks < kTileK / kMmaK; ++ks) {
            const int c0 = ks * kMmaK;
            uint32_t a[4];
            const int ra = warp_m * kWarpRows;
            a[0] = Load32(&s_a[ra + gid][c0 + 2 * tig]);
            a[1] = Load32(&s_a[ra + gid + 8][c0 + 2 * tig]);
            a[2] = Load32(&s_a[ra + gid][c0 + 2 * tig + 8]);
            a[3] = Load32(&s_a[ra + gid + 8][c0 + 2 * tig + 8]);
            for (int f = 0; f < kNFrags; ++f) {
                const int rn = warp_n * kWarpCols + f * kMmaN + gid;
                uint32_t b[2];
                b[0] = Load32(&s_b[rn][c0 + 2 * tig]);
                b[1] = Load32(&s_b[rn][c0 + 2 * tig + 8]);
                MmaM16N8K16(acc[f], a, b);
            }
        }
        __syncthreads();
    }

    // ── epilogue: C[16 x 8] per fragment into y[seq, N] ──
    for (int f = 0; f < kNFrags; ++f) {
        const int col = n0 + warp_n * kWarpCols + f * kMmaN + 2 * tig;
        const int row0 = m0 + warp_m * kWarpRows + gid;
        const int row1 = row0 + 8;
        for (int i = 0; i < 2; ++i) {
            const int c = col + i;
            if (c < N) {
                if (row0 < seq) {
                    const int64_t o = (int64_t)row0 * N + c;
                    float v = acc[f][i];
                    if (accumulate) v += __half2float(y[o]);
                    y[o] = __float2half_rn(v);
                }
                if (row1 < seq) {
                    const int64_t o = (int64_t)row1 * N + c;
                    float v = acc[f][2 + i];
                    if (accumulate) v += __half2float(y[o]);
                    y[o] = __float2half_rn(v);
                }
            }
        }
    }
}

} // namespace

cudaError_t RunW8A16Gemm(cudaStream_t stream, const int8_t *w,
                          const float *w_scale, const void *x, int seq, int K,
                          int N, gemv::LxDtype x_dtype, __half *y,
                          bool accumulate)
{
    if (w == nullptr || w_scale == nullptr || x == nullptr || y == nullptr)
        return cudaErrorInvalidValue;
    if (seq <= 0 || K <= 0 || N <= 0) return cudaErrorInvalidValue;

    const exec::ExecPlan &plan = exec::ActiveExecPlan();
    if (!plan.int8_gemm_w8a16) return cudaErrorNotSupported;
    // One binary serves both Ampere tiers, so the tile must fit the smaller one.
    if (plan.smem_per_block_bytes > 0 && plan.smem_per_block_bytes < kSmemBytes)
        return cudaErrorNotSupported;

    const dim3 grid((N + kTileN - 1) / kTileN, (seq + kTileM - 1) / kTileM);
    switch (x_dtype) {
    case gemv::LxDtype::kF16:
        W8A16GemmKernel<__half><<<grid, kThreads, 0, stream>>>(
            w, w_scale, static_cast<const __half *>(x), seq, K, N, y,
            accumulate);
        break;
    case gemv::LxDtype::kBF16:
        W8A16GemmKernel<__nv_bfloat16><<<grid, kThreads, 0, stream>>>(
            w, w_scale, static_cast<const __nv_bfloat16 *>(x), seq, K, N, y,
            accumulate);
        break;
    default:
        // F32 activations are not a path this profile has: converting them to
        // the 16-bit tile here would silently change the arithmetic.
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

} // namespace lsx_tc
} // namespace lsxcommon

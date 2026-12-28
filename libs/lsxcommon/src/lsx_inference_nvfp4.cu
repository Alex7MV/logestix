// Model-neutral NVFP4 inference layer (see lsx_inference_nvfp4.h).
// Extracted from qwen_inference.cu (model-independence split, 2026-09):
// the GEMM kernels, the seq==1 streaming GEMV and the kernel-routing
// toggles serve several model families and live under lsxcommon::lsx_nvfp4.
#include "lsxcommon/lsx_inference_nvfp4.h"

#include <atomic>
#include <cstdlib>
#include <memory>

#include "nvfp4_codec.h"
#include "nvfp4_gemv_math.cuh"
#include "lsxcommon/lsx_tc_gemm.h"

namespace lsxcommon {
namespace lsx_nvfp4 {

static std::atomic<bool> g_lsx_tc_fast_math{false};
static std::atomic<bool> g_lsx_seq1_gemv{false};
static std::atomic<bool> g_lsx_bit_exact{false};

void SetLsxTcFastMath(bool on)
{
    g_lsx_tc_fast_math.store(on, std::memory_order_relaxed);
}

bool LsxTcFastMath()
{
    return g_lsx_tc_fast_math.load(std::memory_order_relaxed);
}

void SetLsxSeq1Gemv(bool on)
{
    g_lsx_seq1_gemv.store(on, std::memory_order_relaxed);
}

bool LsxSeq1Gemv()
{
    return g_lsx_seq1_gemv.load(std::memory_order_relaxed);
}

void SetLsxBitExactMode(bool on)
{
    g_lsx_bit_exact.store(on, std::memory_order_relaxed);
}

bool LsxBitExactMode()
{
    return g_lsx_bit_exact.load(std::memory_order_relaxed);
}

static std::atomic<int64_t> g_lsx_gemv_max_bytes{int64_t{32} << 20};
static std::atomic<bool> g_lsx_gemv_large{false};
static std::atomic<bool> g_lsx_dual_stream{true};

void SetLsxGemmMaxMib(int mib)
{
    if (mib > 0)
        g_lsx_gemv_max_bytes.store(int64_t{mib} << 20,
                                   std::memory_order_relaxed);
}

int LsxGemmMaxMib()
{
    return static_cast<int>(g_lsx_gemv_max_bytes.load(
               std::memory_order_relaxed) >> 20);
}

void SetLsxGemmLarge(bool on)
{
    g_lsx_gemv_large.store(on, std::memory_order_relaxed);
}

bool LsxGemmLarge()
{
    return g_lsx_gemv_large.load(std::memory_order_relaxed);
}

int LsxGemmLargeEnvState()
{
    static const int s = [] {
        const char *v = std::getenv("LSX_GEMV_LARGE");
        return v ? (v[0] == '0' ? -1 : 1) : 0;
    }();
    return s;
}

bool LsxGemmLargeActive()
{
    const int env = LsxGemmLargeEnvState();
    return env == 1 ||
           (env == 0 && g_lsx_gemv_large.load(std::memory_order_relaxed));
}

void SetLsxDualStreamStaging(bool on)
{
    g_lsx_dual_stream.store(on, std::memory_order_relaxed);
}

bool LsxDualStreamStaging()
{
    return g_lsx_dual_stream.load(std::memory_order_relaxed);
}

namespace {

// Shared NVFP4 decode primitives (nvfp4_codec.h).
using gpu::nvfp4::E2M1Value;
using gpu::nvfp4::E4M3ScaleToFloat;

__global__ void lsx_nvfp4_gemm_kernel(
    const __half *__restrict__ x, const uint8_t *__restrict__ packed, const uint8_t *__restrict__ scales,
    float global_scale, __half *__restrict__ y, int seq, int K, int N, bool acc_in)
{
    const int64_t total = (int64_t)seq * N;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int n = (int)(idx % N);
    const int t = (int)(idx / N);

    const __half *xrow = x + (int64_t)t * K;

    float acc = acc_in ? __half2float(y[idx]) : 0.0f;
    for (int k = 0; k < K; ++k) {
        // NVFP4 layout: element e lives at byte e>>1, low nibble if even,
        // high nibble if odd; scale is per-16 elements (e>>4).
        const int64_t e = (int64_t)n * K + k;
        const uint8_t byte = packed[e >> 1];
        const uint8_t nib = (e & 1) ? (byte >> 4) : (byte & 0x0F);
        const float scl = E4M3ScaleToFloat(scales[e >> 4]) * global_scale;
        acc += __half2float(xrow[k]) * E2M1Value(nib) * scl;
    }
    y[idx] = __float2half(acc);
}

// Tile NVFP4 dense GEMM: block computes a [BM x BN*VPT] output tile for one
// token tile. X rows and the NVFP4-dequantized weight rows are staged in
// shared memory once per K-block; E8M0 scales are decoded once per 16
// elements. Threads == BM * BN; each thread owns VPT output columns
// (n = n0 + v*BN + bn), i.e. VPT independent accumulator chains (audit F-01:
// the single-chain variant is latency-bound at ~18 GB/s effective BW with
// zero register pressure). Bit-exact by construction: every output element
// keeps the identical BK-chunked sequential accumulation order regardless of
// VPT.
template <int BM, int BN, int BK, int VPT>
__global__ void lsx_nvfp4_gemm_tile_kernel(
    const __half *__restrict__ x, const uint8_t *__restrict__ packed, const uint8_t *__restrict__ scales,
    float global_scale, __half *__restrict__ y, int seq, int K, int N, bool acc_in)
{
    static_assert(BM * BN == 256, "one thread per output element row/col pair");

    // Audit F-01 (measured): reading kE2M1Table straight from __constant__
    // serializes 16-way inside the staging loop because adjacent threads
    // decode different nibbles, and constant-cache broadcast only covers
    // warp-uniform addresses. Mirror the table into shared memory once per
    // block: identical float values, so results stay bit-exact.
    __shared__ float sE2M1[16];
    __shared__ __half sX[BM][BK];
    __shared__ __half sW[BN * VPT][BK];
    if (threadIdx.x < 16) sE2M1[threadIdx.x] = E2M1Value(threadIdx.x);
    __syncthreads();
    const int m0 = blockIdx.x * BM;      // token tile
    const int n0 = blockIdx.y * BN * VPT; // output-column tile
    const int bi = threadIdx.x;          // 0 .. BM*BN-1
    const int bm = bi / BN;              // token index within tile
    const int bn = bi % BN;              // base output-column index within tile

    const int t = m0 + bm;

    float acc[VPT];
#pragma unroll
    for (int v = 0; v < VPT; ++v) {
        const int n = n0 + v * BN + bn;
        acc[v] = (acc_in && t < seq && n < N)
                     ? __half2float(y[(int64_t)t * N + n])
                     : 0.0f;
    }

    // Audit F-01 (measured): the chunk loop is latency-serialized — each
    // iteration's global loads only start after the previous iteration's FMAs
    // and barriers complete (~3.7 us/chunk x K/BK chunks ~= observed kernel
    // time). Prefetch the next chunk's RAW BYTES into registers while the
    // current chunk computes; values and accumulation order are unchanged, so
    // results stay bit-exact.
    constexpr int TPB = BM * BN;
    constexpr int W_PER_T = (BN * VPT * BK) / TPB;
    constexpr int X_PER_T = (BM * BK) / TPB;

    uint8_t rW_byte[W_PER_T], rW_scale[W_PER_T];
    uint16_t rX_bits[X_PER_T];

    auto load_chunk = [&](int kb) {
#pragma unroll
        for (int j = 0; j < W_PER_T; ++j) {
            const int i = bi + j * TPB;
            const int w_bn = i / BK, kk = i % BK;
            const int n = n0 + w_bn;
            rW_byte[j] = 0;
            rW_scale[j] = 0;
            if (n < N && kb + kk < K) {
                const int64_t e = (int64_t)n * K + (kb + kk);
                rW_byte[j] = packed[e >> 1];
                rW_scale[j] = scales[e >> 4];
            }
        }
#pragma unroll
        for (int j = 0; j < X_PER_T; ++j) {
            const int i = bi + j * TPB;
            const int x_bm = i / BK, kk = i % BK;
            const int tt = m0 + x_bm;
            const __half hv = (tt < seq && kb + kk < K)
                                  ? x[(int64_t)tt * K + (kb + kk)]
                                  : __float2half(0.0f);
            rX_bits[j] = __half_as_ushort(hv);
        }
    };
    auto store_chunk = [&](int kb) {
#pragma unroll
        for (int j = 0; j < W_PER_T; ++j) {
            const int i = bi + j * TPB;
            const int w_bn = i / BK, kk = i % BK;
            const int n = n0 + w_bn;
            float wv = 0.0f;
            if (n < N && kb + kk < K) {
                const uint8_t byte = rW_byte[j];
                const uint8_t nib = ((kb + kk) & 1) ? (byte >> 4) : (byte & 0x0F);
                const float scl =
                    E4M3ScaleToFloat(rW_scale[j]) * global_scale;
                wv = sE2M1[nib] * scl;
            }
            sW[w_bn][kk] = __float2half(wv);
        }
#pragma unroll
        for (int j = 0; j < X_PER_T; ++j) {
            const int i = bi + j * TPB;
            sX[i / BK][i % BK] = __ushort_as_half(rX_bits[j]);
        }
    };

    load_chunk(0);
    store_chunk(0);
    __syncthreads();

    for (int kb = 0; kb < K; kb += BK) {
        const bool has_next = (kb + BK < K);
        if (has_next) load_chunk(kb + BK);   // global latency overlaps compute

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float xv = __half2float(sX[bm][kk]);
#pragma unroll
            for (int v = 0; v < VPT; ++v)
                acc[v] += xv * __half2float(sW[v * BN + bn][kk]);
        }

        __syncthreads();                     // all threads done reading smem
        if (has_next) store_chunk(kb + BK);  // refill the same buffers
        __syncthreads();
    }

#pragma unroll
    for (int v = 0; v < VPT; ++v) {
        const int n = n0 + v * BN + bn;
        if (t < seq && n < N)
            y[(int64_t)t * N + n] = __float2half(acc[v]);
    }
}

// ── seq==1 weight-streaming NVFP4 GEMV (round-18 decode lever) ──────────────
// At seq==1 every NVFP4 GEMM degenerates into a batch of dot products over
// rows of W. Both the 16x16x32 tile kernel and the TC-MMA decode kernel
// stage weight slabs through shared memory; with a single activation row
// that staging throttles effective bandwidth to ~30 GB/s against a
// multi-TB/s DRAM ceiling. This kernel streams packed E2M1 nibbles straight
// from global memory with coalesced uint4 loads (32 elements per lane load)
// -- no shared-memory slab, no MMA, no cp.async pipeline.
//
// K parallelism: one warp owns a [1024/KP .. ]-element K-slice of one output
// row; per-row partials meet in shared memory and are summed in slice order
// by lane 0 (fixed partitioning + fixed order => run-to-run bit-stable).
// One load for either output element type, so the accumulate paths above can be
// written once.
template <typename YT>
__device__ __forceinline__ float YtLoad(YT v)
{
    if constexpr (std::is_same<YT, float>::value)
        return v;
    else
        return __half2float(v);
}

// Warp reduction uses __shfl_down_sync only.
//
// Host contract: seq==1 fast-math dispatch only; requires K % 32 == 0
// (16 B alignment of every packed row) and K % 16 == 0 so scale blocks never
// straddle rows. Numeric class: FP32 accumulate, k-order free -- tolerance
// vs the scalar path exactly like the TC fast-math routes (see
// nvidia-cuda-docs MCP, NVFP4 §1 decode semantics; docs/NVIDIA_DOCS.md).
// YT is the output element type: __half for every historical caller, float for
// RunLsxNvfp4GemmSeq1GemmVF32. The float form exists because a caller whose next
// kernel wants F32 otherwise pays a whole elementwise conversion launch per GEMV
// - 1.84 us of launch floor on this machine, 244 of them per Xing decode token.
// It also drops the F16 rounding of the GEMV result, so it is a tolerance-class
// variant (more accurate, not bit-identical).
// TWO_VIEWS: two projections that share ONE input row but live in separate
// weight tensors (an MLA q_a + kv_a pair). Rows >= split_rows read packed2 /
// scales2 at scale gs2 and write y2. Defaulted off, so every existing
// instantiation keeps its exact argument list and its exact arithmetic - the
// selection only exists where it is asked for.
template <typename YT, int KP, bool TWO_VIEWS = false>
__global__ void lsx_nvfp4_gemv_kernel(
    const __half *__restrict__ x,
    const uint8_t *__restrict__ packed,
    const uint8_t *__restrict__ scales,
    float global_scale, float global_scale_up, int n_half,
    YT *__restrict__ y,
    int K, int N, bool acc_in,
    const uint8_t *__restrict__ packed2 = nullptr,
    const uint8_t *__restrict__ scales2 = nullptr, int split_rows = 0,
    float gs2 = 0.0f, YT *__restrict__ y2 = nullptr)
{
    constexpr int WARPS = 8;
    constexpr int ROWS = WARPS / KP;
    static_assert(ROWS >= 1 && KP <= WARPS);
    __shared__ float sp[WARPS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // No early return below: the __syncthreads() in the partial-sum merge
    // must be reached uniformly by all threads of the block.
    float acc = 0.0f;
    const int row = blockIdx.x * ROWS + (warp / KP);
    // Per-row global scale: gate/up pair packs scale rows [0, n_half) with
    // global_scale and rows [n_half, N) with global_scale_up; plain launches
    // pass n_half == N so every row uses global_scale (unchanged behavior).
    // Per-row weight selection. `wrow`/`srow` are hoisted out of the row body so
    // the inner loop is untouched: a row's dot product is the same k-order over
    // the same bytes whichever view it came from.
    const bool second = TWO_VIEWS && row >= split_rows;
    const uint8_t *pk = second ? packed2 : packed;
    const uint8_t *sc = second ? scales2 : scales;
    const float row_scale =
        second ? gs2 : ((row < n_half) ? global_scale : global_scale_up);
    if (row < N) {
        const int r = second ? row - split_rows : row;
        const int k_half = K >> 1;
        const uint8_t *wrow = pk + static_cast<int64_t>(r) * k_half;
        const uint8_t *srow = sc + static_cast<int64_t>(r) * (K >> 4);
        const int kb = (K / KP) * (warp % KP);       // slice base element
        const uint4 *wv = reinterpret_cast<const uint4 *>(wrow + (kb >> 1));
        const int chunks = (K / KP) >> 5;            // 32-element units
        // Two independent accumulator chains (ILP x2), merged in fixed
        // order -- run-to-run deterministic. NOTE: keep this the plain
        // 2-chain loop. An ILP4 strata variant (4 accs, 64-chunk windows)
        // measured ~7% WORSE end-to-end on MoE models (qwen3.5/3.6, gemma:
        // 134.8 -> 125 t/s, bisected 2026-09-13): expert rows are short
        // (chunks ~ 16 at K=512), where the extra loop/break machinery
        // costs more than the ILP buys. Large deep-K dense shapes use the
        // dedicated warp-per-row kernel instead (K >= 4096 gate).
        float acc0 = 0.0f, acc1 = 0.0f;
        // Guards the uint4 loads below: 16-byte alignment (uint4), not the
        // 4-byte __half2 alignment. xb is a multiple of 32 halves (64 bytes),
        // so 16-byte alignment of x transfers to x + xb.
        const bool x_vec =
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
        for (int c = lane; c < chunks; c += 32) {
            const uint4 pw = wv[c];
            const uint8_t *pb = reinterpret_cast<const uint8_t *>(&pw);
            // One 32-element chunk spans two per-16 scale blocks:
            // elements 0..15 of the chunk -> srow[sb], 16..31 -> sb+1.
            // Byte j of the packed word holds elements 2j (low nibble)
            // and 2j+1 (high nibble).
            const int sb = (kb >> 4) + 2 * c;
            const float sc0 = E4M3ScaleToFloat(srow[sb]);
            const float sc1 = E4M3ScaleToFloat(srow[sb + 1]);
            const int xb = kb + c * 32;
            __half2 xp[16];
            if (x_vec) {
                const uint4 *xq = reinterpret_cast<const uint4 *>(x + xb);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint4 q = xq[k];
                    xp[4 * k + 0] = *reinterpret_cast<const __half2 *>(&q.x);
                    xp[4 * k + 1] = *reinterpret_cast<const __half2 *>(&q.y);
                    xp[4 * k + 2] = *reinterpret_cast<const __half2 *>(&q.z);
                    xp[4 * k + 3] = *reinterpret_cast<const __half2 *>(&q.w);
                }
            }
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                const bool first_block = b < 8;
                const float scl = first_block ? sc0 : sc1;
                float xv0, xv1;
                if (x_vec) {
                    const float2 xf = __half22float2(xp[b]);
                    xv0 = xf.x;
                    xv1 = xf.y;
                } else {
                    xv0 = __half2float(x[xb + 2 * b]);
                    xv1 = __half2float(x[xb + 2 * b + 1]);
                }
                acc0 += xv0 * E2M1Value(pb[b] & 0xF) * scl;
                acc1 += xv1 * E2M1Value(pb[b] >> 4) * scl;
            }
        }
        acc = acc0 + acc1;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) sp[warp] = acc;
    __syncthreads();
    // Lane 0 of slice 0 sums its row's slices in fixed order.
    if (lane == 0 && (warp % KP) == 0) {
        const int wbase = (warp / KP) * KP;
        float t = 0.0f;
#pragma unroll
        for (int j = 0; j < KP; ++j) t += sp[wbase + j];
        const int r = blockIdx.x * ROWS + (warp / KP);
        if (r < N) {
            const float v = t * row_scale;
            if (TWO_VIEWS && r >= split_rows)
                y2[r - split_rows] =
                    acc_in ? YtLoad<YT>(y2[r - split_rows]) + v : v;
            else
                y[r] = acc_in ? YtLoad<YT>(y[r]) + v : v;
        }
    }
}

// Batched expert GEMV: one expert per gridDim.y column. `x_stride == 0`
// broadcasts the shared input row; `x_stride > 0` reads expert e's own slice.
// Body is the plain lsx_nvfp4_gemv_kernel inner loop (KP k-slicing, fixed
// 2-chain merge), so each expert row is bit-identical to the single call.
struct LsxExpertBatchPtrs {
    const uint8_t *packed[16];
    const uint8_t *scales[16];
    float gs[16];
};

// The per-row GEMV body shared by the by-value and device-table expert batches.
// Verbatim copy of what used to be inline, wrapped so that BOTH entry points run
// the same loop: they must produce bit-identical rows, and a second copy of this
// body would be free to drift from the one the numeric gates were taken on.
template <int KP, typename YT>
__device__ __forceinline__ void LsxExpertRowGemv(
    const __half *__restrict__ xe, const uint8_t *__restrict__ packed,
    const uint8_t *__restrict__ scales, float gs, YT *__restrict__ y, int K,
    int N, bool acc_in, float *sp, int row, int warp, int lane)
{
    constexpr int ROWS = 8 / KP;   // the kernels below fix WARPS = 8
    float acc = 0.0f;
    if (row < N) {
        const int k_half = K >> 1;
        const uint8_t *wrow = packed + static_cast<int64_t>(row) * k_half;
        const uint8_t *srow = scales + static_cast<int64_t>(row) * (K >> 4);
        const int kb = (K / KP) * (warp % KP);
        const uint4 *wv = reinterpret_cast<const uint4 *>(wrow + (kb >> 1));
        const int chunks = (K / KP) >> 5;
        float acc0 = 0.0f, acc1 = 0.0f;
        // Four 128-bit activation loads per chunk, not sixteen scalar __half2
        // ones: the dense seq1 kernel measured this as the GEMV's dominant
        // non-DRAM cost (removing x entirely lifted its shape 878 -> 1182 GB/s)
        // and the expert batch body had never been given the same form. It is
        // the same 32 half values in the same order, so the arithmetic below is
        // untouched. Alignment is checked for uint4 (16 B), not __half2 (4 B);
        // xb is a multiple of 32 halves (64 B), so x's alignment carries over.
        const bool x_vec = (reinterpret_cast<uintptr_t>(xe) & 15u) == 0;
        for (int c = lane; c < chunks; c += 32) {
            const uint4 pw = wv[c];
            const uint8_t *pb = reinterpret_cast<const uint8_t *>(&pw);
            const int sb = (kb >> 4) + 2 * c;
            const float sc0 = E4M3ScaleToFloat(srow[sb]);
            const float sc1 = E4M3ScaleToFloat(srow[sb + 1]);
            const int xb = kb + c * 32;
            __half2 xp[16];
            if (x_vec) {
                const uint4 *xq = reinterpret_cast<const uint4 *>(xe + xb);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint4 q = xq[k];
                    xp[4 * k + 0] = *reinterpret_cast<const __half2 *>(&q.x);
                    xp[4 * k + 1] = *reinterpret_cast<const __half2 *>(&q.y);
                    xp[4 * k + 2] = *reinterpret_cast<const __half2 *>(&q.z);
                    xp[4 * k + 3] = *reinterpret_cast<const __half2 *>(&q.w);
                }
            }
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                const bool first_block = b < 8;
                const float scl = first_block ? sc0 : sc1;
                float xv0, xv1;
                if (x_vec) {
                    const float2 xf = __half22float2(xp[b]);
                    xv0 = xf.x;
                    xv1 = xf.y;
                } else {
                    xv0 = __half2float(xe[xb + 2 * b]);
                    xv1 = __half2float(xe[xb + 2 * b + 1]);
                }
                acc0 += xv0 * E2M1Value(pb[b] & 0xF) * scl;
                acc1 += xv1 * E2M1Value(pb[b] >> 4) * scl;
            }
        }
        acc = acc0 + acc1;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) sp[warp] = acc;
    __syncthreads();
    if (lane == 0 && (warp % KP) == 0) {
        const int wbase = (warp / KP) * KP;
        float t = 0.0f;
#pragma unroll
        for (int j = 0; j < KP; ++j) t += sp[wbase + j];
        if (row < N) {
            const float v = t * gs;
            YT *yr = y + static_cast<int64_t>(blockIdx.y) * N + row;
            *yr = acc_in ? YtLoad<YT>(*yr) + v : v;
        }
    }
}

// Device-table twin: gridDim.y still picks one of the `count` selected experts,
// but WHICH expert each column is comes from d_ids[e] in device memory and the
// pointers come from the uploaded table - so no host round trip, and a whole
// decode step becomes capturable into a CUDA graph (a mid-graph stream
// synchronize would be illegal).
template <int KP>
__global__ void lsx_nvfp4_gemv_expert_batch_ids_kernel(
    const __half *__restrict__ x, const int32_t *__restrict__ d_ids,
    const LsxExpertPtrRow *__restrict__ table, int table_offset,
    int num_experts, __half *__restrict__ y, int K, int N, int x_stride,
    bool acc_in)
{
    constexpr int WARPS = 8;
    constexpr int ROWS = WARPS / KP;
    static_assert(ROWS >= 1 && KP <= WARPS);
    __shared__ float sp[WARPS];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = blockIdx.y;
    const int expert = d_ids[e];
    // Only a caller bug can produce this (the loader validates the table, the
    // router clamps its own top_k), but an unchecked id would turn into a wild
    // pointer inside the GEMV, so refuse loudly instead.
    if (expert < 0 || expert >= num_experts)
    {
        if (tid == 0)
            printf("[lsx-nvfp4] expert id %d out of range (experts=%d)\n", expert,
                   num_experts);
        return;
    }
    // table_offset is the caller's LAYER slice: the upload is one flat
    // [layers * experts] array, so every layer needs its own base.
    const LsxExpertPtrRow rp = table[table_offset + expert];
    LsxExpertRowGemv<KP, __half>(x + static_cast<int64_t>(e) * x_stride,
                                 rp.packed, rp.scales, rp.gs, y, K, N, acc_in,
                                 sp, blockIdx.x * ROWS + (warp / KP), warp,
                                 lane);
}

template <int KP, typename YT>
__global__ void lsx_nvfp4_gemv_expert_batch_kernel(
    const __half *__restrict__ x, LsxExpertBatchPtrs ptrs,
    YT *__restrict__ y, int K, int N, int x_stride, bool acc_in)
{
    constexpr int WARPS = 8;
    constexpr int ROWS = WARPS / KP;
    static_assert(ROWS >= 1 && KP <= WARPS);
    __shared__ float sp[WARPS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = blockIdx.y;
    LsxExpertRowGemv<KP, YT>(x + static_cast<int64_t>(e) * x_stride,
                             ptrs.packed[e], ptrs.scales[e], ptrs.gs[e], y, K,
                             N, acc_in, sp,
                             blockIdx.x * ROWS + (warp / KP), warp, lane);

}

// seq==1 warp-per-row GEMV (27B decode round): one warp owns a whole
// output row; 8 warps per block. No shared-memory partial merge and no
// __syncthreads -- the per-row reduction is warp-local (__shfl_down_sync),
// which keeps the whole row's 16B loads in flight per warp. Isolated probe
// (bwprobe5, RTX 5090): ~894 GB/s on the 27B gate/up shape vs ~428 GB/s
// for the sliced-kp kernel. Numeric class: FP32 accumulate, fixed merge
// order (two half-K chains, then pairs) -- run-to-run deterministic.
// Contract: K % 64 == 0 (the lane stratum walks 64-element windows).
template <typename YT>
__global__ void __launch_bounds__(256)
lsx_nvfp4_gemv_warprow_kernel(
    const __half *__restrict__ x,
    const uint8_t *__restrict__ packed,
    const uint8_t *__restrict__ scales,
    float global_scale, float global_scale_up, int n_half,
    YT *__restrict__ y,
    int K, int N, bool acc_in)
{
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= N) return;
    const float row_scale =
        (row < n_half) ? global_scale : global_scale_up;
    const int k_half = K >> 1;
    const uint8_t *wrow = packed + static_cast<int64_t>(row) * k_half;
    const uint8_t *srow = scales + static_cast<int64_t>(row) * (K >> 4);
    const uint4 *wv = reinterpret_cast<const uint4 *>(wrow);
    const int chunks = K >> 5;               // 32-element 16B units per row
    const int half_chunks = chunks >> 1;     // per-lane stratum (chunks/2)
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    // Guards the uint4 loads below: 16-byte alignment (uint4), not the
    // 4-byte __half2 alignment. xb is a multiple of 32 halves (64 bytes),
    // so 16-byte alignment of x transfers to x + xb.
    const bool x_vec = (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
    // Lane stratum: lane covers chunk strata [lane, lane+32) of the first
    // half and the mirrored strata of the second half. Fixed merge order.
    const int lim0 = half_chunks;
    const int lim1 = chunks;
    for (int c = lane; c < lim0; c += 32) {
        const uint4 pw = wv[c];
        const uint8_t *pb = reinterpret_cast<const uint8_t *>(&pw);
        const int sb = 2 * c;
        const float sc0 = E4M3ScaleToFloat(srow[sb]);
        const float sc1 = E4M3ScaleToFloat(srow[sb + 1]);
        const int xb = c * 32;
        // Force four 128-bit activation loads (the scalar __half2 loop the
        // compiler otherwise emits is the GEMV's dominant non-DRAM cost:
        // removing x entirely lifted this shape 878 -> 1182 GB/s).
        __half2 xp[16];
        if (x_vec) {
            const uint4 *xq = reinterpret_cast<const uint4 *>(x + xb);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint4 q = xq[k];
                xp[4 * k + 0] = *reinterpret_cast<const __half2 *>(&q.x);
                xp[4 * k + 1] = *reinterpret_cast<const __half2 *>(&q.y);
                xp[4 * k + 2] = *reinterpret_cast<const __half2 *>(&q.z);
                xp[4 * k + 3] = *reinterpret_cast<const __half2 *>(&q.w);
            }
        }
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const float scl = (b < 8) ? sc0 : sc1;
            float xv0, xv1;
            if (x_vec) {
                const float2 xf = __half22float2(xp[b]);
                xv0 = xf.x;
                xv1 = xf.y;
            } else {
                xv0 = __half2float(x[xb + 2 * b]);
                xv1 = __half2float(x[xb + 2 * b + 1]);
            }
            acc0 += xv0 * E2M1Value(pb[b] & 0xF) * scl;
            acc1 += xv1 * E2M1Value(pb[b] >> 4) * scl;
        }
    }
    for (int c = lim0 + lane; c < lim1; c += 32) {
        const uint4 pw = wv[c];
        const uint8_t *pb = reinterpret_cast<const uint8_t *>(&pw);
        const int sb = 2 * c;
        const float sc0 = E4M3ScaleToFloat(srow[sb]);
        const float sc1 = E4M3ScaleToFloat(srow[sb + 1]);
        const int xb = c * 32;
        // Force four 128-bit activation loads (the scalar __half2 loop the
        // compiler otherwise emits is the GEMV's dominant non-DRAM cost:
        // removing x entirely lifted this shape 878 -> 1182 GB/s).
        __half2 xp[16];
        if (x_vec) {
            const uint4 *xq = reinterpret_cast<const uint4 *>(x + xb);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint4 q = xq[k];
                xp[4 * k + 0] = *reinterpret_cast<const __half2 *>(&q.x);
                xp[4 * k + 1] = *reinterpret_cast<const __half2 *>(&q.y);
                xp[4 * k + 2] = *reinterpret_cast<const __half2 *>(&q.z);
                xp[4 * k + 3] = *reinterpret_cast<const __half2 *>(&q.w);
            }
        }
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const float scl = (b < 8) ? sc0 : sc1;
            float xv0, xv1;
            if (x_vec) {
                const float2 xf = __half22float2(xp[b]);
                xv0 = xf.x;
                xv1 = xf.y;
            } else {
                xv0 = __half2float(x[xb + 2 * b]);
                xv1 = __half2float(x[xb + 2 * b + 1]);
            }
            acc2 += xv0 * E2M1Value(pb[b] & 0xF) * scl;
            acc3 += xv1 * E2M1Value(pb[b] >> 4) * scl;
        }
    }
    float acc = (acc0 + acc2) + (acc1 + acc3);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        const float v = acc * row_scale;
        y[row] = acc_in ? YtLoad<YT>(y[row]) + v : v;
    }
}

// Pick the K-slice count for the streaming GEMV kernels. A candidate KP is
// usable only when it splits K into whole 32-element chunks: the kernels
// cover a slice [kb, kb + K/KP) by walking `chunks = (K/KP) >> 5` uint4
// chunks from `wrow + (kb>>1)`, so K/KP % 32 != 0 both drops the slice tail
// and leaves the row pointer misaligned for the uint4 load (observed on
// RTX 5090 as cudaErrorMisalignedAddress). KP=1 is always valid for the
// K % 32 == 0 entry contract. `rows` is the row count used by the occupancy
// floor (N or n_half, depending on the entry). K % cand == 0 is implied by the
// K % 32 == 0 contract (32 is a multiple of 8/4/2), so only the chunk check is
// needed here.
inline int PickGemvKp(int K, int rows)
{
    for (int cand : {8, 4, 2}) {
        if (((K / cand) % 32) == 0 && (K / cand) >= 1024 &&
            (static_cast<int64_t>(rows) * cand) >= 1024)
            return cand;
    }
    return 1;
}

template <typename YT>
cudaError_t LaunchLsxNvfp4GemmSeq1GemmV(
    cudaStream_t stream, const __half *x,
    const uint8_t *packed, const uint8_t *scales, float global_scale,
    YT *y, int K, int N, bool acc_in)
{
    if (!x || !packed || !scales || !y || K <= 0 || N <= 0) return cudaErrorInvalidValue;
    if ((K & 31) != 0) return cudaErrorInvalidValue;
    // 27B decode profile (2026-09-13, RTX 5090): the big dense shapes
    // (gate/up K=5120 N=34816, down K=17408 N=5120, head K=5120 N=248320)
    // are DRAM-bound; the sliced-kp kernel reaches only ~428 GB/s there,
    // while an isolated warp-per-row probe with identical decode math
    // sustains ~894 GB/s. Route large-K shapes to the warp-per-row kernel:
    // one warp per output row (8 rows/block), no shared-memory partial
    // merge, no __syncthreads. Requires K % 64 == 0 (chunks/2 per lane is
    // integral) and N >= 2048 (block count covers the SM array); smaller
    // shapes keep the sliced kernel (its kp heuristic is better tuned for
    // short rows).
    // K floor 4096 is load-bearing (2026-09-14): the shallow-K dense-decode
    // shapes are dominated by short rows where warp-per-row has too little
    // in flight. The gemma-4 dense shapes (K in {2112,2816}, N in
    // {2048..4096}) measured 266-396 GB/s on warp-per-row vs 317-453 on the
    // 8-warp sliced KP=2 launch; routing them to the small-block sliced path
    // lifted gemma-4-26B decode 88.7 -> 95.5 t/s (+7.7%, equal 1024-token
    // fact length). Deep-K shapes (>=4096) keep warp-per-row.
    // N floor 8192 = occupancy floor (2026-09-22, Granite-4.2-30B decode):
    // warp-per-row launches exactly N warps (one row each), so it only fills
    // the SM array (170 SMs x 48 resident warps = ~8160) when N >= ~8192.
    // Granite's N=4096 shapes (q/o K=4096, down K=32768) under-occupied at
    // 24 warps/SM -> 453/587 GB/s; the K-split sliced path (KP=4/8, 1-2
    // rows/block) reaches 514/824 GB/s at the same shapes. Isolated
    // decode-shape budget: aggregate 812 -> 873 GB/s (+7.5%) with the floor
    // raised; the large-N shapes (gate_up N=65536, head N=100352) are
    // unchanged at ~880/911 (already warp-per-row). K >= 4096 keeps the
    // warp-per-row route for deep-K wide-N shapes.
    if ((K & 63) == 0 && K >= 4096 && N >= 8192 &&
        (g_lsx_tc_fast_math.load(std::memory_order_relaxed) ||
         g_lsx_bit_exact.load(std::memory_order_relaxed))) {
        constexpr int WARPS = 8;   // rows per block (probe: 8 > 4 or 16)
        const int grid = (N + WARPS - 1) / WARPS;
        lsx_nvfp4_gemv_warprow_kernel<YT><<<grid, WARPS * 32, 0, stream>>>(
            x, packed, scales, global_scale, global_scale, N, y, K, N,
            acc_in);
        return cudaGetLastError();
    }
    // Slice width floor 1024 elements keeps lanes busy (>=32 chunks/slice).
    // Raise KP while enough warps remain resident to cover the SM array.
    // 27B decode note (2026-09-13 profile): the big dense shapes
    // (gate/up K=5120 N=34816, down K=17408 N=5120, head K=5120 N=248320)
    // are DRAM-bound and saturate below 24% of HBM peak at kp=1. Deeper
    // per-lane ILP (2 chains x 2 unrolled chunk strata) lifts the streaming
    // rate; kp=4 is safe for any (K,N) passing the floor check because the
    // chain merge stays a fixed in-slice order. The candidate must also keep
    // K/KP a multiple of 32 (see PickGemvKp).
    const int kp = PickGemvKp(K, N);
    constexpr int WARPS = 8;
    auto launch = [&](auto kp_tag) -> cudaError_t {
        constexpr int KPc = decltype(kp_tag)::value;
        constexpr int ROWS = WARPS / KPc;
        const dim3 grid((N + ROWS - 1) / ROWS);
        lsx_nvfp4_gemv_kernel<YT, KPc><<<grid, WARPS * 32, 0, stream>>>(
            x, packed, scales, global_scale, global_scale, N, y, K, N, acc_in);
        return cudaGetLastError();
    };
    switch (kp) {
    case 8:  return launch(std::integral_constant<int, 8>{});
    case 4:  return launch(std::integral_constant<int, 4>{});
    case 2:  return launch(std::integral_constant<int, 2>{});
    default: return launch(std::integral_constant<int, 1>{});
    }
}

// Fused gate/up streaming GEMV: W is the contiguous [2*n_half, K] NVFP4
// pack ([n_half, K] gate rows followed by [n_half, K] up rows; the E4M3
// scale rows follow the same split). Rows < n_half scale by gs_gate,
// rows >= n_half by gs_up. KP is picked from n_half (not 2*n_half) so the
// per-row k-slicing matches the plain single GEMV bit-for-bit.
cudaError_t LaunchLsxNvfp4GemmSeq1GateUpPair(
    cudaStream_t stream, const __half *x,
    const uint8_t *packed, const uint8_t *scales,
    float gs_gate, float gs_up, __half *y, int K, int n_half, bool acc_in)
{
    if (!x || !packed || !scales || !y || K <= 0 || n_half <= 0)
        return cudaErrorInvalidValue;
    if ((K & 31) != 0) return cudaErrorInvalidValue;
    const int kp = PickGemvKp(K, n_half);
    constexpr int WARPS = 8;
    auto launch = [&](auto kp_tag) -> cudaError_t {
        constexpr int KPc = decltype(kp_tag)::value;
        constexpr int ROWS = WARPS / KPc;
        const int n_total = 2 * n_half;
        const dim3 grid((n_total + ROWS - 1) / ROWS);
        lsx_nvfp4_gemv_kernel<__half, KPc><<<grid, WARPS * 32, 0, stream>>>(
            x, packed, scales, gs_gate, gs_up, n_half, y, K, n_total, acc_in);
        return cudaGetLastError();
    };
    switch (kp) {
    case 8:  return launch(std::integral_constant<int, 8>{});
    case 4:  return launch(std::integral_constant<int, 4>{});
    case 2:  return launch(std::integral_constant<int, 2>{});
    default: return launch(std::integral_constant<int, 1>{});
    }
}

} // namespace

cudaError_t RunLsxNvfp4GemmSeq1GemmVExpertBatch(
    cudaStream_t stream, const __half *x, const uint8_t *const *packed,
    const uint8_t *const *scales, const float *gs, int count, int x_stride,
    __half *y, int K, int N, bool acc)
{
    if (!x || !y || !packed || !scales || !gs || count <= 0 || count > 16 ||
        K <= 0 || N <= 0)
        return cudaErrorInvalidValue;
    // Preserve the numeric class when the streaming GEMV is not usable:
    // either the toggle is off (kOff / r3) or the shape is below the streaming
    // kernel's K % 32 contract. Fall back to one dispatcher call per expert,
    // exactly as a caller looping RunLsxNvfp4Gemm would.
    if ((K & 31) != 0 || !(LsxTcFastMath() && LsxSeq1Gemv())) {
        for (int e = 0; e < count; ++e) {
            cudaError_t er = RunLsxNvfp4Gemm(
                stream, x + static_cast<int64_t>(e) * x_stride, packed[e],
                scales[e], gs[e], y + static_cast<int64_t>(e) * N, 1, K, N,
                acc);
            if (er != cudaSuccess) return er;
        }
        return cudaSuccess;
    }
    LsxExpertBatchPtrs ptrs{};
    for (int e = 0; e < count; ++e) {
        if (!packed[e] || !scales[e]) return cudaErrorInvalidValue;
        ptrs.packed[e] = packed[e];
        ptrs.scales[e] = scales[e];
        ptrs.gs[e] = gs[e];
    }
    const int kp = PickGemvKp(K, N);
    constexpr int WARPS = 8;
    auto launch = [&](auto kp_tag) -> cudaError_t {
        constexpr int KPc = decltype(kp_tag)::value;
        constexpr int ROWS = WARPS / KPc;
        const dim3 grid((N + ROWS - 1) / ROWS, count);
        lsx_nvfp4_gemv_expert_batch_kernel<KPc, __half>
            <<<grid, WARPS * 32, 0, stream>>>(x, ptrs, y, K, N, x_stride,
                                              acc);
        return cudaGetLastError();
    };
    switch (kp) {
    case 8:  return launch(std::integral_constant<int, 8>{});
    case 4:  return launch(std::integral_constant<int, 4>{});
    case 2:  return launch(std::integral_constant<int, 2>{});
    default: return launch(std::integral_constant<int, 1>{});
    }
}

// F32 twin of the batched expert GEMV. Same kernel, same k-order, same
// per-row reduction, so the only difference from the F16 entry is the store:
// it does not go through __float2half and therefore cannot overflow at 65504.
// Ergo needs this for the routed experts' down projection, whose true output
// reaches 7.45e4 on real prompt positions (measured 2026-12-08).
cudaError_t RunLsxNvfp4GemmSeq1GemmVExpertBatchF32(
    cudaStream_t stream, const __half *x, const uint8_t *const *packed,
    const uint8_t *const *scales, const float *gs, int count, int x_stride,
    float *y, int K, int N, bool acc)
{
    if (!x || !y || !packed || !scales || !gs || count <= 0 || count > 16 ||
        K <= 0 || N <= 0)
        return cudaErrorInvalidValue;
    // A shape below the streaming kernel's K % 32 contract falls back to the
    // single-expert F32 GEMV once per expert, the same way the F16 entry falls
    // back to the per-expert F16 call.
    if ((K & 31) != 0 || !(LsxTcFastMath() && LsxSeq1Gemv())) {
        for (int e = 0; e < count; ++e) {
            cudaError_t er = RunLsxNvfp4GemmSeq1GemmVF32(
                stream, x + static_cast<int64_t>(e) * x_stride, packed[e],
                scales[e], gs[e], y + static_cast<int64_t>(e) * N, K, N, acc);
            if (er != cudaSuccess) return er;
        }
        return cudaSuccess;
    }
    LsxExpertBatchPtrs ptrs{};
    for (int e = 0; e < count; ++e) {
        if (!packed[e] || !scales[e]) return cudaErrorInvalidValue;
        ptrs.packed[e] = packed[e];
        ptrs.scales[e] = scales[e];
        ptrs.gs[e] = gs[e];
    }
    const int kp = PickGemvKp(K, N);
    constexpr int WARPS = 8;
    auto launch = [&](auto kp_tag) -> cudaError_t {
        constexpr int KPc = decltype(kp_tag)::value;
        constexpr int ROWS = WARPS / KPc;
        const dim3 grid((N + ROWS - 1) / ROWS, count);
        lsx_nvfp4_gemv_expert_batch_kernel<KPc, float>
            <<<grid, WARPS * 32, 0, stream>>>(x, ptrs, y, K, N, x_stride, acc);
        return cudaGetLastError();
    };
    switch (kp) {
    case 8:  return launch(std::integral_constant<int, 8>{});
    case 4:  return launch(std::integral_constant<int, 4>{});
    case 2:  return launch(std::integral_constant<int, 2>{});
    default: return launch(std::integral_constant<int, 1>{});
    }
}

cudaError_t RunLsxNvfp4Gemm(    cudaStream_t stream, const __half *x,
    const uint8_t *packed, const uint8_t *scales, float global_scale,
    __half *y, int seq, int K, int N, bool acc /* = false */,
    const float *seg_wgs_dev, const int *seg_bounds_dev)
{
    if (!x || !packed || !scales || !y || seq <= 0 || K <= 0 || N <= 0)
        return cudaErrorInvalidValue;
    // Round-18 decode lever: opt-in via SetQwenSeq1Gemv(true). At seq==1
    // the weight-streaming GEMV (CUDA-core direct global reads) beats both
    // the TC tile kernel and the TC-MMA decode kernel on small weight
    // tensors -- MoE expert shapes (~0.6 MB) see a 3.6-5x kernel-time cut.
    // Eligibility is size-bounded; the bound is a perf-policy knob
    // (SetLsxGemmMaxMib, default 32 MiB; the LSX_GEMV_MAX_MIB env read moved
    // to perf::ResolvePerfKnobs): flash KDA q/k/v/o (18.9 MB) and
    // dense-MLP gate/up (28.1 MB) measure 2.5-3x faster on the streaming
    // GEMV than on TC M=64 tiles at seq==1 (profiled 2026-09, RTX 5090;
    // 32 MiB default picked by A/B: 15.6 -> 17.1 t/s, 64 MiB regresses to
    // 16.4 t/s on the LM head).
    // LSX_GEMV_HEAD=1 additionally opts the LM-head class
    // (K >= 1024 && N >= 16384) into the streaming GEMV regardless of
    // tensor size: micro data puts it at parity-to-slight win vs TC on
    // DRAM-bound shapes, and the flat-row grid saturates the SM array
    // where the MMA path underfills at M == 1.
    static const bool kGemvHead =
        std::getenv("LSX_GEMV_HEAD") != nullptr;
    // 27B-class dense decode (2026-09-13 profile): shapes with deep K and
    // wide N (MLP gate/up K=5120 N=34816, down K=17408 N=5120, head
    // K=5120 N=248320) are DRAM-bound; the warp-per-row streaming GEMV
    // sustains ~2x the effective bandwidth of the TC M=64 tile path at
    // seq==1 (probe: 894 vs ~428 GB/s).
    // K floor 4096 is load-bearing: shallow-K shapes lose on warp-per-row
    // (qwen3.5 lm_head K=2048 N=151936 / q_proj K=2048 N=4096 measured
    // 139 -> 130 tok/s with the route on; A/B bisected 2026-09-13) --
    // short rows cannot keep the per-warp chunk strata busy.
    // Controlled by the perf policy (gemv_large_default; LSX_GEMV_LARGE env
    // kept as a tri-state override: 1=force on, 0=force off, unset=policy):
    // routes ONLY large-N plain shapes; small-N / MoE shapes and the
    // segmented fused qkv|z|a|b path are untouched.
    // kOff pins the large-N streaming GEMV as its canonical route: it is the
    // strict mode's fast path and, with the bit-exact flag bypassing the env
    // override, its output cannot depend on LSX_GEMV_LARGE. TC/seq1-gemv stay
    // off; inside this route the kernel picks warp-row for N >= 8192 and the
    // sliced variant otherwise, exactly as its own size heuristic says.
    const bool bit_exact = g_lsx_bit_exact.load(std::memory_order_relaxed);
    const bool gemv_large =
        (g_lsx_tc_fast_math.load(std::memory_order_relaxed) || bit_exact) &&
        (bit_exact || LsxGemmLargeActive()) &&
        seq == 1 && !seg_wgs_dev && !seg_bounds_dev &&
        K >= 4096 && N >= 4096;
    // kOff also pins the size-bounded streaming GEMV: on expert/attention
    // shapes it is the deterministic strict route and is 3-5x faster than the
    // scalar tile kernel. The 32 MiB bound is fixed (not the policy knob) so
    // LSX_GEMV_MAX_MIB cannot move the strict hash.
    const int64_t gemv_small_limit =
        bit_exact ? (int64_t{32} << 20)
                  : g_lsx_gemv_max_bytes.load(std::memory_order_relaxed);
    const bool gemv_small =
        (g_lsx_tc_fast_math.load(std::memory_order_relaxed) &&
         LsxSeq1Gemv()) ||
        bit_exact;
    const bool gemv_small_size =
        (int64_t)(K / 2) * N + (int64_t)((K + 15) / 16) * N <=
        gemv_small_limit;
    const bool gemv_head =
        g_lsx_tc_fast_math.load(std::memory_order_relaxed) && kGemvHead &&
        K >= 1024 && N >= 16384;
    if (((gemv_small && gemv_small_size && seq == 1) ||
         (gemv_head && seq == 1) || gemv_large) &&
        K >= 256 && !seg_wgs_dev && !seg_bounds_dev) {
        const cudaError_t gv = LaunchLsxNvfp4GemmSeq1GemmV(
            stream, x, packed, scales, global_scale, y, K, N, acc);
        // InvalidValue = shape contract mismatch -> keep falling back.
        if (gv != cudaErrorNotSupported && gv != cudaErrorInvalidValue)
            return gv;
    }
    // Blackwell tensor-core fast path (audit Phase 3 / F-01): W4A4 mxf4nvf4
    // MMA. Tolerance-class numerics -- only reachable when the runtime
    // fast-math toggle is set. Falls back to the bit-exact scalar path on
    // unsupported devices/shapes (NotSupported / InvalidValue).
    if (g_lsx_tc_fast_math.load(std::memory_order_relaxed) &&
        (K & 15) == 0 && N >= 8 && K >= 64) {
        const cudaError_t tc = lsx_tc::RunLsxTcNvfp4Gemm(
            stream, x, packed, scales, global_scale, y, seq, K, N, acc,
            seg_wgs_dev, seg_bounds_dev);
        if (tc != cudaErrorNotSupported && tc != cudaErrorInvalidValue)
            return tc;
    }
    if (N < 8 || K < 16) {
        const int threads = 256;
        const int64_t total = (int64_t)seq * N;
        const int blocks = (int)((total + threads - 1) / threads);
        lsx_nvfp4_gemm_kernel<<<blocks, threads, 0, stream>>>(
            x, packed, scales, global_scale, y, seq, K, N, acc);
        return cudaGetLastError();
    }
    // Audit F-01: VPT=2 gives each thread two independent accumulator chains
    // (ILP x2) while preserving the per-element BK-chunked accumulation order
    // — bit-exact vs the VPT=1 reference pinned by test_qwen_nvfp4_tile_gemm.
    constexpr int BM = 16, BN = 16, BK = 32, VPT = 2;
    const int gx = (int)((seq + BM - 1) / BM);
    const int gy = (int)((N + BN * VPT - 1) / (BN * VPT));
    lsx_nvfp4_gemm_tile_kernel<BM, BN, BK, VPT><<<dim3(gx, gy), BM * BN, 0, stream>>>(
        x, packed, scales, global_scale, y, seq, K, N, acc);
    return cudaGetLastError();
}

cudaError_t LaunchNvfp4Gemm(const LsxNvfp4Weight &w, const __half *x, int seq,
                            __half *y, cudaStream_t stream)
{
    if (!w.d_packed || w.rows <= 0 || w.cols <= 0) return cudaErrorInvalidValue;
    return RunLsxNvfp4Gemm(stream, x, w.d_packed, w.d_scales,
                            w.global_scale, y, seq, w.cols, w.rows, /*acc=*/false);
}

// seq==1 decode-path weight-streaming GEMV entry (external linkage so tests
// can call it directly). Requires K % 32 == 0 (16 B row alignment); the
// k-partition heuristic lives in the launch helper.
// Device-table expert batch: the routed ids stay on the device (d_ids) and the
// pointers come from `table_rows` (a flat [layer * num_experts] upload), so the
// caller needs no D2H and no stream synchronize - the precondition for capturing
// a decode step into a CUDA graph. `table_offset` is the layer's slice.
//
// The fallback (streaming path not usable: fast-math off, or K % 32 != 0) still
// reads the four ids back and resolves them on the host, because the by-value
// entry point cannot be fed from device memory. That path is a correctness
// fallback, not the capture path.
// True when the device-table entry point will actually dispatch the streaming
// ids kernel (and therefore need no host round trip). Callers use it to choose
// between the ids path and the older host-resolved one, instead of duplicating
// the dispatch condition.
bool LsxExpertBatchIdsStreaming(int K)
{
    return (K & 31) == 0 && LsxTcFastMath() && LsxSeq1Gemv();
}

cudaError_t RunLsxNvfp4GemmSeq1GemmVExpertBatchIds(
    cudaStream_t stream, const __half *x, const int32_t *d_ids,
    const LsxExpertPtrRow *table_rows, int table_offset, int num_experts,
    int count, int x_stride, __half *y, int K, int N, bool acc)
{
    if (!x || !y || !d_ids || !table_rows || count <= 0 || count > 8 ||
        K <= 0 || N <= 0 || num_experts <= 0)
        return cudaErrorInvalidValue;
    if ((K & 31) != 0 || !(LsxTcFastMath() && LsxSeq1Gemv()))
    {
        int32_t ids[8];
        const cudaError_t cp = cudaMemcpyAsync(
            ids, d_ids, static_cast<size_t>(count) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, stream);
        if (cp != cudaSuccess) return cp;
        const cudaError_t sy = cudaStreamSynchronize(stream);
        if (sy != cudaSuccess) return sy;
        const uint8_t *packed[8];
        const uint8_t *scales[8];
        float gs[8];
        for (int e = 0; e < count; ++e)
        {
            const int id = ids[e];
            if (id < 0 || id >= num_experts) return cudaErrorInvalidValue;
            // table_rows is DEVICE memory (that is the whole point of this entry
            // point), so the host-side resolver has to bring the row across
            // first - dereferencing it here would fault.
            LsxExpertPtrRow row{};
            const cudaError_t rp = cudaMemcpy(
                &row, table_rows + table_offset + id, sizeof(row),
                cudaMemcpyDeviceToHost);
            if (rp != cudaSuccess) return rp;
            packed[e] = row.packed;
            scales[e] = row.scales;
            gs[e] = row.gs;
        }
        return RunLsxNvfp4GemmSeq1GemmVExpertBatch(
            stream, x, packed, scales, gs, count, x_stride, y, K, N, acc);
    }
    const int kp = PickGemvKp(K, N);
    constexpr int WARPS = 8;
    auto launch = [&](auto kp_tag) -> cudaError_t {
        constexpr int KPc = decltype(kp_tag)::value;
        constexpr int ROWS = WARPS / KPc;
        const dim3 grid((N + ROWS - 1) / ROWS, count);
        lsx_nvfp4_gemv_expert_batch_ids_kernel<KPc>
            <<<grid, WARPS * 32, 0, stream>>>(x, d_ids, table_rows,
                                               table_offset, num_experts, y, K,
                                               N, x_stride, acc);
        return cudaGetLastError();
    };
    switch (kp) {
    case 8:  return launch(std::integral_constant<int, 8>{});
    case 4:  return launch(std::integral_constant<int, 4>{});
    case 2:  return launch(std::integral_constant<int, 2>{});
    default: return launch(std::integral_constant<int, 1>{});
    }
}

namespace {

struct LsxNvfp4Bf16ViewList {
    LsxNvfp4Bf16View v[16];
    int count = 0;
};

// Bit-exact fused twin of Nvfp4DequantKernel + gemv::GemvKernel<BF16,BF16>:
// one warp per output row, lane-strided K, the same fixed shuffle tree and the
// same BF16 weight/activation rounding. gridDim.y selects the expert.
__global__ void lsx_nvfp4_gemv_exact_bf16_batch_kernel(
    const __nv_bfloat16 *__restrict__ x,
    LsxNvfp4Bf16ViewList views, int x_stride,
    __nv_bfloat16 *__restrict__ y, int K, int N)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int row = warp;
    const int e = blockIdx.y;
    if (row >= N || e >= views.count) return;
    const LsxNvfp4Bf16View v = views.v[e];
    const int k_half = K >> 1;
    const uint8_t *wrow = v.packed + static_cast<int64_t>(row) * k_half;
    const uint8_t *srow = v.scales + static_cast<int64_t>(row) * (K >> 4);
    const float acc = nvfp4gemv::GemvDotRowExactBf16(
        x + static_cast<int64_t>(e) * x_stride, wrow, srow,
        v.global_scale, K, lane);
    if (lane == 0)
        y[static_cast<int64_t>(e) * N + row] = __float2bfloat16_rn(acc);
}

} // namespace

cudaError_t RunLsxNvfp4GemmSeq1GemmVExactBf16Batch(
    cudaStream_t stream, const __nv_bfloat16 *x,
    const LsxNvfp4Bf16View *views, int count, int x_stride,
    __nv_bfloat16 *y, int K, int N)
{
    if (!x || !views || !y || count <= 0 || count > 16 || K <= 0 || N <= 0 ||
        (K & 31) != 0 || x_stride < 0)
        return cudaErrorInvalidValue;
    LsxNvfp4Bf16ViewList list{};
    list.count = count;
    for (int e = 0; e < count; ++e) {
        if (!views[e].packed || !views[e].scales)
            return cudaErrorInvalidValue;
        list.v[e] = views[e];
    }
    constexpr int kThreads = 256;
    const dim3 grid((N + kThreads / 32 - 1) / (kThreads / 32),
                    static_cast<unsigned>(count));
    lsx_nvfp4_gemv_exact_bf16_batch_kernel<<<grid, kThreads, 0, stream>>>(
        x, list, x_stride, y, K, N);
    return cudaGetLastError();
}

cudaError_t RunLsxNvfp4GemmSeq1GemmVExactBf16(
    cudaStream_t stream, const __nv_bfloat16 *x,
    const uint8_t *packed, const uint8_t *scales, float global_scale,
    __nv_bfloat16 *y, int K, int N)
{
    const LsxNvfp4Bf16View view{packed, scales, global_scale};
    return RunLsxNvfp4GemmSeq1GemmVExactBf16Batch(
        stream, x, &view, 1, 0, y, K, N);
}

cudaError_t RunLsxNvfp4GemmSeq1GemmV(
    cudaStream_t stream, const __half *x,
    const uint8_t *packed, const uint8_t *scales, float global_scale,
    __half *y, int K, int N, bool acc)
{
    return LaunchLsxNvfp4GemmSeq1GemmV<__half>(stream, x, packed, scales,
                                               global_scale, y, K, N, acc);
}

// Two projections, ONE input row, two separate weight tensors. q_a and kv_a of an
// MLA layer are exactly this: both read the same activation and both are tiny -
// 0.86 and 0.65 us of DRAM traffic measured at 6.6 and 6.1 us of wall on this
// machine, i.e. they are launch and ramp, not bandwidth - and they live in
// different tensors, so the fused gate/up pair (which needs one contiguous pack)
// does not apply. It costs nothing numerically: each output row is the same dot
// product in the same k-order, it just happens in one grid instead of two.
template <typename YT>
static cudaError_t LaunchLsxNvfp4GemmSeq1GemmVTwoViews(
    cudaStream_t stream, const __half *x,
    const uint8_t *packed, const uint8_t *scales, float global_scale,
    YT *y, int K, int N0,
    const uint8_t *packed2, const uint8_t *scales2, float global_scale2,
    YT *y2, int N1, bool acc_in)
{
    const int N = N0 + N1;
    if (!x || !packed || !scales || !y || !packed2 || !scales2 || !y2 ||
        K <= 0 || N <= 0 || N0 <= 0 || N1 <= 0 || (K & 31) != 0)
        return cudaErrorInvalidValue;
    // Only the sliced route is fused. A shape that would take warp-per-row is
    // large enough that its own launch is already amortised, so it falls back to
    // two ordinary launches - the same bits either way.
    if ((K & 63) == 0 && K >= 4096 && N >= 8192 &&
        g_lsx_tc_fast_math.load(std::memory_order_relaxed))
    {
        cudaError_t e = LaunchLsxNvfp4GemmSeq1GemmV(
            stream, x, packed, scales, global_scale, y, K, N0, acc_in);
        if (e != cudaSuccess) return e;
        return LaunchLsxNvfp4GemmSeq1GemmV(stream, x, packed2, scales2,
                                            global_scale2, y2, K, N1, acc_in);
    }
    const int kp = PickGemvKp(K, N);
    constexpr int WARPS = 8;
    auto launch = [&](auto kp_tag) -> cudaError_t {
        constexpr int KPc = decltype(kp_tag)::value;
        constexpr int ROWS = WARPS / KPc;
        const dim3 grid((N + ROWS - 1) / ROWS);
        // n_half == N keeps the gate/up per-row scale split inert; the two-view
        // selection is what picks gs2 for rows >= N0.
        lsx_nvfp4_gemv_kernel<YT, KPc, true><<<grid, WARPS * 32, 0, stream>>>(
            x, packed, scales, global_scale, global_scale, N, y, K, N, acc_in,
            packed2, scales2, N0, global_scale2, y2);
        return cudaGetLastError();
    };
    switch (kp) {
    case 8:  return launch(std::integral_constant<int, 8>{});
    case 4:  return launch(std::integral_constant<int, 4>{});
    case 2:  return launch(std::integral_constant<int, 2>{});
    default: return launch(std::integral_constant<int, 1>{});
    }
}

cudaError_t RunLsxNvfp4GemmSeq1GemmVTwoViewsF32(
    cudaStream_t stream, const __half *x,
    const uint8_t *packed, const uint8_t *scales, float global_scale,
    float *y, int K, int N0,
    const uint8_t *packed2, const uint8_t *scales2, float global_scale2,
    float *y2, int N1)
{
    return LaunchLsxNvfp4GemmSeq1GemmVTwoViews(
        stream, x, packed, scales, global_scale, y, K, N0, packed2, scales2,
        global_scale2, y2, N1, false);
}

cudaError_t RunLsxNvfp4GemmSeq1GemmVF32(
    cudaStream_t stream, const __half *x,
    const uint8_t *packed, const uint8_t *scales, float global_scale,
    float *y, int K, int N, bool acc)
{
    return LaunchLsxNvfp4GemmSeq1GemmV<float>(stream, x, packed, scales,
                                               global_scale, y, K, N, acc);
}

cudaError_t RunLsxNvfp4GemmGateUpPair(
    cudaStream_t stream, const __half *x,
    const uint8_t *packed, const uint8_t *scales, float gs_gate,
    float gs_up, __half *y, int K, int n_half, bool acc)
{
    if (!x || !packed || !scales || !y || K <= 0 || n_half <= 0)
        return cudaErrorInvalidValue;
    // Same size-bounded eligibility as the plain streaming GEMV, doubled
    // for the two halves this launch covers.
    const int64_t pair_bytes =
        2 * ((int64_t)(K / 2) * n_half + (int64_t)((K + 15) / 16) * n_half);
    const bool gemv =
        g_lsx_tc_fast_math.load(std::memory_order_relaxed) && LsxSeq1Gemv() &&
        pair_bytes <= g_lsx_gemv_max_bytes.load(std::memory_order_relaxed);
    if (gemv && K >= 256) {
        const cudaError_t gv = LaunchLsxNvfp4GemmSeq1GateUpPair(
            stream, x, packed, scales, gs_gate, gs_up, y, K, n_half, acc);
        // InvalidValue = shape contract mismatch -> keep falling back.
        if (gv != cudaErrorNotSupported && gv != cudaErrorInvalidValue)
            return gv;
    }
    // Bit-exact fallback: two independent plain GEMVs over the sub-ranges.
    const int64_t pack_half = (int64_t)K * n_half / 2;
    const int64_t scale_half = (int64_t)K * n_half / 16;
    cudaError_t e = RunLsxNvfp4Gemm(stream, x, packed, scales, gs_gate, y, 1,
                                    K, n_half, acc);
    if (e != cudaSuccess) return e;
    return RunLsxNvfp4Gemm(stream, x, packed + pack_half, scales + scale_half,
                           gs_up, y + n_half, 1, K, n_half, acc);
}

} // namespace lsx_nvfp4
} // namespace lsxcommon

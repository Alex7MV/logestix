#include "lsxcommon/safetensors_gpu.h"
#include "lsx_kernels_quant.cuh"
#include "nvfp4_codec.h"
#include "lsxcommon/diagnostics.h"
#include "lsxcommon/schema.h"

#include <arrow/gpu/cuda_api.h>

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstring>
#include <cstdint>
#include <mutex>
#include <algorithm>
#include <vector>
#include <cmath>

namespace lsxcommon {
namespace gpu {

namespace {

constexpr int64_t kBlockSize = 16;

// ── Singleton Arrow CUDA context ─────────────────────────────────────────────

arrow::Result<std::shared_ptr<arrow::cuda::CudaContext>> get_cuda_ctx()
{
    static std::shared_ptr<arrow::cuda::CudaContext> ctx;
    static std::once_flag init;
    static arrow::Status status;

    std::call_once(init, [] {
        log::debug("[DIAG] CUDA context init: before CudaDeviceManager::Instance()");
        diag::LogArrowSystemState("pre-cuda-init");
        auto mgr = arrow::cuda::CudaDeviceManager::Instance();
        if (!mgr.ok()) { status = mgr.status(); return; }
        diag::LogArrowSystemState("post-cuda-init");
        auto result = (*mgr)->GetContext(0);
        if (!result.ok()) { status = result.status(); return; }
        auto ctx_ptr = *result;
        log::debug(std::string("[DIAG] CUDA context initialized: device=")
            + ctx_ptr->device()->ToString());
        ctx = std::move(ctx_ptr);
    });

    if (!ctx) return status;
    return ctx;
}

// ── Device helpers ───────────────────────────────────────────────────────────

__device__ float dev_bf16_to_float(const uint8_t *p)
{
    uint16_t u;
    memcpy(&u, p, sizeof(u));
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

__device__ float dev_i8_to_float(uint8_t b)
{
    return static_cast<float>(static_cast<int8_t>(b));
}

__device__ uint8_t dev_quantize_nvfp4(float val)
{
    return kernels::QuantizeE2m1Nearest(val);
}

// ── Kernels ──────────────────────────────────────────────────────────────────

__global__ void convert_kernel(const uint8_t *__restrict__ input,
                               float *__restrict__ output,
                               int64_t n, int dtype_code,
                               const uint8_t *__restrict__ e8m0_scales,
                               int64_t C, int64_t SC, int64_t block_r,
                               int64_t block_c)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (; i < n; i += stride) {
        float v;
        switch (dtype_code) {
        case 0: v = dev_bf16_to_float(input + i * 2); break;
        case 1: v = kernels::F8E4m3ToFloat(input[i]);    break;
        case 2: v = kernels::E8m0ToFloat(input[i]);    break;
        case 3: memcpy(&v, input + i * 4, sizeof(v)); break;
        case 4: v = dev_i8_to_float(input[i]);         break;
        // 5: MXFP4 — E2M1 nibbles packed two per byte (low nibble first) with a
        // per-32 F8_E8M0 exponent, which the E8M0 branch below multiplies in.
        // The nibbles are the TRUE weight values, so re-quantizing them is the
        // same 4-bit grid every family's NVFP4 plane uses; it is the only
        // correct path when the source's own E8M0 exponents span more than the
        // 13-step pow2-E4M3 window (Ergo: bytes 102..122), where an exact
        // repack is arithmetically impossible.
        case 5:
            v = gpu::nvfp4::E2M1Value(
                (i & 1) ? static_cast<int>(input[i >> 1] >> 4)
                        : static_cast<int>(input[i >> 1] & 0x0F));
            break;
        default: v = 0.0f;
        }
        if (e8m0_scales) {
            // 2D tile layout: scale[SR,SC] over weight[R,C] with per-tile
            // block_r = R/SR, block_c = C/SC. Element (r,c) -> tile index.
            int64_t r = i / C;
            int64_t c = i % C;
            int64_t sr = r / block_r;
            int64_t sc = c / block_c;
            v *= kernels::E8m0ToFloat(e8m0_scales[sr * SC + sc]);
        }
        output[i] = v;
    }
}

__global__ void f32_to_bf16_kernel(const float *__restrict__ input,
                                   uint16_t *__restrict__ output, int64_t n)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride)
        output[i] = __bfloat16_as_ushort(__float2bfloat16_rn(input[i]));
}
// blocks). The previous version launched 16-thread blocks — ~786k micro-blocks
// for a 12.6M-element expert matrix, capping occupancy at ≤25% of Blackwell's
// per-SM thread budget and drowning the 4-instruction payload in scheduling
// overhead.
__global__ void __launch_bounds__(256)
block_maxabs_kernel(const float *__restrict__ input, float *__restrict__ block_max,
                     int64_t nblocks, int64_t numel)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         blk < nblocks; blk += stride) {
        const int64_t base = blk * kBlockSize;
        const int64_t end = min(base + kBlockSize, numel);
        float m = 0.0f;
        for (int64_t idx = base; idx < end; ++idx)
            m = fmaxf(m, fabsf(input[idx]));
        block_max[blk] = m;
    }
}

__global__ void quantize_pack_perblock_kernel(const float *__restrict__ input,
                                               uint8_t *__restrict__ output,
                                               const float *__restrict__ block_scales,
                                               int64_t n)
{
    int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    if (i >= n) return;

    int64_t blk0 = i / kBlockSize;
    int64_t blk1 = (i + 1) / kBlockSize;

    float s0 = block_scales[blk0];
    float s1 = block_scales[blk1];

    // A block scale of exactly zero is the reserved 0x00 E4M3 byte. Since the
    // codec became the complete E4M3FN table, float_to_e4m3 can emit it for a
    // NON-ZERO block: the stored scale is normalized against the tensor's
    // global max, so a block more than 1024x below that max rounds off the
    // bottom of the grid (previously it clamped up to the min normal).
    //
    // Dividing by it yields +-inf, and the nibble then depends on how the level
    // search treats a non-finite input — with the current strict `<` it lands
    // on zero (a flush, which is the intended outcome), but a `<=` or the
    // QuantizeE2m1TieUp flavor would select the 6.0 level and turn a ~1e-3
    // block into maximum-magnitude garbage. Short-circuit here so the flush is
    // structural instead of a side effect of a comparison operator.
    // Pinned by test_deepseek_moe_inference_kernels.cu "NVFP4 offline
    // quantize flushes a below-grid block instead of poisoning it".
    uint8_t lo = s0 > 0.0f ? dev_quantize_nvfp4(input[i] / s0) : 0;
    uint8_t hi = (i + 1 < n)
                     ? (s1 > 0.0f ? dev_quantize_nvfp4(input[i + 1] / s1) : 0)
                     : 0;
    output[i / 2] = (hi << 4) | lo;
}

// ── Helpers ──────────────────────────────────────────────────────────────────

int dtype_code(const std::string &dtype)
{
    if (dtype == "BF16") return 0;
    if (dtype == "F8_E4M3") return 1;
    if (dtype == "F8_E8M0") return 2;
    if (dtype == "F32") return 3;
    if (dtype == "I8" || dtype == "U8") return 4;
    if (dtype == "MXFP4") return 5;
    return -1;
}

int64_t dtype_byte_size(int dc)
{
    switch (dc) {
    case 0: return 2;
    case 1: return 1;
    case 2: return 1;
    case 3: return 4;
    case 4: return 1;
    case 5: return 1;  // placeholder: MXFP4 stores TWO elements per byte
    default: return 0;
    }
}

// NOTE: E4M3 block-scale encode/decode intentionally delegate to the
// canonical lsxcommon::float_to_e4m3 / lsxcommon::e4m3_to_float
// (schema.h) instead of a local reimplementation. A previous local copy
// here used floor-rounding (via std::frexp) instead of ceiling-rounding,
// which systematically underestimated the largest weight in every
// 16-element NVFP4 block by up to ~50% for any block whose local max wasn't
// an exact power-of-2 fraction of the tensor's global max — see
// tests/test_deepseek_moe_inference_kernels.cu's "NVFP4 offline quantize preserves
// per-block magnitude" regression test.

} // anonymous namespace

bool quantize_tensor_gpu(const uint8_t *raw_data, int64_t numel,
                         const std::string &dtype,
                         const uint8_t *e8m0_scales,
                         const std::vector<int64_t> &tensor_shape,
                         const std::vector<int64_t> &e8m0_scale_shape,
                         std::vector<uint8_t> &packed,
                         std::vector<uint8_t> &scales_e4m3,
                         float &global_scale)
{
    int dc = dtype_code(dtype);
    if (dc < 0) return false;

    auto maybe_ctx = get_cuda_ctx();
    if (!maybe_ctx.ok()) return false;
    // The CudaContext itself is unused below (all device work goes through
    // plain cudaMalloc/cudaMemcpyAsync/kernel launches, not Arrow's CUDA
    // buffer wrappers) — this call's only purpose is to force Arrow's CUDA
    // device manager to initialize before we touch the device directly.
    (void)(*maybe_ctx);

    // MXFP4 packs two elements per byte, so the byte count is numel/2 (odd
    // element counts round up, matching the packer).
    int64_t raw_size = (dc == 5) ? (numel + 1) / 2
                                 : numel * dtype_byte_size(dc);
    int64_t npacked = (numel + 1) / 2;
    int64_t nblocks = (numel + kBlockSize - 1) / kBlockSize;

    // Resolve the E8M0 2D tile layout (scale[SR,SC] over weight[R,C]).
    int64_t C = 1, SC = 1, block_r = 1, block_c = 1;
    int64_t scale_numel = 0;
    bool use_e8m0 = (e8m0_scales != nullptr)
        && tensor_shape.size() == 2 && e8m0_scale_shape.size() == 2;
    if (use_e8m0) {
        int64_t R = tensor_shape[0];
        C = tensor_shape[1];
        int64_t SR = e8m0_scale_shape[0];
        SC = e8m0_scale_shape[1];
        block_r = (SR > 0) ? R / SR : 1;
        block_c = (SC > 0) ? C / SC : 1;
        scale_numel = SR * SC;
        if (block_r <= 0 || block_c <= 0 || scale_numel <= 0)
            use_e8m0 = false;
    }

    uint8_t *d_raw = nullptr;
    float *d_float = nullptr;
    uint8_t *d_packed = nullptr;
    float *d_block_max = nullptr;
    float *d_block_scales = nullptr;
    uint8_t *d_e8m0 = nullptr;

    auto alloc_dev = [](auto &ptr, int64_t sz) -> bool {
        if (sz <= 0) { ptr = nullptr; return true; }
        return cudaMalloc(&ptr, static_cast<size_t>(sz)) == cudaSuccess;
    };
    if (!alloc_dev(d_raw, raw_size)) return false;
    if (!alloc_dev(d_float, numel * sizeof(float))) { cudaFree(d_raw); return false; }
    if (!alloc_dev(d_packed, npacked)) { cudaFree(d_raw); cudaFree(d_float); return false; }
    if (!alloc_dev(d_block_max, nblocks * sizeof(float))) { cudaFree(d_raw); cudaFree(d_float); cudaFree(d_packed); return false; }
    if (!alloc_dev(d_block_scales, nblocks * sizeof(float))) { cudaFree(d_raw); cudaFree(d_float); cudaFree(d_packed); cudaFree(d_block_max); return false; }
    if (use_e8m0 && !alloc_dev(d_e8m0, scale_numel)) { cudaFree(d_raw); cudaFree(d_float); cudaFree(d_packed); cudaFree(d_block_max); cudaFree(d_block_scales); return false; }

    struct CudaMemGuard {
        uint8_t *&r; float *&f; uint8_t *&p; float *&bm; float *&bs; uint8_t *&e;
        ~CudaMemGuard() {
            if (e) cudaFree(e);
            if (bs) cudaFree(bs);
            if (bm) cudaFree(bm);
            if (p) cudaFree(p);
            if (f) cudaFree(f);
            if (r) cudaFree(r);
        }
    } cmg{d_raw, d_float, d_packed, d_block_max, d_block_scales, d_e8m0};

    // ── Async stream ────────────────────────────────────────────────────────
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) return false;
    struct StreamGuard { cudaStream_t s; ~StreamGuard() { if (s) cudaStreamDestroy(s); } } sg{stream};

    // On any error path below, synchronize the stream BEFORE returning: both
    // cudaStreamDestroy() (StreamGuard) and cudaFree() (CudaMemGuard) run
    // automatically as we unwind, but cudaStreamDestroy() is documented as
    // non-blocking (it merely marks the stream for destruction once pending
    // work finishes) — so without an explicit sync here, the destructors
    // could tear down the stream/buffers while an async copy or kernel from
    // an earlier step of this same pipeline is still reading/writing them.
    auto fail = [&]() -> bool {
        cudaStreamSynchronize(stream);
        return false;
    };

    // ── Async pipeline on stream ────────────────────────────────────────────

    // 1. Copy raw input host → device
    if (cudaMemcpyAsync(d_raw, raw_data, raw_size, cudaMemcpyHostToDevice,
                        stream) != cudaSuccess)
        return fail();
    if (use_e8m0 &&
        cudaMemcpyAsync(d_e8m0, e8m0_scales, scale_numel,
                        cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return fail();

    // 2. Convert raw → float32 (applying E8M0 block scales if present)
    convert_kernel<<<512, 256, 0, stream>>>(
        d_raw, d_float, numel, dc,
        use_e8m0 ? d_e8m0 : nullptr, C, SC, block_r, block_c);
    if (cudaGetLastError() != cudaSuccess) return fail();

    // 3. Per-block max_abs (one thread per 16-element block, grid-stride)
    {
        const int threads = 256;
        const int64_t nthreads64 = (nblocks + threads - 1) / threads;
        const int blocks = static_cast<int>(std::min<int64_t>(
            nthreads64, 65535LL * 16));
        block_maxabs_kernel<<<blocks, threads, 0, stream>>>(
            d_float, d_block_max, nblocks, numel);
    }
    if (cudaGetLastError() != cudaSuccess) return fail();

    // 4. Sync stream so block_max is ready for host readback
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

    // 5. Read back block_max → host, compute E4M3 scales and global max
    float global_max_abs = 0.0f;
    {
        std::vector<float> host_block_max(static_cast<std::size_t>(nblocks));
        if (cudaMemcpy(host_block_max.data(), d_block_max,
                       nblocks * sizeof(float), cudaMemcpyDeviceToHost)
                != cudaSuccess)
            return false;

        for (int64_t i = 0; i < nblocks; i++) {
            float v = host_block_max[static_cast<std::size_t>(i)];
            if (v > global_max_abs) global_max_abs = v;
        }

        if (!std::isfinite(global_max_abs) || global_max_abs == 0.0f)
            global_max_abs = 1.0f / 128.0f;
        // E2M1 max magnitude is 6.0 — map the global max onto the top level.
        // Per-block E4M3 scales are stored relative to the global max so that
        //   dequant = E2M1(q) * e4m3_block_scale * global_scale  ≈  input
        // (i.e. the quantizer divides by the same product).
        global_scale = global_max_abs / 6.0f;

        scales_e4m3.assign(static_cast<std::size_t>(nblocks), 0);
        std::vector<float> host_block_scales(static_cast<std::size_t>(nblocks));
        for (int64_t i = 0; i < nblocks; i++) {
            float max_val = host_block_max[static_cast<std::size_t>(i)];
            float s = (max_val == 0.0f)
                ? (1.0f / 128.0f)
                : (max_val / global_max_abs);
            uint8_t e4 = lsxcommon::float_to_e4m3(s);
            scales_e4m3[static_cast<std::size_t>(i)] = e4;
            // Device-side block scales feed the quantizer, which divides by the
            // full scale product (e4m3 * global_scale) — matching the dequant.
            host_block_scales[static_cast<std::size_t>(i)] =
                lsxcommon::e4m3_to_float(e4) * global_scale;
        }

        // Upload float scales to device (async)
        if (cudaMemcpyAsync(d_block_scales, host_block_scales.data(),
                            nblocks * sizeof(float), cudaMemcpyHostToDevice,
                            stream) != cudaSuccess)
            return fail();
    }

    // 7. Per-block quantize + pack
    {
        // One thread packs 2 elements; launch enough blocks to cover all of
        // them (the earlier fixed 512x256 grid only touched 262144 elems).
        const int64_t pair_threads = (numel + 1) / 2;
        const int pack_block = 256;
        const int pack_grid = static_cast<int>(
            (pair_threads + pack_block - 1) / pack_block);
        quantize_pack_perblock_kernel<<<pack_grid, pack_block, 0, stream>>>(
            d_float, d_packed, d_block_scales, numel);
        if (cudaGetLastError() != cudaSuccess) return fail();
    }

    // 8. Copy packed data device → host (async)
    packed.resize(static_cast<std::size_t>(npacked));
    if (cudaMemcpyAsync(packed.data(), d_packed, npacked,
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess)
        return fail();

    // 9. Final sync — also catches any error from the async copy/kernels
    // above that hadn't yet surfaced (cudaGetLastError() only reports
    // launch-time errors, not asynchronous execution failures).
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    if (cudaGetLastError() != cudaSuccess) return false;

    return true;
}

// ── F8_E4M3 + F32 128x128 tile scales -> BF16 ───────────────────────────────
__global__ void fp8_f32tile128_to_bf16_kernel(const uint8_t *__restrict__ src,
                                              const float *__restrict__ scale,
                                              uint16_t *__restrict__ dst,
                                              int64_t numel, int64_t cols,
                                              int64_t sc_tiles)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x
                    + threadIdx.x;
    if (i >= numel) return;
    const int64_t r = i / cols;
    const int64_t c = i % cols;
    const float v = kernels::F8E4m3ToFloat(src[i])
                  * scale[(r / 128) * sc_tiles + (c / 128)];
    uint32_t bits = __float_as_uint(v);
    bits += 0x7FFF + ((bits >> 16) & 1);
    dst[i] = static_cast<uint16_t>(bits >> 16);
}

arrow::Status DequantFp8Tile128ToBf16Gpu(const std::vector<uint8_t> &fp8,
                                         const std::vector<int64_t> &shape,
                                         const std::vector<uint8_t> &scale_f32,
                                         const std::vector<int64_t> &scale_shape,
                                         std::vector<uint8_t> &bf16)
{
    if (shape.size() != 2)
        return arrow::Status::Invalid("FP8 tensor must be 2-D");
    if (scale_shape.size() != 2)
        return arrow::Status::Invalid("scale must be 2-D");
    const int64_t rows = shape[0], cols = shape[1];
    const int64_t sr = scale_shape[0], sc = scale_shape[1];
    if (rows <= 0 || cols <= 0)
        return arrow::Status::Invalid("empty FP8 tensor");
    if (sr != (rows + 127) / 128 || sc != (cols + 127) / 128)
        return arrow::Status::Invalid("scale tile grid mismatch: expected ",
                                      (rows + 127) / 128, " x ",
                                      (cols + 127) / 128);
    const int64_t numel = rows * cols;
    if (static_cast<int64_t>(fp8.size()) != numel)
        return arrow::Status::Invalid("fp8 byte size != rows*cols");
    if (static_cast<int64_t>(scale_f32.size()) != sr * sc * 4)
        return arrow::Status::Invalid("scale byte size != SR*SC*4");

    uint8_t *d_fp8 = nullptr;
    float *d_scale = nullptr;
    uint16_t *d_out = nullptr;
    auto cleanup = [&] {
        cudaFree(d_fp8);
        cudaFree(d_scale);
        cudaFree(d_out);
    };
    if (cudaMalloc(&d_fp8, fp8.size()) != cudaSuccess
        || cudaMalloc(&d_scale, scale_f32.size()) != cudaSuccess
        || cudaMalloc(&d_out, numel * 2) != cudaSuccess)
    {
        cleanup();
        return arrow::Status::IOError("cudaMalloc failed: ",
                                      cudaGetErrorString(cudaGetLastError()));
    }
    cudaStream_t stream = nullptr;
    if (cudaMemcpyAsync(d_fp8, fp8.data(), fp8.size(),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess
        || cudaMemcpyAsync(d_scale, scale_f32.data(), scale_f32.size(),
                           cudaMemcpyHostToDevice, stream) != cudaSuccess)
    {
        cleanup();
        return arrow::Status::IOError("H2D copy failed: ",
                                      cudaGetErrorString(cudaGetLastError()));
    }
    const int threads = 256;
    const int64_t grid64 = (numel + threads - 1) / threads;
    const int blocks = static_cast<int>(std::min<int64_t>(grid64, 65535LL * 16));
    fp8_f32tile128_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        d_fp8, d_scale, d_out, numel, cols, sc);
    if (cudaGetLastError() != cudaSuccess)
    {
        cleanup();
        return arrow::Status::IOError("kernel launch failed: ",
                                      cudaGetErrorString(cudaGetLastError()));
    }
    bf16.resize(static_cast<size_t>(numel) * 2);
    if (cudaMemcpyAsync(bf16.data(), d_out, bf16.size(),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess
        || cudaStreamSynchronize(stream) != cudaSuccess)
    {
        cleanup();
        return arrow::Status::IOError("D2H copy failed: ",
                                      cudaGetErrorString(cudaGetLastError()));
    }
    cleanup();
    return arrow::Status::OK();
}

// ── Residual plane (second NVFP4 pass) ──────────────────────────────────────
// The 4-bit plane cannot express every near-tie decision: on phi-4 the DET-02
// answer flips on the base alone, and a per-layer ablation showed the error is
// spread over all layers (there is no single tensor to keep high precision).
// A second NVFP4 plane carrying the RESIDUAL (w - dequant(base)) doubles the
// effective precision for one extra GEMV with acc=true, reusing the same codec,
// schema, loader and kernels.
__global__ void subtract_dequant_kernel(float *__restrict__ x,
                                        const uint8_t *__restrict__ packed,
                                        const uint8_t *__restrict__ scales,
                                        float base_gs, int64_t n)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        const uint8_t byte = packed[i >> 1];
        const int nib = (i & 1) ? (byte >> 4) : (byte & 0x0F);
        const float scale =
            gpu::nvfp4::E4M3ScaleToFloat(scales[i >> 4]) * base_gs;
        x[i] -= gpu::nvfp4::E2M1Value(nib) * scale;
    }
}

// ── MXFP8 (E4M3 + UE8M0/32) -> BF16 ─────────────────────────────────────────
arrow::Status DequantMxfp8ToBf16Gpu(const std::vector<uint8_t> &fp8,
                                    const std::vector<int64_t> &shape,
                                    const std::vector<uint8_t> &e8m0,
                                    const std::vector<int64_t> &e8m0_shape,
                                    std::vector<uint8_t> &bf16)
{
    if (shape.size() != 2 || e8m0_shape.size() != 2)
        return arrow::Status::Invalid("MXFP8 tensor and scales must be 2-D");
    const int64_t rows = shape[0], cols = shape[1];
    const int64_t sr = e8m0_shape[0], sc = e8m0_shape[1];
    if (rows <= 0 || cols <= 0 || sr <= 0 || sc <= 0)
        return arrow::Status::Invalid("empty MXFP8 tensor");
    if (rows % sr != 0 || cols % sc != 0)
        return arrow::Status::Invalid("MXFP8 scale grid does not tile ",
                                      rows, "x", cols, " by ", sr, "x", sc);
    const int64_t numel = rows * cols;
    if (static_cast<int64_t>(fp8.size()) != numel)
        return arrow::Status::Invalid("MXFP8 payload size mismatch");
    if (static_cast<int64_t>(e8m0.size()) != sr * sc)
        return arrow::Status::Invalid("MXFP8 scale size mismatch");

    uint8_t *d_raw = nullptr;
    uint8_t *d_scales = nullptr;
    float *d_f32 = nullptr;
    uint16_t *d_out = nullptr;
    cudaStream_t stream = nullptr;
    auto cleanup = [&] {
        if (stream) cudaStreamSynchronize(stream);
        cudaFree(d_raw);
        cudaFree(d_scales);
        cudaFree(d_f32);
        cudaFree(d_out);
        if (stream) cudaStreamDestroy(stream);
    };
    if (cudaStreamCreate(&stream) != cudaSuccess ||
        cudaMalloc(&d_raw, fp8.size()) != cudaSuccess ||
        cudaMalloc(&d_scales, e8m0.size()) != cudaSuccess ||
        cudaMalloc(&d_f32, static_cast<size_t>(numel) * sizeof(float)) !=
            cudaSuccess ||
        cudaMalloc(&d_out, static_cast<size_t>(numel) * sizeof(uint16_t)) !=
            cudaSuccess) {
        cleanup();
        return arrow::Status::OutOfMemory("MXFP8 dequant allocation failed");
    }
    if (cudaMemcpyAsync(d_raw, fp8.data(), fp8.size(), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaMemcpyAsync(d_scales, e8m0.data(), e8m0.size(),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cleanup();
        return arrow::Status::IOError("MXFP8 H2D failed");
    }
    convert_kernel<<<512, 256, 0, stream>>>(d_raw, d_f32, numel, 1, d_scales,
                                            cols, sc, rows / sr, cols / sc);
    if (cudaGetLastError() != cudaSuccess) {
        cleanup();
        return arrow::Status::ExecutionError("MXFP8 convert kernel failed");
    }
    f32_to_bf16_kernel<<<512, 256, 0, stream>>>(d_f32, d_out, numel);
    if (cudaGetLastError() != cudaSuccess) {
        cleanup();
        return arrow::Status::ExecutionError("BF16 convert kernel failed");
    }
    bf16.resize(static_cast<size_t>(numel) * 2);
    if (cudaMemcpyAsync(bf16.data(), d_out, bf16.size(),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        cleanup();
        return arrow::Status::IOError("MXFP8 dequant D2H failed");
    }
    cleanup();
    return arrow::Status::OK();
}

bool quantize_residual_tensor_gpu(const uint8_t *raw_data, int64_t numel,
                                  const std::string &dtype,
                                  const std::vector<int64_t> &tensor_shape,
                                  const std::vector<uint8_t> &base_packed,
                                  const std::vector<uint8_t> &base_scales,
                                  float base_global_scale,
                                  std::vector<uint8_t> &packed,
                                  std::vector<uint8_t> &scales_e4m3,
                                  float &global_scale)
{
    if (numel <= 0 || base_packed.empty() || base_scales.empty()) return false;
    const int dc = dtype_code(dtype);
    // MXFP4 has no residual path: dtype_byte_size() cannot express 2 elements
    // per byte, so a caller passing it would under-allocate d_raw by 2x. Fail
    // loudly instead of reading half a tensor as floats.
    if (dc == 5) return false;
    const int64_t raw_size = numel * dtype_byte_size(dc);
    if (raw_size <= 0) return false;

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return false;
    uint8_t *d_raw = nullptr;
    float *d_f32 = nullptr;
    uint8_t *d_bp = nullptr;
    uint8_t *d_bs = nullptr;
    auto cleanup = [&]() {
        if (d_raw) cudaFree(d_raw);
        if (d_f32) cudaFree(d_f32);
        if (d_bp) cudaFree(d_bp);
        if (d_bs) cudaFree(d_bs);
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    };
    if (cudaMalloc(reinterpret_cast<void **>(&d_raw), raw_size) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&d_f32),
                   numel * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&d_bp), base_packed.size()) !=
            cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&d_bs), base_scales.size()) !=
            cudaSuccess) {
        cleanup();
        return false;
    }
    const bool ok_copy =
        cudaMemcpyAsync(d_raw, raw_data, raw_size, cudaMemcpyHostToDevice,
                        stream) == cudaSuccess &&
        cudaMemcpyAsync(d_bp, base_packed.data(), base_packed.size(),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess &&
        cudaMemcpyAsync(d_bs, base_scales.data(), base_scales.size(),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess;
    if (!ok_copy) { cleanup(); return false; }
    convert_kernel<<<512, 256, 0, stream>>>(d_raw, d_f32, numel, dc, nullptr, 0,
                                           0, 0, 0);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }
    subtract_dequant_kernel<<<512, 256, 0, stream>>>(d_f32, d_bp, d_bs,
                                                     base_global_scale, numel);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return false; }
    std::vector<uint8_t> residual(static_cast<size_t>(numel) * sizeof(float));
    const bool ok_read =
        cudaMemcpyAsync(residual.data(), d_f32, residual.size(),
                        cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess;
    cleanup();
    if (!ok_read || cudaGetLastError() != cudaSuccess) return false;

    // Same codec, same schema: the F32 residual goes through the ordinary
    // quantizer so both planes are interchangeable to every consumer.
    return quantize_tensor_gpu(residual.data(), numel, "F32", nullptr,
                               tensor_shape, {}, packed, scales_e4m3,
                               global_scale);
}

bool quantize_residual_tensor_gpu_scaled(
    const uint8_t *raw_data, int64_t numel, const std::string &dtype,
    const std::vector<int64_t> &tensor_shape, const uint8_t *e8m0_scales,
    const std::vector<int64_t> &e8m0_scale_shape,
    const std::vector<uint8_t> &base_packed,
    const std::vector<uint8_t> &base_scales, float base_global_scale,
    std::vector<uint8_t> &packed, std::vector<uint8_t> &scales_e4m3,
    float &global_scale)
{
    if (numel <= 0 || base_packed.empty() || base_scales.empty() ||
        e8m0_scales == nullptr)
        return false;
    if (dtype != "F8_E4M3") return false;
    if (tensor_shape.size() != 2 || e8m0_scale_shape.size() != 2)
        return false;
    const int64_t rows = tensor_shape[0], cols = tensor_shape[1];
    const int64_t sr = e8m0_scale_shape[0], sc = e8m0_scale_shape[1];
    if (rows <= 0 || cols <= 0 || sr <= 0 || sc <= 0 || rows % sr != 0 ||
        cols % sc != 0)
        return false;

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return false;
    uint8_t *d_raw = nullptr;
    uint8_t *d_e8m0 = nullptr;
    float *d_f32 = nullptr;
    uint8_t *d_bp = nullptr;
    uint8_t *d_bs = nullptr;
    auto cleanup = [&]() {
        if (d_raw) cudaFree(d_raw);
        if (d_e8m0) cudaFree(d_e8m0);
        if (d_f32) cudaFree(d_f32);
        if (d_bp) cudaFree(d_bp);
        if (d_bs) cudaFree(d_bs);
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    };
    const int64_t scale_numel = sr * sc;
    if (cudaMalloc(reinterpret_cast<void **>(&d_raw),
                   static_cast<size_t>(numel)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&d_e8m0),
                   static_cast<size_t>(scale_numel)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&d_f32),
                   static_cast<size_t>(numel) * sizeof(float)) !=
            cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&d_bp), base_packed.size()) !=
            cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&d_bs), base_scales.size()) !=
            cudaSuccess) {
        cleanup();
        return false;
    }
    const bool ok_copy =
        cudaMemcpyAsync(d_raw, raw_data, static_cast<size_t>(numel),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess &&
        cudaMemcpyAsync(d_e8m0, e8m0_scales,
                        static_cast<size_t>(scale_numel),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess &&
        cudaMemcpyAsync(d_bp, base_packed.data(), base_packed.size(),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess &&
        cudaMemcpyAsync(d_bs, base_scales.data(), base_scales.size(),
                        cudaMemcpyHostToDevice, stream) == cudaSuccess;
    if (!ok_copy) {
        cleanup();
        return false;
    }
    convert_kernel<<<512, 256, 0, stream>>>(d_raw, d_f32, numel, 1, d_e8m0,
                                            cols, sc, rows / sr, cols / sc);
    if (cudaGetLastError() != cudaSuccess) {
        cleanup();
        return false;
    }
    subtract_dequant_kernel<<<512, 256, 0, stream>>>(d_f32, d_bp, d_bs,
                                                     base_global_scale, numel);
    if (cudaGetLastError() != cudaSuccess) {
        cleanup();
        return false;
    }
    std::vector<uint8_t> residual(static_cast<size_t>(numel) * sizeof(float));
    const bool ok_read =
        cudaMemcpyAsync(residual.data(), d_f32, residual.size(),
                        cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess;
    cleanup();
    if (!ok_read || cudaGetLastError() != cudaSuccess) return false;
    return quantize_tensor_gpu(residual.data(), numel, "F32", nullptr,
                               tensor_shape, {}, packed, scales_e4m3,
                               global_scale);
}

} // namespace gpu
} // namespace lsxcommon

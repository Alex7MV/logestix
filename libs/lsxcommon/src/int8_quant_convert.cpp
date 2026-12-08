// int8_quant_convert.cpp — the converter-side wrapper that moves one 2-D weight
// from host memory through the quantizer and back (see int8_quant.h).
//
// Host TU on purpose: every converter that produces the `int8-w8a16` profile is
// a `.cpp`, and giving them a kernel launch each is how two families end up with
// two launch geometries. The device work is `RunInt8QuantizePerChannel`, the
// same entry the tests pin.

#include "lsxcommon/int8_quant.h"

#include "lsxcommon/log.h"

#include <absl/strings/str_format.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace lsxcommon {
namespace int8q {

namespace {

bool DtypeOf(const std::string &dtype, LxDtype *out, size_t *elem)
{
    if (dtype == "BF16" || dtype == "bf16") {
        *out = LxDtype::kBF16;
        *elem = 2;
        return true;
    }
    if (dtype == "F16" || dtype == "fp16" || dtype == "float16") {
        *out = LxDtype::kF16;
        *elem = 2;
        return true;
    }
    if (dtype == "F32" || dtype == "float32" || dtype == "fp32") {
        *out = LxDtype::kF32;
        *elem = 4;
        return true;
    }
    return false;
}

} // namespace

bool QuantizeWeightToPlane(const uint8_t *raw_data, int64_t numel,
                           const std::string &dtype,
                           const std::vector<int64_t> &shape,
                           std::vector<uint8_t> &q,
                           std::vector<uint8_t> &scale_f32)
{
    if (raw_data == nullptr || shape.size() != 2) return false;
    if (shape[0] <= 0 || shape[1] <= 0) return false;
    if (shape[0] * shape[1] != numel) return false;
    LxDtype dt{};
    size_t elem = 0;
    if (!DtypeOf(dtype, &dt, &elem)) return false;

    const int rows = static_cast<int>(shape[0]);
    const int cols = static_cast<int>(shape[1]);
    const int64_t src_bytes = numel * static_cast<int64_t>(elem);
    const int64_t q_bytes = static_cast<int64_t>(rows) * cols;
    const int64_t s_bytes = static_cast<int64_t>(rows) * sizeof(float);

    void *d_src = nullptr;
    int8_t *d_q = nullptr;
    float *d_scale = nullptr;
    bool ok = cudaMalloc(&d_src, static_cast<size_t>(src_bytes)) == cudaSuccess;
    if (ok) {
        ok = cudaMalloc(reinterpret_cast<void **>(&d_q),
                        static_cast<size_t>(q_bytes)) == cudaSuccess;
    }
    if (ok) {
        ok = cudaMalloc(reinterpret_cast<void **>(&d_scale),
                        static_cast<size_t>(s_bytes)) == cudaSuccess;
    }
    if (ok) {
        ok = cudaMemcpy(d_src, raw_data, static_cast<size_t>(src_bytes),
                        cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        Int8Plane plane;
        plane.q = d_q;
        plane.scale = d_scale;
        plane.rows = rows;
        plane.cols = cols;
        plane.q_bytes = q_bytes;
        plane.scale_bytes = s_bytes;
        ok = RunInt8QuantizePerChannel(nullptr, d_src, rows, cols, dt, plane) ==
             cudaSuccess;
    }
    if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
    if (ok) {
        q.resize(static_cast<size_t>(q_bytes));
        scale_f32.resize(static_cast<size_t>(s_bytes));
        ok = cudaMemcpy(q.data(), d_q, static_cast<size_t>(q_bytes),
                        cudaMemcpyDeviceToHost) == cudaSuccess;
        if (ok) {
            ok = cudaMemcpy(scale_f32.data(), d_scale,
                            static_cast<size_t>(s_bytes),
                            cudaMemcpyDeviceToHost) == cudaSuccess;
        }
    }
    cudaFree(d_src);
    cudaFree(d_q);
    cudaFree(d_scale);
    if (!ok) {
        q.clear();
        scale_f32.clear();
    }
    return ok;
}

// ── Row-blocked conversion ────────────────────────────────────────────────
//
bool Int8SourceRowBytes(int64_t cols, const std::string &dtype,
                        int64_t *row_bytes)
{
    if (cols <= 0 || row_bytes == nullptr) return false;
    LxDtype dt{};
    size_t elem = 0;
    if (!DtypeOf(dtype, &dt, &elem)) return false;
    (void)dt;   // DtypeOf hands back the enum the kernel launch needs; a caller
                // that only wants the width does not use it.
    *row_bytes = cols * static_cast<int64_t>(elem);
    return true;
}

int64_t Int8BlockRows(int64_t cols, const std::string &dtype,
                      int64_t max_block_bytes)
{
    LxDtype dt{};
    size_t elem = 0;
    if (cols <= 0 || !DtypeOf(dtype, &dt, &elem)) return 0;
    (void)dt;
    const int64_t per_row = cols * static_cast<int64_t>(elem) + cols +
                            static_cast<int64_t>(sizeof(float));
    const int64_t budget =
        max_block_bytes > 0 ? max_block_bytes : (256 << 20);
    if (budget < per_row) return 0;
    return budget / per_row;
}

// ONE block of rows, already read by the caller. This is the entry the gemma-4
// converter uses: it streams row blocks out of the safetensors shard so the
// tensor is never materialised, which is what keeps the peak off the 5.25 GiB
// source copy.
//
// Appends to @p q / @p scale_f32 so a caller can concatenate its way through the
// tensor; QuantizeWeightToPlaneBlocked below is this function in a loop.
bool QuantizeRowBlockToPlane(const uint8_t *raw_block, int64_t n_rows,
                             int64_t cols, const std::string &dtype,
                             std::vector<uint8_t> &q,
                             std::vector<uint8_t> &scale_f32)
{
    if (raw_block == nullptr || n_rows <= 0 || cols <= 0) return false;
    LxDtype dt{};
    size_t elem = 0;
    if (!DtypeOf(dtype, &dt, &elem)) return false;

    const int64_t src_bytes = n_rows * cols * static_cast<int64_t>(elem);
    const int64_t q_bytes = n_rows * cols;
    const int64_t s_bytes = n_rows * static_cast<int64_t>(sizeof(float));

    void *d_src = nullptr;
    int8_t *d_q = nullptr;
    float *d_scale = nullptr;
    // WHICH allocation failed, and against what headroom. A bare
    // `NvMapMemAllocInternalTagged error 12` says only "ENOMEM" and nothing about
    // the request; on a unified-memory board the answer is usually the HOST copy
    // beside it, not the block itself, and that distinction is the difference
    // between shrinking the window and streaming from disk.
    const char *stage = "src";
    auto fail = [&](cudaError_t e) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        log::error(absl::StrFormat(
            "[int8] block of %lld rows x %lld cols failed at %s: %s; wanted "
            "src=%lld q=%lld scale=%lld bytes; device free %lld MiB of %lld MiB",
            static_cast<long long>(n_rows), static_cast<long long>(cols),
            stage, cudaGetErrorString(e),
            static_cast<long long>(src_bytes), static_cast<long long>(q_bytes),
            static_cast<long long>(s_bytes),
            static_cast<long long>(free_b >> 20),
            static_cast<long long>(total_b >> 20)));
    };
    cudaError_t ce = cudaMalloc(&d_src, static_cast<size_t>(src_bytes));
    bool ok = ce == cudaSuccess;
    if (!ok) fail(ce);
    if (ok) {
        stage = "codes";
        ce = cudaMalloc(reinterpret_cast<void **>(&d_q),
                        static_cast<size_t>(q_bytes));
        ok = ce == cudaSuccess;
        if (!ok) fail(ce);
    }
    if (ok) {
        stage = "scales";
        ce = cudaMalloc(reinterpret_cast<void **>(&d_scale),
                        static_cast<size_t>(s_bytes));
        ok = ce == cudaSuccess;
        if (!ok) fail(ce);
    }
    if (ok) {
        stage = "host-to-device copy";
        ce = cudaMemcpy(d_src, raw_block, static_cast<size_t>(src_bytes),
                        cudaMemcpyHostToDevice);
        ok = ce == cudaSuccess;
        if (!ok) fail(ce);
    }
    if (ok) {
        Int8Plane plane;
        plane.q = d_q;
        plane.scale = d_scale;
        plane.rows = static_cast<int>(n_rows);
        plane.cols = static_cast<int>(cols);
        plane.q_bytes = q_bytes;
        plane.scale_bytes = s_bytes;
        stage = "quantize kernel";
        ce = RunInt8QuantizePerChannel(nullptr, d_src, static_cast<int>(n_rows),
                                       static_cast<int>(cols), dt, plane);
        ok = ce == cudaSuccess;
        if (!ok) fail(ce);
    }
    if (ok) {
        stage = "device synchronise";
        ce = cudaDeviceSynchronize();
        ok = ce == cudaSuccess;
        if (!ok) fail(ce);
    }
    if (ok) {
        const size_t at = q.size();
        q.resize(at + static_cast<size_t>(q_bytes));
        const size_t sat = scale_f32.size();
        scale_f32.resize(sat + static_cast<size_t>(s_bytes));
        stage = "codes back to host";
        ce = cudaMemcpy(q.data() + at, d_q, static_cast<size_t>(q_bytes),
                        cudaMemcpyDeviceToHost);
        ok = ce == cudaSuccess;
        if (!ok) fail(ce);
        if (ok) {
            stage = "scales back to host";
            ce = cudaMemcpy(scale_f32.data() + sat, d_scale,
                            static_cast<size_t>(s_bytes),
                            cudaMemcpyDeviceToHost);
            ok = ce == cudaSuccess;
            if (!ok) fail(ce);
        }
    }
    cudaFree(d_src);
    cudaFree(d_q);
    cudaFree(d_scale);
    if (!ok) {
        // Truncate back to where this block started: a caller that loops must
        // not be left holding a half-appended plane it cannot tell from a
        // complete one.
        const size_t wrote = static_cast<size_t>(q_bytes);
        if (q.size() >= wrote) q.resize(q.size() - wrote);
        const size_t swrote = static_cast<size_t>(s_bytes);
        if (scale_f32.size() >= swrote) scale_f32.resize(scale_f32.size() - swrote);
        return false;
    }
    return true;
}

// The whole tensor, in blocks. Same arithmetic, same block sizing, same result as
// QuantizeRowBlockToPlane called once per block — the split is a MEMORY knob
// only, and `tests/test_int8_quant_blocked.cpp` pins that.
//
// The arithmetic is per row, so the window is a MEMORY knob: `scale[r]`
// depends only on row r, and `RunInt8QuantizePerChannel` reduces within a row.
// A caller that does not hold the tensor at all should loop
// QuantizeRowBlockToPlane directly (the gemma-4 converter does).
bool QuantizeWeightToPlaneBlocked(const uint8_t *raw_data, int64_t numel,
                                  const std::string &dtype,
                                  const std::vector<int64_t> &shape,
                                  Int8BlockPlan &plan, std::vector<uint8_t> &q,
                                  std::vector<uint8_t> &scale_f32)
{
    if (raw_data == nullptr || shape.size() != 2) return false;
    const int64_t rows = shape[0];
    const int64_t cols = shape[1];
    if (rows <= 0 || cols <= 0 || rows * cols != numel) return false;
    int64_t row_bytes = 0;
    if (!Int8SourceRowBytes(cols, dtype, &row_bytes)) return false;

    // A row needs its source bytes + its codes + its scale. A ceiling below that
    // cannot be honoured for even one row, and exceeding it silently is the
    // failure this function exists to prevent, so refuse instead.
    const int64_t block_rows =
        std::min(Int8BlockRows(cols, dtype, plan.max_block_bytes), rows);
    if (block_rows <= 0) return false;

    q.clear();
    scale_f32.clear();
    q.reserve(static_cast<size_t>(rows * cols));
    scale_f32.reserve(static_cast<size_t>(rows * sizeof(float)));
    plan.blocks_used = 0;
    plan.peak_device_bytes = 0;

    const int64_t per_row = row_bytes + cols +
                            static_cast<int64_t>(sizeof(float));
    for (int64_t first = 0; first < rows; first += block_rows) {
        const int64_t n = std::min(block_rows, rows - first);
        if (!QuantizeRowBlockToPlane(raw_data + first * row_bytes, n, cols, dtype,
                                     q, scale_f32)) {
            q.clear();
            scale_f32.clear();
            return false;
        }
        const int64_t window = n * per_row;
        if (window > plan.peak_device_bytes) plan.peak_device_bytes = window;
        ++plan.blocks_used;
    }
    return true;
}

} // namespace int8q
} // namespace lsxcommon

// int8_quant_convert.cpp — the converter-side wrapper that moves one 2-D weight
// from host memory through the quantizer and back (see int8_quant.h).
//
// Host TU on purpose: every converter that produces the `int8-w8a16` profile is
// a `.cpp`, and giving them a kernel launch each is how two families end up with
// two launch geometries. The device work is `RunInt8QuantizePerChannel`, the
// same entry the tests pin.

#include "lsxcommon/int8_quant.h"

#include <cuda_runtime.h>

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

} // namespace int8q
} // namespace lsxcommon

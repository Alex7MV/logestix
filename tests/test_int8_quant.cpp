// Task 17 — deterministic per-channel symmetric INT8 weight quantizer.
//
// The quantizer is the converter side of the `int8-w8a16` profile: it turns a
// stored BF16/F16/F32 weight matrix [N,K] into `int8` codes plus one fp32 scale
// per output row. The numeric contract is fixed here, not in the kernel:
//
//   scale[r] = max_abs(w[r, :]) / 127          (0 for an all-zero row)
//   q[r,k]   = clamp(rint(w[r,k] / scale[r]), -127, 127)
//   |dequant(q) - w| <= max_abs[r] / 254       (half a quantisation step)
//
// Symmetric means -128 is never produced, so a row's code range is symmetric
// around zero and the dequantised value cannot drift.
#include <catch2/catch_all.hpp>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "lsxcommon/int8_quant.h"

namespace {

constexpr int kRows = 4;
constexpr int kCols = 64;

struct DeviceBuf {
    void *d = nullptr;
    size_t bytes = 0;
    explicit DeviceBuf(size_t n) : bytes(n)
    {
        REQUIRE(cudaMalloc(&d, n ? n : 1) == cudaSuccess);
    }
    ~DeviceBuf() { cudaFree(d); }
    DeviceBuf(const DeviceBuf &) = delete;
    DeviceBuf &operator=(const DeviceBuf &) = delete;
};

// Row r is filled so that its maximum absolute value is exactly the scale list
// value: one element sits at +/-max, the rest are smaller.
std::vector<float> MakeRows(const std::vector<float> &row_max, int cols)
{
    std::vector<float> w((size_t)kRows * cols, 0.0f);
    uint32_t s = 0x9E3779B9u;
    for (int r = 0; r < kRows; ++r) {
        for (int k = 0; k < cols; ++k) {
            s = s * 1664525u + 1013904223u;
            const float u = (float)((s >> 8) % 2001) / 1000.0f - 1.0f;
            w[(size_t)r * cols + k] = u * row_max[r] * 0.9f;
        }
        w[(size_t)r * cols + (r * 7) % cols] = row_max[r];  // exact max
    }
    return w;
}

// The value the artifact actually holds: the kernel quantizes the stored
// dtype's view of the weight, not the fp32 the converter read, so the reference
// must be that same view or the comparison charges the quantizer for the
// storage dtype's own rounding.
std::vector<float> Stored(const std::vector<float> &w, lsxcommon::gemv::LxDtype dt)
{
    std::vector<float> out(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        if (dt == lsxcommon::gemv::LxDtype::kF16)
            out[i] = __half2float(__float2half(w[i]));
        else if (dt == lsxcommon::gemv::LxDtype::kBF16)
            out[i] = __bfloat162float(__float2bfloat16(w[i]));
        else
            out[i] = w[i];
    }
    return out;
}

struct Run {
    std::vector<int8_t> q;
    std::vector<float> scale;
    cudaError_t status = cudaSuccess;
};

// Uploads `w` as `dt`, runs the quantizer, copies both outputs back.
Run Quantize(const std::vector<float> &w, int rows, int cols,
             lsxcommon::gemv::LxDtype dt)
{
    std::vector<__half> h16;
    std::vector<__nv_bfloat16> hbf;
    const void *host = w.data();
    size_t elem = sizeof(float);
    if (dt == lsxcommon::gemv::LxDtype::kF16) {
        h16.resize(w.size());
        for (size_t i = 0; i < w.size(); ++i) h16[i] = __float2half(w[i]);
        host = h16.data();
        elem = sizeof(__half);
    } else if (dt == lsxcommon::gemv::LxDtype::kBF16) {
        hbf.resize(w.size());
        for (size_t i = 0; i < w.size(); ++i) hbf[i] = __float2bfloat16(w[i]);
        host = hbf.data();
        elem = sizeof(__nv_bfloat16);
    }
    DeviceBuf src(w.size() * elem);
    DeviceBuf dq((size_t)rows * cols);
    DeviceBuf dscale((size_t)rows * sizeof(float));
    REQUIRE(cudaMemcpy(src.d, host, w.size() * elem, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    lsxcommon::int8q::Int8Plane out;
    out.q = static_cast<int8_t *>(dq.d);
    out.scale = static_cast<float *>(dscale.d);
    out.rows = rows;
    out.cols = cols;
    out.q_bytes = (int64_t)rows * cols;
    out.scale_bytes = (int64_t)rows * sizeof(float);
    Run r;
    r.status = lsxcommon::int8q::RunInt8QuantizePerChannel(nullptr, src.d, rows,
                                                          cols, dt, out);
    REQUIRE(r.status == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    r.q.resize((size_t)rows * cols);
    r.scale.resize(rows);
    REQUIRE(cudaMemcpy(r.q.data(), dq.d, r.q.size(), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(r.scale.data(), dscale.d, rows * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    return r;
}

} // namespace

TEST_CASE("per-channel symmetric quantize lands on max_abs/127 and stays "
          "within half a step")
{
    const std::vector<float> row_max = {1.0f, 0.5f, 0.25f, 2.0f};
    const auto w = MakeRows(row_max, kCols);
    for (auto dt : {lsxcommon::gemv::LxDtype::kF16,
                    lsxcommon::gemv::LxDtype::kBF16,
                    lsxcommon::gemv::LxDtype::kF32}) {
        const Run r = Quantize(w, kRows, kCols, dt);
        const std::vector<float> stored = Stored(w, dt);
        for (int row = 0; row < kRows; ++row) {
            // Every row of the fixture has its exact maximum as an element, and
            // 1, 0.5, 0.25 and 2 are exact in f16 and bf16, so the stored max is
            // the fixture's max and the scale is max_abs/127 exactly.
            const double tol = 1e-6;
            INFO("row " << row << " dtype " << (int)dt);
            REQUIRE(std::fabs(r.scale[row] - row_max[row] / 127.0f) <=
                    (float)(tol * row_max[row] / 127.0));
            REQUIRE(r.scale[row] > 0.0f);
            for (int k = 0; k < kCols; ++k) {
                const size_t i = (size_t)row * kCols + k;
                const float deq = (float)r.q[i] * r.scale[row];
                REQUIRE(std::fabs(deq - stored[i]) <= row_max[row] / 254.0f);
                // Symmetric: the asymmetric code is never produced.
                REQUIRE(r.q[i] != (int8_t)-128);
            }
        }
    }
}

TEST_CASE("a zero row quantizes to scale 0 and all-zero codes, with no NaN")
{
    auto w = MakeRows({1.0f, 0.5f, 0.25f, 2.0f}, kCols);
    for (int k = 0; k < kCols; ++k) w[(size_t)2 * kCols + k] = 0.0f;
    const Run r = Quantize(w, kRows, kCols, lsxcommon::gemv::LxDtype::kF16);
    REQUIRE(r.scale[2] == 0.0f);
    REQUIRE(std::isfinite(r.scale[2]));
    for (int k = 0; k < kCols; ++k) REQUIRE(r.q[(size_t)2 * kCols + k] == 0);
    // A neighbouring row is unaffected: the zero row cannot poison the kernel.
    REQUIRE(r.scale[0] > 0.0f);
}

TEST_CASE("determinism: two runs on identical input are bit-identical")
{
    const auto w = MakeRows({1.0f, 0.5f, 0.25f, 2.0f}, kCols);
    const Run a = Quantize(w, kRows, kCols, lsxcommon::gemv::LxDtype::kBF16);
    const Run b = Quantize(w, kRows, kCols, lsxcommon::gemv::LxDtype::kBF16);
    REQUIRE(a.q == b.q);
    REQUIRE(a.scale == b.scale);
}

TEST_CASE("an undersized output plane is refused, not over-written")
{
    const auto w = MakeRows({1.0f, 0.5f, 0.25f, 2.0f}, kCols);
    DeviceBuf src(w.size() * sizeof(float));
    REQUIRE(cudaMemcpy(src.d, w.data(), w.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    int8_t *q = nullptr;
    float *scale = nullptr;
    REQUIRE(cudaMalloc(&q, (size_t)kRows * kCols) == cudaSuccess);
    REQUIRE(cudaMalloc(&scale, kRows * sizeof(float)) == cudaSuccess);
    lsxcommon::int8q::Int8Plane out;
    out.q = q;
    out.scale = scale;
    out.rows = kRows;
    out.cols = kCols;
    out.q_bytes = (int64_t)kRows * kCols - 1;  // one byte short
    out.scale_bytes = (int64_t)kRows * sizeof(float);
    CHECK(lsxcommon::int8q::RunInt8QuantizePerChannel(
              nullptr, src.d, kRows, kCols, lsxcommon::gemv::LxDtype::kF32,
              out) == cudaErrorInvalidValue);
    out.q_bytes = (int64_t)kRows * kCols;
    out.scale_bytes = (int64_t)kRows * sizeof(float) - 1;
    CHECK(lsxcommon::int8q::RunInt8QuantizePerChannel(
              nullptr, src.d, kRows, kCols, lsxcommon::gemv::LxDtype::kF32,
              out) == cudaErrorInvalidValue);
    cudaFree(q);
    cudaFree(scale);
}

TEST_CASE("the documented error bound is half a quantisation step")
{
    // The helper is the bound the RUNTIME dequant meets, so it carries one ulp
    // of the f32 multiply on top of the exact half-step. It must never fall
    // below the half-step it is named for.
    CHECK(lsxcommon::int8q::Int8MaxAbsErrorBound(0.0f) == 0.0f);
    CHECK(lsxcommon::int8q::Int8MaxAbsErrorBound(1.0f) >= 1.0f / 254.0f);
    CHECK(lsxcommon::int8q::Int8MaxAbsErrorBound(2.0f) >= 2.0f / 254.0f);
    // ... and not by more than the one-ulp slack, or it stops being useful.
    CHECK(lsxcommon::int8q::Int8MaxAbsErrorBound(1.0f) <=
          (1.0f / 254.0f) * 1.001f);
}

TEST_CASE("the realised f32 bound holds on an adversarial tie", "[int8][quant]") {
    // The exact-arithmetic contract is half a step; the dequant multiply is f32,
    // so the realised error exceeds max_abs/254 on a tie. This row is one found
    // by search: the naive half-step is violated, and the helper that claims to
    // bound |dequant - w| must contain it.
    const float mx = 0.2640061676502228f;
    const float tie = 0.25257283449172974f;   // ~ (121.5) * s in f32
    auto w = MakeRows({mx, mx, mx, mx}, kCols);
    w[(size_t)0 * kCols + 5] = mx;            // the row max
    w[(size_t)0 * kCols + 9] = tie;           // the adversarial element
    for (int k = 0; k < kCols; ++k)           // keep every other element small
        if (k != 5 && k != 9) w[(size_t)0 * kCols + k] = 0.0f;

    const Run r = Quantize(w, kRows, kCols, lsxcommon::gemv::LxDtype::kF32);
    REQUIRE(r.scale[0] > 0.0f);
    const float deq = (float)r.q[(size_t)0 * kCols + 9] * r.scale[0];
    const float err = std::fabs(deq - tie);
    const float bound = lsxcommon::int8q::Int8MaxAbsErrorBound(mx);
    INFO("err=" << err << " bound=" << bound << " half-step=" << mx / 254.0f);
    // The exact half-step alone does NOT cover the f32 dequant rounding ...
    CHECK(err > mx / 254.0f);
    // ... so a function named "error bound" has to include the ulp it costs.
    CHECK(err <= bound);
}

TEST_CASE("int8 table dequant is exact per row and accumulates", "[int8-quant]")
{
    // The gather-source dequant: `out[r,c] = (float)q[r,c] * scale[r]`, stored
    // f16. Used to fold an INT8 embedding / hyper-connection table into the
    // fp16 buffer the decode reads, so the values must be the plain per-row
    // product rounded once (not a re-quantization).
    const int rows = 4, cols = 8;
    std::vector<int8_t> q(static_cast<size_t>(rows) * cols);
    std::vector<float> scale = {1.0f, 0.5f, 2.0f, 3.0f};
    for (int i = 0; i < rows * cols; ++i)
        q[static_cast<size_t>(i)] = static_cast<int8_t>((i % 11) - 5);

    int8_t *d_q = nullptr;
    float *d_s = nullptr;
    __half *d_out = nullptr;
    REQUIRE(cudaMalloc(&d_q, q.size()) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_s, scale.size() * sizeof(float)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_out, q.size() * sizeof(__half)) == cudaSuccess);
    REQUIRE(cudaMemcpy(d_q, q.data(), q.size(), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(d_s, scale.data(), scale.size() * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    lsxcommon::gemv::DenseWeight w;
    w.d_data = d_q;
    w.d_scale = d_s;
    w.rows = rows;
    w.cols = cols;
    w.dtype = lsxcommon::gemv::LxDtype::kI8;

    REQUIRE(lsxcommon::int8q::RunInt8DequantRows(nullptr, w, d_out,
                                                 /*acc=*/false) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<__half> got(q.size());
    REQUIRE(cudaMemcpy(got.data(), d_out, q.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            const size_t i = static_cast<size_t>(r) * cols + c;
            const float want =
                __half2float(__float2half_rn(static_cast<float>(q[i]) *
                                             scale[static_cast<size_t>(r)]));
            INFO("r=" << r << " c=" << c);
            REQUIRE(__half2float(got[i]) == want);
        }

    // acc=true adds into the existing fp16 buffer (the residual fold-in shape).
    REQUIRE(lsxcommon::int8q::RunInt8DequantRows(nullptr, w, d_out,
                                                 /*acc=*/true) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<__half> twice(q.size());
    REQUIRE(cudaMemcpy(twice.data(), d_out, q.size() * sizeof(__half),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (size_t i = 0; i < q.size(); ++i)
        REQUIRE(__half2float(twice[i]) ==
                __half2float(__float2half_rn(__half2float(got[i]) +
                                             __half2float(got[i]))));

    cudaFree(d_q);
    cudaFree(d_s);
    cudaFree(d_out);
}

TEST_CASE("int8 table dequant rejects a non-int8 handle", "[int8-quant]")
{
    __half buf[8] = {};
    lsxcommon::gemv::DenseWeight w;   // default: absent
    REQUIRE(lsxcommon::int8q::RunInt8DequantRows(nullptr, w, buf, false) ==
            cudaErrorInvalidValue);
    w.d_data = buf;
    w.rows = 1;
    w.cols = 8;
    w.dtype = lsxcommon::gemv::LxDtype::kF16;   // valid() but not int8
    REQUIRE(lsxcommon::int8q::RunInt8DequantRows(nullptr, w, buf, false) ==
            cudaErrorInvalidValue);
}

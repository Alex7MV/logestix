// lsx_kernels_moe_act.cu — the two activations and the weighted sum the routed
// -MoE layer needs on the DEVICE, as a shared layer instead of a per-family
// static kernel.
//
// Why this exists. The hybrid seam (lsxcommon::cpu::moe::RunRoutedMoeHybrid)
// runs the GPU hit-subset and the CPU cold-subset for one layer, and both halves
// must be activated and combined by the SAME arithmetic or the parity gate would
// be comparing two different definitions of an expert rather than two placements
// of one. The gated activation and the weighted sum existed only as file-static
// kernels inside gigachat_moe_inference_pipeline.cu, so there was no launcher to
// pass in.
//
// The bodies are the GigaChat pipeline's, verbatim (gigachat_moe_inference_pipeline.cu
// lines ~55-72): `silu_f(clamp(g)) * clamp(u)` written through __half, and
// `sum_e coeff[e] * (float)y[e][i]` accumulated in f32 over ascending e. A family
// that adopts these launchers keeps its bits; the relu^2 variant matches
// nemotron_shared::relu2_half_kernel.
//
// Neutral by contract: no family name, no family header, no family constant
// (test_model_independence_guard enforces it for this object library).
#include "lsxcommon/lsx_kernels_moe_act.h"

#include "lsx_device_math.h"

#include <cuda_fp16.h>

namespace lsxcommon {
namespace moe {
namespace kernels {

namespace {

// gigachat_moe_device_math.h::SwigluLimitElement, device side: the gate is
// clamped from ABOVE only, the up branch symmetrically.
__device__ __forceinline__ float SwigluLimitElement(float g, float u, float limit)
{
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(fminf(u, limit), -limit);
    }
    // v * (1/(1+exp(-v))), the same form as gigachat_moe_device_math.h::Silu.
    // The algebraically equivalent division is a different rounding and would
    // put this kernel out of step with the family paths it stands in for.
    return (g * (1.0f / (1.0f + expf(-g)))) * u;
}

__global__ void swiglu_half_kernel(const __half *__restrict__ gate,
                                   const __half *__restrict__ up, float limit,
                                   int n, __half *__restrict__ mid)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        mid[i] = __float2half(
            SwigluLimitElement(__half2float(gate[i]), __half2float(up[i]), limit));
}

__global__ void relu2_half_kernel(const __half *__restrict__ in, int n,
                                  __half *__restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __half2float(in[i]);
    const float r = v > 0.0f ? v : 0.0f;
    out[i] = __float2half(r * r);
}

// `add` is deliberately absent: moe_weighted_sum_kernel overwrites, and the
// seam's output buffer is zeroed before the batch for exactly that reason.
__global__ void weighted_sum_kernel(const __half *__restrict__ y,
                                    const float *__restrict__ w, int k,
                                    int n, float *__restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (int e = 0; e < k; ++e)
        acc += w[e] * __half2float(y[static_cast<size_t>(e) * n + i]);
    out[i] = acc;
}

__global__ void add_f32_kernel(const float *__restrict__ a,
                               const float *__restrict__ b, int n,
                               float *__restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// Slot-major division-form SwiGLU (moe_gemv_swiglu_batch_kernel's body).
__global__ void swiglu_slot_major_div_kernel(const __half *__restrict__ ygu,
                                             int n_half, int I,
                                             __half *__restrict__ hbuf)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_half) return;
    const int s = i / I;
    const int j = i - s * I;
    const __half g = ygu[static_cast<int64_t>(s) * 2 * I + j];
    const __half u = ygu[static_cast<int64_t>(s) * 2 * I + I + j];
    const float gf = __half2float(g);
    const float uf = __half2float(u);
    hbuf[i] = __float2half((gf / (1.0f + expf(-gf))) * uf);
}

// Ordered weighted sum (moe_gemv_reduce_batch_kernel's body, acc = 0,
// scale = 1): ascending s, f32 accumulate.
__global__ void ordered_weighted_sum_kernel(const __half *__restrict__ rows,
                                            const float *__restrict__ coeffs,
                                            int count, int n,
                                            float *__restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float t = 0.0f;
    for (int s = 0; s < count; ++s) {
        const float scale = 1.0f;
        t += coeffs[s] * scale *
             __half2float(rows[static_cast<int64_t>(s) * n + i]);
    }
    out[i] = t;
}

} // namespace

cudaError_t RunMoeSwigluHalf(cudaStream_t stream, const __half *gate,
                             const __half *up, int n, float limit, __half *out)
{
    if (gate == nullptr || up == nullptr || out == nullptr || n <= 0)
        return cudaErrorInvalidValue;
    const int threads = 256;
    swiglu_half_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        gate, up, limit, n, out);
    return cudaGetLastError();
}

cudaError_t RunMoeRelu2Half(cudaStream_t stream, const __half *in, int n,
                            __half *out)
{
    if (in == nullptr || out == nullptr || n <= 0) return cudaErrorInvalidValue;
    const int threads = 256;
    relu2_half_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(in, n,
                                                                          out);
    return cudaGetLastError();
}

cudaError_t RunMoeWeightedSum(cudaStream_t stream, const __half *rows,
                              const float *coeffs, int count, int n, float *out)
{
    if (rows == nullptr || coeffs == nullptr || out == nullptr || count <= 0 ||
        n <= 0)
        return cudaErrorInvalidValue;
    const int threads = 256;
    weighted_sum_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
        rows, coeffs, count, n, out);
    return cudaGetLastError();
}

cudaError_t RunMoeAddF32(cudaStream_t stream, const float *a, const float *b,
                         int n, float *out)
{
    if (a == nullptr || b == nullptr || out == nullptr || n <= 0)
        return cudaErrorInvalidValue;
    const int threads = 256;
    add_f32_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(a, b, n,
                                                                        out);
    return cudaGetLastError();
}

// Shims with the seam's function-pointer signatures, so a caller passes the
// neutral kernel without writing a lambda that would have to match by hand.
cudaError_t SeamGatedAct(cudaStream_t s, const __half *gate, const __half *up,
                         int n, float limit, __half *out)
{
    return RunMoeSwigluHalf(s, gate, up, n, limit, out);
}

cudaError_t RunMoeSwigluSlotMajorDivHalf(cudaStream_t stream,
                                         const __half *ygu, int n, int inter,
                                         __half *hbuf)
{
    if (ygu == nullptr || hbuf == nullptr || n <= 0 || inter <= 0)
        return cudaErrorInvalidValue;
    const int n_half = n * inter;
    swiglu_slot_major_div_kernel<<<(n_half + 255) / 256, 256, 0, stream>>>(
        ygu, n_half, inter, hbuf);
    return cudaGetLastError();
}

cudaError_t RunMoeOrderedWeightedSum(cudaStream_t stream, const __half *rows,
                                     const float *coeffs, int count, int n,
                                     float *out)
{
    if (rows == nullptr || coeffs == nullptr || out == nullptr || count <= 0 ||
        n <= 0)
        return cudaErrorInvalidValue;
    ordered_weighted_sum_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        rows, coeffs, count, n, out);
    return cudaGetLastError();
}

cudaError_t SeamUngatedAct(cudaStream_t s, const __half *in, int n, __half *out)
{
    return RunMoeRelu2Half(s, in, n, out);
}

cudaError_t SeamWeightedSum(cudaStream_t s, const __half *rows,
                            const float *coeffs, int count, int n, float *out)
{
    return RunMoeWeightedSum(s, rows, coeffs, count, n, out);
}

} // namespace kernels
} // namespace moe
} // namespace lsxcommon

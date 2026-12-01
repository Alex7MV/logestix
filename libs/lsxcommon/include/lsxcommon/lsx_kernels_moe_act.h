// lsx_kernels_moe_act.h — neutral device activations and weighted sum for a
// routed-MoE layer (see lsx_kernels_moe_act.cu for why they live here).
//
// Reachable from `.cu`, so: POD, no absl, no Arrow, no family headers.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace lsxcommon {
namespace moe {
namespace kernels {

// mid[i] = silu(clamp(gate[i], max=limit)) * clamp(up[i], -limit, limit), all
// through __half. limit <= 0 disables the clamp.
cudaError_t RunMoeSwigluHalf(cudaStream_t stream, const __half *gate,
                             const __half *up, int n, float limit, __half *out);

// out[i] = relu(in[i])^2, through __half (Nemotron's activation).
cudaError_t RunMoeRelu2Half(cudaStream_t stream, const __half *in, int n,
                            __half *out);

// out[i] = sum_{e<count} coeffs[e] * (float)rows[e*n + i], f32 accumulate
// over ascending e. Overwrites; never adds.
cudaError_t RunMoeWeightedSum(cudaStream_t stream, const __half *rows,
                              const float *coeffs, int count, int n, float *out);

// The same three with the exact signatures lsxcommon::cpu::moe's
// RoutedMoeSpec expects, so a caller does not hand-write matching lambdas.
cudaError_t SeamGatedAct(cudaStream_t s, const __half *gate, const __half *up,
                         int n, float limit, __half *out);
cudaError_t SeamUngatedAct(cudaStream_t s, const __half *in, int n, __half *out);
cudaError_t SeamWeightedSum(cudaStream_t s, const __half *rows,
                            const float *coeffs, int count, int n, float *out);

} // namespace kernels
} // namespace moe
} // namespace lsxcommon

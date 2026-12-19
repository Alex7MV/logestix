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

// out[i] = a[i] + b[i] (f32). The hybrid seam's device-side join: the CPU half's
// row is H2D'd and added to the GPU half's weighted sum on the stream, so the
// layer never pays a host round trip (D2H of the partial, sync, host add, H2D).
cudaError_t RunMoeAddF32(cudaStream_t stream, const float *a, const float *b,
                         int n, float *out);

// Slot-major gated SwiGLU, DIVISION form (silu = g / (1 + exp(-g)), no clamp),
// exactly the arithmetic of the GLM-MoE batched routed chain's activation
// (moe_gemv_swiglu_batch_kernel): ygu is [n][2*inter] halves (gate rows then
// up rows per slot), hbuf is [n][inter] halves. The device expf is hardware
// (MUFU.EX2) and not replicable bit-for-bit on the host, so a family whose
// device path uses this form runs the activation here when the hybrid seam
// computes the gate/up projections on the host: same kernel body, same bits.
cudaError_t RunMoeSwigluSlotMajorDivHalf(cudaStream_t stream,
                                         const __half *ygu, int n, int inter,
                                         __half *hbuf);

// out[i] = sum_{s<count} coeffs[s] * (float)rows[s*n + i] over ascending s,
// the arithmetic of moe_gemv_reduce_batch_kernel with a zeroed accumulator
// and no per-slot prescale. Used by the hybrid seam's ordered join (all K
// router slots in router order, whatever placement each one got).
cudaError_t RunMoeOrderedWeightedSum(cudaStream_t stream, const __half *rows,
                                     const float *coeffs, int count, int n,
                                     float *out);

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

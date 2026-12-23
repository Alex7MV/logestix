#pragma once

// ZONOS3-specific CUDA kernels. Model-neutral GEMMs (NVFP4, GDN, full
// attention, dense MLP, routed experts) stay in their shared layers; this file
// owns only the ZONOS embedding, AttnRes, router-selection and text-head
// semantics.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

#include "lsxcommon/lsx_moe_inference.h"
#include "lsxcommon/lsx_inference_nvfp4.h"

namespace lsxcommon::zonos {

// out[row] = rmsnorm(emb_audio0[audio_pad] + emb_audio1[audio_pad] +
//                    emb_text[text_id], eps)  (non-affine).
void ZonosEmbedNorm(cudaStream_t stream, const int32_t *text_ids,
                    int audio_pad, const __nv_bfloat16 *emb_audio0,
                    const __nv_bfloat16 *emb_audio1,
                    const __nv_bfloat16 *emb_text, __half *out, int rows,
                    int hidden, float eps, float output_scale);

// bank[block] = x (FP32 copy of the residual stream).
void ZonosAttnResStore(cudaStream_t stream, const __half *x, float *bank,
                       int block, int rows, int n_blocks, int hidden);

// Block AttnRes mix + RMSNorm*gain. `bank` holds `n_completed` FP32 sources;
// `partial` is the current FP16 residual. `rstd` (optional) is computed on the
// rounded FP16 output, matching the source's router input factor.
void ZonosAttnResMix(cudaStream_t stream, const __half *partial,
                     const float *bank, const float *queries, int q_index,
                     int n_completed, int n_blocks, const float *gain,
                     __half *out, float *rstd, int rows, int hidden,
                     float eps, float rstd_eps = -1.0f);

// Select top-k experts from NVFP4-router logits. Selection uses
// logit - balancing_bias; weights are softmax over the selected unbiased
// logits, in descending selection order (ties -> lower expert id).
void ZonosRouterSelect(cudaStream_t stream, const __half *router_logits,
                       const float *rstd, const float *bias,
                       moe::MoERoutedSlot *slots, int rows, int experts,
                       int topk);

// logits[row, v] = softcap(head[v] . hidden[row]).
void ZonosTextHead(cudaStream_t stream, const __half *hidden,
                   const __nv_bfloat16 *head, float *logits, int rows,
                   int vocab, int hidden_size, float softcap);

// Greedy argmax, ties to the lowest index.
void ZonosArgmax(cudaStream_t stream, const float *logits, int vocab,
                 int32_t *out_id);

// x[i] += residual[i] (FP16).
void ZonosAddInPlace(cudaStream_t stream, __half *x, const __half *residual,
                     int64_t n);

} // namespace lsxcommon::zonos

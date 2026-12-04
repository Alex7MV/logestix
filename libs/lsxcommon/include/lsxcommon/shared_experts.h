#pragma once

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <arrow/ipc/reader.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

//==============================================================================
// Shared Expert structural module — Blackwell (CC 12.0)
//
// Two responsibilities:
//   1. Host-side zero-copy Arrow ingest of the NVFP4-packed shared expert
//      weights (per layer), caching exact raw byte offsets + lengths into a
//      structural descriptor registry (SharedExpertDb).
//   2. GPU dequantization of the packed E2M1 nibbles back to FP16 using the
//      per-block E4M3 scale descriptors and the global float multiplier.
//
// No dynamic memory management happens inside the execution loop — the kernel
// only touches pre-allocated VRAM arenas.
//==============================================================================

namespace lsxcommon {
namespace gpu {

// NVFP4 block size (elements per per-block E4M3 scale descriptor).
constexpr int kVFP4BlockSize = 16;

struct SharedExpertDescriptor {
    int      layer = 0;
    // Packed NVFP4 payload (E2M1 nibbles).
    int64_t  packed_offset = 0;    // raw byte offset relative to file start
    int64_t  packed_bytes  = 0;    // packed payload length in bytes
    const uint8_t* host_ptr = nullptr;  // direct pointer into the mmap
    // Per-block E4M3 scale descriptors.
    int64_t  scale_offset = 0;
    int64_t  scale_bytes  = 0;
    const uint8_t* scale_host_ptr = nullptr;
    // Element count derived from the packed payload (2 elems per byte).
    int64_t  num_elements = 0;
    // Global float multiplier (dequant: value = E2M1 * block_scale * gs).
    float    global_scale = 1.0f;
};

struct SharedExpertDb {
    std::vector<SharedExpertDescriptor> w1;   // index == layer
    std::vector<SharedExpertDescriptor> w2;
    std::vector<SharedExpertDescriptor> w3;
    std::shared_ptr<arrow::io::MemoryMappedFile> mmap;  // keeps the mapping alive
    int64_t       file_size = 0;
    const uint8_t* file_base = nullptr;  // start of the mapped region
    std::string   error_msg;

    bool empty() const { return w1.empty() && w2.empty() && w3.empty(); }
    int  num_layers() const { return static_cast<int>(w1.size()); }
};

// Parses a pinned/shared_experts.arrow MemoryMappedFile, extracts the
// per-layer shared expert blocks (w1/w2/w3), and caches raw byte offsets,
// lengths, element counts and global scales into `db`. The `db` keeps the
// mmap alive so the cached host pointers stay valid.
arrow::Status load_shared_experts_metadata(
    const std::shared_ptr<arrow::io::MemoryMappedFile>& mmap,
    SharedExpertDb& db);

// Dequantizes one NVFP4-packed weight tensor:
//   output[i] = E2M1(nibble_i) * E4M3(block_scale) * global_scale
// Returns cudaErrorInvalidValue on null pointers / size mismatches without
// launching. On launch, returns cudaGetLastError().
cudaError_t dequant_shared_nvfp4(
    cudaStream_t stream,
    const uint8_t* d_packed, int64_t packed_bytes,
    const uint8_t* d_scales, int64_t scales_bytes,
    float global_scale,
    __half* d_output, int64_t num_elements,
    // `acc`: accumulate into d_output instead of overwriting it. This is what
    // folds a residual NVFP4 plane (w - dequant(base)) into a pre-dequantized
    // fp16 table at LOAD time, so the decode path costs nothing extra. The add
    // rounds once, after the second dot — the same contract the decode-side
    // accumulate has.
    bool acc = false);

// FP32-output variant of the above. NOT currently wired into any live
// dequant path — verified against the real DeepSeek-V4-Flash safetensors
// headers that both routed- and shared-expert weights actually go through
// converter.cpp's passthrough path (F8_E4M3/I8 + F8_E8M0-tiled scale, not
// E4M3-per-16 + global_scale), so this format only applies to weights that
// go through fresh GPU NVFP4 quantization (see quantize_tensor_gpu).
cudaError_t dequant_shared_nvfp4_f32(
    cudaStream_t stream,
    const uint8_t* d_packed, int64_t packed_bytes,
    const uint8_t* d_scales, int64_t scales_bytes,
    float global_scale,
    float* d_output, int64_t num_elements);

// Dequantizes one routed-expert fp4-packed weight tensor:
//   output[i] = E2M1(nibble_i) * F8_E8M0(scale[i >> 5])
// Row-major [rows, cols] with packed bytes [rows, cols/2] and scales
// [rows, cols/32]. cols must be a multiple of 32. Returns cudaErrorInvalidValue
// on null pointers / size mismatches without launching.
cudaError_t dequant_fp4_e8m0(
    cudaStream_t stream,
    const uint8_t* d_packed, int64_t packed_bytes,
    const uint8_t* d_scales, int64_t scales_bytes,
    float* d_output, int64_t num_elements);

cudaError_t dequant_fp4_e8m0_half(
    cudaStream_t stream,
    const uint8_t* d_packed, int64_t packed_bytes,
    const uint8_t* d_scales, int64_t scales_bytes,
    __half* d_output, int64_t num_elements);

// FP16-output routed-expert dequant with the per-128 activation scale fused
// into the weights (replaces the separate fuse_act_scale_into_weights_kernel
// read-modify-write pass over the full dequanted matrix):
//   output[i] = E2M1(nibble_i) * F8_E8M0(scale[i >> 5]) * act_scales[(i % K) / 128]
// Row-major [rows, K]; K must be a multiple of 128 so a 32-element scale
// group never crosses an act-scale boundary.
cudaError_t dequant_fp4_e8m0_half_actscale(
    cudaStream_t stream,
    const uint8_t* d_packed, int64_t packed_bytes,
    const uint8_t* d_scales, int64_t scales_bytes,
    const float* d_act_scales, int K,
    __half* d_output, int64_t num_elements);

// Dequantizes one shared-expert F8 weight tensor:
//   output[i] = F8_E4M3(w[i]) * F8_E8M0(scale[r/128, c/128])
// 1 byte per element, per-128x128 tile E8M0 scales (same as attention weights).
// cols = number of columns in the [rows, cols] weight matrix.
cudaError_t dequant_shared_f8(
    cudaStream_t stream,
    const uint8_t* d_weights, int64_t n_bytes,
    const uint8_t* d_scales, int64_t scale_bytes,
    float* d_output, int64_t num_elements, int64_t cols);

cudaError_t dequant_shared_f8_half(
    cudaStream_t stream,
    const uint8_t* d_weights, int64_t n_bytes,
    const uint8_t* d_scales, int64_t scale_bytes,
    __half* d_output, int64_t num_elements, int64_t cols);

// Repacks flat E8M0 scales (1 byte per 32 elements, routed-expert layout)
// into repo-canonical UE4M3 pow2 scales (1 byte per 16 elements, the layout
// consumed by qwen::tc::RunQwenTcNvfp4Gemm). Mapping: E = e8 - 120 for
// e8 in [121..135]; e8 <= 120 -> 0 (decodes as zero scale, mirroring the
// FP16 subnormal underflow of 2^(e8-127)); e8 > 135 clamps to 15 and must
// be rejected earlier by ValidateE8m0Range. num_elements must be a multiple
// of 32. Returns cudaErrorInvalidValue on null pointers / bad geometry.
cudaError_t RepackE8m0ToUe4m3(cudaStream_t stream,
                              const uint8_t *d_e8m0, int64_t num_elements,
                              uint8_t *d_ue4m3);

// Host-side range scan over PINNED source scales (load-time, before H2D).
// Returns false and fills *bad_offset with the first offending index when
// any scale byte exceeds 135 (value class outside the UE4M3 pow2 contract).
bool ValidateE8m0Range(const uint8_t *h_scales, int64_t scale_bytes,
                       int64_t *bad_offset);

} // namespace gpu
} // namespace lsxcommon

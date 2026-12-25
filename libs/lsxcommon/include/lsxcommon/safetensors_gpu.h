#pragma once

#include <arrow/api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace lsxcommon {
namespace gpu {

// Dequantizes an F8_E4M3 tensor with per-128x128 F32 tile scales into BF16
// (row-major [rows, cols], `bf16.size() == rows*cols*2`). The scale grid must
// be `[ceil(rows/128), ceil(cols/128)]`; a partial last tile is read from the
// grid normally (no clamping needed — the tile index is always in range).
// Used by the offline converters' FP8 -> NVFP4 requant path.
arrow::Status DequantFp8Tile128ToBf16Gpu(const std::vector<uint8_t> &fp8,
                                         const std::vector<int64_t> &shape,
                                         const std::vector<uint8_t> &scale_f32,
                                         const std::vector<int64_t> &scale_shape,
                                         std::vector<uint8_t> &bf16);

// Quantizes `raw_data` (dtype) to NVFP4 E2M1 nibbles + per-16 E4M3 scales +
// a global float scale. If the source weights are already quantized
// (F8_E4M3 / I8), the paired F8_E8M0 per-block scale tensor is passed via
// `e8m0_scales`/`e8m0_scale_shape`/`tensor_shape` and applied during the
// float conversion so the true magnitude is preserved (dequant value is
//   raw_value * e8m0_block_scale).
// Pass e8m0_scales == nullptr when the source is unquantized (BF16/F32/…).
bool quantize_tensor_gpu(const uint8_t *raw_data, int64_t numel,
                         const std::string &dtype,
                         const uint8_t *e8m0_scales,
                         const std::vector<int64_t> &tensor_shape,
                         const std::vector<int64_t> &e8m0_scale_shape,
                         std::vector<uint8_t> &packed,
                         std::vector<uint8_t> &scales_e4m3,
                         float &global_scale);


// Second NVFP4 plane for the residual (w - dequant(base)). Same codec, same
// schema: the caller stores it as the same record with a ".res" name suffix and
// the decode adds it with acc=true. `numel`/`shape` describe the SOURCE tensor;
// `raw_data` is its original dtype.
// Dequantizes an MXFP8 tensor (E4M3 payload + one UE8M0 scale per 32 values,
// scale grid [rows, cols/32]) into BF16 (row-major, 2 bytes/element). The
// conversion is exact for E4M3 x 2^e on the BF16 grid and is used by the
// converters that have to reshape a source projection before re-quantizing
// (GLM-5.4 splits kv_b into the absorbed Wk^T/Wv planes).
arrow::Status DequantMxfp8ToBf16Gpu(const std::vector<uint8_t> &fp8,
                                     const std::vector<int64_t> &shape,
                                     const std::vector<uint8_t> &e8m0,
                                     const std::vector<int64_t> &e8m0_shape,
                                     std::vector<uint8_t> &bf16);

bool quantize_residual_tensor_gpu(const uint8_t *raw_data, int64_t numel,
                                  const std::string &dtype,
                                  const std::vector<int64_t> &tensor_shape,
                                  const std::vector<uint8_t> &base_packed,
                                  const std::vector<uint8_t> &base_scales,
                                  float base_global_scale,
                                  std::vector<uint8_t> &packed,
                                  std::vector<uint8_t> &scales_e4m3,
                                  float &global_scale);

// MXFP8 form of the residual plane: `raw_data` is the E4M3 payload and
// `e8m0_scales` its per-32 exponent companion, so the source value is
// restored before subtracting dequant(base). Same residual codec and schema
// as quantize_residual_tensor_gpu.
bool quantize_residual_tensor_gpu_scaled(
    const uint8_t *raw_data, int64_t numel, const std::string &dtype,
    const std::vector<int64_t> &tensor_shape, const uint8_t *e8m0_scales,
    const std::vector<int64_t> &e8m0_scale_shape,
    const std::vector<uint8_t> &base_packed,
    const std::vector<uint8_t> &base_scales, float base_global_scale,
    std::vector<uint8_t> &packed, std::vector<uint8_t> &scales_e4m3,
    float &global_scale);

}
} // namespace lsxcommon

#pragma once

// ── Per-channel symmetric INT8 weight quantizer (converter side) ───────────
//
// The `int8-w8a16` codec profile stores a 2-D linear weight as
//
//   q[N,K]     int8, row-major, one output row per K-vector
//   scale[N]   fp32, one scale per output row
//
// and the runtime dequantizes inside the GEMV/GEMM epilogue
// (`RunLxGemmVecInt8` / `RunW8A16Gemm`). This is a STORAGE win only: W8A16 has
// no mixed s8 x f16 tensor-core op on GA10x, activations stay f16/bf16 and the
// accumulator is fp32, so the numerics are bounded by the per-channel weight
// rounding above and are identical on every target in the {sm_86, sm_87} set.
//
// Arithmetic (fixed here, pinned by tests/test_int8_quant.cu):
//
//   scale[r] = max_abs(w[r, :]) / 127          (0 for an all-zero row)
//   q[r,k]   = clamp(rint(w[r,k] / scale[r]), -127, 127)
//
// Symmetric: -128 is never produced, so a row's codes are symmetric around zero
// and dequantising cannot drift. In EXACT arithmetic the per-element error is at
// most half a step; the runtime dequantises with an f32 multiply
// (`code * scale`), whose own rounding adds at most one ulp of the product, so
// the realised bound carries that ulp:
//
//   |dequant(q) - w| <= Int8MaxAbsErrorBound(max_abs)
//                     = max_abs * (1/254 + 2^-23)
//
// `tests/test_int8_quant.cu` pins an adversarial tie where the bare half-step is
// exceeded by 2e-5 relative, which is why the helper is not max_abs/254.
//
// Reachable from `.cu`/`.cuh` TUs and from host converter TUs, so it carries
// `<cstdint>`, `<cuda_runtime.h>` and the GEMV dtype vocabulary only: no absl,
// no Arrow, no logging.

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "lsxcommon/lsx_gemv.h"

namespace lsxcommon {
namespace int8q {

using LxDtype = gemv::LxDtype;

// A caller-owned output plane. `q_bytes` / `scale_bytes` are the CAPACITY of
// the two buffers: the entry point refuses an undersized plane instead of
// writing past it, because a converter that under-allocates by one row is a
// silent heap corruption, not a visible failure.
struct Int8Plane {
    int8_t *q = nullptr;          // [rows, cols] row-major
    float *scale = nullptr;       // [rows]
    int rows = 0;
    int cols = 0;
    int64_t q_bytes = 0;          // >= rows * cols
    int64_t scale_bytes = 0;      // >= rows * sizeof(float)
};

// Quantizes `src` [rows, cols] of `src_dtype` into `out`.
//
// Geometry is fixed and device-property-independent: one block of 256 threads
// per row, element loop block-strided, a warp-shuffle max reduction followed by
// a fixed 8-warp shared-memory tree. No atomics, no workspace, no heuristic —
// two runs on the same input produce the same bits on any device, and the same
// bits as the 3090 the profile is accepted on.
cudaError_t RunInt8QuantizePerChannel(cudaStream_t stream, const void *src,
                                      int rows, int cols, LxDtype src_dtype,
                                      Int8Plane out);

// ── Row-blocked conversion: a bounded DEVICE window ────────────────────────
//
// The arithmetic above is PER ROW, so rows are independent and a tensor can be
// quantized in row blocks without changing a single output bit. That matters
// because the one-shot path uploads the whole tensor: the gemma-4 PLE table is
// [262144, 10752] BF16 = 5.62 GiB, plus 2.81 GiB of codes, in one call — which
// on a Jetson Orin NX 16 GB (a 15.29 GiB pool the page cache already shares)
// fails as `cudaMalloc` ENOMEM (measured 2026-12-08, NvMapMemAllocInternalTagged
// error 12). The window is a MEMORY knob only; `tests/test_int8_quant.cu` pins
// that blocked output is bit-identical to one-shot, scales included, so a
// caller can size it down until it fits and change no number.
struct Int8BlockPlan {
    // Ceiling on the device bytes ONE block may hold (source + codes + scales).
    // 0 selects a default (256 MiB), which fits even the smallest board here
    // with room for the decode arena beside it.
    int64_t max_block_bytes = 0;
    // Filled in by the call: how many blocks ran, and the largest window any of
    // them actually held. Reported so a conversion log can state the realised
    // number instead of the requested ceiling.
    int blocks_used = 0;
    int64_t peak_device_bytes = 0;
};

// Converter-side, row-blocked: reads a 2-D weight of @p dtype, quantizes it in
// blocks sized to @p plan, and appends the codes to @p q and the per-row scales
// (fp32, host byte order) to @p scale_f32. Returns false on a malformed shape,
// an unsupported dtype, or a block that cannot make progress (a single row
// larger than the ceiling — the caller's budget is then too small to honour, and
// silently exceeding it is the failure this exists to prevent).
bool QuantizeWeightToPlaneBlocked(const uint8_t *raw_data, int64_t numel,
                                  const std::string &dtype,
                                  const std::vector<int64_t> &shape,
                                  Int8BlockPlan &plan, std::vector<uint8_t> &q,
                                  std::vector<uint8_t> &scale_f32);

// ── Streaming a source that does not fit in host memory ────────────────────
//
// The three entries above take the WHOLE tensor in host memory. On a board whose
// page cache and device pool are one physical memory that is the dominant cost:
// the packed PLE table of gemma-4 E4B is 5.25 GiB of BF16 source, and holding it
// beside the 2.62 GiB of codes it becomes measured 9.69 GiB peak RSS for one
// conversion — over the 15.29 GiB pool's comfortable margin, and the reason that
// conversion failed six times and succeeded on the seventh at identical input.
//
// These three let a caller that OWNS the source plumbing read the tensor one row
// block at a time and hand each block over. The quantiser stays a pure function
// of host bytes — no file I/O enters this TU — and the arithmetic is identical
// because every scale is derived from ONE row and is therefore independent of how
// the rows are grouped. `tests/test_int8_quant_blocked.cpp` pins that identity.

// Bytes one source row occupies. False for a dtype this profile does not accept.
bool Int8SourceRowBytes(int64_t cols, const std::string &dtype,
                        int64_t *row_bytes);

// Rows one block may hold under `max_block_bytes` (source + codes + scales, the
// same accounting QuantizeWeightToPlaneBlocked uses). 0 when not even one row
// fits, which a caller must treat as a refusal rather than as "keep going".
int64_t Int8BlockRows(int64_t cols, const std::string &dtype,
                      int64_t max_block_bytes);

// Quantizes one block the CALLER already read: rows [first, first+n) of a
// [rows, cols] tensor, `n * cols` elements of `dtype`. Appends to @p q and
// @p scale_f32 exactly as the whole-tensor entry would, so a caller may loop and
// concatenate.
bool QuantizeRowBlockToPlane(const uint8_t *raw_block, int64_t n_rows,
                             int64_t cols, const std::string &dtype,
                             std::vector<uint8_t> &q,
                             std::vector<uint8_t> &scale_f32);

// ── Table dequant (gather sources) ─────────────────────────────────────────
//
// `out[r, c] = (float)q[r, c] * scale[r]`, stored f16; with @p acc the product
// is ADDED into the existing f16 contents. This is the fold-in used where a
// table is a GATHER source rather than a product: the engine dequantizes such a
// table ONCE into the f16 buffer the decode reads, so storing it as int8 costs
// no decode time at all.
//
// Row-major, one thread per element, grid-strided, no atomics and no workspace:
// two runs produce the same bits, and the value is the plain per-row product
// rounded once — a caller must not expect a second quantisation step.
//
// `acc` accumulates in f16 (one rounding of the sum), which is what makes it
// the exact counterpart of the NVFP4 fold-in it replaces.
cudaError_t RunInt8DequantRows(cudaStream_t stream, const gemv::DenseWeight &w,
                               __half *out, bool acc);

// Bound on |dequant(q) - w| for a row whose maximum absolute weight is
// `max_abs_per_channel`: half a quantisation step plus one ulp of the f32
// dequant multiply, i.e. max_abs_per_channel * (1/254 + 2^-23). The exact
// half-step alone is what exact arithmetic would give, not what the kernel
// meets on a tie.
float Int8MaxAbsErrorBound(float max_abs_per_channel);

// ── Converter-side wrapper (host memory in, host memory out) ───────────────
//
// Quantizes one 2-D weight [rows, cols] held in host memory as `dtype`
// ("BF16", "F16" or "F32") and returns the two planes a `PinnedSchema` record
// pair carries: `q` = rows*cols int8 codes, `scale_f32` = rows*4 bytes of fp32.
// The scale tensor is what the converter writes as `<name>.scale` with
// dtype "F32".
//
// Returns false — leaving both outputs in an unspecified state — for a rank
// other than 2, an unsupported dtype, or a CUDA failure. A converter must treat
// false as a hard conversion error: writing a half-armed plane is how a
// plausible-looking artifact fails at load time instead of here.
bool QuantizeWeightToPlane(const uint8_t *raw_data, int64_t numel,
                           const std::string &dtype,
                           const std::vector<int64_t> &shape,
                           std::vector<uint8_t> &q,
                           std::vector<uint8_t> &scale_f32);

} // namespace int8q
} // namespace lsxcommon

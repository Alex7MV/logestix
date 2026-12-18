// cpu_moe.h — the host (AVX-512) routed-expert FFN for MoE decode.
//
// WHY THIS EXISTS. Every large MoE family in this tree routes on the GPU, reads
// the top-k ids back, and streams each cold expert over PCIe before its GEMV can
// start. On a 32 GB card serving a 400B-1T model that copy is the whole wall
// clock: GigaChat4-708B moves ~12 GB per token at the 56.8 GB/s bus ceiling.
// The same bytes already live in 768 GB of DDR5, and this host moves them at
// ~250 GB/s with f32 arithmetic still 3-6x inside the bandwidth limit — so the
// experts can be computed where their bytes are instead of being copied.
//
// Design: docs/superpowers/specs/2026-11-30-host-cpu-moe-backend-design.md
// Plan:   docs/superpowers/plans/2026-11-30-host-cpu-moe-backend.md
//
// NUMERIC SHAPE, stated once because it decides everything below. The device
// path is: gate/up GEMV -> __half, swiglu (clamped, f16) -> __half, down GEMV ->
// __half, then a f32 weighted sum over ascending k. This layer replicates all
// four f16 boundaries and the same k order, and the only dequant tables it has
// are the codec's own (E2M1 from nvfp4_codec.h's predicate, UE4M3 from
// nvfp4_scale.h). What differs from the device is therefore ACCUMULATION ORDER
// alone — which is why the class is R1-with-top-k-parity, not bit-exact with the
// GPU (docs/numeric-contract.md §1.1).
//
// DETERMINISM. Determinism here is per-row: every output element is produced by
// exactly one thread, so the result does not depend on the pool size or on how
// rows are split across workers. It does depend on which ISA path ran: the
// AVX-512 form reduces per-lane and the scalar fallback keeps one running sum,
// so those two agree only within the parity bound, not bit for bit. Dispatch is
// cached per process, so one host always runs one path — which is the property
// R1 needs (`docs/numeric-contract.md` §1.1: `cpu:*` is not an R3 peer of any
// GPU, and the hybrid class is R1 with mandatory top-k parity).
//
// REACHABLE FROM .cu/.cuh (the family pipelines include it), so: POD, <cstdint>,
// <vector>, plain std — no abseil containers, no Arrow, no CUDA headers, no
// exceptions. That is an AGENTS.md invariant (test_absl_container_guard).
#pragma once

#include <cstdint>
#include <atomic>
#include <vector>

namespace lsxcommon {
namespace cpu {

class ThreadPool;

namespace moe {

// One projection of one expert, as the on-disk ExpertSchema stores it.
//
// Layout, matching the device decode exactly:
//   * `packed` is E2M1, two elements per byte, LOW nibble first: byte j holds
//     element 2j in bits 0..3 and element 2j+1 in bits 4..7;
//   * `scales` is one unsigned-E4M3 byte per 16 consecutive elements of the row;
//   * `global_scale` is the per-tensor f32 multiplier;
//   * rows are the OUTPUT axis (N), cols the reduction axis (K).
struct Proj {
    const std::uint8_t *packed = nullptr;
    const std::uint8_t *scales = nullptr;
    float global_scale = 1.0f;
    int rows = 0;             // N
    int cols = 0;             // K
    bool ok() const
    {
        return packed != nullptr && scales != nullptr && rows > 0 && cols > 0 &&
               cols % 16 == 0;
    }
};

// How a family's routed experts are activated.
//
//   kSiluGated    gate and up planes, silu(clamp(gate)) * clamp(up): GigaChat,
//                 DeepSeek, Mistral, Kimi, GLM -- every gated SwiGLU family.
//   kRelu2Ungated up only, relu(x)^2: Nemotron-3.-Ultra and -Lightning. Their
//                 converters legitimately write NO gate plane (a zero-length w1
//                 span, see expert_store.h RecordPlaneLocators), so a gated
//                 kernel would read a zero span and produce garbage.
enum class Activation { kSiluGated, kRelu2Ungated };

// One expert. Gated families fill `gate`; a non-gated family leaves it empty.
struct ExpertView {
    Proj gate;
    Proj up;
    Proj down;
    std::int64_t bytes = 0;   // accounting only, never used for addressing

    bool Valid() const
    {
        const bool body = up.ok() && down.ok();
        if (!body) return false;
        // A gated view must carry a real gate plane; an ungated one must not
        // pretend to. Both directions are defects, so neither is tolerated.
        return gate.packed == nullptr || gate.ok();
    }
};

// ── Codec tables ──────────────────────────────────────────────────────────
//
// 16 and 256 entries, built once from the canonical codecs (never hand-copied:
// a duplicated table is how a family silently diverges from the runtime). The
// vector kernel gathers through the E2M1 table, which is what makes the decode
// cost a permute instead of a branch.
const float *E2M1Table();       // [16], indexed by nibble
const float *E4M3ScaleTable();  // [256], index 0..127 meaningful; 128..255 = same byte & 0x7F

// ── The row dot ───────────────────────────────────────────────────────────
//
// y = sum over k of decode(packed/scales)[k] * x[k], in f32, row-owned.
// Returns false (without touching *out) on a malformed Proj or a row/length
// mismatch. `x_len` must equal p.cols.
bool RowDot(const Proj &p, const float *x, int x_len, int row, float *out);

// Tolerance-class fast row dot (numeric-contract §1.2, class R1).
//
// Same value as RowDot, reduced with vector accumulator lanes instead of the
// device's 32-lane chunk order: deterministic per host and across pool sizes
// (a row is still owned by one thread), NOT bit-identical to RowDot. Measured
// ~2x the device-order AVX-512 path on this host; callers opt in through
// MoeShape::fast_dot. A shape the vector walk cannot take (cols % 32 != 0) or
// a host without AVX-512 defers to RowDot, bit-for-bit.
bool RowDotFast(const Proj &p, const float *x, int x_len, int row, float *out);

// The scalar implementation, exposed only so a test can check the fallback path
// independently of the vector one.
//
// The two are NOT bit-identical and cannot be: SIMD accumulates each element's
// contributions in its own lane and tree-reduces the lanes at the end, while the
// scalar loop keeps one running sum — different reduction trees, different
// rounding. Both are correct (each within the parity bound of an exact
// reference) and each is deterministic per host, which is what R1 requires.
// Never call this in production code.
bool RowDotScalarForTest(const Proj &p, const float *x, int x_len, int row,
                         float *out);

// True when this host has AVX-512 F/BW/VL/DQ; cached after the first call.
bool HostHasAvx512();
// True when the AVX-512 path (not the scalar fallback) is what RowDot runs.
bool UsingAvx512Path();

// ── Replicated device math ────────────────────────────────────────────────
//
// The device rounds four times per expert (gate GEMV, up GEMV, activation, down
// GEMV) and clamps inside the activation. Reproducing those four boundaries is
// what keeps the CPU/GPU difference down to accumulation order; skipping any one
// of them moves logits far more than the parity bound allows.
float RoundF16(float v);

// gigachat_moe_device_math.h::SwigluLimitElement, host side: clamp the gate from
// above and the up branch symmetrically, then silu(g) * u. limit <= 0 disables
// the clamp (DeepSeek/Mistral pass 0; GigaChat passes 10).
float SwigluLimitElement(float g, float u, float limit);

// relu(x)^2, the Nemotron activation.
float Relu2(float v);

// ── One expert's routed FFN ───────────────────────────────────────────────
//
// The geometry of a layer's experts. Every expert of a layer shares it, which is
// why it lives here and not in ExpertView.
//
//   `in`    the expert input width: the hidden size for a plain MoE, or the
//           latent width for a family with a latent bridge (Nemotron Ultra: 2048).
//   `inter` the per-expert intermediate width (I).
//   `out`   the expert output width: `in` for a plain MoE, the latent width for
//           a bridged one.
struct MoeShape {
    int in = 0;
    int inter = 0;
    int out = 0;
    float swiglu_limit = 0.0f;   // > 0 clamps gate/up; 0 = no clamp
    Activation act = Activation::kSiluGated;
    // Clamped relu2 (Mistral 5): clamp*tanh(v/clamp), then relu, squared and
    // f16-rounded exactly where the device's clamped-relu2 kernel does. 0 keeps
    // the plain Relu2 boundary.
    float relu2_clamp = 0.0f;
    // Keep the down projection's output in f32 (the device's F32 expert-batch
    // output) instead of rounding it to f16 before the coefficient weighting.
    bool down_f32_rows = false;
    // Tolerance-class vector dot (RowDotFast) instead of the device-order dot.
    // Selected by the hybrid R1 class; also unlocks the batched CPU dispatch in
    // the seam (one pool Run for all top-k up rows, one for all output rows).
    bool fast_dot = false;
};

// Per-expert workspace, owned by the caller and reused across tokens: the
// post-activation vector of each of the layer's top-k experts.
//
// There is deliberately no row buffer here. The plan reserved one, but RowDot
// writes a single scalar per row, so the activation lands straight in `mid` and
// a row buffer would be dead weight.
struct ExpertScratch {
    std::vector<float> mid;      // [max_k * inter]
    // Sizes for `shape` and `max_k`. Idempotent, and shrinking never releases:
    // the workspace is reused per token, and a free/alloc pair per expert would
    // show up at 100+ experts per token.
    bool Resize(const MoeShape &shape, int max_k);
};

// y[0..shape.out) += coeff * expert(x), for ONE expert.
//
// Applies the device's four f16 boundaries in the device's order (gate GEMV,
// up GEMV, activation, down GEMV) and accumulates into `y` in f32 — the same
// arithmetic moe_weighted_sum_kernel performs, so successive calls with k
// ascending reproduce the router order.
//
// `k` selects this expert's slot in `scratch.mid` (0 .. max_k-1); two experts
// must never share one. `abort` is optional: when it is observed set, the call
// returns having written nothing.
//
// Thread-safety: exclusive `y` and `scratch`, shared `pool`.
void ExpertFfn(ThreadPool &pool, const ExpertView &e, const MoeShape &shape,
               const float *x, float coeff, int k, ExpertScratch &scratch,
               float *y, const std::atomic<bool> *abort = nullptr);

} // namespace moe
} // namespace cpu
} // namespace lsxcommon

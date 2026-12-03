#include "lsxcommon/qwen_dense_arena.h"

#include <algorithm>
#include <cstdint>

namespace lsxcommon::qwen {

namespace {

// One term of the FP16 arena, padded to the 8-half (16-byte) boundary the
// pipeline's own `adv()` advances by. Keeping the padding in the plan is what
// lets the numbers here be compared against the pipeline's with equality rather
// than "approximately".
size_t PadHalf(size_t elems)
{
    return ((elems + 7) / 8) * 8 * sizeof(uint16_t);
}

} // namespace

DenseArenaPlan PlanDenseArena(const DenseArenaGeometry &g,
                              bool embed_reads_resident,
                              bool head_reads_resident)
{
    const size_t seq = static_cast<size_t>(std::max(1, g.rows));
    const size_t H = static_cast<size_t>(g.hidden);
    const size_t I = static_cast<size_t>(g.intermediate);
    const size_t NH = static_cast<size_t>(g.num_heads);
    const size_t HD = static_cast<size_t>(g.head_dim);
    const size_t NKV = static_cast<size_t>(g.num_kv_heads);
    const size_t nv = static_cast<size_t>(g.nv_heads);
    const size_t V = static_cast<size_t>(g.vocab);
    const size_t VD = static_cast<size_t>(g.value_dim);
    const size_t S = static_cast<size_t>(g.conv_dim);
    const size_t RD = static_cast<size_t>(g.rotary_dim);

    DenseArenaPlan plan;

    // The resident-weight shadows. Their absence is the point of this function;
    // when a caller says the weight is NOT resident, the buffer is required.
    plan.embed_scratch_bytes =
        embed_reads_resident ? 0 : PadHalf(V * H);
    plan.head_scratch_bytes =
        head_reads_resident ? 0 : PadHalf(V * H);

    size_t half_bytes = 0;
    half_bytes += PadHalf(seq * H);            // d_act
    half_bytes += PadHalf(seq * H);            // d_normed (input)
    half_bytes += PadHalf(seq * H);            // d_attn_out
    half_bytes += PadHalf(seq * H);            // d_post_in
    half_bytes += PadHalf(2 * seq * I);        // d_gate (fused-MLP scratch)
    half_bytes += PadHalf(seq * NH * HD * 2);  // d_qc
    half_bytes += PadHalf(seq * NH * HD);      // d_q
    half_bytes += PadHalf(seq * NH * HD);      // d_qgate
    half_bytes += PadHalf(seq * NKV * HD);     // d_k
    half_bytes += PadHalf(seq * NKV * HD);     // d_v
    half_bytes += PadHalf(seq * NH * HD);      // d_attn
    half_bytes += PadHalf(seq * RD);           // d_cos
    half_bytes += PadHalf(seq * RD);           // d_sin
    half_bytes += PadHalf(seq * S);            // d_qkv
    half_bytes += PadHalf(seq * VD);           // d_z
    half_bytes += PadHalf(seq * nv * 2);       // d_ab
    half_bytes += PadHalf(seq * S);            // d_conv
    half_bytes += PadHalf(seq * VD);           // d_core
    half_bytes += PadHalf(seq * VD);           // d_gated
    half_bytes += plan.embed_scratch_bytes;    // d_embed_half (or nothing)
    half_bytes += plan.head_scratch_bytes;     // d_head_half  (or nothing)
    half_bytes += PadHalf(seq * V);            // d_logits
    half_bytes += PadHalf(seq * 2);            // d_ids  (int32, 2 halves each)
    half_bytes += PadHalf(seq * 2);            // d_pos  (int32, 2 halves each)
    plan.half_bytes = (half_bytes + 15) & ~static_cast<size_t>(15);

    // FP32 tail: the GatedDeltaNet gates and the sampler's max-value scratch.
    size_t float_bytes = 0;
    float_bytes += seq * nv * sizeof(float);   // d_gf
    float_bytes += seq * nv * sizeof(float);   // d_betaf
    float_bytes += sizeof(float);              // d_maxv_scratch
    plan.float_bytes = (float_bytes + 15) & ~static_cast<size_t>(15);
    return plan;
}

} // namespace lsxcommon::qwen

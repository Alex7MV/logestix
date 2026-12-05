// RunBatchCopy / ValidateBatch — the preconditions, as a host-only unit.
//
// The documented UB this file exists to make impossible: copies within a batch
// are NOT guaranteed to execute in any order, so a batch that depends on its own
// earlier copies is undefined behaviour — not a race to tolerate. The facade
// rejects that at batch-construction time, where the caller still has a stack
// trace, rather than discovering it as corrupted bytes three modules away.
//
// Host-only: ValidateBatch is a pure function over the batch description, so the
// whole matrix runs on a machine with no device (and on both toolchain
// families). The guarded call itself is device code in src/batch_copy.cu.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/batch_copy.h"

#include <cstdint>
#include <string>
#include <vector>

using lsxcommon::BatchCopyOp;
using lsxcommon::ValidateBatch;

namespace {

// Distinct fake addresses in one flat heap, so overlap arithmetic is ordinary
// integer arithmetic. Alignment is irrelevant to the rule.
std::vector<uint8_t> g_heap(1 << 16);
uint8_t *At(size_t offset) { return g_heap.data() + offset; }

} // namespace

TEST_CASE("batch_copy: an empty batch and a zero-byte op are accepted",
          "[batch_copy][rules]") {
    // The degenerate shapes a caller hits on the first token. A zero-length copy
    // is a legal copy of nothing, and a caller that builds a batch per slot will
    // produce one the moment a slot is empty.
    CHECK(ValidateBatch(nullptr, 0, cudaMemcpySrcAccessOrderStream, false).empty());

    const BatchCopyOp one{At(0), At(1024), 0};
    CHECK(ValidateBatch(&one, 1, cudaMemcpySrcAccessOrderStream, false).empty());

    // A zero-byte op mixed into a non-empty batch is still just a copy of
    // nothing; it must not be treated as "no op" (that would let a caller think
    // the batch was validated) nor as an overlap (a zero range overlaps nothing).
    const BatchCopyOp ops[3] = {{At(0), At(1024), 64},
                                {At(2048), At(3072), 0},
                                {At(4096), At(5120), 64}};
    CHECK(ValidateBatch(ops, 3, cudaMemcpySrcAccessOrderStream, false).empty());
}

TEST_CASE("batch_copy: overlapping source ranges are rejected",
          "[batch_copy][rules]") {
    // op1's source is inside op0's source: within-batch order is unspecified, so
    // whichever runs first decides what the other reads.
    const BatchCopyOp ops[2] = {{At(0), At(4096), 256},
                                {At(2048), At(4224), 256}};
    const std::string why =
        ValidateBatch(ops, 2, cudaMemcpySrcAccessOrderStream, false);
    REQUIRE_FALSE(why.empty());
    // The message must name the offenders: "a batch is invalid" sends the
    // operator to a disassembler.
    CHECK(why.find("0") != std::string::npos);
    CHECK(why.find("1") != std::string::npos);
    CHECK(why.find("source") != std::string::npos);
}

TEST_CASE("batch_copy: overlapping destination ranges are rejected",
          "[batch_copy][rules]") {
    const BatchCopyOp ops[2] = {{At(0), At(4096), 256},
                                {At(64), At(8192), 256}};
    const std::string why =
        ValidateBatch(ops, 2, cudaMemcpySrcAccessOrderStream, false);
    REQUIRE_FALSE(why.empty());
    CHECK(why.find("destination") != std::string::npos);
}

TEST_CASE("batch_copy: a destination that overlaps another op's source is rejected",
          "[batch_copy][rules]") {
    // The classic slot-streaming mistake: slot n+1's source is slot n's
    // destination. The API's one documented hazard, in its most direct form.
    const BatchCopyOp ops[2] = {{At(4096), At(0), 256},
                                {At(8192), At(4096), 256}};
    const std::string why =
        ValidateBatch(ops, 2, cudaMemcpySrcAccessOrderStream, false);
    REQUIRE_FALSE(why.empty());
    CHECK(why.find("source") != std::string::npos);
    CHECK(why.find("destination") != std::string::npos);
}

TEST_CASE("batch_copy: adjacent (touching but disjoint) ranges are independent",
          "[batch_copy][rules]") {
    // [0,256) then [256,512): no shared byte. An off-by-one here would refuse
    // the most common contiguous-slot layout in the tree.
    const BatchCopyOp ops[2] = {{At(4096), At(0), 256},
                                {At(8192), At(256), 256}};
    CHECK(ValidateBatch(ops, 2, cudaMemcpySrcAccessOrderStream, false).empty());

    // The same adjacency on the destination side.
    const BatchCopyOp dst_adj[2] = {{At(4096), At(0), 256},
                                    {At(8192), At(256), 256}};
    CHECK(ValidateBatch(dst_adj, 2, cudaMemcpySrcAccessOrderStream, false)
              .empty());
}

TEST_CASE("batch_copy: Any is rejected on the bit-exact path",
          "[batch_copy][rules]") {
    // Not because the bytes would differ — they cannot — but because `Any`
    // permits the driver to read the source AFTER the call returns, at a time we
    // do not control, and the C++ spelling adds that the choice "can change
    // across CUDA releases". That is an unpinned read; the r3 path does not take
    // unpinned reads.
    const BatchCopyOp ops[1] = {{At(4096), At(0), 256}};
    const std::string why =
        ValidateBatch(ops, 1, cudaMemcpySrcAccessOrderAny, false);
    REQUIRE_FALSE(why.empty());
    CHECK(why.find("Any") != std::string::npos);

    // ... and it stays rejected inside capture too, so a caller cannot reach it
    // by wrapping the same batch in a graph.
    CHECK_FALSE(ValidateBatch(ops, 1, cudaMemcpySrcAccessOrderAny, true).empty());
}

TEST_CASE("batch_copy: DuringApiCall is rejected inside a capture region",
          "[batch_copy][rules]") {
    // Measured P6 on 2026-12-05: cudaMemcpyBatchAsync returns
    // cudaErrorInvalidValue for DuringApiCall inside capture, because capture
    // records rather than executes — "the source was read while this call ran"
    // has no meaning at replay. Outside capture it is legitimate and fast (it
    // removes the need to synchronize afterwards).
    const BatchCopyOp ops[1] = {{At(4096), At(0), 256}};
    CHECK(ValidateBatch(ops, 1, cudaMemcpySrcAccessOrderDuringApiCall, false)
              .empty());

    const std::string why =
        ValidateBatch(ops, 1, cudaMemcpySrcAccessOrderDuringApiCall, true);
    REQUIRE_FALSE(why.empty());
    CHECK(why.find("capture") != std::string::npos);

    // Stream is the only order that survives capture, and it must stay legal
    // there or the facade would have no capturable mode at all.
    CHECK(ValidateBatch(ops, 1, cudaMemcpySrcAccessOrderStream, true).empty());
}

TEST_CASE("batch_copy: an invalid access order is rejected",
          "[batch_copy][rules]") {
    const BatchCopyOp ops[1] = {{At(4096), At(0), 256}};
    CHECK_FALSE(
        ValidateBatch(ops, 1, cudaMemcpySrcAccessOrderInvalid, false).empty());
}

TEST_CASE("batch_copy: a null pointer with a non-zero size is rejected",
          "[batch_copy][rules]") {
    // A null dst/src with bytes > 0 is a caller bug the API would report as
    // cudaErrorInvalidValue at best, or fault on. Rejecting it here names the
    // op index, which the API's error code cannot.
    const BatchCopyOp bad_dst[1] = {{nullptr, At(0), 64}};
    const std::string dst_why =
        ValidateBatch(bad_dst, 1, cudaMemcpySrcAccessOrderStream, false);
    REQUIRE_FALSE(dst_why.empty());
    CHECK(dst_why.find("0") != std::string::npos);

    const BatchCopyOp bad_src[1] = {{At(0), nullptr, 64}};
    CHECK_FALSE(
        ValidateBatch(bad_src, 1, cudaMemcpySrcAccessOrderStream, false)
            .empty());

    // A null pointer with zero bytes copies nothing, so it is not a defect.
    const BatchCopyOp null_zero[1] = {{nullptr, nullptr, 0}};
    CHECK(ValidateBatch(null_zero, 1, cudaMemcpySrcAccessOrderStream, false)
              .empty());
}

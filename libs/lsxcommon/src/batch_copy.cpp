// ValidateBatch — the batch preconditions, host-only.
//
// Kept in a .cpp (not the header, not the .cu) for one reason: every rule here is
// arithmetic over pointers and sizes, so it must be testable on a machine with no
// device and on both toolchain families. The guarded call lives in batch_copy.cu.
#include "lsxcommon/batch_copy.h"

#include <cstdint>
#include <string>

namespace lsxcommon {
namespace {

// Half-open interval arithmetic. Wrapping is impossible in practice (these are
// addresses and byte counts from one process), but a range whose end wraps would
// silently compare as disjoint, so the test is written as `begin < other_end`
// pairs rather than `end > begin && ...`.
bool RangesOverlap(uintptr_t a_begin, size_t a_bytes, uintptr_t b_begin,
                   size_t b_bytes)
{
    if (a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t a_end = a_begin + a_bytes;
    const uintptr_t b_end = b_begin + b_bytes;
    return a_begin < b_end && b_begin < a_end;
}

std::string PairMessage(size_t i, size_t j, const char *what)
{
    return "batched copy op " + std::to_string(i) + " and op " +
           std::to_string(j) + " have overlapping " + what +
           " ranges: within a batch, copies are not guaranteed to execute in any "
           "order, so specifying dependent copies is undefined behavior (split "
           "the batch, or order them across two calls)";
}

} // namespace

std::string ValidateBatch(const BatchCopyOp *ops, size_t n,
                          cudaMemcpySrcAccessOrder order, bool in_capture)
{
    // Access order first: it is a property of the whole call, and a caller that
    // passed `Any` on the bit-exact path has a design error that no amount of
    // range checking would surface.
    switch (order) {
    case cudaMemcpySrcAccessOrderStream:
        break;
    case cudaMemcpySrcAccessOrderDuringApiCall:
        if (in_capture)
            return "cudaMemcpySrcAccessOrderDuringApiCall is not usable inside a "
                   "stream capture region: capture records rather than executes, "
                   "so 'the source is read while this call runs' has no meaning "
                   "at replay time (the API rejects it with "
                   "cudaErrorInvalidValue; measured 2026-12-05). Use "
                   "cudaMemcpySrcAccessOrderStream inside capture.";
        break;
    case cudaMemcpySrcAccessOrderAny:
        return "cudaMemcpySrcAccessOrderAny is forbidden on the bit-exact path: "
               "it permits the driver to read the source after the call returns, "
               "and CUDA documents that the choice can change across releases — "
               "an unpinned read. Use Stream (source valid in stream order) or "
               "DuringApiCall (read completed before the call returns).";
    default:
        return "cudaMemcpySrcAccessOrder is not a valid access order (Invalid / "
               "out of range): every copy in the batch must carry a valid order";
    }

    if (n == 0) return {}; // a batch of nothing is a legal no-op
    if (ops == nullptr)
        return "batch count is non-zero but the op list is null";

    // A null pointer with a non-zero size is a caller bug; rejecting it here
    // names the index, which the API's single error code cannot.
    for (size_t i = 0; i < n; ++i) {
        if (ops[i].bytes == 0) continue; // a copy of nothing copies nothing
        if (ops[i].src == nullptr)
            return "batched copy op " + std::to_string(i) +
                   " has a null source with " + std::to_string(ops[i].bytes) +
                   " bytes to copy";
        if (ops[i].dst == nullptr)
            return "batched copy op " + std::to_string(i) +
                   " has a null destination with " +
                   std::to_string(ops[i].bytes) + " bytes to copy";
    }

    const auto src_of = [ops](size_t i) {
        return reinterpret_cast<uintptr_t>(ops[i].src);
    };
    const auto dst_of = [ops](size_t i) {
        return reinterpret_cast<uintptr_t>(ops[i].dst);
    };

    for (size_t i = 0; i < n; ++i) {
        if (ops[i].bytes == 0) continue;
        for (size_t j = i + 1; j < n; ++j) {
            if (ops[j].bytes == 0) continue;
            // Independent copies, four ways: the API's hazard is any overlap
            // between one op's writes and another's reads, so all four pairings
            // are checked. src/src and dst/dst overlaps matter because two
            // unordered copies writing one byte is a lost update, not a copy.
            if (RangesOverlap(src_of(i), ops[i].bytes, src_of(j), ops[j].bytes))
                return PairMessage(i, j, "source");
            if (RangesOverlap(dst_of(i), ops[i].bytes, dst_of(j), ops[j].bytes))
                return PairMessage(i, j, "destination");
            if (RangesOverlap(src_of(i), ops[i].bytes, dst_of(j), ops[j].bytes))
                return PairMessage(i, j, "source/destination");
            if (RangesOverlap(dst_of(i), ops[i].bytes, src_of(j), ops[j].bytes))
                return PairMessage(i, j, "source/destination");
        }
    }
    return {};
}

} // namespace lsxcommon

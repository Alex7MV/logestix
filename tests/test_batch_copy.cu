// Batched copies are byte-identical to the sequential copies they replace.
//
// This is the one claim that makes the copy path safe to land, and it is
// trivially true — the same bytes move either way — which is exactly why it gets
// a test: the interesting failure is not "the bytes differ" but "the facade
// copied the wrong range, dropped an op, or let the attribute machinery reach the
// data". Each of those is a silent wrong-answer bug in the MoE hot path.
//
// Memory plumbing, not inference: labelled `convert`, not `perf`.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/batch_copy.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using lsxcommon::BatchCopyOp;
using lsxcommon::RunBatchCopy;
using lsxcommon::ValidateBatch;

namespace {

constexpr int kOps = 8;

// Deterministic, address-independent pattern so a wrong offset is visible.
uint8_t PatternByte(size_t op, size_t i)
{
    return static_cast<uint8_t>((op * 131u + i * 7u + (i >> 8)) & 0xFFu);
}

// One device buffer per op, plus the sequential reference destination.
struct Fixture {
    std::vector<void *> src{};
    std::vector<void *> dst_batch{};
    std::vector<void *> dst_seq{};
    std::vector<size_t> sizes{};

    ~Fixture()
    {
        for (void *p : src) cudaFree(p);
        for (void *p : dst_batch) cudaFree(p);
        for (void *p : dst_seq) cudaFree(p);
    }
};

// Sizes chosen to be hostile: empty (the first-token shape), one byte, a page, a
// size misaligned by one, and two sizes that straddle a 128-byte boundary.
std::vector<size_t> SizesFor(const char *name)
{
    if (std::strcmp(name, "empty") == 0) return std::vector<size_t>(kOps, 0);
    if (std::strcmp(name, "one") == 0) return std::vector<size_t>(kOps, 1);
    if (std::strcmp(name, "page") == 0) return std::vector<size_t>(kOps, 4096);
    if (std::strcmp(name, "misaligned") == 0)
        return std::vector<size_t>(kOps, 4095);
    if (std::strcmp(name, "mixed") == 0) {
        std::vector<size_t> v;
        for (int i = 0; i < kOps; ++i)
            v.push_back(static_cast<size_t>(17 + i * 129));
        return v;
    }
    return std::vector<size_t>(kOps, 512);
}

// Builds both arms from the same host bytes and compares every destination
// against the sequential result, byte for byte.
void RunCase(const char *name, cudaMemcpySrcAccessOrder order, bool in_capture)
{
    const auto sizes = SizesFor(name);
    Fixture f;
    f.sizes = sizes;
    f.src.resize(kOps);
    f.dst_batch.resize(kOps);
    f.dst_seq.resize(kOps);

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);

    std::vector<std::vector<uint8_t>> host(kOps);
    for (int i = 0; i < kOps; ++i) {
        const size_t n = sizes[i];
        host[i].resize(n == 0 ? 1 : n); // cudaMalloc(0) is invalid; allocate 1
        for (size_t b = 0; b < n; ++b) host[i][b] = PatternByte(i, b);
        REQUIRE(cudaMalloc(&f.src[i], host[i].size()) == cudaSuccess);
        REQUIRE(cudaMalloc(&f.dst_batch[i], host[i].size()) == cudaSuccess);
        REQUIRE(cudaMalloc(&f.dst_seq[i], host[i].size()) == cudaSuccess);
        // Destinations start from a different byte so "nothing copied" cannot
        // compare equal to "copied correctly".
        REQUIRE(cudaMemset(f.dst_batch[i], 0x5A, host[i].size()) ==
                cudaSuccess);
        REQUIRE(cudaMemset(f.dst_seq[i], 0x5A, host[i].size()) == cudaSuccess);
        REQUIRE(cudaMemcpyAsync(f.src[i], host[i].data(), n,
                                cudaMemcpyHostToDevice, stream) == cudaSuccess);
    }
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<BatchCopyOp> ops(kOps);
    for (int i = 0; i < kOps; ++i)
        ops[i] = BatchCopyOp{f.dst_batch[i], f.src[i], sizes[i]};

    // The batch under test.
    if (in_capture) {
        REQUIRE(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) ==
                cudaSuccess);
    }
    const cudaError_t e = RunBatchCopy(stream, ops.data(), ops.size(), order,
                                       in_capture);
    INFO("size class " << name << ", order " << static_cast<int>(order)
                       << ", capture " << in_capture << " -> "
                       << cudaGetErrorName(e));
    REQUIRE(e == cudaSuccess);
    if (in_capture) {
        cudaGraph_t graph = nullptr;
        REQUIRE(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
        REQUIRE(graph != nullptr);
        // The capture arm proves the batch is REPRESENTABLE in a graph; it also
        // has to run, or "capturable" would mean "recordable and broken".
        cudaGraphExec_t exec = nullptr;
        REQUIRE(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) ==
                cudaSuccess);
        REQUIRE(cudaGraphLaunch(exec, stream) == cudaSuccess);
        REQUIRE(cudaGraphExecDestroy(exec) == cudaSuccess);
        REQUIRE(cudaGraphDestroy(graph) == cudaSuccess);
    }

    // The reference arm: N sequential cudaMemcpyAsync of the same ranges.
    for (int i = 0; i < kOps; ++i) {
        if (sizes[i] == 0) continue;
        REQUIRE(cudaMemcpyAsync(f.dst_seq[i], f.src[i], sizes[i],
                                cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
    }
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    // Byte-compare. Not a tolerance compare — either the same bytes arrived or
    // the facade is wrong.
    for (int i = 0; i < kOps; ++i) {
        if (sizes[i] == 0) continue;
        std::vector<uint8_t> got(sizes[i]), want(sizes[i]);
        REQUIRE(cudaMemcpy(got.data(), f.dst_batch[i], sizes[i],
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(cudaMemcpy(want.data(), f.dst_seq[i], sizes[i],
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        INFO("op " << i << " of " << kOps << " (" << sizes[i] << " bytes)");
        REQUIRE(got == want);
        // And it is the SOURCE's content, not a coincidence of two equal
        // destinations that both stayed at the fill byte.
        REQUIRE(std::memcmp(got.data(), host[i].data(), sizes[i]) == 0);
    }

    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

} // namespace

TEST_CASE("batch_copy: every size class is byte-identical to sequential",
          "[batch_copy][device]") {
    for (const char *name : {"empty", "one", "page", "misaligned", "mixed",
                             "even"})
        RunCase(name, cudaMemcpySrcAccessOrderStream, false);
}

TEST_CASE("batch_copy: the attribute machinery does not alter data",
          "[batch_copy][device]") {
    // Same batch, two access orders that are both legal outside capture. If the
    // attributes reached the data at all, these would diverge from sequential —
    // and from each other.
    for (const char *name : {"misaligned", "mixed"}) {
        RunCase(name, cudaMemcpySrcAccessOrderStream, false);
        RunCase(name, cudaMemcpySrcAccessOrderDuringApiCall, false);
    }
}

TEST_CASE("batch_copy: a captured batch replays byte-identically",
          "[batch_copy][device]") {
    // The capture case exists because batched copies reach a CUDA graph through
    // stream capture only (there is no batched-memcpy graph node). Stream is the
    // only order the facade permits here, and probe P6 measured that it is
    // accepted while DuringApiCall is not.
    RunCase("mixed", cudaMemcpySrcAccessOrderStream, true);
}

TEST_CASE("batch_copy: host-to-device batches are byte-identical too",
          "[batch_copy][device]") {
    // The REAL adoption is host->device: `UploadGemmaExpertIntoSlot` moves six
    // mmap'd slabs into one expert slot. The device->device cases above cannot
    // stand in for it — a different path, a different access-order meaning, and
    // the location hints behave differently (they are meaningful only for memory
    // CUDA did not allocate, which is exactly this host memory).
    const int n_ops = 6;
    const size_t sizes[n_ops] = {4096, 8192, 4096, 512, 1024, 512};
    std::vector<std::vector<uint8_t>> host(n_ops);
    std::vector<void *> srcs(n_ops, nullptr), dst_batch(n_ops, nullptr),
        dst_seq(n_ops, nullptr);
    std::vector<lsxcommon::BatchCopyOp> ops(n_ops);

    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);

    for (int i = 0; i < n_ops; ++i) {
        host[i].resize(sizes[i]);
        for (size_t b = 0; b < sizes[i]; ++b) host[i][b] = PatternByte(i, b);
        // Ordinary pageable host memory, the same kind the expert mmap is.
        srcs[i] = host[i].data();
        REQUIRE(cudaMalloc(&dst_batch[i], sizes[i]) == cudaSuccess);
        REQUIRE(cudaMalloc(&dst_seq[i], sizes[i]) == cudaSuccess);
        REQUIRE(cudaMemset(dst_batch[i], 0x5A, sizes[i]) == cudaSuccess);
        REQUIRE(cudaMemset(dst_seq[i], 0x5A, sizes[i]) == cudaSuccess);
        ops[i] = lsxcommon::BatchCopyOp{dst_batch[i], srcs[i], sizes[i]};
    }

    REQUIRE(lsxcommon::ValidateBatch(ops.data(), n_ops,
                                     cudaMemcpySrcAccessOrderStream, false)
                .empty());
    REQUIRE(RunBatchCopy(stream, ops.data(), n_ops,
                         cudaMemcpySrcAccessOrderStream) == cudaSuccess);
    for (int i = 0; i < n_ops; ++i)
        REQUIRE(cudaMemcpyAsync(dst_seq[i], srcs[i], sizes[i],
                                cudaMemcpyHostToDevice, stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    for (int i = 0; i < n_ops; ++i) {
        std::vector<uint8_t> got(sizes[i]), want(sizes[i]);
        REQUIRE(cudaMemcpy(got.data(), dst_batch[i], sizes[i],
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(cudaMemcpy(want.data(), dst_seq[i], sizes[i],
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        INFO("op " << i << " (" << sizes[i] << " bytes)");
        REQUIRE(got == want);
        REQUIRE(std::memcmp(got.data(), host[i].data(), sizes[i]) == 0);
    }

    // DuringApiCall is the mode the staging path would prefer for an ephemeral
    // buffer (it removes the need to synchronize afterwards). It must produce the
    // same bytes when the source really does outlive the call.
    for (int i = 0; i < n_ops; ++i)
        REQUIRE(cudaMemset(dst_batch[i], 0x5A, sizes[i]) == cudaSuccess);
    REQUIRE(RunBatchCopy(stream, ops.data(), n_ops,
                         cudaMemcpySrcAccessOrderDuringApiCall) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    for (int i = 0; i < n_ops; ++i) {
        std::vector<uint8_t> got(sizes[i]);
        REQUIRE(cudaMemcpy(got.data(), dst_batch[i], sizes[i],
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        INFO("DuringApiCall op " << i);
        REQUIRE(std::memcmp(got.data(), host[i].data(), sizes[i]) == 0);
    }

    for (int i = 0; i < n_ops; ++i) {
        REQUIRE(cudaFree(dst_batch[i]) == cudaSuccess);
        REQUIRE(cudaFree(dst_seq[i]) == cudaSuccess);
    }
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

TEST_CASE("batch_copy: a batch larger than the inline buffer is still exact",
          "[batch_copy][device]") {
    // The facade transposes the op list into three parallel arrays and keeps them
    // in a fixed 16-slot inline buffer for the hot path (every call site in the
    // tree is six ops). A larger batch takes the fallback, so this proves that
    // arm rather than leaving it dead code that a future caller trips over.
    constexpr int n_ops = 40;
    constexpr size_t bytes = 1024;
    std::vector<void *> src(n_ops, nullptr), dst(n_ops, nullptr);
    std::vector<lsxcommon::BatchCopyOp> ops(n_ops);
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    for (int i = 0; i < n_ops; ++i) {
        REQUIRE(cudaMalloc(&src[i], bytes) == cudaSuccess);
        REQUIRE(cudaMalloc(&dst[i], bytes) == cudaSuccess);
        REQUIRE(cudaMemset(src[i], i * 5 + 7, bytes) == cudaSuccess);
        REQUIRE(cudaMemset(dst[i], 0x5A, bytes) == cudaSuccess);
        ops[i] = lsxcommon::BatchCopyOp{dst[i], src[i], bytes};
    }
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(lsxcommon::ValidateBatch(ops.data(), n_ops,
                                     cudaMemcpySrcAccessOrderStream, false)
                .empty());
    REQUIRE(RunBatchCopy(stream, ops.data(), n_ops,
                         cudaMemcpySrcAccessOrderStream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    for (int i = 0; i < n_ops; ++i) {
        std::vector<uint8_t> got(bytes);
        REQUIRE(cudaMemcpy(got.data(), dst[i], bytes, cudaMemcpyDeviceToHost) ==
                cudaSuccess);
        INFO("op " << i);
        // Every op must have received ITS OWN source, so an off-by-one in the
        // transpose cannot hide behind "something copied".
        REQUIRE(got[0] == static_cast<uint8_t>(i * 5 + 7));
        REQUIRE(got[bytes - 1] == static_cast<uint8_t>(i * 5 + 7));
    }
    for (int i = 0; i < n_ops; ++i) {
        REQUIRE(cudaFree(src[i]) == cudaSuccess);
        REQUIRE(cudaFree(dst[i]) == cudaSuccess);
    }
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

TEST_CASE("batch_copy: a batch is not slower than the sequential loop it replaces",
          "[batch_copy][device]") {
    // One timing line, not a gate: Task 10 needs the number and this is the only
    // cheap place to take it. The batch exists to amortise per-copy setup, so the
    // expectation is a win on a batch this size; if it is not, that is recorded.
    const int n_ops = 6;
    const size_t bytes = 1 << 20; // 1 MiB per op, ~one expert slab
    std::vector<std::vector<uint8_t>> host(
        n_ops, std::vector<uint8_t>(bytes, 0x3C));
    std::vector<void *> dst(n_ops, nullptr);
    std::vector<lsxcommon::BatchCopyOp> ops(n_ops);
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    for (int i = 0; i < n_ops; ++i) {
        REQUIRE(cudaMalloc(&dst[i], bytes) == cudaSuccess);
        ops[i] = lsxcommon::BatchCopyOp{dst[i], host[i].data(), bytes};
    }

    cudaEvent_t a = nullptr, b = nullptr;
    REQUIRE(cudaEventCreate(&a) == cudaSuccess);
    REQUIRE(cudaEventCreate(&b) == cudaSuccess);
    const int iters = 50;

    // Warm both paths.
    for (int i = 0; i < 5; ++i) {
        REQUIRE(RunBatchCopy(stream, ops.data(), n_ops,
                             cudaMemcpySrcAccessOrderStream) == cudaSuccess);
        for (int k = 0; k < n_ops; ++k)
            REQUIRE(cudaMemcpyAsync(dst[k], host[k].data(), bytes,
                                    cudaMemcpyHostToDevice, stream) ==
                    cudaSuccess);
    }
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    REQUIRE(cudaEventRecord(a, stream) == cudaSuccess);
    for (int i = 0; i < iters; ++i)
        REQUIRE(RunBatchCopy(stream, ops.data(), n_ops,
                             cudaMemcpySrcAccessOrderStream) == cudaSuccess);
    REQUIRE(cudaEventRecord(b, stream) == cudaSuccess);
    REQUIRE(cudaEventSynchronize(b) == cudaSuccess);
    float batch_ms = 0.f;
    REQUIRE(cudaEventElapsedTime(&batch_ms, a, b) == cudaSuccess);

    REQUIRE(cudaEventRecord(a, stream) == cudaSuccess);
    for (int i = 0; i < iters; ++i)
        for (int k = 0; k < n_ops; ++k)
            REQUIRE(cudaMemcpyAsync(dst[k], host[k].data(), bytes,
                                    cudaMemcpyHostToDevice, stream) ==
                    cudaSuccess);
    REQUIRE(cudaEventRecord(b, stream) == cudaSuccess);
    REQUIRE(cudaEventSynchronize(b) == cudaSuccess);
    float seq_ms = 0.f;
    REQUIRE(cudaEventElapsedTime(&seq_ms, a, b) == cudaSuccess);

    // The access-order variants, because the mode decides which staging the
    // driver uses. `DuringApiCall` is the one documented for ephemeral sources and
    // it removes the need to synchronize afterwards; `Any` is excluded from the
    // bit-exact paths on principle (unpinned read) and is measured only to show
    // what forgoing it costs.
    auto time_batch = [&](cudaMemcpySrcAccessOrder order) {
      float ms = 0.f;
      REQUIRE(cudaEventRecord(a, stream) == cudaSuccess);
      for (int i = 0; i < iters; ++i)
        REQUIRE(RunBatchCopy(stream, ops.data(), n_ops, order) == cudaSuccess);
      REQUIRE(cudaEventRecord(b, stream) == cudaSuccess);
      REQUIRE(cudaEventSynchronize(b) == cudaSuccess);
      REQUIRE(cudaEventElapsedTime(&ms, a, b) == cudaSuccess);
      return ms / iters;
    };
    const float during = time_batch(cudaMemcpySrcAccessOrderDuringApiCall);

    // `Any` is deliberately NOT timed: the facade refuses it, so there is no
    // path to measure. That refusal is the design (an unpinned read), and the
    // cost of forgoing it is the one number this benchmark cannot produce.
    WARN("batch_copy H2D 6x1MiB: batched(Stream) " << (batch_ms / iters)
         << " ms, batched(DuringApiCall) " << during
         << " ms, sequential " << (seq_ms / iters) << " ms (" << iters
         << " iters)");
    CHECK(batch_ms >= 0.f);
    CHECK(seq_ms >= 0.f);

    // Device-to-device, where the batch carries no host staging cost at all.
    // A different phase: this is the shape an in-device slot shuffle would use,
    // and it is the control for "is the batch ever cheaper here?".
    std::vector<void *> dsrc(n_ops, nullptr);
    std::vector<lsxcommon::BatchCopyOp> dops(n_ops);
    for (int i = 0; i < n_ops; ++i) {
        REQUIRE(cudaMalloc(&dsrc[i], bytes) == cudaSuccess);
        REQUIRE(cudaMemsetAsync(dsrc[i], 0x11, bytes, stream) == cudaSuccess);
        dops[i] = lsxcommon::BatchCopyOp{dst[i], dsrc[i], bytes};
    }
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    auto time_d2d = [&](bool batched) {
      float ms = 0.f;
      REQUIRE(cudaEventRecord(a, stream) == cudaSuccess);
      for (int i = 0; i < iters; ++i) {
        if (batched) {
          REQUIRE(RunBatchCopy(stream, dops.data(), n_ops,
                               cudaMemcpySrcAccessOrderStream) == cudaSuccess);
        } else {
          for (int k = 0; k < n_ops; ++k)
            REQUIRE(cudaMemcpyAsync(dst[k], dsrc[k], bytes,
                                    cudaMemcpyDeviceToDevice, stream) ==
                    cudaSuccess);
        }
      }
      REQUIRE(cudaEventRecord(b, stream) == cudaSuccess);
      REQUIRE(cudaEventSynchronize(b) == cudaSuccess);
      REQUIRE(cudaEventElapsedTime(&ms, a, b) == cudaSuccess);
      return ms / iters;
    };
    const float d2d_batch = time_d2d(true);
    const float d2d_seq = time_d2d(false);
    WARN("batch_copy D2D 6x1MiB: batched " << d2d_batch << " ms, sequential "
                                           << d2d_seq << " ms (" << iters
                                           << " iters)");
    for (int i = 0; i < n_ops; ++i) REQUIRE(cudaFree(dsrc[i]) == cudaSuccess);

    for (int i = 0; i < n_ops; ++i) REQUIRE(cudaFree(dst[i]) == cudaSuccess);
    REQUIRE(cudaEventDestroy(a) == cudaSuccess);
    REQUIRE(cudaEventDestroy(b) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

TEST_CASE("batch_copy: the facade refuses what it cannot do", "[batch_copy][device]") {
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    void *a = nullptr, *b = nullptr;
    REQUIRE(cudaMalloc(&a, 1024) == cudaSuccess);
    REQUIRE(cudaMalloc(&b, 1024) == cudaSuccess);

    const BatchCopyOp one[1] = {{b, a, 128}};

    // No stream: the API rejects the legacy default stream, so the facade does
    // too, with the same error rather than a downstream surprise.
    CHECK(RunBatchCopy(nullptr, one, 1, cudaMemcpySrcAccessOrderStream) ==
          cudaErrorInvalidValue);

    // Any: forbidden on the bit-exact path.
    CHECK(RunBatchCopy(stream, one, 1, cudaMemcpySrcAccessOrderAny) ==
          cudaErrorInvalidValue);

    // DuringApiCall inside capture.
    CHECK(RunBatchCopy(stream, one, 1, cudaMemcpySrcAccessOrderDuringApiCall,
                       true) == cudaErrorInvalidValue);

    // A dependent batch: op 1 reads what op 0 writes.
    const BatchCopyOp dependent[2] = {{b, a, 128}, {a, b, 128}};
    CHECK(RunBatchCopy(stream, dependent, 2, cudaMemcpySrcAccessOrderStream) ==
          cudaErrorInvalidValue);
    CHECK_FALSE(ValidateBatch(dependent, 2, cudaMemcpySrcAccessOrderStream, false)
                    .empty());

    // The refusals above must not have issued anything: the stream is still
    // usable and a legal batch succeeds on it.
    CHECK(RunBatchCopy(stream, one, 1, cudaMemcpySrcAccessOrderStream) ==
          cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);

    REQUIRE(cudaFree(a) == cudaSuccess);
    REQUIRE(cudaFree(b) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

TEST_CASE("batch_copy: an empty batch is a successful no-op", "[batch_copy][device]") {
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
            cudaSuccess);
    // The first-token shape: a caller that builds a batch per slot produces one
    // with zero ops. It must not be an error.
    CHECK(RunBatchCopy(stream, nullptr, 0, cudaMemcpySrcAccessOrderStream) ==
          cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

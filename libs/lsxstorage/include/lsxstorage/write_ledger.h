#pragma once

// ── The write ledger: what THIS process just wrote ────────────────────────
//
// `finish()` used to re-read and re-hash the whole tree it had just written.
// Measured 2026-12-03: on the Ergo conversion that is 586 GB read a second time,
// immediately after the bytes went through the page cache — a full pass over the
// artifact that produces one number the writer already had in hand.
//
// So the writer records what it wrote: the digest it computed on the way out, the
// byte count, and the mtime it read back after the rename. The post-write scan
// consults that record and skips the read.
//
// Four properties make this safe, and each is a test:
//   * it is PROCESS-scoped, not a cache on disk: a new process (a `--verify` run,
//     a loader) starts empty and re-reads, which is exactly what verification is
//     for;
//   * the mtime is taken AFTER the rename, so anything that touches the file
//     afterwards misses and falls back to a real read;
//   * the recorded entry carries the FACTS the classification needs (column
//     names, dtypes, row count), so a hit does not have to re-decode the file to
//     learn its codec — and the classification rule itself stays in one place
//     (`verify.cpp`), applied to the same facts either way;
//   * a hit that disagrees with the bytes is reported exactly as a fresh read's
//     disagreement would be, because the classification (and therefore the
//     verdict) is computed from the same inputs.
//
// The ledger lives entirely in `lsxstorage`: the SHA-256 implementation
// (`src/sha256.h`) is PRIVATE to that library, and so are the scan's facts. What
// `lsxcommon` (the Arrow writer) needs is the hasher below — a sink that appends
// written bytes to a digest without exposing `Sha256` or a private header.

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace lsx::storage {

// What the classification needs, recorded by the writer from the batch it had in
// hand. Plain data only: no Arrow type and no type from `verify.cpp`'s anonymous
// namespace crosses this boundary, so the rule that turns facts into a codec
// stays in ONE translation unit and is applied to both inputs.
struct LedgerFacts {
    // The record batch's column names, in order. `verify.cpp` derives the schema
    // shape from these with the same function a read uses.
    std::vector<std::string> columns;
    // The `name` and `dtype` columns' values, when the batch has them.
    std::vector<std::string> names;
    std::vector<std::string> dtypes;
    int num_rows = 0;
};

struct LedgerEntry {
    std::array<uint8_t, 32> digest{};
    int64_t bytes = 0;
    // last_write_time AFTER the rename, in clock ticks (not a formatted date).
    int64_t mtime = 0;
    LedgerFacts facts;
};

// Process-wide record of files this process wrote, keyed by canonical path.
class WriteLedger {
public:
    void Record(const std::filesystem::path &path, const LedgerEntry &entry);
    // Returns the entry only when the path is present. The STAT-and-mtime
    // comparison is the caller's: only the scanner knows the file it just
    // stat'ed.
    std::optional<LedgerEntry> Lookup(const std::filesystem::path &path) const;
    void Clear();
    std::size_t Size() const;

private:
    mutable std::mutex mu_;
    std::unordered_map<std::string, LedgerEntry> entries_;
};

WriteLedger &ProcessWriteLedger();

// Appends written bytes to a SHA-256. Kept here so the Arrow writer can hash
// while it writes without including `lsxstorage/src/sha256.h`, which is PRIVATE.
class LedgerHasher {
public:
    LedgerHasher();
    ~LedgerHasher();
    LedgerHasher(const LedgerHasher &) = delete;
    LedgerHasher &operator=(const LedgerHasher &) = delete;

    void Update(const void *data, std::size_t len);
    std::array<uint8_t, 32> Final();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lsx::storage

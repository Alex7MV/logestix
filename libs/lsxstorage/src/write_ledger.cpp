#include "lsxstorage/write_ledger.h"

#include "sha256.h"  // PRIVATE to lsxstorage; legal here, and why this file exists

#include <system_error>

namespace lsx::storage {

namespace {

// One key for both the writer and the scanner: the canonical path, because the
// writer holds an absolute output path and the scan builds its own from the tree
// root. Without this an entry recorded as "/a/b" would miss a lookup for "/a/./b"
// and the scan would silently re-read — the failure mode this whole file exists
// to remove, and one a size+mtime check cannot detect.
std::string Key(const std::filesystem::path &path)
{
    std::error_code ec;
    const auto canonical = std::filesystem::weakly_canonical(path, ec);
    return ec ? path.string() : canonical.string();
}

} // namespace

struct LedgerHasher::Impl {
    Sha256 sha;
};

LedgerHasher::LedgerHasher() : impl_(std::make_unique<Impl>()) {}
LedgerHasher::~LedgerHasher() = default;

void LedgerHasher::Update(const void *data, std::size_t len)
{
    impl_->sha.Update(data, len);
}

std::array<uint8_t, 32> LedgerHasher::Final() { return impl_->sha.Final(); }

void WriteLedger::Record(const std::filesystem::path &path,
                         const LedgerEntry &entry)
{
    std::lock_guard<std::mutex> lock(mu_);
    entries_[Key(path)] = entry;
}

std::optional<LedgerEntry> WriteLedger::Lookup(
    const std::filesystem::path &path) const
{
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = entries_.find(Key(path));
    if (it == entries_.end()) return std::nullopt;
    return it->second;
}

void WriteLedger::Clear()
{
    std::lock_guard<std::mutex> lock(mu_);
    entries_.clear();
}

std::size_t WriteLedger::Size() const
{
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.size();
}

WriteLedger &ProcessWriteLedger()
{
    // A function-local static: the conversion path and the scan it runs live in
    // one process, and a ledger that outlived the process would be a cache of
    // claims about bytes nobody re-checked.
    static WriteLedger ledger;
    return ledger;
}

} // namespace lsx::storage

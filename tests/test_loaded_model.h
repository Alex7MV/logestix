#pragma once

// RAII handle for a loaded model in a Catch2 test case.
//
// The problem it solves is not tidiness. `REQUIRE` throws, so a test whose
// assertion fails BEFORE its trailing `model->Unload()` leaves the model
// resident — and for a family whose whole expert set is device-resident that is
// tens of gigabytes, not a few kilobytes. The NEXT case in the same process then
// sizes its expert cache from free VRAM, collapses to the 4-slot floor, and OOMs
// inside the decode with a message naming a KV layer. Measured 2026-12-04 on
// qwen4-35b-a3b: a red tool round-trip (10 240 slots x 1 728 KiB = 17.7 GiB)
// starved the streaming case that ran after it, and the failure looked like a
// kernel defect while the kernel was fine.
//
// Host-only: it calls nothing but the IModel interface, so it compiles into any
// test target including the fast ones.

#include <memory>
#include <string>
#include <utility>

#include <lsxcommon/model.h>

namespace lsxcommon_test {

class LoadedModel {
public:
    explicit LoadedModel(std::unique_ptr<lsxcommon::IModel> model)
        : model_(std::move(model))
    {
    }
    ~LoadedModel()
    {
        if (model_) {
            try {
                model_->Unload();
            } catch (...) {
                // A destructor must not throw out of a stack unwind.
            }
        }
    }
    LoadedModel(const LoadedModel &) = delete;
    LoadedModel &operator=(const LoadedModel &) = delete;
    LoadedModel(LoadedModel &&) noexcept = default;
    LoadedModel &operator=(LoadedModel &&) noexcept = default;

    lsxcommon::IModel &operator*() const { return *model_; }
    lsxcommon::IModel *operator->() const { return model_.get(); }
    explicit operator bool() const { return model_ != nullptr; }

    // Explicit teardown keeps existing call sites meaningful: a later `Load()`
    // through the same handle is the "second load in one process" probe.
    void Unload() { model_->Unload(); }
    // Re-load through the same handle (the determinism probe needs it).
    bool Load() { return model_->Load(); }

private:
    std::unique_ptr<lsxcommon::IModel> model_;
};

} // namespace lsxcommon_test

// The bf16 codec profile, in the converter (plan Task 15).
//
// The phi-4 and Qwen3.5-9B sources are already BF16, so a `bf16` profile is a
// PASS-THROUGH, not a quantizer: the weight planes keep the bytes they arrived
// with and declare `dtype = "BF16"` (rule D1). What makes it a profile rather
// than "the same conversion" is that the NVFP4 code path must not run at all —
// no nibble packing, no E4M3 scales, no residual plane — because an artifact that
// contains an nvfp4 plane cannot be gated onto Ampere.
//
// This is checked on a 2-layer fixture (cheap, no GPU weight traffic) and the
// result is verified by the artifact verifier, which recomputes the mask from the
// bytes rather than trusting the declaration.
#include <catch2/catch_test_macros.hpp>

#include <lsxcommon/codec_profile.h>
#include <lsxcommon/dory_dense_convert.h>
#include <lsxcommon/phi_dense_convert.h>
#include <lsxcommon/qwen_dense_convert.h>
#include <lsxcommon/schema.h>
#include <lsxstorage/artifact.h>

#include "test_dory_dense_fixture.h"
#include "test_phi_dense_fixture.h"
#include "test_qwen_dense_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using lsxcommon::CodecProfile;

namespace {

constexpr uint64_t kF32 = 1ull << 0;
constexpr uint64_t kBF16 = 1ull << 1;
constexpr uint64_t kI8Sym = 1ull << 3;
constexpr uint64_t kNvFp4 = 1ull << 5;

// Every Arrow file under `root`, relative and sorted: a test that lists what it
// found cannot pass vacuously when a directory is empty.
std::vector<std::string> ArrowFiles(const fs::path &root)
{
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto &e : fs::recursive_directory_iterator(root, ec)) {
        if (ec) break;
        if (!e.is_regular_file()) continue;
        const auto rel = fs::relative(e.path(), root).generic_string();
        if (rel.size() > 6 && rel.substr(rel.size() - 6) == ".arrow")
            out.push_back(rel);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// The dtypes a PinnedSchema file declares, deduplicated.
std::set<std::string> DtypesIn(const fs::path &p)
{
    std::set<std::string> out;
    auto batch = lsxcommon::ReadRecordBatchFromFile(p);
    if (!batch.ok()) return out;
    auto recs = lsxcommon::PinnedSchema::UnpackBatch(*batch);
    if (!recs.ok()) return out;
    for (const auto &r : *recs) out.insert(r.dtype);
    return out;
}

} // namespace

TEST_CASE("phi bf16 profile: no nvfp4 plane, bf16 declaration, verified mask",
          "[phi][convert][profile]") {
    const fs::path tmp = fs::temp_directory_path() / "phi_bf16_profile";
    const fs::path in = tmp / "in";
    const fs::path out = tmp / "out";
    fs::remove_all(tmp);
    fs::create_directories(in);
    auto tensors = phitest::BuildSyntheticPhiModel();
    phitest::WriteSafetensors(in, "model.safetensors", tensors);
    phitest::WriteConfig(in);
    fs::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
                  in / "tokenizer.json");

    auto st = lsxcommon::phi::ConvertPhiModel(in.string(), out.string(),
                                              CodecProfile::kBf16);
    INFO(st.ToString());
    REQUIRE(st.ok());

    // No quantized plane anywhere: the nvfp4 code path did not run.
    const auto files = ArrowFiles(out);
    REQUIRE_FALSE(files.empty());
    for (const auto &rel : files) {
        INFO("file: " << rel);
        CHECK(rel.find("nvfp4") == std::string::npos);
    }

    // The layer planes exist and declare BF16 — the pass-through, spelled so the
    // verifier can read it (rule D1).
    REQUIRE(fs::exists(out / "pinned" / "layer_0.arrow"));
    const auto dtypes = DtypesIn(out / "pinned" / "layer_0.arrow");
    INFO("dtypes: " << [&] {
        std::string s;
        for (const auto &d : dtypes) s += d + " ";
        return s;
    }());
    REQUIRE_FALSE(dtypes.empty());
    CHECK(dtypes.count("BF16") == 1);
    CHECK(dtypes.count("NVFP4") == 0);
    CHECK(dtypes.count("U8") == 0);   // the retired ambiguous spelling

    // The verifier recomputes the mask from the bytes.
    const auto scan = lsx::storage::ScanArtifactTree(out);
    std::string joined;
    for (const auto &p : scan.problems) joined += "\n  " + p;
    CAPTURE(joined);
    REQUIRE(scan.ok);
    CHECK((scan.mask & kNvFp4) == 0);
    CHECK((scan.mask & (kBF16 | kF32)) != 0);

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

TEST_CASE("phi default profile still quantizes: the bf16 case is not the default",
          "[phi][convert][profile]") {
    // The complement that makes the case above meaningful: if `kDefault` had
    // silently become bf16, every existing nvfp4 artifact would have been built
    // by a different code path than the one the gates measured.
    const fs::path tmp = fs::temp_directory_path() / "phi_default_profile";
    const fs::path in = tmp / "in";
    const fs::path out = tmp / "out";
    fs::remove_all(tmp);
    fs::create_directories(in);
    auto tensors = phitest::BuildSyntheticPhiModel();
    phitest::WriteSafetensors(in, "model.safetensors", tensors);
    phitest::WriteConfig(in);
    fs::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
                  in / "tokenizer.json");

    REQUIRE(lsxcommon::phi::ConvertPhiModel(in.string(), out.string()).ok());
    CHECK(fs::exists(out / "pinned" / "layer_0_nvfp4.arrow"));
    const auto scan = lsx::storage::ScanArtifactTree(out);
    CHECK((scan.mask & kNvFp4) != 0);

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

TEST_CASE("qwen bf16 profile: no nvfp4 plane, bf16 declaration, verified mask",
          "[qwen][convert][profile]") {
    const fs::path tmp = fs::temp_directory_path() / "qwen_bf16_profile";
    const fs::path in = tmp / "in";
    const fs::path out = tmp / "out";
    fs::remove_all(tmp);
    fs::create_directories(in);
    auto tensors = qwentest::BuildSyntheticQwenModel();
    qwentest::WriteSafetensors(in, "model.safetensors", tensors);
    qwentest::WriteConfig(in);
    fs::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
                  in / "tokenizer.json");

    auto st = lsxcommon::qwen::ConvertQwenModel(in.string(), out.string(),
                                                CodecProfile::kBf16);
    INFO(st.ToString());
    REQUIRE(st.ok());

    const auto files = ArrowFiles(out);
    REQUIRE_FALSE(files.empty());
    for (const auto &rel : files) {
        INFO("file: " << rel);
        CHECK(rel.find("nvfp4") == std::string::npos);
    }

    const auto scan = lsx::storage::ScanArtifactTree(out);
    std::string joined;
    for (const auto &p : scan.problems) joined += "\n  " + p;
    CAPTURE(joined);
    REQUIRE(scan.ok);
    CHECK((scan.mask & kNvFp4) == 0);
    CHECK((scan.mask & kBF16) != 0);

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

TEST_CASE("dory bf16 profile: no nvfp4 plane, bf16 declaration, verified mask",
          "[dory][convert][profile]") {
    // Dory is the family the Ampere target exists for: 4B parameters, so a
    // bf16 tree is ~8 GiB and fits a Jetson Orin NX 16 GB, while the NVFP4
    // tree is gated on Blackwell only. The pass-through has to keep the fused
    // qkv / gate_up planes the loader reads (fused in the checkpoint) and drop
    // the residual plane, which has no meaning without a base to correct.
    const fs::path tmp = fs::temp_directory_path() / "dory_bf16_profile";
    const fs::path out = tmp / "out";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    dorytest::WriteSafetensors(tmp, "model.safetensors",
                               dorytest::BuildSyntheticDoryModel());
    dorytest::WriteConfig(tmp);
    fs::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
                  tmp / "tokenizer.json");

    auto st = lsxcommon::dory::ConvertDoryModel(tmp.string(), out.string(),
                                                CodecProfile::kBf16);
    INFO(st.ToString());
    REQUIRE(st.ok());

    const auto files = ArrowFiles(out);
    REQUIRE_FALSE(files.empty());
    for (const auto &rel : files) {
        INFO("file: " << rel);
        CHECK(rel.find("nvfp4") == std::string::npos);
    }

    REQUIRE(fs::exists(out / "pinned" / "layer_0.arrow"));
    const auto dtypes = DtypesIn(out / "pinned" / "layer_0.arrow");
    CHECK(dtypes.count("NVFP4") == 0);
    CHECK(dtypes.count("BF16") == 1);

    // The fused planes survive: a bf16 tree is the checkpoint's own layout, and
    // the loader reads qkv_proj / gate_up_proj from it.
    auto batch = lsxcommon::ReadRecordBatchFromFile(out / "pinned" / "layer_0.arrow");
    REQUIRE(batch.ok());
    auto recs = lsxcommon::PinnedSchema::UnpackBatch(*batch);
    REQUIRE(recs.ok());
    bool has_qkv = false, has_res = false;
    for (const auto &r : *recs) {
        if (r.name.find("qkv_proj") != std::string::npos) has_qkv = true;
        if (r.name.size() > 4 && r.name.substr(r.name.size() - 4) == ".res")
            has_res = true;
    }
    CHECK(has_qkv);
    CHECK_FALSE(has_res);

    const auto scan = lsx::storage::ScanArtifactTree(out);
    std::string joined;
    for (const auto &p : scan.problems) joined += "\n  " + p;
    CAPTURE(joined);
    REQUIRE(scan.ok);
    CHECK((scan.mask & kNvFp4) == 0);
    CHECK((scan.mask & kBF16) != 0);

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

// ── `int8-w8a16`: the third profile, on the same two dense families ────────
//
// The profile is a storage change: I8 weights with one F32 scale per output row,
// everything else untouched. What these cases pin is the STORAGE contract the
// W8A16 kernels and the verifier both read:
//   * the weight record's dtype is "I8" and its data is rows*cols bytes;
//   * a sibling "<name>.scale" record with dtype "F32" holds rows*4 bytes;
//   * the verifier counts I8 (not the companion F32) as the plane's codec, so
//     the mask is i8 + whatever the rest of the tree holds, and never nvfp4;
//   * the reconstruction error is inside the quantizer's documented bound.

namespace {

struct Int8PlanePair {
    const lsxcommon::TensorRecord *weight = nullptr;
    const lsxcommon::TensorRecord *scale = nullptr;
};

Int8PlanePair FindInt8Pair(const std::vector<lsxcommon::TensorRecord> &recs,
                           const std::string &base)
{
    Int8PlanePair out;
    for (const auto &r : recs) {
        if (r.name == base) out.weight = &r;
        if (r.name == base + ".scale") out.scale = &r;
    }
    return out;
}

// Worst |dequant(q) - source| over one plane, in units of max_abs/254. The
// quantizer's contract is <= 1.0 there; this is measured, not assumed.
double WorstErrorInHalfSteps(const lsxcommon::TensorRecord &w,
                             const lsxcommon::TensorRecord &s,
                             const std::vector<float> &src)
{
    const auto *scales = reinterpret_cast<const float *>(s.data.data());
    const int64_t rows = (int64_t)s.data.size() / 4;
    double worst = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t cols = (int64_t)w.data.size() / rows;
        const double half_step = (double)scales[r] * 0.5;
        if (half_step <= 0.0) continue;
        for (int64_t k = 0; k < cols; ++k) {
            const int64_t i = r * cols + k;
            if (i >= (int64_t)src.size()) break;
            const double deq =
                (double)(int8_t)w.data[(size_t)i] * (double)scales[r];
            worst = std::max(worst, std::fabs(deq - src[(size_t)i]) / half_step);
        }
    }
    return worst;
}

// Source values of one tensor, widened to f32 (the fixtures are BF16).
std::vector<float> SourceValues(const std::vector<synthtest::FakeTensor> &ts,
                                const std::string &name)
{
    for (const auto &t : ts) {
        if (t.name != name) continue;
        if (t.dtype != "BF16") return {};
        std::vector<float> out(t.data.size() / 2);
        for (size_t i = 0; i < out.size(); ++i) {
            const uint16_t bits = static_cast<uint16_t>(
                t.data[2 * i] | (static_cast<uint16_t>(t.data[2 * i + 1]) << 8));
            const uint32_t f32 = static_cast<uint32_t>(bits) << 16;
            std::memcpy(&out[i], &f32, sizeof(float));
        }
        return out;
    }
    return {};
}

} // namespace

TEST_CASE("phi int8-w8a16 profile: I8 planes with F32 companions, verified",
          "[phi][convert][profile]") {
    const fs::path tmp = fs::temp_directory_path() / "phi_int8_profile";
    const fs::path in = tmp / "in";
    const fs::path out = tmp / "out";
    fs::remove_all(tmp);
    fs::create_directories(in);
    auto tensors = phitest::BuildSyntheticPhiModel();
    phitest::WriteSafetensors(in, "model.safetensors", tensors);
    phitest::WriteConfig(in);
    fs::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
                  in / "tokenizer.json");

    auto st = lsxcommon::phi::ConvertPhiModel(in.string(), out.string(),
                                              CodecProfile::kInt8W8A16);
    INFO(st.ToString());
    REQUIRE(st.ok());

    // No nvfp4 plane anywhere: the profile's promise is that a tree it builds
    // executes on a target with no FP4 tensor core.
    const auto files = ArrowFiles(out);
    REQUIRE_FALSE(files.empty());
    for (const auto &rel : files) {
        INFO("file: " << rel);
        CHECK(rel.find("nvfp4") == std::string::npos);
    }

    REQUIRE(fs::exists(out / "pinned" / "layer_0.arrow"));
    auto batch = lsxcommon::ReadRecordBatchFromFile(out / "pinned" / "layer_0.arrow");
    REQUIRE(batch.ok());
    auto recs = lsxcommon::PinnedSchema::UnpackBatch(*batch);
    REQUIRE(recs.ok());

    for (const char *t : {"self_attn.qkv_proj.weight", "self_attn.o_proj.weight",
                          "mlp.gate_up_proj.weight", "mlp.down_proj.weight"}) {
        const std::string base = std::string("model.layers.0.") + t;
        const auto pair = FindInt8Pair(*recs, base);
        REQUIRE(pair.weight != nullptr);
        REQUIRE(pair.scale != nullptr);
        INFO(base);
        CHECK(pair.weight->dtype == "I8");
        CHECK(pair.scale->dtype == "F32");
        // rows*cols codes, one f32 per output row.
        REQUIRE(pair.weight->shape.size() == 2);
        const int64_t rows = pair.weight->shape[0];
        const int64_t cols = pair.weight->shape[1];
        CHECK((int64_t)pair.weight->data.size() == rows * cols);
        REQUIRE(pair.scale->shape.size() == 1);
        CHECK(pair.scale->shape[0] == rows);
        CHECK((int64_t)pair.scale->data.size() == rows * 4);
        // Every code is symmetric-range: -128 is never emitted.
        for (uint8_t b : pair.weight->data)
            REQUIRE((int8_t)b != (int8_t)-128);

        const auto src = SourceValues(tensors, base);
        REQUIRE(src.size() == (size_t)(rows * cols));
        const double worst = WorstErrorInHalfSteps(*pair.weight, *pair.scale, src);
        INFO(base << ": worst error in half-steps = " << worst);
        CHECK(worst <= 1.0);
    }

    // Embeddings and norms keep the checkpoint's encoding: only the 2-D linear
    // weights are quantized.
    auto g = lsxcommon::ReadRecordBatchFromFile(out / "pinned" / "global.arrow");
    REQUIRE(g.ok());
    auto grecs = lsxcommon::PinnedSchema::UnpackBatch(*g);
    REQUIRE(grecs.ok());
    bool embed_bf16 = false;
    for (const auto &r : *grecs)
        if (r.name == "model.embed_tokens.weight") embed_bf16 = r.dtype == "BF16";
    CHECK(embed_bf16);

    const auto scan = lsx::storage::ScanArtifactTree(out);
    std::string joined;
    for (const auto &p : scan.problems) joined += "\n  " + p;
    CAPTURE(joined);
    REQUIRE(scan.ok);
    CHECK((scan.mask & kI8Sym) != 0);
    CHECK((scan.mask & kNvFp4) == 0);
    CHECK((scan.mask & ~(kI8Sym | kBF16 | kF32)) == 0);

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

TEST_CASE("qwen int8-w8a16 profile: I8 planes with F32 companions, verified",
          "[qwen][convert][profile]") {
    const fs::path tmp = fs::temp_directory_path() / "qwen_int8_profile";
    const fs::path in = tmp / "in";
    const fs::path out = tmp / "out";
    fs::remove_all(tmp);
    fs::create_directories(in);
    auto tensors = qwentest::BuildSyntheticQwenModel();
    qwentest::WriteSafetensors(in, "model.safetensors", tensors);
    qwentest::WriteConfig(in);
    fs::copy_file(TOKENIZER_TEST_DATA_DIR "/synthetic_tok.json",
                  in / "tokenizer.json");

    auto st = lsxcommon::qwen::ConvertQwenModel(in.string(), out.string(),
                                                CodecProfile::kInt8W8A16);
    INFO(st.ToString());
    REQUIRE(st.ok());

    const auto files = ArrowFiles(out);
    REQUIRE_FALSE(files.empty());
    for (const auto &rel : files) {
        INFO("file: " << rel);
        CHECK(rel.find("nvfp4") == std::string::npos);
    }

    REQUIRE(fs::exists(out / "pinned" / "layer_0.arrow"));
    auto batch = lsxcommon::ReadRecordBatchFromFile(out / "pinned" / "layer_0.arrow");
    REQUIRE(batch.ok());
    auto recs = lsxcommon::PinnedSchema::UnpackBatch(*batch);
    REQUIRE(recs.ok());

    int pairs = 0;
    for (const auto &r : *recs) {
        if (r.dtype != "I8") continue;
        const auto pair = FindInt8Pair(*recs, r.name);
        REQUIRE(pair.scale != nullptr);
        REQUIRE(pair.weight != nullptr);
        INFO(r.name);
        CHECK(pair.scale->dtype == "F32");
        REQUIRE(r.shape.size() == 2);
        CHECK((int64_t)r.data.size() == r.shape[0] * r.shape[1]);
        CHECK((int64_t)pair.scale->data.size() == r.shape[0] * 4);
        ++pairs;
    }
    // The fixture has one transformer layer: qkv, z, b, a, o, gate, up, down.
    CHECK(pairs >= 8);

    const auto scan = lsx::storage::ScanArtifactTree(out);
    std::string joined;
    for (const auto &p : scan.problems) joined += "\n  " + p;
    CAPTURE(joined);
    REQUIRE(scan.ok);
    CHECK((scan.mask & kI8Sym) != 0);
    CHECK((scan.mask & kNvFp4) == 0);
    CHECK((scan.mask & ~(kI8Sym | kBF16 | kF32)) == 0);

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

TEST_CASE("the profile names are one list, not two", "[profile]") {    // Forge parses the CLI string; the converters branch on the enum. A second
    // enum (or a second spelling) is how "--codec-profile bf16" ends up building
    // an nvfp4 tree: the flag is read in one place and the conversion in another.
    CHECK(std::string(lsxcommon::CodecProfileName(CodecProfile::kBf16)) == "bf16");
    CHECK(std::string(lsxcommon::CodecProfileName(CodecProfile::kNvFp4)) == "nvfp4");
    CHECK(std::string(lsxcommon::CodecProfileName(CodecProfile::kInt8W8A16)) ==
          "int8-w8a16");
    // kDefault IS nvfp4 for a converter: a flagless run must produce the layout
    // every existing artifact was measured with.
    CHECK(lsxcommon::ProfileUsesNvfp4Weights(CodecProfile::kDefault));
    CHECK(lsxcommon::ProfileUsesNvfp4Weights(CodecProfile::kNvFp4));
    CHECK_FALSE(lsxcommon::ProfileUsesNvfp4Weights(CodecProfile::kBf16));
    CHECK_FALSE(lsxcommon::ProfileUsesNvfp4Weights(CodecProfile::kInt8W8A16));
}

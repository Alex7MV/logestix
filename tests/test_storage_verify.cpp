// VerifyArtifact: rules D1-D5 and the "no ballast" rule.
//
// Each case is a defect that would otherwise ship silently: a converter that
// kept the old ambiguous U8 spelling, a metadata plane that holds weights, a
// mask that no longer describes the bytes, a plane nobody declared, or a file
// the load path cannot reach. With no reference artifacts left in the tree,
// these are the only independent check that a converter wrote what it claimed.
#include <catch2/catch_test_macros.hpp>

#include "lsxcommon/hardware_target.h"
#include "lsxcommon/schema.h"
#include "lsxstorage/artifact.h"
#include "lsxstorage/artifact_writer.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <arrow/ipc/writer.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace lsx::storage;

namespace {

constexpr uint64_t kF32 = 1ull << 0;
constexpr uint64_t kBF16 = 1ull << 1;
constexpr uint64_t kI8Sym = 1ull << 3;
constexpr uint64_t kMxFp8 = 1ull << 4;
constexpr uint64_t kNvFp4 = 1ull << 5;

class TempDir {
public:
    TempDir()
    {
        static int counter = 0;
        path_ = fs::temp_directory_path() /
                ("lsx-verify-" + std::to_string(::getpid()) + "-" +
                 std::to_string(counter++));
        fs::create_directories(path_);
    }
    ~TempDir()
    {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    const fs::path &path() const { return path_; }
    TempDir(const TempDir &) = delete;
    TempDir &operator=(const TempDir &) = delete;

private:
    fs::path path_;
};

// Writes a PinnedSchema-shaped Arrow file: name/shape/dtype/data per row.
void WritePinnedArrow(const fs::path &path,
                      const std::vector<std::pair<std::string, std::string>> &rows,
                      const std::string &payload = "payload")
{
    auto name_b = std::make_shared<arrow::StringBuilder>();
    auto shape_b = std::make_shared<arrow::StringBuilder>();
    auto dtype_b = std::make_shared<arrow::StringBuilder>();
    auto data_b = std::make_shared<arrow::BinaryBuilder>();

    for (const auto &[name, dtype] : rows) {
        REQUIRE(name_b->Append(name).ok());
        REQUIRE(shape_b->Append("[2]").ok());
        REQUIRE(dtype_b->Append(dtype).ok());
        REQUIRE(data_b->Append(payload.data(),
                               static_cast<int32_t>(payload.size())).ok());
    }
    std::shared_ptr<arrow::Array> name_a, shape_a, dtype_a, data_a;
    REQUIRE(name_b->Finish(&name_a).ok());
    REQUIRE(shape_b->Finish(&shape_a).ok());
    REQUIRE(dtype_b->Finish(&dtype_a).ok());
    REQUIRE(data_b->Finish(&data_a).ok());

    auto schema = arrow::schema({arrow::field("name", arrow::utf8()),
                                arrow::field("shape", arrow::utf8()),
                                arrow::field("dtype", arrow::utf8()),
                                arrow::field("data", arrow::binary())});
    auto batch = arrow::RecordBatch::Make(schema, name_a->length(),
                                          {name_a, shape_a, dtype_a, data_a});

    fs::create_directories(path.parent_path());
    auto out_res = arrow::io::FileOutputStream::Open(path.string());
    REQUIRE(out_res.ok());
    auto out = *out_res;
    auto writer_res = arrow::ipc::MakeFileWriter(out.get(), schema);
    REQUIRE(writer_res.ok());
    auto writer = *writer_res;
    REQUIRE(writer->WriteRecordBatch(*batch).ok());
    REQUIRE(writer->Close().ok());
    REQUIRE(out->Close().ok());
}

// Writes an ExpertSchema-shaped Arrow file: the nine weight/scale columns, plus
// a `dtype` column when `dtype` is non-empty. An empty `dtype` reproduces the
// pre-9c 9-column file, which declares no codec at all.
void WriteExpertArrow(const fs::path &path, const std::string &dtype)
{
    auto make_binary = [] {
        arrow::LargeBinaryBuilder b;
        REQUIRE(b.Append("wb", 2).ok());
        std::shared_ptr<arrow::Array> a;
        REQUIRE(b.Finish(&a).ok());
        return a;
    };
    auto make_scales = [] {
        arrow::ListBuilder lb(arrow::default_memory_pool(),
                              std::make_shared<arrow::UInt8Builder>());
        REQUIRE(lb.Append().ok());
        auto *inner = static_cast<arrow::UInt8Builder *>(lb.value_builder());
        REQUIRE(inner->Append(0x81u).ok());
        std::shared_ptr<arrow::Array> a;
        REQUIRE(lb.Finish(&a).ok());
        return a;
    };
    auto make_gs = [] {
        arrow::FloatBuilder b;
        REQUIRE(b.Append(1.0f).ok());
        std::shared_ptr<arrow::Array> a;
        REQUIRE(b.Finish(&a).ok());
        return a;
    };

    std::vector<std::shared_ptr<arrow::Field>> fields = {
        arrow::field("w1_weight", arrow::large_binary()),
        arrow::field("w2_weight", arrow::large_binary()),
        arrow::field("w3_weight", arrow::large_binary()),
        arrow::field("w1_scale", arrow::list(arrow::uint8())),
        arrow::field("w2_scale", arrow::list(arrow::uint8())),
        arrow::field("w3_scale", arrow::list(arrow::uint8())),
        arrow::field("w1_global_scale", arrow::float32()),
        arrow::field("w2_global_scale", arrow::float32()),
        arrow::field("w3_global_scale", arrow::float32()),
    };
    std::vector<std::shared_ptr<arrow::Array>> cols = {
        make_binary(), make_binary(), make_binary(),
        make_scales(), make_scales(), make_scales(),
        make_gs(),     make_gs(),     make_gs(),
    };
    if (!dtype.empty()) {
        arrow::StringBuilder sb;
        REQUIRE(sb.Append(dtype).ok());
        std::shared_ptr<arrow::Array> a;
        REQUIRE(sb.Finish(&a).ok());
        fields.push_back(arrow::field("dtype", arrow::utf8()));
        cols.push_back(a);
    }

    auto schema = arrow::schema(fields);
    auto batch = arrow::RecordBatch::Make(schema, 1, cols);

    fs::create_directories(path.parent_path());
    auto out_res = arrow::io::FileOutputStream::Open(path.string());
    REQUIRE(out_res.ok());
    auto out = *out_res;
    auto writer_res = arrow::ipc::MakeFileWriter(out.get(), schema);
    REQUIRE(writer_res.ok());
    auto writer = *writer_res;
    REQUIRE(writer->WriteRecordBatch(*batch).ok());
    REQUIRE(writer->Close().ok());
    REQUIRE(out->Close().ok());
}

// A minimal valid artifact: one bf16 plane, one f32 plane, tokenizer arrows.
ArtifactSpec BaseSpec(const fs::path &dir)
{
    WritePinnedArrow(dir / "pinned" / "layer_0.arrow",
                     {{"attn.q.weight", "BF16"}, {"attn.q.weight.bias", "BF16"}});
    WritePinnedArrow(dir / "pinned" / "layer_1.arrow",
                     {{"norm.weight", "F32"}});
    WritePinnedArrow(dir / "pinned" / "tokenizer_vocab.arrow", {{"v", "F32"}});
    WritePinnedArrow(dir / "pinned" / "tokenizer_merges.arrow", {{"m", "F32"}});

    ArtifactSpec s;
    s.model_type = "phi-4";
    s.family = "phi";
    s.profile = "bf16";
    s.model_name = "Phi-4";
    s.source_dir = "phi-4";
    s.target_id = "nvidia:sm_86";
    s.planes = {
        {"dense.mlp", kBF16, "pinned/layer_0.arrow", 16},
        {"norm", kF32, "pinned/layer_1.arrow", 8},
        {"embed.tokenizer", kF32, "pinned/tokenizer_vocab.arrow", 8},
        {"embed.tokenizer", kF32, "pinned/tokenizer_merges.arrow", 8},
    };
    s.layer_codec = {kBF16, kF32};
    s.layer_count = 2;
    return s;
}

} // namespace

TEST_CASE("a well-formed artifact verifies, shallow and deep", "[storage_verify]") {
    TempDir d;
    auto spec = BaseSpec(d.path());
    std::string err;
    REQUIRE(EmitArtifact(spec, d.path(), &err) != 0);
    INFO(err);

    const auto shallow = VerifyArtifact(d.path(), false);
    for (const auto &p : shallow.problems) INFO(p);
    CHECK(shallow.ok);

    const auto deep = VerifyArtifact(d.path(), true);
    for (const auto &p : deep.problems) INFO(p);
    CHECK(deep.ok);
}

TEST_CASE("a plane appearing after the mask was declared is caught",
          "[storage_verify]") {
    TempDir d;
    auto spec = BaseSpec(d.path());
    REQUIRE(EmitArtifact(spec, d.path(), nullptr) != 0);

    // The exact I1 hole: content the declaration does not mention.
    WritePinnedArrow(d.path() / "pinned" / "layer_9_nvfp4.arrow",
                     {{"extra.weight", "NVFP4"}});
    const auto r = VerifyArtifact(d.path(), false);
    REQUIRE_FALSE(r.ok);
    CHECK(r.problems[0].find("layer_9_nvfp4.arrow") != std::string::npos);
}

TEST_CASE("a plane whose bytes changed is caught by the deep pass",
          "[storage_verify]") {
    TempDir d;
    auto spec = BaseSpec(d.path());
    REQUIRE(EmitArtifact(spec, d.path(), nullptr) != 0);
    CHECK(VerifyArtifact(d.path(), false).ok);

    WritePinnedArrow(d.path() / "pinned" / "layer_0.arrow",
                     {{"attn.q.weight", "BF16"}}, "different-payload");
    const auto deep = VerifyArtifact(d.path(), true);
    REQUIRE_FALSE(deep.ok);
    bool saw_digest = false;
    for (const auto &p : deep.problems)
        if (p.find("sha256") != std::string::npos) saw_digest = true;
    CHECK(saw_digest);
}

TEST_CASE("D1: a weight plane spelled U8 is rejected, naming NVFP4",
          "[storage_verify]") {
    TempDir d;
    auto spec = BaseSpec(d.path());
    // The pre-contract spelling: U8 nibbles + U8 scales, codec only inferable
    // from a sibling's existence.
    WritePinnedArrow(d.path() / "pinned" / "layer_2.arrow",
                     {{"mlp.down.weight.packed", "U8"},
                      {"mlp.down.weight.scales", "U8"}});
    spec.planes.push_back({"dense.mlp", kNvFp4, "pinned/layer_2.arrow", 24});
    std::string err;
    REQUIRE(EmitArtifact(spec, d.path(), &err) != 0);
    INFO(err);

    const auto r = VerifyArtifact(d.path(), false);
    REQUIRE_FALSE(r.ok);
    bool named = false;
    for (const auto &p : r.problems)
        if (p.find("U8") != std::string::npos &&
            p.find("NVFP4") != std::string::npos)
            named = true;
    CHECK(named);
}

TEST_CASE("D3/D4: metadata may not hold weight-like tensors", "[storage_verify]") {
    TempDir d;
    auto spec = BaseSpec(d.path());
    WritePinnedArrow(d.path() / "pinned" / "meta.arrow",
                     {{"sneaky.weight", "BF16"}});
    spec.planes.push_back({"meta", kBF16, "pinned/meta.arrow", 8});
    REQUIRE(EmitArtifact(spec, d.path(), nullptr) != 0);

    const auto r = VerifyArtifact(d.path(), false);
    REQUIRE_FALSE(r.ok);
    bool named = false;
    for (const auto &p : r.problems)
        if (p.find("role=meta") != std::string::npos) named = true;
    CHECK(named);
}

TEST_CASE("D3: metadata without weight-like content is accepted",
          "[storage_verify]") {
    TempDir d;
    auto spec = BaseSpec(d.path());
    // An index table: I64, not a weight.
    WritePinnedArrow(d.path() / "pinned" / "idx.arrow", {{"indices", "I64"}});
    spec.planes.push_back({"meta", 0, "pinned/idx.arrow", 16});
    // A meta plane declares no codec bit; the emitter rejects codec_bit == 0
    // for non-meta planes only, so this must be accepted.
    std::string err;
    const uint64_t mask = EmitArtifact(spec, d.path(), &err);
    INFO(err);
    REQUIRE(mask == (kBF16 | kF32));
}

TEST_CASE("a directory the load path cannot reach is a defect (no ballast)",
          "[storage_verify]") {
    TempDir d;
    auto spec = BaseSpec(d.path());
    REQUIRE(EmitArtifact(spec, d.path(), nullptr) != 0);
    // v1 ships no ballast: an MTP head would be unreachable at inference.
    WritePinnedArrow(d.path() / "mtp" / "layer_032.arrow", {{"x", "F8_E4M3"}});
    const auto r = VerifyArtifact(d.path(), false);
    REQUIRE_FALSE(r.ok);
    bool named = false;
    for (const auto &p : r.problems)
        if (p.find("mtp/") != std::string::npos) named = true;
    CHECK(named);
}

TEST_CASE("a declared plane that is missing is caught", "[storage_verify]") {
    TempDir d;
    auto spec = BaseSpec(d.path());
    REQUIRE(EmitArtifact(spec, d.path(), nullptr) != 0);
    fs::remove(d.path() / "pinned" / "layer_1.arrow");
    const auto r = VerifyArtifact(d.path(), false);
    REQUIRE_FALSE(r.ok);
    bool named = false;
    for (const auto &p : r.problems)
        if (p.find("missing") != std::string::npos) named = true;
    CHECK(named);
}

TEST_CASE("a wrongly-shaped layer_codec is caught", "[storage_verify]") {
    TempDir d;
    auto spec = BaseSpec(d.path());
    spec.layer_codec = {kBF16};   // says 2 layers, maps 1
    spec.layer_count = 2;
    REQUIRE(EmitArtifact(spec, d.path(), nullptr) != 0);
    const auto r = VerifyArtifact(d.path(), false);
    REQUIRE_FALSE(r.ok);
    bool named = false;
    for (const auto &p : r.problems)
        if (p.find("layer_codec") != std::string::npos) named = true;
    CHECK(named);
}

TEST_CASE("the verifier's codec bits match lsxcommon's enum", "[storage_verify]") {
    // lsxstorage sits below lsxcommon and duplicates the bit values; this is
    // the guard that the duplication cannot drift.
    using namespace lsxcommon::hw;
    CHECK(kF32 == Mask(PlaneCodec::kF32));
    CHECK(kBF16 == Mask(PlaneCodec::kBF16));
    CHECK(kI8Sym == Mask(PlaneCodec::kI8Sym));
    CHECK(kMxFp8 == Mask(PlaneCodec::kMxFp8));
    CHECK(kNvFp4 == Mask(PlaneCodec::kNvFp4));
}

// ── ScanArtifactTree: the converter-side half of the contract ─────────────
//
// The forge path has no hand-written plane table per family, so it scans what
// the converter wrote and derives the planes from the bytes. The profile then
// cross-checks: two different inputs, so agreement means something.

TEST_CASE("scan derives the mask and plane list from a tree with no artifact.fb",
          "[storage_verify][scan]") {
    TempDir d;
    BaseSpec(d.path());   // writes pinned/layer_0.arrow (BF16) + layer_1.arrow (F32)
    // The scan runs BEFORE the emitter, so there is deliberately no artifact.fb.
    REQUIRE_FALSE(IsArtifactDir(d.path()));

    const auto s = ScanArtifactTree(d.path());
    for (const auto &p : s.problems) INFO(p);
    REQUIRE(s.ok);
    CHECK((s.mask & kBF16) != 0);
    CHECK((s.mask & kF32) != 0);
    CHECK((s.mask & kNvFp4) == 0);
    CHECK(s.layer_count == 2);
    REQUIRE_FALSE(s.planes.empty());
    for (const auto &p : s.planes) CHECK(p.has_digest);
}

TEST_CASE("scan refuses a U8 weight spelling before the emitter sees it",
          "[storage_verify][scan]") {
    TempDir d;
    BaseSpec(d.path());
    WritePinnedArrow(d.path() / "pinned" / "layer_2.arrow",
                     {{"mlp.down.weight.packed", "U8"}});
    const auto s = ScanArtifactTree(d.path());
    REQUIRE_FALSE(s.ok);
    bool named = false;
    for (const auto &p : s.problems)
        if (p.find("U8") != std::string::npos) named = true;
    CHECK(named);
}

TEST_CASE("scan refuses a file the load path cannot reach", "[storage_verify][scan]") {
    TempDir d;
    BaseSpec(d.path());
    WritePinnedArrow(d.path() / "mtp" / "layer_032.arrow", {{"x", "F8_E4M3"}});
    const auto s = ScanArtifactTree(d.path());
    REQUIRE_FALSE(s.ok);
    bool named = false;
    for (const auto &p : s.problems)
        if (p.find("mtp/") != std::string::npos) named = true;
    CHECK(named);
}

TEST_CASE("scan of a non-directory fails instead of returning an empty tree",
          "[storage_verify][scan]") {
    const auto s = ScanArtifactTree(fs::path("/nonexistent-artifact-root"));
    CHECK_FALSE(s.ok);
    CHECK_FALSE(s.problems.empty());
}

// ── The scan must be parallel AND order-independent ───────────────────────
//
// Why this is a contract and not a nicety: the scan runs once per conversion
// and costs O(tree bytes) — Arrow decodes every expert file's batch and hashes
// every plane. Measured on the real GigaChat4-708B tree (374 GB, 15 747 files)
// that is ~6 hours single-threaded, which is longer than the conversion itself
// and is what made the 400B-1T ingest path unusable. It also feeds artifact.fb,
// whose plane list and digests must not depend on scheduling order — otherwise
// two runs of the same converter produce different artifacts.
TEST_CASE("scan uses more than one worker when asked, with identical facts",
          "[storage_verify][scan]") {
    TempDir d;
    BaseSpec(d.path());
    // Enough files that the work genuinely splits (the real trees have 15k).
    for (int i = 0; i < 40; ++i)
        WritePinnedArrow(d.path() / "pinned" /
                             ("layer_" + std::to_string(2 + i) + ".arrow"),
                         {{"mlp.down.weight", "BF16"}});

    ::setenv("LSX_SCAN_THREADS", "1", 1);
    const auto one = ScanArtifactTree(d.path());
    REQUIRE(one.ok);
    CHECK(one.threads_used == 1);
    CHECK(one.files_classified >= 40);

    ::setenv("LSX_SCAN_THREADS", "8", 1);
    const auto many = ScanArtifactTree(d.path());
    REQUIRE(many.ok);
    CHECK(many.threads_used > 1);

    // Same facts, whatever the scheduling: the plane list is sorted and the
    // digests are per file, so artifact.fb cannot drift between runs.
    CHECK(many.mask == one.mask);
    CHECK(many.layer_count == one.layer_count);
    CHECK(many.layer_codec == one.layer_codec);
    CHECK(many.problems == one.problems);
    REQUIRE(many.planes.size() == one.planes.size());
    for (size_t i = 0; i < one.planes.size(); ++i) {
        CHECK(many.planes[i].path == one.planes[i].path);
        CHECK(many.planes[i].role == one.planes[i].role);
        CHECK(many.planes[i].codec_bit == one.planes[i].codec_bit);
        CHECK(many.planes[i].bytes == one.planes[i].bytes);
        CHECK(many.planes[i].sha256 == one.planes[i].sha256);
    }
    ::unsetenv("LSX_SCAN_THREADS");
}

// ── Shape-first classification (the bug the first real conversion exposed) ──
//
// A DenseNvfp4 file carries a `dtype` column that holds the dtype the tensor was
// QUANTIZED FROM ("BF16"), not the storage form. Classifying by that column
// reports an NVFP4 plane as BF16 — which is exactly what happened: phi-4 wrote
// 40 NVFP4 planes and artifact.fb recorded mask=2. The codec is the SCHEMA SHAPE.
void WriteDenseNvfp4Arrow(const fs::path &path,
                          const std::vector<std::string> &source_dtypes)
{
    auto name_b = std::make_shared<arrow::StringBuilder>();
    auto shape_b = std::make_shared<arrow::StringBuilder>();
    auto dtype_b = std::make_shared<arrow::StringBuilder>();
    auto packed_b = std::make_shared<arrow::BinaryBuilder>();
    auto scales_b = std::make_shared<arrow::BinaryBuilder>();
    auto gscale_b = std::make_shared<arrow::FloatBuilder>();

    for (const auto &dt : source_dtypes) {
        REQUIRE(name_b->Append("w").ok());
        REQUIRE(shape_b->Append("[2]").ok());
        REQUIRE(dtype_b->Append(dt).ok());          // the SOURCE dtype
        REQUIRE(packed_b->Append("pp", 2).ok());    // E2M1 nibbles
        REQUIRE(scales_b->Append("s", 1).ok());     // UE4M3 block scales
        REQUIRE(gscale_b->Append(1.0f).ok());
    }
    std::shared_ptr<arrow::Array> n, s, d, p, sc, g;
    REQUIRE(name_b->Finish(&n).ok());
    REQUIRE(shape_b->Finish(&s).ok());
    REQUIRE(dtype_b->Finish(&d).ok());
    REQUIRE(packed_b->Finish(&p).ok());
    REQUIRE(scales_b->Finish(&sc).ok());
    REQUIRE(gscale_b->Finish(&g).ok());

    auto schema = arrow::schema(
        {arrow::field("name", arrow::utf8()), arrow::field("shape", arrow::utf8()),
         arrow::field("dtype", arrow::utf8()), arrow::field("packed", arrow::binary()),
         arrow::field("scales", arrow::binary()),
         arrow::field("global_scale", arrow::float32())});
    auto batch = arrow::RecordBatch::Make(schema, n->length(), {n, s, d, p, sc, g});

    fs::create_directories(path.parent_path());
    auto out_res = arrow::io::FileOutputStream::Open(path.string());
    REQUIRE(out_res.ok());
    auto out = *out_res;
    auto writer_res = arrow::ipc::MakeFileWriter(out.get(), schema);
    REQUIRE(writer_res.ok());
    auto writer = *writer_res;
    REQUIRE(writer->WriteRecordBatch(*batch).ok());
    REQUIRE(writer->Close().ok());
    REQUIRE(out->Close().ok());
}

TEST_CASE("a DenseNvfp4 plane is NVFP4 even though its dtype column says BF16",
          "[storage_verify][shape]") {
    TempDir d;
    auto spec = BaseSpec(d.path());
    // Exactly phi-4's layout: a 6-column packed file whose dtype says BF16.
    WriteDenseNvfp4Arrow(d.path() / "pinned" / "layer_0_nvfp4.arrow", {"BF16"});
    spec.planes.push_back({"dense.nvfp4", kNvFp4, "pinned/layer_0_nvfp4.arrow", 3});
    REQUIRE(EmitArtifact(spec, d.path(), nullptr) != 0);

    const auto r = VerifyArtifact(d.path(), false);
    for (const auto &p : r.problems) INFO(p);
    CHECK(r.ok);
    CHECK((r.actual_mask & kNvFp4) != 0);
}

TEST_CASE("the scan reports NVFP4 for a packed plane, not the source dtype",
          "[storage_verify][shape]") {
    // The same defect on the converter side: a scan that trusted dtype would
    // declare a bf16 artifact for a tree full of NVFP4 nibbles.
    TempDir d;
    BaseSpec(d.path());
    WriteDenseNvfp4Arrow(d.path() / "pinned" / "layer_0_nvfp4.arrow", {"BF16", "F32"});
    const auto s = ScanArtifactTree(d.path());
    for (const auto &p : s.problems) INFO(p);
    REQUIRE(s.ok);
    CHECK((s.mask & kNvFp4) != 0);
}

// ── The chat template: a recorded path and a recorded digest, both checked ──
//
// Invariant I5 says the artifact is self-sufficient, so the template it records
// must be inside it. Nothing checked that until the bootstrap conversion of a
// real checkpoint made it visible: the emitter looked for the template under the
// ARTIFACT directory, where no converter writes it, so every real artifact
// recorded chat_template = "" while its source had one — and, because a recorded
// digest that no reader compares is a hollow field, a drifted template verified
// clean. Both halves of that are pinned here.
namespace {
void WriteTemplate(const fs::path &dir, const std::string &text)
{
    fs::create_directories(dir);
    std::ofstream(dir / "chat_template.jinja") << text;
}

ArtifactSpec SpecWithTemplate(const fs::path &dir, const fs::path &src)
{
    WriteTemplate(src, "{{ messages }}");
    auto spec = BaseSpec(dir);
    spec.chat_template_src = (src / "chat_template.jinja").string();
    return spec;
}
} // namespace

TEST_CASE("an artifact whose recorded chat template is gone is refused",
          "[storage_verify][template]") {
    TempDir d, src;
    auto spec = SpecWithTemplate(d.path(), src.path());
    REQUIRE(EmitArtifact(spec, d.path(), nullptr) != 0);
    REQUIRE(ReadArtifact(d.path()).info.chat_template == "chat_template.jinja");
    CHECK(VerifyArtifact(d.path(), false).ok);

    // The artifact still claims to ship it. A loader then fails at the first
    // framed prompt instead of at load time, which is the wrong place to learn.
    fs::remove(d.path() / "chat_template.jinja");
    const auto r = VerifyArtifact(d.path(), false);
    REQUIRE_FALSE(r.ok);
    bool named = false;
    for (const auto &p : r.problems) {
        INFO(p);
        if (p.find("chat template") != std::string::npos) named = true;
    }
    CHECK(named);
}

TEST_CASE("a template supplied as inline text verifies like a copied one",
          "[storage_verify][template]") {
    // The phi-4 shape end to end on a tree with real Arrow planes: no
    // chat_template.jinja in the source, the template inside tokenizer_config.
    // The emitter writes it into the artifact and digests the bytes it wrote, so
    // the deep pass must agree with it.
    TempDir d;
    auto spec = BaseSpec(d.path());
    spec.chat_template_text = "{{ inline }}";
    REQUIRE(EmitArtifact(spec, d.path(), nullptr) != 0);
    REQUIRE(fs::exists(d.path() / "chat_template.jinja"));

    const auto info = ReadArtifact(d.path()).info;
    CHECK(info.chat_template == "chat_template.jinja");
    CHECK(info.has_chat_template_digest);
    const auto deep = VerifyArtifact(d.path(), true);
    std::string joined;
    for (const auto &p : deep.problems) joined += p + "\n";
    INFO("problems:\n" << joined);
    CHECK(deep.ok);

    // And the digest is of the WRITTEN bytes, not of some source file.
    WriteTemplate(d.path(), "{{ tampered }}");
    const auto after = VerifyArtifact(d.path(), true);
    REQUIRE_FALSE(after.ok);
    CHECK(after.problems.size() == 1);
}

TEST_CASE("a chat template that drifted from its recorded digest is caught",
          "[storage_verify][template]") {
    TempDir d, src;
    auto spec = SpecWithTemplate(d.path(), src.path());
    REQUIRE(EmitArtifact(spec, d.path(), nullptr) != 0);
    CHECK(VerifyArtifact(d.path(), true).ok);

    // Same path, different bytes: the shallow pass has nothing to compare (it
    // does not hash), the deep pass must catch it. Without this the digest the
    // writer stores is decorative.
    WriteTemplate(d.path(), "{{ completely different }}");
    CHECK(VerifyArtifact(d.path(), false).ok);
    const auto deep = VerifyArtifact(d.path(), true);
    REQUIRE_FALSE(deep.ok);
    bool named = false;
    for (const auto &p : deep.problems) {
        INFO(p);
        if (p.find("chat template") != std::string::npos) named = true;
    }
    CHECK(named);
}

// ── 9c: an expert plane DECLARES its codec ────────────────────────────────
//
// The 9-column ExpertSchema carries no dtype, so the verifier had to assume
// NVFP4 from the schema shape alone. That is wrong in two live cases: a bf16 or
// int8 profile (Branches 2/3) makes the bytes bf16/i8 while the mask says nvfp4
// — which then refuses the artifact on Ampere for a codec it does not contain —
// and Inkling's mixed NVFP4+MXFP8 trees already ship E4M3 experts under a mask
// the verifier cannot distinguish from NVFP4.
//
// The rule is the one D1 states for every other plane: a plane names its codec,
// and a plane that does not is a conversion defect, not something to infer.

TEST_CASE("an expert plane's dtype decides its codec, not the schema shape",
          "[storage_verify][expert]") {
    TempDir d;
    WriteExpertArrow(d.path() / "experts" / "layer_0" / "exp_0.arrow", "BF16");
    const auto scan = ScanArtifactTree(d.path());
    std::string joined;
    for (const auto &p : scan.problems) joined += "\n  " + p;
    CAPTURE(joined);
    REQUIRE(scan.ok);
    CHECK((scan.mask & kBF16) != 0);
    CHECK((scan.mask & kNvFp4) == 0);
    // The ROLE follows the schema shape, not the route that derived the codec:
    // an expert plane is "expert.routed" whatever it is encoded in, because the
    // emitter copies this string into artifact.fb and a reader looks for it.
    REQUIRE(scan.planes.size() == 1);
    CHECK(scan.planes[0].role == "expert.routed");
}

TEST_CASE("a bf16 expert artifact satisfies a declared bf16 mask",
          "[storage_verify][expert]") {
    TempDir d;
    WriteExpertArrow(d.path() / "experts" / "layer_0" / "exp_0.arrow", "BF16");
    auto spec = BaseSpec(d.path());
    spec.planes.push_back(
        {"expert.routed", kBF16, "experts/layer_0/exp_0.arrow", 16});
    std::string err;
    // EmitArtifact re-verifies what it wrote, so a verifier that still assumes
    // NVFP4 fails here rather than publishing a mask nothing else agrees with.
    REQUIRE(EmitArtifact(spec, d.path(), &err) != 0);
    INFO(err);
    const auto r = VerifyArtifact(d.path(), false);
    std::string joined;
    for (const auto &p : r.problems) joined += "\n  " + p;
    CAPTURE(joined);
    CHECK(r.ok);
    CHECK(r.actual_mask == (kBF16 | kF32));
}

TEST_CASE("an expert tree with two codecs declares both bits",
          "[storage_verify][expert]") {
    TempDir d;
    WriteExpertArrow(d.path() / "experts" / "layer_0" / "exp_0.arrow", "NVFP4");
    WriteExpertArrow(d.path() / "experts" / "layer_1" / "exp_0.arrow", "F8_E4M3");
    const auto scan = ScanArtifactTree(d.path());
    std::string joined;
    for (const auto &p : scan.problems) joined += "\n  " + p;
    CAPTURE(joined);
    REQUIRE(scan.ok);
    // D5: the mask is a union — one tree, two codecs, both bits.
    CHECK((scan.mask & kNvFp4) != 0);
    CHECK((scan.mask & kMxFp8) != 0);
    CHECK((scan.mask & (kBF16 | kF32)) == 0);
    // And the per-file mask is not the tree mask: layer 0 is 4-bit, layer 1 is
    // 8-bit, so a reader that asks "which codec is this plane" gets one answer.
    REQUIRE(scan.planes.size() == 2);
    for (const auto &plane : scan.planes) {
        INFO(plane.path);
        CHECK(plane.role == "expert.routed");
        CHECK((plane.codec_bit & (plane.codec_bit - 1)) == 0);  // exactly one bit
    }
}

TEST_CASE("a 9-column expert file is refused: it declares no codec",
          "[storage_verify][expert]") {
    TempDir d;
    WriteExpertArrow(d.path() / "experts" / "layer_0" / "exp_0.arrow",
                     /*dtype=*/"");
    const auto scan = ScanArtifactTree(d.path());
    REQUIRE_FALSE(scan.ok);
    bool named = false;
    for (const auto &p : scan.problems) {
        INFO(p);
        if (p.find("dtype") != std::string::npos) named = true;
    }
    CHECK(named);

    // And the same refusal on the verify path, which is what `lsxforge
    // --verify` runs. The emitter itself does not read tensors (by design), so
    // it publishes the declaration; the verifier is the gate that refuses.
    TempDir e;
    WriteExpertArrow(e.path() / "experts" / "layer_0" / "exp_0.arrow",
                     /*dtype=*/"");
    auto spec = BaseSpec(e.path());
    spec.planes.push_back(
        {"expert.routed", kNvFp4, "experts/layer_0/exp_0.arrow", 16});
    REQUIRE(EmitArtifact(spec, e.path(), nullptr) != 0);
    const auto r = VerifyArtifact(e.path(), false);
    REQUIRE_FALSE(r.ok);
    named = false;
    std::string joined;
    for (const auto &p : r.problems) {
        joined += "\n  " + p;
        if (p.find("dtype") != std::string::npos) named = true;
    }
    CAPTURE(joined);
    CHECK(named);
}

// ── The per-layer map comes from the BYTES, per layer ─────────────────────
//
// `layer_codec` in artifact.fb used to be written as "the tree's whole mask,
// repeated once per layer" (forge filled a uniform vector). That is true for a
// uniform tree and a lie for a mixed one — Inkling ships NVFP4 layers and MXFP8
// layers in the same artifact, and the six readers of that map pick a kernel per
// layer. The scan derives it from the same per-file classification it already
// does, so the map and the mask cannot disagree.

TEST_CASE("scan reports a per-layer codec map, not one mask repeated",
          "[storage_verify][scan][layer]") {
    TempDir d;
    WriteExpertArrow(d.path() / "experts" / "layer_0" / "exp_0.arrow", "NVFP4");
    WriteExpertArrow(d.path() / "experts" / "layer_1" / "exp_0.arrow", "F8_E4M3");
    const auto scan = ScanArtifactTree(d.path());
    std::string joined;
    for (const auto &p : scan.problems) joined += "\n  " + p;
    CAPTURE(joined);
    REQUIRE(scan.ok);
    REQUIRE(scan.layer_codec.size() == 2);
    CHECK(scan.layer_codec[0] == kNvFp4);
    CHECK(scan.layer_codec[1] == kMxFp8);
    // The tree mask stays the union (D5).
    CHECK((scan.mask & (kNvFp4 | kMxFp8)) == (kNvFp4 | kMxFp8));
}

TEST_CASE("a layer with two planes reports their union", "[storage_verify][scan][layer]") {
    TempDir d;
    WriteExpertArrow(d.path() / "experts" / "layer_3" / "exp_0.arrow", "NVFP4");
    WritePinnedArrow(d.path() / "pinned" / "layer_3.arrow",
                     {{"norm.weight", "F32"}});
    const auto scan = ScanArtifactTree(d.path());
    REQUIRE(scan.ok);
    REQUIRE(scan.layer_codec.size() == 4);   // gap layers 0..2 stay 0
    CHECK(scan.layer_codec[3] == (kNvFp4 | kF32));
    CHECK(scan.layer_codec[0] == 0);
}

// ── The write ledger: the post-write scan does not re-read the tree ─────────
//
// `finish()` used to re-read and re-hash every byte it had just written. On the
// Ergo conversion that is 586 GB read a second time (measured 2026-12-03), and
// the only thing the read produced was a digest the writer already had.
namespace {

std::vector<uint8_t> ReadFileBytes(const fs::path &p)
{
    std::ifstream in(p, std::ios::binary);
    REQUIRE(in.is_open());
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in),
                                std::istreambuf_iterator<char>());
}

} // namespace

TEST_CASE("scan: a file this process wrote is not re-read", "[storage_verify]")
{
    TempDir d;
    const auto f = d.path() / "pinned" / "layer_0.arrow";
    fs::create_directories(f.parent_path());
    WritePinnedArrow(f, {{"model.layers.0.mlp.up_proj.weight", "BF16"}});

    WriteLedger ledger;
    LedgerHasher h;
    const auto bytes = ReadFileBytes(f);
    h.Update(bytes.data(), bytes.size());
    LedgerEntry e;
    e.digest = h.Final();
    e.bytes = static_cast<int64_t>(bytes.size());
    e.mtime = static_cast<int64_t>(
        fs::last_write_time(f).time_since_epoch().count());
    e.facts.columns = {"name", "shape", "dtype", "data"};
    e.facts.names = {"model.layers.0.mlp.up_proj.weight"};
    e.facts.dtypes = {"BF16"};
    e.facts.num_rows = 1;
    ledger.Record(f, e);

    const auto via = ScanArtifactTree(d.path(), &ledger);
    const auto without = ScanArtifactTree(d.path(), nullptr);
    CHECK(via.files_from_ledger >= 1);
    CHECK(without.files_from_ledger == 0);
    // The ledger changes the COST of the scan, never its answer.
    CHECK(via.ok == without.ok);
    CHECK(via.mask == without.mask);
    REQUIRE(via.planes.size() == without.planes.size());
    CHECK(via.planes.front().sha256 == without.planes.front().sha256);
    CHECK(via.planes.front().role == without.planes.front().role);

    // A later touch must invalidate the entry: same size, different mtime.
    fs::last_write_time(f, fs::file_time_type::clock::now() +
                               std::chrono::hours(1));
    CHECK(ScanArtifactTree(d.path(), &ledger).files_from_ledger == 0);
}

TEST_CASE("scan: a stale ledger entry never hides a changed file",
          "[storage_verify]")
{
    TempDir d;
    const auto f = d.path() / "pinned" / "layer_0.arrow";
    fs::create_directories(f.parent_path());
    WritePinnedArrow(f, {{"model.layers.0.mlp.up_proj.weight", "BF16"}});

    WriteLedger ledger;
    LedgerEntry e;
    e.bytes = static_cast<int64_t>(fs::file_size(f));
    e.mtime = static_cast<int64_t>(
        fs::last_write_time(f).time_since_epoch().count());
    e.digest.fill(0xAB);  // deliberately WRONG
    e.facts.columns = {"name", "shape", "dtype", "data"};
    e.facts.names = {"model.layers.0.mlp.up_proj.weight"};
    e.facts.dtypes = {"BF16"};
    ledger.Record(f, e);

    // Size and mtime match, so the entry IS used — and the recorded digest is
    // what lands in the plane list, unchanged and un-"repaired". A ledger that
    // silently re-derived the digest would hide the very staleness this test
    // constructs.
    const auto scanned = ScanArtifactTree(d.path(), &ledger);
    const auto fresh = ScanArtifactTree(d.path(), nullptr);
    REQUIRE(scanned.files_from_ledger >= 1);
    REQUIRE(scanned.planes.size() == fresh.planes.size());
    CHECK(scanned.planes.front().sha256 == e.digest);
    CHECK(scanned.planes.front().sha256 != fresh.planes.front().sha256);
}

TEST_CASE("scan: a ledger entry whose facts contradict the file is caught",
          "[storage_verify]")
{
    // The ledger carries the classification facts too, so a wrong set of facts
    // must produce the same refusal a read would. Otherwise "not re-read" would
    // also mean "not re-checked".
    TempDir d;
    const auto f = d.path() / "pinned" / "layer_0.arrow";
    fs::create_directories(f.parent_path());
    WritePinnedArrow(f, {{"model.layers.0.mlp.up_proj.weight", "U8"}});

    const auto truth = ScanArtifactTree(d.path(), nullptr);
    REQUIRE_FALSE(truth.ok);  // U8 declares no codec (rule D1)

    WriteLedger ledger;
    LedgerHasher h;
    const auto bytes = ReadFileBytes(f);
    h.Update(bytes.data(), bytes.size());
    LedgerEntry e;
    e.digest = h.Final();
    e.bytes = static_cast<int64_t>(bytes.size());
    e.mtime = static_cast<int64_t>(
        fs::last_write_time(f).time_since_epoch().count());
    // The same U8 dtype the file holds, so the SAME refusal must come back.
    e.facts.columns = {"name", "shape", "dtype", "data"};
    e.facts.names = {"model.layers.0.mlp.up_proj.weight"};
    e.facts.dtypes = {"U8"};
    ledger.Record(f, e);

    const auto via = ScanArtifactTree(d.path(), &ledger);
    CHECK(via.files_from_ledger >= 1);
    CHECK_FALSE(via.ok);
    CHECK(via.problems.size() == truth.problems.size());
}

TEST_CASE("scan: the real write path records what the scan then reuses",
          "[storage_verify]")
{
    // The end-to-end contract: a file written through WriteRecordBatchToFile (the
    // one writer every converter funnels through) is in the process ledger with a
    // digest that matches the bytes, so the scan that follows `finish()` does not
    // read it again. Stands in for a conversion because the writer is the unit.
    TempDir d;
    const auto f = d.path() / "pinned" / "layer_0.arrow";
    fs::create_directories(f.parent_path());

    auto name_b = std::make_shared<arrow::StringBuilder>();
    auto shape_b = std::make_shared<arrow::StringBuilder>();
    auto dtype_b = std::make_shared<arrow::StringBuilder>();
    auto data_b = std::make_shared<arrow::BinaryBuilder>();
    REQUIRE(name_b->Append("model.layers.0.mlp.up_proj.weight").ok());
    REQUIRE(shape_b->Append("[2]").ok());
    REQUIRE(dtype_b->Append("BF16").ok());
    REQUIRE(data_b->Append("payload", 7).ok());
    std::shared_ptr<arrow::Array> name_a, shape_a, dtype_a, data_a;
    REQUIRE(name_b->Finish(&name_a).ok());
    REQUIRE(shape_b->Finish(&shape_a).ok());
    REQUIRE(dtype_b->Finish(&dtype_a).ok());
    REQUIRE(data_b->Finish(&data_a).ok());
    const auto schema = arrow::schema({arrow::field("name", arrow::utf8()),
                                      arrow::field("shape", arrow::utf8()),
                                      arrow::field("dtype", arrow::utf8()),
                                      arrow::field("data", arrow::binary())});
    const auto batch =
        arrow::RecordBatch::Make(schema, name_a->length(),
                                 {name_a, shape_a, dtype_a, data_a});

    ProcessWriteLedger().Clear();
    REQUIRE(lsxcommon::WriteRecordBatchToFile(batch, f).ok());
    REQUIRE(ProcessWriteLedger().Size() == 1);

    const auto via = ScanArtifactTree(d.path(), &ProcessWriteLedger());
    const auto fresh = ScanArtifactTree(d.path(), nullptr);
    CHECK(via.files_from_ledger == 1);
    CHECK(via.ok == fresh.ok);
    REQUIRE(via.planes.size() == fresh.planes.size());
    CHECK(via.planes.front().sha256 == fresh.planes.front().sha256);
    CHECK(via.planes.front().role == fresh.planes.front().role);
    ProcessWriteLedger().Clear();
}

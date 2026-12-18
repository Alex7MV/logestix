#include "lsxcommon/model_integrity.h"
#include "lsxcommon/converter.h"
#include "lsxcommon/log.h"
#include <arrow/api.h>
#include <absl/strings/str_cat.h>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

namespace lsxcommon::integrity {

namespace {

// Encode → decode round-trip check. Returns error if the decoded bytes
// differ from source or if encode/decode signals failure.
arrow::Status round_trip_sample(
    const ArrowTokenizerDb &db,
    const std::string &sample)
{
    int32_t token_buf[512];
    size_t max_tokens = 512;
    int32_t n = arrow_tokenizer_encode(
        db, sample.data(), sample.size(), token_buf, &max_tokens);
    if (n <= 0) {
        std::string msg = (n == 0)
            ? "encode returned 0 tokens"
            : absl::StrCat("encode failed with code ", n);
        return arrow::Status::Invalid("tokenizer round-trip: ", msg);
    }

    std::vector<char> text_buf(sample.size() * 4 + 64, '\0');
    size_t max_len = text_buf.size();
    int32_t rc = arrow_tokenizer_decode(
        db, token_buf, static_cast<size_t>(n),
        text_buf.data(), &max_len);
    if (rc != 0)
        return arrow::Status::Invalid(
            "tokenizer round-trip: decode failed with code ", rc);

    if (std::string(text_buf.data(), max_len) != sample)
        return arrow::Status::Invalid(
            "tokenizer round-trip: decoded text differs");

    return arrow::Status::OK();
}

} // anonymous namespace

namespace {

arrow::Status VerifyTokenizerArtifacts(
    const std::filesystem::path &pinned_dir,
    const TokenizerSpecialIds &required_specials)
{
    namespace fs = std::filesystem;

    auto vocab_path = pinned_dir / "tokenizer_vocab.arrow";
    auto merges_path = pinned_dir / "tokenizer_merges.arrow";

    if (!fs::exists(vocab_path))
        return arrow::Status::Invalid(
            "tokenizer: vocab file not built: ", vocab_path.string());
    if (!fs::exists(merges_path))
        return arrow::Status::Invalid(
            "tokenizer: merges file not built: ", merges_path.string());

    // (2) MMAP and load.
    ARROW_ASSIGN_OR_RAISE(auto vocab_mmap,
        arrow::io::MemoryMappedFile::Open(vocab_path.string(),
                                          arrow::io::FileMode::READ));
    ARROW_ASSIGN_OR_RAISE(auto merges_mmap,
        arrow::io::MemoryMappedFile::Open(merges_path.string(),
                                          arrow::io::FileMode::READ));

    ArrowTokenizerDb db;
    ARROW_RETURN_NOT_OK(load_tokenizer_metadata(vocab_mmap, merges_mmap, db));

    if (!db.valid())
        return arrow::Status::Invalid("tokenizer: DB not valid after load");

    // (3) Validate special ids.
    if (required_specials.bos_required && db.bos_id < 0)
        return arrow::Status::Invalid("tokenizer: required bos_id is missing");
    if (required_specials.eos_required && db.eos_id < 0)
        return arrow::Status::Invalid("tokenizer: required eos_id is missing");
    if (required_specials.pad_required && db.pad_id < 0)
        return arrow::Status::Invalid("tokenizer: required pad_id is missing");

    // (4) Round-trip on two samples (ASCII + Unicode "élève").
    ARROW_RETURN_NOT_OK(round_trip_sample(db, "The capital of France is"));
    ARROW_RETURN_NOT_OK(round_trip_sample(db, "\xC3\xA9l\xC3\xA8ve"));

    return arrow::Status::OK();
}

} // namespace

arrow::Status BuildAndVerifyTokenizer(
    const std::string &tokenizer_json_path,
    const std::filesystem::path &pinned_dir,
    const TokenizerSpecialIds &required_specials,
    const TokenizerSpecialPolicy &policy)
{
    // (1) Build binary Arrow files from tokenizer.json (mandatory).
    ARROW_RETURN_NOT_OK(
        BuildTokenizerArrowFiles(tokenizer_json_path, pinned_dir, policy));
    return VerifyTokenizerArtifacts(pinned_dir, required_specials);
}

arrow::Status BuildAndVerifyTokenizerTekken(
    const std::string &tekken_json_path,
    const std::filesystem::path &pinned_dir,
    const TokenizerSpecialIds &required_specials,
    const TokenizerSpecialPolicy &policy)
{
    ARROW_RETURN_NOT_OK(
        BuildTokenizerArrowFilesTekken(tekken_json_path, pinned_dir, policy));
    return VerifyTokenizerArtifacts(pinned_dir, required_specials);
}

arrow::Status BuildAndVerifyTokenizerSentencePiece(
    const std::string &tokenizer_model_path,
    const std::filesystem::path &pinned_dir,
    const TokenizerSpecialIds &required_specials,
    const SpSpecialTokens &specials)
{
    // (1) Build binary Arrow files from tokenizer.model (SentencePiece BPE).
    ARROW_RETURN_NOT_OK(BuildTokenizerArrowFilesSentencePiece(
        tokenizer_model_path, pinned_dir, specials));
    return VerifyTokenizerArtifacts(pinned_dir, required_specials);
}

arrow::Status PrepareTokenizerBeforeWrite(
    const std::string &input_dir, const std::filesystem::path &pinned_dir,
    const TokenizerSpecialIds &required_specials,
    const TokenizerSpecialPolicy &policy, const SpSpecialTokens &spm_specials,
    TokenizerSource source)
{
    // Called BEFORE the first write, so a tokenizer problem costs nothing.
    // Creating `pinned_dir` here is the only side effect, and a failed call
    // removes it again rather than leaving an empty tree that looks started.
    std::error_code ec;
    std::filesystem::create_directories(pinned_dir, ec);
    if (ec)
        return arrow::Status::IOError(pinned_dir.string(), ": ", ec.message());

    const std::filesystem::path json_path =
        std::filesystem::path(input_dir) / "tokenizer.json";
    const std::filesystem::path spm_path =
        std::filesystem::path(input_dir) / "tokenizer.model";

    std::error_code probe;
    arrow::Status st;
    // Exclusive sources: the family says which bridge it needs, and a file of the
    // other shape beside it is not evidence. (The json-then-model fallback was
    // removed on 2026-12-03: unreachable at all 31 call sites, and capable of
    // accepting the wrong vocabulary.)
    const bool want_spm = source == TokenizerSource::kSentencePiece;
    const auto &want = want_spm ? spm_path : json_path;
    if (std::filesystem::is_regular_file(want, probe)) {
        st = want_spm
                 ? BuildAndVerifyTokenizerSentencePiece(
                       spm_path.string(), pinned_dir, required_specials,
                       spm_specials)
                 : BuildAndVerifyTokenizer(json_path.string(), pinned_dir,
                                           required_specials, policy);
    } else {
        // Both names, always: an operator whose tree holds the OTHER format has
        // to be told that the file they can see is not the one this family reads,
        // or they will conclude the converter is simply blind.
        st = arrow::Status::Invalid(
            "tokenizer: ", want.filename().string(), " not found in ", input_dir,
            " (this family reads ",
            want_spm ? "a SentencePiece tokenizer.model"
                     : "a byte-level-BPE tokenizer.json",
            "; ", want_spm ? "tokenizer.json" : "tokenizer.model",
            " beside it is not a substitute for a ",
            want_spm ? "SentencePiece" : "byte-level BPE", " family)");
    }

    if (!st.ok()) {
        // A failed build leaves partial Arrow files at best and an empty
        // directory at worst. Remove the whole scratch dir: the caller retries
        // from scratch, and "started" must not look like "finished" on disk.
        std::error_code rm;
        std::filesystem::remove_all(pinned_dir, rm);
    }
    return st;
}

arrow::Status VerifyAllTensorReads(
    const std::filesystem::path &input_path,
    const SafetensorsModel &model)
{
    for (const auto &shard : model.shards) {
        for (const auto &t : shard.tensors) {
            const auto read = ReadTensorDataChecked(input_path, shard, t);
            if (read.ok())
                continue;
            if (read.error == TensorReadError::kInvalidDescriptor)
                return arrow::Status::Invalid(read.detail);
            return arrow::Status::IOError(read.detail);
        }
    }
    return arrow::Status::OK();
}

arrow::Status VerifyTensorDescriptors(
    const std::filesystem::path &input_path,
    const SafetensorsModel &model)
{
    for (const auto &shard : model.shards) {
        const std::filesystem::path path = input_path / shard.filename;
        std::error_code ec;
        const auto size = std::filesystem::file_size(path, ec);
        if (ec)
            return arrow::Status::IOError(path.string(), ": cannot stat: ",
                                          ec.message());

        // The header length locates the payload start; reading it is 8 bytes plus
        // the JSON, never a tensor. `data_end` is relative to the PAYLOAD, not to
        // the file (ReadTensorDataChecked compares against the same number), so
        // comparing it with `size` would pass a truncated shard.
        int64_t payload_size = 0;
        {
            std::ifstream f(path, std::ios::binary);
            if (!f) return arrow::Status::IOError(path.string(), ": cannot open");
            f.seekg(0, std::ios::end);
            const int64_t file_size = static_cast<int64_t>(f.tellg());
            f.seekg(0, std::ios::beg);
            if (file_size < 8 || !f)
                return arrow::Status::Invalid(path.string(),
                                              ": shorter than 8 bytes");
            uint64_t header_len = 0;
            f.read(reinterpret_cast<char *>(&header_len), 8);
            if (!f || f.gcount() != 8)
                return arrow::Status::Invalid(path.string(),
                                              ": cannot read header length");
            if (header_len > static_cast<uint64_t>(file_size) - 8)
                return arrow::Status::Invalid(
                    path.string(), ": header length ",
                    static_cast<int64_t>(header_len), " exceeds file size ",
                    file_size);
            payload_size = file_size - 8 - static_cast<int64_t>(header_len);
        }

        for (const auto &t : shard.tensors) {
            const TensorInfoError d = ValidateTensorInfo(t);
            if (d != TensorInfoError::kOk)
                return arrow::Status::Invalid(t.name, ": ",
                                              TensorInfoErrorMessage(d));
            // The payload is NOT read: the converter reads the tensors it wants
            // moments later, so reading them here was a second full pass over
            // every weight in the model.
            if (t.data_end > payload_size)
                return arrow::Status::Invalid(
                    path.string(), ": tensor '", t.name, "' exceeds the ",
                    payload_size, "-byte payload (ends at ", t.data_end, ")");
        }
    }
    return arrow::Status::OK();
}

arrow::Status CheckTensorCoverage(
    const std::vector<std::string> &expected,
    const std::vector<std::string> &present,
    const std::string &what)
{
    absl::flat_hash_set<std::string> exp_set(expected.begin(), expected.end());
    absl::flat_hash_set<std::string> pre_set(present.begin(), present.end());

    std::vector<std::string> missing;
    for (auto &e : exp_set)
        if (pre_set.find(e) == pre_set.end())
            missing.push_back(e);

    if (!missing.empty()) {
        std::string msg = absl::StrCat("missing tensors [", what, "]:");
        for (size_t i = 0; i < missing.size(); ++i)
            absl::StrAppend(&msg, " ", missing[i]);
        return arrow::Status::Invalid(msg);
    }

    for (auto &p : pre_set)
        if (exp_set.find(p) == exp_set.end())
            lsxcommon::log::warn(
                absl::StrCat("[integrity] unexpected tensor: ", p));

    return arrow::Status::OK();
}

arrow::Status CheckLayerContiguity(
    int expected_layers,
    const absl::flat_hash_set<int> &present_layers)
{
    if (present_layers.empty())
        return arrow::Status::Invalid("no layer tensors found");

    int max_layer = -1;
    for (int l : present_layers)
        max_layer = std::max(max_layer, l);

    int actual = max_layer + 1;
    if (expected_layers != actual)
        return arrow::Status::Invalid(
            "layer count mismatch: config says ",
            expected_layers, " but tensors span 0..",
            max_layer, " (", actual, " layers)");

    for (int l = 0; l <= max_layer; ++l)
        if (present_layers.find(l) == present_layers.end())
            return arrow::Status::Invalid(
                "layer hole: layer ", l, " has no tensors");

    return arrow::Status::OK();
}

arrow::Status CheckGeometryFields(
    const std::vector<std::pair<std::string, std::pair<int64_t, int64_t>>> &fields)
{
    std::string msg;
    size_t count = 0;
    for (auto &[name, pair] : fields) {
        auto [expected, actual] = pair;
        if (expected != actual) {
            if (count > 0) absl::StrAppend(&msg, "; ");
            absl::StrAppend(&msg, name, ": config=", expected, " tensor=", actual);
            ++count;
        }
    }
    if (count > 0)
        return arrow::Status::Invalid("geometry mismatch: ", msg);
    return arrow::Status::OK();
}

} // namespace lsxcommon::integrity
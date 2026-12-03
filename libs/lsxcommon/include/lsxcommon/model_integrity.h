#pragma once

#include "lsxcommon/converter.h"

#include "lsxcommon/safetensors.h"
#include "lsxcommon/tokenizer.h"
#include <arrow/api.h>
#include <filesystem>
#include <string>
#include <vector>
#include <absl/container/flat_hash_set.h>

namespace lsxcommon::integrity {

// ── Tokenizer ──

// Which special tokens a model's tokenizer must carry.
struct TokenizerSpecialIds {
    bool bos_required = true;
    bool eos_required = true;
    bool pad_required = false;
};

// Build binary tokenizer arrows from tokenizer.json (mandatory), then verify:
//   - re-mmap tokenizer_vocab.arrow + tokenizer_merges.arrow
//   - load through load_tokenizer_metadata()
//   - validate required bos/eos/pad against required_specials
//   - byte-exact encode→decode round-trip on two hardcoded samples
arrow::Status BuildAndVerifyTokenizer(
    const std::string &tokenizer_json_path,
    const std::filesystem::path &pinned_dir,
    const TokenizerSpecialIds &required_specials,
    const TokenizerSpecialPolicy &policy = {});

// SentencePiece-BPE variant: builds from tokenizer.model then runs the same
// artifact/special-id/round-trip verification as BuildAndVerifyTokenizer.
arrow::Status BuildAndVerifyTokenizerSentencePiece(
    const std::string &tokenizer_model_path,
    const std::filesystem::path &pinned_dir,
    const TokenizerSpecialIds &required_specials,
    const SpSpecialTokens &specials = {});

// ── Source integrity ──

// Raw-read every tensor at its header-claimed offsets; confirm byte size.
// Names shard+tensor on any empty/short/OOB read.
arrow::Status VerifyAllTensorReads(
    const std::filesystem::path &input_path,
    const SafetensorsModel &model);

// The same descriptor validation, without reading the payload.
//
// Every converter runs a pre-write integrity pass, then reads the tensors it
// actually wants. Verifying with VerifyAllTensorReads made that a SECOND full
// pass over the weights: at 2026-12-03 the preflight covers "the download is
// complete and the descriptors are coherent", so the pass only has to prove
// that, and the payload read that follows proves the bytes.
//
// What it checks per shard: the file exists and is at least 8 bytes, the 8-byte
// header length fits the file, every descriptor passes ValidateTensorInfo, and
// every `data_end` fits inside the payload (`file_size - 8 - header_len`;
// data_offsets are payload-relative, NOT file-relative — comparing against the
// file size would pass a truncated shard).
//
// The trade, stated plainly: a payload truncated inside a tensor the converter
// never reads is not caught here. It was never caught by the caller either —
// that caller read every tensor it wanted immediately afterwards.
arrow::Status VerifyTensorDescriptors(
    const std::filesystem::path &input_path, const SafetensorsModel &model);

// Check that every name in `expected` appears in `present`.
// Missing → hard error listing each; extra → spdlog::warn.
arrow::Status CheckTensorCoverage(
    const std::vector<std::string> &expected,
    const std::vector<std::string> &present,
    const std::string &what);

// Present layers must span a contiguous range 0..max_layer
// and max_layer+1 must equal expected_layers.
arrow::Status CheckLayerContiguity(
    int expected_layers,
    const absl::flat_hash_set<int> &present_layers);

// Verify a vector of {name, {expected, actual}} geometry fields.
// Any mismatch hard-fails naming field, expected, and actual.
arrow::Status CheckGeometryFields(
    const std::vector<std::pair<std::string, std::pair<int64_t, int64_t>>> &fields);

} // namespace lsxcommon::integrity
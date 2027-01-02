#pragma once

#include "lsxcommon/schema.h"
#include "lsxcommon/vram_estimate.h"
#include <arrow/api.h>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace lsxcommon {

arrow::Result<PackedExpert> PackExpertNVFP4(const ExpertData &raw);

// MXFP4 (E2M1 nibbles + one F8_E8M0 exponent per 32 elements) -> NVFP4 (the
// same nibbles + one pow2-E4M3 byte per 16 elements + a per-tensor float
// global_scale). Exact, host-only, no GPU work: every per-32 E8M0 byte maps to
// TWO identical per-16 E4M3 bytes through E8m0ToE4m3Pow2Pair, and the shift
// ChooseE8m0ScaleShift folds out is stored as global_scale = 2^m.
//
// Returns TRUE when the repack was performed exactly (the outputs are filled),
// FALSE when the tensor's E8M0 byte spread exceeds the 13-step window the
// pow2-E4M3 grid can represent and the outputs are left untouched — the caller
// must then dequantize and re-quantize instead of shifting whole blocks by a
// power of two. An error status means the input itself is malformed (a payload
// whose scale count does not match one exponent per 32 elements).
//
// A source whose spread fits is repacked EXACTLY (nibbles verbatim, exponent
// arithmetic only), which is free; that is why the caller tries this first and
// falls back per tensor, not per model.
//
// @p packed_bytes must be exactly numel/2 and @p e8m0_bytes exactly numel/32,
// i.e. e8m0_bytes == packed_bytes / 16.
arrow::Result<bool> RepackMxfp4ToNvfp4(const uint8_t *packed,
                                       int64_t packed_bytes, const uint8_t *e8m0,
                                       int64_t e8m0_bytes,
                                       std::vector<uint8_t> &out_scales,
                                       float &global_scale);

arrow::Status SaveExpertToArrow(
    const PackedExpert &expert,
    int layer_idx,
    int expert_idx,
    const std::filesystem::path &output_root);

// Unwraps a `MakeBatch()` result and writes it (14 identical per-family
// adapters were deleted in favour of this one).
arrow::Status WriteBatch(
    const arrow::Result<std::shared_ptr<arrow::RecordBatch>> &batch,
    const std::filesystem::path &path);

// <model_root>/experts/layer_<layer>/exp_<expert>.arrow — the canonical layout
// of the families that do not zero-pad names. glm-mode-flash pads its own path
// and alice passes its layer directory; both call WriteExpertArrow directly.
std::filesystem::path ExpertArrowPath(const std::filesystem::path &model_root,
                                      int layer, int expert);

// Creates the parent directory, wraps `expert` in a zero-copy batch,
// validates the buffers and writes the record. No per-file log: converters
// write tens of thousands of experts (SaveExpertToArrow is the logging
// single-file wrapper).
arrow::Status WriteExpertArrow(const std::filesystem::path &path,
                               const PackedExpert &expert);

// Quantizes a contiguous slice to NVFP4. The full form carries the optional
// E8M0 companion block scales (minimax's already-quantized MXFP8 dense side);
// the short form passes nullptr and uses `out.shape`. Both return false on a
// GPU failure, exactly like the 12 per-family copies they replace.
bool QuantizeSlice(const uint8_t *data, int64_t numel, const std::string &dtype,
                   const uint8_t *e8m0, const std::vector<int64_t> &shape,
                   const std::vector<int64_t> &e8m0_shape,
                   DenseNvfp4Record &out);
bool QuantizeSlice(const uint8_t *data, int64_t numel, const std::string &dtype,
                   DenseNvfp4Record &out);
// BF16 convenience form for the families whose dense/expert source slices are
// always BF16 (the per-family copies hardcoded exactly this).
bool QuantizeSliceBf16(const uint8_t *data, int64_t numel,
                       DenseNvfp4Record &out);

// Second NVFP4 plane carrying the residual `w - dequant(base)` of the SAME
// source slice, so the caller does not have to re-read it. The record comes
// back with the same shape/dtype (`out.shape` is the source shape) and is
// stored as `<base name>.res`; the decode accumulates it into the same buffer
// with acc=true, which is ~8 effective bits for 2x the bytes.
//
// `base` must be the record QuantizeSliceBf16 just produced for this slice. A
// base that is not the same shape is a caller bug and returns false.
bool QuantizeSliceBf16Residual(const uint8_t *data, int64_t numel,
                               const DenseNvfp4Record &base,
                               DenseNvfp4Record &out);

// Reads only the shared-expert tensors (w{1,2,3}.weight + w{1,2,3}.scale)
// from the source safetensors shards and re-packs them into
// <output_root>/pinned/shared_experts.arrow. Used to regenerate the shared
// experts after a converter change without re-converting the full model.
arrow::Status RepackSharedExperts(
    const std::string &input_path,
    const std::filesystem::path &output_root);

// Reads only the routed-expert tensors (experts.N.w{1,2,3}.weight + .scale)
// from the source safetensors shards and re-writes
// <output_root>/experts/layer_XXX/exp_MMM.arrow for every expert. The source
// weights are already NVFP4 fp4-packed with F8_E8M0 scales, so this is a pure
// CPU passthrough — no re-quantization. Used to regenerate the routed experts
// after a converter change without re-converting the full model.
arrow::Status RepackRoutedExperts(
    const std::string &input_path,
    const std::filesystem::path &output_root);

// Recomputes the conversion-time VRAM profile from the SOURCE safetensors
// inventory (DeepSeek logestix-v1 family) and rewrites the "vram" block of
// <output_root>/logestix/model.index.json. Migrates pre-existing converted
// models without a full re-conversion.
arrow::Status RecomputeVramBlock(
    const std::string &input_path,
    const std::filesystem::path &output_root);

class Converter {
public:
    Converter();
    ~Converter();

    Converter(Converter &&) noexcept;
    Converter &operator=(Converter &&) noexcept;

    Converter &SetInputPath(const std::string &path);
    Converter &SetOutputPath(const std::string &path);
    Converter &SetVerbose(bool v);

    // Tensor-name prefixes cut from the conversion (stored-not-applied
    // ballast, e.g. DeepSeek-V4-Pro's "mtp." DSpark stage). Every cut tensor
    // is counted in model.index.json's "deferred" block — a silent drop is
    // not a strip.
    Converter &SetSkipPrefixes(std::vector<std::string> prefixes);

    // Override the indexed "model" name. The default is the input directory
    // name, which is what the runtime's type detection normalizes; a family
    // pipeline pins its canonical spelling so a renamed download still
    // resolves to its kType.
    Converter &SetModelName(std::string name);

    // Frozen-passport gate: when set and synthetic geometry is not allowed,
    // the source config + tensor inventory must match exactly. An unset gate
    // keeps the generic converter's historical behaviour.
    Converter &SetExpectedGeometry(int layers, int hidden, int vocab,
                                   int experts);

    arrow::Status Run();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Per-family override of the special-token ids the byte-level BPE bridge
// writes. INT32_MIN keeps the derivation from tokenizer_config.json. A
// checkpoint whose reference tokenizer emits NO [BOS] passes bos_id = -1 (its
// chat template spells the marker out as text, so an auto-prepended BOS would
// duplicate it); a stop id that differs from its tokenizer_config entry is
// passed explicitly. Same contract as TikTokenSpecialPolicy below.
// One extra control/special token to add to the Arrow vocabulary. Used by
// checkpoints whose chat control ids are not listed in tokenizer.json
// (ZONOS3's chat-format v1 table).
struct TokenizerExtraToken {
    std::string content;
    int32_t id = -1;
    bool special = true;
};

struct TokenizerSpecialPolicy {
    int32_t bos_id = INT32_MIN;
    int32_t eos_id = INT32_MIN;
    int32_t pad_id = INT32_MIN;
    // Added to every model.vocab id (not to added/extra token ids). ZONOS3
    // stores BPE ranks 0..40959 but consumes them at 4..40963.
    int32_t vocab_id_offset = 0;
    // Extra control tokens merged after tokenizer.json's added_tokens. The
    // caller must keep the resulting id space dense (fill holes).
    std::vector<TokenizerExtraToken> extra_tokens;
    // Pre-tokenizer family of a byte-level BPE checkpoint:
    //   0 = legacy GPT-2 / cl100k 3-split (WordStream; default)
    //   1 = Llama-3 / o200k 7-alternative pattern (Llama3WordStream: case runs,
    //       no CJK split). Written as tokenizer_kind = 3.
    //   2 = Flint 3-split: \p{N}{1,3} + CJK Isolated over the o200k case-run
    //       pattern with [\p{P}\p{S}]+[\r\n]* (FlintWordStream).
    //       Written as tokenizer_kind = 4.
    //   3 = Ling single-run pattern: '(?i:[sdmt]|ll|ve|re) | optional-prefix
    //       letter run | one digit | punctuation run (LingWordStream).
    //       Written as tokenizer_kind = 5.
    //   4 = Beam single-run Qwen2/3 pattern: (?i:'s|'t|'re|'ve|'m|'ll|'d) |
    //       optional-prefix letter run | one digit | punctuation run |
    //       \s*[\r\n]+ (BeamWordStream). Written as tokenizer_kind = 6.
    //   5 = Qwen3.5/3.6/3.8 + Ornith single-stage pattern: standalone
    //       contraction, optional-prefix [\p{L}\p{M}]+ letter run (Han NOT
    //       isolated), one digit, punctuation run without \p{M}/digits
    //       (QwenWordStream). Written as tokenizer_kind = 7.
    //   6 = GLM-5.3-Flash / phi-4 / Granite-Switch single-stage pattern:
    //       standalone contraction, optional-prefix \p{L}+ run, digit groups
    //       of <= 3, punctuation run (Gpt2WordStream). tokenizer_kind = 8.
    //   7 = Mistral-Small-4 / Nemotron-3.5: o200k case runs WITHOUT the
    //       contraction suffix, one digit, [\r\n/]* after punctuation
    //       (MistralWordStream). Written as tokenizer_kind = 9.
    //   8 = Granite-4.2 original GPT-2 ByteLevel pattern: case-SENSITIVE
    //       contractions, unbounded letter/digit runs, literal space prefix,
    //       no CRLF alternative (Gpt2OriginalWordStream). tokenizer_kind = 10.
    //   10 = Mistral-Large-4: the Small-4 case-run pattern with o200k's
    //       RIGHT-grouped number alternative (\p{N}{1,3} aligned to the run's
    //       right end): "1234567" -> 1|234|567.
    //       (MistralGroupedWordStream). tokenizer_kind = 12.
    //   12 = Mellum2: the COMPOSITE Sequence[Digits(individual_digits=true),
    //       original GPT-2 ByteLevel(use_regex=true)] — every \p{N} isolated
    //       before the byte-level pattern runs, so " 12" is {" ","1","2"}
    //       (MellumWordStream). tokenizer_kind = 14.
    int32_t pretokenizer = 0;
    // 1 = tolerate a vocabulary with no single-byte token for some bytes: the
    // missing ones map to -1 and the encoder skips them. The reference tokenizer
    // of Hy-Memory-30B-A3B drops CR ("\r" encodes to no token) and omits the 13
    // UTF-8-illegal lead bytes (0xC0, 0xC1, 0xF5..0xFF); without this the bridge
    // refuses the checkpoint. Default 0 keeps every other family strict.
    int32_t drop_unmapped_bytes = 0;
    // 1 = the tokenizer.json post-processor prepends BOS (e.g. a
    // TemplateProcessing `<s>` prefix). The encoder emits exactly one BOS at
    // the start of each full encode; sentinel-splitting chat renderers strip
    // the per-segment BOS and add one at the frame start themselves.
    int32_t prepend_bos = 0;
};

arrow::Status BuildTokenizerArrowFiles(
    const std::string &tokenizer_json_path,
    const std::filesystem::path &pinned_dir,
    const TokenizerSpecialPolicy &policy = {});

// TikToken (Kimi-K2.7-Code) tokenizer bridge. Parses the tiktoken ranks file
// ("base64 id" lines) plus the special tokens of tokenizer_config.json
// (added_tokens_decoder), reconstructs BPE merges from ranks and writes the
// same tokenizer_vocab.arrow / tokenizer_merges.arrow pair as
// BuildTokenizerArrowFiles. Sparse id ranges between base ranks and special
// ids are filled with placeholder rows.
// Per-family override of the special-token ids the tiktoken bridge writes.
// INT32_MIN keeps the historical derivation from tokenizer_config.json. A
// checkpoint whose reference tokenizer never emits [BOS] passes bos_id = -1;
// a stop id that differs from its tokenizer_config [EOS] entry (Kimi:
// config.json eos_token_id = <|im_end|>) is passed explicitly.
struct TikTokenSpecialPolicy {
    int32_t bos_id = INT32_MIN;
    int32_t eos_id = INT32_MIN;
    int32_t pad_id = INT32_MIN;
};
arrow::Status BuildTokenizerArrowFilesTikToken(
    const std::string &tiktoken_model_path,
    const std::string &tokenizer_config_path,
    const std::filesystem::path &pinned_dir,
    const TikTokenSpecialPolicy &policy = {});

// Tekken v15 (Mistral 5 / n4-v6) bridge. Parses `tekken.json` (special table
// occupying ids 0..num_special-1 + byte-level BPE ranks offset by
// num_special), derives the explicit merge table from the rank order and
// writes the common tokenizer_vocab/tokenizer_merges pair with
// tokenizer_kind = 15 (grouped-number Mistral pretokenizer, no literal
// special-token scanning - matching mistral-common's Tekkenizer.encode).
arrow::Status BuildTokenizerArrowFilesTekken(
    const std::string &tekken_json_path,
    const std::filesystem::path &pinned_dir,
    const TokenizerSpecialPolicy &policy = {});

// SentencePiece-BPE bridge (AliceAI). Parses the protobuf `tokenizer.model`
// (identity normalizer, U+2581 word marker, byte fallback), derives BPE merge
// rules from the piece set + scores, and writes the same
// tokenizer_vocab.arrow / tokenizer_merges.arrow pair as BuildTokenizerArrowFiles
// with `tokenizer_kind="sp-bpe"` metadata.
// Piece names of the four special tokens to resolve their ids from. Defaults
// are the LLaMA-style names; a family whose tokenizer spells them differently
// (Xing: <_start>/<_end>/<_pad>) must pass its own — the ids are then taken from
// the piece set, never hardcoded.
struct SpSpecialTokens {
    SpSpecialTokens(const char *b = "<s>", const char *e = "</s>",
                    const char *p = "<pad>", const char *u = "<unk>")
        : bos(b), eos(e), pad(p), unk(u)
    {
    }
    const char *bos = "<s>";
    const char *eos = "</s>";
    const char *pad = "<pad>";
    const char *unk = "<unk>";
    // Added tokens that live above the SentencePiece piece table (e.g. a
    // chat template's <|im_start|>/<think> markers). Their ids are the
    // checkpoint's own; the SP bridge appends them to the Arrow vocab so
    // arrow_tokenizer_lookup resolves them without disturbing the BPE table.
    std::vector<TokenizerExtraToken> extra_tokens;
    // -1 keeps the model file's add_dummy_prefix; 0/1 overrides it. A framed
    // chat model whose frames always start with an added token needs 0 so the
    // text after the marker is not given a spurious U+2581 prefix.
    int32_t add_dummy_prefix_override = -1;
};

arrow::Status BuildTokenizerArrowFilesSentencePiece(
    const std::string &tokenizer_model_path,
    const std::filesystem::path &pinned_dir,
    const SpSpecialTokens &specials = {});

} // namespace lsxcommon

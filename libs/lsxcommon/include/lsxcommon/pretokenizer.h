// Split patterns follow the GPT-2 (OpenAI) / tiktoken (MIT) reference patterns; the streaming matchers are original implementations.
#pragma once
#include <cstddef>
#include <cstdint>

namespace lsxcommon {

// Strict UTF-8 codepoint decoder, shared with arrow_tokenizer_decode so the
// decoder and the encoder can never disagree on what "valid text" means:
// overlong forms, surrogates and codepoints above U+10FFFF are rejected.
// On any malformed sequence returns kInvalidUtf8 and sets *len = 1.
constexpr uint32_t kInvalidUtf8 = 0xFFFFFFFFu;
uint32_t decode_utf8(const char *p, size_t n, size_t *len);

// Length of the sequence the lead byte @p b starts, or 0 when it cannot start
// one. Shape only — decode_utf8 decides validity, so the overlong / surrogate /
// out-of-range rules stay in one place.
size_t utf8_expected_len(uint8_t b);

// Zero-copy byte span referencing the input text passed to WordStream.
struct WordSpan {
    const char *begin = nullptr;
    size_t length = 0;
};

// Single-pass streaming pre-tokenizer. Reproduces the GPT-2 3-split Sequence:
//   1. \p{N}{1,3} Isolated               (number runs, chunks of <= 3 codepoints)
//   2. [Han|Hiragana|Katakana]+ Isolated (U+4E00-U+9FA5, U+3040-U+309F, U+30A0-U+30FF)
//   3. main 6-alternative regex + Isolated gap words
// next() returns WordSpans pointing into the input buffer - no allocation,
// no copies, valid UTF-8 only. On a malformed UTF-8 sequence next() returns
// false and error() is set to 1.
class WordStream {
public:
    // `three_stage_split` selects the reference Sequence semantics: the digit
    // and CJK runs are isolated FIRST and the main pattern runs on the gaps
    // (kind 0, DeepSeek/Hy/Step). Set false for a checkpoint whose regex is a
    // single combined pattern (tiktoken / Kimi).
    WordStream(const char *text, size_t length, bool three_stage_split = true);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool next_number(WordSpan &word);   // split 1 (<= 3 \p{N} codepoints)
    bool next_cjk(WordSpan &word);      // split 2 (one CJK-run word)
    bool next_main(WordSpan &word);     // split 3 (one alt match or one gap word)

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
    // Cached start of the next stage-1/2 isolated run (digit or CJK). The
    // scan is monotonic, so a long text without digits/CJK is walked once.
    size_t stage_next_ = 0;
    bool stage_valid_ = false;
    bool three_stage_ = true;
};

// Llama-3 / o200k-style pre-tokenizer (Qwen2/3, MiniMax-M3, Llama-3). Same
// streaming contract as WordStream, but a DIFFERENT pattern: no CJK split, and
// the first two alternatives split on case runs, which is why it needs the
// Unicode Lu/Ll/Lt tables. The alternation is the reference one:
//
//   1. [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*
//      [\p{Ll}\p{Lm}\p{Lo}\p{M}]+ (?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   2. [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+
//      [\p{Ll}\p{Lm}\p{Lo}\p{M}]* (?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   3. \p{N}{1,3}
//   4. ' '? [^\s\p{L}\p{N}]+ [\r\n/]*
//   5. \s*[\r\n]+
//   6. \s+(?!\S)
//   7. \s+
//
// Alternation is leftmost-first, so the case-run alternatives win over the
// generic letter run ("getUserName" -> "get", "User", "Name").
class Llama3WordStream {
public:
    Llama3WordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool match(size_t pos, size_t &len) const;
    size_t consume_letter_run(size_t pos) const;
    size_t consume_case_run(size_t pos) const;   // Lu/Lt/Lm/Lo/M* Ll/Lm/Lo/M+
    size_t consume_upper_run(size_t pos) const;  // Lu/Lt/Lm/Lo/M+ Ll/Lm/Lo/M*
    size_t consume_contraction(size_t pos) const;

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
};

// Flint pre-tokenizer (tokenizer_kind 4). A three-split Sequence of the o200k
// case-run pattern over a differently-shaped tail:
//
//   1. \p{N}{1,3} Isolated                    (as in WordStream)
//   2. [Han|Hiragana|Katakana]+ Isolated      (as in WordStream)
//   3. the Llama3WordStream alternatives 1, 2, 5, 6, 7 with Flint's
//      punctuation alternative ' '? [\p{P}\p{S}]+ [\r\n]*
//      (o200k uses ' '? [^\s\p{L}\p{N}]+ [\r\n/]* - different for marks,
//      control characters and a slash before a newline)
//
// Numbers are consumed by split 1, so the pattern's own \p{N}{1,3} alternative
// can never fire here. Same streaming contract as the other two streams.
class FlintWordStream {
public:
    FlintWordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool next_number(WordSpan &word);   // split 1 (<= 3 \p{N} codepoints)
    bool next_cjk(WordSpan &word);      // split 2 (one CJK-run word)
    bool next_main(WordSpan &word);     // split 3 (one case-run match)

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
    size_t stage_next_ = 0;   // cached digit/CJK boundary, see WordStream
    bool stage_valid_ = false;
};

// Hunyuan 3-split pre-tokenizer (tokenizer_kind 13). Hy4-flash. A three-split
// Sequence like Flint's, with a DIFFERENT main pattern:
//
//   1. \p{N}{1,3} Isolated                    (as in WordStream)
//   2. [Han|Hiragana|Katakana]+ Isolated      (as in WordStream)
//   3. [!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~][A-Za-z]+
//    | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//    | ' '?[\p{P}\p{S}]+[\r\n]*
//    | \s*[\r\n]+ | \s+(?!\S) | \s+
//
// There is no contraction alternative: the first alternative swallows
// apostrophe + ASCII letters instead, which is why "don't" splits as
// ["don", "'t"] here but as ["don", "'t"] in Flint too for a different reason.
// The optional prefix of the letter alternative is a bare single codepoint
// (so " hello" is one piece while "  中" keeps the CJK isolation).
class HunyuanWordStream {
public:
    HunyuanWordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    // The main pattern runs on the GAP text (`[pos, gap_end)`) only: the digit
    // and CJK splits have already claimed their runs.
    bool match(size_t pos, const char *gap_end, size_t &len) const;
    bool next_number(WordSpan &word);   // split 1 (<= 3 \p{N} codepoints)
    bool next_cjk(WordSpan &word);      // split 2 (one CJK-run word)
    bool next_main(WordSpan &word);     // split 3

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
    size_t stage_next_ = 0;   // cached digit/CJK boundary, see WordStream
    bool stage_valid_ = false;
};

// Qwen2/3-style single-run pre-tokenizer (tokenizer_kind 7). Qwen3.5/3.6/3.8,
// Qwen3.8-Flash-Next, Ornith. The reference pattern is ONE stage (no digit or
// CJK isolation):
//
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]? [\p{L}\p{M}]+ |
//   \p{N} | ' '? [^\s\p{L}\p{M}\p{N}]+ [\r\n]* |
//   \s*[\r\n]+ | \s+(?!\S) | \s+
//
// Two properties differ from WordStream and matter in practice: a space is
// attached to a following Han/Kana run ("  中" -> [" ", " 中"]), and whitespace
// before a digit is NOT kept whole ("a  1" -> ["a", " ", " ", "1"]).
class QwenWordStream {
public:
    QwenWordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool match(size_t pos, size_t &len) const;

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
};

// GPT-2-style single-run pattern with digit groups of up to three
// (tokenizer_kind 8). GLM-5.3-Flash, phi-4, Granite-Switch. One stage:
//
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]? \p{L}+ |
//   \p{N}{1,3} | ' '? [^\s\p{L}\p{N}]+ [\r\n]* |
//   \s*[\r\n]+ | \s+(?!\S) | \s+
class Gpt2WordStream {
public:
    Gpt2WordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool match(size_t pos, size_t &len) const;

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
};

// Mistral-style single-run case-run pattern (tokenizer_kind 9):
// Mistral-Small-4-119B, Nemotron-3.5. Llama3WordStream without the contraction
// suffix, with ONE digit per number word and `[\r\n/]*` after a punctuation
// run.
class MistralWordStream {
public:
    MistralWordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool match(size_t pos, size_t &len) const;

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
};

// Mistral-Large-4 style case-run pattern (tokenizer_kind 12): identical to
// MistralWordStream except that number runs are grouped 1..3 digits aligned to
// the RIGHT end of the run (tokenizer.json), i.e. the o200k
// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}` alternative:
//   "1234567" -> "1","234","567"   (NOT left-grouped "123","456","7")
//   "1234"    -> "1","234"
class MistralGroupedWordStream {
public:
    MistralGroupedWordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool match(size_t pos, size_t &len) const;

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
};

// Original GPT-2 ByteLevel pattern (tokenizer_kind 10), Granite-4.2:
//
//   's|'t|'re|'ve|'m|'ll|'d | ' '? \p{L}+ | ' '? \p{N}+ |
//   ' '? [^\s\p{L}\p{N}]+ | \s+(?!\S) | \s+
//
// Case-SENSITIVE contractions, unbounded letter/digit runs, a literal space as
// the only prefix, and no CRLF alternative.
class Gpt2OriginalWordStream {
public:
    Gpt2OriginalWordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool match(size_t pos, size_t &len) const;

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
};

// Kimi tiktoken pattern (tokenizer_kind 2). A single combined regex:
//   [\p{Han}]+ | case-run letter alternatives with an optional contraction |
//   \p{N}{1,3} | ' '? [^\s\p{L}\p{N}]+ [\r\n]* | \s*[\r\n]+ |
//   \s+(?!\S) | \s+
// The case-run alternatives are Llama-3's minus the `[\r\n/]*` slash tail;
// the Han alternative is isolated like Flint's, so the letter classes never
// absorb a Han codepoint.
class KimiWordStream {
public:
    KimiWordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool match(size_t pos, size_t &len) const;

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
};

// Beam-1.0 pre-tokenizer (tokenizer_kind 6). A SINGLE-run Qwen2/3-style
// pattern:
//
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]? \p{L}+ | \p{N} |
//   ' '? [^\s\p{L}\p{N}]+ [\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//
// One letter run (no case split, no CJK isolation), ONE digit per number word,
// and no `\p{M}` in the letter/punctuation classes. Same streaming contract as
// the other streams.
class BeamWordStream {
public:
    BeamWordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool match(size_t pos, size_t &len) const;

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
};

// Ling-3.1-flash pre-tokenizer (tokenizer_kind 5). One split over the
// reference pattern
//
//   '(?i:[sdmt]|ll|ve|re) | [^\r\n\p{L}\p{N}]?+ \p{L}+ | \p{N} |
//   ' '? [^\s\p{L}\p{N}]++ [\r\n]* | \s*[\r\n] | \s+(?!\S) | \s+
//
// A SINGLE letter run (no case split, no CJK isolation) and ONE digit per
// number word. Same streaming contract as the other streams.
class LingWordStream {
public:
    LingWordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool match(size_t pos, size_t &len) const;

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
};

// Mellum2 pre-tokenizer (tokenizer_kind 14). The checkpoint's tokenizer.json
// declares a COMPOSITE, not one regex:
//
//   Sequence[ Digits(individual_digits=true), ByteLevel(use_regex=true) ]
//
// so the reference pipeline first cuts every \p{N} codepoint into its own
// chunk and only then runs the original GPT-2 pattern inside each chunk. That
// order is observable and is why " 12" is {" ", "1", "2"} and not {" 1", "2"}:
// byte-level's `' '? \p{N}+` alternative never gets to cross a digit chunk edge.
//
// Streaming contract as the other streams: this class does the chunking, then
// applies the Gpt2OriginalWordStream matcher bounded by the current non-digit
// chunk. A digit is always exactly one span (any Unicode Nd, not ASCII only).
class MellumWordStream {
public:
    MellumWordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    // Match inside [pos, chunk_end): the original GPT-2 alternatives.
    bool match(size_t pos, size_t chunk_end, size_t &len) const;
    // End of the non-digit chunk starting at `pos`, or `end_`.
    const char *chunk_end(size_t pos) const;

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
};

// ZONOS3 SuperBPE pre-tokenizer (tokenizer_kind 16). The checkpoint declares
// one Split regex:
//
//   \p{N}{1,3} | ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)
//
// Unlike the GPT-2 family there is no letter alternative: letters and single
// punctuation characters fall into the gaps between matches and are emitted as
// whole gap spans (the vendor's `_encode_plain` does the same). The BPE ranks
// live at model ids 4..40963 (the bridge adds the offset).
class SuperBpeWordStream {
public:
    SuperBpeWordStream(const char *text, size_t length);

    bool next(WordSpan &word);
    uint32_t error() const { return error_; }

private:
    bool match_at(size_t pos, size_t &len) const;

    const char *const begin_;
    const char *const end_;
    size_t pos_ = 0;
    uint32_t error_ = 0;
};

} // namespace lsxcommon

// Mellum2 pretokenizer (tokenizer_kind 14) — the composite
// `Sequence[Digits(individual_digits=true), ByteLevel(use_regex=true)]`.
//
// Every expectation below was captured from the checkpoint's own tokenizer.json
// (`Tokenizer.from_file(...).pre_tokenizer.pre_tokenize_str`), decoded back to
// UTF-8. They are spans, not BPE tokens: "café" is one span that BPE then splits
// into 'caf' + 'é'.
//
// The composite is NOT "the GPT-2 pattern with \p{N}{1,3}": digit isolation runs
// BEFORE the byte-level regex, so the ' '? prefix of the number alternative can
// never absorb the space before a digit. That is exactly why " 12" is
// {" ", "1", "2"} and not {" 1", "2"}.
#include <catch2/catch_test_macros.hpp>

#include <lsxcommon/pretokenizer.h>
#include <lsxcommon/unicode.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {

// Every span the stream yields, in order, as std::string.
std::vector<std::string> Spans(const std::string &text)
{
    lsxcommon::MellumWordStream ws(text.data(), text.size());
    std::vector<std::string> out;
    lsxcommon::WordSpan w;
    while (ws.next(w)) out.emplace_back(w.begin, w.length);
    return out;
}

std::string Join(const std::vector<std::string> &v)
{
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) s += ", ";
        s += "'" + v[i] + "'";
    }
    return s + "]";
}

} // namespace

TEST_CASE("mellum pretokenizer isolates each digit before the byte-level regex",
          "[mellum][pretokenizer]")
{
    // The space stays its own span: Digit isolation happens first, so the
    // number alternative's optional space prefix never crosses a chunk edge.
    CHECK(Join(Spans(" 12")) == Join({" ", "1", "2"}));
    CHECK(Join(Spans("12")) == Join({"1", "2"}));
    CHECK(Join(Spans("a 1234 b")) == Join({"a", " ", "1", "2", "3", "4", " b"}));
    CHECK(Join(Spans("12 34")) == Join({"1", "2", " ", "3", "4"}));
    CHECK(Join(Spans("v1.2")) == Join({"v", "1", ".", "2"}));
    CHECK(Join(Spans("x=1,234.56")) ==
          Join({"x", "=", "1", ",", "2", "3", "4", ".", "5", "6"}));
    CHECK(Join(Spans("3.14159")) == Join({"3", ".", "1", "4", "1", "5", "9"}));
}

TEST_CASE("mellum pretokenizer keeps the original GPT-2 letter and space rules",
          "[mellum][pretokenizer]")
{
    // ' '? \p{L}+ absorbs ONE leading ASCII space (" naïve" is one span), and
    // contractions are case-SENSITIVE like the original GPT-2 pattern.
    CHECK(Join(Spans("café naïve")) == Join({"café", " naïve"}));
    CHECK(Join(Spans("don't")) == Join({"don", "'t"}));
    CHECK(Join(Spans("Don'T")) == Join({"Don", "'", "T"}));
    CHECK(Join(Spans("a\t\tb")) == Join({"a", "\t", "\t", "b"}));
}

TEST_CASE("mellum pretokenizer whitespace runs use the (?!\\S) backtrack",
          "[mellum][pretokenizer]")
{
    // The original GPT-2 pattern has no \s*[\r\n]+ alternative, so a trailing
    // space run splits before its last character when text follows.
    CHECK(Join(Spans("\n\n\n")) == Join({"\n\n\n"}));
    CHECK(Join(Spans("  \n\nx")) == Join({"  \n", "\n", "x"}));
}

TEST_CASE("mellum pretokenizer treats any Unicode Nd as a digit",
          "[mellum][pretokenizer]")
{
    // Fullwidth digits are Nd: each is isolated, and none is ASCII.
    CHECK(Join(Spans("１２３")) == Join({"１", "２", "３"}));
    CHECK(lsxcommon::unicode::is_number(0xFF11));
    CHECK_FALSE(lsxcommon::unicode::is_number('1') == false);
}

TEST_CASE("mellum pretokenizer reports malformed UTF-8 instead of splitting it",
          "[mellum][pretokenizer]")
{
    const std::string bad("\xff", 1);
    lsxcommon::MellumWordStream ws(bad.data(), bad.size());
    lsxcommon::WordSpan w;
    CHECK_FALSE(ws.next(w));
    CHECK(ws.error() != 0);

    lsxcommon::MellumWordStream ok("hello", 5);
    while (ok.next(w)) {
    }
    CHECK(ok.error() == 0);
}

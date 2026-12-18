#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace taskmosaic::advisory {

/// Case-folds ASCII and Cyrillic, collapses whitespace runs to one space and
/// trims. Punctuation survives, because a phrase match that ignores it would
/// fire inside a word. @p fold_yo additionally folds Cyrillic U+0451 to
/// U+0435; it is off by default so a config that distinguishes the two keeps
/// working.
std::string NormalizeUtf8(std::string_view in, bool fold_yo = false);

/// True when byte @p c can start or continue a word in normalised text. ASCII
/// only: the multi-byte case is decided by IsWordAt, which decodes.
bool IsWordByte(unsigned char c);

/// True when the character starting at @p pos is a letter or digit. Used for
/// the boundaries of a phrase match, so a declared phrase cannot fire inside a
/// longer word that merely contains it as a prefix or suffix.
bool IsWordAt(std::string_view text, std::size_t pos);

/// First occurrence of @p phrase in @p haystack that is bounded by non-word
/// characters (or by the ends of the string), at or after @p from. Returns the
/// **byte** offset into @p haystack (so a caller can slice the same string), or
/// std::string_view::npos when there is none.
std::size_t FindPhrase(std::string_view haystack, std::string_view phrase,
                       std::size_t from = 0);

/// Number of non-overlapping bounded occurrences of @p phrase.
std::size_t CountPhrase(std::string_view haystack, std::string_view phrase);

}  // namespace taskmosaic::advisory

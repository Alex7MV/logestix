#pragma once

// Mellum2 native ChatML + tool codec (Model Ingestion Protocol step 4b).
//
// Verified against the checkpoint's chat_template.jinja and tokenizer.json, not
// guessed:
//
//   <|im_start|>{role}\n{content}<|im_end|>\n
//   <|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}<|im_end|>\n
//   <|im_start|>user\n<tool_response>\n{result}\n</tool_response><|im_end|>\n
//
// with the tool section injected into the SYSTEM turn as
//   "# Tools\n\nYou may call one or more functions…\n<tools>\n{json}\n</tools>\n…"
// and calls rendered as <tool_call>\n{"name": …, "arguments": …}\n</tool_call>.
//
// Control markers are injected as their OWN vocabulary ids: `arrow_tokenizer_
// encode` is pure BPE and never resolves added_tokens, so encoding "<|im_start|>"
// as text would emit a different id sequence than the reference tokenizer. The
// markers 27/28 are `special:true`; `<think>`, `<tool_call>` and
// `<tool_response>` are plain added tokens; `<tools>` is NOT an added token and
// stays ordinary text.
#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/tokenizer.h"

namespace lsxcommon {
namespace mellum {

// The checkpoint's own ids (tokenizer.json added_tokens).
namespace frozen_ids {
inline constexpr int32_t kImStart = 27;      // <|im_start|>  special
inline constexpr int32_t kImEnd = 28;        // <|im_end|>    special
inline constexpr int32_t kEndOfText = 0;     // <|endoftext|> special
inline constexpr int32_t kThinkBegin = 23;   // <think>       plain
inline constexpr int32_t kThinkEnd = 24;     // </think>      plain
inline constexpr int32_t kToolCallBegin = 29;
inline constexpr int32_t kToolCallEnd = 30;
inline constexpr int32_t kToolResponseBegin = 31;
inline constexpr int32_t kToolResponseEnd = 32;
} // namespace frozen_ids

namespace frozen_text_ids {
inline constexpr int32_t kSystem = 21;     // <system>
inline constexpr int32_t kUser = 25;       // <user>
inline constexpr int32_t kAssistant = 1;   // <assistant>
} // namespace frozen_text_ids

// Renders `conv` into `out_ids` with the checkpoint's template. When
// `enable_thinking` is false the frame appends the empty think block the
// template's `add_generation_prompt` branch emits. Returns false when the
// tokenizer cannot resolve a control marker (a broken artifact, never a silent
// BPE fallback).
bool RenderMellumConversation(const ArrowTokenizerDb &tok,
                              const ChatConversation &conv,
                              bool enable_thinking,
                              std::vector<int32_t> &out_ids);

// Parses generated tokens into tool calls. The `<tool_call>` markers are plain
// added tokens, so they survive `arrow_tokenizer_decode`; the text is scanned
// for them and for a bare `{"name":…,"arguments":…}` object.
std::vector<ToolCall> ParseMellumToolCalls(const ArrowTokenizerDb &tok,
                                           const std::vector<int32_t> &gen);

} // namespace mellum
} // namespace lsxcommon

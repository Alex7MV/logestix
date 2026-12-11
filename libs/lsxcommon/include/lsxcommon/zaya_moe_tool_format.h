#pragma once

// Native ZAYA chat/tool codec (Model Ingestion Protocol stage 4b), derived from
// the checkpoint's own chat_template.jinja:
//
//   <bos><|im_start|>system\nS[tools]<|im_end|>\n<|im_start|>user\nU<|im_end|>\n
//   <|im_start|>assistant\n<think></think>\n\nA<|im_end|>\n
//   <|im_start|>assistant\n<think>\nreasoning\n</think>\n\nanswer\n\n
//     <zyphra_tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>...
//
// The generation prompt is the template's `hybrid` form (an opened `<think>`,
// no trailing newline) unless thinking is disabled, which closes the block so
// the answer follows directly.
//
// Host-only: no device code includes this header.

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/tokenizer.h"

namespace lsxcommon {
namespace zaya {

struct ZayaRenderOptions {
    // `true` renders the checkpoint's default `hybrid` generation prompt.
    bool enable_thinking = true;
    // Keep a closed thinking block verbatim instead of dropping it for turns
    // that precede the last user message.
    bool preserve_thinking = true;
    bool add_generation_prompt = true;
};

// Renders the template's text (no tokenization). `tools_json` is an optional
// OpenAI-shaped tools array; empty means "use conv.tools". Exposed so the
// framing test can compare byte-for-byte with the checkpoint's Jinja output.
bool RenderZayaConversation(const ChatConversation &conv,
                            const std::string &tools_json,
                            const ZayaRenderOptions &opts, std::string &out);

// Renders to token ids: every control marker that the tokenizer carries as an
// added token is emitted as its own vocab id, free text goes through the
// tokenizer's BPE. Returns false when a required marker is missing.
bool RenderZayaConversationIds(const ArrowTokenizerDb &tok,
                               const ChatConversation &conv,
                               const std::string &tools_json,
                               const ZayaRenderOptions &opts,
                               std::vector<int32_t> &out_ids);

// True when the tokenizer carries the markers the codec needs.
bool ZayaChatSentinelsPresent(const ArrowTokenizerDb &tok);

// Parses `<zyphra_tool_call>` blocks out of decoded generation text. Parameter
// text is kept verbatim as a JSON string, which is what makes the parsed call
// re-render to the same wire (the format itself carries no types).
bool ParseZayaToolCallText(const std::string &text,
                           std::vector<ToolCall> &out_calls);

bool ParseZayaToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls);

} // namespace zaya
} // namespace lsxcommon

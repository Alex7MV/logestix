#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/tokenizer.h"

namespace lsxcommon {
namespace nanbeige {

struct RenderPolicy {
    // The checkpoint's template enables thinking by default; the gates and the
    // served prompt close it (fast non-thinking mode).
    bool enable_thinking = false;
    // Template default: keep the reasoning trace of earlier assistant turns.
    bool preserve_thinking = true;
};

// Renders the checkpoint's ChatML template (system/tools preamble, assistant
// reasoning split, XML tool calls, tool-response runs, generation prompt).
bool RenderConversation(const ChatConversation &conv, std::string &out,
                        const RenderPolicy &policy = {});

// Splits @p text on the seven added markers, injects each as its own vocab id,
// and encodes the free-text runs through the SentencePiece BPE encoder.
bool AppendChatIds(const ArrowTokenizerDb &tok, const std::string &text,
                   std::vector<int32_t> &out_ids);

// Decodes the generated ids and parses XML tool calls (shared Qwen XML parser)
// with the generic Hermes / bare-JSON fallbacks.
bool ParseToolCalls(const ArrowTokenizerDb &tok,
                    const std::vector<int32_t> &gen_tokens,
                    std::vector<ToolCall> &out_calls);

} // namespace nanbeige
} // namespace lsxcommon

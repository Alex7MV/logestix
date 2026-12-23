#pragma once

#include <string>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/tokenizer.h"

namespace lsxcommon::zonos {

bool BuildZonosPromptIds(const ArrowTokenizerDb &tok, std::string_view raw,
                         std::vector<int32_t> &out_ids);

bool BuildZonosConversationIds(const ArrowTokenizerDb &tok,
                               const ChatConversation &conv,
                               std::vector<int32_t> &out_ids);

bool ParseZonosToolCalls(const ArrowTokenizerDb &tok,
                         const std::vector<int32_t> &gen_tokens,
                         std::vector<ToolCall> &out_calls);

} // namespace lsxcommon::zonos

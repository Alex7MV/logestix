#pragma once

// Nibbling native conversation + tool-call codec (host-only).
//
// Grammar transcribed from baselabs/nibbling's own chat_template.jinja, which
// is NOT Inkling-2-Small's template. The differences that matter:
//   * tool declarations are compact JSON with every object key sorted;
//   * a tool call's header carries the function name:
//     <|message_model|>NAME<|content_invoke_tool_json|>{...}<|end_message|>
//   * a nameless tool result resolves its header name from the latest earlier
//     call with the same tool_call_id;
//   * tool_choice none/required/named and parallel_tool_calls=false append an
//     instruction to the first system message (or the effort block);
//   * JSON floats follow Jinja's spelling: 1e-05 -> 0.00001, 1e-6 has no
//     leading zero, declarations keep a positive exponent's '+'.
//
// Markers are added tokens with special:true, so control segments are injected
// as vocabulary ids and only free text is BPE-encoded.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/inkling_moe_tool_format.h"
#include "lsxcommon/tokenizer.h"

namespace lsxcommon {

bool RenderNibblingConversation(const ChatConversation &conv,
                                std::vector<InklingSegment> &out);

std::string NibblingSegmentsText(const std::vector<InklingSegment> &segs);

bool AppendNibblingIds(const ArrowTokenizerDb &tok,
                       const std::vector<InklingSegment> &segs,
                       std::vector<int32_t> &out_ids);

std::size_t ParseNibblingToolCalls(std::string_view text,
                                   std::vector<ToolCall> &out_calls);

int32_t NibblingMarkerId(const ArrowTokenizerDb &tok,
                         std::string_view spelling);

}  // namespace lsxcommon
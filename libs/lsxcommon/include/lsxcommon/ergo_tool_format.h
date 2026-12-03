#pragma once

#include <string>
#include <vector>

#include "lsxcommon/chat_conversation.h"
#include "lsxcommon/tokenizer.h"

namespace lsxcommon::ergo {

// Amazon-FMR/Ergo conversation + tool codec, byte-identical to the checkpoint's
// chat_template.jinja:
//
//   turn      := Label "<ctrl0>" body "<ctrl100>"        (turns joined by "\n")
//   labels    := system|developer -> "System", user -> "User",
//                assistant -> "Assistant", tool|function -> "CodeExecutor"
//   assistant := "<ctrl1>" reasoning "<ctrl2>" content { tool_call }*
//   tool_call := "<ctrl3>" {"name":<json>,"arguments":<json>} "<ctrl4>"
//   tool defs := appended to the FIRST System turn as
//                "\nThe tool definition is:\n\n```json\n<defs>\n```"
//   default system prompt when no system message is supplied
//   generation prompt := "\nAssistant<ctrl0><ctrl1>"
//
// Every marker is an `added_token` with `special: true`, so it never survives
// `arrow_tokenizer_decode`: the ids are injected as ids (`ctrlN`), and the tool
// parser scans TOKEN IDS for <ctrl3>/<ctrl4> and decodes only the JSON span.
bool RenderErgoConversation(const ArrowTokenizerDb &tok,
                            const ChatConversation &conv,
                            std::vector<int32_t> &out_ids);

// Parses `<ctrl3>`-delimited `{"name":…,"arguments":…}` calls out of the
// generated token ids; falls back to the shared text parsers.
bool ParseErgoToolCalls(const ArrowTokenizerDb &tok,
                        const std::vector<int32_t> &gen_tokens,
                        std::vector<ToolCall> &out_calls);

// True when every control marker the renderer needs resolves in this
// vocabulary (a foreign tokenizer must fall back, not emit raw text).
bool ErgoChatMarkersPresent(const ArrowTokenizerDb &tok);

// The rendered text WITHOUT tokenization (tests + diagnostics).
std::string RenderErgoToolCallText(const ToolCall &call);
std::vector<ToolCall> ParseErgoToolCallText(const std::string &text);

} // namespace lsxcommon::ergo

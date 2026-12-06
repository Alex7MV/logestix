#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "lsxcommon/tokenizer.h"

namespace lsxcommon {
namespace prompt {

// Ordered chat-template sentinel descriptor for one model family.
//
// OWNERSHIP: each framed model owns its descriptor next to its model code
// (GlmV5Model -> glm::kFraming, GemmaBaseModel -> gemma::kFraming) and
// exposes it through IModel::BuildPromptInputIds. There is deliberately no
// central model_type -> framing registry: a new model cannot silently miss a
// framing entry, and BOS policy cannot leak across families.
//
// Sentinels are resolved via arrow_tokenizer_lookup at encode time; when any
// sentinel is missing from the tokenizer vocab the framing falls back to the
// raw BPE encode.
struct FramingDescriptor {
    std::string_view leading[16];
    std::string_view trailing[16];
    std::size_t leading_count = 0;
    std::size_t trailing_count = 0;
    // Model-dependent BOS policy (HF chat templates that start with
    // {{ bos_token }}): when true, the encoder's auto-prepended bos_id is
    // relocated out of the framed body to position 0. Models without a BOS
    // token keep false; their framed output then contains no BOS at all.
    bool leading_bos = false;
};

// Raw BPE encode path (the fallback for unframed models). The tokenizer
// auto-prepends bos_id when it defines one. Returns false on blank prompt or
// encoder failure.
bool EncodeRawPrompt(const ArrowTokenizerDb &tok, std::string_view raw_prompt,
                     std::vector<int32_t> &out_ids);

// Apply a model-owned framing descriptor:
//   [bos?][leading sentinels][encoded prompt][trailing sentinels]
// Falls back to EncodeRawPrompt when any sentinel is unresolvable.
bool ApplyFraming(const FramingDescriptor &frame, const ArrowTokenizerDb &tok,
                  std::string_view raw_prompt, std::vector<int32_t> &out_ids);

} // namespace prompt

namespace glm {

// GLM-5.2 chat framing, owned by GlmV5Model:
//   [gMASK]<sop><|user|>{prompt}<|assistant|><think></think>
extern const prompt::FramingDescriptor kFraming;
bool BuildPromptInputIds(const ArrowTokenizerDb &tok,
                         std::string_view raw_prompt,
                         std::vector<int32_t> &out_ids);

} // namespace glm

namespace gemma {

// Gemma-4 canonical chat framing, owned by GemmaBaseModel (BOS-led):
//   <bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>
// The trailing EMPTY thinking channel is part of the 12B/26B/31B template
// (enable_thinking=false). medgemma-2's template does not emit it — see
// kFramingE4B — so the framing is per checkpoint, not per family.
extern const prompt::FramingDescriptor kFraming;
bool BuildPromptInputIds(const ArrowTokenizerDb &tok,
                         std::string_view raw_prompt,
                         std::vector<int32_t> &out_ids);

// medgemma-2 (Gemma-4 "E4B"): the same turn frame WITHOUT the default thinking
// channel:
//   <bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n
// Measured difference, not cosmetic: with the channel the checkpoint answers
// "The capital of France.\nFrance.\nIdentify" instead of "... is **Paris**.".
extern const prompt::FramingDescriptor kFramingE4B;

// Apply an EXPLICIT descriptor. The dense Gemma-4 body is shared by several
// checkpoints whose generation prompts differ, so each class carries the
// descriptor it was built with instead of a family-wide constant.
bool BuildPromptInputIdsWith(const prompt::FramingDescriptor &desc,
                             const ArrowTokenizerDb &tok,
                             std::string_view raw_prompt,
                             std::vector<int32_t> &out_ids);

} // namespace gemma

} // namespace lsxcommon

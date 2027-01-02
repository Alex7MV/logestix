#!/usr/bin/env python3
"""CODESelfCheck reference capture (separate from SelfCheck and FSISelfCheck).

Captures the CODE (compiler syntactic strictness) golden answers from an
original safetensors model with HF transformers. The logestix side only verifies
the converted model against the committed golden
(libs/lsxcommon/src/code_selfcheck.cpp). Run the self-test with no model present
to validate the prompt set and the extraction mirror.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "code_prompts.json")

# Per-model capture overrides keyed by model type. Absent -> generic defaults.
OVERRIDES = {
    # gemma-4-12B-it (`gemma4_unified` wrapper): the whole 24 GB BF16 tree fits
    # the 32 GB card, so the oracle loads the checkpoint itself rather than a
    # text-tower subset. AutoModelForCausalLM has no mapping for
    # Gemma4UnifiedForConditionalGeneration, hence the dedicated loader.
    "gemma-4-12b-it": {"loader": "gemma4_unified", "device_map": "auto"},
    # medgemma-2-E4B-it (`gemma4` conditional generation): the 8B bf16 tree fits
    # the card. Its generation prompt DIFFERS from the rest of the family — no
    # default `<|channel>thought\n<channel|>` — and the engine serves that
    # render (gemma::kFramingE4B), so the oracle pins it and verifies it against
    # the checkpoint's own template before any golden is written.
    "medgemma-2-e4b-it": {"loader": "medgemma2", "device_map": "auto"},

    # medgemma-2-26B-A4B-it: the MoE member of the same line. Same wrapper
    # and same loader (AutoModelForImageTextToText), but its generation prompt
    # is the FAMILY one — its chat_template.jinja is byte-identical to
    # gemma-4-26B-A4B-it's, so the empty thinking channel IS part of the frame
    # the engine serves (gemma::kFraming), unlike the E4B above. The 49.8 GiB
    # bf16 tree does not fit the 32 GB card, so accelerate offloads to host.
    "medgemma-2-26b-a4b-it": {"loader": "medgemma2", "device_map": "auto"},

    # Muse-Glimmer-30B: text-tower-only CPU oracle (the 59.5 GB BF16 multimodal
    # tree does not fit the card); reasoning model, ignore_eos for the answer.
    "muse-glimmer-30b": {"loader": "muse_text", "ignore_eos": True},
    # Muse-Glimmer-1.5-30B: text-tower-only CPU oracle, revised template
    # (reasoning_effort: low, no date line), ATEM answer channel.
    "muse-glimmer-1.5-30b": {
        "loader": "muse_text", "ignore_eos": True,
        "template_kwargs": {"reasoning_effort": "low", "current_date": None},
    },

    # nemotron-3.5-lightning-30b-a3b: the engine's frame for this checkpoint
    # opens `<|im_start|>assistant\n<think>\n` (chat_template.jinja defaults
    # enable_thinking=True and NemotronModelBase::RenderNemotronConversation
    # hardcodes it). The tool default (False) renders `<think></think>` - a
    # different prompt - and would capture a frame the served model never sees.
    # Pinned by tests/test_nemotron_moe_model.cpp "FSI-capture frame equals the
    # served frame".
    "nemotron-3.5-lightning-30b-a3b": {"enable_thinking": True},
    # Nemotron-Labs-Cascade-3-30B-A3B: native NemotronH, BF16, CPU+GPU
    # offload; see tools/fsi_capture.py for the tokenizer/framing differences.
    "nemotron-labs-cascade-3-30b-a3b": {
        "trust_remote_code": False,
        "enable_thinking": True,
        "dtype": "bfloat16",
        "device_map": "auto",
        # Keep enough VRAM headroom for the routed experts the accelerate
        # hook streams in during decode (the 63 GB tree does not fit).
        "max_memory": {0: "26GiB", "cpu": "600GiB"},
        "unrunnable": "63 GB BF16 source needs accelerate CPU offload and the host has no mamba/causal-conv fast path; a single 2048-token source case did not complete in 32 min, so source capture is not practical on this host",
        "add_special_tokens": True,
    },

    # Hy-Memory-30B-A3B publishes the per-expert layout (mlp.experts.E.gate_proj
    # etc.) plus a vestigial `moe_intermediate_size`; tools/hy_v3_oracle.py
    # assembles the fused tensors the installed HYV3ForCausalLM expects. The
    # 60 GB bf16 tree runs on CPU (the card cannot hold it); no accelerate
    # device map, so no meta-device offload path.
    "hy-memory-30b-a3b": {"loader": "hy_v3"},
    # Hy-SimulMT-30B-A3B is the same hy_v3 text backbone (the audio tower
    # is skipped by the oracle); text-only capture, CPU for the 60 GB tree.
    "hy-simulmt-30b-a3b": {"loader": "hy_v3"},
    # Mistral-Small-4-119B ships the Mistral "consolidated" layout: params.json
    # (no config.json, no model_type) plus consolidated-*.safetensors with
    # NVFP4-packed MoE experts. transformers cannot construct it, so the golden
    # is template-derived and NO golden is committed (declared debt in
    # test_model_suite_guard). To capture it for real, pass one of: an HF-format
    # bf16 export of the same model (no change needed here - the auto loader
    # handles it), or the vendor stack (mistral-inference + mistral_common),
    # which replaces the template-only capture with a `loader: "mistral"` branch
    # on the qwen4_exp/qwen3_5 pattern and drops this override.
    "mistral-small-4-119b": {
        "unrunnable": "consolidated layout (params.json, no config.json) + "
                      "NVFP4-packed experts",
        # Frame exactly as the engine does (RenderText: BOS + [INST]...[/INST],
        # no vendor system turn). The checkpoint's default system prompt tells
        # the model to deflect every data-shaped request to "use tools", which
        # suppresses all three answer gates regardless of the weights.
        "chat_template": "{%- for m in messages %}{%- if m.role == 'user' %}{{ bos_token }}[INST] {{ m.content }} [/INST]{%- endif %}{%- endfor %}",
    },
    # ornith-1.5-35b-a3b is served with a leading system turn (its model
    # class injects one when the caller omits it); without it the safety
    # alignment refuses the FSI-02 financial prompt. Thinking stays off so
    # the answer is the short direct continuation.
    "ornith-1.5-35b-a3b": {"system": "You are a helpful assistant."},
    # granite-4.2 is a reasoning model; low-effort thinking is the reliable
    # mode for short exact-token answers. Its chat template lives in
    # chat_template.jinja (not tokenizer_config).
    "granite-switch-4.1-30b": {"loader": "granite_switch"},
    # Same composed architecture as its 30B sibling and the same CPU-BF16
    # oracle (transformers has no GraniteSwitchForCausalLM; the class ships
    # in the granite-switch package). Base adapter: the gates compare the
    # checkpoint's own continuation, not an adaptation.
    "granite-switch-4.1-8b": {"loader": "granite_switch"},
    "granite-4.2-30b": {"enable_thinking": True, "low_effort": True},
    # qwen3.8-flash-next is an experimental "qwen4_exp" arch (same patches as
    # the FSI capture): layer-type allowlist + KV-cache mapping + PLE shards.
    "qwen3.8-flash-next": {"loader": "qwen4_exp"},
    # qwen4-35b-a3b: qwen4_moe member; tools/qwen4_oracle registers the config
    # class and fuses the 128 PLE shards (see its module docstring).
    "qwen4-35b-a3b": {"loader": "qwen4_moe",
                      "tokenizer_subdir": "tokenizer-compat",
                      "trust_remote_code": False,
                      # The extraction gates are captured with thinking closed,
                      # the state in which this checkpoint answers them
                      # directly (see the FSI row's note).
                      "template_kwargs": {"enable_thinking": False,
                                          "reasoning_effort": "off"},
                      "enable_thinking": False},
    # qwen3.8-27b is a Qwen3_5 VLM checkpoint; the text language model is
    # loaded directly (loader remaps the model.language_model prefix) and
    # sharded GPU+CPU because 27B bf16 does not fit 32 GiB VRAM.
    "qwen3.8-27b": {"loader": "qwen3_5", "device_map": "auto"},
    # qwen3.5-9b is a Qwen3_5 VLM checkpoint; bf16 fits in 32 GiB so the
    # accelerate device map keeps every layer on the GPU.
    "qwen3.5-9b": {"loader": "qwen3_5", "device_map": "auto"},
    # DeepSeek-V4-Pro-0813 ships no HF chat template; frame with its own
    # encoding/encoding_dsv4.py in chat mode. Template-only: the TP-4 FP8
    # source runner cannot execute on one 32 GB card.
    "deepseek-v4-pro-0813": {
        "framing": "deepseek_v4", "thinking_mode": "chat",
        "unrunnable": "TP-4 FP8 reference (inference/generate.py, MP=4) over an 892.7 GB checkpoint; this 32 GB card cannot execute it",
    },
    # DeepSeek-V4.1-Flash and its 1017 update: framed with the release's
    # encoding/encoding.py in thinking mode (reproduces the committed
    # v4.1-flash golden exactly); the 552B reference targets 2x80 GB.
    "deepseek-v4.1-flash": {
        "framing": "deepseek_v41", "thinking_mode": "thinking",
        "unrunnable": "552B FP8/FP4 tilelang tensor-parallel reference (2x80 GB target) over a 500 GB checkpoint; this 32 GB card cannot execute it",
    },
    "deepseek-v4.1-flash-1017": {
        "framing": "deepseek_v41", "thinking_mode": "thinking",
        "unrunnable": "552B FP8/FP4 tilelang tensor-parallel reference (2x80 GB target) over a 500 GB checkpoint; this 32 GB card cannot execute it",
    },
    "deepseek-v4.1-flash-1214": {
        "framing": "deepseek_v41", "thinking_mode": "thinking",
        "unrunnable": "552B FP8/FP4 tilelang tensor-parallel reference (2x80 GB target) over a 500 GB checkpoint; this 32 GB card cannot execute it",
    },
}

# Ergo's chat template DEFAULT is the frame the engine serves: the generation
# prompt ends at <ctrl1> (reasoning block open). GENERIC enable_thinking=False
# would append <ctrl2> (id 9), capturing a prompt the engine never sends.
OVERRIDES["ergo-1.0"] = {
    "enable_thinking": None,
    "unrunnable": "1.1 T-A55B MXFP4 source (584 GiB): reference implementation "
                  "is transformers main only, and one decoded token streams "
                  "17.9 GB of routed experts, so no local source run exists",
}

# MiniMax-M3 (428B / 796 GB BF16, 60-layer MSA + MoE): the source model does
# not fit this card and no quantized reference is published, so the golden is
# the prompt's Expected Template (template-only mode) framed with the
# checkpoint's own chat template and thinking disabled (the engine's own
# generation prefix). Recorded deviation, not a silent one.
# Zyphra/ZAYA1.5-8B-Diffusion: the AR text backbone of a hybrid AR+diffusion
# checkpoint. transformers 5.15 ships the native `zaya` pipeline, so the source
# runs here (no remote code). Two framing facts measured on the checkpoint:
#   * the template spells `<bos>` LITERALLY and the tokenizer's post-processor
#     also prepends BOS, so a default encode yields [2, 2, ...]. The engine's
#     frame emits exactly one `<bos>` added token (its tokenizer bridge has
#     bos_id=-1), so the capture encodes with add_special_tokens=False.
#   * `enable_thinking=False` closes the thinking block
#     (`<|im_start|>assistant\n<think></think>\n\n`), which is the direct-answer
#     mode the parity gates read a single line from.
OVERRIDES["zaya1.5-8b-diffusion"] = {
    "trust_remote_code": False,
    "enable_thinking": False,
    "add_special_tokens": False,
}

OVERRIDES["minimax-m3"] = {
    "template_kwargs": {"thinking_mode": "disabled"},
    "unrunnable": "428B/796 GB BF16 checkpoint: no 32 GB-card execution path "
                  "(vendor stack is TP-8 over the full BF16 tree)",
}
# MiniMax-M3.1-Flash (428B, pre-quantized MXFP8 dense + NVFP4 experts): the
# source is not runnable on one 32 GB card (no published single-GPU runner and
# the quantization kernel stack is QAT/vendor-side), so the golden is the
# prompt's Expected Template (template-only mode) framed with the checkpoint's
# own chat template. The M3.1 template has NO thinking_mode switch: thinking is
# fixed to adaptive and the generation prompt carries no think-END prefix.
OVERRIDES["minimax-m3.1-flash"] = {
    "template_kwargs": {},
    "unrunnable": "428B pre-quantized (MXFP8 dense + ModelOpt NVFP4 experts) "
                  "checkpoint: no 32 GB-card execution path (vendor stack is "
                  "multi-GPU), so the parity oracle is the prompt template",
}
# GigaChat3.5-432B-A28B-Reasoning (416 GB FP8-block-128 source, ~432B params):
# the reference is the vendor's multi-GPU FP8 stack (`quantization_config.fp8`,
# custom `GigaChat35ForCausalLM`); there is no single-GPU path and the BF16
# body (864 GB) exceeds host RAM, so the golden is the prompt's Expected
# Template (template-only mode) framed with the checkpoint's own
# chat_template.jinja. The template spells `<s>` literally, so the ids are
# encoded with add_special_tokens=False — exactly one BOS, like the engine's
# chatml-v5 framing. Recorded deviation, not a silent one.
OVERRIDES["gigachat3.5-432b-a28b-reasoning"] = {
    "add_special_tokens": False,
    "unrunnable": "432B FP8-block-128 vendor stack (multi-GPU reference); no "
                  "single-GPU path and the BF16 body (864 GB) exceeds host RAM",
}

# GigaChat4-37B-A4B (FP8 block-128 source): the operator chose the
# template-derived golden (2026-11-26) with a separate short source-oracle probe
# recorded in the model report, because executing the FP8 source means a
# host-side dequant to BF16 (74 GB) over the 39 GB checkpoint. The template
# spells `<s>` literally, so the ids are encoded with add_special_tokens=False —
# exactly one BOS, like the engine's chatml-v5 framing.
OVERRIDES["gigachat4-37b-a4b"] = {
    "add_special_tokens": False,
    # Instant mode, which the checkpoint's template selects with `reasoning=False`
    # (it then ends the generation prompt with `<think></think>\n\n`). The
    # reasoning default leaves the think block open, the model narrates a long
    # chain in plain text, and the `<\think>` marker that closes it is a SPECIAL
    # token that `arrow_tokenizer_decode` drops — so the gate's `</think>` cut
    # never fires and the answer extractor latches onto the first capitalised
    # token of the prose (measured 2026-11-26: DET extracted `DET` from the
    # quoted context while the model's own last line was the right answer).
    "template_kwargs": {"reasoning": False},
    "unrunnable": "template-derived by operator decision (2026-11-26): the FP8 "
                  "source needs a host-side dequant to BF16 (74 GB) to execute; "
                  "the short oracle probe is recorded in the model report",
}


# Ling-3.3-flash (Bailing V3 unified VL chat template): the 528 GB FP8 source
# has no 32 GiB-card execution path (FLA KDA kernels + 528 GB weights), so the
# golden is the prompt template framed by the checkpoint's own tokenizer and
# chat_template.jinja. The engine serves the template's DEFAULT thinking frame
# (enable_thinking=true -> "detailed thinking on", open <think>), and the
# template spells its added tokens as text, so ids are encoded with
# add_special_tokens=False (the checkpoint prepends no BOS).
OVERRIDES["ling-3.3-flash"] = {
    "enable_thinking": True,
    "add_special_tokens": False,
    # TOOL-TEST-03 asks for current weather without a unit system; the model
    # added the optional units=metric, which the exact-argument contract
    # rejects. The example is part of the prompt, not the expected answer
    # (same remedy as the GLM-5.4 / Nibbling rows).
    "tool_system": "You are a helpful assistant. Use the provided tools when "
                   "needed. Example: for current weather in Paris, call "
                   "get_current_weather with only city=Paris. Do not add "
                   "optional arguments such as units unless the user asks "
                   "for them.",
    "unrunnable": "528 GB FP8 BailingMoeV3.3 source with GPU-only FLA KDA "
                  "kernels cannot be executed on this 32 GiB card; "
                  "template-derived golden, extraction and budgets measured "
                  "from the converted engine",
}

def _apply_template_kwargs(template_kwargs, opts):
    """Per-model extra chat-template variables (e.g. MiniMax's thinking_mode)."""
    extra = opts.get("template_kwargs") or {}
    for k, v in extra.items():
        template_kwargs[k] = v
    return template_kwargs
# GigaChat3.5-Omni-432B-A28B: the TEXT TOWER of the omni-modal checkpoint. Same
# constraint as its reasoning sibling (the vendor's multi-GPU FP8 stack, no
# single-GPU path, an 864 GB BF16 body), so the golden is the prompt's Expected
# Template framed with this checkpoint's own chat_template.jinja. The template
# spells `<s>` literally, so the ids are encoded with add_special_tokens=False —
# exactly one BOS, like the engine's chatml-v5 framing. Recorded deviation, not a
# silent one. Only the text tower is ingested: the vision/audio towers are
# counted as ballast, which is why the golden exercises text tool calls only.
OVERRIDES["gigachat3.5-432b-a28b-omni"] = {
    "add_special_tokens": False,
    "unrunnable": "432B FP8-block-128 vendor stack (multi-GPU reference); no "
                  "single-GPU path and the BF16 body (864 GB) exceeds host RAM",
}

# Feynman-0-Flash: GLM-5.3-Flash sibling whose glm5_next class is not in
# transformers 5.15.1; template-derived from the checkpoint's own tokenizer +
# chat_template.jinja (GLM-5.3-Flash precedent).
# GLM-5.4 (Loop Transformer): 754B MXFP8 source, 78 physical layers with a
# 26+2x28+24 loop. No single-GPU source execution path exists on the 32 GB
# RTX 5090 (the reference needs the MXFP8 stack and >900 GB of weights), so the
# golden is the prompt template rendered by the checkpoint's own tokenizer and
# chat_template.jinja, exactly like the GLM-5.3-Flash precedent.
OVERRIDES["glm-5.4"] = {
    "ignore_eos": True,
    # Bounded replay budget: see the FSI override comment. The prompt set's
    # 512-token ceiling is not a requirement to spend it.
    "golden_max_new_tokens": 128,
    "unrunnable": "754B MXFP8 Loop Transformer: the reference needs the "
                  "multi-GPU MXFP8 stack and >900 GB of weights, so there is "
                  "no 32 GB-card source run",
}

OVERRIDES["feynman-0-flash"] = {
    "ignore_eos": True,
    "unrunnable": "glm5_next is not registered in transformers 5.15.1; the "
                  "root BF16 weights are the merged LoRA and cannot be "
                  "executed by the installed stack",
}

# Nanbeige4.3-3B: ChatML template supplies its own <|im_start|>; encode the
# rendered text with add_special_tokens=False and run the CPU BF16 oracle.
OVERRIDES["nanbeige4.3-3b"] = {
    "enable_thinking": False,
    "add_special_tokens": False,
    "torch_dtype": "bfloat16",
    "device": "cpu",
}
# Neutrino-2: the engine's codec renders the template default (thinking on,
# effort 0.45, no suppress-thinking tail); omit enable_thinking so the capture
# frames exactly the ids the engine replays.
OVERRIDES["neutrino-2"] = {"enable_thinking": None}

GENERIC = {"trust_remote_code": True, "max_new_tokens": 512,
           "device": None, "dtype": None, "enable_thinking": False,
           "device_map": None, "loader": None, "system": None,
           "add_special_tokens": True,
           "chat_template": None}

_QWEN4_NGRAM_ROWS = 2500012  # rows per PLE n-gram shard (128 shards)


def _load_qwen4_exp(model_path):
    """Load an experimental qwen4_exp checkpoint with the installed
    transformers (config allowlist + cache mapping patched, PLE shards fused)."""
    import glob

    import torch
    from safetensors.torch import load_file
    import transformers.configuration_utils as cu
    from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig
    from transformers import cache_utils as cu_cache

    cu.ALLOWED_ATTN_LAYER_TYPES = tuple(cu.ALLOWED_ATTN_LAYER_TYPES) + (
        "qwen_sparse_attention",)
    cu_cache.DYNAMIC_LAYER_TYPE_MAPPING.setdefault(
        "qwen_sparse_attention", cu_cache.DynamicIndexedLayer)
    cu_cache.STATIC_LAYER_TYPE_MAPPING.setdefault(
        "qwen_sparse_attention", cu_cache.StaticIndexedLayer)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    raw = json.load(open(os.path.join(model_path, "config.json"),
                        encoding="utf-8"))["text_config"]
    raw["mtp_num_hidden_layers"] = 0
    tc = Qwen4ExpTextConfig(**raw)
    lm = Qwen4ExpForCausalLM(tc)
    lm.eval()
    params = dict(lm.named_parameters())
    bufs = dict(lm.named_buffers())
    ngram = params.get(
        "model.layers.1.ple.ple_embedding.ngram_embedding.weight")
    for shard in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        for key, tensor in load_file(shard).items():
            if key.startswith("model.visual."):
                continue
            if "ngram_embedding.shard_" in key and ngram is not None:
                idx = int(re.search(r"shard_(\d+)\.weight", key).group(1))
                off = idx * _QWEN4_NGRAM_ROWS
                with torch.no_grad():
                    ngram.data[off:off + tensor.shape[0]].copy_(tensor)
                continue
            name = key.replace("model.language_model.", "model.")
            if name in params:
                with torch.no_grad():
                    params[name].data.copy_(tensor)
            elif name in bufs:
                with torch.no_grad():
                    bufs[name].copy_(tensor)
    torch.set_default_dtype(prev_dtype)
    return lm


def _remap_qwen3_5_key(key):
    """Map a Qwen3.8-27B VLM checkpoint key to a text-only
    Qwen3_5ForCausalLM key. Returns None for vision/MTP tensors the text model
    does not own."""
    if key.startswith("model.visual.") or key.startswith("mtp."):
        return None
    return key.replace("model.language_model.", "model.")


def _load_qwen3_5(model_path):
    """Load the Qwen3.8-27B VLM checkpoint as a text-only causal LM.

    A plain AutoModelForCausalLM load of this checkpoint is wrong: `qwen3_5`
    maps to Qwen3_5ForCausalLM, whose weights are prefixed `model.`, while the
    checkpoint stores them under `model.language_model.`. Without the remap the
    language weights are silently dropped and the model is random.
    """
    import glob

    import torch
    from safetensors.torch import load_file
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    raw = json.load(open(os.path.join(model_path, "config.json"),
                         encoding="utf-8"))["text_config"]
    raw = dict(raw)
    raw["mtp_num_hidden_layers"] = 0
    tc = Qwen3_5TextConfig(**raw)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    lm = Qwen3_5ForCausalLM(tc)
    lm.eval()
    params = dict(lm.named_parameters())
    bufs = dict(lm.named_buffers())
    for shard in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        for key, tensor in load_file(shard).items():
            name = _remap_qwen3_5_key(key)
            if name is None:
                continue
            if name in params:
                with torch.no_grad():
                    params[name].data.copy_(tensor)
            elif name in bufs:
                with torch.no_grad():
                    bufs[name].copy_(tensor)
    torch.set_default_dtype(prev_dtype)
    return lm


def _dispatch_auto(lm, no_split):
    """Shard a model too large for VRAM across GPU + CPU (accelerate)."""
    from accelerate import dispatch_model, infer_auto_device_map

    dm = infer_auto_device_map(
        lm, max_memory={0: "28GiB", "cpu": "640GiB"},
        no_split_module_classes=no_split)
    return dispatch_model(lm, device_map=dm)


def load_prompts():
    with open(PROMPTS, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    assert doc["format"] == "logestix-code-prompts", doc["format"]
    return doc["prompts"]


def normalize(s):
    out = "".join(ch for ch in s if not ch.isspace())
    return out.rstrip(".,;")


def _unfence(raw):
    s = raw.strip()
    open_at = s.find("```")
    if open_at == -1:
        return s
    begin = open_at + 3
    nl = s.find("\n", begin)
    if nl != -1 and re.fullmatch(r"[A-Za-z0-9_+-]*", s[begin:nl]):
        begin = nl + 1
    close = s.find("```", begin)
    inner = s[begin:] if close == -1 else s[begin:close]
    return inner.strip()


def _preprocess(raw):
    text = _unfence(raw)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text


def _extract_json(text, anchor):
    start = text.find("{")
    if start == -1:
        return ""
    depth = 0
    in_str = False
    esc = False
    end = None
    i = start
    while i < len(text):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        i += 1
    if end is None:
        return ""
    sub = text[start:end]
    out = []
    in_str = False
    esc = False
    for c in sub:
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
                out.append(c)
            elif not c.isspace():
                out.append(c)
    res = "".join(out)
    if anchor and anchor not in res:
        return ""
    return res


def _find_assignment_anchor(s, anchor):
    pos = s.find(anchor)
    while pos != -1:
        i = pos + len(anchor)
        while i < len(s) and s[i].isspace():
            i += 1
        if i < len(s) and s[i] == "=":
            return pos
        pos = s.find(anchor, pos + 1)
    return -1


def _extract_assignment(text, anchor):
    if not anchor:
        return ""
    a = _find_assignment_anchor(text, anchor)
    if a == -1:
        return ""
    line_start = text.rfind("\n", 0, a) + 1
    line_end = text.find("\n", a)
    if line_end == -1:
        line_end = len(text)
    line = text[line_start:line_end]
    i = a - line_start
    start = i
    depth = 0
    first = True
    prev_op = True
    while i < len(line):
        c = line[i]
        if c.isspace():
            i += 1
            continue
        if c == "(":
            depth += 1
            prev_op = True
            first = False
            i += 1
            continue
        if c == ")":
            if depth == 0:
                break
            depth -= 1
            prev_op = False
            first = False
            i += 1
            continue
        if c in "+-*/=":
            prev_op = True
            first = False
            i += 1
            continue
        if c.isalnum() or c in "_.":
            if (not first) and depth == 0 and (not prev_op):
                break
            while i < len(line) and (line[i].isalnum() or line[i] in "_."):
                i += 1
            prev_op = False
            first = False
            continue
        break
    if i <= start:
        return ""
    return normalize(line[start:i])


def _is_regex_token(c):
    return c.isalnum() or c in "\\[]{}()|.*+?^$/-"


def _extract_regex(text, anchor):
    if not anchor:
        return ""
    a = text.find(anchor)
    if a == -1:
        return ""
    line_start = text.rfind("\n", 0, a) + 1
    line_end = text.find("\n", a)
    if line_end == -1:
        line_end = len(text)
    line = text[line_start:line_end]
    l = a - line_start
    r = l + len(anchor)
    while r < len(line) and _is_regex_token(line[r]):
        r += 1
    while l > 0 and _is_regex_token(line[l - 1]):
        l -= 1
    if r <= l:
        return ""
    return normalize(line[l:r])


def extract(kind, anchor, raw):
    text = _preprocess(raw)
    if kind == "json":
        return _extract_json(text, anchor)
    if kind == "assignment":
        return _extract_assignment(text, anchor)
    if kind == "regex":
        return _extract_regex(text, anchor)
    raise ValueError("unknown kind: %r" % (kind,))


def selftest():
    prompts = load_prompts()
    assert [p["id"] for p in prompts] == ["CODE-TEST-01", "CODE-TEST-02",
                                          "CODE-TEST-03"]
    for p in prompts:
        got = extract(p["kind"], p["anchor"], p["expected"])
        assert got == p["expected"], (p["id"], got, p["expected"])
    # CODE-01 is valid minified JSON with the required nesting.
    obj = json.loads(prompts[0]["expected"])
    assert obj == {"root": {"nodes": {"leaf": True}}}, obj
    # CODE-02 is the midpoint formula for the stated boundary split.
    assert eval("l+((h-l)/2)", {"__builtins__": {}}, {"l": 0, "h": 8}) == 4
    # CODE-03 compiles and matches uppercase hex only, bounded.
    pat = re.compile(prompts[2]["expected"])
    assert pat.search("ABCD") is not None
    assert pat.search("abcd") is None
    assert pat.search("ABCDE") is None
    # qwen3.8-27b: the VLM -> text-only key remap (vision/MTP dropped).
    assert _remap_qwen3_5_key("model.language_model.embed_tokens.weight") \
        == "model.embed_tokens.weight", "language prefix remap"
    assert _remap_qwen3_5_key("lm_head.weight") == "lm_head.weight"
    assert _remap_qwen3_5_key("model.visual.blocks.0.weight") is None
    assert _remap_qwen3_5_key("mtp.fc.weight") is None
    # qwen3.5-9b is the same Qwen3_5 VLM checkpoint shape as the 27B.
    assert OVERRIDES.get("qwen3.5-9b", {}).get("loader") == "qwen3_5", \
        "qwen3.5-9b must use the qwen3_5 text-only loader"
    print("code selftest OK: json/assignment/regex templates valid")


def _frame_messages(opts, body):
    """Chat messages for a prompt: an optional leading system turn (some
    models are only served with one and refuse otherwise) plus the user turn."""
    messages = []
    if opts.get("system"):
        messages.append({"role": "system", "content": opts["system"]})
    messages.append({"role": "user", "content": body})
    return messages


def frame_prompt(tok, body, opts):
    """Apply the model's chat template when present, else the raw body."""
    prompt_text = body
    if getattr(tok, "chat_template", None):
        template_kwargs = {"tokenize": False, "add_generation_prompt": True}
        if opts.get("enable_thinking") is not None:
            template_kwargs["enable_thinking"] = opts["enable_thinking"]
        if opts.get("low_effort"):
            template_kwargs["low_effort"] = True
        _apply_template_kwargs(template_kwargs, opts)
        messages = _frame_messages(opts, body)
        try:
            prompt_text = tok.apply_chat_template(
                messages, **template_kwargs)
        except TypeError:
            template_kwargs.pop("enable_thinking", None)
            prompt_text = tok.apply_chat_template(
                messages, **template_kwargs)
        except Exception as exc:  # noqa: BLE001
            print("chat_template failed, using raw prompt:", exc,
                  file=sys.stderr)
            prompt_text = body
    return prompt_text


def _frame_deepseek_v4(model_dir, body, thinking_mode):
    import importlib.util

    enc_path = os.path.join(model_dir, "encoding", "encoding_dsv4.py")
    spec = importlib.util.spec_from_file_location("dsv4_encoding", enc_path)
    enc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(enc)
    return enc.encode_messages([{"role": "user", "content": body}],
                               thinking_mode=thinking_mode)


def _frame_deepseek_v41(model_dir, body, thinking_mode):
    """Frame with DeepSeek-V4.1's release encoder (encoding/encoding.py); see
    tools/fsi_capture.py for why both V4.1 checkpoints use it."""
    import importlib.util

    enc_path = os.path.join(model_dir, "encoding", "encoding.py")
    spec = importlib.util.spec_from_file_location("dsv41_encoding", enc_path)
    enc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(enc)
    return enc.encode_messages([{"role": "user", "content": body}],
                               thinking_mode=thinking_mode)


def frame(model, tok, body, opts):
    if opts.get("framing") == "deepseek_v4":
        return _frame_deepseek_v4(model, body,
                                  opts.get("thinking_mode", "chat"))
    if opts.get("framing") == "deepseek_v41":
        return _frame_deepseek_v41(model, body,
                                   opts.get("thinking_mode", "thinking"))
    return frame_prompt(tok, body, opts)


def template_golden(model, model_type, out, max_new_tokens):
    """Template/API-derived golden for a source that cannot run locally: frame
    each prompt with the model's own chat template + tokenizer and record the
    prompt's Expected Template as `expected` (same stopgap as the FSI
    GLM-5.3-Flash golden). The `source` field marks the deviation."""
    import transformers
    from transformers import AutoTokenizer

    opts = dict(GENERIC)
    opts.update(OVERRIDES.get(model_type, {}))
    opts["max_new_tokens"] = max_new_tokens
    max_new_tokens = int(opts.get("golden_max_new_tokens", max_new_tokens))
    prompts = load_prompts()

    if opts.get("tokenizer") == "fast":
        tok = _load_dory_tokenizer(model)
    elif opts.get("tokenizer_subdir"):
        # Same subdirectory the engine reads: the root of this release carries a
        # tokenization_qwen4.py that needs xgrammar, plus a tiktoken encoder.
        tok = AutoTokenizer.from_pretrained(
            model, subfolder=opts["tokenizer_subdir"],
            trust_remote_code=opts["trust_remote_code"])
    else:
        tok = AutoTokenizer.from_pretrained(
            model, trust_remote_code=opts["trust_remote_code"])
    if not getattr(tok, "chat_template", None):
        jinja = os.path.join(model, "chat_template.jinja")
        if os.path.exists(jinja):
            with open(jinja, encoding="utf-8") as fh:
                tok.chat_template = fh.read()
    if opts.get("chat_template"):
        tok.chat_template = opts["chat_template"]

    cases = []
    for p in prompts:
        prompt_text = frame(model, tok, p["body"], opts)
        if opts.get("template_tokenize") and getattr(tok, "chat_template", None):
            # Ask the template for IDS: rendering to text and re-tokenizing is
            # not equivalent when the frame is carried by SPECIAL tokens (hy4's
            # `<|hy_start:opensource|>` markers), and the text route also
            # re-applies add_special_tokens and prepends a second start marker
            # the served frame never has.
            kwargs = {"tokenize": True, "add_generation_prompt": True,
                      "return_dict": False}
            for k, v in (opts.get("template_kwargs") or {}).items():
                kwargs[k] = v
            ids = tok.apply_chat_template(
                [{"role": "user", "content": p["body"]}], **kwargs)
        else:
            ids = tok(
                prompt_text,
                add_special_tokens=opts.get("add_special_tokens", True),
            ).input_ids
        got = extract(p["kind"], p["anchor"], p["expected"])
        assert got == p["expected"], (p["id"], got, p["expected"])
        cases.append({"id": p["id"], "kind": p["kind"], "anchor": p["anchor"],
                      "input_ids": list(ids), "max_new_tokens": max_new_tokens,
                      "body": p["body"], "expected": p["expected"], "raw": ""})

    golden = {"format": "logestix-code-golden", "version": 1,
              "model_type": model_type,
              "source": "prompt-template (source not runnable locally: %s)"
                        % (opts.get("unrunnable") or
                           "custom architecture/layout"),
              "runtime": ("encoding/encoding_dsv4.py + tokenizer.json "
                          "(transformers %s)" % transformers.__version__)
                         if opts.get("framing") == "deepseek_v4" else
                         ("encoding/encoding.py + tokenizer.json "
                          "(transformers %s)" % transformers.__version__)
                         if opts.get("framing") == "deepseek_v41" else
                         ("tokenizer.json + chat_template.jinja "
                          "(transformers %s)" % transformers.__version__),
              "prompts": cases}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(golden, fh, indent=2)
        fh.write("\n")
    print("wrote", out)


# dory-1.0-4b (NVIDIA-Nemotron-Labs-Dory1.0-4B): `model_type: dory` has no
# transformers config class, so AutoTokenizer cannot even build the tokenizer
# (config validation raises before the tokenizer is touched) and
# AutoModelForCausalLM has no class at all. tools/dory_oracle.py builds a
# PreTrainedTokenizerFast from tokenizer.json and reimplements the nGPT looped
# forward exactly as the vendor reference (vllm-project/vllm#60149) does.
# Thinking OFF for these probes: the model answers the FSI arithmetic and
# CODE JSON/regex probes directly and canonically, while its reasoning trace
# is long and self-repeating (it does not close the think block inside 2048
# tokens on FSI-01/02 and CODE-01/03, which makes the answer extraction fall
# back inside the reasoning text). The DET gate captures in reasoning mode
# instead - its letter-match probe needs it.
# Inkling-2-Mini (looped inkling2_loop, 24 layers x 3 passes over one half):
# the release's own transformers 5.24 implementation runs on the HOST CPU (the
# 53 GB BF16 tree fits the 750 GB box; tools/inkling_loop_oracle.py is the
# loader). Its decoded stream does not reach EOS inside a 32-token window, so
# ignore_eos keeps the answer line inside the captured budget.
OVERRIDES["inkling-2-mini"] = {"loader": "inkling_loop", "ignore_eos": True,
                               "threads": 64}
# TML-d24-varloop-research (the same inkling2_loop tower with is_varloop):
# same loader, same 53 GB BF16 host tree, same fixed budget.
OVERRIDES["tml-d24-varloop-research"] = {"loader": "inkling_loop",
                                         "ignore_eos": True, "threads": 64}
# Hy4-flash: canonical answers come from tools/code_prompts.json and the ids from
# the checkpoint's own template via `tokenize=True`. The source runs
# (tools/hy4_flash_reference.py) but a long generation is O(n^2) full-prefix
# decoding (~6 min/step here); see docs/open-tasks/live/models/hy4-flash.md.
OVERRIDES["hy4-flash"] = {
    "template_tokenize": True,
    "template_kwargs": {"reasoning_effort": "no_think"},
}
# Hy4.1-flash: same single-turn frame as hy4-flash (identical input_ids on the
# checkpoint's template); canonical answers from tools/code_prompts.json.
OVERRIDES["hy4.1-flash"] = {
    "template_tokenize": True,
    "template_kwargs": {"reasoning_effort": "no_think"},
}
OVERRIDES["dory-1.0-4b"] = {"loader": "dory", "tokenizer": "fast",
                            "enable_thinking": False}

def _load_dory_tokenizer(model):
    """PreTrainedTokenizerFast from tokenizer.json (no AutoTokenizer: the
    checkpoint's config has no transformers class)."""
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(model, "tokenizer.json"),
        bos_token="<s>", eos_token="<|im_end|>", pad_token="<|im_end|>",
        unk_token="<unk>")
    jinja = os.path.join(model, "chat_template.jinja")
    if os.path.exists(jinja):
        with open(jinja, encoding="utf-8") as fh:
            tok.chat_template = fh.read()
    return tok

def capture(model, model_type, out, max_new_tokens, device_map=None):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    opts = dict(GENERIC)
    opts.update(OVERRIDES.get(model_type, {}))
    opts["max_new_tokens"] = max_new_tokens
    if device_map:
        opts["device_map"] = device_map
    prompts = load_prompts()

    if opts.get("tokenizer") == "fast":
        tok = _load_dory_tokenizer(model)
    elif opts.get("tokenizer_subdir"):
        # Same subdirectory the engine reads: the root of this release carries a
        # tokenization_qwen4.py that needs xgrammar, plus a tiktoken encoder.
        tok = AutoTokenizer.from_pretrained(
            model, subfolder=opts["tokenizer_subdir"],
            trust_remote_code=opts["trust_remote_code"])
    else:
        tok = AutoTokenizer.from_pretrained(
            model, trust_remote_code=opts["trust_remote_code"])
    if not getattr(tok, "chat_template", None):
        jinja = os.path.join(model, "chat_template.jinja")
        if os.path.exists(jinja):
            with open(jinja, encoding="utf-8") as fh:
                tok.chat_template = fh.read()

    if opts.get("loader") == "hy_v3":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import hy_v3_oracle
        lm = hy_v3_oracle.load(model, opts.get("device_map"))
        print("device:", next(lm.parameters()).device)
    elif opts.get("loader") == "qwen3_5":
        lm = _load_qwen3_5(model)
        if opts.get("device_map"):
            lm = _dispatch_auto(lm, ["Qwen3_5DecoderLayer"])
    elif opts.get("loader") == "granite_switch":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import granite_switch_oracle
        tok, lm = granite_switch_oracle.load(model, opts.get("adapter_name"))
        print("device:", next(lm.parameters()).device)
    elif opts.get("loader") == "dory":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import dory_oracle
        lm = dory_oracle.load(model, opts.get("device_map"))
        print("device:", next(lm.parameters()).device)
    elif opts.get("loader") == "gemma4_unified":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import gemma4_unified_oracle
        lm = gemma4_unified_oracle.load(model, opts.get("device_map"))
        # No capture-side framing facts: the family template and the tokenizer
        # are byte-identical to the 31B's, so the golden is the plain render.
        opts.update(gemma4_unified_oracle.capture_opts())
        print("device:", next(lm.parameters()).device, file=sys.stderr)
    elif opts.get("loader") == "medgemma2":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import medgemma2_oracle
        # The checkpoint's own template must still render the frame the engine
        # serves for THIS member (the E4B has no thinking channel, the 26B has
        # it); the oracle knows both and refuses to capture otherwise.
        rendered = medgemma2_oracle.verify_generation_prompt(
            model, tok, model_type)
        print("generation prompt:", repr(rendered.split("<|turn>model")[-1]),
              file=sys.stderr)
        lm = medgemma2_oracle.load(model, opts.get("device_map"))
        opts.update(medgemma2_oracle.capture_opts(model_type))
        print("device:", next(lm.parameters()).device, file=sys.stderr)
    elif opts.get("loader") == "muse_text":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import muse_golden_oracle
        lm = muse_golden_oracle.load(model, opts.get("device_map"))
        print("device:", next(lm.parameters()).device)
        opts.update(muse_golden_oracle.capture_opts(model_type))
    elif opts.get("loader") == "inkling_loop":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import inkling_loop_oracle
        tok, lm = inkling_loop_oracle.load(model, opts.get("dtype"),
                                           opts.get("threads", 64))
        # The loader owns its checkpoint's capture facts: this stream does not
        # reach EOS inside the answer window, so the budget is fixed.
        opts.update(inkling_loop_oracle.capture_opts())
        print("device:", lm.device, "threads:", opts.get("threads", 64),
              file=sys.stderr)
    elif opts.get("loader") == "qwen4_moe":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import qwen4_oracle
        # Refuse to capture from a model whose module graph does not match the
        # checkpoint: such a golden describes a different model.
        matched, problems = qwen4_oracle.verify_shapes(
            model, qwen4_oracle.load(model, wrapper="text"))
        print(f"oracle shape check: {matched} matched, {len(problems)} problems",
              file=sys.stderr)
        if problems:
            raise SystemExit(
                "refusing to capture a golden from a mismatched module graph")
        lm = qwen4_oracle.load(model)
        opts.update(qwen4_oracle.capture_opts())
    elif opts.get("loader") == "qwen4_exp":
        lm = _load_qwen4_exp(model)
    else:
        load_kwargs = {"trust_remote_code": opts["trust_remote_code"]}
        if opts.get("torch_dtype"):
            load_kwargs["torch_dtype"] = opts["torch_dtype"]
        elif opts.get("dtype"):
            load_kwargs["dtype"] = opts["dtype"]
        if opts.get("device_map"):
            load_kwargs["device_map"] = opts["device_map"]
        if opts.get("max_memory"):
            load_kwargs["max_memory"] = opts["max_memory"]
        lm = AutoModelForCausalLM.from_pretrained(model, **load_kwargs)
        lm.eval()

        device = opts.get("device")
        if (device is None and not opts.get("device_map")
                and torch.cuda.is_available()):
            nbytes = sum(p.numel() * p.element_size() for p in lm.parameters())
            free, _total = torch.cuda.mem_get_info()
            if nbytes < int(free * 0.9):
                device = "cuda"
        if device:
            lm = lm.to(device)
    print("device:", next(lm.parameters()).device)

    cases = []
    for p in prompts:
        prompt_text = frame_prompt(tok, p["body"], opts)
        ids = tok(prompt_text, return_tensors="pt",
                  add_special_tokens=opts.get("add_special_tokens", True)
                  ).input_ids.to(lm.device)
        with torch.no_grad():
            gen_kwargs = {"do_sample": False, "max_new_tokens": max_new_tokens}
            if opts.get("ignore_eos"):
                gen_kwargs["eos_token_id"] = None
            out_ids = lm.generate(ids, **gen_kwargs)
        gen = out_ids[0][ids.shape[1]:].tolist()
        raw = tok.decode(gen, skip_special_tokens=True)
        # ATEM channel rule (the loader's capture_opts supplies the headers):
        # extract from the FIRST COMPLETE answer channel, same as the C++
        # harness and fsi_capture.
        channel = raw
        if opts.get("answer_channel"):
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import muse_golden_oracle
            channel = muse_golden_oracle.select_answer_channel(
                raw, opts["answer_channel"], opts.get("reasoning_channel") or "")
        got = extract(p["kind"], p["anchor"], channel)
        if not got:
            raise SystemExit("%s: empty extraction (raw=%r)" % (p["id"], raw))
        if p["kind"] == "json":
            try:
                json.loads(got)
            except ValueError as exc:
                raise SystemExit("%s: extracted answer is not valid JSON: %r "
                                 "(raw=%r)" % (p["id"], got, raw)) from exc
        if got != p["expected"]:
            print("WARNING %s: model answer differs from the prompt template: "
                  "%r != %r" % (p["id"], got, p["expected"]), file=sys.stderr)
        case = {"id": p["id"], "kind": p["kind"], "anchor": p["anchor"],
                "input_ids": ids[0].tolist(),
                "max_new_tokens": max_new_tokens,
                "ignore_eos": bool(opts.get("ignore_eos")),
                "body": p["body"], "expected": got, "raw": raw}
        if opts.get("answer_channel"):
            case["answer_channel"] = opts["answer_channel"]
            case["reasoning_channel"] = opts.get("reasoning_channel") or ""
        cases.append(case)

    golden = {"format": "logestix-code-golden", "version": 1,
              "model_type": model_type, "source": model,
              "runtime": "transformers %s / torch %s"
                         % (transformers.__version__, torch.__version__),
              "prompts": cases}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(golden, fh, indent=2)
        fh.write("\n")
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--type")
    ap.add_argument("--out")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--device-map", default=None,
                    help="transformers device_map (requires accelerate); use "
                         "'auto' for large models on a big-VRAM host")
    ap.add_argument("--template-golden", action="store_true",
                    help="stopgap for an unrunnable source: frame with the "
                         "tokenizer's chat template and record the prompt "
                         "Expected Template as expected (no model run)")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not (args.model and args.type and args.out):
        ap.error("--model, --type and --out are required unless --selftest")
    if args.template_golden:
        template_golden(args.model, args.type, args.out, args.max_new_tokens)
    else:
        capture(args.model, args.type, args.out, args.max_new_tokens,
                args.device_map)


if __name__ == "__main__":
    main()

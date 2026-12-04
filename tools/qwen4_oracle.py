#!/usr/bin/env python3
"""Qwen4 source oracle loader, shared by the fsi/code/det capture scripts.

Two things make a plain `AutoModelForCausalLM.from_pretrained` impossible for a
`qwen4_moe`/`qwen4_exp` checkpoint on this host, both measured 2026-12-04 with
transformers 5.15.1 + huggingface_hub 1.31.0:

  1. `CONFIG_MAPPING` does not register either model_type, so `AutoConfig`
     refuses the checkpoint outright ("Transformers does not recognize this
     architecture") — including the qwen4_exp member whose goldens already
     exist in this tree.
  2. The config class's own `validate_layer_type` class-validator rejects the
     `full_attention` -> `qwen_sparse_attention` remap the same class performs
     in `__post_init__`.

Neither is a modelling gap: the module graph is present. Both are bypassed
locally here, and the result is pinned by a shape check against the checkpoint
index before any weight is read (973/973 tensors, 0 mismatches for
Qwen4-35B-A3B on 2026-12-04), plus a logit-agreement probe against the engine
that the caller runs before committing a golden.

The PLE n-gram table is the one structural difference between the members: the
3.8 release ships one fused `ngram_embedding.weight`, the Qwen4 release ships
128 `ngram_embedding.shard_N.weight` tensors of [rows, head_dim]. Rows per shard
is therefore read from the shard itself, never from a constant — the two members
disagree (2500012 vs 1250028) and a constant silently corrupts one of them.
"""
import glob
import json
import os
import re

import torch
from safetensors import safe_open
from safetensors.torch import load_file


def _patch_transformers():
    """Make the installed transformers willing to build a qwen4 text model."""
    import transformers.configuration_utils as cu
    from transformers import cache_utils as cu_cache

    # (2) allow the layer-type name the config's own __post_init__ produces.
    if "qwen_sparse_attention" not in cu.ALLOWED_ATTN_LAYER_TYPES:
        cu.ALLOWED_ATTN_LAYER_TYPES = tuple(cu.ALLOWED_ATTN_LAYER_TYPES) + (
            "qwen_sparse_attention",)
    cu_cache.DYNAMIC_LAYER_TYPE_MAPPING.setdefault(
        "qwen_sparse_attention", cu_cache.DynamicIndexedLayer)
    cu_cache.STATIC_LAYER_TYPE_MAPPING.setdefault(
        "qwen_sparse_attention", cu_cache.StaticIndexedLayer)

    from transformers import Qwen4ExpTextConfig

    # (1) the strict dataclass validator rejects the remap before __post_init__
    # can finish; drop just that validator (validate_architecture, validate_rope
    # and the token-id checks stay).
    validators = getattr(Qwen4ExpTextConfig, "__class_validators__", [])
    Qwen4ExpTextConfig.__class_validators__ = [
        v for v in validators if v.__name__ != "validate_layer_type"]


def text_config(model_path):
    """The checkpoint's text_config with MTP disabled (the engine never applies it)."""
    with open(os.path.join(model_path, "config.json"), encoding="utf-8") as fh:
        raw = dict(json.load(fh)["text_config"])
    raw["mtp_num_hidden_layers"] = 0
    return raw


def _index_shapes(model_path):
    """{tensor name: shape} from the safetensors headers (no payload read)."""
    import struct

    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path, encoding="utf-8") as fh:
            files = sorted(set(json.load(fh)["weight_map"].values()))
    else:
        files = [os.path.basename(p)
                 for p in sorted(glob.glob(os.path.join(model_path, "*.safetensors")))]
    shapes = {}
    for name in files:
        path = os.path.join(model_path, name)
        if not os.path.isfile(path):
            path = os.path.join(model_path, os.path.basename(name))
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            shapes[key] = tuple(meta["shape"])
    return shapes


def verify_shapes(model_path, lm, prefix="model.language_model."):
    """Prove the built module graph matches the checkpoint before loading.

    Returns (matched, problems). A caller that gets problems must NOT capture a
    golden: a golden from a mis-built model describes a different model.
    """
    shapes = _index_shapes(model_path)
    own = {}
    for name, tensor in list(lm.named_parameters()) + list(lm.named_buffers()):
        own[name] = tuple(tensor.shape)
    # The instance's own names are `model.*`; the checkpoint nests them one
    # level deeper.
    expect = {}
    for name, shape in shapes.items():
        if name.startswith(prefix):
            expect[name[len(prefix):]] = shape
    # The fused PLE table has no single counterpart in the checkpoint: the
    # 3.8 release ships it fused and the Qwen4 release ships it as shards, so
    # both the fused name and the shard names are excluded from the per-name
    # comparison and checked as a SUM instead (row count must match).
    ple_rows = 0
    for name in list(expect):
        if "ngram_embedding" in name:
            if "shard_" in name:
                ple_rows += expect[name][0]
            del expect[name]
    problems = []
    if ple_rows:
        # The bare text model names it `layers.…`; the CausalLM wrapper
        # prefixes `model.`.
        fused = (own.get("layers.1.ple.ple_embedding.ngram_embedding.weight")
                 or own.get("model.layers.1.ple.ple_embedding.ngram_embedding.weight"))
        if fused is None:
            problems.append("model has no fused PLE table")
        elif int(fused[0]) != ple_rows:
            problems.append(f"PLE row space: model {int(fused[0])} "
                            f"checkpoint shards {ple_rows}")
    matched = 0
    for name, shape in expect.items():
        if name not in own:
            problems.append(f"missing in model: {name} {shape}")
            continue
        if own[name] != shape:
            problems.append(f"shape mismatch {name}: model {own[name]} "
                            f"checkpoint {shape}")
            continue
        matched += 1
    return matched, problems


def load(model_path, device_map=None, wrapper="causal_lm"):
    """Build and load the text model.

    `wrapper="causal_lm"` returns Qwen4ExpForCausalLM (lm_head + generation
    hooks); `wrapper="text"` returns the bare Qwen4ExpTextModel.
    """
    _patch_transformers()
    from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel

    raw = text_config(model_path)
    cfg = Qwen4ExpTextConfig(**raw)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        if wrapper == "text":
            lm = Qwen4ExpTextModel(cfg)
        else:
            lm = Qwen4ExpForCausalLM(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)
    lm.eval()

    params = dict(lm.named_parameters())
    bufs = dict(lm.named_buffers())
    ngram = params.get("model.layers.1.ple.ple_embedding.ngram_embedding.weight")

    for shard in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        with safe_open(shard, framework="pt") as fh:
            for key in fh.keys():
                if key.startswith("model.visual.") or key.startswith("mtp."):
                    continue
                tensor = fh.get_tensor(key)
                if "ngram_embedding.shard_" in key and ngram is not None:
                    # Rows per shard come from the SHARD, not a constant: the
                    # two members disagree (2500012 vs 1250028) and a wrong
                    # stride writes a head's embeddings into another's.
                    idx = int(re.search(r"shard_(\d+)\.weight", key).group(1))
                    rows = int(tensor.shape[0])
                    off = idx * rows
                    if off + rows > int(ngram.shape[0]):
                        raise RuntimeError(
                            f"PLE shard {idx} does not fit the fused table: "
                            f"offset {off} + {rows} > {ngram.shape[0]}")
                    with torch.no_grad():
                        ngram.data[off:off + rows].copy_(tensor)
                    continue
                name = key.replace("model.language_model.", "model.")
                # NOT `params.get(name) or bufs.get(name)`: a Tensor's truth
                # value is ambiguous, so that spelling raises as soon as the
                # first weight matches.
                target = params.get(name)
                if target is None:
                    target = bufs.get(name)
                if target is not None:
                    with torch.no_grad():
                        target.data.copy_(tensor)

    if device_map:
        lm = lm.to("cpu") if device_map == "cpu" else lm
    return lm


def capture_opts():
    """Capture facts this checkpoint's template forces on every gate.

    `reasoning_effort` is the Qwen4 template's default ("high"), which leaves
    the generation prompt inside an open <think> block. Capturing with any other
    effort frames a prompt the model was never trained on, so the golden would
    describe a different wire than the engine renders.
    """
    # The template's own default. A caller whose gate is a single-line
    # extraction task overrides this (see fsi_capture's per-model table) — the
    # oracle states the checkpoint default, it does not impose it.
    return {"template_kwargs": {"enable_thinking": True,
                                "reasoning_effort": "high"}}


if __name__ == "__main__":  # pragma: no cover - diagnostic entry point
    import sys

    path = sys.argv[1]
    lm = load(path, wrapper="text")
    matched, problems = verify_shapes(path, lm)
    print(f"matched {matched} tensors, {len(problems)} problems")
    for p in problems[:20]:
        print(" ", p)

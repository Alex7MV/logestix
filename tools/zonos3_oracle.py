#!/usr/bin/env python3
"""Independent ZONOS3-Small source oracle.

Builds the vendor artifact-name mapping on top of the task checkpoint's native
training-name safetensors and runs the vendor's own slow reference forward
(``zonos3.reference``). Used to validate the C++ port and to capture
source-defined parity goldens without the Hopper-only serving engine.

Usage:
  PYTHONPATH=/mnt/fast_storage/tmp/zonos3-src python3 tools/zonos3_oracle.py \
      --model "$(python3 -c 'import sys; sys.path.insert(0, "tools"); import lsx_paths; print(lsx_paths.source_dir("zonos3-small"))')" \
      --prompt "The capital of France is" --max-new-tokens 8
"""
import argparse
import json
import os
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open

import lsx_paths
from zonos3.config import ModelConfig
from zonos3.prompt import Rows
from zonos3 import reference
from zonos3.nvfp4 import dequantize_nvfp4


class SourceWeights(Mapping):
    """Lazy artifact-name -> source-tensor mapping for the text path."""

    def __init__(self, root: Path, expert_order: str = "gate_up_halves"):
        self.root = root
        self.lm = root / "lm" / "zonos3"
        self.params = json.loads((self.lm / "params.json").read_text())
        self.cfg = ModelConfig.from_params(self.params["model"])
        self.expert_order = expert_order
        self._files = {}
        self._cache = {}
        self._expert_cache = {}

    def _file(self):
        if "model" not in self._files:
            self._files["model"] = safe_open(
                str(self.lm / "model.safetensors"), framework="pt", device="cpu")
        return self._files["model"]

    def _src(self, name):
        return self._file().get_tensor(name)

    def _has_src(self, name):
        try:
            self._file().get_slice(name)
            return True
        except Exception:
            return False

    def _expert(self, layer, which):
        key = (layer, which)
        if key in self._expert_cache:
            return self._expert_cache[key]
        f = self.cfg
        E, H, R = f.moe_n_experts, f.expert_hidden, f.routed_dim
        base = f"layers.{layer}.feed_forward.experts."
        if which == "w13":
            packed = self._src(base + "gate_up_proj_packed")
            scales = self._src(base + "gate_up_proj_block_scale")
            gs = self._src(base + "gate_up_proj_global_scale")
            w = dequantize_nvfp4(packed, scales, gs, torch.bfloat16)
            if self.expert_order == "gate_up_halves":
                gate, up = w[:, :H], w[:, H:]
                w = torch.stack([up, gate], dim=2).reshape(E, 2 * H, R)
            elif self.expert_order == "up_gate_halves":
                up, gate = w[:, :H], w[:, H:]
                w = torch.stack([up, gate], dim=2).reshape(E, 2 * H, R)
            elif self.expert_order == "gate_up_interleaved":
                w = w.view(E, H, 2, R).flip(2).reshape(E, 2 * H, R)
            elif self.expert_order == "up_gate_interleaved":
                pass
            else:
                raise ValueError(self.expert_order)
        else:
            packed = self._src(base + "down_proj_packed")
            scales = self._src(base + "down_proj_block_scale")
            gs = self._src(base + "down_proj_global_scale")
            w = dequantize_nvfp4(packed, scales, gs, torch.bfloat16)
        self._expert_cache[key] = w
        return w

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0

    def __contains__(self, name):
        try:
            self[name]
            return True
        except KeyError:
            return False

    def __getitem__(self, name):
        if name in self._cache:
            return self._cache[name]
        f = self.cfg
        D = f.dim
        top = {
            "emb.audio0": "multi_embedder.embedders.0.weight",
            "emb.audio1": "multi_embedder.embedders.1.weight",
            "emb.text": "multi_embedder.embedders.2.weight",
            "head.audio": "multi_output.weight",
            "head.text": "multi_output_text.weight",
            "queries": "block_attnres_queries",
            "out_norm": "out_norm.weight",
        }
        if name in top:
            t = self._src(top[name])
        elif name.startswith("l") and "." in name:
            l_s, rest = name[1:].split(".", 1)
            l = int(l_s)
            p = f"layers.{l}."
            a = p + "attention."
            ff = p + "feed_forward."
            if rest == "attn_norm":
                t = self._src(p + "attention_norm.weight")
            elif rest == "ffn_norm":
                t = self._src(p + "ffn_norm.weight")
            elif rest == "gdn_in":
                t = torch.cat([self._src(a + "in_proj.weight"),
                               self._src(a + "ab_proj.weight")])
            elif rest == "conv":
                t = self._src(a + "conv.weight").reshape(f.gdn_conv_dim, -1).float()
            elif rest == "out_weight":
                t = self._src(a + "out_weight").float()
            elif rest == "A_log":
                t = self._src(a + "A_log").float()
            elif rest == "dt_bias":
                t = self._src(a + "dt_bias").float()
            elif rest == "wo":
                t = self._src(a + "wo.weight")
            elif rest == "attn_in":
                wkv = self._src(a + "wkv.weight")
                t = torch.cat([self._src(a + "wq.weight"),
                               wkv.reshape(-1, D),
                               self._src(a + "gater.weight")])
            elif rest == "temp_abs":
                t = self._src(a + "temp").abs().reshape(-1).float()
            elif rest == "ffn_in":
                if f.is_moe(l):
                    gain = self._src(ff + "router.rmsnorm_eda.weight")
                    router = self._src(ff + "router.router_linear.weight")
                    folded = (router.float() * gain.float()[None, :]).to(
                        torch.bfloat16)
                    t = torch.cat([self._src(ff + "latent_down.weight"),
                                   folded])
                else:
                    w = self._src(ff + "w_in.weight")
                    t = w.transpose(0, 1).reshape(-1, D)
            elif rest == "ffn_out":
                t = self._src(ff + "w_out.weight")
            elif rest == "router_bias":
                t = self._src(ff + "router.balancing_biases").float()
            elif rest == "latent_up":
                t = self._src(ff + "latent_up.weight")
            elif rest == "w13":
                t = self._expert(l, "w13")
            elif rest == "w2":
                t = self._expert(l, "w2")
            else:
                raise KeyError(name)
        else:
            raise KeyError(name)
        self._cache[name] = t
        return t


def text_rows(tokenizer, text):
    # Vendor raw_text(): BOS followed by the raw SuperBPE text ids.
    ids = [2] + list(tokenizer.text_ids(text))
    tokens = torch.full((len(ids), 11), 4097, dtype=torch.long)
    tokens[:, 10] = torch.tensor(ids, dtype=torch.long)
    return Rows(tokens=tokens, ctx=[])


def chat_rows(tokenizer, text):
    from zonos3.prompt import ChatTurn, build_rows, chat
    planned = chat(tokenizer, [ChatTurn("user", [text])])
    return build_rows(planned.ops)


@torch.no_grad()
def generate_rows(weights, rows, max_new_tokens, device):
    cfg = weights.cfg
    ids = rows.tokens[:, 10].tolist()
    for _ in range(max_new_tokens):
        tokens = torch.full((len(ids), 11), 4097, dtype=torch.long)
        tokens[:, 10] = torch.tensor(ids, dtype=torch.long)
        _, text_logits = reference.forward(
            weights, cfg, Rows(tokens=tokens, ctx=[]), device,
            dtype=torch.bfloat16)
        nxt = int(text_logits[-1].argmax().item())
        ids.append(nxt)
        if nxt in (3, 40967):
            break
    return ids


@torch.no_grad()
def generate(weights, tokenizer, prompt, max_new_tokens, device):
    return generate_rows(weights, text_rows(tokenizer, prompt),
                         max_new_tokens, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(lsx_paths.source_dir("zonos3-small")))
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--frame", choices=["raw", "chat"], default="raw")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--expert-order", default=os.environ.get(
        "ZONOS_EXPERT_ORDER", "gate_up_halves"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from zonos3.tokenizer import SuperBPE
    root = Path(args.model)
    tok = SuperBPE.load(root / "lm" / "zonos3" / "tokenizer" /
                        "superbpe_35000_40960.json")
    weights = SourceWeights(root, args.expert_order)
    rows = (text_rows(tok, args.prompt) if args.frame == "raw"
            else chat_rows(tok, args.prompt))
    ids = generate_rows(weights, rows, args.max_new_tokens, args.device)
    text = tok.decode([i - 4 for i in ids if 4 <= i < 40964])
    result = {"prompt": args.prompt, "frame": args.frame, "ids": ids,
              "text": text, "expert_order": args.expert_order}
    print(json.dumps(result, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

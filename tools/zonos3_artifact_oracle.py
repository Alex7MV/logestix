#!/usr/bin/env python3
"""Run the vendor ZONOS3 reference against the exact planes in a logestix artifact.

This is the quantization-drift oracle: unlike ``zonos3_oracle.py`` (which reads
the BF16 source checkpoint), this mapping dequantizes the artifact's NVFP4
records, so a difference between this and the engine is an engine/loader bug,
while a difference between this and the source oracle is codec drift.
"""
import argparse
import json
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import torch

import lsx_paths
from zonos3.config import ModelConfig
from zonos3.prompt import Rows
from zonos3 import reference
from zonos3.nvfp4 import dequantize_nvfp4


def read_batch(path):
    with pa.memory_map(str(path), "r") as src:
        return ipc.open_file(src).get_batch(0)


def dense_records(path):
    b = read_batch(path)
    out = {}
    for i in range(b.num_rows):
        name = b.column(0)[i].as_py()
        shape = b.column(1)[i].as_py()
        dtype = b.column(2)[i].as_py()
        if dtype == "NVFP4" or b.column(3)[i].as_py() is not None:
            packed = np.frombuffer(b.column(3)[i].as_py(), dtype=np.uint8)
            scales = np.asarray(b.column(4)[i].as_py(), dtype=np.uint8)
            gs = b.column(5)[i].as_py()
            rows, cols = shape
            packed = torch.from_numpy(packed.copy()).view(1, rows, cols // 2)
            scales = torch.from_numpy(scales.copy()).view(
                1, rows, cols // 16).view(torch.float8_e4m3fn)
            w = dequantize_nvfp4(packed, scales,
                                 torch.tensor([gs], dtype=torch.float32),
                                 torch.bfloat16)[0]
            out[name] = w
        else:
            data = b.column(3)[i].as_py()
            raw = np.frombuffer(data, dtype=np.uint8).copy()
            if dtype == "F32":
                t = torch.from_numpy(raw).view(torch.float32).reshape(shape)
            elif dtype == "BF16":
                t = torch.from_numpy(raw).view(torch.bfloat16).reshape(shape)
            else:
                raise ValueError((name, dtype))
            out[name] = t
    return out


def raw_records(path):
    b = read_batch(path)
    out = {}
    for i in range(b.num_rows):
        name = b.column(0)[i].as_py()
        shape = b.column(1)[i].as_py()
        dtype = b.column(2)[i].as_py()
        raw = np.frombuffer(b.column(3)[i].as_py(), dtype=np.uint8).copy()
        if dtype == "F32":
            t = torch.from_numpy(raw).view(torch.float32).reshape(shape)
        elif dtype == "BF16":
            t = torch.from_numpy(raw).view(torch.bfloat16).reshape(shape)
        else:
            raise ValueError((name, dtype))
        out[name] = t
    return out


def expert_records(path):
    b = read_batch(path)
    out = {}
    for i in range(b.num_rows):
        for col, name in ((0, "w1"), (1, "w2"), (2, "w3")):
            packed = np.frombuffer(b.column(col)[i].as_py(), dtype=np.uint8)
            scales = np.asarray(b.column(col + 3)[i].as_py(), dtype=np.uint8)
            gs = b.column(col + 6)[i].as_py()
            # Shapes are fixed by the ZONOS geometry.
            rows, cols = ((2560, 640) if name in ("w1", "w3") else (640, 2560))
            packed = torch.from_numpy(packed.copy()).view(1, rows, cols // 2)
            scales = torch.from_numpy(scales.copy()).view(
                1, rows, cols // 16).view(torch.float8_e4m3fn)
            out[name] = dequantize_nvfp4(
                packed, scales, torch.tensor([gs], dtype=torch.float32),
                torch.bfloat16)[0]
    return out


class ArtifactWeights(Mapping):
    def __init__(self, root):
        self.root = Path(root)
        self.pinned = self.root / "pinned"
        self.cfg = ModelConfig.from_params(
            json.loads((self.root / "model.index.json").read_text())
            if (self.root / "params.json").exists() else
            json.loads((lsx_paths.source_dir("zonos3-small") / "lm" /
                        "zonos3" / "params.json").read_text())["model"])
        self._cache = {}
        self._expert_cache = {}
        self._raw = {}
        self._nv = {}

    def _layer_raw(self, l):
        if l not in self._raw:
            self._raw[l] = raw_records(self.pinned / f"layer_{l}.raw.arrow")
        return self._raw[l]

    def _layer_nv(self, l):
        if l not in self._nv:
            self._nv[l] = dense_records(self.pinned / f"layer_{l}.nvfp4.arrow")
        return self._nv[l]

    def _expert(self, l, e):
        key = (l, e)
        if key not in self._expert_cache:
            self._expert_cache[key] = expert_records(
                self.root / "experts" / f"layer_{l}" / f"exp_{e}.arrow")
        return self._expert_cache[key]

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
        if name.startswith("l") and "." in name:
            l_s, rest = name[1:].split(".", 1)
            l = int(l_s)
            raw = self._layer_raw(l)
            nv = self._layer_nv(l)
            if rest == "attn_norm":
                t = raw[f"l{l}.attn_norm"]
            elif rest == "ffn_norm":
                t = raw[f"l{l}.ffn_norm"]
            elif rest == "gdn_in":
                t = torch.cat([nv[f"l{l}.gdn_qkv"], nv[f"l{l}.gdn_z"],
                               nv[f"l{l}.gdn_a"], nv[f"l{l}.gdn_b"]])
            elif rest == "conv":
                t = raw[f"l{l}.gdn_conv"]
            elif rest == "out_weight":
                t = raw[f"l{l}.gdn_out_weight"]
            elif rest == "A_log":
                t = raw[f"l{l}.gdn_A_log"]
            elif rest == "dt_bias":
                t = raw[f"l{l}.gdn_dt_bias"]
            elif rest == "wo":
                t = nv[f"l{l}.gdn_wo"] if f"l{l}.gdn_wo" in nv else nv[f"l{l}.attn_o"]
            elif rest == "attn_in":
                qg = nv[f"l{l}.attn_q_gate"]
                NH, HD = 32, 128
                q = torch.cat([qg[h * 2 * HD:(h * 2 + 1) * HD] for h in range(NH)])
                gate = torch.stack([qg[(h * 2 + 1) * HD] for h in range(NH)])
                t = torch.cat([q, nv[f"l{l}.attn_k"], nv[f"l{l}.attn_v"], gate])
            elif rest == "temp_abs":
                t = raw[f"l{l}.attn_q_norm"].reshape(32, 128)[:, 0] + 1.0
            elif rest == "ffn_in":
                if self.cfg.is_moe(l):
                    t = torch.cat([nv[f"l{l}.latent_down"],
                                   nv[f"l{l}.router"]])
                else:
                    gate, up = nv[f"l{l}.mlp_gate"], nv[f"l{l}.mlp_up"]
                    H = gate.shape[0]
                    t = torch.stack([up, gate], dim=1).reshape(2 * H, -1)
            elif rest == "ffn_out":
                t = nv[f"l{l}.mlp_down"]
            elif rest == "router_bias":
                t = raw[f"l{l}.router_bias"]
            elif rest == "latent_up":
                t = nv[f"l{l}.latent_up"]
            elif rest == "w13":
                E, H = 256, 2560
                ws = [self._expert(l, e) for e in range(E)]
                w13 = torch.empty(E, 2 * H, 640, dtype=torch.bfloat16)
                for e, w in enumerate(ws):
                    w13[e, 0::2] = w["w3"]
                    w13[e, 1::2] = w["w1"]
                t = w13
            elif rest == "w2":
                E = 256
                t = torch.stack([self._expert(l, e)["w2"] for e in range(E)])
            else:
                raise KeyError(name)
        else:
            g = raw_records(self.pinned / "global.raw.arrow")
            if name not in g:
                raise KeyError(name)
            t = g[name]
        self._cache[name] = t
        return t


def generate_ids(weights, tok, ids, max_new_tokens, device):
    ids = list(ids)
    for _ in range(max_new_tokens):
        tokens = torch.full((len(ids), 11), 4097, dtype=torch.long)
        tokens[:, 10] = torch.tensor(ids)
        _, logits = reference.forward(weights, weights.cfg,
                                      Rows(tokens=tokens, ctx=[]),
                                      device, dtype=torch.bfloat16)
        nxt = int(logits[-1].argmax())
        ids.append(nxt)
        if nxt in (3, 40967):
            break
    text = tok.decode([i - 4 for i in ids if 4 <= i < 40964])
    return {"ids": ids, "text": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--frame", choices=["raw", "chat"], default="raw")
    ap.add_argument("--golden", default="",
                    help="optional parity golden; runs its input_ids verbatim")
    ap.add_argument("--case", action="append", default=[],
                    help="case id to run from --golden (repeatable; default all)")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from zonos3.tokenizer import SuperBPE
    tok = SuperBPE.load(lsx_paths.source_dir("zonos3-small")
                        / "lm" / "zonos3" / "tokenizer"
                        / "superbpe_35000_40960.json")
    weights = ArtifactWeights(args.artifact)
    if args.golden:
        golden = json.loads(Path(args.golden).read_text())
        wanted = set(args.case)
        results = []
        for case in golden["prompts"]:
            if wanted and case["id"] not in wanted:
                continue
            budget = (case.get("max_new_tokens", args.max_new_tokens)
                      if args.max_new_tokens <= 0 else args.max_new_tokens)
            result = generate_ids(weights, tok, case["input_ids"], budget,
                                  args.device)
            result["id"] = case["id"]
            result["expected"] = case.get("expected", "")
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        if args.out:
            Path(args.out).write_text(
                json.dumps(results, ensure_ascii=False, indent=2))
        return
    if args.frame == "raw":
        ids = [2] + list(tok.text_ids(args.prompt))
    else:
        from zonos3.prompt import ChatTurn, build_rows, chat
        planned = chat(tok, [ChatTurn("user", [args.prompt])])
        ids = build_rows(planned.ops).tokens[:, 10].tolist()
    result = generate_ids(weights, tok, ids, args.max_new_tokens, args.device)
    print(json.dumps(result, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

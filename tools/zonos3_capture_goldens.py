#!/usr/bin/env python3
"""Capture ZONOS3-Small parity goldens from the independent source oracle.

FSI/CODE/DET are source-defined: the vendor reference forward generates the
answer and the gate's own extractor canonicalizes it. MCP/TOOL are
protocol/contract-defined: only the framed prompt is captured.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zonos3_oracle as oracle  # noqa: E402
import fsi_capture  # noqa: E402
import code_capture  # noqa: E402
import det_capture  # noqa: E402
import lsx_paths  # noqa: E402

from zonos3.tokenizer import SuperBPE, token_bytes  # noqa: E402


def decode_new(tok, ids):
    return b"".join(token_bytes(tok, int(i)) for i in ids).decode(
        "utf-8", errors="replace")


def frame_ids(tok, text):
    return tok.text_ids(text)


def tool_instruction(tools):
    parts = []
    for t in tools:
        fn = t["function"]
        parts.append({
            "type": "function",
            "function": {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
            },
        })
    block = json.dumps(parts, separators=(",", ":"))
    return ("You may call tools. To call one, output only a minified JSON object "
            "with the shape {\"name\":\"<tool>\",\"arguments\":{...}}. "
            "Include only required parameters and optional parameters the user "
            "explicitly supplied; never invent optional arguments.\n"
            "\n"
            "Example:\n"
            "User: What weather alerts are active in London?\n"
            "Assistant: <tool_call>[{\"name\":\"get_weather_alerts\","
            "\"arguments\":{\"city\":\"London\"}}]</tool_call>\n"
            "<tools>\n" + block + "\n</tools>")


def tool_input_ids(tok, system, tools, body):
    ids = [40964, 40973]
    ids += frame_ids(tok, " " + system)
    ids += frame_ids(tok, " " + tool_instruction(tools))
    ids += [40965]
    ids += frame_ids(tok, " " + body)
    ids += [40966]
    return ids


def capture_generative(kind, module, prompts, tok, weights, device,
                       max_new_tokens, out):
    cases = []
    for p in prompts:
        rows = oracle.chat_rows(tok, p["body"])
        prompt_ids = rows.tokens[:, 10].tolist()
        ids = oracle.generate_rows(weights, rows, max_new_tokens, device)
        new_ids = ids[len(prompt_ids):]
        raw = decode_new(tok, new_ids)
        if kind == "fsi":
            expected = module.extract(p["kind"], p["anchor"], raw)
        elif kind == "code":
            expected = module.extract(p["kind"], p["anchor"], raw)
        else:
            expected = module.extract(p["kind"], raw)
        if not expected:
            raise SystemExit(f"{p['id']}: empty extraction from {raw!r}")
        case = {
            "id": p["id"],
            "kind": p["kind"],
            "input_ids": prompt_ids,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": False,
            "body": p["body"],
            "expected": expected,
            "raw": raw,
        }
        if kind in ("fsi", "code"):
            case["anchor"] = p["anchor"]
        if kind == "det":
            case["stress_runs"] = 3
        cases.append(case)
        print(f"[{kind}] {p['id']} -> {expected!r}", file=sys.stderr)
    golden = {
        "format": f"logestix-{kind}-golden",
        "version": 1,
        "model_type": "zonos3-small",
        "source": str(oracle_path()),
        "runtime": "vendor zonos3.reference (independent source oracle)",
        "prompts": cases,
    }
    Path(out).write_text(json.dumps(golden, indent=2) + "\n")


def oracle_path():
    return lsx_paths.source_dir("zonos3-small")


def capture_mcp(tok, out):
    prompts = json.loads(Path("tools/mcp_prompts.json").read_text())["prompts"]
    cases = []
    for p in prompts:
        rows = oracle.chat_rows(tok, p["body"])
        cases.append({
            "id": p["id"],
            "kind": p["kind"],
            "anchor": p["anchor"],
            "input_ids": rows.tokens[:, 10].tolist(),
            "max_new_tokens": 512,
            "ignore_eos": False,
            "expected": p["expected"],
            "raw": "",
        })
    golden = {
        "format": "logestix-mcp-golden",
        "version": 1,
        "model_type": "zonos3-small",
        "source": ("prompt-template (JSON-RPC 2.0 payload from "
                   "tools/mcp_prompts.json; tokenizer-only capture, no "
                   "source-model forward pass)"),
        "runtime": "vendor SuperBPE tokenizer",
        "prompts": cases,
    }
    Path(out).write_text(json.dumps(golden, indent=2) + "\n")


def capture_tool(tok, out):
    spec = json.loads(Path("tools/tool_prompts.json").read_text())
    cases = []
    for p in spec["prompts"]:
        ids = tool_input_ids(tok, spec["system"], spec["tools"], p["body"])
        case = {
            "id": p["id"],
            "kind": p["kind"],
            "body": p["body"],
            "input_ids": ids,
            "max_new_tokens": p.get("max_new_tokens", 512),
            "runs": 3,
            "expected_name": p["expected_name"],
            "expected_arguments": p["expected_arguments"],
            "exact_arguments": p["kind"] != "tool_result_loop",
            "raw": "",
        }
        if p["kind"] == "tool_result_loop":
            case["tool_result"] = p["tool_result"]
        cases.append(case)
    golden = {
        "format": "logestix-tool-golden",
        "version": 1,
        "model_type": "zonos3-small",
        "source": ("prompt-template (TOOL contract from tools/tool_prompts.json; "
                   "tokenizer-only capture, no source-model forward pass)"),
        "runtime": "vendor SuperBPE tokenizer",
        "system": spec["system"],
        "tools": [{"name": t["function"]["name"],
                   "description": t["function"].get("description", ""),
                   "parameters": t["function"].get("parameters", {})}
                  for t in spec["tools"]],
        "prompts": cases,
    }
    Path(out).write_text(json.dumps(golden, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True,
                    choices=["fsi", "code", "det", "mcp", "tool"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new-tokens", type=int, default=0,
                    help="0 selects a kind-specific bounded budget")
    ap.add_argument("--expert-order", default=None)
    args = ap.parse_args()
    if args.max_new_tokens <= 0:
        args.max_new_tokens = {"fsi": 48, "code": 48, "det": 16,
                               "mcp": 512, "tool": 512}[args.kind]

    root = oracle_path()
    tok = SuperBPE.load(root / "lm" / "zonos3" / "tokenizer" /
                        "superbpe_35000_40960.json")
    if args.kind == "mcp":
        capture_mcp(tok, args.out)
        return
    if args.kind == "tool":
        capture_tool(tok, args.out)
        return
    order = args.expert_order or os.environ.get(
        "ZONOS_EXPERT_ORDER", "gate_up_halves")
    weights = oracle.SourceWeights(root, order)
    if args.kind == "fsi":
        capture_generative("fsi", fsi_capture, fsi_capture.load_prompts(),
                           tok, weights, args.device, args.max_new_tokens,
                           args.out)
    elif args.kind == "code":
        capture_generative("code", code_capture, code_capture.load_prompts(),
                           tok, weights, args.device, args.max_new_tokens,
                           args.out)
    else:
        capture_generative("det", det_capture, det_capture.load_prompts(),
                           tok, weights, args.device, args.max_new_tokens,
                           args.out)


if __name__ == "__main__":
    main()

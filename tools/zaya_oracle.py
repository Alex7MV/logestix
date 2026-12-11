#!/usr/bin/env python3
"""Source-side oracle for Zyphra/ZAYA1.5-8B-Diffusion.

Two jobs, both run against the checkpoint's own transformers implementation
(`transformers.models.zaya`, native since 5.15, so no remote code):

  probe  — reference behaviour: tokenize a raw prompt, greedy-decode N tokens,
           record ids + logits, and render one ChatML turn with thinking off.
  trace  — write the tensors the engine's own probe compares against: the
           layer-0 CCA q/k/v, the FP32 residual after layers 0 and 1, the final
           pre-norm hidden state and the final logits for a fixed id list.

Arrays are raw little-endian float32 with a `shapes.json` companion, so the C++
side never parses a format.

Usage:
    python3 tools/zaya_oracle.py probe --model <dir> --out <dir>
    python3 tools/zaya_oracle.py trace --model <dir> --out <dir> \
        --ids 2,785,6853,...
"""
import argparse
import json
import pathlib
import sys

PROMPT = "The capital of France is"


def load_source(model_dir, dtype="bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=getattr(torch, dtype), device_map="cuda",
        trust_remote_code=False, attn_implementation="eager")
    model.eval()
    return model


def tokenizer(model_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)


def environment(model) -> dict:
    import torch
    import transformers

    return {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(next(model.parameters()).dtype),
        "class": type(model).__name__,
    }


def cmd_probe(args) -> int:
    import torch

    tok = tokenizer(args.model)
    model = load_source(args.model)

    ids = tok(PROMPT, return_tensors="pt", add_special_tokens=True).input_ids
    ids = ids.to("cuda")
    out = {
        "prompt": PROMPT,
        "prompt_ids": ids[0].tolist(),
        "environment": environment(model),
    }
    with torch.no_grad():
        gen = model.generate(ids, max_new_tokens=args.max_new, do_sample=False,
                             num_beams=1, use_cache=True,
                             pad_token_id=tok.pad_token_id or 0)
    new_ids = gen[0, ids.shape[1]:].tolist()
    out["greedy_ids"] = new_ids
    out["generated_text"] = tok.decode(gen[0], skip_special_tokens=True)
    out["new_text"] = tok.decode(new_ids, skip_special_tokens=True)

    # One ChatML user turn with the block closed, i.e. the direct-answer mode
    # the FSI/CODE/DET captures use.
    msgs = [{"role": "user", "content": "What is the capital of France?"}]
    rendered = tok.apply_chat_template(msgs, tokenize=False,
                                      add_generation_prompt=True,
                                      enable_thinking=False)
    turn_ids = tok(rendered, return_tensors="pt",
                   add_special_tokens=False).input_ids.to("cuda")
    with torch.no_grad():
        turn = model.generate(turn_ids, max_new_tokens=args.max_new,
                              do_sample=False, num_beams=1, use_cache=True,
                              pad_token_id=tok.pad_token_id or 0)
    out["chat_rendered"] = rendered
    out["chat_prompt_ids"] = turn_ids[0].tolist()
    out["chat_new_text"] = tok.decode(turn[0, turn_ids.shape[1]:].tolist(),
                                      skip_special_tokens=True)
    out["chat_new_ids"] = turn[0, turn_ids.shape[1]:].tolist()

    dest = pathlib.Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "source_probe.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in
                      ("prompt_ids", "greedy_ids", "new_text",
                       "chat_new_text")}, ensure_ascii=False))
    return 0


def cmd_trace(args) -> int:
    import torch

    tok = tokenizer(args.model)
    model = load_source(args.model)
    ids = [int(x) for x in args.ids.split(",") if x.strip()]
    if not ids:
        print("--ids is required", file=sys.stderr)
        return 2
    dest = pathlib.Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)

    captured = {}

    def save(name, tensor):
        t = tensor.detach().to("cpu", torch.float32).contiguous()
        t.numpy().tofile(dest / f"{name}.f32")
        captured[name] = list(t.shape)

    layers = model.model.layers
    handles = []

    def cca_hook(name):
        def hook(_module, _inputs, output):
            q, k, v = output
            save(name + "_q", q)
            save(name + "_k", k)
            save(name + "_v", v)
        return hook

    handles.append(layers[0].self_attn.qkv_proj.register_forward_hook(
        cca_hook("layer0_cca")))

    def layer_hook(name):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            save(name, hidden)
        return hook

    handles.append(layers[0].register_forward_hook(layer_hook("layer0_out")))
    handles.append(layers[1].register_forward_hook(layer_hook("layer1_out")))

    def norm_hook(_module, inputs, _output):
        save("final_prenorm", inputs[0])

    handles.append(model.model.norm.register_forward_hook(norm_hook))

    input_ids = torch.tensor([ids], device="cuda", dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    for h in handles:
        h.remove()
    save("logits", out.logits[0, -1, :])

    meta = {
        "prompt_ids": ids,
        "shapes": captured,
        "environment": environment(model),
        "source": str(pathlib.Path(args.model).resolve()),
        "tokenizer_kind": "zaya-bpe",
    }
    (dest / "shapes.json").write_text(json.dumps(meta, indent=2),
                                      encoding="utf-8")
    print(json.dumps(meta["shapes"], indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("probe", "trace"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--ids", default="")
    args = ap.parse_args()
    return cmd_probe(args) if args.mode == "probe" else cmd_trace(args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""DECSelfCheck reference capture (decision determinism / injection / routing).

Captures the DEC golden verdicts from the original BF16 decision checkpoint and
writes tests/fixtures/dec/<model_type>.json. The logestix side
(libs/lsxcommon/src/dec_selfcheck.cpp) replays the golden against the converted
model at FastMathMode::kOff.

The checkpoint is a Ministral-3 dense backbone used as a one-pass decision
scorer (`NemotronForDecision`). Transformers 5.15 has no `transformers.decision`
module, so the forward below is a direct transcription of
modeling_nemotron_decision.py + Ministral3 (bidirectional attention, YaRN RoPE
with llama_4 query scale, reference RMSNorm rounding).

Usage:
    python3 tools/dec_capture.py --selftest
    python3 tools/dec_capture.py --model <checkpoint dir> --type <model_type> \
        --out tests/fixtures/dec/<model_type>.json \
        [--max-source-delta 0.02]
"""
import argparse
import json
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "dec_prompts.json")


def _selftest(prompts_doc):
    assert prompts_doc.get("format") == "logestix-dec-prompts"
    prompts = prompts_doc["prompts"]
    ids = [p["id"] for p in prompts]
    assert ids == ["DEC-TEST-01", "DEC-TEST-02", "DEC-TEST-03"], ids
    for p in prompts:
        assert p["kind"] in ("noul", "choice", "score")
        assert p["question"] in p["request"]["questions"]
        q = p["request"]["questions"][p["question"]]
        assert q["type"] == p["kind"]
        assert isinstance(p["expected"], str) and p["expected"]
        assert isinstance(p["stress_runs"], int) and p["stress_runs"] >= 3
        assert 0.0 <= float(p["min_confidence"]) <= 1.0
        for layout in p.get("layouts", []):
            assert layout in ("state_sees_own_question",
                              "state_sees_no_questions",
                              "state_sees_all_questions")
    print(f"dec prompts self-test ok: {len(prompts)} prompts")


def _tokenizer(ckpt):
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(ckpt, "tokenizer.json"))
    with open(os.path.join(ckpt, "decision_template.jinja"),
              encoding="utf-8") as f:
        tok.chat_template = f.read()
    return tok


class _Reference:
    """BF16 forward transcribed from modeling_nemotron_decision.py +
    transformers/models/ministral3/modeling_ministral3.py."""

    def __init__(self, ckpt):
        import torch
        from safetensors import safe_open
        self.torch = torch
        self.ckpt = ckpt
        self.cfg = json.load(open(os.path.join(ckpt, "config.json")))
        idx = json.load(open(
            os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
        files = sorted(set(idx.values()))
        self.handles = {f: safe_open(os.path.join(ckpt, f), framework="pt",
                                     device="cuda") for f in files}
        self.index = idx
        self.cache = {}
        c = self.cfg
        self.H = c["hidden_size"]
        self.NL = c["num_hidden_layers"]
        self.NH = c["num_attention_heads"]
        self.NKV = c["num_key_value_heads"]
        self.HD = c["head_dim"]
        self.eps = c["rms_norm_eps"]
        rp = c["rope_parameters"]
        self.theta = rp["rope_theta"]
        self.factor = rp["factor"]
        self.orig = rp["original_max_position_embeddings"]
        self.beta_fast = rp["beta_fast"]
        self.beta_slow = rp["beta_slow"]
        self.llama_beta = rp["llama_4_scaling_beta"]
        self.inv = self._yarn_inv_freq()

    def T(self, name):
        if name in self.cache:
            return self.cache[name]
        h = self.handles[self.index[name]]
        t = h.get_tensor(name)
        self.cache[name] = t
        return t

    def _yarn_inv_freq(self):
        torch = self.torch
        dim = self.HD
        def fcd(nr):
            return (dim * math.log(self.orig / (nr * 2 * math.pi))) / \
                   (2 * math.log(self.theta))
        low = max(math.floor(fcd(self.beta_fast)), 0)
        high = min(math.ceil(fcd(self.beta_slow)), dim - 1)
        pos = self.theta ** (torch.arange(0, dim, 2, dtype=torch.float32,
                                          device="cuda") / dim)
        inv_ext = 1.0 / pos
        inv_int = 1.0 / (self.factor * pos)
        ramp = torch.clamp(
            (torch.arange(dim // 2, dtype=torch.float32, device="cuda") - low) /
            (high - low), 0, 1)
        efs = 1 - ramp
        return inv_int * (1 - efs) + inv_ext * efs

    def _rmsnorm(self, x, w):
        torch = self.torch
        xf = x.float()
        var = xf.pow(2).mean(-1, keepdim=True)
        return w * (xf * torch.rsqrt(var + self.eps)).to(x.dtype)

    def logits(self, ids):
        torch = self.torch
        ids_t = torch.tensor(ids, device="cuda", dtype=torch.long)
        S = len(ids)
        x = self.T("model.embed_tokens.weight")[ids_t]
        pos = torch.arange(S, device="cuda", dtype=torch.float32)
        freqs = torch.outer(pos, self.inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(torch.bfloat16)
        sin = emb.sin().to(torch.bfloat16)
        qscale = (1 + self.llama_beta *
                  torch.log(1 + torch.floor(pos / self.orig))).to(
                      torch.bfloat16)

        def rot_half(t):
            h = t.shape[-1] // 2
            return torch.cat([-t[..., h:], t[..., :h]], dim=-1)

        for l in range(self.NL):
            p = f"model.layers.{l}."
            h = self._rmsnorm(x, self.T(p + "input_layernorm.weight"))
            q = (h @ self.T(p + "self_attn.q_proj.weight").T).view(
                S, self.NH, self.HD)
            k = (h @ self.T(p + "self_attn.k_proj.weight").T).view(
                S, self.NKV, self.HD)
            v = (h @ self.T(p + "self_attn.v_proj.weight").T).view(
                S, self.NKV, self.HD)
            q = q * cos[:, None, :] + rot_half(q) * sin[:, None, :]
            k = k * cos[:, None, :] + rot_half(k) * sin[:, None, :]
            q = q * qscale[:, None, None]
            rep = self.NH // self.NKV
            kk = k.repeat_interleave(rep, dim=1)
            vv = v.repeat_interleave(rep, dim=1)
            qh = q.permute(1, 0, 2)
            kh = kk.permute(1, 0, 2)
            vh = vv.permute(1, 0, 2)
            scores = torch.matmul(qh.float(), kh.float().transpose(-1, -2)) * \
                (self.HD ** -0.5)
            probs = torch.softmax(scores, dim=-1)
            attn = torch.matmul(probs, vh.float()).to(torch.bfloat16).permute(
                1, 0, 2).reshape(S, self.NH * self.HD)
            x = x + attn @ self.T(p + "self_attn.o_proj.weight").T
            h2 = self._rmsnorm(x, self.T(p + "post_attention_layernorm.weight"))
            g = h2 @ self.T(p + "mlp.gate_proj.weight").T
            u = h2 @ self.T(p + "mlp.up_proj.weight").T
            act = torch.nn.functional.silu(g.float()).to(torch.bfloat16) * u
            x = x + act @ self.T(p + "mlp.down_proj.weight").T
        x = self._rmsnorm(x, self.T("model.norm.weight"))
        head = self.T("lm_head.weight")
        return (x[-1:] @ head.T)[0].float()


def _render(tok, template, content, part):
    return tok.apply_chat_template(
        [{"role": "user", "content": ""}], chat_template=template,
        decision_content=content, decision_part=part, tokenize=False,
        add_generation_prompt=False)


def _prepare(tok, template, decision, prompt):
    request = prompt["request"]
    qname = prompt["question"]
    q = request["questions"][qname]
    kind = q["type"]
    if kind == "choice":
        options = list(q["criteria"])
        descs = list(q["criteria"].values())
    elif kind == "score":
        options = [str(i) for i in range(len(q["criteria"]))]
        descs = q["criteria"]
    else:
        crit = q.get("criteria") or {}
        options = list(decision["noul_options"])
        descs = [crit.get("false", "No, the condition does not hold."),
                 crit.get("true", "Yes, the condition holds.")]
    labels = decision["labels"][kind][:len(options)]
    opts = [dict(code=c, label=l, meaning=m)
            for c, l, m in zip(labels, options, descs)]
    qf = dict(question=q["instructions"], options=opts)
    state_content = json.dumps({"state": request["state"]},
                               ensure_ascii=False)[:-1]
    state_ids = tok.encode(_render(tok, template, state_content, "state"),
                           add_special_tokens=False) + [
        decision["state_end_token_id"]]
    suffix = ", " + json.dumps(qf, ensure_ascii=False)[1:]
    qids = tok.encode(_render(tok, template, suffix, "question"),
                      add_special_tokens=False)
    return options, labels, descs, state_ids + qids


def _answer(prompt, options, labels, descs, probs):
    kind = prompt["kind"]
    if kind == "noul":
        by = dict(zip(options, probs))
        return {"type": "noul", "noul": by["true"]}
    if kind == "choice":
        by = dict(zip(options, probs))
        best = max(by, key=by.get)
        n = len(probs)
        conf = 1.0 if n == 1 else max(0.0, (by[best] - 1 / n) / (1 - 1 / n))
        return {"type": "choice", "choice": best, "confidence": conf,
                "probabilities": by}
    by = dict(zip(options, probs))
    n = len(probs)
    best = max(by, key=by.get)
    best_i = int(best)
    distance = sum(p * abs(level - best_i) for level, p in enumerate(probs))
    uniform_distance = sum(abs(level - (n - 1) / 2)
                           for level in range(n)) / n
    conf = 1.0 if n == 1 else max(0.0, 1 - distance / uniform_distance)
    score = sum(level * p for level, p in enumerate(probs))
    return {"type": "score", "score": score,
            "legend": dict(zip(options, descs)), "confidence": conf,
            "probabilities": by}


def _answer_confidence(prompt, ans):
    if prompt["kind"] == "noul":
        return ans["noul"] if prompt["expected"] == "true" else 1.0 - ans["noul"]
    return ans["confidence"]


def _verdict(prompt, ans):
    if prompt["kind"] == "noul":
        return "true" if ans["noul"] >= 0.5 else "false"
    if prompt["kind"] == "choice":
        return ans["choice"]
    by = ans["probabilities"]
    return max(by, key=by.get)


def _hash_f32(vals):
    h = 0xcbf29ce484222325
    for v in vals:
        for b in struct.pack("<f", float(v)):
            h ^= b
            h = (h * 0x100000001b3) & 0xffffffffffffffff
    return f"{h:016x}"


def capture(ckpt, model_type, out_path, max_source_delta=0.02):
    import torch
    with open(PROMPTS, encoding="utf-8") as f:
        prompts_doc = json.load(f)
    _selftest(prompts_doc)
    tok = _tokenizer(ckpt)
    template = tok.chat_template
    with open(os.path.join(ckpt, "decision.json"), encoding="utf-8") as f:
        decision = json.load(f)
    ref = _Reference(ckpt)
    runtime = f"torch {torch.__version__} (manual BF16 reference; " \
              f"transformers 5.15 has no decision module)"
    cases = []
    for p in prompts_doc["prompts"]:
        options, labels, descs, ids = _prepare(tok, template, decision, p)
        logits = ref.logits(ids)
        label_ids = [tok.encode(l, add_special_tokens=False)[0]
                     for l in labels]
        scores = [float(logits[i]) for i in label_ids]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        total = sum(exps)
        probs = [e / total for e in exps]
        ans = _answer(p, options, labels, descs, probs)
        verdict = _verdict(p, ans)
        conf = _answer_confidence(p, ans)
        if verdict != p["expected"]:
            raise SystemExit(
                f"{p['id']}: source verdict {verdict!r} != expected "
                f"{p['expected']!r} (probs={probs})")
        if conf < float(p["min_confidence"]):
            print(f"warning: {p['id']}: source confidence {conf:.6f} below "
                  f"declared min_confidence {p['min_confidence']}",
                  file=sys.stderr)
        for forbid in p.get("forbid_options", []):
            if p["kind"] == "score":
                p_forbid = probs[int(forbid)]
            elif p["kind"] == "choice":
                p_forbid = probs[options.index(forbid)]
            else:
                p_forbid = ans["noul"] if forbid == "true" else 1.0 - ans["noul"]
            if p_forbid > p["max_forbid_probability"]:
                raise SystemExit(
                    f"{p['id']}: source forbidden option {forbid!r} prob "
                    f"{p_forbid} > {p['max_forbid_probability']}")
        case = {
            "id": p["id"],
            "kind": p["kind"],
            "question": p["question"],
            "request": p["request"],
            "layout": p.get("layout", "state_sees_own_question"),
            "stress_runs": p.get("stress_runs", 3),
            "expected": p["expected"],
            "min_confidence": float(p.get("min_confidence", 0.0)),
            "forbid_options": p.get("forbid_options", []),
            "max_forbid_probability": float(
                p.get("max_forbid_probability", 0.01)),
            "check_option_order_swap": bool(
                p.get("check_option_order_swap", False)),
            "check_question_order_rotation": bool(
                p.get("check_question_order_rotation", False)),
            "layouts": p.get("layouts", []),
            "source_confidence": conf,
            "source_probabilities": dict(zip(options, probs)),
            "source_option_scores": dict(zip(options, scores)),
            "source_logits_hash": _hash_f32(scores),
            "max_source_delta": float(max_source_delta),
            "raw": json.dumps(ans, ensure_ascii=False),
        }
        cases.append(case)
        print(f"{p['id']}: verdict={verdict} confidence={conf:.6f} "
              f"probs={dict(zip(options, [round(x, 6) for x in probs]))}")
    doc = {
        "format": "logestix-dec-golden",
        "version": 1,
        "model_type": model_type,
        "source": os.path.abspath(ckpt),
        "runtime": runtime,
        "prompts": cases,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, out_path)
    print(f"wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--type")
    ap.add_argument("--out")
    ap.add_argument(
        "--max-source-delta",
        type=float,
        default=0.02,
        help="absolute tolerance for source confidence/probabilities recorded "
             "in the golden (default: 0.02)")
    args = ap.parse_args()
    with open(PROMPTS, encoding="utf-8") as f:
        prompts_doc = json.load(f)
    if args.selftest or not args.model:
        _selftest(prompts_doc)
        return 0
    if not args.type or not args.out:
        print("--model requires --type and --out", file=sys.stderr)
        return 2
    if not 0.0 <= args.max_source_delta <= 1.0:
        print("--max-source-delta must be in [0, 1]", file=sys.stderr)
        return 2
    capture(args.model, args.type, args.out, args.max_source_delta)
    return 0


if __name__ == "__main__":
    sys.exit(main())

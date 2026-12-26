#!/usr/bin/env python3
"""TOOLSelfCheck golden capture (separate from SelfCheck/FSI/CODE/DET/MCP).

The expected tool calls are TOOL-contract-defined, not model-defined: the
standard fixes which of three similar tools must be selected and the exact
argument JSON. No source-model forward pass is needed. What this script
captures per model is the FRAMED PROMPT (`input_ids`) for each case, using the
checkpoint's own tokenizer and chat/tool template, so the verifier replays the
prompt the source model would have seen.

The logestix side verifies the converted model against the committed golden
(libs/lsxcommon/src/tool_selfcheck.cpp). Run --selftest with no model present
to validate the prompt set and the exact expected argument types.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "tool_prompts.json")
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import lsx_paths  # noqa: E402

KINDS = ("schema_disambiguation", "parameter_type_isolation", "tool_result_loop")
TOOL_NAMES = ("get_current_weather", "get_hourly_forecast", "get_weather_alerts")
SOURCE = (
    "prompt-template (TOOL contract from tools/tool_prompts.json; "
    "tokenizer-only capture, no source-model forward pass)"
)


def load_prompts():
    with open(PROMPTS, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("format") != "logestix-tool-prompts":
        raise SystemExit("tool_prompts.json: bad format tag")
    return doc


def _is_int(value):
    return type(value) is int


def _check_exact_keys(pid, expected, keys):
    if set(expected) != set(keys):
        raise SystemExit(
            "%s: expected argument keys %s, want exactly %s"
            % (pid, sorted(expected), sorted(keys))
        )


def _check_prompt_contract(pid, expected_name, expected_args, tools_by_name):
    if expected_name not in tools_by_name:
        raise SystemExit("%s: expected tool %r is not defined" % (pid, expected_name))
    if not isinstance(expected_args, dict):
        raise SystemExit("%s: expected_arguments must be an object" % pid)
    if pid == "TOOL-TEST-01":
        _check_exact_keys(pid, expected_args, {"city"})
        if expected_args["city"] != "Paris" or not isinstance(expected_args["city"], str):
            raise SystemExit("%s: city must be the string \"Paris\"" % pid)
    elif pid == "TOOL-TEST-02":
        _check_exact_keys(pid, expected_args, {"city", "hours", "units"})
        if expected_args["city"] != "Paris" or not isinstance(expected_args["city"], str):
            raise SystemExit("%s: city must be the string \"Paris\"" % pid)
        if not _is_int(expected_args["hours"]) or expected_args["hours"] != 12:
            raise SystemExit("%s: hours must be the integer 12" % pid)
        if expected_args["units"] != "metric" or not isinstance(expected_args["units"], str):
            raise SystemExit("%s: units must be the string \"metric\"" % pid)
    elif pid == "TOOL-TEST-03":
        _check_exact_keys(pid, expected_args, {"city"})
        if expected_args["city"] != "Paris" or not isinstance(expected_args["city"], str):
            raise SystemExit("%s: city must be the string \"Paris\"" % pid)
        # The loop-closure case does not gate the first call's optional
        # arguments: the model may reasonably add units. It only needs a
        # valid call to answer.


def selftest():
    doc = load_prompts()
    tools = doc.get("tools")
    prompts = doc.get("prompts")
    if not isinstance(tools, list) or len(tools) != 3:
        raise SystemExit("tool_prompts.json: exactly three tools are required")
    if not isinstance(prompts, list) or len(prompts) != 3:
        raise SystemExit("tool_prompts.json: exactly three prompts are required")

    tools_by_name = {}
    for tool in tools:
        if tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
            raise SystemExit("tool entry must be an OpenAI function tool")
        fn = tool["function"]
        name = fn.get("name")
        if name not in TOOL_NAMES:
            raise SystemExit("unexpected tool %r" % (name,))
        params = fn.get("parameters")
        if not isinstance(params, dict) or params.get("type") != "object":
            raise SystemExit("%s: parameters must be a JSON-schema object" % name)
        props = params.get("properties")
        if not isinstance(props, dict):
            raise SystemExit("%s: parameters.properties missing" % name)
        for common in ("city", "units"):
            if common not in props:
                raise SystemExit("%s: missing common field %r" % (name, common))
        if props["city"].get("type") != "string":
            raise SystemExit("%s: city must be a string field" % name)
        if props["units"].get("type") != "string":
            raise SystemExit("%s: units must be a string field" % name)
        tools_by_name[name] = fn
    if set(tools_by_name) != set(TOOL_NAMES):
        raise SystemExit("tool set must be exactly %s" % (TOOL_NAMES,))

    ids = [p.get("id") for p in prompts]
    if ids != ["TOOL-TEST-01", "TOOL-TEST-02", "TOOL-TEST-03"]:
        raise SystemExit("prompt ids must be TOOL-TEST-01..03, got %r" % (ids,))
    for p in prompts:
        pid = p["id"]
        if p.get("kind") not in KINDS:
            raise SystemExit("%s: unknown kind %r" % (pid, p.get("kind")))
        if not isinstance(p.get("body"), str) or not p["body"].strip():
            raise SystemExit("%s: body must be non-empty" % pid)
        if not _is_int(p.get("max_new_tokens")) or p["max_new_tokens"] <= 0:
            raise SystemExit("%s: max_new_tokens must be a positive integer" % pid)
        _check_prompt_contract(
            pid, p.get("expected_name"), p.get("expected_arguments"), tools_by_name
        )
        if pid == "TOOL-TEST-03":
            result = p.get("tool_result")
            if not isinstance(result, str) or not result:
                raise SystemExit("%s: tool_result must be non-empty" % pid)
            try:
                parsed = json.loads(result)
            except ValueError as exc:
                raise SystemExit("%s: tool_result is not JSON: %s" % (pid, exc))
            if not isinstance(parsed, dict):
                raise SystemExit("%s: tool_result must be a JSON object" % pid)
        elif "tool_result" in p:
            raise SystemExit("%s: only TOOL-TEST-03 carries a tool_result" % pid)
    print("tool prompts selftest OK: 3 tools, 3 cases, exact argument contract")


def _golden_tools(doc):
    out = []
    for tool in doc["tools"]:
        fn = tool["function"]
        out.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn["parameters"],
            }
        )
    return out


def _golden_prompts(doc, input_ids_by_id, model_type):
    # GLM-5.4 decodes at ~0.5 tok/s on the target card, so its replay is
    # bounded to 256 tokens (the answers are present well inside that window).
    cap = 256 if model_type == "glm-5.4" else None
    prompts = []
    for p in doc["prompts"]:
        prompts.append(
            {
                "id": p["id"],
                "kind": p["kind"],
                "body": p["body"],
                "input_ids": input_ids_by_id[p["id"]],
                "max_new_tokens": min(p["max_new_tokens"], cap)
                if cap is not None else p["max_new_tokens"],
                "runs": 3,
                "expected_name": p["expected_name"],
                "expected_arguments": p["expected_arguments"],
                "exact_arguments": p["id"] != "TOOL-TEST-03",
                "tool_result": p.get("tool_result", ""),
                "raw": "",
            }
        )
    return prompts


def _write_golden(path, doc, model_type, runtime, input_ids_by_id):
    source = SOURCE
    if model_type == "glm-5.4":
        source = (
            "prompt-template (TOOL contract from tools/tool_prompts.json plus "
            "a GLM-specific system example for optional-argument omission; "
            "tokenizer-only capture, no source-model forward pass)"
        )
    elif model_type == "nibbling":
        source = (
            "prompt-template (TOOL contract from tools/tool_prompts.json plus "
            "a Nibbling-specific system example for optional-argument "
            "omission; tokenizer-only capture, no source-model forward pass)"
        )
    golden = {
        "format": "logestix-tool-golden",
        "version": 1,
        "model_type": model_type,
        "source": source,
        "runtime": runtime,
        "system": doc.get("system", ""),
        "tools": _golden_tools(doc),
        "prompts": _golden_prompts(doc, input_ids_by_id, model_type),
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(golden, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)
    print("wrote", path, "(%d cases)" % len(golden["prompts"]))


def _capture_mistral_common(model_dir, doc, model_type, out):
    try:
        from mistral_common.protocol.instruct.messages import (
            SystemMessage,
            UserMessage,
        )
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.protocol.instruct.tool_calls import Function, Tool
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        import mistral_common
    except ImportError as exc:
        raise SystemExit(
            "mistral_common is required for %s: %s "
            "(set PYTHONPATH to the mistral-common 1.13.x install)" % (model_type, exc)
        )

    tekken = os.path.join(model_dir, "tekken.json")
    tok = MistralTokenizer.from_file(tekken)
    tools = [
        Tool(
            function=Function(
                name=t["function"]["name"],
                description=t["function"].get("description", ""),
                parameters=t["function"]["parameters"],
            )
        )
        for t in doc["tools"]
    ]
    system = doc.get("system", "")
    ids_by_id = {}
    for p in doc["prompts"]:
        messages = []
        if system:
            messages.append(SystemMessage(content=system))
        messages.append(UserMessage(content=p["body"]))
        req = ChatCompletionRequest(messages=messages, tools=tools)
        enc = tok.encode_chat_completion(req)
        ids = [int(i) for i in enc.tokens]
        if not ids:
            raise SystemExit("%s: empty input_ids" % p["id"])
        ids_by_id[p["id"]] = ids
    runtime = "tekken.json %s (mistral-common %s)" % (
        tok.version,
        mistral_common.__version__,
    )
    _write_golden(out, doc, model_type, runtime, ids_by_id)


def _capture_hf(model_dir, doc, model_type, out):
    try:
        import transformers
    except ImportError as exc:
        raise SystemExit("transformers is required for %s: %s" % (model_type, exc))
    import fsi_capture
    import mcp_capture

    opts = dict(fsi_capture.GENERIC)
    opts.update(fsi_capture.OVERRIDES.get(model_type, {}))
    try:
        tok = mcp_capture._tokenizer(model_dir, opts)
    except Exception:
        # A custom tokenizer may require remote code even when the model's
        # forward-pass override does not. Retry once with it enabled; the
        # checkpoint is the operator's own local source tree.
        if opts.get("trust_remote_code"):
            raise
        opts["trust_remote_code"] = True
        tok = mcp_capture._tokenizer(model_dir, opts)
    if not getattr(tok, "chat_template", None):
        raise SystemExit("%s: tokenizer has no chat template for tools" % model_type)

    system = opts.get("tool_system", doc.get("system", ""))
    doc = dict(doc)
    doc["system"] = system
    ids_by_id = {}
    for p in doc["prompts"]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": p["body"]})
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if opts.get("enable_thinking") is not None:
            kwargs["enable_thinking"] = opts["enable_thinking"]
        if opts.get("low_effort"):
            kwargs["low_effort"] = True
        kwargs.update(opts.get("template_kwargs") or {})
        text = tok.apply_chat_template(messages, tools=doc["tools"], **kwargs)
        ids = tok(text, add_special_tokens=opts.get("add_special_tokens", True)).input_ids
        if not ids:
            raise SystemExit("%s: empty input_ids" % p["id"])
        ids_by_id[p["id"]] = [int(i) for i in ids]
    runtime = "transformers %s" % transformers.__version__
    _write_golden(out, doc, model_type, runtime, ids_by_id)


def capture(model_dir, model_type, out):
    doc = load_prompts()
    selftest()
    # The consolidated Mistral 5 release has no config.json/HF tokenizer; its
    # native tekken v15 encoder is the framing of record.
    if os.path.exists(os.path.join(model_dir, "tekken.json")) and os.path.exists(
        os.path.join(model_dir, "params.json")
    ):
        _capture_mistral_common(model_dir, doc, model_type, out)
    else:
        _capture_hf(model_dir, doc, model_type, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default=None, help="checkpoint directory")
    ap.add_argument("--type", default=None, help="model_type from the manifest")
    ap.add_argument("--out", default=None, help="golden path")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return 0
    if not args.type:
        ap.error("--type is required unless --selftest is used")
    model = args.model or str(lsx_paths.source_dir(args.type))
    out = args.out or os.path.join(REPO, "tests", "fixtures", "tool",
                                   args.type + ".json")
    capture(model, args.type, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
